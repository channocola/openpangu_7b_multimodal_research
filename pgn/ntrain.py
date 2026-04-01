import argparse
import logging
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch_npu
from omegaconf import OmegaConf

from q_former.dist_utils import download_cached_file, get_rank, init_distributed_mode
from q_former.logger import setup_logger
from q_former.pgnconfig import PGNMultiModalConfig
from q_former.registry import registry
from q_former.utils import is_url, now
from runner import PGNRunner, load_yaml_config

from dataset import NavigationDataset
from pgn import Blip2PanGu


def log_device(run_cfg):
    print(
        f"[dist] rank={get_rank()}, world={getattr(run_cfg, 'world_size', 1)}, "
        f"distributed={getattr(run_cfg, 'distributed', False)}, "
        f"dist_url={getattr(run_cfg, 'dist_url', 'n/a')}"
    )
    print(f"[env] RANK={os.environ.get('RANK')} LOCAL_RANK={os.environ.get('LOCAL_RANK')} WORLD_SIZE={os.environ.get('WORLD_SIZE')}")
    print(
        f"[torch] torch={torch.__version__} "
        f"torch_npu={getattr(torch_npu, '__version__', 'not installed')}"
    )
    if getattr(run_cfg, "device", None) == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        idx = torch.npu.current_device()
        props = torch.npu.get_device_properties(idx)
        print(f"[device] NPU index={idx} name={torch.npu.get_device_name(idx)} total_mem={props.total_memory/1024**3:.1f}GB count={torch.npu.device_count()}")
    elif torch.cuda.is_available():
        idx = torch.cuda.current_device()
        print(f"[device] CUDA index={idx} name={torch.cuda.get_device_name(idx)} total_mem={torch.cuda.get_device_properties(idx).total_memory/1024**3:.1f}GB count={torch.cuda.device_count()}")
    else:
        print("[device] CPU mode")

def log_model(model, model_cfg: Optional[Dict[str, Any]] = None):
    arch = None
    if model_cfg:
        arch = model_cfg.get("arch")
    print(f"\n" + "="*50)
    print(f"[model] top={model.__class__.__name__} from cfg model.arch={arch}")
    
    llm = getattr(model, "llm", None) or getattr(model, "model", None)
    if llm is not None:
        p = next(llm.parameters())
        total = sum(p.numel() for p in llm.parameters()) / 1e9
        trainable = sum(p.numel() for p in llm.parameters() if p.requires_grad) / 1e9
        print(f"[model] llm_class={llm.__class__.__name__} dtype={p.dtype} device={p.device} params={total:.2f}B trainable={trainable:.2f}B")
    
    # --- 增强的 Tokenizer 检查部分 ---
    tok = getattr(model, "tokenizer", None)
    if tok is not None:
        print(f">>> [Tokenizer Check] Vocab Size: {len(tok)}")
        print(f"    - BOS: {tok.bos_token} (ID: {tok.bos_token_id})")
        print(f"    - EOS: {tok.eos_token} (ID: {tok.eos_token_id})")
        print(f"    - PAD: {tok.pad_token} (ID: {tok.pad_token_id})")
        
        # 匹配日志中实际生效的 Token 字符串
        # 注意：必须与 pgn.py 中 add_tokens 的字符串严格一致
        custom_tokens = ["<|image_start|>", "<|image_end|>", "<|frame_sep|>"]
        print(f"    - Custom Tokens Presence:")
        for t in custom_tokens:
            t_id = tok.convert_tokens_to_ids(t)
            # 检查是否被识别为 UNK (ID 0 或 ID 153375 之前)
            status = "OK" if t_id >= 153376 else "MISSING/UNK"
            print(f"      {t:15} : ID={t_id:<8} [{status}]")
        
        # --- 验证 Embedding 矩阵与初始化 ---
        embed_layer = llm.get_input_embeddings()
        embed_size = embed_layer.weight.shape[0]
        
        if embed_size == len(tok):
            print(f"    - Embedding Resize: SUCCESS ({embed_size})")
            
            # 验证均值初始化是否生效
            with torch.no_grad():
                num_new = len(custom_tokens)
                old_mean = embed_layer.weight[:-num_new].mean()
                new_mean = embed_layer.weight[-num_new:].mean()
                # 如果两者非常接近，说明均值填充成功
                if torch.allclose(old_mean, new_mean, atol=1e-3):
                    print(f"    - Init Check: SUCCESS (New tokens initialized with mean)")
                else:
                    print(f"    - Init Check: WARNING (New tokens mean {new_mean:.4f} != Old mean {old_mean:.4f})")
        else:
            print(f"    - Embedding Resize: MISMATCH! Model={embed_size}, Tok={len(tok)}")
    print("="*50 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument("--options", nargs="+", help="override some settings in config (xxx=yyy).")
    parser.add_argument("--cfg-options", nargs="+", help="override some settings in config.")
    parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    args = parser.parse_args()
    return args


def _resolve_dtype(dtype_value: Any) -> Optional[torch.dtype]:
    if isinstance(dtype_value, torch.dtype):
        return dtype_value
    if not isinstance(dtype_value, str):
        return None
    name = dtype_value.lower()
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp32", "float32"}:
        return torch.float32
    return None


def _ensure_run_defaults(run_cfg: Any) -> Any:
    defaults = {
        "seed": 42,
        "dist_url": "env://",
        "distributed": True,
        "world_size": 1,
        "npu": 0,
        "device": "npu",
    }
    for key, value in defaults.items():
        if run_cfg.get(key, None) is None:
            run_cfg[key] = value
    return run_cfg


def get_runner_class(cfg):
    run_cfg = cfg.get("run", {})
    runner_name = run_cfg.get("runner", "runner_base")
    runner_cls = registry.get_runner_class(runner_name)
    return runner_cls or PGNRunner

def setup_seeds(run_cfg):
    # 增加 rank 偏移，确保 8 张卡在采样动作平衡概率时有不同的随机性
    seed = run_cfg.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.npu.is_available():
        torch.npu.manual_seed_all(seed)

    os.environ["ASCEND_DETERMINISTIC"] = "1"
    os.environ["TUNE_OPS_MODE"] = "0"


def build_datasets(cfg) -> Dict[str, Any]:
    dataset_cfg = cfg.get("datasets", {})
    if not dataset_cfg:
        raise ValueError("No datasets defined in config.")

    datasets = {}
    for split_name, split_cfg in dataset_cfg.items():
        if split_cfg is None:
            continue
        json_dir = split_cfg.get("json_dir")
        image_root_dir = split_cfg.get("image_root_dir")
        if not json_dir or not image_root_dir:
            continue

        # --- 整合微调采样逻辑参数 ---
        history_frames = split_cfg.get("history_frames", 4)

        datasets[split_name] = NavigationDataset(
            json_dir=json_dir,
            image_root_dir=image_root_dir,
            history_frames=history_frames,
            mode=split_name
        )
    return datasets


def build_model(cfg, device: Optional[torch.device]):
    model_cfg = cfg.get("model", {}) or {}
    mm_config = PGNMultiModalConfig()
    
    # 自动识别并配置精度
    if model_cfg:
        for key, value in model_cfg.items():
            if key == "dtype":
                resolved = _resolve_dtype(value)
                if resolved is not None:
                    mm_config.dtype = resolved
                continue
            if hasattr(mm_config, key):
                setattr(mm_config, key, value)
    
    pretrained_ckpt_path = model_cfg.get("pretrained_ckpt_path")
    if pretrained_ckpt_path: 
        mm_config.load_llm_pretrained = False
        mm_config.load_vision_pretrained = False
        mm_config.load_qformer_pretrained = False

    model = Blip2PanGu(
        prompt0=model_cfg.get("prompt0"),
        prompt2=model_cfg.get("prompt2"),
        prompt1=model_cfg.get("prompt1"),
        prompt_action = model_cfg.get("prompt_action"),
        prompt_answer = model_cfg.get("prompt_answer"),
        max_txt_len=model_cfg.get("max_txt_len", mm_config.max_txt_len),
        llm_hidden_size=model_cfg.get("llm_hidden_size", 4096),
        device=device,
        mm_config=mm_config,
        dtype=mm_config.dtype,
    )
    return model


def _load_pretrained_weights(model, ckpt_path: str, map_location="cpu", strict: bool = False): # 默认改 False 更安全
    import logging
    # 1. 加载文件
    if ckpt_path.startswith(("http://", "https://")):
        from q_former.dist_utils import download_cached_file
        cached_file = download_cached_file(ckpt_path, check_hash=False, progress=True)
        checkpoint = torch.load(cached_file, map_location=map_location)
    elif os.path.isfile(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=map_location)
    else:
        raise RuntimeError(f"checkpoint url or path is invalid: {ckpt_path}")

    # 2. 提取 state_dict
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

    # 3. 处理词表冲突（解决你看到的 153376 vs 153379 报错）
    model_state = model.state_dict()
    for key in ("llm.model.embed_tokens.weight", "llm.lm_head.weight"):
        if key in state_dict and key in model_state:
            if state_dict[key].shape != model_state[key].shape:
                logging.warning(f"Shape mismatch for {key}: {state_dict[key].shape} -> {model_state[key].shape}. Expanding...")
                
                # 手动执行扩展逻辑
                old_weight = state_dict[key]
                new_shape = model_state[key].shape
                new_weight = torch.zeros(new_shape, dtype=old_weight.dtype, device=old_weight.device)
                
                # 拷贝旧权重
                copy_size = min(old_weight.shape[0], new_shape[0])
                new_weight[:copy_size, :] = old_weight[:copy_size, :]
                
                # 均值填充新增的 3 个 token
                if new_shape[0] > copy_size:
                    new_weight[copy_size:, :] = old_weight.mean(dim=0)
                
                state_dict[key] = new_weight

    # 4. 执行加载
    incompatible = model.load_state_dict(state_dict, strict=strict)
    
    # 5. 打印不匹配的 key（对于 LoRA 训练，缺失一些 key 是正常的）
    if incompatible:
        if incompatible.missing_keys:
            logging.info("Missing keys: %s", len(incompatible.missing_keys))
        if incompatible.unexpected_keys:
            logging.info("Unexpected keys: %s", len(incompatible.unexpected_keys))
            
    logging.info("Successfully loaded pretrained weights from %s", ckpt_path)

def main():
    job_id = now()
    args = parse_args()
    options = args.cfg_options or args.options
    cfg = load_yaml_config(args.cfg_path, options)

    # 1. 获取 run_cfg
    run_cfg = cfg.get("run")
    
    # 2. 强制在所有组件初始化前同步种子
    # 注意：OmegaConf 对象建议使用这种方式获取默认值
    seed = run_cfg.get("seed", 42) 

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if run_cfg.device == "npu":
        # 确保 NPU 环境下所有卡种子一致
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.manual_seed_all(seed)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 3. 继续执行原有的初始化
    run_cfg = _ensure_run_defaults(run_cfg)
    init_distributed_mode(run_cfg)

    if run_cfg.device == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(run_cfg.npu)

    setup_seeds(run_cfg)
    setup_logger()
    log_device(run_cfg)

    device = torch.device(run_cfg.device)
    use_deepspeed = bool(run_cfg.get("use_deepspeed", False))
    build_device = None if use_deepspeed else device
    
    model = build_model(cfg, device=build_device)
    
    model_cfg = cfg.get("model", {})
    pretrained_ckpt_path = model_cfg.get("pretrained_ckpt_path")
    if pretrained_ckpt_path:
        # 如果是文件夹 (DeepSpeed 保存格式)
        if os.path.isdir(pretrained_ckpt_path):
            logging.info(f"Loading DeepSpeed checkpoint directory: {pretrained_ckpt_path}")
            # 注意：此处只需记录路径，具体的加载应在下文 deepspeed.initialize 之后执行
            resume_from_ds = True 
        # 如果是具体的文件 (权重初始化格式)
        elif os.path.isfile(pretrained_ckpt_path):
            strict = model_cfg.get("pretrained_strict", True)
            _load_pretrained_weights(model, pretrained_ckpt_path, strict=bool(strict))
            resume_from_ds = False
        else:
            raise RuntimeError(f"Invalid checkpoint path: {pretrained_ckpt_path}")

    # 在这里调用检查函数
    if get_rank() == 0:  # 仅在主进程打印，避免 8 张卡重复刷屏
        log_model(model, model_cfg)

    datasets = build_datasets(cfg)
    
    runner = get_runner_class(cfg)(
        cfg=cfg,
        task=None,
        model=model,
        datasets=datasets,
        job_id=job_id,
    )
    
    logging.info("Starting LoRA Fine-tuning...")
    runner.train()


if __name__ == "__main__":
    main()