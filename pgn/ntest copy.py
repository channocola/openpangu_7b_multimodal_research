import os
import torch
import torch_npu
import argparse
import logging
import deepspeed  # 必须导入
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from q_former.dist_utils import get_rank, init_distributed_mode, get_world_size
from q_former.logger import setup_logger
from runner import load_yaml_config
from ntrain import build_model, _ensure_run_defaults, build_datasets
from dataset import custom_collate_fn 

def parse_args():
    parser = argparse.ArgumentParser(description="PGN Navigation DeepSpeed Inference")
    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    # 注意：这里的 ckpt-path 应该指向包含 mp_rank_00_model_states.pt 的【文件夹】
    parser.add_argument("--ckpt-dir", type=str, required=True, help="path to the checkpoint directory (e.g., checkpoint_9).")
    parser.add_argument("--num-samples", type=int, default=10, help="samples to test per rank.")
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    cfg = load_yaml_config(args.cfg_path)
    run_cfg = _ensure_run_defaults(cfg.get("run"))
    
    # 1. 初始化分布式环境
    init_distributed_mode(run_cfg)
    device = torch.device(run_cfg.device)
    if run_cfg.device == "npu":
        torch_npu.npu.set_device(run_cfg.npu)
    
    setup_logger()
    rank = get_rank()

    # 2. 构建基础模型
    if rank == 0: logging.info("Building Model...")
    model = build_model(cfg, device=device)
    model = model.half() # DeepSpeed 推理通常需要先转半精度

    # 3. 使用 DeepSpeed 初始化推理引擎
    # 这里复用训练时的 ds_config
    ds_config = run_cfg.get("deepspeed_config")
    # 强制指向推理专用配置
    ds_config = "/root/WorkSpace/pgn/configs/deepspeed_infer.json"
    
    # 初始化 DeepSpeed 引擎
    model_engine, _, _, _ = deepspeed.initialize(
        model=model,
        config=ds_config,
        # model_parameters=[p for p in model.parameters() if p.requires_grad]
        # 推理时不涉及参数更新
    )

    # 4. 加载 DeepSpeed Checkpoint
    # tag 设为 None，DeepSpeed 会自动寻找最新或指定文件夹下的分片
    if rank == 0: logging.info(f"Loading DeepSpeed checkpoint from: {args.ckpt_dir}")
    
    # 注意：ckpt_dir 是 checkpoint_9 文件夹的【父目录】，tag 是 "checkpoint_9"
    load_path = os.path.dirname(args.ckpt_dir.rstrip('/'))
    tag = os.path.basename(args.ckpt_dir.rstrip('/'))
    
    # load_checkpoint 会处理 mp_rank_xx 的合并逻辑
    model_engine.load_checkpoint(load_path, tag=tag)
    
    model_engine.eval()

    # 5. 加载数据
    datasets = build_datasets(cfg)
    test_dataset = datasets['train'] 
    
    sampler = DistributedSampler(test_dataset, num_replicas=get_world_size(), rank=rank, shuffle=False)
    loader = DataLoader(
        test_dataset, 
        batch_size=1, 
        sampler=sampler, 
        num_workers=4, 
        collate_fn=custom_collate_fn
    )

    # 6. 推理循环
    if rank == 0: logging.info("Starting DeepSpeed Inference...")
    
    with torch.no_grad():
        for i, samples in enumerate(loader):
            if i >= args.num_samples:
                break
            
            cuda_samples = {}
            for k, v in samples.items():
                if isinstance(v, torch.Tensor):
                    cuda_samples[k] = v.to(device).half() if v.dtype == torch.float32 else v.to(device)
                else:
                    cuda_samples[k] = v

            # 使用 model_engine 替代原来的 model
            generated_output = model_engine.generate(
                cuda_samples,
                max_new_tokens=20, 
                num_beams=1
            )

            gt_action = samples["answers"][0]
            pred_action = generated_output[0]

            print(f"[Rank {rank}][Sample {i}] GT: {gt_action.ljust(20)} | Pred: {pred_action}")

if __name__ == "__main__":
    main()