import os
import json
import torch
import torch_npu
import argparse
import logging
import deepspeed
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# 环境变量：解决 NPU 通信及算子兼容性问题
os.environ["HCCL_CONNECT_TIMEOUT"] = "1800"
os.environ["HCCL_EXEC_TIMEOUT"] = "1800"
# 强制开启部分算子的兼容模式
os.environ["ACL_OP_COMPILER_CACHE_MODE"] = "disable" 

from q_former.dist_utils import get_rank, init_distributed_mode, get_world_size
from q_former.logger import setup_logger
from runner import load_yaml_config
from ntrain import build_model, _ensure_run_defaults
from dataset import custom_collate_fn, NavigationTestDataset

def parse_args():
    parser = argparse.ArgumentParser(description="PGN Navigation 8-Card FP16 Inference")
    parser.add_argument("--cfg-path", required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=999999)
    parser.add_argument("--output-json", type=str, default="test_results_fp16.json")
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = load_yaml_config(args.cfg_path)
    run_cfg = _ensure_run_defaults(cfg.get("run"))
    
    # 1. 初始化分布式
    init_distributed_mode(run_cfg)
    device = torch.device(run_cfg.device)
    if run_cfg.device == "npu":
        torch_npu.npu.set_device(run_cfg.npu)
    
    setup_logger()
    rank = get_rank()
    world_size = get_world_size()

    # 2. 构建模型并强制转为 FP16
    if rank == 0: logging.info("Building model in FP16...")
    model = build_model(cfg, device=device)
    model = model.half() # 强制所有权重转为 Float16
    
    # 3. 加载并修正 DeepSpeed 配置 (改为纯 FP16 模式)
    with open(run_cfg.deepspeed_config, 'r') as f:
        ds_config = json.load(f)
    
    ds_config["zero_optimization"] = {"stage": 0}
    ds_config["fp16"] = {"enabled": True, "auto_cast": True}
    ds_config["bf16"] = {"enabled": False} # 彻底禁用 BF16
    
    model_engine, _, _, _ = deepspeed.initialize(
        model=model,
        config=ds_config,
        model_parameters=None 
    )

    # 4. 加载权重
    parent_dir = os.path.dirname(args.ckpt_dir.rstrip('/'))
    ckpt_tag = os.path.basename(args.ckpt_dir.rstrip('/'))
    
    if rank == 0: logging.info(f"Loading checkpoint from {parent_dir} with tag {ckpt_tag}")
    # DeepSpeed 加载后会自动保持 model_engine 的精度
    model_engine.load_checkpoint(parent_dir, tag=ckpt_tag)
    model_engine.eval()

    # 5. 加载数据集 (改为从配置文件读取)
    test_cfg = cfg.get('datasets', {}).get('val', {})
    test_dataset = NavigationTestDataset(
        json_dir=test_cfg.get('json_dir'),
        image_root_dir=test_cfg.get('image_root_dir'),
        history_frames=test_cfg.get('history_frames', 4)
    )
    
    sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    loader = DataLoader(
        test_dataset, 
        batch_size=1, 
        sampler=sampler, 
        num_workers=4, 
        collate_fn=custom_collate_fn
    )

    # 6. 推理循环
    local_results = []
    if rank == 0: 
        logging.info(f"Starting FP16 inference on {len(test_dataset)} samples...")
    
    # 确保分布式模式下步调一致，即使有 num_samples 限制
    model_engine.eval()
    with torch.no_grad():
        for i, samples in enumerate(loader):
            # 如果达到了用户设定的采样上限则停止
            if i >= args.num_samples: 
                break
            
            # 将输入数据移至 NPU 并转换为 FP16
            cuda_samples = {}
            for k, v in samples.items():
                if isinstance(v, torch.Tensor):
                    if v.is_floating_point():
                        cuda_samples[k] = v.to(device, dtype=torch.half)
                    else:
                        cuda_samples[k] = v.to(device)
                else:
                    cuda_samples[k] = v

            # 调用模型生成
            generated_output = model_engine.generate(
                cuda_samples,
                max_new_tokens=20, 
                num_beams=1
            )

            # 解析结果
            pred = generated_output[0].strip().lower()
            gt = samples["answers"][0].strip().lower()
            ep_id = samples["episode_id"][0]

            local_results.append({
                "episode_id": ep_id,
                "gt": gt,
                "pred": pred,
                "correct": (pred == gt)
            })

            if i % 10 == 0:
                print(f"[Rank {rank}] Step {i} | Ep {ep_id} | OK: {pred == gt}")

    # 7. 汇总与保存 (核心修复：使用内存通讯代替临时文件)
    print(f"[Rank {rank}] Inference finished. Gathering results...")
    
    # 创建一个列表用于存放所有卡收集上来的结果
    world_results = [None for _ in range(world_size)]
    
    # 使用分布式全集通讯汇总所有 local_results 到 world_results 列表中
    # 这会自动处理同步，代替了不稳定的 barrier 和 tmp_file 读写
    torch.distributed.all_gather_object(world_results, local_results)

    if rank == 0:
        # 合并所有进程的数据
        all_data = []
        for res_list in world_results:
            if res_list:
                all_data.extend(res_list)

        # 重新组织数据结构
        final_report = {}
        for item in all_data:
            eid = item["episode_id"]
            if eid not in final_report:
                final_report[eid] = {"details": [], "stats": {"correct": 0, "total": 0}}
            
            final_report[eid]["details"].append({
                "gt": item["gt"], 
                "pred": item["pred"], 
                "res": item["correct"]
            })
            final_report[eid]["stats"]["total"] += 1
            if item["correct"]: 
                final_report[eid]["stats"]["correct"] += 1

        # 计算准确率
        for eid in final_report:
            s = final_report[eid]["stats"]
            s["accuracy"] = f"{(s['correct'] / s['total']) * 100:.2f}%"

        # 处理保存路径
        output_dir = run_cfg.get("output_dir", ".")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            logging.info(f"Created output directory: {output_dir}")

        save_path = os.path.join(output_dir, args.output_json)

        # 执行最终保存
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=4)
            
        print(f"\n====================================================")
        print(f"[Final] Inference Complete!")
        print(f"[Final] Total samples gathered: {len(all_data)}")
        print(f"[Final] Results saved to: {save_path}")
        print(f"====================================================\n")

if __name__ == "__main__":
    main()



    