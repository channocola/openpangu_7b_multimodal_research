import os
import json
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from bisect import bisect_right
from processor.preprocess import build_blip2_image_train_processor

class NavigationDataset(Dataset):
    def __init__(self, json_dir, image_root_dir, transform=None, history_frames=4, mode='train'):
        self.json_dir = json_dir
        self.image_root_dir = image_root_dir
        self.history_frames = history_frames if history_frames is not None else 4
        self.window_size = self.history_frames + 1
        self.mode = mode
        self.current_epoch = 0
        
        self.action_map = {0: "stop", 1: "move forward", 2: "turn left 15 degrees", 3: "turn right 15 degrees"}
        self.transform = transform if transform else build_blip2_image_train_processor()

        # 1. 预扫描所有 JSON，构建全局索引底座
        self.json_files = sorted([f for f in os.listdir(json_dir) if f.endswith('.json')])
        self.file_metadata = []
        self.cumulative_starts = [0]
        total_possible_starts = 0

        print(f"正在预构建索引映射表 (Mode: {mode})...")
        for fname in self.json_files:
            with open(os.path.join(json_dir, fname), 'r') as f:
                data = json.load(f)
                n = len(data['steps'])
                # 每个文件内可滑窗的数量
                num_starts = max(0, n - self.window_size + 1)
                self.file_metadata.append({
                    "num_starts": num_starts,
                    "steps": data['steps'],  # 内存足够可缓存，若内存不足则只存路径，在getitem加载
                    "episode_id": data['episode_id'],
                    "instruction": data['instruction']
                })
                total_possible_starts += num_starts
                self.cumulative_starts.append(total_possible_starts)
        
        self.total_base_samples = total_possible_starts
        print(f"构建完成。总原始样本起点数: {self.total_base_samples}")

    def _get_stride_and_prob(self):
        """ 根据当前 epoch 获取动态策略 """
        if self.current_epoch < 2:
            return 4, 0.1   # 阶段1: 密集采样 
        elif self.current_epoch < 4:
            return 6, 0.6   # 阶段2: 强化
        else:
            return 8, 0.2  # 阶段3: 稀疏

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def __len__(self):
        # 核心修改：返回受 stride 压缩后的全局步数
        stride, _ = self._get_stride_and_prob()
        return self.total_base_samples // stride

    def _map_idx_to_sample(self, logical_idx):
        """ 将逻辑索引映射到具体的 JSON 文件和起始偏移量 """
        # 使用二分查找快速定位文件索引
        file_idx = bisect_right(self.cumulative_starts, logical_idx) - 1
        # 计算在该文件内的偏移
        internal_offset = logical_idx - self.cumulative_starts[file_idx]
        return file_idx, internal_offset

    def __getitem__(self, idx):
        stride, upsample_prob = self._get_stride_and_prob()
        
        # --- [1] 逻辑索引映射 ---
        # 无论几号卡，拿到逻辑 idx 后通过 stride 还原到全局原始坐标
        global_logical_idx = idx * stride
        file_idx, offset = self._map_idx_to_sample(global_logical_idx)
        
        # --- [2] 确定性种子 ---
        # 即使 idx 被 DistributedSampler 分配到不同卡，
        # 只要 idx 和 epoch 一致，单样本内的随机行为（如 Action Balancing）就完全同步
        item_seed = self.current_epoch * 1000000 + idx
        random.seed(item_seed)
        np.random.seed(item_seed)

        # 加载元数据
        meta = self.file_metadata[file_idx]
        steps = meta['steps']
        
        # --- [3] Action Balancing (转向增强) ---
        start_idx = offset
        if self.mode == 'train' and upsample_prob > 0:
            # 只有当原始采样点是“直行”时，才尝试替换为该文件内的“转向”采样点
            is_forward = steps[offset + self.window_size - 1]['action'] == 1
            if is_forward and random.random() < upsample_prob:
                # 找出该文件内所有的转向起点
                turning_starts = [s for s in range(meta['num_starts']) 
                                 if steps[s + self.window_size - 1]['action'] != 1]
                if turning_starts:
                    start_idx = random.choice(turning_starts)

        # --- [4] 构建返回数据 ---
        selected_steps = steps[start_idx : start_idx + self.window_size]
        
        # 图像处理
        image_tensors = []
        episode_image_dir = os.path.join(self.image_root_dir, f"ep_{meta['episode_id']}_images")
        for s_data in selected_steps:
            img_path = os.path.join(episode_image_dir, s_data['image_path'])
            try:
                img = Image.open(img_path).convert('RGB')
            except:
                img = Image.new("RGB", (224, 224))
            image_tensors.append(self.transform(img))

        history_actions = [self.action_map[s['action']] for s in selected_steps[:-1]]
        target_action = self.action_map[selected_steps[-1]['action']]

        return {
            "images": torch.stack(image_tensors), # [Time, C, H, W]
            "num_images": len(selected_steps),
            "answers": target_action,
            "questions": meta['instruction'],
            "history_actions": history_actions,
        }
