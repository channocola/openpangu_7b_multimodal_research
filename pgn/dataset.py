import os
import json
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from bisect import bisect_right
from processor.preprocess import build_blip2_image_train_processor

def custom_collate_fn(batch):
    questions = [item['questions'] for item in batch]
    answers = [item['answers'] for item in batch]
    history_actions = [item['history_actions'] for item in batch]
    num_images = torch.tensor([item['num_images'] for item in batch])
    episode_id = [item.get('episode_id', 'unknown') for item in batch] # 增加容错
    
    max_num_images = num_images.max().item()
    c, h, w = batch[0]['images'].shape[1:]
    padded_images = torch.zeros(len(batch), max_num_images, c, h, w, dtype=torch.half) # <--- 关键修改：在这里改数据输入精度
    
    for i, item in enumerate(batch):
        seq_len = item['num_images']
        padded_images[i, :seq_len, :, :, :] = item['images'].half()
        
    return {
        "images": padded_images,        
        "questions": questions,   
        "answers": answers,             
        "num_images": num_images, 
        "history_actions": history_actions,
        "episode_id": episode_id
    }
def generate_nav_reasoning(instruction, action_str):
    """
    根据指令和当前动作，启发式生成推理理由。
    目的是让模型在输出 Action 前建立视觉与逻辑的联系。
    """
    # 提取指令中的关键词（简化版）
    instruction_lower = instruction.lower()
    
    if "stop" in action_str:
        reasoning = f"I have reached the target position mentioned in the instruction: '{instruction[:30]}...'."
    elif "left" in action_str:
        reasoning = "To follow the navigation path and align with the visual landmarks, a left turn is required."
    elif "right" in action_str:
        reasoning = "Based on the spatial layout and the instruction, I should rotate to the right."
    elif "forward" in action_str:
        reasoning = "The path ahead is clear and consistent with the directional guidance provided."
    else:
        reasoning = "Analyzing the visual history and the instruction to determine the next move."
        
    # 返回格式化的推理文本
    return reasoning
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
        # v5训练了两个epoch，stride=4, upsample_prob=0.1
        # if self.current_epoch < 2:
        #     return 4, 0.1   # 阶段1: 密集采样 
        
        # v6接着练5个epoch
        # if self.current_epoch < 3:
        #     return 6, 0.6   # 阶段2: 强化 
        # else:
        #     return 8, 0.2  # 阶段3: 稀疏

        # v7对齐prompt和question后重新训练五轮
        # if self.current_epoch < 2:
        #     return 4, 0.1   # 阶段1: 密集采样

        # v8接着v7训练三轮强化加两轮稀疏
        # if self.current_epoch < 3:
        #     return 6, 0.6   # 阶段2: 强化
        # else:
        #     return 8, 0.2  # 阶段3: 稀疏

        # v10练5轮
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
        
       # --- 【核心修改：Rolling Stride 逻辑】 ---
        # 通过 epoch 取模实现偏移：第一次从0开始，第二次从1开始...
        offset_shift = self.current_epoch % stride
        global_logical_idx = (idx * stride + offset_shift) % self.total_base_samples
        
        file_idx, offset = self._map_idx_to_sample(global_logical_idx)
        
        # 确定性种子保证多卡同步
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
        # 修正：确保 action_str 包含完整的 "turn" 关键字以对齐标签
        current_action_name = self.action_map[selected_steps[-1]['action']]
        
        # 获取指令
        instruction = meta.get('instruction', "")

        # --- 【V8 核心修改】：构造包含推理理由的 Answer ---
        reasoning_text = generate_nav_reasoning(instruction, current_action_name)
        
        # 最终训练目标格式： Reasoning: [理由内容] Action: [动作内容]
        # 注意：Action前保留空格，Action建议使用完整带 "turn" 的版本
        target_answer = f" Reasoning: {reasoning_text} Action: {current_action_name}"

        # --- 【关键修改】：修改 Question 模板，引导模型进行 Reasoning ---
        structured_question = (
            f"Instruction: {instruction}\n"
            f"Action Options: [stop, move forward, turn left 15 degrees, turn right 15 degrees]\n"
            f"Based on the visual history, provide your reasoning and then select the next action:"
        )

        return {
            "images": torch.stack(image_tensors),
            "num_images": len(selected_steps),
            "answers": target_answer,      # 此时 answers 包含推理链
            "questions": structured_question,
            "history_actions": history_actions,
            "episode_id": meta['episode_id']
        }
class NavigationTestDataset(Dataset):
    def __init__(self, json_dir, image_root_dir, transform=None, history_frames=4):
        self.json_dir = json_dir
        self.image_root_dir = image_root_dir
        self.window_size = (history_frames if history_frames is not None else 4) + 1
        self.transform = transform if transform else build_blip2_image_train_processor()
        
        # 动作映射表（必须与训练保持一致）
        self.action_map = {0: "stop", 1: "move forward", 2: "turn left 15 degrees", 3: "turn right 15 degrees"}
        self.json_files = sorted([f for f in os.listdir(json_dir) if f.endswith('.json')])
        
        self.all_samples = []
        print(f"正在加载测试集元数据...")
        for json_file in self.json_files:
            with open(os.path.join(json_dir, json_file), 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            n_steps = len(data['steps'])
            # 顺序展开所有滑窗
            for start_idx in range(0, n_steps - self.window_size + 1):
                self.all_samples.append({
                    "episode_id": data['episode_id'],
                    "instruction": data['instruction'],
                    "start_idx": start_idx,
                    "full_steps": data['steps'],
                    "json_file": json_file
                })
        print(f"测试集加载完成，总样本数: {len(self.all_samples)}")

    def __len__(self):
        return len(self.all_samples)

    def __getitem__(self, idx):
        info = self.all_samples[idx]
        selected_steps = info['full_steps'][info['start_idx'] : info['start_idx'] + self.window_size]
        
        # 1. 提取图像序列
        image_tensors = []
        episode_image_dir = os.path.join(self.image_root_dir, f"ep_{info['episode_id']}_images")
        for step_data in selected_steps:
            image_path = os.path.join(episode_image_dir, step_data['image_path'])
            try:
                image = Image.open(image_path).convert('RGB') if os.path.exists(image_path) else Image.new("RGB", (224, 224))
            except Exception:
                image = Image.new("RGB", (224, 224))
            image_tensors.append(self.transform(image))

        # 2. 提取历史动作序列
        history_actions = [self.action_map[s['action']] for s in selected_steps[:-1]]

        # 3. 获取导航指令
        instruction = info.get('instruction', "")
        
        # --- 【V8 同步修改】：必须与 NavigationDataset 的推理引导语像素级对齐 ---
        # 这里的结尾改成了 "provide your reasoning and then select the next action:"
        # 这会告诉模型：现在该开始写 Reasoning 部分了。
        structured_question = (
            f"Instruction: {instruction}\n"
            f"Action Options: [stop, move forward, turn left 15 degrees, turn right 15 degrees]\n"
            f"Based on the visual history, provide your reasoning and then select the next action:"
        )

        # 4. 答案标签（用于测试时的 Accuracy 计算）
        # 注意：这里不需要带 Reasoning，因为推理代码会截断模型输出，只拿 Action 和它对比
        target_action = " " + self.action_map[selected_steps[-1]['action']]

        return {
            "images": torch.stack(image_tensors),      # [Window_size, C, H, W]
            "num_images": len(selected_steps),
            "questions": structured_question,          # 诱导理由生成的 Prompt
            "answers": target_action,                  # 用于对比的 GT 动作
            "history_actions": history_actions,
            "episode_id": info['episode_id'] 
        }