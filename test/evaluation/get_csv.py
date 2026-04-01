import json
import csv
import os

def generate_final_csv(val_json, mapping_json, output_csv):
    # 1. 加载 v5 评估结果
    if not os.path.exists(val_json):
        print(f"错误: 找不到评估文件 {val_json}")
        return
    with open(val_json, 'r', encoding='utf-8') as f:
        val_data = json.load(f)

    # 2. 加载指令映射表
    if not os.path.exists(mapping_json):
        print(f"错误: 找不到映射文件 {mapping_json}，请先运行提取脚本")
        return
    with open(mapping_json, 'r', encoding='utf-8') as f:
        instr_map = json.load(f)

    # 3. 准备 CSV 表头
    headers = ["ID", "Question", "Ground Truth", "Pred", "GT_labels"]
    
    # 定义图像占位符 (模拟医疗模板，通常导航用连续帧)
    image_block = "<image>" + "".join([f"<image{j}>" for j in range(5)]) + "</image>"
    
    rows = []
    missing_instr_count = 0

    print("正在合并数据并生成结构化表格...")

    for ep_id, content in val_data.items():
        # 获取该 episode 对应的真实指令
        # 如果映射表里没有，则给一个默认占位符
        raw_instruction = instr_map.get(str(ep_id))
        if not raw_instruction:
            raw_instruction = "Navigate to the target location."
            missing_instr_count += 1
        
        # 按照你要求的结构构造 Question
        # 包含：图像序列 + 任务指令 + 动作列表说明 + 诱导词
        structured_question = (
            f"{image_block} "
            f"Task: {raw_instruction} "
            f"Possible actions: stop, move forward, turn left 15 degrees, turn right 15 degrees. "
            f"Next action:"
        )

        details = content.get("details", [])
        for i, step in enumerate(details):
            row_id = f"{ep_id}_{i}"
            gt = step.get("gt", "")
            pred = step.get("pred", "")
            
            # GT_labels 按照模板格式填充占位符
            gt_labels = "tensor([0, 0, 0, 0])"
            
            rows.append([row_id, structured_question, gt, pred, gt_labels])

    # 4. 写入 CSV
    with open(output_csv, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    print("-" * 50)
    print(f"转换成功！")
    print(f"输出文件: {output_csv}")
    print(f"总行数: {len(rows)}")
    if missing_instr_count > 0:
        print(f"注意: 有 {missing_instr_count} 个场景在映射表中未找到指令，已使用默认值。")

if __name__ == "__main__":
    generate_final_csv(
        val_json="nav_results_NQPEFLLM_v5_val.json",
        mapping_json="instruction_mapping_val.json",
        output_csv="nav_v5_final_formatted.csv"
    )