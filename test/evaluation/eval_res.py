import json
import os
import numpy as np
from tabulate import tabulate
from collections import defaultdict

def fuzzy_match(pred, gt):
    """
    语义层面的模糊匹配逻辑
    """
    pred = str(pred).strip().lower()
    gt = str(gt).strip().lower()
    
    if not pred: return False
    if pred == gt: return True
    
    # 1. 转向动作：只要包含方向和角度
    if "turn" in gt:
        direction = "left" if "left" in gt else "right"
        if direction in pred and "15" in pred:
            return True
    
    # 2. 直行动作：包含 move 或 forward
    if "move forward" in gt:
        if "move" in pred or "forward" in pred:
            return True
            
    # 3. 停止动作
    if "stop" in gt and "stop" in pred:
        return True
        
    return False

def evaluate_json(file_path):
    if not os.path.exists(file_path):
        return None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_strict_correct = 0
    total_fuzzy_correct = 0
    total_steps = 0
    total_non_blank = 0
    
    # 定义 10 个精细化区间
    level_keys = [f"{i*10}-{(i+1)*10}%" for i in range(10)]
    levels = {k: 0 for k in level_keys}
    
    for eid, info in data.items():
        case_fuzzy_correct = 0
        details = info.get('details', [])
        total_cnt = len(details)
        if total_cnt == 0: continue
        
        for detail in details:
            gt_action = detail.get('gt', "unknown").strip().lower()
            pred_action = detail.get('pred', "").strip().lower()
            strict_res = detail.get('res', False)
            
            fuzzy_res = fuzzy_match(pred_action, gt_action)
            
            if strict_res: total_strict_correct += 1
            if fuzzy_res: 
                total_fuzzy_correct += 1
                case_fuzzy_correct += 1
            
            if pred_action and pred_action != "": 
                total_non_blank += 1
            total_steps += 1

        # 计算该 Episode 的 Acc 并归入 10 档位
        acc = case_fuzzy_correct / total_cnt
        # 使用 min(..., 9) 确保 100% 的准确率落入 90-100% 区间
        idx = min(int(acc * 10), 9) 
        levels[level_keys[idx]] += 1

    overall_strict_acc = total_strict_correct / total_steps if total_steps > 0 else 0
    overall_fuzzy_acc = total_fuzzy_correct / total_steps if total_steps > 0 else 0
    non_blank_rate = total_non_blank / total_steps if total_steps > 0 else 0
    
    return {
        "file": os.path.basename(file_path),
        "total_ep": len(data),
        "strict_acc": f"{overall_strict_acc:.2%}",
        "fuzzy_acc": f"{overall_fuzzy_acc:.2%}",
        "non_blank": f"{non_blank_rate:.2%}",
        "levels": levels
    }

def main():
    # 填入你需要评估的文件列表
    files = [
        "nav_results_NQPEFLLM_v2_val.json",
        "nav_results_NQPEFLLM_v3_val.json",
        "nav_results_NQPEFLLM_v5_val.json",
        "nav_results_NQPEFLLM_v6_val.json",
        "nav_results_NQPEFLLM_v8_val.json",
        "nav_results_NQPEFLLM_v8_train.json",
        "nav_results_NQPEFLLM_v9_val.json",
        "nav_results_NQPEFLLM_v9_train.json"
    ]

    all_results = []
    for f in files:
        res = evaluate_json(f)
        if res: all_results.append(res)

    # 构造表头
    headers = ["Version", "Strict", "Fuzzy", "Non-Blank", 
               "0-10", "10-20", "20-30", "30-40", "40-50", 
               "50-60", "60-70", "70-80", "80-90", "90-100"]
    
    table_data = []
    for r in all_results:
        l = r['levels']
        row = [
            r['file'], r['strict_acc'], r['fuzzy_acc'], r['non_blank'],
            l["0-10%"], l["10-20%"], l["20-30%"], l["30-40%"], l["40-50%"],
            l["50-60%"], l["60-70%"], l["70-80%"], l["80-90%"], l["90-100%"]
        ]
        table_data.append(row)

    print("\n" + "="*150)
    print("PGN NAVIGATION PERFORMANCE: ACCURACY DISTRIBUTIONS & COMPLETENESS")
    print("="*150)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

if __name__ == "__main__":
    main()