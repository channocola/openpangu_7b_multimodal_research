import json
import habitat
from habitat.sims.habitat_sim.actions import HabitatSimActions
from habitat.utils.visualizations import maps
import numpy as np
from tqdm import tqdm

# 动作映射：将你的 json 中的 pred 文本映射为模拟器 ID
# 修改 ACTION_MAPPING，让它兼容两种说法
ACTION_MAPPING = {
    "move forward": HabitatSimActions.MOVE_FORWARD,
    "left 15 degrees": HabitatSimActions.TURN_LEFT,      # 兼容 V6
    "turn left 15 degrees": HabitatSimActions.TURN_LEFT, # 兼容 GT
    "right 15 degrees": HabitatSimActions.TURN_RIGHT,    # 兼容 V6
    "turn right 15 degrees": HabitatSimActions.TURN_RIGHT,# 兼容 GT
    "stop": HabitatSimActions.STOP
}

def evaluate_v6_json(json_path, config_path):
    # 1. 加载 Habitat 环境配置 (VLN-CE 标准配置)
    config = habitat.get_config(config_path)
    env = habitat.Env(config=config)
    
    # 2. 加载你的预测结果
    with open(json_path, 'r') as f:
        predictions = json.load(f)

    stats = {"ne": [], "sr": [], "spl": [], "oracle_sr": []}
    
    print(f"开始离线回放评估: {json_path}")
    
    # 3. 遍历每个 Episode
    for episode_id, data in tqdm(predictions.items()):
        # 重置环境到对应的 Episode
        # 注意：Episode ID 必须在验证集中存在
        observations = env.reset()
        current_episode = env.current_episode
        
        # 获取理论最短路径长度 (L_gt)
        l_gt = env.get_metrics()['distance_to_goal'] # 初次 reset 时的距离即为 L_gt
        
        # 记录模型实际走过的路程 (L_path)
        actual_path_length = 0.0
        prev_pos = env.sim.get_agent_state().position
        
        # 4. 执行 JSON 中的预测序列
        reached_goal_anytime = False # 用于计算 Oracle SR
        
        for step in data['details']:
            action_text = step['pred']
            action_id = ACTION_MAPPING.get(action_text, HabitatSimActions.STOP)
            
            # 环境步进
            observations = env.step(action_id)
            
            # 计算移动距离
            curr_pos = env.sim.get_agent_state().position
            actual_path_length += env.sim.geodesic_distance(prev_pos, curr_pos)
            prev_pos = curr_pos
            
            # 记录当前 NE
            metrics = env.get_metrics()
            current_ne = metrics['distance_to_goal']
            if current_ne <= 3.0: reached_goal_anytime = True
            
            # 如果模型输出了 stop，或者动作序列执行完毕，跳出循环
            if action_id == HabitatSimActions.STOP:
                break

        # 5. 计算该 Episode 的最终指标
        final_metrics = env.get_metrics()
        ne = final_metrics['distance_to_goal']
        sr = 1.0 if ne <= 3.0 else 0.0
        spl = sr * (l_gt / max(l_gt, actual_path_length))
        
        stats["ne"].append(ne)
        stats["sr"].append(sr)
        stats["spl"].append(spl)
        stats["oracle_sr"].append(1.0 if reached_goal_anytime else 0.0)

    # 6. 打印最终论文指标
    print("\n" + "="*30)
    print(f"评估完成！最终结果 ({json_path}):")
    print(f"SR  (成功率): {np.mean(stats['sr'])*100:.2f} %")
    print(f"SPL (路径效率): {np.mean(stats['spl'])*100:.2f} %")
    print(f"NE  (导航误差): {np.mean(stats['ne']):.2f} m")
    print(f"Oracle SR: {np.mean(stats['oracle_sr'])*100:.2f} %")
    print("="*30)

    env.close()

if __name__ == "__main__":
    # json_path 指向你上传的 v6_val.json
    # config_path 指向 habitat-lab/configs/tasks/vlnce.yaml
    evaluate_v6_json("nav_results_NQPEFLLM_v6_val.json", "vlnce_config.yaml")