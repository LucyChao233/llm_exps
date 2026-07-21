#!/usr/bin/env python3
"""生成 Sokoban expert SFT 数据 — 用 env.step 做 BFS"""
import numpy as np
from PIL import Image
import json, os, random
from copy import deepcopy
from collections import deque

def bfs_solve(env, seed, max_steps=20):
    """用 env.step 做 BFS 求解"""
    env.seed(seed)
    env.reset()
    
    # 记录初始状态
    init_room = deepcopy(env.room_state)
    init_player = deepcopy(env.player_position)
    
    queue = deque()
    queue.append((deepcopy(env.room_state), deepcopy(env.player_position), []))
    visited = set()
    
    init_key = (tuple(env.player_position), tuple(map(tuple, env.room_state)))
    visited.add(init_key)
    
    directions = [0, 1, 2, 3]  # up, down, left, right
    
    while queue:
        room_state, player_pos, actions = queue.popleft()
        
        # 检查是否完成
        env.room_state = deepcopy(room_state)
        env.player_position = deepcopy(player_pos)
        if env.boxes_on_target >= env.num_boxes:
            return actions
        
        if len(actions) >= max_steps:
            continue
        
        for a in directions:
            # 保存状态
            saved_room = deepcopy(room_state)
            saved_player = deepcopy(player_pos)
            
            env.room_state = deepcopy(room_state)
            env.player_position = deepcopy(player_pos)
            
            _, reward, done, info = env.step(a)
            
            new_state = deepcopy(env.room_state)
            new_player = deepcopy(env.player_position)
            
            state_key = (tuple(new_player), tuple(map(tuple, new_state)))
            if state_key not in visited:
                visited.add(state_key)
                queue.append((new_state, new_player, actions + [a]))

def main():
    from gym_sokoban.envs import SokobanEnv
    
    env = SokobanEnv(dim_room=(8,8), num_boxes=1)
    output_dir = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/sokoban_sft'
    os.makedirs(output_dir, exist_ok=True)
    
    records = []
    num_episodes = 0
    max_episodes = 100
    
    for seed in range(10000):
        if num_episodes >= max_episodes:
            break
        
        try:
            env.seed(seed)
            env.reset()
            if env.boxes_on_target >= env.num_boxes:
                continue
        except:
            continue
        
        actions = bfs_solve(env, seed, max_steps=20)
        if actions is None or len(actions) == 0 or len(actions) > 15:
            continue
        
        # 重放收集图像
        env.seed(seed)
        env.reset()
        img = env.render(mode='rgb_array')
        images = [Image.fromarray(img)]
        expert_actions = []
        
        action_names = ['up', 'down', 'left', 'right']
        for a in actions:
            _, reward, done, _ = env.step(a)
            img = env.render(mode='rgb_array')
            images.append(Image.fromarray(img))
            expert_actions.append(action_names[a])
        
        num_episodes += 1
        print(f"Episode {num_episodes} (seed={seed}): {len(actions)} steps, actions={expert_actions}")
        
        ep_dir = os.path.join(output_dir, f'ep_{num_episodes:04d}')
        os.makedirs(ep_dir, exist_ok=True)
        for i, im in enumerate(images):
            im.save(os.path.join(ep_dir, f'step_{i:02d}.png'))
        
        records.append({
            'episode': num_episodes,
            'seed': seed,
            'actions': expert_actions,
            'num_steps': len(expert_actions)
        })
    
    with open(os.path.join(output_dir, 'expert_actions.json'), 'w') as f:
        json.dump(records, f, indent=2)
    
    print(f"Done! Generated {num_episodes} expert episodes to {output_dir}")

if __name__ == '__main__':
    main()
