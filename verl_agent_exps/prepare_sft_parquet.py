#!/usr/bin/env python3
"""把 Sokoban expert 数据转成 verl-agent SFT parquet 格式"""
import json, os, io
import pandas as pd
from PIL import Image
import numpy as np

def img_to_dict(img):
    """PIL Image 转 {'bytes': png_bytes, 'path': None} 格式"""
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return {'bytes': buf.getvalue(), 'path': None}

def main():
    sft_dir = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/sokoban_sft'
    output_dir = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/sft'
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(sft_dir, 'expert_actions.json')) as f:
        records = json.load(f)
    
    rows = []
    for rec in records:
        ep = rec['episode']
        actions = rec['actions']
        num_steps = rec['num_steps']
        ep_dir = os.path.join(sft_dir, f'ep_{ep:04d}')
        
        for step in range(num_steps):
            img_path = os.path.join(ep_dir, f'step_{step:02d}.png')
            if not os.path.exists(img_path):
                continue
            
            img = Image.open(img_path)
            action = actions[step]
            
            prompt = [{'role': 'user', 'content': f"""You are an expert agent operating in the Sokoban environment. Your goal is to push all the boxes onto the target spots. Once all boxes are on the targets, you win!

# Rules
You can only push boxes. You can't pull them, so plan ahead to avoid getting stuck.
You can't walk through or push boxes into walls.
To avoid traps, do not push boxes into corners or against walls where they can't be moved again.

# Visual Elements in the Image:
Character: A small, green alien-like figure with two antennae and black eyes. It represents you.
Box: A yellow crate marked with an orange "X" across its front. It is the box you need to push.
Target: A black tile outlined in red, with a small red diamond shape in the center. It marks the destination where a box should be pushed.

# Current Step
Your current observation is shown in the image: <image>
Your admissible actions are ["up", "down", "left", "right"].

Now it's your turn to make a move (choose ONE action only for the current step).
You should first reason step-by-step about the current situation — observe the positions of boxes and targets, plan a path to push a box toward a target, and avoid traps like corners or walls. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."""}]
            
            response = f"<think>I need to push the box toward the target. Based on the current observation, the best move is {action}.</think>\n<action>{action}</action>"
            
            rows.append({
                'data_source': 'sokoban_sft',
                'prompt': prompt,
                'images': np.array([img_to_dict(img)]),
                'ability': 'sokoban',
                'extra_info': {'action': action, 'episode': ep, 'step': step},
            })
    
    df = pd.DataFrame(rows)
    n_train = int(len(df) * 0.9)
    train_df = df[:n_train]
    val_df = df[n_train:]
    
    train_path = os.path.join(output_dir, 'train.parquet')
    val_path = os.path.join(output_dir, 'test.parquet')
    train_df.to_parquet(train_path)
    val_df.to_parquet(val_path)
    
    print(f"Generated {len(train_df)} train, {len(val_df)} val samples")
    print(f"Train: {train_path}")
    print(f"Val: {val_path}")

if __name__ == '__main__':
    main()
