#!/usr/bin/env python3
"""ALFWorld 纯文本 SFT：用 traj_data 的 high-level 描述构造 prompt-response"""
import json, os, glob, random
import pandas as pd

DATA_ROOT = os.path.expanduser('~/.cache/alfworld/json_2.1.1')
OUTPUT_DIR = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/alfworld_sft_text'
MAX_TRAJECTORIES = 2000
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    train_files = glob.glob(os.path.join(DATA_ROOT, 'train', '**/traj_data.json'), recursive=True)
    random.shuffle(train_files)
    train_files = train_files[:MAX_TRAJECTORIES]
    print(f'处理 {len(train_files)} 个轨迹...')
    
    rows = []
    
    for fi, fpath in enumerate(train_files):
        with open(fpath) as f:
            traj = json.load(f)
        
        task_desc = traj['turk_annotations']['anns'][0]['task_desc']
        high_descs = traj['turk_annotations']['anns'][0]['high_descs']
        task_type = traj['task_type']
        
        if len(high_descs) < 2:
            continue
        
        # 每步 high_desc 生成一个样本
        for step, hd in enumerate(high_descs):
            if step >= len(high_descs) - 1:
                break
            
            current_desc = hd.strip()
            next_desc = high_descs[step + 1].strip()
            
            prompt = f"""You are an expert household assistant. Complete the task step by step.

# Task Goal
{task_desc}

# Current Step
{current_desc}

What should be the next step? Output your reasoning in <think> tags, then the next action in <action> tags."""

            response = f"<think>I've completed: {current_desc}. Now I need to: {next_desc}</think>\n<action>{next_desc}</action>"
            
            rows.append({
                'data_source': 'alfworld_sft',
                'prompt': prompt,
                'response': response,
                'ability': 'alfworld',
                'extra_info': {'task_type': task_type, 'step': step, 'task_desc': task_desc},
            })
        
        if (fi + 1) % 500 == 0:
            print(f'  进度: {fi+1}/{len(train_files)}, 已收集 {len(rows)} 样本')
    
    print(f'共收集 {len(rows)} 个训练样本')
    df = pd.DataFrame(rows)
    n_train = int(len(df) * 0.9)
    train_df, val_df = df[:n_train], df[n_train:]
    
    train_df.to_parquet(os.path.join(OUTPUT_DIR, 'train.parquet'))
    val_df.to_parquet(os.path.join(OUTPUT_DIR, 'test.parquet'))
    print(f'Train: {len(train_df)}, Val: {len(val_df)}')
    print(f'Done: {OUTPUT_DIR}')

if __name__ == '__main__':
    main()
