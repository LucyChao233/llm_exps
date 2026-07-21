#!/usr/bin/env python3
"""独立 SFT 训练脚本：Qwen3-VL-4B on Sokoban expert 数据"""
import os, json, io, torch
import pandas as pd
from PIL import Image
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from torch.utils.data import Dataset

MODEL_PATH = '/data2/yangzhichuan_workdir/small_workdir/Qwen3-VL-4B-Instruct'
SFT_DATA = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/sokoban_sft'
OUTPUT_DIR = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/checkpoints/sft_qwen3vl_4b'

SOKOBAN_PROMPT = """You are an expert agent operating in the Sokoban environment. Your goal is to push all the boxes onto the target spots. Once all boxes are on the targets, you win!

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
You should first reason step-by-step about the current situation and present it within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."""

class SokobanSFTDataset(Dataset):
    def __init__(self, sft_dir, processor, max_length=1280):
        with open(os.path.join(sft_dir, 'expert_actions.json')) as f:
            records = json.load(f)
        
        self.samples = []
        for rec in records:
            ep = rec['episode']
            actions = rec['actions']
            ep_dir = os.path.join(sft_dir, f'ep_{ep:04d}')
            for step in range(len(actions)):
                img_path = os.path.join(ep_dir, f'step_{step:02d}.png')
                if not os.path.exists(img_path):
                    continue
                self.samples.append({
                    'img_path': img_path,
                    'action': actions[step],
                })
        
        self.processor = processor
        self.max_length = max_length
        print(f"Loaded {len(self.samples)} SFT samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s['img_path'])
        
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": SOKOBAN_PROMPT},
            ]},
            {"role": "assistant", "content": f"<think>Based on the observation, I should push the box toward the target.</think>\n<action>{s['action']}</action>"},
        ]
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(
            text=[text],
            images=[img],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        # 移除 batch 维度
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.squeeze(0)
        image_grid_thw = inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.squeeze(0)
        
        labels = input_ids.clone()
        # 只对 assistant 部分计算 loss，前面 prompt 部分 pad
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


class SokobanDataCollator:
    def __init__(self, processor):
        self.processor = processor
    
    def __call__(self, batch):
        # 简单 pad
        input_ids = torch.stack([b["input_ids"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        labels = torch.stack([b["labels"] for b in batch])
        
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        
        # pixel_values 可能形状不同，需要特殊处理
        pixel_values_list = [b["pixel_values"] for b in batch if b["pixel_values"] is not None]
        if pixel_values_list:
            result["pixel_values"] = torch.stack(pixel_values_list)
        
        image_grid_thw_list = [b["image_grid_thw"] for b in batch if b["image_grid_thw"] is not None]
        if image_grid_thw_list:
            result["image_grid_thw"] = torch.stack(image_grid_thw_list)
        
        return result


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"
    
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.gradient_checkpointing_enable()
    
    dataset = SokobanSFTDataset(SFT_DATA, processor)
    collator = SokobanDataCollator(processor)
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=10,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=1e-5,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=50,
        eval_steps=50,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"SFT model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
