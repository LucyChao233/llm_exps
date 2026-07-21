#!/usr/bin/env python3
"""ALFWorld 纯文本 SFT：Qwen3-8B + HuggingFace Trainer"""
import os, torch, pandas as pd
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq

MODEL_PATH = '/data2/yangzhichuan_workdir/small_workdir/Qwen3-8B'
DATA_DIR = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/alfworld_sft_text'
OUTPUT_DIR = '/data2/yangzhichuan_workdir/small_workdir/verl-agent/checkpoints/sft_qwen3_8b_alfworld'

class TextSFTDataset(Dataset):
    def __init__(self, parquet_path, tokenizer, max_length=1024):
        df = pd.read_parquet(parquet_path)
        self.prompts = df['prompt'].tolist()
        self.responses = df['response'].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f'Loaded {len(self.prompts)} samples from {parquet_path}')
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        response = self.responses[idx]
        
        messages = [
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': response},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        tokens = self.tokenizer(text, truncation=True, max_length=self.max_length, padding='max_length', return_tensors='pt')
        input_ids = tokens['input_ids'].squeeze(0)
        attention_mask = tokens['attention_mask'].squeeze(0)
        
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}

def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = '5'
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation='flash_attention_2',
    )
    model.gradient_checkpointing_enable()
    
    train_ds = TextSFTDataset(os.path.join(DATA_DIR, 'train.parquet'), tokenizer)
    val_ds = TextSFTDataset(os.path.join(DATA_DIR, 'test.parquet'), tokenizer)
    
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        lr_scheduler_type='cosine',
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        report_to='none',
        remove_unused_columns=False,
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding='max_length', max_length=1024),
    )
    
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f'Done: {OUTPUT_DIR}')

if __name__ == '__main__':
    main()
