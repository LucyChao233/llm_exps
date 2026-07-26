"""Qwen3.5-4B 推理数据集 SFT + 评测（ARC-Challenge + HellaSwag）

支持 baseline（零样本）和 train（LoRA SFT）两种模式。
输出 accuracy（多选题精确匹配）。
"""
import os, json, argparse
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

MAX_LEN = 768


# ---------- 数据集 ----------
def format_arc(question, choices):
    """ARC 多选题格式"""
    letters = choices['label']
    texts = choices['text']
    opts = "\n".join([f"{l}. {t}" for l, t in zip(letters, texts)])
    return f"Question: {question}\nOptions:\n{opts}\nAnswer:"


def format_hellaswag(ctx, endings):
    """HellaSwag 4选1格式"""
    letters = ['A', 'B', 'C', 'D']
    opts = "\n".join([f"{l}. {e}" for l, e in zip(letters, endings)])
    return f"Context: {ctx}\nOptions:\n{opts}\nAnswer:"


def load_arc(split, max_samples=None):
    ds = load_dataset('allenai/ai2_arc', 'ARC-Challenge', split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))
    items = []
    for r in ds:
        prompt = format_arc(r['question'], r['choices'])
        answer = r['answerKey']  # A/B/C/D
        items.append((prompt, answer))
    return items


def load_hellaswag(split, max_samples=None):
    ds = load_dataset('Rowan/hellaswag', split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))
    items = []
    for r in ds:
        prompt = format_hellaswag(r['ctx'], r['endings'])
        answer = ['A', 'B', 'C', 'D'][int(r['label'])]
        items.append((prompt, answer))
    return items


def load_data(dataset_name, split, max_samples=None):
    """支持逗号分隔的多数据集"""
    all_items = []
    for ds_name in dataset_name.split(','):
        ds_name = ds_name.strip()
        if ds_name == 'arc':
            items = load_arc(split, max_samples)
        elif ds_name == 'hellaswag':
            items = load_hellaswag(split, max_samples)
        else:
            raise ValueError(f"Unknown dataset: {ds_name}")
        all_items.extend(items)
    return all_items


class MCDataset(Dataset):
    def __init__(self, items, tok, max_len=MAX_LEN):
        self.items = items
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        prompt, answer = self.items[i]
        # Qwen3.5 chat template
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        # tokenize，找 assistant 部分做 labels
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding=False)
        input_ids = enc["input_ids"]
        # 找 assistant 起始位置
        assistant_marker = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        labels = [-100] * len(input_ids)
        for pos in range(len(input_ids) - len(assistant_marker)):
            if input_ids[pos:pos + len(assistant_marker)] == assistant_marker:
                labels[pos + len(assistant_marker):] = input_ids[pos + len(assistant_marker):]
                break
        return dict(input_ids=torch.tensor(input_ids), labels=torch.tensor(labels))


def collate_fn(batch):
    pad_id = 0  # Qwen 用 0 做 padding
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        labels[i, :L] = b["labels"]
        attention_mask[i, :L] = 1
    return dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask)


# ---------- 评测 ----------
@torch.inference_mode()
def evaluate(model, tok, device, dataset_name, split, max_samples=300, max_new_tokens=512):
    """多选题评测：搜索生成文本中最后出现的有效字母 A/B/C/D"""
    model.eval()
    items = load_data(dataset_name, split, max_samples)
    correct = total = 0
    for prompt, gold in tqdm(items, desc=f"eval {dataset_name}/{split}"):
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].size(1):], skip_special_tokens=True).strip()
        # 找最后一个出现的 A/B/C/D（推理模型会先输出思考过程）
        pred = None
        gen_upper = gen.upper()
        for ch in reversed(gen_upper):
            if ch in 'ABCD':
                pred = ch
                break
        ok = (pred == gold.upper())
        correct += ok
        total += 1
    acc = correct / total
    print(f"[eval] {dataset_name}/{split} acc={acc:.4f} (n={total})", flush=True)
    return dict(accuracy=acc, n=total)


# ---------- 训练 ----------
def train(args):
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"[load] {args.model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map=args.device,
                                                  attn_implementation="sdpa")

    lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
                             target_modules=["q_proj", "v_proj", "o_proj"], lora_dropout=0.05)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_items = load_data(args.dataset, 'train', args.max_train)
    ds = MCDataset(train_items, tok, args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    total_steps = len(dl) * args.epochs
    print(f"[train] dataset={args.dataset} LoRA r={args.lora_r} epochs={args.epochs} "
          f"bs={args.batch_size} lr={args.lr} steps/epoch={len(dl)} total={total_steps}", flush=True)

    loss_log = []
    global_step = 0
    for ep in range(args.epochs):
        print(f"=== epoch {ep + 1}/{args.epochs} ===", flush=True)
        model.train()
        for batch in tqdm(dl, desc=f"train ep{ep + 1}"):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            if global_step % 50 == 0:
                print(f"  step {global_step} loss {loss.item():.4f}", flush=True)
            loss_log.append(dict(step=global_step, loss=loss.item()))

    os.makedirs(os.path.join(args.out, "lora_adapter"), exist_ok=True)
    model.save_pretrained(os.path.join(args.out, "lora_adapter"))
    print(f"[save] adapter -> {args.out}/lora_adapter", flush=True)

    # 评测
    results = {}
    for eval_ds in args.dataset.split(','):
        for split in ['validation', 'test']:
            try:
                m = evaluate(model, tok, args.device, eval_ds.strip(), split, args.eval_samples, args.gen_eval)
                results[f"{eval_ds.strip()}/{split}"] = m
            except Exception as e:
                print(f"[eval] {eval_ds}/{split} failed: {e}", flush=True)

    json.dump(dict(metrics=results, loss_log=loss_log,
                   config=dict(model=args.model_path, dataset=args.dataset, epochs=args.epochs,
                               lr=args.lr, lora_r=args.lora_r, max_train=args.max_train)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


def baseline(args):
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"[load] {args.model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map=args.device,
                                                  attn_implementation="sdpa")

    results = {}
    for eval_ds in args.dataset.split(','):
        for split in ['validation', 'test']:
            try:
                m = evaluate(model, tok, args.device, eval_ds.strip(), split, args.eval_samples, args.gen_eval)
                results[f"{eval_ds.strip()}/{split}"] = m
            except Exception as e:
                print(f"[eval] {eval_ds}/{split} failed: {e}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(metrics=results, config=dict(model=args.model_path, dataset=args.dataset,
                                                 eval_samples=args.eval_samples)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "train"], default="train")
    ap.add_argument("--dataset", default="arc", help="arc, hellaswag, 或逗号分隔")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gen_eval", type=int, default=512)
    args = ap.parse_args()

    if args.mode == "baseline":
        baseline(args)
    else:
        train(args)
