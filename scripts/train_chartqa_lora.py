"""Qwen3-VL-8B ChartQA LoRA SFT + 评测

用法:
  # 零样本基线
  python train_chartqa_lora.py --model_path ../Qwen3-VL-8B-Instruct --out results/out_chartqa_baseline --mode baseline --device cuda:0

  # LoRA 训练 + 评测
  python train_chartqa_lora.py --model_path ../Qwen3-VL-8B-Instruct --out results/out_chartqa_lora --mode train --device cuda:0 --epochs 2 --lr 2e-4
"""
import os, re, json, argparse
import torch
import numpy as np
from datasets import load_dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

MAX_LEN = 1024  # ChartQA 问答较短


def relaxed_match(pred: str, golds: list) -> bool:
    """ChartQA relaxed accuracy: 数字精确匹配 OR 字符串包含"""
    pred = pred.strip().rstrip(".")
    for g in golds:
        g = str(g).strip().rstrip(".")
        if pred == g:
            return True
        # 数字宽松匹配
        try:
            if abs(float(pred.replace(",", "")) - float(g.replace(",", ""))) < 1e-4:
                return True
        except (ValueError, TypeError):
            pass
        # 字符串包含
        if pred.lower() in g.lower() or g.lower() in pred.lower():
            return True
    return False


class ChartQADataset(Dataset):
    def __init__(self, split, processor, max_samples=None, max_len=MAX_LEN):
        ds = load_dataset("HuggingFaceM4/ChartQA", split=split)
        if max_samples and max_samples < len(ds):
            ds = ds.select(range(max_samples))
        self.data = ds
        self.processor = processor
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        r = self.data[i]
        image = r["image"].convert("RGB")
        query = r["query"]
        label = r["label"]  # list of str

        # 构造 messages
        messages = [
            {"role": "user",
             "content": [{"type": "image", "image": image},
                         {"type": "text", "text": f"Answer the question based on the chart.\nQuestion: {query}\nAnswer:"}]},
            {"role": "assistant",
             "content": [{"type": "text", "text": label[0]}]},  # 取第一个答案
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

        # tokenize
        enc = self.processor(text=[text], images=[image], return_tensors="pt", padding=True,
                             max_length=self.max_len, truncation=True)
        input_ids = enc["input_ids"][0]
        # 找到 assistant 回复起始位置 (最后一个 <|im_start|>assistant\n)
        assistant_marker = self.processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        labels = torch.full_like(input_ids, -100)
        # 找 assistant 部分的起始
        for pos in range(len(input_ids) - len(assistant_marker)):
            if input_ids[pos:pos + len(assistant_marker)].tolist() == assistant_marker:
                labels[pos + len(assistant_marker):] = input_ids[pos + len(assistant_marker):]
                break
        return dict(input_ids=input_ids, labels=labels, pixel_values=enc.get("pixel_values"),
                    image_grid_thw=enc.get("image_grid_thw"))


def collate_fn(batch, processor):
    """VL 模型的 collate: pad input_ids + labels, 堆叠 pixel_values/image_grid_thw"""
    max_len = max(b["input_ids"].size(0) for b in batch)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        labels[i, :L] = b["labels"]
        attention_mask[i, :L] = 1

    # pixel_values: concat along batch dim (第0维是每张图的 patches)
    pvs = [b["pixel_values"] for b in batch if b.get("pixel_values") is not None]
    pixel_values = torch.cat(pvs, dim=0) if pvs else None

    # image_grid_thw: stack
    thws = [b["image_grid_thw"] for b in batch if b.get("image_grid_thw") is not None]
    image_grid_thw = torch.cat(thws, dim=0) if thws else None

    return dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask,
                pixel_values=pixel_values, image_grid_thw=image_grid_thw)


@torch.inference_mode()
def evaluate(model, processor, device, split="val", max_samples=500, max_new_tokens=128):
    """批量评测 ChartQA"""
    model.eval()
    ds = load_dataset("HuggingFaceM4/ChartQA", split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    correct = 0
    total = 0
    rows = []
    for r in tqdm(ds, desc=f"eval {split}"):
        image = r["image"].convert("RGB")
        query = r["query"]
        golds = r["label"]

        messages = [{"role": "user",
                     "content": [{"type": "image", "image": image},
                                 {"type": "text", "text": f"Answer the question based on the chart.\nQuestion: {query}\nAnswer:"}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(device)

        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id,
                             eos_token_id=processor.tokenizer.eos_token_id)
        prompt_len = enc["input_ids"].size(1)
        gen = processor.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
        ok = relaxed_match(gen, golds)
        correct += ok
        total += 1
        rows.append(dict(query=query[:60], pred=gen[:120], gold=golds, ok=ok))
        if total % 100 == 0:
            print(f"[eval] {total} done, running acc={correct / total:.4f}", flush=True)

    acc = correct / total
    print(f"[eval] {split} exact={acc:.4f} (n={total})", flush=True)
    return dict(relaxed_accuracy=acc, n=total), rows


def train(args):
    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    print(f"[load] {args.model_path}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="sdpa"
    )

    # LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj", "o_proj"],  # VL 模型保守 target
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    ds = ChartQADataset("train", processor, max_samples=args.max_train, max_len=args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, processor))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(dl) * args.epochs
    print(f"[train] LoRA r={args.lora_r} epochs={args.epochs} bs={args.batch_size} "
          f"lr={args.lr} steps/epoch={len(dl)} total={total_steps}", flush=True)

    loss_log = []
    global_step = 0
    for ep in range(args.epochs):
        print(f"=== epoch {ep + 1}/{args.epochs} ===", flush=True)
        model.train()
        for batch in tqdm(dl, desc=f"train ep{ep + 1}"):
            batch = {k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            if global_step % 50 == 0:
                print(f"  step {global_step} loss {loss.item():.4f}", flush=True)
            loss_log.append(dict(step=global_step, loss=loss.item()))

    # 保存 adapter
    os.makedirs(os.path.join(args.out, "lora_adapter"), exist_ok=True)
    model.save_pretrained(os.path.join(args.out, "lora_adapter"))
    print(f"[save] adapter -> {args.out}/lora_adapter", flush=True)

    # 评测
    if not args.skip_eval:
        m, rows = evaluate(model, processor, args.device, split="val", max_samples=args.eval_samples,
                           max_new_tokens=args.gen_eval)
        json.dump(dict(metrics=m, loss_log=loss_log,
                       config=dict(model=args.model_path, epochs=args.epochs, lr=args.lr,
                                   lora_r=args.lora_r, max_train=args.max_train)),
                  open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
        json.dump(rows, open(os.path.join(args.out, "preds.json"), "w"), ensure_ascii=False, indent=2)
    else:
        json.dump(dict(loss_log=loss_log), open(os.path.join(args.out, "loss_log.json"), "w"),
                  ensure_ascii=False, indent=2)


def baseline(args):
    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    print(f"[load] {args.model_path}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="sdpa"
    )
    m, rows = evaluate(model, processor, args.device, split="val", max_samples=args.eval_samples,
                       max_new_tokens=args.gen_eval)
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(metrics=m, config=dict(model=args.model_path, eval_samples=args.eval_samples)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(rows, open(os.path.join(args.out, "preds.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "train"], default="train")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gen_eval", type=int, default=128)
    ap.add_argument("--skip_eval", action="store_true")
    args = ap.parse_args()

    if args.mode == "baseline":
        baseline(args)
    else:
        train(args)
