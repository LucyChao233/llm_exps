"""Qwen3-32B-Instruct 在 GSM8K 上的 LoRA SFT 实验。

与 8B 全参 SFT（train_qwen_gsm8k.py）对照：这里用 PEFT LoRA 做低秩微调，
只训练极少参数，从而把「更新强度」压到最低，检验
「SFT 对强模型的损害是剂量依赖的 -> LoRA 这种极轻量更新应基本不伤原性能」假设。

数据：openai/gsm8k (main)。训练用 train，评测取 test 前 eval_samples 条。
损失：full（标签里 prompt 部分置 -100，仅对 assistant 回复算 CE），与 8B SFT-full 同口径。
"""
import os, re, json, argparse
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, TaskType

DEVICE = "cuda:3"
TRAIN_PQ = "gsm8k/main/train-00000-of-00001.parquet"
TEST_PQ = "gsm8k/main/test-00000-of-00001.parquet"
MAX_LEN = 768


def extract_num(text):
    m = re.findall(r"####\s*([-\$]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace("$", "").replace(",", "").strip()
    m = re.findall(r"([-\$]?[\d,]+(?:\.\d+)?)", text)
    return m[-1].replace("$", "").replace(",", "").strip() if m else None


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


class GSM8K(Dataset):
    def __init__(self, parquet, tok, max_train=None, max_len=MAX_LEN):
        df = pd.read_parquet(parquet)
        if max_train and max_train < len(df):
            df = df.sample(n=max_train, random_state=0).reset_index(drop=True)
        self.items = [(r["question"].strip(), r["answer"].strip()) for _, r in df.iterrows()]
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        q, a = self.items[i]
        sys_p = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = self.tok.encode(sys_p, add_special_tokens=False)
        ans_ids = self.tok.encode(a, add_special_tokens=False)
        input_ids = prompt_ids + ans_ids + [self.tok.encode("<|im_end|>")[0]]
        labels = [-100] * len(prompt_ids) + ans_ids + [self.tok.encode("<|im_end|>")[0]]
        if len(input_ids) > self.max_len:
            input_ids = input_ids[:self.max_len]
            labels = labels[:self.max_len]
        return dict(input_ids=input_ids, labels=labels)


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        L = len(b["input_ids"])
        pad = maxlen - L
        ids.append(b["input_ids"] + [0] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * L + [0] * pad)
    return dict(
        input_ids=torch.tensor(ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        attention_mask=torch.tensor(mask, dtype=torch.long),
    )


@torch.inference_mode()
def evaluate(model, tok, parquet, device, max_samples=None, max_new_tokens=512):
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [tok.eos_token_id, im_end] if im_end is not None else [tok.eos_token_id]
    df = pd.read_parquet(parquet)
    exact = total = 0
    for idx, (_, r) in enumerate(df.iterrows()):
        if max_samples is not None and idx >= max_samples:
            break
        q, gold_raw = r["question"].strip(), r["answer"].strip()
        gv = to_float(extract_num(gold_raw))
        ids = tok.apply_chat_template([{"role": "user", "content": q}],
                                      add_generation_prompt=True, return_tensors="pt").to(device)
        am = (ids != tok.pad_token_id).long()
        out = model.generate(ids, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        pv = to_float(extract_num(gen))
        ok = (gv is not None and pv is not None and abs(gv - pv) < 1e-6)
        exact += ok
        total += 1
        if total % 50 == 0:
            print(f"[eval] {total} done, running acc={exact/total:.3f}", flush=True)
    return dict(exact_match=exact / total, n=total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=1, help="单步 batch（配合 grad_accum 到有效 batch）")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_len", type=int, default=MAX_LEN, help="单条样本最大 token 数 (降此可显著提速)")
    ap.add_argument("--eval_samples", type=int, default=300)
    ap.add_argument("--gen_eval", type=int, default=512)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--skip_eval", action="store_true",
                    help="训练后只保存 adapter, 不跑内嵌(慢速)评测; 评测用 eval_batched.py")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    os.makedirs(args.out, exist_ok=True)
    print(f"[load] {args.model_path} (bf16)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    model = model.to(args.device)

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    ds = GSM8K(TRAIN_PQ, tok, max_train=args.max_train, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = (args.epochs * len(loader) + args.grad_accum - 1) // args.grad_accum
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, total_steps // 10),
                                            num_training_steps=total_steps)

    print(f"[train] LoRA r={args.lora_r} alpha={args.lora_alpha} epochs={args.epochs} "
          f"bs={args.batch_size} accum={args.grad_accum} eff_bs={args.batch_size*args.grad_accum} "
          f"lr={args.lr} steps/epoch={len(loader)} total_steps={total_steps}", flush=True)

    model.train()
    loss_log, step_count = [], 0
    for ep in range(args.epochs):
        print(f"=== epoch {ep+1}/{args.epochs} ===", flush=True)
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(loader):
            out = model(input_ids=b["input_ids"].to(args.device),
                        attention_mask=b["attention_mask"].to(args.device),
                        labels=b["labels"].to(args.device))
            loss = out.loss / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_count += 1
                if step_count % 20 == 0:
                    loss_log.append(dict(step=step_count, loss=float(out.loss.item())))
                    print(f"  step {step_count} loss {out.loss.item():.4f}", flush=True)
    # 收尾：若最后一组不足 grad_accum，仍提交一次
    # （上面循环已在不足时跳过；这里补一次以防漏更新）
    # 注意：本实现要求 len(loader)%accum==0 较理想；否则末尾 mini-batch 不更新（可接受，仅丢弃少量）

    if not args.skip_eval:
        m = evaluate(model, tok, TEST_PQ, args.device, max_samples=args.eval_samples,
                     max_new_tokens=args.gen_eval)
        print(f"[lora] gsm8k test exact={m['exact_match']:.4f} (n={m['n']})", flush=True)
    else:
        print("[lora] skip_eval=True: 训练完成, adapter 已保存; 评测请用 eval_batched.py", flush=True)

    model.save_pretrained(os.path.join(args.out, "lora_adapter"))
    tok.save_pretrained(os.path.join(args.out, "lora_adapter"))
    json.dump(dict(metrics=m, loss_log=loss_log,
                   config=dict(lora_r=args.lora_r, lora_alpha=args.lora_alpha, epochs=args.epochs,
                               lr=args.lr, eff_bs=args.batch_size * args.grad_accum,
                               grad_ckpt=args.grad_ckpt)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
