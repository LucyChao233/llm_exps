"""Qwen2.5-0.5B 在 GSM8K 上的三种 loss 模式 SFT 实验。

数据：openai/gsm8k (main), 应用题 -> 推理链 + "#### 最终数字"
三种 loss：
  - full            : 整个 assistant 回复都算 CE
  - answer_only     : 只算 "#### N" 那几个 token 的 loss, 推理链全 mask
  - full_plus_answer: 整个算 CE, 且 "#### N" 部分加权
  - baseline        : 原始权重, 只评估不训练

评估：生成完整回复 -> 提取最后一个 "#### " 后的数字 -> 与 gold 比对。
"""
import os, re, json, argparse, math
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from transformers.optimization import Adafactor
from torch.optim import AdamW

DEVICE = "cuda:2"
BASE_MODEL = "Qwen2.5-0.5B"
TRAIN_PQ = "gsm8k/main/train-00000-of-00001.parquet"
TEST_PQ = "gsm8k/main/test-00000-of-00001.parquet"
MAX_LEN = 768
ANS_WEIGHT = 3.0  # full_plus_answer 中 #### N 部分的 loss 权重


def load_causal_model(path, **kw):
    """自动检测模型类型, 支持 qwen3_vl (纯文本 forward 兼容)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration.from_pretrained(path, **kw)
    return AutoModelForCausalLM.from_pretrained(path, **kw)


def extract_num(text):
    """从 GSM8K 回复里取最后一个 #### 后的数字; 通用回退取末尾数字."""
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


# ---------- 数据 ----------
class GSM8K(Dataset):
    def __init__(self, parquet, tok, loss_mode, max_train=None):
        df = pd.read_parquet(parquet)
        if max_train and max_train < len(df):
            df = df.sample(n=max_train, random_state=0).reset_index(drop=True)
        self.items = []
        for _, r in df.iterrows():
            q, a = r["question"].strip(), r["answer"].strip()
            self.items.append((q, a))
        self.tok = tok
        self.loss_mode = loss_mode

    def __len__(self):
        return len(self.items)

    def _tokenize_spans(self, q, a):
        """返回 input_ids, labels, (ans_start, tail_start) 用于加权."""
        sys_p = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = self.tok.encode(sys_p, add_special_tokens=False)
        ans_ids = self.tok.encode(a, add_special_tokens=False)
        input_ids = prompt_ids + ans_ids + [self.tok.encode("<|im_end|>")[0]]

        # 定位 "####" 在 ans 文本中的 token 区间
        pidx = a.rfind("####")
        tail_text = a[pidx:] if pidx >= 0 else ""
        tail_ids = self.tok.encode(tail_text, add_special_tokens=False) if tail_text else []
        # 在 ans_ids 末尾反查 tail_ids 作为后缀的起始
        tail_start_in_ans = len(ans_ids)
        if tail_ids and ans_ids[-len(tail_ids):] == tail_ids:
            tail_start_in_ans = len(ans_ids) - len(tail_ids)

        if self.loss_mode == "full":
            labels = [-100] * len(prompt_ids) + ans_ids + [self.tok.encode("<|im_end|>")[0]]
            w = [0] * len(prompt_ids) + [1] * len(ans_ids) + [1]
        elif self.loss_mode == "answer_only":
            labels = ([-100] * len(prompt_ids)
                      + [-100] * tail_start_in_ans + ans_ids[tail_start_in_ans:]
                      + [self.tok.encode("<|im_end|>")[0]])
            w = [0] * len(prompt_ids) + [0] * tail_start_in_ans + [1] * (len(ans_ids) - tail_start_in_ans) + [1]
        elif self.loss_mode == "full_plus_answer":
            labels = [-100] * len(prompt_ids) + ans_ids + [self.tok.encode("<|im_end|>")[0]]
            w = ([0] * len(prompt_ids)
                 + [1] * tail_start_in_ans + [ANS_WEIGHT] * (len(ans_ids) - tail_start_in_ans) + [ANS_WEIGHT])
        else:  # baseline: 不会进训练
            labels = input_ids[:]
            w = [1] * len(input_ids)
        return input_ids, labels, w

    def __getitem__(self, i):
        q, a = self.items[i]
        input_ids, labels, w = self._tokenize_spans(q, a)
        if len(input_ids) > MAX_LEN:
            input_ids = input_ids[:MAX_LEN]
            labels = labels[:MAX_LEN]
            w = w[:MAX_LEN]
        return dict(input_ids=input_ids, labels=labels, w=w)


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    ids, labels, w, mask = [], [], [], []
    for b in batch:
        L = len(b["input_ids"])
        pad = maxlen - L
        ids.append(b["input_ids"] + [0] * pad)
        labels.append(b["labels"] + [-100] * pad)
        w.append(b["w"] + [0] * pad)
        mask.append([1] * L + [0] * pad)
    return dict(
        input_ids=torch.tensor(ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        w=torch.tensor(w, dtype=torch.float),
        attention_mask=torch.tensor(mask, dtype=torch.long),
    )


# ---------- 评估 ----------
@torch.inference_mode()
def evaluate(model, tok, parquet, device, max_samples=None, max_new_tokens=384):
    # Qwen3-VL 在 gradient_checkpointing 开启下 generate 会崩溃, eval 前关闭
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
        gid = extract_num(gold_raw)
        gv = to_float(gid) if gid is not None else None
        ids = tok.apply_chat_template([{"role": "user", "content": q}],
                                      add_generation_prompt=True, return_tensors="pt").to(device)
        am = (ids != tok.pad_token_id).long()
        out = model.generate(ids, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        pid = extract_num(gen)
        pv = to_float(pid) if pid is not None else None
        ok = (gv is not None and pv is not None and abs(gv - pv) < 1e-6)
        exact += ok
        total += 1
        if total % 50 == 0:
            print(f"[eval] {total} done, running acc={exact/total:.3f}")
    return dict(exact_match=exact / total, n=total)


# ---------- 训练 ----------
def train_one(model, tok, loader, optimizer, scheduler, device):
    model.train()
    loss_log = []
    for step, b in enumerate(loader):
        ids = b["input_ids"].to(device)
        labels = b["labels"].to(device)
        w = b["w"].to(device)
        out = model(input_ids=ids, attention_mask=b["attention_mask"].to(device), labels=labels)
        # 加权: 用自定义 loss 实现 (transformers 不接受 per-token weight)
        logits = out.logits
        loss_f = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_w = w[..., 1:].contiguous()
        per = loss_f(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        per = per.view(shift_w.size())
        mask = (shift_labels != -100).float()
        loss = (per * shift_w * mask).sum() / (shift_w * mask).sum().clamp(min=1e-8)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0:
            loss_log.append(dict(step=step, loss=float(loss.item())))
            print(f"  step {step} loss {loss.item():.4f}")
    return loss_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss_mode", default="full")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="out_gsm8k")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--eval_samples", type=int, default=300)
    ap.add_argument("--gen_eval", type=int, default=384, help="评估时 max_new_tokens")
    ap.add_argument("--model_path", default=BASE_MODEL, help="模型路径 (默认 base; 可指向 8B 等)")
    ap.add_argument("--grad_ckpt", action="store_true", help="启用 gradient checkpointing (大模型省显存)")
    ap.add_argument("--max_train", type=int, default=None, help="训练子集大小 (加速大模型)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    os.makedirs(args.out, exist_ok=True)

    if args.loss_mode == "baseline":
        model = load_causal_model(args.model_path, dtype=torch.bfloat16).to(args.device).eval()
        m = evaluate(model, tok, TEST_PQ, args.device, max_samples=args.eval_samples, max_new_tokens=args.gen_eval)
        print(f"[baseline] gsm8k test exact={m['exact_match']:.4f} (n={m['n']})")
        json.dump(dict(metrics=m), open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
        return

    model = load_causal_model(args.model_path, dtype=torch.bfloat16).to(args.device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    ds = GSM8K(TRAIN_PQ, tok, args.loss_mode, max_train=args.max_train)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    if args.grad_ckpt:
        opt = Adafactor(model.parameters(), lr=args.lr, relative_step=False, scale_parameter=False, warmup_init=False)
    else:
        opt = AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    print(f"[train] mode={args.loss_mode} epochs={args.epochs} bs={args.batch_size} lr={args.lr} steps/epoch={len(loader)}")
    loss_log = []
    for ep in range(args.epochs):
        print(f"=== epoch {ep+1}/{args.epochs} ===")
        ll = train_one(model, tok, loader, opt, sched, args.device)
        loss_log += [dict(epoch=ep + 1, **x) for x in ll]

    m = evaluate(model, tok, TEST_PQ, args.device, max_samples=args.eval_samples, max_new_tokens=args.gen_eval)
    print(f"[{args.loss_mode}] gsm8k test exact={m['exact_match']:.4f} (n={m['n']})")
    model.save_pretrained(os.path.join(args.out, "model"))
    tok.save_pretrained(os.path.join(args.out, "model"))
    json.dump(dict(metrics=m, loss_log=loss_log), open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
