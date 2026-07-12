"""
Qwen2.5-0.5B 上的三种 loss 模式 SFT 对比 (与 MiniMind 实验同口径)。
  1) full            : prompt+answer 全序列交叉熵
  2) answer_only     : 只算 assistant 答案部分 (标准 SFT, prompt 掩码 -100)
  3) full_plus_answer: full + answer_weight * 答案部分交叉熵

复用 MiniMind/exp_loss_compare 下生成的 train.jsonl / test.jsonl。
每个 mode 从同一份预训练权重独立加载, 保证初始化一致、公平对比。
用法:
  python train_qwen_loss_compare.py --loss_mode answer_only --out out_answer_only
  python train_qwen_loss_compare.py --loss_mode baseline --out out_baseline   # 仅评估原始权重
"""
import sys, os, json, time, argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Qwen2.5-0.5B")
DATA_DIR = os.path.abspath(os.path.join(HERE, "..", "MiniMind", "exp_loss_compare"))


class MathSFT(Dataset):
    """把 conversations 用 Qwen chat template 编码; 返回 input_ids 与 answer_mask。"""
    def __init__(self, path, tokenizer, max_len=128):
        self.tok = tokenizer
        self.max_len = max_len
        self.rows = []
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                self.rows.append(json.loads(line)["conversations"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        conv = self.rows[i]
        user, ans = conv[0]["content"], conv[1]["content"]
        full = self.tok.apply_chat_template(
            [{"role": "user", "content": user}, {"role": "assistant", "content": ans}],
            tokenize=True, add_generation_prompt=False)
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True)
        plen = len(prompt)
        full = full[:self.max_len]
        ans_mask = [0] * len(full)
        for j in range(plen, len(full)):
            ans_mask[j] = 1
        return torch.tensor(full), torch.tensor(ans_mask)


def make_collate(pad_id):
    def collate(batch):
        maxlen = max(len(x[0]) for x in batch)
        ids, masks = [], []
        for f, m in batch:
            padn = maxlen - len(f)
            ids.append(torch.cat([f, torch.full((padn,), pad_id, dtype=torch.long)]))
            masks.append(torch.cat([m, torch.zeros(padn, dtype=torch.long)]))
        return torch.stack(ids), torch.stack(masks)
    return collate


@torch.inference_mode()
def evaluate(model, tok, test_path, device, max_new=16):
    model.eval()
    # Qwen chat 以 <|im_end|> 结尾, 需同时作为停止符, 否则模型停不下来
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [tok.eos_token_id]
    if im_end is not None and im_end >= 0:
        eos.append(im_end)
    exact = val = total = 0
    for line in open(test_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        conv = json.loads(line)["conversations"]
        user, gold = conv[0]["content"], conv[1]["content"]
        ids = tok.apply_chat_template([{"role": "user", "content": user}],
                                      add_generation_prompt=True, return_tensors="pt").to(device)
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        total += 1
        if text == gold:
            exact += 1
        try:
            if float(text) == float(gold):
                val += 1
        except Exception:
            pass
    return {"total": total, "exact_match": exact / total, "value_match": val / total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss_mode", choices=["full", "answer_only", "full_plus_answer", "baseline"], required=True)
    ap.add_argument("--answer_weight", type=float, default=1.0)
    ap.add_argument("--data_path", default=os.path.join(DATA_DIR, "train.jsonl"))
    ap.add_argument("--test_path", default=os.path.join(DATA_DIR, "test.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_seq_len", type=int, default=128)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = args.device

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).to(device)
    print(f"[load] mode={args.loss_mode} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M pad_id={pad_id}")

    # baseline: 直接评估未训练权重
    if args.loss_mode == "baseline":
        metrics = evaluate(model, tok, args.test_path, device)
        print(f"[baseline] test exact={metrics['exact_match']:.4f} value={metrics['value_match']:.4f}")
        json.dump({"loss_mode": "baseline", "metrics": metrics},
                  open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
        return

    ds = MathSFT(args.data_path, tok, args.max_seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, drop_last=False, collate_fn=make_collate(pad_id))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    loss_log = []
    gstep = 0
    model.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        for step, (input_ids, ans_mask) in enumerate(loader, 1):
            input_ids = input_ids.to(device)
            ans_mask = ans_mask.to(device)
            logits = model(input_ids).logits
            logits_s = logits[:, :-1].contiguous()
            targets = input_ids[:, 1:].contiguous()
            V = logits_s.size(-1)
            ptl = F.cross_entropy(logits_s.view(-1, V).float(), targets.view(-1),
                                  reduction="none").view(input_ids.size(0), -1)
            pad_mask = (targets != pad_id)
            full_loss = (ptl * pad_mask).sum() / pad_mask.sum().clamp(min=1)
            ans_valid = ans_mask[:, 1:] * pad_mask
            ans_loss = (ptl * ans_valid).sum() / ans_valid.sum().clamp(min=1)

            if args.loss_mode == "full":
                loss = full_loss
            elif args.loss_mode == "answer_only":
                loss = ans_loss
            else:
                loss = full_loss + args.answer_weight * ans_loss

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            gstep += 1
            if step % args.log_interval == 0 or step == len(loader):
                rec = {"epoch": epoch + 1, "step": step,
                       "full_loss": round(full_loss.item(), 4),
                       "ans_loss": round(ans_loss.item(), 4),
                       "train_loss": round(loss.item(), 4)}
                loss_log.append(rec)
                print(f"[{args.loss_mode}] ep{epoch+1} {step}/{len(loader)} "
                      f"full={rec['full_loss']} ans={rec['ans_loss']} loss={rec['train_loss']}")

    print("评估测试集 ...")
    metrics = evaluate(model, tok, args.test_path, device)
    print(f"[{args.loss_mode}] test exact={metrics['exact_match']:.4f} value={metrics['value_match']:.4f}")
    model.save_pretrained(os.path.join(args.out, "model"))
    json.dump(loss_log, open(os.path.join(args.out, "loss_log.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({"loss_mode": args.loss_mode, "answer_weight": args.answer_weight,
               "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
               "metrics": metrics, "train_seconds": round(time.time() - t0, 1)},
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
    print(f"已保存 -> {args.out}")


if __name__ == "__main__":
    main()
