"""批量 GSM8K 评测（快）：支持 plain 与 PEFT LoRA adapter。

用于 30B 级大模型评测，逐题串行太慢，这里按 batch 生成以摊薄每步开销。
用法:
  python eval_batched.py --model_path <base> --out <dir> [--adapter <lora_adapter_dir>] \
      --eval_samples 300 --gen_eval 384 --batch 8 --device cuda:0
结果写 <out>/result.json (metrics.exact_match, n)。
"""
import os, re, json, argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

TEST_PQ = "gsm8k/main/test-00000-of-00001.parquet"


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


@torch.inference_mode()
def evaluate(model, tok, device, max_samples=300, max_new_tokens=384, batch=8):
    model.eval()
    df = pd.read_parquet(TEST_PQ)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [tok.eos_token_id, im_end] if im_end is not None else [tok.eos_token_id]
    old_pad = tok.padding_side
    tok.padding_side = "left"
    exact = total = 0
    rows = []
    for start in range(0, min(max_samples, len(df)), batch):
        chunk = df.iloc[start:start + batch]
        qs, golds = [], []
        for _, r in chunk.iterrows():
            qs.append(r["question"].strip())
            golds.append(to_float(extract_num(r["answer"].strip())))
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}],
                                           add_generation_prompt=True,
                                           tokenize=False) for q in qs]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        plen = enc.attention_mask.sum(dim=1).tolist()  # 每个样本实际 prompt 长度
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        for i, gv in enumerate(golds):
            gen = tok.decode(out[i][plen[i]:], skip_special_tokens=True)
            pv = to_float(extract_num(gen))
            ok = (gv is not None and pv is not None and abs(gv - pv) < 1e-6)
            exact += ok
            total += 1
            rows.append(dict(q=qs[i][:40], gold=gv, pred=pv, ok=ok))
        if total % 50 == 0:
            print(f"[eval] {total} done, running acc={exact/total:.3f}", flush=True)
    tok.padding_side = old_pad
    return dict(exact_match=exact / total, n=total), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--adapter", default=None, help="PEFT LoRA adapter 目录 (可选)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval_samples", type=int, default=300)
    ap.add_argument("--gen_eval", type=int, default=384)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"[load] base {args.model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map=args.device)
    if args.adapter:
        print(f"[load] lora adapter {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    m, rows = evaluate(model, tok, args.device, max_samples=args.eval_samples,
                       max_new_tokens=args.gen_eval, batch=args.batch)
    print(f"[eval] exact={m['exact_match']:.4f} (n={m['n']})", flush=True)
    json.dump(dict(metrics=m, config=dict(model=args.model_path, adapter=args.adapter,
                                           eval_samples=args.eval_samples,
                                           gen_eval=args.gen_eval, batch=args.batch)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(rows, open(os.path.join(args.out, "preds.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
