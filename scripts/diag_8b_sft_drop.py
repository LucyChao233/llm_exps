"""诊断 8B SFT 掉点原因 (纯推理, 仅 N 题, 几分钟).

对 GSM8K test 前 N 题, 同时用 base 与 Sft 模型生成(2048), 逐题记录:
  - 是否含 "####"
  - 提取出的数字是否与 gold 一致
  - base / sft 预测差异, 分桶统计
对 sft 答错的题, 打印其生成尾部, 帮助判断是"格式缺失"还是"推理算错".
"""
import os, re, json, argparse
import pandas as pd
import torch
from transformers import AutoTokenizer

BASE_MODEL = "../Qwen3-VL-8B-Instruct"
SFT_MODEL = "results/out_8b_sft_full/model"
TEST_PQ = "gsm8k/main/test-00000-of-00001.parquet"
N = 30
GEN = 2048
DEVICE = "cuda:0"


def load_causal_model(path, **kw):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration.from_pretrained(path, **kw)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, **kw)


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
def gen(model, tok, q, device, max_new):
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [tok.eos_token_id, im_end] if im_end is not None else [tok.eos_token_id]
    ids = tok.apply_chat_template([{"role": "user", "content": q}],
                                  add_generation_prompt=True, return_tensors="pt").to(device)
    am = (ids != tok.pad_token_id).long()
    out = model.generate(ids, attention_mask=am, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=eos)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--gen", type=int, default=GEN)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--sft_model", default=SFT_MODEL)
    ap.add_argument("--out", default="results/diag_8b_sft_drop")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.sft_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("loading base ...")
    base = load_causal_model(args.base_model, dtype=torch.bfloat16).to(args.device).eval()
    print("loading sft ...")
    sft = load_causal_model(args.sft_model, dtype=torch.bfloat16).to(args.device).eval()

    df = pd.read_parquet(TEST_PQ)
    rows, buckets = [], dict(both_ok=0, base_only=0, sft_only=0, both_bad=0)
    for i in range(min(args.n, len(df))):
        q = df.iloc[i]["question"].strip()
        gold_raw = df.iloc[i]["answer"].strip()
        gid = extract_num(gold_raw)
        gv = to_float(gid)

        gb = gen(base, tok, q, args.device, args.gen)
        gs = gen(sft, tok, q, args.device, args.gen)
        pb = extract_num(gb); ps = extract_num(gs)
        vb = to_float(pb); vs = to_float(ps)
        b_ok = (gv is not None and vb is not None and abs(gv - vb) < 1e-6)
        s_ok = (gv is not None and vs is not None and abs(gv - vs) < 1e-6)

        if b_ok and s_ok: buckets["both_ok"] += 1
        elif b_ok and not s_ok: buckets["base_only"] += 1
        elif not b_ok and s_ok: buckets["sft_only"] += 1
        else: buckets["both_bad"] += 1

        rows.append(dict(
            i=i, gold=gid,
            base_pred=pb, base_ok=b_ok, base_has_dash=("####" in gb),
            sft_pred=ps, sft_ok=s_ok, sft_has_dash=("####" in gs),
            sft_tail=gs[-400:].replace("\n", "⏎"),
        ))
        print(f"[diag] {i+1}/{args.n} gold={gid} base={pb}({'✓' if b_ok else '✗'}) "
              f"sft={ps}({'✓' if s_ok else '✗'}) dash={'Y' if '####' in gs else 'N'}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(buckets=buckets, rows=rows),
              open(os.path.join(args.out, "diag.json"), "w"), ensure_ascii=False, indent=2)

    print("\n=== 分桶 (N=%d) ===" % len(rows))
    for k, v in buckets.items():
        print(f"  {k:10s}: {v}")
    print(f"\n  base acc={sum(r['base_ok'] for r in rows)/len(rows):.3f}  "
          f"sft acc={sum(r['sft_ok'] for r in rows)/len(rows):.3f}")
    print("  -> sft 在 %d 题上从 base 答对退化成答错 (base_only)" % buckets["base_only"])
    print(f"  detail -> {args.out}/diag.json")


if __name__ == "__main__":
    main()
