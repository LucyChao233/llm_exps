"""诊断 SFT 训练 prompt 与 eval prompt 是否一致 (纯 tokenizer, 无需 GPU)."""
from transformers import AutoTokenizer

MP = "/data2/yangzhichuan_workdir/small_workdir/Qwen3-VL-8B-Instruct"
tok = AutoTokenizer.from_pretrained(MP)

q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?"
a = "Natalia sold 48/2=<<48/2=24>>24 clips in May.\nShe sold 48+24=<<48+24=72>>72 clips altogether.\n#### 72"

# ---- eval 风格 (apply_chat_template) ----
ev_txt = tok.apply_chat_template([{"role": "user", "content": q}],
                                 add_generation_prompt=True, tokenize=False)
ev_ids = tok.apply_chat_template([{"role": "user", "content": q}],
                                 add_generation_prompt=True, tokenize=True)

# ---- SFT 训练风格 (手工拼接, add_special_tokens=False) ----
tr_txt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
tr_ids = tok.encode(tr_txt, add_special_tokens=False)

print("=== eval text ===")
print(repr(ev_txt))
print("=== train text ===")
print(repr(tr_txt))
print("=== eval ids ===", ev_ids[:20], "...len", len(ev_ids))
print("=== train ids ===", tr_ids[:20], "...len", len(tr_ids))
print("=== bos_token_id ===", tok.bos_token_id, " pad_token_id=", tok.pad_token_id)
print("=== train is suffix of eval? ===", ev_ids[-len(tr_ids):] == tr_ids)
print("=== diff: eval extra prefix ids ===", ev_ids[: len(ev_ids) - len(tr_ids)] if ev_ids[-len(tr_ids):] == tr_ids else "NOT A SUFFIX")

# 把训练构造里的 assistant 尾部也拼上 answer 看完整训练样本
full_tr = tr_ids + tok.encode(a, add_special_tokens=False) + [tok.encode("<|im_end|>")[0]]
print("=== full train sample len ===", len(full_tr))
