import torch, os, warnings, traceback
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

DEVICE = "cuda:0"  # 实际由 CUDA_VISIBLE_DEVICES 指定
MP = "../Qwen3-VL-8B-Instruct"
tok = AutoTokenizer.from_pretrained(MP)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"

m = Qwen3VLForConditionalGeneration.from_pretrained(MP, dtype=torch.bfloat16).to(DEVICE)
m.gradient_checkpointing_enable()
m.train()

ids = tok.apply_chat_template([{"role": "user", "content": "What is 2+3?"}],
                              add_generation_prompt=True, return_tensors="pt").to(DEVICE)
attn = (ids != tok.pad_token_id).long()
pos = (attn.cumsum(-1) - 1).clamp(min=0)

# 模拟一次训练前向 (带 position_ids)
with torch.no_grad():
    out = m(input_ids=ids, attention_mask=attn, position_ids=pos)
print("[test] training-style forward OK")

# (1) 开启 grad_ckpt 直接 generate (复现崩溃?)
try:
    g = m.generate(ids, attention_mask=attn, max_new_tokens=32, do_sample=False,
                   pad_token_id=tok.pad_token_id)
    print("[test] generate WITH grad_ckpt OK ->", tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)[:80])
except Exception as e:
    print("[test] generate WITH grad_ckpt CRASH ->", repr(e)[:200])

# (2) 关闭 grad_ckpt 再 generate (验证修复)
m.gradient_checkpointing_disable()
m.eval()
try:
    g = m.generate(ids, attention_mask=attn, max_new_tokens=32, do_sample=False,
                   pad_token_id=tok.pad_token_id)
    print("[test] generate AFTER disable grad_ckpt OK ->", tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)[:80])
except Exception as e:
    print("[test] generate AFTER disable grad_ckpt CRASH ->", repr(e)[:200])
print("[test] done")
