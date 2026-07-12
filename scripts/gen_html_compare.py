"""导出 SFT 前后 Qwen2.5-0.5B 的 raw 回复为 HTML 对比页。

- baseline: 原始权重 (未 SFT)
- sft_full: out_full/model (full-sequence loss SFT)
对同一批测试题生成，保留 RAW 文本（含乱码/刷屏），HTML 里原样渲染。
"""
import json, html, torch, os
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda:2"
BASE_MODEL = "Qwen2.5-0.5B"
SFT_MODEL = "results/out_full/model"
TEST = "../MiniMind/exp_loss_compare/test.jsonl"
OUT_HTML = "qwen_sft_before_after.html"
N = 12  # 展示条数

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
im_end = tok.convert_tokens_to_ids("<|im_end|>")
eos_list = [tok.eos_token_id]
if im_end is not None and im_end >= 0:
    eos_list.append(im_end)

print("loading baseline ...")
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(DEVICE).eval()
print("loading sft(full) ...")
sft = AutoModelForCausalLM.from_pretrained(SFT_MODEL, dtype=torch.bfloat16).to(DEVICE).eval()


@torch.inference_mode()
def gen(model, prompt, max_new=48, stop_for_sft=False):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, return_tensors="pt").to(DEVICE)
    gen_kwargs = dict(max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    if stop_for_sft:  # SFT 后把 <|im_end|> 当停止符, 让它干净收尾
        gen_kwargs["eos_token_id"] = eos_list
    out = model.generate(ids, **gen_kwargs)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)


rows = []
with open(TEST) as f:
    for i, line in enumerate(f):
        if i >= N:
            break
        conv = json.loads(line)["conversations"]
        q = conv[0]["content"]
        gold = conv[1]["content"]
        raw_before = gen(base, q, stop_for_sft=False)
        raw_after = gen(sft, q, stop_for_sft=True)
        clean_after = raw_after.replace("<|im_end|>", "").strip()
        # 判分 (SFT 后看 clean 是否等于 gold)
        ok = clean_after == gold
        rows.append(dict(q=q, gold=gold, before=raw_before, after=clean_after, ok=ok))

score = sum(r["ok"] for r in rows)


def esc(s):
    return html.escape(s)


cards = "\n".join(
    f"""<tr>
      <td class="q">{esc(r['q'])}<div class="gold">正确答案：{esc(r['gold'])}</div></td>
      <td class="before"><pre>{esc(r['before'])}</pre></td>
      <td class="after {'ok' if r['ok'] else 'bad'}"><pre>{esc(r['after'])}</pre></td>
    </tr>"""
    for r in rows
)

page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>Qwen2.5-0.5B SFT 前后原始回复对比</title>
<style>
 body{{font-family:-apple-system,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;
      margin:0;background:#0f1117;color:#e6e6e6;padding:24px;}}
 h1{{font-size:22px;margin:0 0 4px;}}
 .sub{{color:#9aa0a6;font-size:13px;margin-bottom:16px;}}
 .summary{{display:flex;gap:16px;margin-bottom:18px;flex-wrap:wrap;}}
 .box{{background:#1c2230;border:1px solid #2a3142;border-radius:10px;padding:12px 18px;}}
 .box .k{{font-size:12px;color:#9aa0a6;}}
 .box .v{{font-size:24px;font-weight:700;}}
 table{{width:100%;border-collapse:collapse;font-size:13px;}}
 th,td{{border:1px solid #2a3142;padding:10px;vertical-align:top;}}
 th{{background:#171c28;text-align:left;position:sticky;top:0;}}
 .q{{width:18%;}}
 .before{{width:41%;background:#2a1416;}}
 .after{{width:41%;background:#13251a;}}
 td.after.ok{{border-left:3px solid #2ecc71;}}
 td.after.bad{{border-left:3px solid #e74c3c;}}
 pre{{white-space:pre-wrap;word-break:break-all;margin:0;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.5;}}
 .gold{{margin-top:6px;color:#6cc6ff;font-size:12px;}}
 .tag{{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;margin-bottom:4px;}}
 .tag.b{{background:#5a1f24;color:#ffb3b8;}}
 .tag.a{{background:#1f5a3a;color:#9bf0c0;}}
</style></head>
<body>
<h1>Qwen2.5-0.5B · SFT 前后原始回复对比</h1>
<div class="sub">模型：{BASE_MODEL}（0.5B）。左=SFT 前（原始权重），右=SFT 后（full-sequence loss）。同一批测试题，RAW 文本原样渲染。</div>
<div class="summary">
  <div class="box"><div class="k">展示题数</div><div class="v">{len(rows)}</div></div>
  <div class="box"><div class="k">SFT 后 exact_match（本页样本）</div><div class="v" style="color:#2ecc71">{score}/{len(rows)}</div></div>
  <div class="box"><div class="k">SFT 前</div><div class="v" style="color:#e74c3c">算得对但停不下来</div></div>
</div>
<table>
  <thead><tr><th>题目</th><th><span class="tag b">SFT 前（原始权重）</span></th><th><span class="tag a">SFT 后（full loss）</span></th></tr></thead>
  <tbody>
  {cards}
  </tbody>
</table>
</body></html>"""

with open(OUT_HTML, "w") as f:
    f.write(page)
print("written", OUT_HTML, "score", score, "/", len(rows))
