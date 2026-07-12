"""生成四列对照 HTML：SFT 前 + 三种 loss 模式 SFT 后的 raw 回复。
列：题目 | SFT前(原始权重) | answer_only | full | full_plus_answer
同一批测试题，RAW 原样渲染。
"""
import json, html, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda:2"
BASE_MODEL = "Qwen2.5-0.5B"
TEST = "../MiniMind/exp_loss_compare/test.jsonl"
OUT_HTML = "qwen_loss_modes_compare.html"
N = 12

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
im_end = tok.convert_tokens_to_ids("<|im_end|>")
eos_list = [tok.eos_token_id]
if im_end is not None and im_end >= 0:
    eos_list.append(im_end)

print("loading baseline ...")
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(DEVICE).eval()
sft_paths = {
    "answer_only": "results/out_answer_only/model",
    "full": "results/out_full/model",
    "full_plus_answer": "results/out_full_plus_answer/model",
}
models = {}
for k, p in sft_paths.items():
    print("loading", k, "...")
    models[k] = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(DEVICE).eval()


@torch.inference_mode()
def gen(model, prompt, stop_for_sft=False):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, return_tensors="pt").to(DEVICE)
    kw = dict(max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
    if stop_for_sft:
        kw["eos_token_id"] = eos_list
    out = model.generate(ids, **kw)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)


rows = []
with open(TEST) as f:
    for i, line in enumerate(f):
        if i >= N:
            break
        conv = json.loads(line)["conversations"]
        q, gold = conv[0]["content"], conv[1]["content"]
        before = gen(base, q, stop_for_sft=False).replace("<|im_end|>", "").strip() if False else gen(base, q, stop_for_sft=False)
        after = {}
        for k, m in models.items():
            raw = gen(m, q, stop_for_sft=True)
            after[k] = raw.replace("<|im_end|>", "").strip()
        rows.append(dict(q=q, gold=gold, before=before, after=after))


def esc(s):
    return html.escape(s)


def col(text, gold, is_before=False):
    if is_before:
        return f'<td class="before"><pre>{esc(text)}</pre></td>'
    ok = text == gold
    cls = "ok" if ok else "bad"
    return f'<td class="after {cls}"><pre>{esc(text)}</pre></td>'


cards = "\n".join(
    f"""<tr>
      <td class="q">{esc(r['q'])}<div class="gold">正确答案：{esc(r['gold'])}</div></td>
      <td class="before"><pre>{esc(r['before'])}</pre></td>
      <td class="after {'ok' if r['after']['answer_only']==r['gold'] else 'bad'}"><pre>{esc(r['after']['answer_only'])}</pre></td>
      <td class="after {'ok' if r['after']['full']==r['gold'] else 'bad'}"><pre>{esc(r['after']['full'])}</pre></td>
      <td class="after {'ok' if r['after']['full_plus_answer']==r['gold'] else 'bad'}"><pre>{esc(r['after']['full_plus_answer'])}</pre></td>
    </tr>"""
    for r in rows
)

page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>Qwen2.5-0.5B · 三种 loss 模式 SFT 前后对比</title>
<style>
 body{{font-family:-apple-system,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;margin:0;background:#0f1117;color:#e6e6e6;padding:24px;}}
 h1{{font-size:22px;margin:0 0 4px;}}
 .sub{{color:#9aa0a6;font-size:13px;margin-bottom:16px;}}
 table{{width:100%;border-collapse:collapse;font-size:12px;}}
 th,td{{border:1px solid #2a3142;padding:8px;vertical-align:top;}}
 th{{background:#171c28;text-align:left;position:sticky;top:0;}}
 .q{{width:14%;}}
 td.before{{width:24%;background:#2a1416;}}
 td.after{{width:20.5%;background:#13251a;}}
 td.after.ok{{border-left:3px solid #2ecc71;}}
 td.after.bad{{border-left:3px solid #e74c3c;}}
 pre{{white-space:pre-wrap;word-break:break-all;margin:0;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;line-height:1.5;}}
 .gold{{margin-top:6px;color:#6cc6ff;font-size:11px;}}
 .tag{{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;margin-bottom:2px;}}
 .tag.b{{background:#5a1f24;color:#ffb3b8;}}
 .tag.a{{background:#1f3a5a;color:#9bd0ff;}}
 .tag.f{{background:#1f5a3a;color:#9bf0c0;}}
 .tag.fp{{background:#5a4a1f;color:#f0e09b;}}
</style></head>
<body>
<h1>Qwen2.5-0.5B · 三种 loss 模式 SFT 前后 raw 回复对比</h1>
<div class="sub">模型：{BASE_MODEL}（0.5B）。第一列=SFT 前（原始权重，停不下来）；后三列=三种 loss 模式 SFT 后。同一批测试题，RAW 原样渲染，绿/红竖条=对错。</div>
<table>
  <thead><tr>
    <th>题目</th>
    <th><span class="tag b">SFT 前（原始权重）</span></th>
    <th><span class="tag a">answer_only</span></th>
    <th><span class="tag f">full</span></th>
    <th><span class="tag fp">full_plus_answer</span></th>
  </tr></thead>
  <tbody>
  {cards}
  </tbody>
</table>
</body></html>"""

with open(OUT_HTML, "w") as f:
    f.write(page)
print("written", OUT_HTML)
