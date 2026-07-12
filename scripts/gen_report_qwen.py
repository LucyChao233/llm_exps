"""生成 Qwen vs MiniMind 三种 loss 对比报告 (图 + markdown)。"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MINI = os.path.abspath(os.path.join(HERE, "..", "MiniMind", "exp_loss_compare"))

MODES = ["answer_only", "full", "full_plus_answer"]
LABELS = ["answer_only\n(只算答案)", "full\n(全序列CE)", "full_plus_answer\n(全序列+答案加权)"]


def load(base, m):
    try:
        return json.load(open(os.path.join(base, f"out_{m}", "result.json")))["metrics"]["exact_match"] * 100
    except Exception:
        return None


qwen_root = os.path.join(HERE, "..", "results")
qwen = [load(qwen_root, m) for m in MODES]
mini = [load(MINI, m) for m in MODES]

# 图: 并排柱状
fig, ax = plt.subplots(figsize=(9, 5.2))
x = range(len(MODES))
w = 0.36
b1 = ax.bar([i - w/2 for i in x], mini, w, label="MiniMind-26M (能力注入)", color="#e07a5f")
b2 = ax.bar([i + w/2 for i in x], qwen, w, label="Qwen2.5-0.5B (格式对齐)", color="#3d5a80")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width()/2, b.get_height()),
                    ha="center", va="bottom", fontsize=10)
ax.set_xticks(list(x)); ax.set_xticklabels(LABELS, fontsize=10)
ax.set_ylabel("Test Exact Match (%)"); ax.set_ylim(0, 108)
ax.set_title("Three SFT Loss Modes: MiniMind-26M vs Qwen2.5-0.5B")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
out_png = os.path.join(HERE, "..", "reports", "qwen_vs_minimind.png")
plt.savefig(out_png, dpi=130)
print("saved", out_png)

# markdown
md = f"""# 三种 SFT Loss 模式对比: MiniMind-26M vs Qwen2.5-0.5B

同一数学数据集 (2-3 位四则运算, 20k 训练 / 600 测试), 同口径评估 (精确匹配)。
每个方案从各自的预训练权重独立加载, 仅 loss 计算方式不同。

| 方案 | MiniMind-26M | Qwen2.5-0.5B |
|------|:---:|:---:|
| baseline (未训练) | 0.0% (输出乱码, 不会算) | 0.0% (会算但停不下来) |
| answer_only (只算答案) | {mini[0]:.1f}% | {qwen[0]:.1f}% |
| full (全序列 CE) | {mini[1]:.1f}% | {qwen[1]:.1f}% |
| full_plus_answer (全序列+答案加权) | {mini[2]:.1f}% | {qwen[2]:.1f}% |

## 核心结论

1. **两个 baseline 都是 0%, 但原因完全不同**:
   - MiniMind 输出乱码, **根本不具备算术能力** -> SFT 在做**能力注入**。
   - Qwen 每题都算对, 只是**停不下来 / 格式没对齐** -> SFT 只需**格式对齐**。

2. **模型能力决定了 loss 模式是否重要**:
   - MiniMind (能力不足): `full` (88%) 明显优于 `answer_only` (81.5%), 差 6.5 个点。
     因为对 prompt 也算 loss = 更密集的监督, 帮小模型"补预训练的课"。
   - Qwen (能力充足): 三种模式全部 ~100%, `answer_only` 与 `full` 几乎无差别。
     因为能力已具备, SFT 只是浅层对齐, prompt loss 的边际收益趋近于零。

3. **这解释了为什么主流大模型 SFT 默认屏蔽 prompt (answer_only)**:
   当底座足够强、SFT 只做对齐时, `answer_only` 就够了, 还能避免模型去学生成用户输入。
   而 `full` 的优势只在"底座弱 / 微调实际承担能力注入"时才显现。

![对比图](qwen_vs_minimind.png)
"""
open(os.path.join(HERE, "..", "reports", "report_qwen_vs_minimind.md"), "w", encoding="utf-8").write(md)
print("saved report_qwen_vs_minimind.md")
