"""综合实验报告: loss-mode(SFT) × task-difficulty × GRPO group-size.
生成 5 张图 + 1 份 markdown 报告。图用英文标签(避免中文字体缺字), 报告用中文。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11,
                     "figure.dpi": 130, "savefig.bbox": "tight"})

# ===== 数据 =====
# SFT loss modes (4 种) × 3 个任务设置
modes = ["baseline", "answer_only", "full", "full_plus_answer"]
MCOL = {"baseline": "#95a5a6", "answer_only": "#e74c3c", "full": "#2ecc71", "full_plus_answer": "#3498db"}

arith_qwen = {"baseline": 0.0, "answer_only": 99.67, "full": 100.0, "full_plus_answer": 100.0}
arith_mm    = {"baseline": 0.0, "answer_only": 81.5,  "full": 88.0,  "full_plus_answer": 88.33}
gsm8k       = {"baseline": 22.0, "answer_only": 4.33, "full": 34.0, "full_plus_answer": 33.67}

# GRPO group-size (base 起点)
G = [4, 10, 20]
grpo_base_acc = [22.67, 23.00, 24.00]
grpo_sft_acc  = [34.33, 31.67, 33.00]
grpo_base_mem = [16.18, 42.36, 64.64]
grpo_sft_mem  = [19.94, 42.35, 64.57]

BASELINE = 22.0
SFT_FULL = 34.0

OUT = "."

# =====================================================================
# Fig 1: HERO 2x2 multi-panel
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

# (a) loss mode × task difficulty
ax = axes[0, 0]
tasks = ["Arithmetic\n(Qwen, easy)", "Arithmetic\n(MiniMind, easy)", "GSM8K\n(hard)"]
data = [arith_qwen, arith_mm, gsm8k]
x = np.arange(len(tasks)); w = 0.2
for i, m in enumerate(modes):
    vals = [d[m] for d in data]
    ax.bar(x + (i - 1.5) * w, vals, w, label=m, color=MCOL[m])
ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=9.5)
ax.set_ylabel("exact-match (%)"); ax.set_ylim(0, 115)
ax.set_title("(a) Loss mode matters only on hard tasks")
ax.legend(fontsize=8.5, ncol=2, loc="upper center")
ax.grid(axis="y", alpha=0.3)

# (b) GSM8K all methods
ax = axes[0, 1]
allm = ["baseline", "answer_only", "full", "full_plus_answer", "GRPO\n(from base)", "GRPO\n(from SFT)"]
allv = [22.0, 4.33, 34.0, 33.67, 22.67, 34.33]
allc = ["#95a5a6", "#e74c3c", "#2ecc71", "#3498db", "#e67e22", "#9b59b6"]
bars = ax.bar(allm, allv, color=allc)
for b, v in zip(bars, allv):
    ax.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
ax.axhline(22.0, ls=":", color="#95a5a6", lw=1)
ax.axhline(34.0, ls=":", color="#2ecc71", lw=1)
ax.set_ylim(0, 42); ax.set_ylabel("GSM8K exact-match (%)")
ax.set_title("(b) GSM8K: SFT-full wins; GRPO can't bootstrap from base")
ax.grid(axis="y", alpha=0.3)

# (c) GRPO group size: accuracy
ax = axes[1, 0]
ax.plot(G, grpo_base_acc, "o-", color="#e67e22", lw=2.2, ms=9, label="GRPO from base (22%)")
ax.plot(G, grpo_sft_acc, "s-", color="#9b59b6", lw=2.2, ms=9, label="GRPO from SFT-full (34%)")
ax.axhline(BASELINE, ls=":", color="#e67e22", lw=1.2, alpha=0.7)
ax.axhline(SFT_FULL, ls=":", color="#9b59b6", lw=1.2, alpha=0.7)
ax.fill_between([3, 21], 32.5, 35.5, color="#9b59b6", alpha=0.08)
ax.fill_between([3, 21], 20.5, 25.5, color="#e67e22", alpha=0.08)
for x_, y in zip(G, grpo_base_acc):
    ax.text(x_, y - 1.8, f"{y:.1f}", ha="center", fontsize=8.5, color="#e67e22")
for x_, y in zip(G, grpo_sft_acc):
    ax.text(x_, y + 0.8, f"{y:.1f}", ha="center", fontsize=8.5, color="#9b59b6")
ax.set_xlabel("group size  G"); ax.set_ylabel("GSM8K exact-match (%)")
ax.set_xticks(G); ax.set_ylim(18, 38)
ax.set_title("(c) Group size doesn't break the capability ceiling")
ax.legend(fontsize=8.5, loc="center right")
ax.grid(axis="y", alpha=0.3)

# (d) GRPO memory vs G
ax = axes[1, 1]
ax.plot(G, grpo_base_mem, "o-", color="#7f8c8d", lw=2.2, ms=9, label="from base")
ax.plot(G, grpo_sft_mem, "s--", color="#3498db", lw=2.2, ms=9, label="from SFT-full")
ax.axhline(80, ls=":", color="#c0392b", lw=1.2)
ax.text(4, 81, "80GB single-GPU limit", fontsize=8, color="#c0392b")
for x_, y in zip(G, grpo_base_mem):
    ax.text(x_, y + 2, f"{y:.0f}GB", ha="center", fontsize=8.5, color="#7f8c8d")
ax.set_xlabel("group size  G"); ax.set_ylabel("training peak GPU memory (GB)")
ax.set_xticks(G); ax.set_ylim(0, 88)
ax.set_title("(d) Memory scales linearly with G; gain does not")
ax.legend(fontsize=8.5)
ax.grid(axis="y", alpha=0.3)

fig.suptitle("Qwen2.5-0.5B: Loss-Mode (SFT) & GRPO Group-Size Study on GSM8K vs Arithmetic",
             fontsize=14, fontweight="bold", y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_main_panels.png"))
plt.close()

# =====================================================================
# Fig 2: "negative optimization" — answer_only vs baseline, easy vs hard
# =====================================================================
fig, ax = plt.subplots(figsize=(7.5, 4.8))
cats = ["Arithmetic (Qwen)", "Arithmetic (MiniMind)", "GSM8K (hard)"]
bl = [0.0, 0.0, 22.0]
ao = [99.67, 81.5, 4.33]
x = np.arange(len(cats)); w = 0.36
b1 = ax.bar(x - w/2, bl, w, label="baseline (no train)", color="#95a5a6")
b2 = ax.bar(x + w/2, ao, w, label="answer_only (SFT)", color="#e74c3c")
for b, v in zip(b1, bl):
    ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9)
for b, v in zip(b2, ao):
    ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold", color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set_ylabel("exact-match (%)"); ax.set_ylim(0, 115)
ax.set_title("answer_only 'negative optimization': helps on easy, catastrophic on hard")
ax.legend()
ax.grid(axis="y", alpha=0.3)
# 标注 GSM8K 上 answer_only < baseline
ax.annotate("answer_only(4.3%) < baseline(22%)!\nstripping reasoning = destructive",
            xy=(2 + w/2, 4.33), xytext=(1.0, 55),
            fontsize=9, color="#c0392b",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_negative_optimization.png"))
plt.close()

# =====================================================================
# Fig 3: GRPO group-size: accuracy + memory (dual axis, base vs sft)
# =====================================================================
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(G, grpo_base_acc, "o-", color="#e67e22", lw=2.2, ms=9, label="base GRPO acc")
ax1.plot(G, grpo_sft_acc, "s-", color="#9b59b6", lw=2.2, ms=9, label="SFT-warm GRPO acc")
ax1.axhline(BASELINE, ls=":", color="#e67e22", lw=1, alpha=0.6)
ax1.axhline(SFT_FULL, ls=":", color="#9b59b6", lw=1, alpha=0.6)
ax1.set_xlabel("group size  G"); ax1.set_ylabel("GSM8K exact-match (%)", color="#333")
ax1.set_xticks(G); ax1.set_ylim(18, 40)
ax1.tick_params(axis="y")

ax2 = ax1.twinx()
ax2.plot(G, grpo_sft_mem, "^--", color="#c0392b", lw=1.8, ms=8, label="peak GPU memory")
ax2.set_ylabel("peak GPU memory (GB)", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax2.set_ylim(0, 85)
for x_, y in zip(G, grpo_sft_mem):
    ax2.text(x_, y + 3, f"{y:.0f}", ha="center", fontsize=8.5, color="#c0392b")

lines1, lab1 = ax1.get_legend_handles_labels()
lines2, lab2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, lab1 + lab2, fontsize=8.5, loc="upper left")
ax1.set_title("GRPO group-size: accuracy flat, memory linear\n(capability ceiling set by SFT, not by G)")
ax1.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_grpo_groupsize_tradeoff.png"))
plt.close()

# =====================================================================
# Fig 4: capability ceiling — waterfall
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 4.8))
stages = ["base\n(no train)", "SFT full\n(imitation)", "SFT + GRPO\n(G=4..20)"]
vals = [22.0, 34.0, 34.0]
colors = ["#95a5a6", "#2ecc71", "#9b59b6"]
bars = ax.bar(stages, vals, color=colors, width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.7, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
# 箭头: SFT 注入
ax.annotate("", xy=(1, 34), xytext=(1, 23.5),
            arrowprops=dict(arrowstyle="->", color="#27ae60", lw=2.5))
ax.text(1.32, 28.5, "SFT injects\n+12 pts", fontsize=10, color="#27ae60", fontweight="bold")
# 箭头: GRPO 无增益
ax.annotate("", xy=(2, 34.2), xytext=(1.45, 34.2),
            arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=2.5))
ax.text(1.72, 36.2, "GRPO ~0", fontsize=10, color="#7f8c8d", fontweight="bold")
ax.axhline(34, ls=":", color="#2ecc71", lw=1, alpha=0.5)
ax.text(0.0, 35.0, "capability ceiling (set by SFT)", fontsize=9, color="#27ae60")
ax.set_ylim(0, 42); ax.set_ylabel("GSM8K exact-match (%)")
ax.set_title("Where does capability come from?  SFT (imitation), not RL sampling")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_capability_ceiling.png"))
plt.close()

# =====================================================================
# Fig 5: full taxonomy — all experiments, sorted, colored by paradigm
# =====================================================================
fig, ax = plt.subplots(figsize=(9, 5.5))
names = ["baseline", "answer_only\n(SFT)", "full\n(SFT)", "full+ans\n(SFT)",
         "GRPO base\nG=4", "GRPO base\nG=10", "GRPO base\nG=20",
         "GRPO SFT\nG=4", "GRPO SFT\nG=10", "GRPO SFT\nG=20"]
vals = [22.0, 4.33, 34.0, 33.67, 22.67, 23.0, 24.0, 34.33, 31.67, 33.0]
cols = (["#95a5a6"] + ["#e74c3c", "#2ecc71", "#3498db"]   # SFT modes
        + ["#e67e22"]*3 + ["#9b59b6"]*3)                  # GRPO base / sft
bars = ax.barh(names, vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(v + 0.4, b.get_y()+b.get_height()/2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
ax.axvline(22.0, ls=":", color="#95a5a6", lw=1)
ax.axvline(34.0, ls=":", color="#2ecc71", lw=1)
ax.set_xlim(0, 42); ax.set_xlabel("GSM8K exact-match (%)")
ax.set_title("All methods on GSM8K (n=300): SFT-full is the ceiling")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_all_methods_taxonomy.png"))
plt.close()

print("figures written:")
for f in ["fig_main_panels.png", "fig_negative_optimization.png",
          "fig_grpo_groupsize_tradeoff.png", "fig_capability_ceiling.png",
          "fig_all_methods_taxonomy.png"]:
    print(" ", f, os.path.getsize(f), "bytes")
