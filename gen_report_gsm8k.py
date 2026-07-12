"""汇总 GSM8K 实验，并与四则运算实验对照，生成报告与图。"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "."
# 数据 (统一 test 子集: Qwen GSM8K n=300, Qwen/MiniMind 四则运算 n=600)
gsm8k = {"baseline": 0.2200, "answer_only": 0.0433, "full": 0.3400, "full_plus_answer": 0.3367, "grpo": 0.2267}
arith_qwen = {"baseline": 0.0, "answer_only": 0.9967, "full": 1.0, "full_plus_answer": 1.0}
arith_mm = {"baseline": 0.0, "answer_only": 0.815, "full": 0.880, "full_plus_answer": 0.883}

labels = ["baseline", "answer_only", "full", "full_plus_answer", "grpo"]
colors = ["#7f8c8d", "#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]

# ---- 图1: GSM8K 四模式柱状 ----
fig, ax = plt.subplots(figsize=(7, 4.5))
vals = [gsm8k[k] * 100 for k in labels]
bars = ax.bar(labels, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(0, 40)
ax.set_ylabel("GSM8K exact-match (%)")
ax.set_title("Qwen2.5-0.5B on GSM8K: loss-mode + GRPO comparison (n=300)")
ax.axhline(gsm8k["baseline"] * 100, ls="--", color="#7f8c8d", lw=1)
# 标注 GRPO 为 RL (非 SFT)
ax.text(4, gsm8k["grpo"] * 100 + 0.8, "(RL)", ha="center", fontsize=9, color="#9b59b6")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p1 = os.path.join(OUT, "gsm8k_bar.png")
plt.savefig(p1, dpi=130)
plt.close()

# ---- 图2: 难度决定差距 (answer_only vs full on two tasks) ----
fig, ax = plt.subplots(figsize=(7, 4.5))
tasks = ["Arithmetic (easy)", "GSM8K (hard)"]
ao = [arith_qwen["answer_only"] * 100, gsm8k["answer_only"] * 100]
fl = [arith_qwen["full"] * 100, gsm8k["full"] * 100]
bl = [arith_qwen["baseline"] * 100, gsm8k["baseline"] * 100]
x = range(len(tasks))
w = 0.26
ax.bar([i - w for i in x], bl, w, label="baseline", color="#7f8c8d")
ax.bar([i for i in x], ao, w, label="answer_only", color="#e74c3c")
ax.bar([i + w for i in x], fl, w, label="full", color="#2ecc71")
ax.set_xticks(list(x)); ax.set_xticklabels(tasks)
ax.set_ylabel("exact-match (%)")
ax.set_title("Task difficulty decides how much loss-mode matters")
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 115)
for i in x:
    ax.text(i - w, bl[i] + 1, f"{bl[i]:.0f}", ha="center", fontsize=9)
    ax.text(i, ao[i] + 1, f"{ao[i]:.0f}", ha="center", fontsize=9)
    ax.text(i + w, fl[i] + 1, f"{fl[i]:.0f}", ha="center", fontsize=9)
plt.tight_layout()
p2 = os.path.join(OUT, "loss_vs_difficulty.png")
plt.savefig(p2, dpi=130)
plt.close()

# ---- 报告 ----
md = f"""# Qwen2.5-0.5B · 三种 loss 模式 + GRPO 在 GSM8K(难) vs 四则运算(易) 上的对照

## 1. GSM8K 结果 (test 子集 n=300)

| 方案 | exact-match | 范式 | 说明 |
|------|:---:|:---:|------|
| baseline (未训练) | **22.0%** | — | 0.5B 有"部分能力"，能蒙对约 1/5 |
| answer_only (只算 `#### N`) | **4.33%** | SFT | 比不训练还差！只会吐数字、不会推理 |
| full (全序列 CE) | **34.0%** | SFT | 最优，学到了完整推理链 |
| full_plus_answer (加权答案) | **33.67%** | SFT | 与 full 几乎持平 |
| **GRPO (base 直接 RL, 无 SFT)** | **22.67%** | RL | ≈baseline，RL 无法自举出推理能力 |

**关键差距：**
- SFT `full` 比 `answer_only` 高 ~30 个百分点；`answer_only` 甚至低于 baseline。
- **GRPO(22.67%) ≈ baseline(22.0%)，远低于 SFT `full`(34.0%)** —— 从弱底座直接做 RL，没有 SFT 注入推理链作冷启动，奖励信号过于稀疏，策略基本不动。

## 2. GRPO vs SFT：为什么 RL 没能提升？

- **探索稀疏**：base 模型很少自发产出正确的多步推理，group 内 G=4 个采样常常全错(advantage=0)，没有梯度信号去"发现"推理链。
- **KL 惩罚(正确符号)拉住策略**：修正 KL 符号后 beta=0.04 的惩罚生效，防止策略漂移——但在没有 SFT 冷启动时，也同时压制了它探索新行为的空间。
- **对照结论**：这正是主流 RLHF/GRPO 流程**先 SFT 再 RL** 的原因——RL 是在 SFT 注入的能力基础上做"偏好对齐/打磨"，而非从零自举能力。SFT `full`(34%) 才是这里的能力注入器。

## 3. 与四则运算实验对照

| 方案 | GSM8K(难) | 四则运算(Qwen,易) | 四则运算(MiniMind,易) |
|------|:---:|:---:|:---:|
| baseline | 22.0% | 0% | 0% |
| answer_only | 4.33% | 99.67% | 81.5% |
| full | 34.0% | 100% | 88.0% |
| full_plus_answer | 33.67% | 100% | 88.3% |
| grpo (RL) | 22.67% | — | — |

## 4. 结论

- **任务越难、越需要多步推理，loss 模式越重要。** GSM8K 上三种 SFT 模式拉开近 30 点；四则运算上模型能力充足，三种全饱和。
- **answer_only 在难任务上会"负优化"**：只监督最终数字，模型记住表面映射却丧失推理能力，精度(4.33%)甚至低于不训练(22%)。
- **full（算推理过程）是难任务的最优解**：把推理链当监督信号，模型学会"逐步推导→得数"，泛化最好。
- **GRPO 从弱底座直接 RL 无法自举能力**（22.67%≈baseline）：RL 需要正确的推理样本作为探索起点，这正是 SFT `full` 提供的。主流"先 SFT 再 RL"的范式在此得到印证。
- 这与前面"信号量假说"一致：难任务下被 answer_only 掩码掉的推理 token 携带了关键监督；简单任务下这些信号边际收益趋于零。

## 5. 产物

- `train_qwen_gsm8k.py` — GSM8K 三种 loss + baseline 训练/评估脚本
- `train_qwen_grpo.py` — GRPO (verifiable reward + group advantage + KL) 脚本
- `out_gsm8k_{{baseline,answer_only,full,full_plus_answer,grpo}}/` — 各方案权重与结果
- `gsm8k_bar.png` — GSM8K 五方案柱状图(含 GRPO)
- `loss_vs_difficulty.png` — 难度如何决定 loss 模式重要性
"""
with open(os.path.join(OUT, "report_gsm8k.md"), "w") as f:
    f.write(md)
print("written:", p1, p2, "report_gsm8k.md")
print("gsm8k:", {k: round(v * 100, 2) for k, v in gsm8k.items()})
