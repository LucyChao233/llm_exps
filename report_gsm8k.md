# Qwen2.5-0.5B · 三种 loss 模式 + GRPO 在 GSM8K(难) vs 四则运算(易) 上的对照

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
- `out_gsm8k_{baseline,answer_only,full,full_plus_answer,grpo}/` — 各方案权重与结果
- `gsm8k_bar.png` — GSM8K 五方案柱状图(含 GRPO)
- `loss_vs_difficulty.png` — 难度如何决定 loss 模式重要性
