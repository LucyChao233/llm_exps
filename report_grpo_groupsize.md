# GRPO Group-Size 消融: base 起点 vs SFT 冷启动起点

## 设置
- 模型: Qwen2.5-0.5B
- 数据: GSM8K, n_prompts=500, batch=4, gen=200, 125 steps, lr=1e-6, beta=0.04
- 变量1: 起点 = base 权重(22%) vs SFT-full 权重(34%)
- 变量2: group size G ∈ {4, 10, 20}
- 评估: GSM8K test 子集 n=300 (greedy)

## 结果

### 准确率

| G | GRPO from base (22%) | GRPO from SFT-full (34%) |
|---|:---:|:---:|
| 4  | 22.67% | **34.33%** |
| 10 | 23.00% | 31.67% |
| 20 | 24.00% | 33.00% |

### 训练峰值显存

| G | from base | from SFT-full |
|---|:---:|:---:|
| 4  | 16.2 GB | 19.9 GB |
| 10 | 42.4 GB | 42.4 GB |
| 20 | 64.6 GB | 64.6 GB |

> 显存由 G (rollouts/step) 决定, 与起点无关; G=4 时 SFT-warm 略高 (生成更长推理链)。

## 核心发现

### 1. SFT 冷启动是分水岭, G 不是
- **from base**: 三种 G 都卡在 22-24% (≈baseline), RL 无法自举推理
- **from SFT-full**: 三种 G 都在 31-34% (≈SFT-full), RL 在已有能力上打磨
- **G=4→20 在两种起点下都没拉开**: base +1.3 点, SFT -1.3~+0.3 点 (均在 300 样本噪声内)
- 结论: **能力天花板由 SFT 决定, G 只是 RL 采样效率的微调旋钮, 突破不了天花板**

### 2. SFT+GRPO 几乎没超过 SFT-full
- G=4: 34.33% vs SFT-full 34.0% (+0.3, 噪声内)
- G=10: 31.67% (-2.3, 略退)
- G=20: 33.00% (-1.0, 略退)
- 125 步 RL + beta=0.04 KL(相对 SFT) 把策略拉在 SFT 附近, 净增益≈0; 大 G 并未带来额外提升

### 3. 显存代价随 G 线性增长, 与起点无关
- G=4→10→20: ~16/42/65 GB (约 1 GB/rollout)
- G=20 unchunked 需 ~78GB (OOM 80GB 卡), 需分块
- **大 G 的显存代价远大于其准确率收益**

## 与之前实验的全景对照

| 方案 | 起点 | GSM8K |
|---|---|:---:|
| baseline | base | 22.0% |
| GRPO G=4/10/20 | base | 22.7/23.0/24.0% |
| SFT full | base→SFT | 34.0% |
| GRPO G=4/10/20 | SFT-full | 34.3/31.7/33.0% |

**一句话**: SFT 把 22%→34% (能力注入); RL(GRPO) 无论从 base 还是 SFT 起、无论 G=4 还是 20, 都突破不了这个天花板 — 在 0.5B + 125 步的设定下, RL 的边际收益≈0, 显存却随 G 线性暴涨。能力来自 SFT, 不来自 RL 的采样规模。

## 产物
- `grpo_groupsize_base_vs_sft.png` — 准确率: base vs SFT-warm 跨 G
- `grpo_groupsize_memory.png` — 显存 vs G
- `out_grpo_sft_{g4,g10,g20}/` — SFT-warm GRPO 各 G 权重与结果
