# 实验报告：SFT Loss 模式与 GRPO Group-Size 对数学推理能力的影响

> 模型：Qwen2.5-0.5B ｜ 数据：GSM8K(难, 多步推理) + 四则运算(易, 2-3位运算) ｜ 评估：exact-match, test 子集 n=300/600

---

## 0. 研究问题

1. **SFT 时 prompt 部分算不算 loss（loss 模式）重不重要？** 主流大模型 SFT 默认屏蔽 prompt（只算 answer loss），这个前提何时成立、何时失效？
2. **GRPO（RL）能否替代或超越 SFT？** 从 base 直接 RL vs SFT 冷启动后再 RL，差别多大？
3. **GRPO 的 group size G 调大有没有用？** 显存和准确率的 trade-off 如何？

---

## 1. 实验设置

### 1.1 三种 SFT Loss 模式

| 模式 | label 定义 | 直觉 |
|---|---|---|
| `answer_only` | 只对答案 token 算 CE，prompt/推理过程全 mask | 主流默认：只教"说什么" |
| `full` | 对整条 assistant 回复（推理链+答案）算 CE | 额外教"怎么想" |
| `full_plus_answer` | `full` 基础上对答案 token 加权 | 兼顾过程与答案强调 |

### 1.2 任务难度梯度

| 任务 | 难度 | 答案结构 | 底座是否有能力 |
|---|---|---|---|
| 四则运算（Qwen 0.5B） | 易 | 单个数值 | ✅ 预训练已会算 |
| 四则运算（MiniMind 26M） | 易 | 单个数值 | ❌ 底座太弱 |
| GSM8K | 难 | 多步推理链 + `#### N` | 🟡 部分能力(22%) |

### 1.3 GRPO 设计

- **奖励**：答案数值正确 → +1.0；含 `####` 格式 → +0.1（verifiable，无 reward model）
- **优势**：组内相对优势 `(r - mean) / std`（无 critic）
- **损失**：clipped PPO surrogate + β·KL(policy‖ref)，β=0.04，lr=1e-6，125 steps
- **起点变量**：base 权重(22%) vs SFT-full 权重(34%)

---

## 2. 核心结果

### 2.1 Loss 模式 × 任务难度（图1a, 图2）

| 方案 | 四则运算(Qwen,易) | 四则运算(MiniMind,易) | GSM8K(难) |
|---|:---:|:---:|:---:|
| baseline | 0% | 0% | 22.0% |
| answer_only | 99.67% | 81.5% | **4.33%** |
| full | 100% | 88.0% | **34.0%** |
| full_plus_answer | 100% | 88.3% | 33.67% |

**发现：**
- **易任务**：三种模式全饱和（Qwen ~100%），loss 模式几乎无差别——底座能力充足时，被 mask 掉的 prompt 信号边际收益≈0。
- **难任务**：模式间拉开近 30 个百分点。`full`(34%) ≫ `answer_only`(4.33%)。
- **answer_only 在难任务上"负优化"**：4.33% **甚至低于不训练的 baseline(22%)**。只监督最终数字 → 模型记住表面映射、丧失推理能力，破坏了底座原有的部分能力。

### 2.2 GSM8K 全方法对比（图1b, 图5）

| 方案 | 范式 | 起点 | GSM8K |
|---|---|---|:---:|
| baseline | — | base | 22.0% |
| answer_only | SFT | base | 4.33% |
| full | SFT | base | **34.0%** |
| full_plus_answer | SFT | base | 33.67% |
| GRPO (base) | RL | base(22%) | 22.67% |
| GRPO (SFT) | RL | SFT-full(34%) | 34.33% |

**发现：**
- **SFT `full` 是能力天花板**（34%），远超 baseline(22%) 和 answer_only(4.33%)。
- **GRPO 从 base 直接 RL ≈ baseline**（22.67%）：弱底座极少自发产出正确多步推理，组内采样常全错（advantage=0），无梯度信号，RL 无法自举推理。
- **GRPO 从 SFT 起步 ≈ SFT-full**（34.33%）：RL 在已有能力上打磨，但净增益≈0。

### 2.3 GRPO Group-Size 消融（图1c/d, 图3）

| G | rollouts/step | GRPO from base | GRPO from SFT | 峰值显存 |
|---|---|:---:|:---:|:---:|
| 4 | 16 | 22.67% | 34.33% | ~16-20 GB |
| 10 | 40 | 23.00% | 31.67% | ~42 GB |
| 20 | 80 | 24.00% | 33.00% | ~65 GB |

**发现：**
- **准确率：G 几乎不影响结果。** base 起点 +1.3 点（22.67→24.0），SFT 起点 ±1.3 点（均在 300 样本噪声内）。两种起点下 G=4→20 都没拉开差距。
- **显存：随 G 近线性增长**（约 1 GB/rollout）。G=20 unchunked 需 ~78GB（OOM 80GB 卡），必须分块。
- **大 G 的显存代价远大于准确率收益**：花 4 倍显存（16→65GB）换 ≤1.3 点提升，极不划算。

---

## 3. 能力从哪来？（图4）

```
base(22%) ──SFT full──> 34% ──GRPO──> ~34% (无增益)
        能力注入 +12pt          天花板封顶
```

- **SFT（模仿推理链）是能力注入器**：22% → 34%，+12 个点。
- **GRPO（RL）不是能力注入器**：无论从 base 还是 SFT 起、无论 G=4 还是 20，都突破不了 SFT 设定的天花板。
- 在 0.5B + 125 步的设定下，RL 的边际收益≈0。

---

## 4. 机制解释

### 4.1 为什么 answer_only 在难任务上会"负优化"？

| | 易任务（四则运算） | 难任务（GSM8K） |
|---|---|---|
| 题面→答案 | 简单可记忆映射 | 需多步推理，不可直接记忆 |
| 是否需要过程 | 不需要 | **必须** |
| answer_only | 背下运算规律，泛化好 → 99.67% | 抽走推理脚手架，退化为背样本 → 4.33% |

`answer_only` 把 loss 全压在 `#### N` 几个 token 上，训练 loss 降到 ~0（背下答案），但测试题面没见过、无推理链支撑 → 精度崩塌，甚至**压制了底座原有的瞎推理能力**，所以 < baseline。

### 4.2 为什么 GRPO 从 base 起步没用？

GRPO 靠"组内有对有错"产生 advantage 信号。但 base 模型在 GSM8K 上只有 22% 正确率，组内 G=4 个采样**常常全错** → std=0 → advantage=0 → 无梯度。即便 G=20 采样 80 条，多数组仍全错。**探索稀疏是根本瓶颈**，增大 G 只是治标。

### 4.3 为什么 GRPO 从 SFT 起步也没提升？

SFT-full 已把能力拉到 34%（接近此规模+数据量的上限）。GRPO 的 KL 惩罚（β=0.04，ref=SFT）把策略拉在 SFT 附近，125 步 RL 不足以发现新的推理模式。**能力天花板由 SFT 设定，RL 只能微调不能破局。**

---

## 5. 结论

1. **Loss 模式的重要性由任务难度决定**：易任务（底座能力足）三种模式全饱和，屏蔽 prompt 的主流做法成立；难任务（需推理）必须用 `full`（算推理过程），`answer_only` 不仅差还会负优化。
2. **能力来自 SFT（模仿），不来自 RL（采样规模）**：SFT `full` 把 22%→34%；GRPO 无论起点和 G 都突破不了这个天花板。
3. **GRPO group size 是低性价比旋钮**：G=4→20 准确率几乎不变（±1.3 点），显存却线性翻 4 倍；大 G 的代价远大于收益。
4. **主流"先 SFT 再 RL"范式得到印证**：RL 是在 SFT 注入的能力上做偏好打磨，而非从零自举能力。弱底座直接 RL 会因探索稀疏而停滞。

### 适用边界总结

| 主流做法 | 成立条件 | 失效条件 |
|---|---|---|
| SFT 屏蔽 prompt（answer_only） | 底座强、任务简单、无需推理 | 需多步推理的难任务（会负优化） |
| GRPO 直接 RL（无 SFT） | 底座已具备能力（如大模型） | 弱底座（探索稀疏，停滞在 baseline） |
| 增大 group size G | — | 准确率收益≈0，显存线性暴涨 |

---

## 6. 实验产物

### 脚本（`scripts/`）
- `scripts/train_qwen_gsm8k.py` — GSM8K 三种 SFT loss + baseline
- `scripts/train_qwen_grpo.py` — GRPO（verifiable reward + group advantage + KL），支持 `--init_model` warm-start、`--G`、`--chunk`
- `scripts/gen_final_report.py` — 本报告与全部图表生成

### 图表（`reports/`）
- `reports/fig_main_panels.png` — 主图（2×2：loss×难度 / GSM8K全方法 / G准确率 / G显存）
- `reports/fig_negative_optimization.png` — answer_only 负优化（易vs难）
- `reports/fig_grpo_groupsize_tradeoff.png` — GRPO group-size：准确率平+显存线性
- `reports/fig_capability_ceiling.png` — 能力天花板：SFT注入，GRPO不破
- `reports/fig_all_methods_taxonomy.png` — 全方法横向分类对比

### 权重与结果（`results/`）
- `results/out_gsm8k_{baseline,answer_only,full,full_plus_answer}/` — SFT 各方案
- `results/out_gsm8k_grpo/` — GRPO from base (G=4)
- `results/out_gsm8k_grpo_{g10,g20}/` — GRPO from base (G=10,20)
- `results/out_grpo_sft_{g4,g10,g20}/` — GRPO from SFT-full (G=4,10,20)

### 数据
- `gsm8k/` — GSM8K 数据集（openai/gsm8k, parquet）
