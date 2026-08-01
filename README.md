# LLM 实验仓库

本仓库包含五类实验：
1. **GSM8K 数学推理**（SFT / GRPO）— 探究 loss 模式与 group-size 对数学能力的影响
2. **ChartQA 视觉问答** — VL 模型 SFT 前后的图表理解能力
3. **Qwen3.5 推理数据集 SFT** — ARC + HellaSwag 上的 SFT 与 Prompt 优化
4. **Agent RL（verl-agent）**— 在交互式环境中用 RL 训练 LLM Agent
5. **Emotion Classification** — GoEmotions 多标签情绪分类，7 种长尾策略对比

---

## 目录结构

```
├── README.md                    # 本文件
├── qwen_math_exp/               # 数学推理 + 推理数据集实验
├── emotion_project/             # 情绪分类实验（GoEmotions 多标签）
│   ├── README.md                # 详细说明 + 图表
│   ├── fig_all_7_methods.png    # 7 方法全量对比图
│   ├── fig_cw_vs_noweights.png  # Class Weights vs No Weights
│   └── ...
├── verl_agent_exps/             # verl-agent Agent RL 实验
│   ├── TROUBLESHOOTING.md       # 踩坑记录（10 个关键问题与解决方案）
│   ├── sft_analysis_report.html # SFT 分析报告
│   ├── fig_alfworld_sft_loss.png # ALFWorld SFT loss 曲线
│   └── ...
├── scripts/                     # 实验脚本
├── results/                     # 实验结果
└── logs/                        # 运行日志
```

---

## 实验一：GSM8K 数学推理

探究 **SFT loss 模式** 与 **GRPO（RL）的 group-size** 对数学推理能力的影响，
覆盖 **Qwen2.5-0.5B**、**Qwen3-VL-8B**、**Qwen3-30B-A3B** 三个尺度。

### 0.5B

| 方案 | GSM8K |
|---|:---:|
| baseline | 22.0% |
| SFT full | **34.0%** |
| GRPO (base) | 22.67% |
| GRPO (SFT) | 34.33% |

> 小模型上 SFT 提升显著（+12pp），GRPO 突破不了 SFT 天花板。

### 8B

| 方法 | GSM8K |
|---|:---:|
| Baseline（零样本） | **92.33%** |
| SFT full (lr=1e-5) | 85.67% (-6.7) |
| SFT mild (lr=2e-6) | 87.33% (-5.0) |
| SFT aggressive (lr=1e-4) | ~45% (灾难) |
| GRPO-from-SFT | 85.33% (-7.0) |
| GRPO-from-base | **92.67%** (+0.3) |

> **SFT 损伤强模型的数学能力**（剂量依赖），GRPO-from-base 只奖励答案、不塞模板，保住原性能。

### 30B MoE

| 方法 | GSM8K |
|---|:---:|
| 零样本 | **90.0%** |
| LoRA SFT (2k条, r=16) | 87.2% (-2.8) |

> 即使极轻量 LoRA（2.69% 参数），30B 也掉点。损伤与模型规模正相关。

---

## 实验二：ChartQA 视觉问答

| 模型 | 方法 | ChartQA |
|---|---|---|
| Qwen3-VL-8B | 零样本 | 66.8% |
| Qwen3-VL-8B | LoRA SFT | 68.0% (+1.2) |

> VL 视觉理解比纯文本推理更稳定，**SFT 不掉点**。

---

## 实验三：Qwen3.5 推理数据集 SFT

Qwen3.5 是推理增强模型（thinking mode），零样本多选题 ≈ 随机（25%）。SFT 后学会输出答案。

### ARC + HellaSwag

| 数据集 | 4B 零样本 | 4B LoRA SFT | 9B 零样本 | 9B LoRA SFT |
|---|---|:---:|:---:|:---:|:---:|
| ARC val | 25.4% | 43.1% | — | **91.0%** |
| ARC test | 30.0% | 43.7% | — | **89.3%** |
| HellaSwag val | 25.3% | 77.7% | 23.0% | **83.0%** |

> 9B SFT 远超 4B，规模效应显著。

### Prompt 优化 vs SFT（ARC, 4B）

| 方法 | 准确率 |
|---|---|
| raw | 25.0% |
| direct (要求直接输出) | 38.0% |
| think_then_answer | 23.0% |
| CoT | 20.0% |
| fewshot (3-shot) | 24.0% |
| **LoRA SFT** (299题) | **43.1%** |

> CoT/fewshot 对推理模型有害。**SFT >> Prompt Engineering**。

---

## 实验四：Agent RL（verl-agent）

在 **verl-agent** 框架下，用 RL（GRPO）训练 LLM Agent。

### Sokoban（视觉推箱子）

| 实验 | 模型 | success_rate |
|------|------|:---:|
| Baseline | Qwen3-VL-8B | 21.1% |
| Baseline | Qwen3-VL-4B | 17.2% |
| Baseline + GRPO | Qwen3-VL-4B | **23.4%** (+6.2) |

### ALFWorld（文本家务）

| 指标 | 原始 | SFT 后 |
|------|:---:|:---:|
| 输出含 `<action>` 标签 | 0% | 100% |
| 标签内模糊匹配 | 0% | 71.5% |
| 全文模糊匹配 | 87% | 100% |

> SFT 3 epochs，loss 2.99→0.17。详细见 `verl_agent_exps/sft_analysis_report.html`。

---

## 实验五：Emotion Classification（情绪分类）

在 **GoEmotions**（28 类多标签，43k 样本）上用 **RoBERTa-base** 系统对比 7 种长尾策略。

| 方法 | Micro-F1 | Macro-F1 | 备注 |
|---|---|---|---|
| Focal Loss + 阈值 | 0.598 | **0.533** | 不改数据，最均衡 |
| Sampling + 阈值 | 0.593 | 0.534 | 上采样稀疏类，macro 最优 |
| Mixup + 阈值 | 0.603 | 0.533 | micro 冠军 |
| No Weights（baseline） | 0.580 | 0.430 | 原始 BCE |

> Focal Loss 让 `grief`（96条正例）F1 从 0.00 提升到 0.545。逐类阈值调优对所有方法零成本 +2~+5 macro 点。详见 `emotion_project/README.md`。

---

## 环境与依赖

```bash
pip install torch transformers datasets pandas matplotlib peft
```

| 资源 | 来源 | 说明 |
|---|---|---|
| GSM8K | `openai/gsm8k` | 放入 `gsm8k/` |
| ChartQA | `HuggingFaceM4/ChartQA` | 图表 VQA |
| ARC-Challenge | `allenai/ai2_arc` | 科学推理多选题 |
| HellaSwag | `Rowan/hellaswag` | 常识推理补全 |
| Qwen2.5-0.5B | HF | 0.5B 基座 |
| Qwen3-VL-8B | 本地 `Qwen3-VL-8B-Instruct/` | 8B VL |
| Qwen3.5-4B | 本地 `Qwen3.5-4B/` | 推理模型 |
| Qwen3.5-9B | 本地 `/data2/rec/vlm/Qwen3.5-9B` | 推理模型 |
| Qwen3-30B-A3B | 本地 `/data2/public_model/` | 30B MoE |

---

## 已知问题 / 后续

- **SFT 掉点**：对强指令模型，SFT 会拉偏分布（数学推理↓），但视觉理解和格式化任务不受影响
- **GRPO 有效**：纯文本 RL 能保住甚至略超零样本
- **推理模型零样本弱**：Qwen3.5 不适合直接做多选题，需要 SFT 或 prompt 工程
- **ALFWorld GRPO 待跑**：SFT checkpoint 已就绪，需双卡 GPU
