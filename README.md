# LLM 实验仓库

本仓库包含两类实验：
1. **GSM8K 数学推理**（SFT / GRPO）— 探究 loss 模式与 group-size 对数学能力的影响
2. **Agent RL（verl-agent）**— 在交互式环境中用 RL 训练 LLM Agent

---

## 目录结构

```
├── README.md                    # 本文件
├── qwen_math_exp/               # GSM8K 数学推理实验（详见下方）
├── verl_agent_exps/             # verl-agent Agent RL 实验
│   ├── TROUBLESHOOTING.md       # 踩坑记录（10 个关键问题与解决方案）
│   ├── sft_analysis_report.html # SFT 分析报告（原始 vs 微调对比）
│   ├── sft_comparison.html      # 模型生成 vs 标准答案逐样本对比
│   ├── fig_alfworld_sft_loss.png # ALFWorld SFT loss 曲线
│   ├── *.sh / *.py              # 实验脚本
│   └── ...
├── scripts/                     # GSM8K 实验脚本
├── reports/                     # GSM8K 实验报告
├── results/                     # GSM8K 实验结果
└── logs/                        # 运行日志
```

---

## Part 1: GSM8K 数学推理实验

探究 **SFT 的 loss 模式** 与 **GRPO（RL）的 group-size** 对大语言模型数学推理能力的影响，
覆盖 **Qwen2.5-0.5B**（小模型、能力受限）与 **Qwen3-VL-8B-Instruct**（强模型、零样本已很强）两个尺度。

核心结论：**能力来自 SFT（模仿推理过程），而非 RL（采样规模）**——
GRPO 无论起点（base / SFT）和 group-size（G=4/10/20）都突破不了 SFT 设定的能力天花板。

### 环境与依赖

```bash
pip install torch transformers pandas matplotlib numpy
```

| 资源 | 来源 | 说明 |
|---|---|---|
| GSM8K | `openai/gsm8k`（parquet） | 放入 `gsm8k/` |
| Qwen2.5-0.5B | HF `Qwen/Qwen2.5-0.5B` | 0.5B 实验基座 |
| Qwen3-VL-8B-Instruct | HF `Qwen/Qwen3-VL-8B-Instruct` | 8B 实验基座 |

### 使用方法

```bash
# SFT
python scripts/train_qwen_gsm8k.py --loss_mode full --model_path Qwen2.5-0.5B

# GRPO
python scripts/train_qwen_grpo.py --init_model results/out_xxx/model --G 4

# 8B 流水线
bash scripts/run_8b_pipeline.sh
```

### 实验结果

**0.5B GSM8K**：

| 方案 | GSM8K |
|---|:---:|
| baseline | 22.0% |
| SFT full | **34.0%** |
| GRPO (base) | 22.67% |
| GRPO (SFT) | 34.33% |

**8B GSM8K**：

| 方法 | GSM8K |
|---|---|
| Baseline（零样本） | **92.33%** |
| SFT full | 85.67% |
| GRPO-from-base | **92.67%** |

---

## Part 2: Agent RL 实验（verl-agent）

在 **verl-agent** 框架下，用 RL（GRPO）训练 LLM Agent 在交互式环境中完成任务。
覆盖两个环境：**Sokoban**（视觉推箱子）和 **ALFWorld**（文本家务助手）。

### 环境

| 环境 | 类型 | 模型 | 说明 |
|------|------|------|------|
| Sokoban | 视觉游戏 | Qwen3-VL-4B/8B | 推箱子，6×6 房间，1 个箱子 |
| ALFWorld | 文本交互 | Qwen3-8B | 家务任务，纯文本模式 |

### Sokoban 结果

| 实验 | 模型 | success_rate | 说明 |
|------|------|:---:|------|
| Baseline | Qwen3-VL-8B | 21.1% | 零样本 |
| Baseline | Qwen3-VL-4B | 17.2% | 零样本 |
| Baseline + GRPO | Qwen3-VL-4B | **23.4%** | +6.2% 提升 |

### ALFWorld SFT 结果

| 指标 | 原始模型 | SFT 微调后 | 提升 |
|------|:---:|:---:|:---:|
| 输出含 `<action>` 标签 | 0% | 100% | +100% |
| 标签内模糊匹配(≥50%词重叠) | 0% | 71.5% | +71.5% |
| 全文模糊匹配(不看格式) | 87% | 100% | +13% |
| 生成文本 vs 标准 action | 70% | 86% | +16% |

> SFT 数据：ALFWorld 2000 条 expert 轨迹，11364 个 step-level 训练样本。训练 3 epochs，loss 从 2.99 降到 0.17（18 倍）。
> 详细分析见 `verl_agent_exps/sft_analysis_report.html`。

### 踩坑记录

见 `verl_agent_exps/TROUBLESHOOTING.md`，涵盖 10 个关键问题：
- flash-attn 离线编译
- vllm 视觉注意力后端
- NCCL 死锁
- FSDP + vllm hybrid engine OOM
- FSDP 默认 float32
- optimizer.step OOM
- 图像 token/feature 不匹配
- 共享 GPU 抢占
- Sokoban 环境参数
- Hydra 配置语法

---

## 已知问题 / 后续

- **8B SFT 掉点已确诊**：SFT 把强模型分布往 GSM8K 风格拉偏，GRPO-from-base 保住 92.67%
- **ALFWorld GRPO 待跑**：SFT checkpoint 已就绪（`checkpoints/sft_qwen3_8b_alfworld/`），脚本已准备（`verl_agent_exps/run_alfworld_grpo.sh`），需要双卡 GPU
