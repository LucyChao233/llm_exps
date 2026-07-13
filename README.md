# Qwen GSM8K 数学推理实验（SFT / GRPO）

探究 **SFT 的 loss 模式** 与 **GRPO（RL）的 group-size** 对大语言模型数学推理能力的影响，
覆盖 **Qwen2.5-0.5B**（小模型、能力受限）与 **Qwen3-VL-8B-Instruct**（强模型、零样本已很强）两个尺度。

核心结论：**能力来自 SFT（模仿推理过程），而非 RL（采样规模）**——
GRPO 无论起点（base / SFT）和 group-size（G=4/10/20）都突破不了 SFT 设定的能力天花板。

---

## 目录结构

```
qwen_math_exp/
├── README.md                 # 本文件
├── .gitignore                # 排除模型权重(.safetensors/.bin)与数据集(parquet)
├── scripts/                  # 全部实验脚本（训练 / 运行 / 报告生成）
│   ├── train_qwen_gsm8k.py   #   GSM8K 三种 SFT loss 模式 + baseline
│   ├── train_qwen_grpo.py    #   GRPO（verifiable reward + group advantage + KL）
│   ├── train_qwen_loss_compare.py
│   ├── run_8b_pipeline.sh    #   8B 串行流水线（SFT → GRPO-from-SFT → GRPO-from-base）
│   ├── run_8b_grpo_redo.sh   #   8B GRPO 两阶段重跑（已修复 eval 崩溃）
│   ├── diag_prompt.py        #   诊断：SFT 训练/eval prompt 格式一致性
│   ├── test_eval_fix.py      #   eval 修复验证
│   ├── diag_8b_sft_drop.py   #   诊断 8B SFT 掉点（base vs sft 逐题对比）
│   ├── gen_final_report.py   #   生成 EXPERIMENT_REPORT 与全部图表
│   ├── gen_report_gsm8k.py / gen_report_groupsize.py / gen_report_qwen.py
│   └── gen_html_compare.py / gen_html_compare2.py
├── reports/                  # 实验报告与图表（均在此目录）
│   ├── EXPERIMENT_REPORT.md  #   主报告（0.5B 全套结论）
│   ├── report_gsm8k.md       #   GSM8K 专题
│   ├── report_grpo_groupsize.md  # GRPO group-size 消融
│   ├── report_qwen_vs_minimind.md
│   ├── *.png                 #   全部结果图（主图 / 负优化 / 显存 / 天花板 …）
│   └── qwen_loss_modes_compare.html
├── logs/                     # 各次运行的日志
└── results/                  # 各实验输出（仅 result.json / loss_log.json 入库，模型权重被 gitignore）
```

> 模型权重（`results/out_*/model/`、`Qwen2.5-0.5B/`、`*.safetensors`、`*.bin`）与数据集（`gsm8k/`、`Qwen3-VL-8B-Instruct/`）
> 体积大，**不入库**，见下方「环境与数据」。

---

## 环境与依赖

```bash
# Python 3.10+, PyTorch 2.x (CUDA), transformers, pandas, matplotlib, numpy
pip install torch transformers pandas matplotlib numpy
```

数据集与基座模型需自行准备（不随仓库分发）：

| 资源 | 来源 | 说明 |
|---|---|---|
| GSM8K | `openai/gsm8k`（parquet） | 放入 `gsm8k/`，含 `train` / `test` |
| Qwen2.5-0.5B | HuggingFace `Qwen/Qwen2.5-0.5B` | 0.5B 实验基座，路径 `Qwen2.5-0.5B/` |
| Qwen3-VL-8B-Instruct | HuggingFace `Qwen/Qwen3-VL-8B-Instruct` | 8B 实验基座，路径 `../Qwen3-VL-8B-Instruct/` |

---

## 使用方法

所有脚本从仓库根目录运行（脚本内部用相对路径读取 `out_*/` 与写入 `logs/`）。

### 1. 0.5B SFT（三种 loss 模式）

```bash
python scripts/train_qwen_gsm8k.py \
  --loss_mode full \            # answer_only | full | full_plus_answer
  --model_path Qwen2.5-0.5B \
  --out results/out_gsm8k_full --device cuda:0 --batch_size 4 --lr 1e-5 \
  --epochs 1 --gen_eval 512 --eval_samples 300 --grad_ckpt
```

### 2. 0.5B GRPO

```bash
python scripts/train_qwen_grpo.py \
  --init_model results/out_gsm8k_full/model \   # 或 ../Qwen2.5-0.5B 从 base 起步
  --G 4 --batch 4 --n_prompts 600 --gen 384 \
  --lr 1e-6 --beta 0.04 --inner 2 --chunk 8 \
  --no_ref --grad_ckpt --out out_gsm8k_grpo --device cuda:0
```

### 3. 8B 串行流水线（SFT → GRPO-from-SFT → GRPO-from-base）

```bash
bash scripts/run_8b_pipeline.sh     # 默认 CUDA_VISIBLE_DEVICES=2
# 或两阶段重跑：
bash scripts/run_8b_grpo_redo.sh    # 默认 GPU7
```

### 4. 重新生成报告与图表

```bash
python scripts/gen_final_report.py
```

---

## 实验结果

### 0.5B（Qwen2.5-0.5B，详细见 `reports/EXPERIMENT_REPORT.md`）

**SFT loss 模式 × 任务难度**（exact-match，test n=300/600）：

| 方案 | 四则运算(易) | GSM8K(难) |
|---|:---:|:---:|
| baseline | 0% | 22.0% |
| answer_only | 99.67% | **4.33%** |
| full | 100% | **34.0%** |
| full_plus_answer | 100% | 33.67% |

**全方法 GSM8K 对比**：

| 方案 | 起点 | GSM8K |
|---|---|:---:|
| baseline | base | 22.0% |
| SFT full | base | **34.0%** |
| GRPO (base) | base(22%) | 22.67% |
| GRPO (SFT) | SFT-full(34%) | 34.33% |

**GRPO group-size**（准确率几乎不变，显存近线性增长）：

| G | GRPO from base | GRPO from SFT | 峰值显存 |
|---|:---:|:---:|:---:|
| 4 | 22.67% | 34.33% | ~16–20 GB |
| 10 | 23.00% | 31.67% | ~42 GB |
| 20 | 24.00% | 33.00% | ~65 GB |

### 8B（Qwen3-VL-8B-Instruct，GSM8K n=300）

| 方法 | 配置 | GSM8K | 相对零样本 |
|---|---|:---:|:---:|
| Baseline（零样本） | — | **92.33%** | — |
| SFT full | lr=1e-5, 1ep | 85.67% | ↓ 6.7 |
| SFT full（温和） | lr=2e-6, 1ep | 87.33% | ↓ 5.0 |
| SFT（激进） | lr=1e-4, 0.5ep | ~45%\* | ↓ ~47（打崩） |
| GRPO-from-SFT | — | 85.33% | ↓ 7.0 |
| GRPO-from-base | — | **92.67%** | ↑ 0.3 |

> \* lr=1e-4 跑出 150 题后评测被手动中止，running acc≈0.45，属灾难性退化，仅作负对照。

> 8B 是强模型，零样本已 92.33%。**已确诊 SFT 掉点不是评测 artifact**：
> （1）`max_new_tokens` 512→2048 复评，85.67% 纹丝不动，排除截断/提取器误取；
> （2）30 题逐条诊断（`results/diag_8b_sft_drop/`）显示 SFT 错题都带 `####`、子算式也算对，但**整体解题思路跑偏**（自信地走错路）。
> 本质是 **SFT 把强模型往 GSM8K 风格分布上拉偏**，且**剂量依赖**——lr 越低伤得越轻（2e-6→87.33%），lr 过高直接摧毁能力（1e-4→~45%）。
> GRPO-from-base 只奖励答案对、不塞模板，故保住 **92.67%**（略超零样本）。

---

## 已知问题 / 后续

- **8B SFT 掉点已确诊（非截断/提取器问题）**：`max_new_tokens` 512→2048 复评不变 + 30 题诊断显示格式正常、子算式正确但思路跑偏，
  确认是 **SFT 把强模型分布往 GSM8K 风格拉偏**，且剂量依赖（lr=2e-6→87.33%，lr=1e-4 0.5ep→~45% 打崩）。
  GRPO-from-base 保住 92.67%。证据见 `results/diag_8b_sft_drop/`、`out_8b_sft_full_eval2048/`、`out_8b_sft_full_lr2e6/`。
- **8B GRPO-from-base（PhaseB）** 已完成：GSM8K 92.67%（n=300），结果已入库（`results/out_8b_grpo_base/result.json`）。
- 提交作者邮箱为占位（`yangzhichuan@users.noreply.github.com`），可在 GitHub 修改或本地 `git commit --amend --author`。
