# LLM 实验仓库

探究 SFT / LoRA / GRPO / Prompt Engineering 对大语言模型推理能力的影响，覆盖文本推理、视觉问答、推理数据集三个维度。

---

## 核心实验结论

### 1. GSM8K 数学推理

| 模型 | 方法 | GSM8K | 变化 |
|---|---|---|---|
| Qwen2.5-0.5B | 零样本 | 22.0% | — |
| Qwen2.5-0.5B | SFT full | 34.0% | +12.0 |
| Qwen3-VL-8B | 零样本 | 92.33% | — |
| Qwen3-VL-8B | SFT full (lr=1e-5) | 85.67% | **-6.7** |
| Qwen3-VL-8B | GRPO-from-base | **92.67%** | +0.3 |
| Qwen3-30B-A3B | 零样本 | 90.0% | — |
| Qwen3-30B-A3B | LoRA SFT | 87.2% | **-2.8** |

> **SFT 损伤强模型的数学推理能力**，GRPO（RL）能保住原性能。损伤与模型原能力正相关。

### 2. ChartQA 视觉问答

| 模型 | 方法 | ChartQA | 变化 |
|---|---|---|---|
| Qwen3-VL-8B | 零样本 | 66.8% | — |
| Qwen3-VL-8B | LoRA SFT | 68.0% | +1.2 |

> VL 模型的视觉理解比纯文本推理更稳定，**SFT 不掉点**。

### 3. Qwen3.5 推理数据集（ARC + HellaSwag）

| 数据集 | 4B 零样本 | 4B SFT | 9B SFT |
|---|---|---|---|
| ARC val | 25.4% | 43.1% | **91.0%** |
| HellaSwag val | 25.3% | 77.7% | **83.0%** |

> Qwen3.5 推理模型的思考模式不适合直接做多选题（零样本≈随机）。**SFT 大幅提升，9B 远超 4B**。

### 4. Prompt 优化 vs SFT（ARC-Challenge，4B）

| 方法 | 准确率 |
|---|---|
| raw prompt | 25.0% |
| direct (要求直接输出) | 38.0% |
| think\_then\_answer | 23.0% |
| CoT | 20.0% |
| fewshot (3-shot) | 24.0% |
| **LoRA SFT** (299题) | **43.1%** |

> CoT/fewshot 对推理模型反而有害。**SFT >> Prompt Engineering**。

---

## 目录结构

```
small_workdir/
├── README.md                    # 本文件
├── qwen_math_exp/               # 主实验目录
│   ├── README.md                # 详细实验报告
│   ├── scripts/                 # 全部脚本
│   ├── results/                 # 实验结果 (result.json)
│   └── logs/                    # 运行日志
├── paper/                       # 论文相关
└── Qwen3.5-4B/                  # 本地模型权重
```

详细报告见 `qwen_math_exp/README.md`。
