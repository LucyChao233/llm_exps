# Emotion Classification — GoEmotions Multi-label 实验

基于 **RoBERTa-base** 在 **GoEmotions**（28 类多标签情绪分类，43k 训练样本）上的系统实验，对比 7 种策略在极度长尾分布下的效果。

## 数据概况

GoEmotions 标签分布极度不平衡：
- 巨类：`neutral`（17,772）、`admiration`（5,122）
- 极小类：`grief`（96）、`pride`（142）、`relief`（182）
- 头尾差约 **185 倍**，每样本平均 1.17 个标签

## 方法

| # | 方法 | 说明 | 训练成本 |
|---|---|---|---|
| 1 | No Weights | BCE Loss，5 epoch | 重训 |
| 2 | Class Weights | `pos_weight=(N-count)/count` | 重训 |
| 3 | Focal Loss | γ=2，衰减 easy 样本 | 重训 |
| 4 | Sampling | 上采样稀疏类→500 + 下采样 neutral→5000 | 重训 + 数据 |
| 5 | Mixup | EDA 同义词替换/交换增强稀疏类 | 重训 + 数据 |
| 6 | Label Smoothing | ε=0.1，软标签 | 重训 |
| 7 | Staged Training | 3ep 全量 + 冻结 backbone + 2ep 分类头 | 重训 |
| + | **Threshold Tuning** | 逐类在 val 上搜索最优阈值（零成本） | 推理端 |

## 最终排名（Test Set，阈值调优后）

| 排名 | 方法 | Micro-F1 | Macro-F1 | ΔMacro |
|---|---|---|---|---|
| 🥇 | Sampling | 0.593 | **0.534** | +0.104 |
| 🥈 | Focal Loss | 0.598 | 0.533 | +0.103 |
| 🥉 | Mixup | **0.603** | 0.533 | +0.103 |
| 4 | Label Smoothing | 0.557 | 0.513 | +0.084 |
| 5 | No Weights | 0.603 | 0.487 | +0.057 |
| 6 | Staged | 0.593 | 0.482 | +0.053 |
| 7 | Class Weights | ~0.41 | ~0.36 | — |

> 前三名 macro 差距 < 0.001，可视为平局。Sampling 纯 macro 最优，Focal Loss 不改数据最均衡，Mixup micro 冠军。

## 关键发现

1. **Focal Loss 是黑马**：grief 从 0.00 → 0.545（+55pp），pride 0.00 → 0.522（+52pp），真正学到了稀疏类模式
2. **逐类阈值调优是通用利器**：所有方法 macro +2.3~+5.4 点，零成本
3. **Class Weights 翻车**：pos_weight=562 过于粗暴，micro 从 0.58 跌到 0.41
4. **Label Smoothing 阈值调优后 micro 暴跌**（0.594→0.557），软标签 + 低阈值导致过度预测
5. **上采样 > 下采样**：纯上采样和纯下采样的消融实验（进行中）

## 对比图

### 全量 7 方法收敛曲线
![7 Methods Comparison](fig_all_7_methods.png)

### Class Weights vs No Weights 详细对比
![CW vs NoWeights](fig_cw_vs_noweights.png)

## 文件说明

| 文件 | 用途 |
|---|---|
| `train_roberta.py` | 主训练脚本（支持 focal/label_smoothing/class_weights/train_csv） |
| `train_staged.py` | 分阶段训练脚本 |
| `tune_thresholds.py` | 逐类阈值搜索 + test 集评估 |
| `infer_roberta.py` | 交互式推理 |
| `prep_data.py` | GoEmotions 原始数据 → 多热编码 CSV |
| `prep_sampling.py` | 上采样+下采样数据增强 |
| `prep_mixup.py` | EDA 文本增强 |
| `prep_upsample.py` | 纯上采样 |
| `prep_downsample.py` | 纯下采样 |
| `prep_1of10.py` | 均匀降采样到 1/10 |
| `label_dist.py` | 标签分布统计 |
| `plot_all.py` | 全量对比图生成 |
| `plot_compare.py` | 两方法对比图 |
| `eval_before.py` | 零样本（未训练）评估 |
| `thresholds_tuned.csv` | 最优阈值表 |

## 训练命令示例

```bash
# Baseline
python train_roberta.py --device cuda:0 --epochs 5 --batch 32 --lr 2e-5

# Focal Loss
python train_roberta.py --device cuda:0 --epochs 5 --focal_loss

# 上采样
python prep_upsample.py
python train_roberta.py --device cuda:0 --epochs 5 --train_csv go_emotions_train_upsample.csv

# 阈值调优
python tune_thresholds.py --device cuda:0 --model_dir outputs/roberta-base-focal-ep5
```
