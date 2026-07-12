#!/bin/bash
# 8B GRPO 两阶段重跑 (已修复 eval 崩溃: grad_ckpt 在 eval 前关闭, 且先存权重).
# 运行在 GPU7 (目前约 77GB 空闲).
set -u
cd /data2/yangzhichuan_workdir/small_workdir/qwen_math_exp
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=7
RUNLOG=logs/run_8b_grpo_redo.log
ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(ts)] === 8B GRPO redo start (GPU7) ===" >> $RUNLOG

# Phase A: GRPO from SFT (warm-start)
echo "[$(ts)] === PhaseA: GRPO from SFT ===" >> $RUNLOG
python -u scripts/train_qwen_grpo.py \
  --init_model results/out_8b_sft_full/model --G 4 --batch 4 --n_prompts 600 \
  --gen 384 --lr 1e-6 --beta 0.04 --inner 2 --chunk 8 \
  --no_ref --grad_ckpt --out results/out_8b_grpo_sft \
  --device cuda:0 --eval_samples 300 --gen_eval 512 \
  >> logs/grpo_8b_sft.log 2>&1
echo "[$(ts)] === PhaseA done (exit=$?) ===" >> $RUNLOG

# Phase B: GRPO from base (control)
echo "[$(ts)] === PhaseB: GRPO from base ===" >> $RUNLOG
python -u scripts/train_qwen_grpo.py \
  --init_model ../Qwen3-VL-8B-Instruct --G 4 --batch 4 --n_prompts 600 \
  --gen 384 --lr 1e-6 --beta 0.04 --inner 2 --chunk 8 \
  --no_ref --grad_ckpt --out results/out_8b_grpo_base \
  --device cuda:0 --eval_samples 300 --gen_eval 512 \
  >> logs/grpo_8b_base.log 2>&1
echo "[$(ts)] === PhaseB done (exit=$?) ===" >> $RUNLOG

echo "[$(ts)] === 8B GRPO redo ALL DONE ===" >> $RUNLOG
