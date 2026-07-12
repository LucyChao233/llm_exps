#!/bin/bash
# 8B (Qwen3-VL-8B-Instruct) SFT vs GRPO 串行流水线, 全部跑在 GPU2, 完全脱离终端.
set -u
cd /data2/yangzhichuan_workdir/small_workdir/qwen_math_exp
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
RUNLOG=logs/run_8b_all.log
ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(ts)] === 8B pipeline start (GPU2) ===" >> $RUNLOG

# ---------- Phase 1: SFT full (1 epoch, 全量 train) ----------
echo "[$(ts)] === Phase1: SFT full ===" >> $RUNLOG
python -u scripts/train_qwen_gsm8k.py \
  --loss_mode full --model_path ../Qwen3-VL-8B-Instruct \
  --out results/out_8b_sft_full --device cuda:0 --batch_size 4 --lr 1e-5 \
  --epochs 1 --gen_eval 512 --eval_samples 300 --grad_ckpt \
  >> logs/sft_8b.log 2>&1
echo "[$(ts)] === Phase1 done (exit=$?) ===" >> $RUNLOG

# ---------- Phase 2: GRPO from SFT (warm-start) ----------
echo "[$(ts)] === Phase2: GRPO from SFT ===" >> $RUNLOG
python -u scripts/train_qwen_grpo.py \
  --init_model results/out_8b_sft_full/model --G 4 --batch 4 --n_prompts 600 \
  --gen 384 --lr 1e-6 --beta 0.04 --inner 2 --chunk 8 \
  --no_ref --grad_ckpt --out results/out_8b_grpo_sft \
  --device cuda:0 --eval_samples 300 --gen_eval 512 \
  >> logs/grpo_8b_sft.log 2>&1
echo "[$(ts)] === Phase2 done (exit=$?) ===" >> $RUNLOG

# ---------- Phase 3: GRPO from base (control) ----------
echo "[$(ts)] === Phase3: GRPO from base ===" >> $RUNLOG
python -u scripts/train_qwen_grpo.py \
  --init_model ../Qwen3-VL-8B-Instruct --G 4 --batch 4 --n_prompts 600 \
  --gen 384 --lr 1e-6 --beta 0.04 --inner 2 --chunk 8 \
  --no_ref --grad_ckpt --out results/out_8b_grpo_base \
  --device cuda:0 --eval_samples 300 --gen_eval 512 \
  >> logs/grpo_8b_base.log 2>&1
echo "[$(ts)] === Phase3 done (exit=$?) ===" >> $RUNLOG

echo "[$(ts)] === 8B pipeline ALL DONE ===" >> $RUNLOG
