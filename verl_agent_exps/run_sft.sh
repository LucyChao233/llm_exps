#!/bin/bash
# SFT 训练：Qwen3-VL-4B on Sokoban expert 数据
set -x
source /home/yangzhichuan/miniconda3/etc/profile.d/conda.sh
conda activate verlagent

export CUDA_VISIBLE_DEVICES=5
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

MODEL=/data2/yangzhichuan_workdir/small_workdir/Qwen3-VL-4B-Instruct
DATA=/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/sft
SAVE=/data2/yangzhichuan_workdir/small_workdir/verl-agent/checkpoints/sft_qwen3vl_4b

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA/train.parquet \
    data.val_files=$DATA/test.parquet \
    data.prompt_key=prompt \
    data.response_key=response \
    +data.image_key=images \
    data.micro_batch_size_per_gpu=2 \
    data.max_length=1280 \
    model.partial_pretrain=$MODEL \
    model.trust_remote_code=True \
    model.enable_gradient_checkpointing=True \
    +model.fsdp_config.param_offload=True \
    +model.fsdp_config.model_dtype=bf16 \
    optim.lr=1e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$SAVE \
    trainer.project_name=verl_agent_sft \
    trainer.experiment_name=sft_qwen3vl_4b \
    trainer.logger=['console'] \
    trainer.total_epochs=10 \
    use_remove_padding=true $@
