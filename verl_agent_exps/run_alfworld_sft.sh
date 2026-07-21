#!/bin/bash
# ALFWorld 纯文本 SFT：Qwen2.5-7B
set -x
source /home/yangzhichuan/miniconda3/etc/profile.d/conda.sh
conda activate verlagent

export CUDA_VISIBLE_DEVICES=5
export PYTHONUNBUFFERED=1

MODEL=/data2/yangzhichuan_workdir/small_workdir/Qwen3-8B
DATA=/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/alfworld_sft_text
SAVE=/data2/yangzhichuan_workdir/small_workdir/verl-agent/checkpoints/sft_qwen3_8b_alfworld

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA/train.parquet \
    data.val_files=$DATA/test.parquet \
    data.prompt_key=prompt \
    data.response_key=response \
    data.max_length=1024 \
    data.micro_batch_size_per_gpu=8 \
    model.partial_pretrain=$MODEL \
    model.trust_remote_code=True \
    model.enable_gradient_checkpointing=True \
    +model.fsdp_config.model_dtype=bf16 \
    optim.lr=2e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$SAVE \
    trainer.project_name=verl_agent_sft \
    trainer.experiment_name=sft_qwen3_8b_alfworld \
    trainer.logger=['console'] \
    trainer.total_epochs=3 \
    use_remove_padding=true $@
