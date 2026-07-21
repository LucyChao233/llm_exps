#!/bin/bash
# Smoke test: single-GPU minimal GRPO run for Qwen3-VL-8B on Sokoban (verl-agent).
# Goal: verify the full pipeline (env init -> vllm visual rollout -> reward -> 1 train step).
set -x

# Activate conda env
source /home/yangzhichuan/miniconda3/etc/profile.d/conda.sh
conda activate verlagent

ENGINE=${1:-vllm}
# Use single free GPU (5) with early-offload patch (FSDP weights offloaded to CPU
# BEFORE vllm wake_up) to avoid OOM on 8.77B model.
# 使用 2 张空闲 GPU（1,5），FSDP Full Shard 分片模型（每卡~17.5GB），
# tp=1 避免 vllm 跨卡 NCCL 死锁，每卡独立 vllm 副本（数据并行）。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,5}
# Do NOT set VLLM_ATTENTION_BACKEND: let vllm auto-pick XFORMERS for the ViT
# encoder (head_dim=72, not a multiple of 32) and FLASH_ATTN for the LLM.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
# 禁用 Adam foreach，避免 multi_tensor_adam 在 optimizer.step() 时将所有参数一次性加载到 GPU 导致 OOM
export TORCH_ADAM_FOREACH=0

MODEL=/data2/yangzhichuan_workdir/small_workdir/Qwen3-VL-8B-Instruct
DATA=/data2/yangzhichuan_workdir/small_workdir/verl-agent/data/verl-agent/visual

num_cpus_per_env_worker=0.1
train_data_size=2
val_data_size=2
group_size=2
total_epochs=1
max_steps=3

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA/train.parquet \
    data.val_files=$DATA/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=1024 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    env.env_name=Sokoban \
    env.seed=0 \
    env.max_steps=$max_steps \
    env.rollout.n=$group_size \
    env.sokoban.mode='rgb_array' \
    env.sokoban.dim_room=[6,6] \
    env.sokoban.num_boxes=1 \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_agent_smoke' \
    trainer.experiment_name='smoke_qwen3vl8b' \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=1 \
    trainer.total_epochs=$total_epochs \
    trainer.val_before_train=True $@
