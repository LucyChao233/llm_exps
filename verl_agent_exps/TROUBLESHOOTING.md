# verl-agent + Qwen3-VL Sokoban 实验踩坑记录

## 实验概述

- **框架**: verl-agent（veRL fork），Agent RL 框架，支持 GRPO/GiGPO
- **模型**: Qwen3-VL-8B-Instruct / Qwen3-VL-4B-Instruct（多模态 VLM）
- **环境**: Sokoban（视觉推箱子，gym_sokoban）
- **硬件**: 共享 GPU 服务器，8× NVIDIA A100 80GB，多用户共用
- **目标**: 对比四组实验 — baseline、SFT、SFT+GRPO、baseline+GRPO

---

## 踩坑 1: flash-attn 离线编译失败

### 现象
`pip install flash-attn` 在无外网环境下编译失败，报 `nvFatbin error: empty input` 和 `HTTP Error 404`。

### 根因
1. flash-attn 的 `setup.py` 默认尝试从 GitHub 下载预编译 wheel，无外网时 404
2. 本地源码编译时，默认编译目标包含 Blackwell 架构（compute_100/120），A100 (sm_80) 上编译会报 `nvFatbin error: empty input`
3. `FLASH_ATTENTION_FORCE_BUILD=1`（数字）不生效，setup 仍去猜 GitHub URL

### 解决
```bash
FLASH_ATTENTION_FORCE_BUILD=TRUE \
FLASH_ATTN_CUDA_ARCHS=80 \
TORCH_CUDA_ARCH_LIST="8.0" \
MAX_JOBS=48 \
pip install flash-attn==2.7.4.post1 --no-build-isolation
```
- `FLASH_ATTENTION_FORCE_BUILD` 必须是字符串 `TRUE`（非数字 `1`）
- `FLASH_ATTN_CUDA_ARCHS=80` 限定只编译 sm_80，绕开 Blackwell compute_100/120 的 nvFatbin 错误
- 验证：`python -c "import flash_attn; print(flash_attn.__version__)"` → `2.7.4.post1`

---

## 踩坑 2: vllm 视觉注意力后端报错

### 现象
vllm 初始化时报：`RuntimeError: This flash attention build does not support headdim not being a multiple of 32`

### 根因
Qwen3-VL 的 ViT 编码器 `head_dim=72`（1152/16），不是 32 的倍数。手动设置 `VLLM_ATTENTION_BACKEND=FLASH_ATTN` 会强制 ViT 也用 flash-attn，但 flash-attn 要求 head_dim 是 32 的倍数。

### 解决
**不要设置 `VLLM_ATTENTION_BACKEND`**，让 vllm 自动选择：
- ViT 编码器 → 自动选 XFORMERS（xformers 0.0.32 已安装，支持任意 head_dim）
- LLM 解码器 → 自动选 FLASH_ATTN（用我们编译的 flash-attn 2.7.4.post1）

---

## 踩坑 3: vllm tp=2 跨卡 NCCL 死锁

### 现象
双卡 GPU 0,1 配 `tensor_model_parallel_size=2` 时，两个 `ray::WorkerDict.actor_rollout_init_model` 进程 99% CPU 空转 23 分钟，日志冻结，GPU 0 占 43GB / GPU 1 占 4GB 但 100% util。

### 根因
vllm 的 `tensor_model_parallel_size=2` 在 GPU 0,1 间发起 NCCL 集合通信，A100 的 P2P/NCCL 在特定拓扑下死锁。

### 解决
改用 `tensor_model_parallel_size=1` + 数据并行（`n_gpus_per_node=2`），每卡跑独立的 vllm 副本，无跨卡 tp 通信。FSDP 仍跨 2 卡分片。

---

## 踩坑 4: FSDP + vllm hybrid engine OOM（核心问题）

### 现象
vllm `wake_up(tags=["weights"])` 时报 `CUDA Error: out of memory at cumem_allocator.cpp:62`。即使 GPU 有 77GB 空闲也炸。

### 根因
verl-agent 的 hybrid engine 在 `generate_sequences` 时进入 `FSDPVLLMShardingManager.__enter__`，流程为：
1. `load_fsdp_model_to_gpu` — FSDP 参数加载到 GPU（~35GB for 8B）
2. `state_dict()` — 复制参数
3. `wake_up(tags=["weights"])` — vllm 在 CuMem 池中分配模型权重（~35GB）
4. `update_params` — 同步权重
5. `offload_fsdp_model_to_cpu` — FSDP 参数移到 CPU

步骤 1 和 3 同时在 GPU 上持有两份模型权重（~70GB），超出单卡显存。

### 解决
修改 `verl/workers/sharding_manager/fsdp_vllm.py`，在 `state_dict()` 之后、`wake_up()` 之前提前 offload FSDP 到 CPU：
```python
# 在 state_dict() 之后立即 offload
if self.offload_param:
    offload_fsdp_model_to_cpu(self.module)
    get_torch_device().empty_cache()

# 然后再 wake_up vllm
self.inference_engine.wake_up(tags=["weights"])
```

---

## 踩坑 5: FSDP 默认用 float32 加载模型（显存翻倍）

### 现象
4B 模型按理 bf16 只需 ~8GB，但 FSDP 占用了 ~16GB。

### 根因
`verl/workers/fsdp_workers.py` 第 205 行：
```python
torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
```
Actor 模型默认用 **float32** 加载！4B 模型 fp32 需要 ~16GB，bf16 只需 ~8GB。

### 解决
配置中加 `+actor_rollout_ref.actor.fsdp_config.model_dtype=bf16`（注意 `+` 前缀，因为该 key 不在默认 schema 中）。

---

## 踩坑 6: optimizer.step() 的 _multi_tensor_adam OOM

### 现象
训练进入 `optimizer.step()` 时报 `torch.OutOfMemoryError`，在 `torch._foreach_sqrt(device_exp_avg_sqs)` 处。

### 根因
PyTorch AdamW 默认使用 `foreach=True`（`_multi_tensor_adam`），一次性把所有参数的梯度、动量、方差 tensor 加载到 GPU，峰值显存暴增。

### 尝试
1. `TORCH_ADAM_FOREACH=0` 环境变量 → **无效**，PyTorch 2.8 不认这个变量
2. 修改 `fsdp_workers.py` 中 `optim.AdamW(...)` 加 `foreach=False` → 代码改了但后来用 `optimizer_offload=True` 绕过了

### 最终解决
用 `optimizer_offload=True` + `model_dtype=bf16` + `param_offload=True` 三管齐下，optimizer 状态在训练时加载到 GPU、训练后 offload 到 CPU，配合 bf16 参数使总显存可控。

---

## 踩坑 7: Sokoban 图像 token/feature 不匹配

### 现象
训练几个 step 后报 `ValueError: Image features and image tokens do not match: tokens: 129, features 128`

### 根因
Sokoban 多轮交互中，连续帧的图像经过 ViT 编码后，feature 数量与 input_ids 中 `<|image_pad|>` token 数量偶发差 1（可能因 patch 边界对齐问题）。

### 解决
修改 `verl/models/transformers/qwen3_vl.py`，当差值 ≤ 2 时用 pad/truncate 对齐而非报错：
```python
if abs(n_image_tokens - n_image_features) <= 2:
    if n_image_features < n_image_tokens:
        pad = torch.zeros(n_image_tokens - n_image_features, image_embeds.shape[1], ...)
        image_embeds = torch.cat([image_embeds, pad], dim=0)
    else:
        image_embeds = image_embeds[:n_image_tokens]
    n_image_features = n_image_tokens
else:
    raise ValueError(...)
```
注意：**不能只 truncate features**，因为后续 `masked_scatter` 要求 mask 的 True 数量等于 features 行数。必须 pad 到 token 数量。

---

## 踩坑 8: 共享 GPU 被其他用户抢占

### 现象
训练跑得好好的，突然 OOM。检查发现 GPU 上多了其他用户的进程，占用了 60GB+。

### 根因
共享 GPU 服务器，其他用户的进程（如 `eval_batched.py`、`run_layer_attention_qwen_vl_local.py`）随时可能占用任意 GPU 的显存。

### 应对
- 每次启动前检查 `nvidia-smi --query-gpu=index,memory.free --format=csv`
- 选择最空闲的 GPU（通常需要 77GB+ 空闲才能跑 4B hybrid engine）
- 设置较低的 `gpu_memory_utilization`（0.45）给其他进程留空间
- 训练崩溃后重跑时换一张空闲 GPU

---

## 踩坑 9: Sokoban 环境参数问题

### 现象
BFS 求解器生成 SFT 数据时，`gym.make('Sokoban-v0', dim_room=(6,6), num_boxes=1)` 报 `TypeError: got an unexpected keyword argument 'dim_room'`。

### 根因
`Sokoban-v0` 注册的是 `SokobanEnv1` 子类，其 `__init__(self)` 不接受参数。

### 解决
直接用基类 `SokobanEnv`：
```python
from gym_sokoban.envs import SokobanEnv
env = SokobanEnv(dim_room=(10,10), num_boxes=2, num_gen_steps=50)
```

### 附：关卡生成 score==0 问题
`dim_room=(6,6), num_boxes=1` 太简单，生成的初始状态本身就是已解状态（score=0）。需要用 `dim_room=(10,10), num_boxes=2, num_gen_steps=50` 增加复杂度。

---

## 踩坑 10: Hydra 配置覆盖语法

### 现象
`actor_rollout_ref.actor.fsdp_config.model_dtype=bf16` 报 `Could not override 'model_dtype'. Key is not in struct`。

### 根因
Hydra 的 struct 模式下，新增不存在的 key 需要 `+` 前缀。

### 解决
```bash
+actor_rollout_ref.actor.fsdp_config.model_dtype=bf16  # 注意 + 前缀
```

---

## 最终可用配置（Qwen3-VL-4B，单卡 A100 80GB）

```bash
export CUDA_VISIBLE_DEVICES=7  # 选最空闲的卡

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=4 \
    data.val_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=256 \
    data.image_key=images \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=$MODEL \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    env.env_name=Sokoban \
    env.max_steps=15 \
    env.rollout.n=4 \
    env.sokoban.dim_room=[6,6] \
    env.sokoban.num_boxes=1 \
    trainer.n_gpus_per_node=1 \
    trainer.total_epochs=20
```

### 关键参数说明
| 参数 | 值 | 作用 |
|------|-----|------|
| `model_dtype` | bf16 | 模型参数用 bf16 而非默认 fp32，省一半显存 |
| `param_offload` | True | FSDP 参数训练后 offload 到 CPU，给 vllm 腾显存 |
| `optimizer_offload` | True | 优化器状态 offload 到 CPU，避免 optimizer.step OOM |
| `gpu_memory_utilization` | 0.45 | vllm 池占 45%，给 FSDP 训练留 55% |
| `tensor_model_parallel_size` | 1 | 避免 vllm 跨卡 NCCL 死锁 |
| `enforce_eager` | True | 禁用 CUDA graph，减少显存占用 |
| `free_cache_engine` | True | 推理后释放 KV cache，给训练腾空间 |
| `ppo_micro_batch_size_per_gpu` | 1 | 最小训练 batch，降低激活值显存 |

---

## 代码修改清单

| 文件 | 修改内容 |
|------|---------|
| `verl/workers/sharding_manager/fsdp_vllm.py` | `__enter__` 中 state_dict 后提前 offload FSDP 到 CPU |
| `verl/models/transformers/qwen3_vl.py` | image token/feature 差 ≤2 时 pad/truncate 对齐 |
| `verl/workers/fsdp_workers.py` | AdamW 加 `foreach=False`（备用，最终靠 optimizer_offload 解决）|

---

## 实验结果（进行中）

| 实验 | 模型 | success_rate | test_score |
|------|------|-------------|------------|
| Baseline | Qwen3-VL-8B | 21.1% | -0.791 |
| Baseline | Qwen3-VL-4B | 18.8% | -1.134 |
| Baseline+GRPO | Qwen3-VL-4B | 🔄 训练中 | step 0: 17.2% |
| SFT | — | ⏳ 待做 | — |
| SFT+GRPO | — | ⏳ 待做 | — |
