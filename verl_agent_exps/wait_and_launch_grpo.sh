#!/bin/bash
# 定时脚本：等 SFT 完成后自动启动 GRPO
# SFT 日志: /tmp/alfworld_sft_qwen3.log
# 预计完成时间: ~06:20，提前 5 分钟开始轮询

set -x
source /home/yangzhichuan/miniconda3/etc/profile.d/conda.sh
conda activate verlagent

LOG=/tmp/alfworld_sft_qwen3.log
SCRIPT_DIR=/data2/yangzhichuan_workdir/small_workdir/verl-agent/exp_sokoban

echo "$(date): 开始等待 SFT 完成..."
echo "SFT PID: $(pgrep -f run_alfworld_sft_standalone)"

# 每 30 秒检查一次 SFT 是否完成
while true; do
    if ! pgrep -f "run_alfworld_sft_standalone" > /dev/null 2>&1; then
        echo "$(date): SFT 已完成！"
        # 确认 checkpoint 存在
        CKPT=/data2/yangzhichuan_workdir/small_workdir/verl-agent/checkpoints/sft_qwen3_8b_alfworld
        if [ -d "$CKPT" ]; then
            echo "Checkpoint 存在: $CKPT"
            ls "$CKPT" | head -5
        else
            echo "WARNING: Checkpoint 不存在！检查日志..."
            tail -20 "$LOG"
            exit 1
        fi
        
        # 检查 GPU 1 和 5 是否空闲
        FREE1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i 1)
        FREE5=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i 5)
        echo "GPU 1 free: ${FREE1} MiB, GPU 5 free: ${FREE5} MiB"
        
        if [ "$FREE1" -lt 60000 ] || [ "$FREE5" -lt 60000 ]; then
            echo "GPU 显存不足，等待 60s..."
            sleep 60
            continue
        fi
        
        echo "$(date): 启动 ALFWorld SFT+GRPO..."
        bash "$SCRIPT_DIR/run_alfworld_grpo.sh" > /tmp/alfworld_grpo.log 2>&1 &
        echo "GRPO 已启动 PID=$!"
        break
    fi
    
    # 显示 SFT 进度
    PROGRESS=$(grep "it\]" "$LOG" 2>/dev/null | tail -1 | grep -oP '\d+%' | head -1)
    echo "$(date): SFT 还在跑... 进度: ${PROGRESS:-未知}"
    sleep 30
done

echo "$(date): 定时任务完成"
