#!/bin/bash
# Wrapper that activates the verlagent conda environment before running smoke test
source /home/yangzhichuan/miniconda3/etc/profile.d/conda.sh
conda activate verlagent
cd /data2/yangzhichuan_workdir/small_workdir/verl-agent
exec bash exp_sokoban/run_smoke.sh "$@"
