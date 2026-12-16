#!/bin/bash
# N nodes, 4 runs per node: task k (SLURM_PROCID) takes runs 4k .. 4k+3 (as run_sergei_interactive.sh, for the chicane)
module load conda
conda activate $HOME/.conda/envs/pydfcsr-gpu
export CC=$CONDA_PREFIX/bin/gcc TRITON_CACHE_DIR=$SCRATCH/.triton_cache TORCHINDUCTOR_CACHE_DIR=$SCRATCH/.inductor_cache
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
runs=("$@")
k=${SLURM_PROCID:-0}
for i in 0 1 2 3; do
    run=${runs[$((4 * k + i))]}
    [ -z "$run" ] && break
    CUDA_VISIBLE_DEVICES=$i python run_chicane_scan.py "$run" > "log_${run}_${SLURM_JOB_ID}.txt" 2>&1 &
done
wait
