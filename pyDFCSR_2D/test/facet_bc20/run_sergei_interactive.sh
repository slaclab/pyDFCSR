#!/bin/bash
# Inside an interactive allocation (salloc -N 1 -C gpu -q interactive ...): up to 4 runs on the node's
# 4 A100s, as run_sergei_gpu.slurm does in batch.
#   salloc -N 1 -C gpu -q interactive -t 01:30:00 -A m669_g --gpus-per-node=4 \
#          srun -N 1 -n 1 --gpus-per-node=4 bash -l run_sergei_interactive.sh run1 run2 run3 run4
module load conda
conda activate $HOME/.conda/envs/pydfcsr-gpu
export CC=$CONDA_PREFIX/bin/gcc TRITON_CACHE_DIR=$SCRATCH/.triton_cache TORCHINDUCTOR_CACHE_DIR=$SCRATCH/.inductor_cache
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
i=0
for run in "$@"; do
    CUDA_VISIBLE_DEVICES=$i python run_sergei_gpu.py "$run" > "log_${run}_${SLURM_JOB_ID}.txt" 2>&1 &
    i=$((i + 1))
    [ $i -ge 4 ] && break
done
wait
