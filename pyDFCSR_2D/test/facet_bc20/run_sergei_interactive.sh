#!/bin/bash
# Inside an allocation of N GPU nodes: up to 4 runs per node, one per A100. With srun -N N -n N, task k
# (SLURM_PROCID) takes runs 4k .. 4k+3 of the list.
#   salloc -N 2 -C gpu -q interactive -t 01:30:00 -A m669_g --gpus-per-node=4 \
#          srun -N 2 -n 2 --ntasks-per-node=1 --gpus-per-node=4 bash -l $PWD/run_sergei_interactive.sh run1 ... run8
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
    CUDA_VISIBLE_DEVICES=$i python run_sergei_gpu.py "$run" > "log_${run}_${SLURM_JOB_ID}.txt" 2>&1 &
done
wait
