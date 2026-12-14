#!/bin/bash
# NERSC Perlmutter: up to 4 runs of run_sergei_gpu.py on one GPU node (4 x A100), one run per GPU.
#   sbatch run_sergei_gpu.slurm na2 na2_sx4 na2_cap05 na2_xp200        (submit from pyDFCSR_2D/test/facet_bc20)
# Fill in the account (GPU allocations end in _g; `iris` or `sacctmgr show assoc user=$USER`).
#SBATCH --job-name=dfcsr-bc20
#SBATCH --account=mXXXX_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=dfcsr_bc20_%j.log

module load conda
conda activate pydfcsr-gpu
export CC=$CONDA_PREFIX/bin/gcc                      # torch_compile (triton) needs a C compiler
export TRITON_CACHE_DIR=$SCRATCH/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/.inductor_cache
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1                           # live progress in the logs
cd "$SLURM_SUBMIT_DIR"

i=0
for run in "$@"; do
    CUDA_VISIBLE_DEVICES=$i python run_sergei_gpu.py "$run" > "log_${run}_${SLURM_JOB_ID}.txt" 2>&1 &
    i=$((i + 1))
    [ $i -ge 4 ] && break
done
wait
