#!/bin/bash
# Batch version of run_sergei_interactive.sh: N nodes, 4 runs per node.
#   sbatch -N 2 -q premium -t 01:30:00 run_sergei_premium.slurm run1 ... run8
#SBATCH --job-name=dfcsr-bc20
#SBATCH --account=m669_g
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --output=dfcsr_bc20_%j.log
srun -N $SLURM_JOB_NUM_NODES -n $SLURM_JOB_NUM_NODES --ntasks-per-node=1 --gpus-per-node=4 \
     bash -l $SLURM_SUBMIT_DIR/run_sergei_interactive.sh "$@"
