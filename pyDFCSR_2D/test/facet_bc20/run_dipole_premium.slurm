#!/bin/bash
#SBATCH --job-name=dfcsr-dipole
#SBATCH --account=m669_g
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --output=dfcsr_dipole_%j.log
srun -N $SLURM_JOB_NUM_NODES -n $SLURM_JOB_NUM_NODES --ntasks-per-node=1 --gpus-per-node=4 \
     bash -l $SLURM_SUBMIT_DIR/run_dipole_interactive.sh "$@"
