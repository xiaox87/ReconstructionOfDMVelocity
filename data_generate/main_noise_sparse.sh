#!/bin/bash

#SBATCH -o job.out
#SBATCH -J job
#SBATCH -N 1 
#SBATCH -n 20
#SBATCH --mem=159G



export OMP_THREADS_NUM=1
source /home/xiaoxu/.bashrc
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/home/xiaoxu/anaconda3/etc/profile.d/conda.sh" ]; then
        . "/home/xiaoxu/anaconda3/etc/profile.d/conda.sh"
    else
        export PATH="/home/xiaoxu/anaconda3/bin:$PATH"
    fi
fi
conda activate nbodykit_env 
python main_noise_sparse.py