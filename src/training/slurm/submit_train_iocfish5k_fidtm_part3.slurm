#!/bin/bash
#SBATCH --job-name=ioc_f_p3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=/home/harshini/FCNet/FCNet/train_fidtm_200e_part3_slurm.log
#SBATCH --error=/home/harshini/FCNet/FCNet/train_fidtm_200e_part3_slurm.log

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

python -u train_iocfish5k_fidtm.py \
    --gpu 0 \
    --epochs 200 \
    --workers 0 \
    --output ./saved_models_iocfish5k_fidtm_200e
