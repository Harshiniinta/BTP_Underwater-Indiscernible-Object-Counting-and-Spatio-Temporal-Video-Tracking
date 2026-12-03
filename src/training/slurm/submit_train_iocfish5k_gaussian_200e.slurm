#!/bin/bash
#SBATCH --job-name=ioc_gauss
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/harshini/FCNet/FCNet/train_gaussian_200e_slurm.log
#SBATCH --error=/home/harshini/FCNet/FCNet/train_gaussian_200e_slurm.log

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

mkdir -p ./saved_models_iocfish5k_gaussian_200e

python -u train_iocfish5k_gaussian.py \
    --gpu 0 \
    --epochs 200 \
    --workers 0 \
    --output ./saved_models_iocfish5k_gaussian_200e
