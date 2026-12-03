#!/bin/bash
#SBATCH --job-name=u24_gauss
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/harshini/FCNet/FCNet/train_underwater24_gaussian_200e_slurm.log
#SBATCH --error=/home/harshini/FCNet/FCNet/train_underwater24_gaussian_200e_slurm.log

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

mkdir -p ./saved_models_underwater24_gaussian_200e

python -u train_fish.py \
    --train_json ./datasets/density_train_list.json \
    --val_json ./datasets/density_val_list.json \
    --test_json ./datasets/density_test_list.json \
    --output ./saved_models_underwater24_gaussian_200e/ \
    --epochs 200 \
    --batch_size 8 \
    --workers 0 \
    --lr 1e-4
