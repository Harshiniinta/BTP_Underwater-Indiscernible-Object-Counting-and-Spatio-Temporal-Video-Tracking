#!/bin/bash
#SBATCH --job-name=fcnet_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/harshini/FCNet/FCNet/saved_models_niot_balanced/train.log
#SBATCH --error=/home/harshini/FCNet/FCNet/saved_models_niot_balanced/train.log

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

mkdir -p ./saved_models_niot_balanced

python -u train.py     --train_json ./datasets/NIoT_full_dataset/density_train_list.json     --val_json ./datasets/NIoT_full_dataset/density_val_list.json     --output ./saved_models_niot_balanced/     --pre ./saved_models_fcnet_100/model_best.pth.tar     --epochs 25     --lr 2e-5
