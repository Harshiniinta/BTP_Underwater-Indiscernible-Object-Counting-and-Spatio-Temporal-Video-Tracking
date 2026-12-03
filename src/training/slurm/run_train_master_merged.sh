#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd ~/FCNet/FCNet

mkdir -p ./saved_models_master_merged

echo "=========================================================="
echo "Starting FCNet 100-Epoch Fine-Tuning on Master Merged Data"
echo "Dataset: datasets/NIoT_master_merged/"
echo "Output:  saved_models_master_merged/"
echo "GPU:     CUDA_VISIBLE_DEVICES=7"
echo "=========================================================="

CUDA_VISIBLE_DEVICES=7 python -u train.py \
    --train_json ./datasets/NIoT_master_merged/train_list.json \
    --val_json ./datasets/NIoT_master_merged/val_list.json \
    --output ./saved_models_master_merged/ \
    --pre ./saved_models_fcnet_100/model_best.pth.tar \
    --epochs 100 \
    --lr 2e-5
