#!/bin/bash
# Balanced fine-tuning on NIoT dataset with non-zero gradient LeakyReLU and foreground-weighted loss

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

GPU_ID=${1:-6}
EPOCHS=${2:-25}
LR=${3:-2e-5}

mkdir -p ./saved_models_niot_balanced

echo "=================================================="
echo "Starting Balanced NIoT Fine-Tuning"
echo "GPU Device : $GPU_ID"
echo "Epochs     : $EPOCHS"
echo "LR         : $LR"
echo "Pretrained : ./saved_models_fcnet_100/model_best.pth.tar"
echo "=================================================="

nohup env CUDA_VISIBLE_DEVICES=$GPU_ID python -u train.py     --train_json ./datasets/NIoT_full_dataset/density_train_list.json     --val_json ./datasets/NIoT_full_dataset/density_val_list.json     --output ./saved_models_niot_balanced/     --pre ./saved_models_fcnet_100/model_best.pth.tar     --epochs $EPOCHS     --lr $LR     > ./saved_models_niot_balanced/train.log 2>&1 &

PID=$!
echo "Training launched in background with PID $PID"
echo "Log file: ./saved_models_niot_balanced/train.log"
