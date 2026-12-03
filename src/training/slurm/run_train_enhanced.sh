#!/bin/bash
# Train FCNet model on Enhanced Underwater Dataset

EPOCHS=${1:-50}
BATCH_SIZE=${2:-4}
GPU_ID=${3:-3}

echo ==================================================
echo Starting FCNet Training on ENHANCED Underwater Dataset
echo Epochs : $EPOCHS
echo Batch Size : $BATCH_SIZE
echo GPU Device : $GPU_ID
echo ==================================================

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv

cd /home/harshini/FCNet/FCNet

mkdir -p ./saved_models_fcnet_enhanced

nohup python train_fish.py     --train_json ./datasets/density_train_list_enhanced.json     --val_json ./datasets/density_val_list_enhanced.json     --test_json ./datasets/density_test_list_enhanced.json     --output ./saved_models_fcnet_enhanced/     --epochs $EPOCHS     --batch_size $BATCH_SIZE     --gpu $GPU_ID     --workers 2     --lr 1e-4     --print_freq 20 > ./saved_models_fcnet_enhanced/train.log 2>&1 &

PID=$!
echo Enhanced dataset training launched in background with PID $PID
echo Log file: ./saved_models_fcnet_enhanced/train.log
