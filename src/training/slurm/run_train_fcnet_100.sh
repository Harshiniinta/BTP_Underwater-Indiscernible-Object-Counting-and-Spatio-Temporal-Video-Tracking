#!/bin/bash
# Resume training FCNet model up to 100 epochs

EPOCHS=${1:-100}
BATCH_SIZE=${2:-4}source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/harshini/FCNet/FCNet

python train_fish.py \
    --train_json ./datasets/fish_train_list_enhanced.json \
    --val_json ./datasets/fish_val_list_enhanced.json \
    --test_json ./datasets/fish_test_list_enhanced.json \
    --output ./saved_models_fish_combined_enhanced/ \
    --pre ./saved_models_fish_combined_enhanced/checkpoint.pth.tar \
    --epochs 100 \
    --batch_size 4 \
    --gpu 1 \
    --workers 2 \
    --lr 1e-4 \
    --print_freq 20
GPU_ID=${3:-2}

echo ==================================================
echo Resuming FCNet Training up to Epochs
echo Batch Size : $BATCH_SIZE
echo GPU Device : $GPU_ID
echo ==================================================

source /home/harshini/miniconda3/etc/profile.d/conda.sh
conda activate myenv

cd /home/harshini/FCNet/FCNet

mkdir -p ./saved_models_fcnet_100

nohup python train_fish.py     --train_json ./datasets/density_train_list.json     --val_json ./datasets/density_val_list.json     --test_json ./datasets/density_test_list.json     --output ./saved_models_fcnet_100/     --pre ./saved_models_fcnet/checkpoint.pth.tar     --epochs $EPOCHS     --batch_size $BATCH_SIZE     --gpu $GPU_ID     --workers 2     --lr 1e-4     --print_freq 20 > ./saved_models_fcnet_100/train.log 2>&1 &

PID=$!
echo 100-Epoch Training launched in background with PID $PID
echo Log file: ./saved_models_fcnet_100/train.log
