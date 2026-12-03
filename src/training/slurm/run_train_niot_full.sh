#!/usr/bin/env bash
set -e

GPU_ID=${1:-2}
EPOCHS=${2:-100}
LR=${3:-2e-5}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd ~/FCNet/FCNet

mkdir -p ./saved_models_niot_full

# Back up previous logs if present
if [ -f ./saved_models_niot_full/train.log ]; then
    mv ./saved_models_niot_full/train.log ./saved_models_niot_full/train_backup_$(date +%Y%m%d_%H%M%S).log
fi

echo "=========================================================="
echo "Starting FCNet 100-Epoch Training on NIoT Full Dataset"
echo "Dataset:    datasets/NIoT_full_dataset/ (2,374 frames)"
echo "Output:     saved_models_niot_full/"
echo "Pretrained: saved_models_fcnet_100/model_best.pth.tar"
echo "Epochs:     $EPOCHS"
echo "LR:         $LR"
echo "GPU Device: CUDA_VISIBLE_DEVICES=$GPU_ID"
echo "=========================================================="

nohup env CUDA_VISIBLE_DEVICES=$GPU_ID python -u train.py \
    --train_json ./datasets/NIoT_full_dataset/density_train_list.json \
    --val_json   ./datasets/NIoT_full_dataset/density_val_list.json \
    --output     ./saved_models_niot_full/ \
    --pre        ./saved_models_fcnet_100/model_best.pth.tar \
    --epochs     $EPOCHS \
    --lr         $LR \
    > ./saved_models_niot_full/train.log 2>&1 &

PID=$!
echo "Training launched in background with PID: $PID"
echo "Log file: ./saved_models_niot_full/train.log"
