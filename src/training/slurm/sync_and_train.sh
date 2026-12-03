#!/bin/bash
# sync_and_train.sh
# Copies fixed files to DGX-1 and launches training automatically.
# Run this ONCE from your Mac terminal: bash sync_and_train.sh
#
# DATASET OPTIONS:
#   full       → trains on ~2374 frames (465 Combined + 1909 NIoT fish+coral)  [default]
#   fish_only  → trains on 461 fish-only NIoT frames (original smaller dataset)
#
# Usage:
#   bash sync_and_train.sh            # defaults to full dataset
#   bash sync_and_train.sh fish_only  # original fish-only dataset

DGX="harshini@10.250.1.94"
REMOTE="~/FCNet/FCNet"
LOCAL="/Users/harshiniinta/Desktop/BTP/FCNet/FCNet"
MODE="${1:-full}"

echo "=== Step 1: Copying fixed files to DGX-1 ==="
scp "$LOCAL/image.py" "$LOCAL/train.py" "$LOCAL/eval_niot.py" \
    "$LOCAL/process_full_dataset.py" "$DGX:$REMOTE/"
echo "Files copied successfully."

echo ""
echo "=== Step 2: Patching image.py on DGX-1 (if not already patched) ==="
ssh "$DGX" "
cd ~/FCNet/FCNet
python -c \"
c = open('image.py').read()
if 'TRAIN_W' not in c and '640, 480' not in c:
    old = \\\"    target = np.asarray(gt_file['kpoint'])\\\"
    new = \\\"    target = np.asarray(gt_file['kpoint'])\\n    if img.size != (640, 480):\\n        img = img.resize((640, 480), Image.BILINEAR)\\n        target = cv2.resize(target, (640, 480), cv2.INTER_CUBIC)\\\"
    open('image.py', 'w').write(c.replace(old, new, 1))
    print('image.py patched on DGX-1!')
else:
    print('image.py already patched, skipping.')
\"
"

if [ "$MODE" = "fish_only" ]; then
    echo ""
    echo "=== Step 3 [fish_only]: Training on NIoT_fish_only (461 frames) ==="
    ssh "$DGX" "
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate myenv
    cd ~/FCNet/FCNet
    mkdir -p saved_models_niot_original
    CUDA_VISIBLE_DEVICES=2 python train.py \
        --train_json ./datasets/NIoT_fish_only/density_train_list.json \
        --val_json   ./datasets/NIoT_fish_only/density_val_list.json \
        --output     ./saved_models_niot_original/ \
        --pre        ./saved_models_fcnet_100/model_best.pth.tar \
        --epochs 100 \
        2>&1 | tee ./saved_models_niot_original/train.log
    echo '=== Training complete! Running evaluation... ==='
    CUDA_VISIBLE_DEVICES=2 python eval_niot.py \
        --data_dir  ./datasets/NIoT_fish_only/images \
        --output    ./saved_models_niot_original/ \
        --save_path ./saved_models_niot_original/results_niot_original.txt
    "
    echo ""
    echo "=== ALL DONE! Results saved to saved_models_niot_original/results_niot_original.txt ==="

else
    echo ""
    echo "=== Step 3 [full]: Preprocessing full dataset (if not done) ==="
    ssh "$DGX" "
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate myenv
    cd ~/FCNet/FCNet
    if [ ! -f ./datasets/NIoT_full_dataset/density_train_list.json ]; then
        echo 'Running preprocessing...'
        python process_full_dataset.py \
            --combined_dir ./Combined_fish_frames \
            --niot_zip     ./NIoT_Fish_Coral_both-20260929T082836Z-1-001.zip \
            --output_dir   ./datasets/NIoT_full_dataset \
            --sigma 4.0
    else
        echo 'Preprocessing already done, skipping.'
    fi
    "

    echo ""
    echo "=== Step 4 [full]: Training on NIoT_full_dataset (~2374 frames) ==="
    ssh "$DGX" "
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate myenv
    cd ~/FCNet/FCNet
    mkdir -p saved_models_niot_full
    CUDA_VISIBLE_DEVICES=2 python train.py \
        --train_json ./datasets/NIoT_full_dataset/density_train_list.json \
        --val_json   ./datasets/NIoT_full_dataset/density_val_list.json \
        --output     ./saved_models_niot_full/ \
        --pre        ./saved_models_fcnet_100/model_best.pth.tar \
        --epochs 100 \
        2>&1 | tee ./saved_models_niot_full/train.log
    echo '=== Training complete! Running evaluation... ==='
    CUDA_VISIBLE_DEVICES=2 python eval_niot.py \
        --data_dir  ./datasets/NIoT_full_dataset/images \
        --output    ./saved_models_niot_full/ \
        --save_path ./saved_models_niot_full/results_niot_full.txt
    "
    echo ""
    echo "=== ALL DONE! Results saved to saved_models_niot_full/results_niot_full.txt ==="
fi
