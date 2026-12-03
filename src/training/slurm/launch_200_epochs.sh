#!/bin/bash
PY="/home/harshini/miniconda3/envs/myenv/bin/python3"
DIR="/home/harshini/FCNet/FCNet"

cd "$DIR"

# Terminate any old runs
tmux kill-session -t btp_gauss_200 2>/dev/null
tmux kill-session -t btp_fidtm_200 2>/dev/null
tmux kill-session -t btp_gauss_100 2>/dev/null
tmux kill-session -t btp_fidtm_100 2>/dev/null

# Clean fresh output directories
rm -rf ./saved_models_iocfish5k_gaussian_200e ./saved_models_iocfish5k_fidtm_200e
mkdir -p ./saved_models_iocfish5k_gaussian_200e ./saved_models_iocfish5k_fidtm_200e

echo "=== Launching Fresh FCNet-Gaussian (200 Epochs) on GPU 2 ==="
tmux new-session -d -s btp_gauss_200 bash -c "cd $DIR && $PY -u train_iocfish5k_gaussian.py --gpu 2 --epochs 200 --output ./saved_models_iocfish5k_gaussian_200e > train_gaussian_200e.log 2>&1 ; bash"

echo "=== Launching Fresh FCNet-FIDTM (200 Epochs) on GPU 4 ==="
tmux new-session -d -s btp_fidtm_200 bash -c "cd $DIR && $PY -u train_iocfish5k_fidtm.py --gpu 4 --epochs 200 --output ./saved_models_iocfish5k_fidtm_200e > train_fidtm_200e.log 2>&1 ; bash"

sleep 3
echo "=== Active tmux sessions: ==="
tmux ls
