#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd ~/FCNet/FCNet

echo '=== Launching FCNet (Gaussian) on GPU 2 ==='
nohup python3 -u train_iocfish5k_gaussian.py --gpu 2 --epochs 15 > train_gaussian_15e.log 2>&1 &
PID_GAUSS=$!
echo "Gaussian PID: $PID_GAUSS"

echo '=== Launching FCNet (FIDTM) on GPU 4 ==='
nohup python3 -u train_iocfish5k_fidtm.py --gpu 4 --epochs 15 > train_fidtm_15e.log 2>&1 &
PID_FIDTM=$!
echo "FIDTM PID: $PID_FIDTM"

echo "Both training runs launched! Gaussian PID=$PID_GAUSS, FIDTM PID=$PID_FIDTM"
