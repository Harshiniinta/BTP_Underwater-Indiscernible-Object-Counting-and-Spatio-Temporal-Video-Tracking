#!/bin/bash
PY="/home/harshini/miniconda3/envs/myenv/bin/python3"
DIR="/home/harshini/FCNet/FCNet"

tmux kill-session -t btp_gauss_100 2>/dev/null
tmux kill-session -t btp_fidtm_100 2>/dev/null

echo "=== Launching FCNet-Gaussian (100 epochs) in tmux [btp_gauss_100] on GPU 2 ==="
tmux new-session -d -s btp_gauss_100 "cd $DIR && $PY -u train_iocfish5k_gaussian.py --gpu 2 --epochs 100 --initial 5 2>&1 | tee train_gaussian_100e.log"

echo "=== Launching FCNet-FIDTM (100 epochs) in tmux [btp_fidtm_100] on GPU 4 ==="
tmux new-session -d -s btp_fidtm_100 "cd $DIR && $PY -u train_iocfish5k_fidtm.py --gpu 4 --epochs 100 --initial 5 2>&1 | tee train_fidtm_100e.log"

sleep 2
echo "=== Active tmux sessions: ==="
tmux ls
