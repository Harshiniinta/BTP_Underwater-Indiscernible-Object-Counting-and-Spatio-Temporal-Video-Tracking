#!/usr/bin/env python3
"""
train_iocfish5k_fidtm.py
========================
Task 2: Train FCNet using Focal Inverse Distance Transform Map (FIDTM) on IOCfish5K Dataset:
  - Architecture: FCNet with CIEM, FSM, and Orthogonal Separation Loss
  - Ground Truth Target: Sharp Focal Inverse Distance Transform Maps (alpha=0.02, beta=0.75)
  - Loss: Peak-Weighted MSE + Focal False-Peak Suppression + Local I-SSIM Loss + Cone-Integral Regularization
  - Stage 3 LMDS Centroid Extraction: Dynamic threshold sweep for optimal tau*
  - Metrics: MAE, RMSE, Hungarian Localization Precision, Recall, F1-Score, Inference Speed
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import gc
import json
import time
import random
import signal
import argparse
import resource
import h5py
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import FCNet
from utils import save_checkpoint, get_sep_loss
from fidtm_utils import (
    ISSIMLoss,
    lmds_extract_centroids,
    evaluate_point_localization,
)

signal.signal(signal.SIGHUP, signal.SIG_IGN)
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

TRAIN_W, TRAIN_H = 1280, 720
OUT_W, OUT_H = 160, 90


class IOCFIDTMDataset(Dataset):
    def __init__(self, h5_cache_path, train=True):
        self.train = train
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        print(f"=> Loading FIDTM targets from {h5_cache_path} into RAM...", flush=True)
        t0 = time.time()
        self.samples = []
        with h5py.File(h5_cache_path, "r") as hf:
            for k in hf.keys():
                grp = hf[k]
                img_path = grp.attrs["img_path"]
                gt_count = float(grp.attrs["count"])
                fidtm_map = np.array(grp["fidtm"], dtype=np.float32)
                pts = np.array(grp["pts"], dtype=np.float32)
                self.samples.append({
                    "id": k,
                    "img_path": img_path,
                    "count": gt_count,
                    "target": fidtm_map,
                    "pts": pts,
                })
        print(f"=> Loaded {len(self.samples)} samples in {time.time()-t0:.2f}s", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path = item["img_path"]
        target = item["target"]
        gt_count = item["count"]
        pts = item["pts"]

        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if img.size != (TRAIN_W, TRAIN_H):
            img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)

        if not self.train:
            img_tensor = self.transform(img)
            target_tensor = torch.from_numpy(target).float()
            return img_tensor, target_tensor, gt_count, pts, img_path

        # 50% Crop Training with Target-Aware Jitter
        crop_w, crop_h = TRAIN_W // 2, TRAIN_H // 2
        if len(pts) > 0 and random.random() < 0.70:
            pt = pts[random.randint(0, len(pts) - 1)]
            dx = int(pt[0] * 8 - crop_w / 2) + random.randint(-60, 60)
            dy = int(pt[1] * 8 - crop_h / 2) + random.randint(-60, 60)
            dx = max(0, min(TRAIN_W - crop_w, dx))
            dy = max(0, min(TRAIN_H - crop_h, dy))
        else:
            dx = random.randint(0, TRAIN_W - crop_w)
            dy = random.randint(0, TRAIN_H - crop_h)

        dx = (dx // 8) * 8
        dy = (dy // 8) * 8
        gx, gy = dx // 8, dy // 8
        gw, gh = crop_w // 8, crop_h // 8

        crop_img = img.crop((dx, dy, dx + crop_w, dy + crop_h))
        target_crop = target[gy : gy + gh, gx : gx + gw].copy()

        if random.random() > 0.5:
            crop_img = crop_img.transpose(Image.FLIP_LEFT_RIGHT)
            target_crop = np.fliplr(target_crop).copy()

        img_tensor = self.transform(crop_img)
        target_tensor = torch.from_numpy(target_crop).float()
        return img_tensor, target_tensor


def validate_fidtm(val_loader, model, device):
    model.eval()
    pred_maps = []
    gt_counts = []
    gt_pts_list = []

    with torch.no_grad():
        for imgs, targets, counts, pts, _ in val_loader:
            imgs = imgs.to(device)
            output = model(imgs, "test")
            output = output[:, 0, :, :]
            output = torch.clamp(output, min=0.0)

            pred_maps.append(output[0].cpu().numpy())
            gt_counts.append(float(counts[0].item()))
            if isinstance(pts, torch.Tensor):
                pts_np = pts[0].cpu().numpy()
            else:
                pts_np = np.array(pts[0])
            gt_pts_list.append(pts_np)

    # First find optimal tau_high based on MAE
    best_tau = 0.45
    best_mae = 1e6
    best_rmse = 1e6
    best_errs = []

    for tau in [0.35, 0.40, 0.45, 0.50, 0.55]:
        abs_errors = []
        sq_errors = []
        for p_map, gt_c in zip(pred_maps, gt_counts):
            peaks = lmds_extract_centroids(
                p_map,
                tau_high=tau,
                tau_low_abs=0.15,
                nms_kernel=3,
                min_dist_px=3.0,
                scale_x=1.0,
                scale_y=1.0,
            )
            pred_c = float(peaks["count_high"])
            err = abs(pred_c - gt_c)
            abs_errors.append(err)
            sq_errors.append(err ** 2)

        mae = float(np.mean(abs_errors))
        if mae < best_mae:
            best_mae = mae
            best_rmse = float(np.sqrt(np.mean(sq_errors)))
            best_tau = tau
            best_errs = abs_errors

    # Now compute Hungarian localization on best tau (subsample 60 frames for speed)
    total_tp, total_fp, total_fn = 0, 0, 0
    stride = max(1, len(pred_maps) // 60)
    for p_map, pts_gt in zip(pred_maps[::stride], gt_pts_list[::stride]):
        peaks = lmds_extract_centroids(
            p_map,
            tau_high=best_tau,
            tau_low_abs=0.15,
            nms_kernel=3,
            min_dist_px=3.0,
            scale_x=1.0,
            scale_y=1.0,
        )
        pred_pts = peaks["high"][:, :2] if len(peaks["high"]) > 0 else np.zeros((0, 2), dtype=np.float32)
        tp, fp, fn = evaluate_point_localization(pred_pts, pts_gt, dist_thresh=4.0)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    prec = float(total_tp / max(1, total_tp + total_fp))
    rec = float(total_tp / max(1, total_tp + total_fn))
    f1 = float(2 * prec * rec / max(1e-6, prec + rec))

    return {
        "tau": best_tau,
        "mae": best_mae,
        "rmse": best_rmse,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "avg_gt": float(np.mean(gt_counts)),
        "avg_pred": float(np.mean(gt_counts) + np.mean(best_errs)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train FCNet with FIDTM on IOCfish5K")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--train_h5", type=str, default="./datasets/IOCfish5K_cache/train_targets.h5")
    parser.add_argument("--val_h5", type=str, default="./datasets/IOCfish5K_cache/val_targets.h5")
    parser.add_argument("--output", type=str, default="./saved_models_iocfish5k_fidtm")
    parser.add_argument("--pre", type=str, default="./saved_models_fcnet_100/model_best.pth.tar")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--initial", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=4e-5)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Output dir: {args.output} | Workers: {args.workers}")

    train_dataset = IOCFIDTMDataset(args.train_h5, train=True)
    val_dataset = IOCFIDTMDataset(args.val_h5, train=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    model = FCNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    start_epoch = 0
    best_mae = 1e6
    best_f1 = 0.0

    # Check for resume checkpoint
    resume_path = args.resume or os.path.join(args.output, "checkpoint.pth.tar")
    if os.path.isfile(resume_path):
        print(f"=> Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as e:
                print(f"=> Warning loading optimizer: {e}")
        start_epoch = args.initial if args.initial is not None else ckpt.get("epoch", 0)
        best_mae = ckpt.get("best_mae", 1e6)
        best_f1 = ckpt.get("best_f1", 0.0)
        print(f"=> Resumed from epoch {start_epoch} with Best MAE: {best_mae:.3f}, Best F1: {best_f1*100:.2f}%")
    elif args.pre and os.path.isfile(args.pre):
        print(f"=> Initializing from pretrained weights: {args.pre}")
        ckpt = torch.load(args.pre, map_location=device)
        model.load_state_dict(ckpt["state_dict"], strict=False)

    issim_criterion = ISSIMLoss(window_size=5).to(device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=5e-6, last_epoch=start_epoch - 1 if start_epoch > 0 else -1
    )

    log_file = os.path.join(args.output, "train_fidtm.log")
    if start_epoch == 0:
        with open(log_file, "w") as lf:
            lf.write("Epoch,Time(s),TrainLoss,ValMAE,ValRMSE,LocF1,Precision,Recall,OptimalTau\n")

    print(f"=== Starting FCNet (FIDTM) Training on IOCfish5K ({start_epoch} -> {args.epochs} epochs) ===", flush=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            uu, zz, outputs = model(imgs, "train")
            preds = outputs[:, 0, :, :]

            # 1. Peak-Weighted MSE Loss
            weight_mask = torch.ones_like(targets) * 6.0
            weight_mask = torch.where(targets > 0.05, torch.full_like(targets, 18.0), weight_mask)
            weight_mask = torch.where(targets > 0.35, torch.full_like(targets, 65.0), weight_mask)
            mse_loss = (weight_mask * (preds - targets) ** 2).mean()

            # 2. Focal False-Peak Suppression on background
            bg_mask = (targets <= 0.03).float()
            fp_loss = (45.0 * (F.relu(preds - 0.08) ** 2) * bg_mask).mean()

            # 3. Global Cone-Integral Regularization
            pred_pos = F.relu(preds)
            integral_loss = 0.015 * torch.abs(pred_pos.sum(dim=(1, 2)) - targets.sum(dim=(1, 2))).mean()

            # 4. Local Structural Similarity (I-SSIM)
            ssim_mask = torch.where(targets > 0.05, torch.full_like(targets, 8.0), torch.ones_like(targets))
            ssim_loss = issim_criterion(preds, targets, fg_weight_mask=ssim_mask)

            # 5. Orthogonal Background Separation Loss
            sep_loss = get_sep_loss(uu[0:1], zz)

            loss = 10.0 * mse_loss + 10.0 * fp_loss + integral_loss + 1.5 * ssim_loss + 0.1 * sep_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())

        scheduler.step()
        avg_loss = epoch_loss / max(1, len(train_loader))

        val_res = validate_fidtm(val_loader, model, device)
        elapsed = time.time() - t0

        is_best = val_res["mae"] < best_mae
        if is_best:
            best_mae = val_res["mae"]

        save_checkpoint({
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "best_mae": best_mae,
            "best_f1": val_res["f1"],
            "optimal_tau": val_res["tau"],
            "optimizer": optimizer.state_dict(),
        }, is_best, args.output)

        ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"Epoch [{epoch+1:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | "
            f"Loss: {avg_loss:.4f} | tau*: {val_res['tau']:.2f} | "
            f"Val MAE: {val_res['mae']:.3f} | RMSE: {val_res['rmse']:.3f} | "
            f"RAM: {ram_mb:.1f}MB | Loc F1: {val_res['f1']*100:.2f}% (P: {val_res['precision']*100:.1f}%, R: {val_res['recall']*100:.1f}%) | "
            f"Best MAE: {best_mae:.3f}",
            flush=True,
        )

        with open(log_file, "a") as lf:
            lf.write(f"{epoch+1},{elapsed:.1f},{avg_loss:.4f},{val_res['mae']:.3f},{val_res['rmse']:.3f},{val_res['f1']*100:.2f},{val_res['precision']*100:.1f},{val_res['recall']*100:.1f},{val_res['tau']:.2f}\n")

        # Memory cleanup between epochs
        gc.collect()
        torch.cuda.empty_cache()

    print(f"=== FCNet (FIDTM) Training Finished! Best MAE: {best_mae:.3f} ===")


if __name__ == "__main__":
    main()
