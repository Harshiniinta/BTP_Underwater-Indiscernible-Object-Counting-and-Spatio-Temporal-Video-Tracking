import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
#!/usr/bin/env python3
"""
train_fidtm.py
==============
Memory-Safe & Fast Stage 2 & 3 Training Pipeline for Post-Midsem FCNet-FIDTM:
  - Pre-caches ONLY the lightweight (90x160) float16 FIDTM ground-truth maps and GT centroids
    (< 55 MB total host RAM, respecting DGX per-user cgroup memory limits).
  - Applies Stage 1 Quality-Gated Optical Restoration on the cropped patch during training
    (4x faster CPU preprocessing).
  - Trains with Peak-Weighted MSE + Focal Coral False-Peak Suppression + Global Integral Regularization
    + Local Structural Similarity (I-SSIM) + Orthogonal Separation Loss.
  - Validates every epoch using Stage 3 LMDS and calibrates optimal `tau_high`.
"""

import os
import sys
import gc
import json
import time
import random
import signal
import argparse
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
from stage1_restoration import restore_underwater_image
from fidtm_utils import (
    extract_gt_points_from_kpoint,
    generate_fidtm_from_points,
    ISSIMLoss,
    lmds_extract_centroids,
    evaluate_point_localization,
)

signal.signal(signal.SIGHUP, signal.SIG_IGN)
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_W, TRAIN_H = 1280, 720


def build_gt_cache(unique_paths):
    """Pre-computes only the lightweight (90x160) FIDTM targets and GT point lists (~55 MB total)."""
    cache = {}
    t0 = time.time()
    out_w, out_h = TRAIN_W // 8, TRAIN_H // 8
    print(f"=> Pre-computing lightweight (90x160) FIDTM targets for {len(unique_paths)} frames...")
    sys.stdout.flush()
    for idx, img_path in enumerate(unique_paths):
        gt_path = img_path.replace(".jpg", ".h5")
        pts_xy = np.zeros((0, 2), dtype=np.float32)
        if os.path.exists(gt_path):
            with h5py.File(gt_path, "r") as hf:
                if "kpoint" in hf:
                    kp = np.asarray(hf["kpoint"], dtype=np.float32)
                    pts_xy = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)

        pts_grid = pts_xy / 8.0 if len(pts_xy) > 0 else pts_xy
        full_fidtm = generate_fidtm_from_points(
            pts_grid, out_h=out_h, out_w=out_w, alpha=0.02, beta=0.75, scale_to_full=2.5
        )
        cache[img_path] = (pts_xy, full_fidtm.astype(np.float16))
    print(f"=> GT FIDTM cache ready in {time.time()-t0:.1f}s (~55 MB RAM)")
    sys.stdout.flush()
    return cache


class FastFIDTMDataset(Dataset):
    def __init__(self, img_paths, gt_cache, train=True, use_restoration=True):
        self.img_paths = img_paths
        self.gt_cache = gt_cache
        self.train = train
        self.use_restoration = use_restoration
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        pts_xy, full_fidtm_fp16 = self.gt_cache[img_path]
        full_fidtm = full_fidtm_fp16.astype(np.float32)

        img = Image.open(img_path).convert("RGB")
        if img.size != (TRAIN_W, TRAIN_H):
            img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)

        if not self.train:
            if self.use_restoration:
                img = restore_underwater_image(img, gated=True)
            img_tensor = self.transform(img)
            target_tensor = torch.from_numpy(full_fidtm).float()
            return img_tensor, target_tensor, len(pts_xy), img_path

        crop_w, crop_h = TRAIN_W // 2, TRAIN_H // 2
        if len(pts_xy) > 0 and random.random() < 0.70:
            pt = pts_xy[random.randint(0, len(pts_xy) - 1)]
            dx = int(pt[0] - crop_w / 2) + random.randint(-80, 80)
            dy = int(pt[1] - crop_h / 2) + random.randint(-80, 80)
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
        if self.use_restoration:
            crop_img = restore_underwater_image(crop_img, gated=True)

        fidtm_crop = full_fidtm[gy : gy + gh, gx : gx + gw].copy()

        if random.random() > 0.5:
            crop_img = crop_img.transpose(Image.FLIP_LEFT_RIGHT)
            fidtm_crop = np.fliplr(fidtm_crop).copy()

        img_tensor = self.transform(crop_img)
        target_tensor = torch.from_numpy(fidtm_crop).float()
        return img_tensor, target_tensor


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 2 FCNet-FIDTM with I-SSIM & LMDS")
    parser.add_argument("--train_json", type=str, default="./datasets/NIoT_full_dataset/density_train_list.json")
    parser.add_argument("--val_json", type=str, default="./datasets/NIoT_full_dataset/density_val_list.json")
    parser.add_argument("--output", type=str, default="./saved_models_niot_fidtm/")
    parser.add_argument("--pre", type=str, default="./saved_models_niot_balanced/model_best.pth.tar")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--use_restoration", action="store_true", default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f"Using device: {DEVICE}")

    with open(args.train_json, "r") as f:
        raw_train_list = json.load(f)
    with open(args.val_json, "r") as f:
        val_list = json.load(f)

    all_unique = sorted(list(set(raw_train_list + val_list)))
    gt_cache = build_gt_cache(all_unique)

    pos_samples, neg_samples = [], []
    for p in raw_train_list:
        if len(gt_cache[p][0]) > 0:
            pos_samples.append(p)
        else:
            neg_samples.append(p)

    mult = max(1, round(len(neg_samples) / max(1, len(pos_samples))))
    train_list = (pos_samples * mult) + neg_samples
    print(
        f"=> Balanced FIDTM Training Set: {len(pos_samples)} pos (x{mult}) + {len(neg_samples)} neg = {len(train_list)} frames/epoch"
    )

    model = FCNet().to(DEVICE)
    if args.pre and os.path.isfile(args.pre):
        print(f"=> Initializing from pretrained checkpoint: {args.pre}")
        ckpt = torch.load(args.pre, map_location=DEVICE)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        del ckpt
        gc.collect()

    issim_criterion = ISSIMLoss(window_size=5).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-6)

    train_dataset = FastFIDTMDataset(train_list, gt_cache, train=True, use_restoration=args.use_restoration)
    val_dataset = FastFIDTMDataset(val_list, gt_cache, train=False, use_restoration=args.use_restoration)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    best_score = -1e9
    best_mae = 1e6
    best_f1 = 0.0
    best_tau = 0.50

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0

        for imgs, targets in train_loader:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)

            uu, zz, outputs = model(imgs, "train")
            preds = outputs[:, 0, :, :]

            # 1. Peak-Weighted MSE Loss
            weight_mask = torch.ones_like(targets) * 6.0
            weight_mask = torch.where(targets > 0.05, torch.full_like(targets, 18.0), weight_mask)
            weight_mask = torch.where(targets > 0.35, torch.full_like(targets, 65.0), weight_mask)
            mse_loss = (weight_mask * (preds - targets) ** 2).mean()

            # 2. Focal Coral False-Peak Suppression
            bg_mask = (targets <= 0.03).float()
            coral_fp_loss = (45.0 * (F.relu(preds - 0.08) ** 2) * bg_mask).mean()

            # 3. Global Cone-Integral Regularization
            pred_pos = F.relu(preds)
            integral_loss = 0.015 * torch.abs(pred_pos.sum(dim=(1, 2)) - targets.sum(dim=(1, 2))).mean()

            # 4. Local I-SSIM + Feature-Background Separation Loss
            ssim_mask = torch.where(targets > 0.05, torch.full_like(targets, 8.0), torch.ones_like(targets))
            ssim_loss = issim_criterion(preds, targets, fg_weight_mask=ssim_mask)
            sep_loss = get_sep_loss(uu[0, :, :, :].unsqueeze(0), zz)

            loss = 10.0 * mse_loss + 10.0 * coral_fp_loss + integral_loss + 1.5 * ssim_loss + 0.1 * sep_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())

        scheduler.step()
        avg_loss = epoch_loss / max(1, len(train_loader))

        val_metrics = validate_lmds_sweep(val_loader, gt_cache, model)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch+1:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | "
            f"Loss: {avg_loss:.4f} | tau*: {val_metrics['tau_high']:.2f} | "
            f"LMDS MAE: {val_metrics['mae']:.3f} | RMSE: {val_metrics['rmse']:.3f} | "
            f"Avg GT: {val_metrics['avg_gt']:.2f} vs Pred: {val_metrics['avg_pred']:.2f} | "
            f"Loc F1: {val_metrics['f1']*100:.2f}% (P: {val_metrics['precision']*100:.1f}%, R: {val_metrics['recall']*100:.1f}%)"
        )
        sys.stdout.flush()

        score = val_metrics["f1"] * 100.0 - val_metrics["mae"] * 4.0
        is_best = (score > best_score) and (0.8 <= val_metrics["avg_pred"] <= 5.5)
        if is_best:
            best_score = score
            best_mae = val_metrics["mae"]
            best_f1 = val_metrics["f1"]
            best_tau = val_metrics["tau_high"]
            print(
                f" * [NEW BEST FIDTM MODEL] Epoch {epoch+1}: LMDS MAE={best_mae:.4f}, "
                f"RMSE={val_metrics['rmse']:.4f}, Loc F1={best_f1*100:.2f}% (tau_high={best_tau:.2f})"
            )
            sys.stdout.flush()

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "best_prec1": best_mae,
                "best_f1": best_f1,
                "best_tau_high": best_tau,
                "val_metrics": val_metrics,
                "optimizer": optimizer.state_dict(),
            },
            is_best,
            args.output,
            filename="checkpoint.pth.tar",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def validate_lmds_sweep(val_loader, gt_cache, model):
    model.eval()
    pred_maps = []
    gt_pts_list = []

    with torch.no_grad():
        for imgs, targets, gt_counts, img_paths in val_loader:
            imgs = imgs.to(DEVICE)
            pm = torch.clamp(model(imgs, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
            pred_maps.append(pm)
            gt_pts_list.append(gt_cache[img_paths[0]][0])

    best_res = None
    best_s = -1e9
    for tau in [0.35, 0.42, 0.48, 0.54, 0.60, 0.66]:
        mae, mse = 0.0, 0.0
        total_gt, total_pred = 0.0, 0.0
        total_tp, total_fp, total_fn = 0, 0, 0

        for pm, gt_pts in zip(pred_maps, gt_pts_list):
            lmds_out = lmds_extract_centroids(
                pm, tau_high=tau, tau_low_abs=0.15, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
            )
            pred_pts = lmds_out["high"]
            pred_cnt = float(len(pred_pts))
            gt_cnt = float(len(gt_pts))

            err = abs(pred_cnt - gt_cnt)
            mae += err
            mse += err ** 2
            total_gt += gt_cnt
            total_pred += pred_cnt

            tp, fp, fn = evaluate_point_localization(
                pred_pts[:, :2] if len(pred_pts) > 0 else np.zeros((0, 2)),
                gt_pts,
                dist_thresh=35.0,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

        n = len(pred_maps)
        m_mae = mae / n
        m_rmse = (mse / n) ** 0.5
        avg_gt = total_gt / n
        avg_pred = total_pred / n
        precision = total_tp / max(1, total_tp + total_fp)
        recall = total_tp / max(1, total_tp + total_fn)
        f1 = 2 * precision * recall / max(1e-8, precision + recall)

        s = f1 * 100.0 - m_mae * 4.0 - abs(avg_pred - avg_gt) * 3.0
        if s > best_s:
            best_s = s
            best_res = {
                "tau_high": tau,
                "mae": m_mae,
                "rmse": m_rmse,
                "avg_gt": avg_gt,
                "avg_pred": avg_pred,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
    return best_res


if __name__ == "__main__":
    main()
