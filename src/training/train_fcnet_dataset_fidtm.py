#!/usr/bin/env python3
"""
train_fcnet_dataset_fidtm.py
============================
Train FCNet using FIDTM (Focal Inverse Distance Transform Maps) on the official FCNet Benchmark Dataset:
  - Dataset: FCNet benchmark (1568 train, 336 val, 336 test)
  - Target: FIDTM (Focal Inverse Distance Transform) anchored at 1.0 at fish centroids
  - Loss: Peak-Weighted MSE + Focal False-Peak Suppression + Local I-SSIM + Orthogonal Separation Loss
  - Stage 3 LMDS Centroid Extraction: Dynamic threshold sweep for optimal tau*
  - Comprehensive Output Metrics: MAE, RMSE, NAE, Localization Precision, Recall, F1, Latency & FPS
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import gc
import json
import time
import random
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

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_W, TRAIN_H = 1280, 720


def build_gt_cache(unique_paths):
    cache = {}
    t0 = time.time()
    out_w, out_h = TRAIN_W // 8, TRAIN_H // 8
    print(f"=> Pre-computing lightweight (90x160) FIDTM targets for {len(unique_paths)} frames...", flush=True)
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
    print(f"=> GT FIDTM cache ready in {time.time()-t0:.1f}s", flush=True)
    return cache


class FastFIDTMDataset(Dataset):
    def __init__(self, img_paths, gt_cache, train=True):
        self.img_paths = img_paths
        self.gt_cache = gt_cache
        self.train = train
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
            img_tensor = self.transform(img)
            target_tensor = torch.from_numpy(full_fidtm).float()
            return img_tensor, target_tensor, len(pts_xy), img_path

        crop_w, crop_h = TRAIN_W // 2, TRAIN_H // 2
        if len(pts_xy) > 0:
            pt = pts_xy[random.randint(0, len(pts_xy) - 1)]
            dx = int(pt[0] - crop_w / 2) + random.randint(-40, 40)
            dy = int(pt[1] - crop_h / 2) + random.randint(-40, 40)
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
        fidtm_crop = full_fidtm[gy : gy + gh, gx : gx + gw].copy()

        if random.random() > 0.5:
            crop_img = crop_img.transpose(Image.FLIP_LEFT_RIGHT)
            fidtm_crop = np.fliplr(fidtm_crop).copy()

        img_tensor = self.transform(crop_img)
        target_tensor = torch.from_numpy(fidtm_crop).float()
        return img_tensor, target_tensor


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
    best_mae = 1e9

    for tau in [0.25, 0.32, 0.38, 0.45, 0.52, 0.60]:
        mae, mse, nae = 0.0, 0.0, 0.0
        total_gt, total_pred = 0.0, 0.0
        total_tp, total_fp, total_fn = 0, 0, 0

        for pm, gt_pts in zip(pred_maps, gt_pts_list):
            lmds_out = lmds_extract_centroids(
                pm, tau_high=tau, tau_low_abs=0.15, min_dist_px=14.0, scale_x=8.0, scale_y=8.0
            )
            pred_pts = lmds_out["high"]
            pred_cnt = float(len(pred_pts))
            gt_cnt = float(len(gt_pts))

            err = abs(pred_cnt - gt_cnt)
            mae += err
            mse += err ** 2
            total_gt += gt_cnt
            total_pred += pred_cnt
            if gt_cnt > 0:
                nae += err / gt_cnt

            tp, fp, fn = evaluate_point_localization(
                pred_pts[:, :2] if len(pred_pts) > 0 else np.zeros((0, 2)),
                gt_pts,
                dist_thresh=35.0,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

        n = len(pred_maps)
        val_mae = mae / n
        val_rmse = np.sqrt(mse / n)
        val_nae = nae / n
        prec = total_tp / max(1, total_tp + total_fp)
        rec = total_tp / max(1, total_tp + total_fn)
        f1 = 2 * prec * rec / max(1e-8, prec + rec)

        if val_mae < best_mae:
            best_mae = val_mae
            best_res = {
                "tau_high": tau,
                "mae": val_mae,
                "rmse": val_rmse,
                "nae": val_nae,
                "avg_gt": total_gt / n,
                "avg_pred": total_pred / n,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
    return best_res


def evaluate_test_set(test_loader, gt_cache, model, tau_high=0.38):
    model.eval()
    mae, mse, nae = 0.0, 0.0, 0.0
    total_gt, total_pred = 0.0, 0.0
    total_tp, total_fp, total_fn = 0, 0, 0
    latencies = []

    with torch.no_grad():
        for imgs, targets, gt_counts, img_paths in test_loader:
            imgs = imgs.to(DEVICE)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            pm = torch.clamp(model(imgs, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
            lmds_out = lmds_extract_centroids(
                pm, tau_high=tau_high, tau_low_abs=0.15, min_dist_px=14.0, scale_x=8.0, scale_y=8.0
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            latencies.append(t1 - t0)

            pred_pts = lmds_out["high"]
            pred_cnt = float(len(pred_pts))
            gt_pts = gt_cache[img_paths[0]][0]
            gt_cnt = float(len(gt_pts))

            err = abs(pred_cnt - gt_cnt)
            mae += err
            mse += err ** 2
            total_gt += gt_cnt
            total_pred += pred_cnt
            if gt_cnt > 0:
                nae += err / gt_cnt

            tp, fp, fn = evaluate_point_localization(
                pred_pts[:, :2] if len(pred_pts) > 0 else np.zeros((0, 2)),
                gt_pts,
                dist_thresh=35.0,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

    n = len(latencies)
    test_mae = mae / n
    test_rmse = np.sqrt(mse / n)
    test_nae = nae / n
    prec = total_tp / max(1, total_tp + total_fp)
    rec = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    mean_lat_ms = float(np.mean(latencies) * 1000.0)
    fps = 1000.0 / max(1e-3, mean_lat_ms)

    return {
        "num_test_frames": n,
        "tau_high_used": tau_high,
        "mae": round(test_mae, 4),
        "rmse": round(test_rmse, 4),
        "nae": round(test_nae, 4),
        "avg_gt_per_image": round(total_gt / n, 4),
        "avg_pred_per_image": round(total_pred / n, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "latency_ms": round(mean_lat_ms, 2),
        "throughput_fps": round(fps, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Train FCNet using FIDTM on FCNet dataset")
    parser.add_argument("--train_json", type=str, default="./datasets/density_train_list.json")
    parser.add_argument("--val_json", type=str, default="./datasets/density_val_list.json")
    parser.add_argument("--test_json", type=str, default="./datasets/density_test_list.json")
    parser.add_argument("--output", type=str, default="./saved_models_fcnet_dataset_fidtm/")
    parser.add_argument("--pre", type=str, default="./saved_models_fcnet_100/model_best.pth.tar")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    print(f"=== Training FCNet using FIDTM on FCNet Benchmark Dataset ===", flush=True)
    print(f"Device: {DEVICE}", flush=True)

    with open(args.train_json, "r") as f:
        train_list = json.load(f)
    with open(args.val_json, "r") as f:
        val_list = json.load(f)
    with open(args.test_json, "r") as f:
        test_list = json.load(f)

    all_unique = sorted(list(set(train_list + val_list + test_list)))
    gt_cache = build_gt_cache(all_unique)

    train_dataset = FastFIDTMDataset(train_list, gt_cache, train=True)
    val_dataset = FastFIDTMDataset(val_list, gt_cache, train=False)
    test_dataset = FastFIDTMDataset(test_list, gt_cache, train=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=1)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

    print(f"=> Loaded dataset: {len(train_list)} train, {len(val_list)} val, {len(test_list)} test", flush=True)

    model = FCNet().to(DEVICE)

    if os.path.exists(args.pre):
        print(f"=> Initializing weights from {args.pre}", flush=True)
        ckpt = torch.load(args.pre, map_location=DEVICE)
        model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        print("=> No pretrained checkpoint found, training from ImageNet initialization.", flush=True)

    issim_criterion = ISSIMLoss(window_size=7).to(DEVICE)
    optimizer = torch.optim.Adam(
        [
            {"params": model.frontend.parameters(), "lr": args.lr * 0.2},
            {"params": model.conv.parameters(), "lr": args.lr},
            {"params": model.cc.parameters(), "lr": args.lr},
            {"params": model.dicm1.parameters(), "lr": args.lr},
            {"params": model.dicm2.parameters(), "lr": args.lr},
            {"params": model.dicm3.parameters(), "lr": args.lr},
            {"params": model.backend.parameters(), "lr": args.lr},
            {"params": model.output_layer.parameters(), "lr": args.lr * 2.0},
        ],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_mae = 1e6
    best_tau = 0.38
    best_val_metrics = None

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0

        for imgs, targets in train_loader:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)

            uu, zz, outputs = model(imgs, "train")
            preds = outputs[:, 0, :, :]

            # Peak-weighted loss
            weight_mask = torch.ones_like(targets) * 4.0
            weight_mask = torch.where(targets > 0.05, torch.full_like(targets, 15.0), weight_mask)
            weight_mask = torch.where(targets > 0.35, torch.full_like(targets, 60.0), weight_mask)
            mse_loss = (weight_mask * (preds - targets) ** 2).mean()

            # Global count regularization
            pred_pos = F.relu(preds)
            integral_loss = 0.01 * torch.abs(pred_pos.sum(dim=(1, 2)) - targets.sum(dim=(1, 2))).mean()

            # Local I-SSIM & separation loss
            ssim_mask = torch.where(targets > 0.05, torch.full_like(targets, 6.0), torch.ones_like(targets))
            ssim_loss = issim_criterion(preds, targets, fg_weight_mask=ssim_mask)
            sep_loss = get_sep_loss(uu[0, :, :, :].unsqueeze(0), zz)

            loss = 10.0 * mse_loss + integral_loss + 1.5 * ssim_loss + 0.1 * sep_loss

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
            f"LMDS MAE: {val_metrics['mae']:.3f} | RMSE: {val_metrics['rmse']:.3f} | NAE: {val_metrics['nae']:.3f} | "
            f"Avg GT: {val_metrics['avg_gt']:.1f} vs Pred: {val_metrics['avg_pred']:.1f} | "
            f"Loc F1: {val_metrics['f1']*100:.2f}% (P: {val_metrics['precision']*100:.1f}%, R: {val_metrics['recall']*100:.1f}%)",
            flush=True,
        )

        is_best = val_metrics["mae"] < best_mae
        if is_best:
            best_mae = val_metrics["mae"]
            best_tau = val_metrics["tau_high"]
            best_val_metrics = val_metrics
            print(
                f"  >>> [NEW BEST MODEL] Epoch {epoch+1}: Val MAE={best_mae:.3f}, RMSE={val_metrics['rmse']:.3f}, F1={val_metrics['f1']*100:.2f}% (tau*={best_tau:.2f})",
                flush=True,
            )

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "best_prec1": best_mae,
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

    # Final Evaluation on the Held-Out Test Set (336 frames)
    print("\n=======================================================", flush=True)
    print("[FINAL TEST EVALUATION] Evaluating Best Model on Held-Out Test Set", flush=True)
    print("=======================================================", flush=True)
    best_ckpt_path = os.path.join(args.output, "model_best.pth.tar")
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        best_tau = ckpt.get("best_tau_high", best_tau)
        if best_val_metrics is None:
            best_val_metrics = ckpt.get("val_metrics")

    test_metrics = evaluate_test_set(test_loader, gt_cache, model, tau_high=best_tau)
    test_metrics["val_metrics"] = best_val_metrics

    with open(os.path.join(args.output, "results_fcnet_fidtm.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    print("\n" + "="*65, flush=True)
    print("       FCNet + FIDTM ON FCNet BENCHMARK DATASET: RESULTS", flush=True)
    print("" + "="*65, flush=True)
    print(f"  Held-Out Test Frames        : {test_metrics['num_test_frames']}", flush=True)
    print(f"  Optimal LMDS Threshold tau* : {test_metrics['tau_high_used']}", flush=True)
    print(f"  Ground Truth Average Count  : {test_metrics['avg_gt_per_image']:.2f} fish / image", flush=True)
    print(f"  Predicted Average Count     : {test_metrics['avg_pred_per_image']:.2f} fish / image", flush=True)
    print(f"  Mean Absolute Error (MAE)   : {test_metrics['mae']:.4f}", flush=True)
    print(f"  Root Mean Squared Error(RMSE: {test_metrics['rmse']:.4f}", flush=True)
    print(f"  Normalized Abs. Error (NAE) : {test_metrics['nae']:.4f} ({test_metrics['nae']*100:.2f}%)", flush=True)
    print(f"  Spatial Point Precision     : {test_metrics['precision']*100:.2f}%", flush=True)
    print(f"  Spatial Point Recall        : {test_metrics['recall']*100:.2f}%", flush=True)
    print(f"  Point Localization F1-Score : {test_metrics['f1_score']*100:.2f}%", flush=True)
    print(f"  Inference Latency           : {test_metrics['latency_ms']:.2f} ms / frame", flush=True)
    print(f"  Throughput                  : {test_metrics['throughput_fps']:.1f} FPS", flush=True)
    print("" + "="*65, flush=True)
    print(f"Results successfully saved to {os.path.join(args.output, 'results_fcnet_fidtm.json')}", flush=True)


if __name__ == "__main__":
    main()
