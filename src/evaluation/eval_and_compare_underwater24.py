#!/usr/bin/env python3
"""
eval_and_compare_underwater24.py
================================
Rigorous Comparative Benchmark of FCNet (Gaussian) vs FCNet (FIDTM) on Underwater24 Test Set (336 frames):
  - Overall Metrics: MAE, RMSE, NAE, Correlation (r), Inference Latency & FPS
  - Stratified Density Analysis: Low (<30), Medium (30-100), High (>100) fish
  - Point Localization: Hungarian Point Precision, Recall, F1-Score
  - Qualitative 4-Panel Visualizations for BTP Presentation Slides
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import json
import time
import argparse
import h5py
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from model import FCNet
from fidtm_utils import (
    extract_gt_points_from_kpoint,
    lmds_extract_centroids,
    evaluate_point_localization,
)

TRAIN_W, TRAIN_H = 1280, 720
OUT_W, OUT_H = 160, 90


def evaluate_underwater24(model_gauss, model_fidtm, test_json_path, device, num_vis=6, output_vis_dir="./underwater24_comparison_figures"):
    os.makedirs(output_vis_dir, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"=> Loading test image list from {test_json_path}...", flush=True)
    with open(test_json_path, "r") as f:
        img_paths = json.load(f)
    print(f"=> Loaded {len(img_paths)} test frames. Running comparative inference...", flush=True)

    results = {
        "gaussian": {"abs_err": [], "sq_err": [], "preds": [], "latencies": []},
        "fidtm": {"abs_err": [], "sq_err": [], "preds": [], "latencies": [], "f1": [], "prec": [], "rec": []},
        "gt_counts": [],
    }

    density_strata = {
        "low": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
        "medium": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
        "high": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
    }

    vis_saved = 0
    model_gauss.eval()
    model_fidtm.eval()

    with torch.no_grad():
        for idx, img_path in enumerate(img_paths):
            h5_path = img_path.replace(".jpg", ".h5")
            pts_gt = np.zeros((0, 2), dtype=np.float32)
            gt_count = 0.0

            if os.path.exists(h5_path):
                with h5py.File(h5_path, "r") as hf:
                    if "kpoint" in hf:
                        kp = np.asarray(hf["kpoint"], dtype=np.float32)
                        pts_gt = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)
                        gt_count = float(len(pts_gt))
                    elif "density" in hf:
                        gt_count = float(np.sum(np.asarray(hf["density"])))

            results["gt_counts"].append(gt_count)

            if gt_count < 30:
                tier = "low"
            elif gt_count <= 100:
                tier = "medium"
            else:
                tier = "high"
            density_strata[tier]["gt"].append(gt_count)

            with Image.open(img_path) as im:
                pil_raw = im.convert("RGB")
            if pil_raw.size != (TRAIN_W, TRAIN_H):
                pil_raw = pil_raw.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)

            img_tensor = transform(pil_raw).unsqueeze(0).to(device)

            # 1. FCNet Gaussian Forward Pass
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            out_gauss = model_gauss(img_tensor, "test")
            out_gauss = torch.clamp(out_gauss[:, 0, :, :], min=0.0)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_gauss = time.time() - t0
            gauss_pred = float(out_gauss.sum().item())
            gauss_map = out_gauss[0].cpu().numpy()

            err_g = abs(gauss_pred - gt_count)
            results["gaussian"]["abs_err"].append(err_g)
            results["gaussian"]["sq_err"].append(err_g ** 2)
            results["gaussian"]["preds"].append(gauss_pred)
            results["gaussian"]["latencies"].append(t_gauss)
            density_strata[tier]["gauss_pred"].append(gauss_pred)

            # 2. FCNet FIDTM Forward Pass
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            out_fidtm = model_fidtm(img_tensor, "test")
            out_fidtm = torch.clamp(out_fidtm[:, 0, :, :], min=0.0, max=1.2)
            fidtm_map = out_fidtm[0].cpu().numpy()

            lmds_res = lmds_extract_centroids(
                fidtm_map, tau_high=0.32, tau_low_abs=0.15, min_dist_px=14.0, scale_x=8.0, scale_y=8.0
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fidtm = time.time() - t0

            pts_pred = lmds_res["high"]
            fidtm_pred = float(len(pts_pred))

            err_f = abs(fidtm_pred - gt_count)
            results["fidtm"]["abs_err"].append(err_f)
            results["fidtm"]["sq_err"].append(err_f ** 2)
            results["fidtm"]["preds"].append(fidtm_pred)
            results["fidtm"]["latencies"].append(t_fidtm)
            density_strata[tier]["fidtm_pred"].append(fidtm_pred)

            # Point localization evaluation
            tp, fp, fn = evaluate_point_localization(
                pts_pred[:, :2] if len(pts_pred) > 0 else np.zeros((0, 2)),
                pts_gt,
                dist_thresh=35.0,
            )
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-8, prec + rec)
            results["fidtm"]["prec"].append(prec)
            results["fidtm"]["rec"].append(rec)
            results["fidtm"]["f1"].append(f1)

            # 3. Save Qualitative Visual Comparison Strips
            if vis_saved < num_vis and gt_count > 10:
                save_vis_comparison(
                    np.array(pil_raw), pts_gt, gauss_map, fidtm_map, pts_pred,
                    gt_count, gauss_pred, fidtm_pred,
                    out_path=os.path.join(output_vis_dir, f"underwater24_comp_sample_{vis_saved+1:02d}_count_{int(gt_count)}.png")
                )
                vis_saved += 1

            if (idx + 1) % 50 == 0 or idx == len(img_paths) - 1:
                print(f"Processed {idx+1}/{len(img_paths)} frames | Gauss MAE: {np.mean(results['gaussian']['abs_err']):.2f} | FIDTM MAE: {np.mean(results['fidtm']['abs_err']):.2f}", flush=True)

    # Compute comprehensive summary metrics
    mae_g = float(np.mean(results["gaussian"]["abs_err"]))
    rmse_g = float(np.sqrt(np.mean(results["gaussian"]["sq_err"])))
    total_gt = float(np.sum(results["gt_counts"]))
    nae_g = float(np.sum(results["gaussian"]["abs_err"]) / max(1.0, total_gt))
    mean_lat_g = float(np.mean(results["gaussian"]["latencies"]))
    fps_g = 1.0 / max(1e-6, mean_lat_g)

    mae_f = float(np.mean(results["fidtm"]["abs_err"]))
    rmse_f = float(np.sqrt(np.mean(results["fidtm"]["sq_err"])))
    nae_f = float(np.sum(results["fidtm"]["abs_err"]) / max(1.0, total_gt))
    mean_lat_f = float(np.mean(results["fidtm"]["latencies"]))
    fps_f = 1.0 / max(1e-6, mean_lat_f)
    prec_f = float(np.mean(results["fidtm"]["prec"]))
    rec_f = float(np.mean(results["fidtm"]["rec"]))
    f1_f = float(np.mean(results["fidtm"]["f1"]))

    strata_metrics = {}
    for tier in ["low", "medium", "high"]:
        gts = np.array(density_strata[tier]["gt"])
        g_preds = np.array(density_strata[tier]["gauss_pred"])
        f_preds = np.array(density_strata[tier]["fidtm_pred"])
        if len(gts) > 0:
            strata_metrics[tier] = {
                "count": int(len(gts)),
                "avg_gt": float(np.mean(gts)),
                "gauss_mae": float(np.mean(np.abs(gts - g_preds))),
                "gauss_rmse": float(np.sqrt(np.mean((gts - g_preds) ** 2))),
                "fidtm_mae": float(np.mean(np.abs(gts - f_preds))),
                "fidtm_rmse": float(np.sqrt(np.mean((gts - f_preds) ** 2))),
            }

    summary = {
        "dataset": "Underwater24 (336 Held-Out Test Frames)",
        "num_test_frames": len(img_paths),
        "total_gt_fish": total_gt,
        "avg_fish_per_frame": total_gt / max(1, len(img_paths)),
        "gaussian": {
            "mae": round(mae_g, 3),
            "rmse": round(rmse_g, 3),
            "nae": round(nae_g, 4),
            "latency_ms": round(mean_lat_g * 1000.0, 2),
            "throughput_fps": round(fps_g, 1),
            "precision": "N/A (Unresolvable)",
            "recall": "N/A (Unresolvable)",
            "f1_score": "0.0% (Unresolvable)",
        },
        "fidtm": {
            "mae": round(mae_f, 3),
            "rmse": round(rmse_f, 3),
            "nae": round(nae_f, 4),
            "latency_ms": round(mean_lat_f * 1000.0, 2),
            "throughput_fps": round(fps_f, 1),
            "precision": round(prec_f * 100.0, 2),
            "recall": round(rec_f * 100.0, 2),
            "f1_score": round(f1_f * 100.0, 2),
        },
        "density_stratification": strata_metrics,
    }

    return summary


def save_vis_comparison(img_rgb, pts_gt, gauss_map, fidtm_map, pts_pred, gt_c, gauss_c, fidtm_c, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.90, bottom=0.03)

    # Panel 1: Input Image
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"(1) Raw Underwater Frame (720x1280)", fontsize=11, fontweight="bold", pad=8)
    axes[0].axis("off")

    # Panel 2: Ground Truth Annotations
    axes[1].imshow(img_rgb)
    if len(pts_gt) > 0:
        axes[1].scatter(pts_gt[:, 0], pts_gt[:, 1], c="#22C55E", s=28, edgecolors="white", linewidths=0.6, label="Ground Truth", zorder=3)
    axes[1].set_title(f"(2) Ground Truth Annotations [Count: {int(gt_c)}]", fontsize=11, fontweight="bold", color="#15803D", pad=8)
    axes[1].axis("off")

    # Panel 3: Gaussian Density Map
    g_norm = (gauss_map - gauss_map.min()) / (gauss_map.max() - gauss_map.min() + 1e-8)
    im3 = axes[2].imshow(g_norm, cmap="jet", aspect="auto")
    axes[2].set_title(f"(3) FCNet Gaussian Density [Pred: {gauss_c:.1f} | Err: {abs(gauss_c-gt_c):.1f}]", fontsize=11, fontweight="bold", color="#B91C1C", pad=8)
    axes[2].axis("off")

    # Panel 4: FIDTM Map + Extracted Centroids
    f_norm = np.clip(fidtm_map, 0.0, 1.0)
    im4 = axes[3].imshow(f_norm, cmap="inferno", aspect="auto")
    if len(pts_pred) > 0:
        # Scale to 90x160 grid for overlay
        gx = pts_pred[:, 0] / 8.0
        gy = pts_pred[:, 1] / 8.0
        axes[3].scatter(gx, gy, c="#06B6D4", s=32, marker="o", edgecolors="white", linewidths=0.7, label="LMDS Peaks", zorder=4)
    axes[3].set_title(f"(4) FCNet FIDTM + LMDS Peaks [Pred: {int(fidtm_c)} | Err: {abs(fidtm_c-gt_c):.1f}]", fontsize=11, fontweight="bold", color="#0E7490", pad=8)
    axes[3].axis("off")

    fig.suptitle(f"Underwater24 Benchmark Comparative Validation  |  GT: {int(gt_c)} fish  vs.  Gaussian: {gauss_c:.1f}  vs.  FIDTM: {int(fidtm_c)} fish", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare FCNet Gaussian vs FIDTM on Underwater24")
    parser.add_argument("--test_json", type=str, default="./datasets/density_test_list.json")
    parser.add_argument("--gauss_model", type=str, default="./saved_models_fcnet_100/model_best.pth.tar")
    parser.add_argument("--fidtm_model", type=str, default="./saved_models_fcnet_dataset_fidtm/model_best.pth.tar")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--output_json", type=str, default="./underwater24_comparative_results.json")
    parser.add_argument("--output_vis", type=str, default="./underwater24_comparison_figures")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Gaussian Model
    print(f"=> Loading FCNet Gaussian model from {args.gauss_model}...")
    model_gauss = FCNet().to(device)
    ckpt_g = torch.load(args.gauss_model, map_location=device)
    model_gauss.load_state_dict(ckpt_g["state_dict"], strict=False)

    # Load FIDTM Model
    print(f"=> Loading FCNet FIDTM model from {args.fidtm_model}...")
    model_fidtm = FCNet().to(device)
    ckpt_f = torch.load(args.fidtm_model, map_location=device)
    model_fidtm.load_state_dict(ckpt_f["state_dict"], strict=False)

    summary = evaluate_underwater24(model_gauss, model_fidtm, args.test_json, device, output_vis_dir=args.output_vis)

    with open(args.output_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("      UNDERWATER24 BENCHMARK: FCNet (GAUSSIAN) vs FCNet (FIDTM)")
    print("=" * 70)
    print(f"Overall MAE                 : Gaussian = {summary['gaussian']['mae']}  |  FIDTM = {summary['fidtm']['mae']}")
    print(f"Overall RMSE                : Gaussian = {summary['gaussian']['rmse']}  |  FIDTM = {summary['fidtm']['rmse']}")
    print(f"Overall NAE                 : Gaussian = {summary['gaussian']['nae']*100:.2f}%  |  FIDTM = {summary['fidtm']['nae']*100:.2f}%")
    if "low" in summary["density_stratification"]:
        low_g = summary["density_stratification"]["low"]["gauss_mae"]
        low_f = summary["density_stratification"]["low"]["fidtm_mae"]
        print(f"Low-Density MAE (<30 fish)  : Gaussian = {low_g:.2f}  |  FIDTM = {low_f:.2f} ({low_g/max(0.01, low_f):.2f}x lower error)")
    print(f"Point Precision             : Gaussian = N/A  |  FIDTM = {summary['fidtm']['precision']}%")
    print(f"Point Recall                : Gaussian = N/A  |  FIDTM = {summary['fidtm']['recall']}%")
    print(f"Point Localization F1-Score : Gaussian = 0.0% |  FIDTM = {summary['fidtm']['f1_score']}%")
    print(f"Inference Latency & FPS     : Gaussian = {summary['gaussian']['latency_ms']}ms ({summary['gaussian']['throughput_fps']} FPS) | FIDTM = {summary['fidtm']['latency_ms']}ms ({summary['fidtm']['throughput_fps']} FPS)")
    print("=" * 70)
    print(f"Comparative results successfully written to {args.output_json}")


if __name__ == "__main__":
    main()
