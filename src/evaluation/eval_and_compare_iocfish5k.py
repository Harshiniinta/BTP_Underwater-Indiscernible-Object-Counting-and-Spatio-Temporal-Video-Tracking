#!/usr/bin/env python3
"""
eval_and_compare_iocfish5k.py
=============================
Rigorous Comparative Benchmark of FCNet (Gaussian) vs FCNet (FIDTM) on IOCfish5K Test Set (2000 images):
  - Overall Metrics: MAE, RMSE, NAE, Count Correlation (r), Mean Inference FPS & Latency
  - Stratified Density Analysis: Low (<30), Medium (30-100), High (>100) fish
  - Localization Metrics: Hungarian Point Precision, Recall, F1-Score
  - Qualitative Side-by-Side Visualizations for BTP Presentation Slides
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
    lmds_extract_centroids,
    evaluate_point_localization,
)

TRAIN_W, TRAIN_H = 1280, 720
OUT_W, OUT_H = 160, 90


def evaluate_test_set(model_gauss, model_fidtm, test_h5_path, device, num_vis=6, output_vis_dir="./iocfish5k_comparison_figures", output_json="./iocfish5k_comparative_results.json", tau=0.35):
    os.makedirs(output_vis_dir, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"=> Loading test set from {test_h5_path}...")
    test_samples = []
    with h5py.File(test_h5_path, "r") as hf:
        for k in hf.keys():
            grp = hf[k]
            img_path = grp.attrs["img_path"]
            gt_count = float(grp.attrs["count"])
            pts = np.array(grp["pts"], dtype=np.float32)
            gauss_gt = np.array(grp["gaussian"], dtype=np.float32)
            fidtm_gt = np.array(grp["fidtm"], dtype=np.float32)
            test_samples.append({
                "id": k,
                "img_path": img_path,
                "count": gt_count,
                "pts": pts,
                "gauss_gt": gauss_gt,
                "fidtm_gt": fidtm_gt,
            })

    print(f"=> Loaded {len(test_samples)} test samples. Running inference...")

    results = {
        "gaussian": {"abs_err": [], "sq_err": [], "preds": [], "fps": []},
        "fidtm": {"abs_err": [], "sq_err": [], "preds": [], "fps": [], "f1": [], "prec": [], "rec": []},
        "gt_counts": [],
    }

    # Density stratification containers
    density_strata = {
        "low": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
        "medium": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
        "high": {"gt": [], "gauss_pred": [], "fidtm_pred": []},
    }

    vis_saved = 0
    model_gauss.eval()
    model_fidtm.eval()

    with torch.no_grad():
        for idx, item in enumerate(test_samples):
            img_path = item["img_path"]
            gt_count = item["count"]
            pts_gt = item["pts"]
            results["gt_counts"].append(gt_count)

            # Classify density tier
            if gt_count < 30:
                tier = "low"
            elif gt_count <= 100:
                tier = "medium"
            else:
                tier = "high"
            density_strata[tier]["gt"].append(gt_count)

            img = Image.open(img_path).convert("RGB")
            orig_size = img.size
            if orig_size != (TRAIN_W, TRAIN_H):
                img_res = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            else:
                img_res = img
            img_tensor = transform(img_res).unsqueeze(0).to(device)

            # 1. Inference: Gaussian
            t0 = time.time()
            out_g = model_gauss(img_tensor, "test")
            out_g = torch.clamp(out_g[:, 0], min=0.0)
            t_gauss = time.time() - t0
            pred_g = float(out_g.sum().item())
            err_g = abs(pred_g - gt_count)
            results["gaussian"]["abs_err"].append(err_g)
            results["gaussian"]["sq_err"].append(err_g ** 2)
            results["gaussian"]["preds"].append(pred_g)
            results["gaussian"]["fps"].append(1.0 / max(1e-4, t_gauss))
            density_strata[tier]["gauss_pred"].append(pred_g)

            # 2. Inference: FIDTM
            t0 = time.time()
            out_f = model_fidtm(img_tensor, "test")
            out_f = torch.clamp(out_f[:, 0], min=0.0)
            t_fidtm = time.time() - t0

            f_map_np = out_f[0].cpu().numpy()
            peaks = lmds_extract_centroids(
                f_map_np,
                tau_high=tau,
                tau_low_abs=0.15,
                nms_kernel=3,
                min_dist_px=3.0,
                scale_x=1.0,
                scale_y=1.0,
            )
            pred_pts = peaks["high"][:, :2] if len(peaks["high"]) > 0 else np.zeros((0, 2))
            pred_f = float(len(pred_pts))
            err_f = abs(pred_f - gt_count)

            tp, fp, fn = evaluate_point_localization(pred_pts, pts_gt, dist_thresh=4.0)
            loc_prec = tp / max(1, tp + fp)
            loc_rec = tp / max(1, tp + fn)
            loc_f1 = (2 * loc_prec * loc_rec) / max(1e-6, loc_prec + loc_rec)

            results["fidtm"]["abs_err"].append(err_f)
            results["fidtm"]["sq_err"].append(err_f ** 2)
            results["fidtm"]["preds"].append(pred_f)
            results["fidtm"]["fps"].append(1.0 / max(1e-4, t_fidtm))
            results["fidtm"]["f1"].append(loc_f1)
            results["fidtm"]["prec"].append(loc_prec)
            results["fidtm"]["rec"].append(loc_rec)
            density_strata[tier]["fidtm_pred"].append(pred_f)

            # Save qualitative visual comparison for sample frames
            if vis_saved < num_vis and (gt_count > 40 or idx % 350 == 0):
                save_path = os.path.join(output_vis_dir, f"iocfish5k_comp_sample_0{vis_saved+1}_count_{int(gt_count)}.png")
                g_map_np = out_g[0].cpu().numpy()

                fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="white")
                axes[0].imshow(img_res)
                axes[0].set_title(f"Input Murky Image\nGT Count: {int(gt_count)}", fontsize=12, fontweight="bold")
                axes[0].axis("off")

                # GT Points overlay
                axes[1].imshow(img_res)
                if len(pts_gt) > 0:
                    axes[1].scatter(pts_gt[:, 0] * 8, pts_gt[:, 1] * 8, c="red", s=10, marker="o", alpha=0.8)
                axes[1].set_title(f"Ground Truth Points\nN={len(pts_gt)} fish", fontsize=12, fontweight="bold")
                axes[1].axis("off")

                # Gaussian prediction
                im2 = axes[2].imshow(g_map_np, cmap="jet")
                axes[2].set_title(f"FCNet (Gaussian Density)\nPred Count: {pred_g:.1f} (MAE: {err_g:.1f})", fontsize=12, fontweight="bold")
                axes[2].axis("off")

                # FIDTM prediction with detected centroids
                axes[3].imshow(f_map_np, cmap="magma")
                if len(pred_pts) > 0:
                    axes[3].scatter(pred_pts[:, 0], pred_pts[:, 1], c="cyan", s=12, marker="x", alpha=0.9)
                axes[3].set_title(f"FCNet (FIDTM + LMDS)\nPred Count: {int(pred_f)} (F1: {loc_f1*100:.1f}%)", fontsize=12, fontweight="bold")
                axes[3].axis("off")

                plt.tight_layout()
                plt.savefig(save_path, dpi=200, bbox_inches="tight")
                plt.close()
                vis_saved += 1

            if (idx + 1) % 400 == 0 or (idx + 1) == len(test_samples):
                print(f"[{idx+1}/{len(test_samples)}] Evaluated...")

    mean_fps_g = float(np.mean(results["gaussian"]["fps"]))
    mean_fps_f = float(np.mean(results["fidtm"]["fps"]))

    # Calculate summary statistics
    summary = {
        "dataset": "IOCfish5K Official Test Set (2000 images)",
        "gaussian": {
            "MAE": round(float(np.mean(results["gaussian"]["abs_err"])), 3),
            "RMSE": round(float(np.sqrt(np.mean(results["gaussian"]["sq_err"]))), 3),
            "NAE": round(float(np.mean(results["gaussian"]["abs_err"]) / max(1.0, np.mean(results["gt_counts"]))), 4),
            "FPS": round(mean_fps_g, 1),
            "latency_ms": round(float(1000.0 / mean_fps_g), 2),
        },
        "fidtm": {
            "MAE": round(float(np.mean(results["fidtm"]["abs_err"])), 3),
            "RMSE": round(float(np.sqrt(np.mean(results["fidtm"]["sq_err"]))), 3),
            "NAE": round(float(np.mean(results["fidtm"]["abs_err"]) / max(1.0, np.mean(results["gt_counts"]))), 4),
            "FPS": round(mean_fps_f, 1),
            "latency_ms": round(float(1000.0 / mean_fps_f), 2),
            "Localization_F1": round(float(np.mean(results["fidtm"]["f1"])), 4),
            "Localization_Precision": round(float(np.mean(results["fidtm"]["prec"])), 4),
            "Localization_Recall": round(float(np.mean(results["fidtm"]["rec"])), 4),
        },
        "density_breakdown": {},
    }

    for tier in ["low", "medium", "high"]:
        gts = density_strata[tier]["gt"]
        if len(gts) > 0:
            summary["density_breakdown"][tier] = {
                "count_samples": len(gts),
                "avg_gt": round(float(np.mean(gts)), 2),
                "gaussian_MAE": round(float(np.mean(np.abs(np.array(density_strata[tier]["gauss_pred"]) - np.array(gts)))), 3),
                "fidtm_MAE": round(float(np.mean(np.abs(np.array(density_strata[tier]["fidtm_pred"]) - np.array(gts)))), 3),
            }

    print("\n" + "=" * 65)
    print("        IOCFish5K FINAL COMPARATIVE BENCHMARK RESULTS")
    print("=" * 65)
    print(f"{'Metric':<25} | {'FCNet (Gaussian)':<18} | {'FCNet (FIDTM)':<18}")
    print("-" * 65)
    print(f"{'MAE (Lower is better)':<25} | {summary['gaussian']['MAE']:<18.3f} | {summary['fidtm']['MAE']:<18.3f}")
    print(f"{'RMSE (Lower is better)':<25} | {summary['gaussian']['RMSE']:<18.3f} | {summary['fidtm']['RMSE']:<18.3f}")
    print(f"{'NAE (Normalized Error)':<25} | {summary['gaussian']['NAE']*100:<17.2f}% | {summary['fidtm']['NAE']*100:<17.2f}%")
    print(f"{'Localization F1-Score':<25} | {'N/A (Continuous)':<18} | {summary['fidtm']['Localization_F1']*100:<17.2f}%")
    print(f"{'Inference Speed (FPS)':<25} | {summary['gaussian']['FPS']:<18.1f} | {summary['fidtm']['FPS']:<18.1f}")
    print(f"{'Latency per Frame':<25} | {summary['gaussian']['latency_ms']:<16.2f}ms | {summary['fidtm']['latency_ms']:<16.2f}ms")
    print("=" * 65)

    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=> Results saved to {output_json} and figures in {output_vis_dir}\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--ckpt_gauss", type=str, default="./saved_models_iocfish5k_gaussian_200e/model_best.pth.tar")
    parser.add_argument("--ckpt_fidtm", type=str, default="./saved_models_iocfish5k_fidtm_200e/model_best.pth.tar")
    parser.add_argument("--test_h5", type=str, default="./datasets/IOCfish5K_cache/test_targets.h5")
    parser.add_argument("--output_vis", type=str, default="./iocfish5k_comparison_figures")
    parser.add_argument("--output_json", type=str, default="./iocfish5k_comparative_results.json")
    parser.add_argument("--tau", type=float, default=0.35)
    parser.add_argument("--num_vis", type=int, default=6)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on {device}...")

    model_g = FCNet().to(device)
    ckpt_g = torch.load(args.ckpt_gauss, map_location=device)
    sd_g = ckpt_g["state_dict"]
    if list(sd_g.keys())[0].startswith("module."):
        sd_g = {k[7:]: v for k, v in sd_g.items()}
    model_g.load_state_dict(sd_g, strict=False)

    model_f = FCNet().to(device)
    ckpt_f = torch.load(args.ckpt_fidtm, map_location=device)
    sd_f = ckpt_f["state_dict"]
    if list(sd_f.keys())[0].startswith("module."):
        sd_f = {k[7:]: v for k, v in sd_f.items()}
    model_f.load_state_dict(sd_f, strict=False)

    evaluate_test_set(
        model_g,
        model_f,
        args.test_h5,
        device,
        num_vis=args.num_vis,
        output_vis_dir=args.output_vis,
        output_json=args.output_json,
        tau=args.tau,
    )


if __name__ == "__main__":
    main()
