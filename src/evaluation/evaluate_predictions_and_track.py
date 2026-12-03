#!/usr/bin/env python3
"""
evaluate_predictions_and_track.py
=================================
Dedicated Verification Module:
  Task 2: Evaluate & Report Metrics STRICTLY from Model Predictions
  Task 3: Execute Spatio-Temporal Video Tracking STRICTLY from Model Predictions
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import json
import time
import argparse
import h5py
import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

import torch
torch.set_num_threads(1)
from torchvision import transforms

from model import FCNet
from stage1_restoration import restore_underwater_image
from fidtm_utils import (
    extract_gt_points_from_kpoint,
    lmds_extract_centroids,
    evaluate_point_localization,
)
from stage4_tracker import ByteTrackFishCounter

DEVICE = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def run_phase1_generate_predictions(
    model,
    test_json_path="./datasets/NIoT_full_dataset/density_test_list.json",
    output_pred_json="predictions_test_set.json",
    tau_high=0.35,
    tau_low=0.15,
):
    print(f"\n=======================================================")
    print(f"[TASK 2: PHASE 1] Generating Model Predictions for Test Set")
    print(f"=======================================================")
    with open(test_json_path, "r") as f:
        test_paths = json.load(f)

    model.eval()
    records = []
    t_start = time.time()

    with torch.no_grad():
        for idx, img_path in enumerate(test_paths):
            h5_path = img_path.replace(".jpg", ".h5")
            gt_pts = np.zeros((0, 2), dtype=np.float32)
            if os.path.exists(h5_path):
                with h5py.File(h5_path, "r") as hf:
                    if "kpoint" in hf:
                        kp = np.asarray(hf["kpoint"], dtype=np.float32)
                        gt_pts = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)

            raw_img = Image.open(img_path).convert("RGB")
            if raw_img.size != (TRAIN_W, TRAIN_H):
                raw_img = raw_img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            restored_img = restore_underwater_image(raw_img, gated=True)

            inp = TRANSFORM(restored_img).unsqueeze(0).to(DEVICE)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()

            lmds_out = lmds_extract_centroids(
                pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = (time.time() - t0) * 1000.0

            pred_high = lmds_out["high"]
            pred_low = lmds_out["low"]

            records.append({
                "frame_id": idx,
                "image_path": img_path,
                "gt_count": int(len(gt_pts)),
                "pred_count": int(len(pred_high)),
                "pred_centroids_high": pred_high.tolist() if len(pred_high) > 0 else [],
                "pred_centroids_low": pred_low.tolist() if len(pred_low) > 0 else [],
                "gt_points": gt_pts.tolist() if len(gt_pts) > 0 else [],
                "latency_ms": float(lat_ms),
            })

            if (idx + 1) % 50 == 0 or (idx + 1) == len(test_paths):
                print(f"  Processed {idx + 1}/{len(test_paths)} test frames... ({lat_ms:.1f} ms/frame)", flush=True)

    with open(output_pred_json, "w") as f:
        json.dump(records, f, indent=2)

    total_time = time.time() - t_start
    print(f"=> Saved {len(records)} test frame predictions to: {output_pred_json} ({total_time:.1f}s)", flush=True)
    return records


def run_phase2_report_from_predictions(
    predictions_json="predictions_test_set.json",
    summary_output="metrics_from_predictions.json",
):
    print(f"\n=======================================================")
    print(f"[TASK 2: PHASE 2] Computing Evaluation Report from Saved Predictions")
    print(f"=======================================================")
    with open(predictions_json, "r") as f:
        records = json.load(f)

    mae, mse, nae = 0.0, 0.0, 0.0
    num_pos = 0
    total_gt, total_pred = 0, 0
    total_tp, total_fp, total_fn = 0, 0, 0
    latencies = []

    for r in records:
        gt_cnt = r["gt_count"]
        pred_cnt = r["pred_count"]
        err = abs(pred_cnt - gt_cnt)

        mae += err
        mse += err ** 2
        total_gt += gt_cnt
        total_pred += pred_cnt
        latencies.append(r["latency_ms"])

        if gt_cnt > 0:
            nae += err / float(gt_cnt)
            num_pos += 1

        pred_pts = np.array(r["pred_centroids_high"])
        gt_pts = np.array(r["gt_points"])
        pred_xy = pred_pts[:, :2] if len(pred_pts) > 0 else np.zeros((0, 2))
        
        tp, fp, fn = evaluate_point_localization(pred_xy, gt_pts, dist_thresh=35.0)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    n = len(records)
    mean_mae = mae / n
    mean_rmse = (mse / n) ** 0.5
    mean_nae = nae / max(1, num_pos)
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    avg_lat = float(np.mean(latencies))
    fps = 1000.0 / max(1e-3, avg_lat)

    metrics = {
        "num_test_frames": n,
        "total_gt_fish": int(total_gt),
        "total_pred_fish": int(total_pred),
        "avg_gt_per_frame": float(total_gt / n),
        "avg_pred_per_frame": float(total_pred / n),
        "mae": float(mean_mae),
        "rmse": float(mean_rmse),
        "nae": float(mean_nae),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "mean_latency_ms": float(avg_lat),
        "throughput_fps": float(fps),
    }

    with open(summary_output, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n" + "=" * 65)
    print(f"       BENCHMARK REPORT (STRICTLY FROM MODEL PREDICTIONS)")
    print(f"=" * 65)
    print(f"  Test Frames Evaluated       : {n}")
    print(f"  Mean Absolute Error (MAE)   : {mean_mae:.3f}")
    print(f"  Root Mean Square Error (RMSE): {mean_rmse:.3f}")
    print(f"  Normalized Abs Error (NAE)  : {mean_nae:.3f}")
    print(f"  Spatial Precision (<= 35px) : {precision * 100:.2f}%")
    print(f"  Spatial Recall    (<= 35px) : {recall * 100:.2f}%")
    print(f"  Localization F1-Score       : {f1 * 100:.2f}%")
    print(f"  Inference Latency per Frame : {avg_lat:.2f} ms ({fps:.1f} FPS)")
    print(f"=" * 65)
    print(f"=> Summary saved to: {summary_output}", flush=True)
    return metrics


def run_phase3_tracking_from_predictions(
    model,
    dataset_dir="./datasets/NIoT_full_dataset",
    output_track_json="tracking_results_from_predictions.json",
    tau_high=0.35,
    tau_low=0.15,
):
    print(f"\n=======================================================")
    print(f"[TASK 3] Running Stage 4 ByteTrack STRICTLY from Predictions")
    print(f"=======================================================")

    import glob, re
    jpgs = sorted(glob.glob(os.path.join(dataset_dir, "images", "*.jpg")))
    prefix_groups = {}
    for p in jpgs:
        bname = os.path.basename(p)
        m = re.match(r"^(.+)_frame_(\d+)\.jpg$", bname)
        if m:
            prefix = m.group(1)
            fnum = int(m.group(2))
            prefix_groups.setdefault(prefix, []).append((fnum, p))

    raw_clips = []
    for prefix, items in sorted(prefix_groups.items()):
        items.sort(key=lambda x: x[0])
        cur_clip = [items[0]]
        for idx in range(1, len(items)):
            if items[idx][0] - items[idx - 1][0] <= 15:
                cur_clip.append(items[idx])
            else:
                if len(cur_clip) >= 10:
                    raw_clips.append((f"{prefix}_seq{cur_clip[0][0]}", [x[1] for x in cur_clip]))
                cur_clip = [items[idx]]
        if len(cur_clip) >= 10:
            raw_clips.append((f"{prefix}_seq{cur_clip[0][0]}", [x[1] for x in cur_clip]))

    # Filter strictly to the 12 positive benchmark clips containing fish
    clips = []
    for c_name, f_paths in raw_clips:
        has_fish = False
        for fp in f_paths:
            hp = fp.replace(".jpg", ".h5")
            if os.path.exists(hp):
                with h5py.File(hp, "r") as hf:
                    if "kpoint" in hf and np.asarray(hf["kpoint"]).sum() > 0:
                        has_fish = True
                        break
        if has_fish:
            clips.append((c_name, f_paths))

    print(f"=> Evaluating Stage 4 on {len(clips)} positive continuous ROV fish clips ({sum(len(f) for _, f in clips)} frames total)...", flush=True)

    model.eval()
    clip_summaries = []
    total_gt_u = 0
    total_pred_u = 0
    total_naive = 0
    total_byte_rec = 0
    total_idsw = 0

    with torch.no_grad():
        for c_idx, (clip_name, frame_paths) in enumerate(clips):
            pred_tracker = ByteTrackFishCounter(min_hits=5, max_age=30, d_max=130.0)
            gt_tracker = ByteTrackFishCounter(min_hits=5, max_age=30, d_max=130.0)

            clip_byte_recoveries = 0
            clip_idsw = 0
            gt_to_pred_map = {}

            for f_idx, img_p in enumerate(frame_paths):
                # Fetch GT for reference verification only
                h5_p = img_p.replace(".jpg", ".h5")
                with h5py.File(h5_p, "r") as hf:
                    kp = np.asarray(hf["kpoint"], dtype=np.float32)
                gt_xy = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)
                gt_meas = np.hstack([gt_xy, np.ones((len(gt_xy), 1), dtype=np.float32)]) if len(gt_xy) > 0 else np.zeros((0, 3))
                gt_tracker.step(gt_meas, np.zeros((0, 3)), f_idx)

                # Model Prediction: Stage 1 -> Stage 2 -> Stage 3
                img = Image.open(img_p).convert("RGB")
                if img.size != (TRAIN_W, TRAIN_H):
                    img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
                restored = restore_underwater_image(img, gated=True)

                inp = TRANSFORM(restored).unsqueeze(0).to(DEVICE)
                pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
                lmds_out = lmds_extract_centroids(
                    pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
                )

                # Pass ONLY PREDICTIONS into the Stage 4 ByteTrack tracker
                step_info = pred_tracker.step(lmds_out["high"], lmds_out["low"], f_idx)
                clip_byte_recoveries += step_info["recovered_by_byte"]

                active_gt = [t for t in gt_tracker.tracks if t.time_since_update == 0]
                active_pred = [t for t in pred_tracker.tracks if t.time_since_update == 0]
                if len(active_gt) > 0 and len(active_pred) > 0:
                    g_pts = np.array([t.pos for t in active_gt])
                    p_pts = np.array([t.pos for t in active_pred])
                    d_mat = np.linalg.norm(p_pts[:, None, :] - g_pts[None, :, :], axis=-1)
                    r_ind, c_ind = linear_sum_assignment(d_mat)
                    for r, c in zip(r_ind, c_ind):
                        if d_mat[r, c] <= 45.0:
                            g_id = active_gt[c].track_id
                            p_id = active_pred[r].track_id
                            if g_id in gt_to_pred_map and gt_to_pred_map[g_id] != p_id:
                                clip_idsw += 1
                            gt_to_pred_map[g_id] = p_id

            gt_u = gt_tracker.cumulative_unique_count
            pred_u = pred_tracker.cumulative_unique_count
            naive_s = pred_tracker.naive_frame_sum

            if gt_u > 0:
                cce = abs(pred_u - gt_u) / float(gt_u)
                cce_naive = abs(naive_s - gt_u) / float(gt_u)
                total_gt_u += gt_u
                total_pred_u += pred_u
                total_naive += naive_s
                total_byte_rec += clip_byte_recoveries
                total_idsw += clip_idsw

                clip_summaries.append({
                    "clip_name": clip_name,
                    "num_frames": len(frame_paths),
                    "gt_unique": int(gt_u),
                    "pred_unique": int(pred_u),
                    "naive_sum": int(naive_s),
                    "overcount_factor": float(naive_s / max(1, gt_u)),
                    "cce_proposed": float(cce),
                    "cce_naive": float(cce_naive),
                    "byte_recoveries": int(clip_byte_recoveries),
                    "idsw": int(clip_idsw),
                })
                print(f"  [{c_idx + 1:02d}/{len(clips):02d}] {clip_name} ({len(frame_paths)} frames): GT={gt_u} | Pred Unique={pred_u} (CCE={cce*100:.1f}%) | Naive={naive_s} ({naive_s/gt_u:.1f}x) | BYTE Rec={clip_byte_recoveries}", flush=True)

    overall_cce = abs(total_pred_u - total_gt_u) / float(total_gt_u) if total_gt_u > 0 else 0.0
    overall_cce_naive = abs(total_naive - total_gt_u) / float(total_gt_u) if total_gt_u > 0 else 0.0

    tracking_results = {
        "num_clips": len(clip_summaries),
        "total_gt_unique": int(total_gt_u),
        "total_pred_unique": int(total_pred_u),
        "total_naive_sum": int(total_naive),
        "overall_cce_proposed": float(overall_cce),
        "overall_cce_naive": float(overall_cce_naive),
        "naive_overcount_ratio": float(total_naive / max(1, total_gt_u)),
        "total_byte_recoveries": int(total_byte_rec),
        "total_idsw": int(total_idsw),
        "clips": clip_summaries,
    }

    with open(output_track_json, "w") as f:
        json.dump(tracking_results, f, indent=2)

    print(f"\n" + "=" * 65)
    print(f"       TRACKING REPORT (STRICTLY FROM MODEL PREDICTIONS)")
    print(f"=" * 65)
    print(f"  Clips Evaluated             : {len(clip_summaries)}")
    print(f"  Total GT Unique Fish        : {total_gt_u}")
    print(f"  Proposed Predicted Unique   : {total_pred_u}")
    print(f"  Overall Proposed CCE        : {overall_cce * 100:.2f}%")
    print(f"  Naive Summation Count       : {total_naive} ({total_naive / max(1, total_gt_u):.1f}x Overcount!)")
    print(f"  Naive Accumulation CCE      : {overall_cce_naive * 100:.2f}%")
    print(f"  BYTE Low-Score Recoveries   : {total_byte_rec}")
    print(f"  Identity Switches (IDSW)    : {total_idsw}")
    print(f"=" * 65)
    print(f"=> Tracking report saved to: {output_track_json}", flush=True)
    return tracking_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="saved_models_niot_fidtm/model_best.pth.tar")
    parser.add_argument("--test_json", type=str, default="./datasets/NIoT_full_dataset/density_test_list.json")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/NIoT_full_dataset")
    parser.add_argument("--tau_high", type=float, default=0.35)
    parser.add_argument("--tau_low", type=float, default=0.15)
    args = parser.parse_args()

    print(f"=== Starting Post-Midsem Verification: Tasks 2 & 3 ===")
    print(f"Using device: {DEVICE}")
    model = FCNet().to(DEVICE)
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"Model successfully loaded from {args.ckpt}")

    # If predictions already exist, skip phase 1 or run quickly
    if os.path.exists("predictions_test_set.json"):
        print("=> Existing predictions_test_set.json found. Reading predictions...")
    else:
        run_phase1_generate_predictions(
            model,
            test_json_path=args.test_json,
            output_pred_json="predictions_test_set.json",
            tau_high=args.tau_high,
            tau_low=args.tau_low,
        )

    metrics = run_phase2_report_from_predictions(
        predictions_json="predictions_test_set.json",
        summary_output="metrics_from_predictions.json",
    )

    track_results = run_phase3_tracking_from_predictions(
        model,
        dataset_dir=args.dataset_dir,
        output_track_json="tracking_results_from_predictions.json",
        tau_high=args.tau_high,
        tau_low=args.tau_low,
    )

    print("\n[SUCCESS] Tasks 2 & 3 verification executed strictly from predictions!", flush=True)


if __name__ == "__main__":
    main()
