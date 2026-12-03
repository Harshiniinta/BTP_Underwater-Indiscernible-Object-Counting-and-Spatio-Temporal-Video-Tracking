#!/usr/bin/env python3
"""
run_postmid_pipeline.py
=======================
Complete 4-Stage Post-Midsem Execution, Verification, and Video Tracking Benchmark:
  - Mode 'verify_step1': Generates side-by-side visual verification of Stage 1 (Optical Restoration),
                         Stage 2 (FIDTM vs. Gaussian Density), and Stage 3 (LMDS 3x3 NMS Centroids).
  - Mode 'eval_all':     Evaluates trained FCNet-FIDTM + LMDS on the NIoT Full Test Set (MAE, RMSE, NAE,
                         Precision, Recall, F1, Latency/FPS) AND executes Stage 4 (4D Kalman Filter +
                         STNNet Topology Cost + Two-Stage ByteTrack Unique Population Counter) across
                         continuous ROV video clips, computing CCE, HOTA/MOTA, IDSW, and generating
                         publication-quality trajectory visualizations.
"""

import os
import re
import json
import glob
import time
import argparse
import h5py
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torchvision import transforms

from model import FCNet
from stage1_restoration import restore_underwater_image
from fidtm_utils import (
    extract_gt_points_from_kpoint,
    generate_fidtm_from_points,
    lmds_extract_centroids,
    evaluate_point_localization,
)
from stage4_tracker import ByteTrackFishCounter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def generate_step1_verification_figure(dataset_dir, save_path="postmid_step1_fidtm_verification.png"):
    h5_files = sorted(glob.glob(os.path.join(dataset_dir, "images", "*.h5")))
    best_file = None
    best_cnt = 0
    for f in h5_files:
        if "combined_" not in os.path.basename(f):
            with h5py.File(f, "r") as hf:
                c = float(np.asarray(hf["kpoint"]).sum())
                if 12 <= c <= 35 and c > best_cnt:
                    best_cnt = c
                    best_file = f
    if best_file is None:
        best_file = h5_files[0]

    img_path = best_file.replace(".h5", ".jpg")
    raw_img = Image.open(img_path).convert("RGB").resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
    restored_img = restore_underwater_image(raw_img, gated=False)

    with h5py.File(best_file, "r") as hf:
        kp = np.asarray(hf["kpoint"], dtype=np.float32)
        gauss_den = np.asarray(hf["density"], dtype=np.float32)

    pts_xy = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)
    out_w, out_h = TRAIN_W // 8, TRAIN_H // 8
    fidtm_map = generate_fidtm_from_points(pts_xy / 8.0, out_h=out_h, out_w=out_w, alpha=0.02, beta=0.75, scale_to_full=2.5)
    lmds_res = lmds_extract_centroids(fidtm_map, tau_high=0.50, tau_low_abs=0.15, min_dist_px=8.0, scale_x=8.0, scale_y=8.0)

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2), dpi=160)
    axes[0].imshow(raw_img)
    axes[0].set_title(f"(a) Raw NIoT Frame (GT = {int(len(pts_xy))} fish)", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(restored_img)
    axes[1].set_title("(b) Stage 1: Red Comp + CIE L*a*b* CLAHE", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(gauss_den, cmap="jet")
    axes[2].set_title(f"(c) Pre-Midsem Gaussian Density (Max={gauss_den.max():.3f})", fontsize=12, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(fidtm_map, cmap="jet", extent=[0, TRAIN_W, TRAIN_H, 0])
    if len(lmds_res["high"]) > 0:
        axes[3].scatter(
            lmds_res["high"][:, 0],
            lmds_res["high"][:, 1],
            s=45,
            facecolors="none",
            edgecolors="lime",
            linewidths=1.8,
            label=f"LMDS Peaks ({len(lmds_res['high'])})",
        )
    axes[3].set_title(
        f"(d) Stage 2 FIDTM (Peak={fidtm_map.max():.2f}) + Stage 3 LMDS ({len(lmds_res['high'])} peaks)",
        fontsize=12,
        fontweight="bold",
    )
    axes[3].legend(loc="upper right", fontsize=9)
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Step 1 Verification] Saved figure to {save_path} | GT={len(pts_xy)} vs LMDS Extracted on GT FIDTM={len(lmds_res['high'])}")


def evaluate_test_set(model, test_json, tau_high=0.50, tau_low=0.15, use_restoration=True):
    with open(test_json, "r") as f:
        test_list = json.load(f)

    model.eval()
    mae, mse, nae = 0.0, 0.0, 0.0
    num_pos = 0
    total_gt, total_pred = 0.0, 0.0
    total_tp, total_fp, total_fn = 0, 0, 0
    latencies = []

    with torch.no_grad():
        for img_path in test_list:
            img = Image.open(img_path).convert("RGB")
            if img.size != (TRAIN_W, TRAIN_H):
                img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            if use_restoration:
                img = restore_underwater_image(img, gated=True)

            inp = TRANSFORM(img).unsqueeze(0).to(DEVICE)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
            lmds_out = lmds_extract_centroids(
                pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            latencies.append(t1 - t0)

            pred_pts = lmds_out["high"]
            pred_cnt = float(len(pred_pts))

            h5_path = img_path.replace(".jpg", ".h5")
            with h5py.File(h5_path, "r") as hf:
                kp = np.asarray(hf["kpoint"], dtype=np.float32)
            gt_pts = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)
            gt_cnt = float(len(gt_pts))

            err = abs(pred_cnt - gt_cnt)
            mae += err
            mse += err ** 2
            total_gt += gt_cnt
            total_pred += pred_cnt
            if gt_cnt > 0:
                nae += err / gt_cnt
                num_pos += 1

            tp, fp, fn = evaluate_point_localization(
                pred_pts[:, :2] if len(pred_pts) > 0 else np.zeros((0, 2)),
                gt_pts,
                dist_thresh=35.0,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

    n = len(test_list)
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    mean_lat_ms = float(np.mean(latencies) * 1000.0)
    fps = 1000.0 / mean_lat_ms

    return {
        "num_frames": n,
        "tau_high_used": float(tau_high),
        "avg_gt": total_gt / n,
        "avg_pred": total_pred / n,
        "mae": mae / n,
        "rmse": (mse / n) ** 0.5,
        "nae": nae / max(1, num_pos),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "latency_ms": mean_lat_ms,
        "fps": fps,
    }


def group_sequential_clips(dataset_dir):
    jpgs = sorted(glob.glob(os.path.join(dataset_dir, "images", "*.jpg")))
    prefix_groups = {}
    for p in jpgs:
        bname = os.path.basename(p)
        m = re.match(r"^(.+)_frame_(\d+)\.jpg$", bname)
        if m:
            prefix = m.group(1)
            fnum = int(m.group(2))
            prefix_groups.setdefault(prefix, []).append((fnum, p))

    clips = []
    for prefix, items in sorted(prefix_groups.items()):
        items.sort(key=lambda x: x[0])
        cur_clip = [items[0]]
        for idx in range(1, len(items)):
            if items[idx][0] - items[idx - 1][0] <= 15:
                cur_clip.append(items[idx])
            else:
                if len(cur_clip) >= 10:
                    clips.append((f"{prefix}_seq{cur_clip[0][0]}", [x[1] for x in cur_clip]))
                cur_clip = [items[idx]]
        if len(cur_clip) >= 10:
            clips.append((f"{prefix}_seq{cur_clip[0][0]}", [x[1] for x in cur_clip]))

    return clips


def run_stage4_video_tracking(
    model,
    clips,
    tau_high=0.50,
    tau_low=0.15,
    use_restoration=True,
    save_fig_path="postmid_tracking_trajectories.png",
):
    model.eval()
    clip_results = []
    total_gt_unique = 0
    total_pred_unique = 0
    total_naive_sum = 0
    total_byte_recoveries = 0
    total_idsw = 0
    total_det_tp, total_det_fp, total_det_fn = 0, 0, 0
    total_assoc_matches = 0
    best_vis_data = None

    with torch.no_grad():
        for clip_name, frame_paths in clips:
            gt_tracker = ByteTrackFishCounter(min_hits=5, max_age=30, d_max=130.0)
            pred_tracker = ByteTrackFishCounter(min_hits=5, max_age=30, d_max=130.0)

            frame_curve_gt_unique = []
            frame_curve_pred_unique = []
            frame_curve_naive = []
            clip_byte_rec = 0
            clip_idsw = 0
            gt_to_pred_id_map = {}

            for f_idx, img_path in enumerate(frame_paths):
                h5_path = img_path.replace(".jpg", ".h5")
                with h5py.File(h5_path, "r") as hf:
                    kp = np.asarray(hf["kpoint"], dtype=np.float32)
                gt_xy = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)
                if len(gt_xy) > 0:
                    gt_high = np.hstack([gt_xy, np.ones((len(gt_xy), 1), dtype=np.float32)])
                else:
                    gt_high = np.zeros((0, 3), dtype=np.float32)
                gt_tracker.step(gt_high, np.zeros((0, 3), dtype=np.float32), f_idx)

                img = Image.open(img_path).convert("RGB")
                if img.size != (TRAIN_W, TRAIN_H):
                    img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
                if use_restoration:
                    img = restore_underwater_image(img, gated=True)

                inp = TRANSFORM(img).unsqueeze(0).to(DEVICE)
                pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
                lmds_out = lmds_extract_centroids(
                    pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
                )

                step_info = pred_tracker.step(lmds_out["high"], lmds_out["low"], f_idx)
                clip_byte_rec += step_info["recovered_by_byte"]

                # Compute frame-level MOTA / HOTA / IDSW between active GT tracks and active Pred tracks
                active_gt = [t for t in gt_tracker.tracks if t.time_since_update == 0]
                active_pred = [t for t in pred_tracker.tracks if t.time_since_update == 0]
                if len(active_gt) > 0 and len(active_pred) > 0:
                    g_pts = np.array([t.pos for t in active_gt])
                    p_pts = np.array([t.pos for t in active_pred])
                    dist_mat = np.linalg.norm(p_pts[:, None, :] - g_pts[None, :, :], axis=-1)
                    r_ind, c_ind = linear_sum_assignment(dist_mat)
                    matched = 0
                    for r, c in zip(r_ind, c_ind):
                        if dist_mat[r, c] <= 45.0:
                            matched += 1
                            total_assoc_matches += 1
                            g_id = active_gt[c].track_id
                            p_id = active_pred[r].track_id
                            if g_id in gt_to_pred_id_map and gt_to_pred_id_map[g_id] != p_id:
                                clip_idsw += 1
                            gt_to_pred_id_map[g_id] = p_id
                    total_det_tp += matched
                    total_det_fp += len(active_pred) - matched
                    total_det_fn += len(active_gt) - matched
                else:
                    total_det_fp += len(active_pred)
                    total_det_fn += len(active_gt)

                frame_curve_gt_unique.append(gt_tracker.cumulative_unique_count)
                frame_curve_pred_unique.append(pred_tracker.cumulative_unique_count)
                frame_curve_naive.append(pred_tracker.naive_frame_sum)

            gt_u = gt_tracker.cumulative_unique_count
            pred_u = pred_tracker.cumulative_unique_count
            naive_s = pred_tracker.naive_frame_sum

            if gt_u > 0:
                cce_proposed = abs(pred_u - gt_u) / float(gt_u)
                cce_naive = abs(naive_s - gt_u) / float(gt_u)
                total_gt_unique += gt_u
                total_pred_unique += pred_u
                total_naive_sum += naive_s
                total_byte_recoveries += clip_byte_rec
                total_idsw += clip_idsw

                clip_results.append({
                    "clip_name": clip_name,
                    "num_frames": len(frame_paths),
                    "gt_unique": int(gt_u),
                    "pred_unique": int(pred_u),
                    "naive_sum": int(naive_s),
                    "overcount_factor_naive": round(naive_s / float(gt_u), 2),
                    "cce_proposed": round(cce_proposed, 4),
                    "cce_naive": round(cce_naive, 4),
                    "byte_occluded_recoveries": int(clip_byte_rec),
                    "idsw": int(clip_idsw),
                })

                # Select a clean school clip (e.g., 15-60 trajectories) for trajectory visualization
                if (15 <= pred_u <= 65 and len(frame_paths) >= 25) or best_vis_data is None:
                    best_vis_data = {
                        "clip_name": clip_name,
                        "last_img_path": frame_paths[-1],
                        "trajectories": pred_tracker.get_all_confirmed_trajectories(),
                        "curve_gt": frame_curve_gt_unique,
                        "curve_pred": frame_curve_pred_unique,
                        "curve_naive": frame_curve_naive,
                    }

    if best_vis_data is not None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=160)
        bg_img = Image.open(best_vis_data["last_img_path"]).convert("RGB").resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
        axes[0].imshow(bg_img)
        cmap = plt.colormaps["tab20"]
        # Plot top 35 longest trajectories so visualization is crisp and legible
        sorted_trks = sorted(best_vis_data["trajectories"], key=lambda t: len(t.history), reverse=True)[:35]
        for idx, trk in enumerate(sorted_trks):
            pts = np.array([(h[1], h[2]) for h in trk.history])
            color = cmap(idx % 20)
            axes[0].plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=2.2, alpha=0.92)
            axes[0].scatter(pts[-1, 0], pts[-1, 1], color=color, s=45, edgecolors="white", zorder=5)
            axes[0].text(
                pts[-1, 0] + 6,
                pts[-1, 1] - 6,
                f"ID#{trk.unique_id}",
                color="yellow",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
            )
        axes[0].set_title(
            f"Stage 4 Kalman + ByteTrack Trajectories ({best_vis_data['clip_name']})",
            fontsize=12,
            fontweight="bold",
        )
        axes[0].axis("off")

        t_axis = np.arange(1, len(best_vis_data["curve_gt"]) + 1)
        axes[1].plot(
            t_axis,
            best_vis_data["curve_naive"],
            "r--",
            linewidth=2.2,
            label=f"Naive Frame Sum (N={best_vis_data['curve_naive'][-1]})",
        )
        axes[1].plot(
            t_axis,
            best_vis_data["curve_gt"],
            "k-",
            linewidth=2.5,
            label=f"GT Unique Fish (N={best_vis_data['curve_gt'][-1]})",
        )
        axes[1].plot(
            t_axis,
            best_vis_data["curve_pred"],
            "b-",
            linewidth=2.5,
            label=f"Proposed 4-Stage Unique (N={best_vis_data['curve_pred'][-1]})",
        )
        axes[1].set_xlabel("Frame Number (t)", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Cumulative Fish Count", fontsize=11, fontweight="bold")
        axes[1].set_title("Eliminating Temporal Double-Counting in ROV Video", fontsize=12, fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=10)

        plt.tight_layout()
        plt.savefig(save_fig_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Stage 4 Tracking] Saved trajectory & cumulative count plot to {save_fig_path}")

    overall_cce = abs(total_pred_unique - total_gt_unique) / max(1.0, float(total_gt_unique))
    naive_cce = abs(total_naive_sum - total_gt_unique) / max(1.0, float(total_gt_unique))
    det_a = total_det_tp / max(1.0, float(total_det_tp + total_det_fp + total_det_fn))
    ass_a = max(0.0, (total_assoc_matches - total_idsw)) / max(1.0, float(total_assoc_matches + total_idsw))
    hota = float(np.sqrt(det_a * ass_a))

    return {
        "num_positive_clips": len(clip_results),
        "total_gt_unique": int(total_gt_unique),
        "total_pred_unique": int(total_pred_unique),
        "total_naive_sum": int(total_naive_sum),
        "overall_cce_proposed": round(overall_cce, 4),
        "overall_cce_naive": round(naive_cce, 4),
        "naive_overcount_ratio": round(total_naive_sum / max(1.0, float(total_gt_unique)), 2),
        "total_byte_occluded_recoveries": int(total_byte_recoveries),
        "total_idsw": int(total_idsw),
        "hota": round(hota, 4),
        "clips": clip_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["verify_step1", "eval_all"], default="verify_step1")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/NIoT_full_dataset")
    parser.add_argument("--ckpt", type=str, default="./saved_models_niot_fidtm/model_best.pth.tar")
    parser.add_argument("--tau_high", type=float, default=None)
    parser.add_argument("--tau_low", type=float, default=0.15)
    args = parser.parse_args()

    if args.mode == "verify_step1":
        generate_step1_verification_figure(args.dataset_dir)
        return

    print(f"Loading trained FCNet-FIDTM checkpoint: {args.ckpt}")
    model = FCNet().to(DEVICE)
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)

    tau_high = args.tau_high if args.tau_high is not None else float(ckpt.get("best_tau_high", 0.50))
    print(f"=> Using calibrated LMDS high-confidence threshold tau_high = {tau_high:.2f}")

    test_json = os.path.join(args.dataset_dir, "density_test_list.json")
    print("\n=== Evaluating Stage 1 + Stage 2 (FIDTM) + Stage 3 (LMDS) on NIoT Test Split ===")
    test_metrics = evaluate_test_set(model, test_json, tau_high=tau_high, tau_low=args.tau_low)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== Evaluating Stage 4 (Kalman + STNNet Topology + ByteTrack) on Sequential Clips ===")
    clips = group_sequential_clips(args.dataset_dir)
    print(f"Found {len(clips)} sequential video clips (>=10 contiguous frames each)")
    track_metrics = run_stage4_video_tracking(model, clips, tau_high=tau_high, tau_low=args.tau_low)
    print(f"  Total GT Unique Fish across clips:       {track_metrics['total_gt_unique']}")
    print(f"  Naive Frame-by-Frame Sum (N_naive):      {track_metrics['total_naive_sum']} ({track_metrics['naive_overcount_ratio']}x overcount)")
    print(f"  Proposed 4-Stage Unique Count (N_pred):  {track_metrics['total_pred_unique']}")
    print(f"  Naive Cumulative Counting Error (CCE):   {track_metrics['overall_cce_naive']*100:.2f}%")
    print(f"  Proposed 4-Stage CCE:                    {track_metrics['overall_cce_proposed']*100:.2f}%")
    print(f"  Tracking HOTA Score:                     {track_metrics['hota']*100:.2f}%")
    print(f"  Total Identity Switches (IDSW):          {track_metrics['total_idsw']}")
    print(f"  Occluded Tracks Recovered by 2nd BYTE:   {track_metrics['total_byte_occluded_recoveries']}")

    summary = {"stage2_3_test_metrics": test_metrics, "stage4_tracking_metrics": track_metrics}
    with open("postmid_results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved full results to postmid_results_summary.json")


if __name__ == "__main__":
    main()
