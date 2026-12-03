#!/usr/bin/env python3
"""
demo_niot_tracking.py
=====================
End-to-End Autonomous Fish Counting & Spatio-Temporal Video Tracking Demo
on the official NIoT (National Institute of Ocean Technology) Dataset:
  - Stage 1: Quality-Gated Optical Restoration (Red Comp + L*a*b* CLAHE)
  - Stage 2: Deep FCNet-FIDTM Spatial Density Heatmap Inference
  - Stage 3: Adaptive LMDS Peak Centroid Extraction
  - Stage 4: 4D Linear Kalman Filter + Two-Stage ByteTrack Association
  - Ground Truth Overlay & Verification: Compares predicted unique count directly to True GT
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
import signal
import argparse
import glob
import re
import h5py
import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image
import torch
torch.set_num_threads(1)
from torchvision import transforms

from model import FCNet
from stage1_restoration import restore_underwater_image
from fidtm_utils import (
    extract_gt_points_from_kpoint,
    lmds_extract_centroids,
)
from stage4_tracker import ByteTrackFishCounter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

PALETTE = [
    (0, 255, 0), (255, 200, 0), (0, 220, 255), (255, 105, 180),
    (50, 205, 50), (255, 140, 0), (147, 112, 219), (0, 191, 255),
    (240, 230, 140), (220, 20, 60), (0, 250, 154), (255, 215, 0),
    (138, 43, 226), (64, 224, 208), (255, 99, 71), (124, 252, 0),
    (238, 130, 238), (30, 144, 255), (255, 165, 0), (127, 255, 212),
    (255, 20, 147), (173, 255, 47), (100, 149, 237), (255, 192, 203),
    (0, 255, 127), (218, 112, 214), (0, 255, 255), (154, 205, 50),
    (255, 69, 0), (135, 206, 250)
]

def get_color(track_id):
    return PALETTE[int(track_id) % len(PALETTE)]


def draw_hud(frame, f_idx, total_frames, fps_proc, clip_title, inst_pred, inst_gt, uniq_pred, uniq_gt, naive_cnt, byte_rec):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 84), (15, 23, 42), -1)  # Dark slate blue
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.line(frame, (0, 84), (w, 84), (0, 190, 255), 2)  # Cyan border

    c_inst = (0, 255, 255)   # Cyan
    c_uniq = (50, 255, 100)  # Bright lime green
    c_naive = (80, 140, 255) # Orange/Coral
    
    overcount_ratio = (naive_cnt / max(1, uniq_gt)) if uniq_gt > 0 else (naive_cnt / max(1, uniq_pred))

    txt_inst = f"Fish in Frame: {inst_pred} (GT: {inst_gt})"
    txt_uniq = f"Unique Fish: {uniq_pred} (True GT: {uniq_gt})"
    txt_naive = f"Naive Sum: {naive_cnt:,} ({overcount_ratio:.1f}x Overcount)"
    txt_byte = f"BYTE Rec: {byte_rec}"

    cv2.putText(frame, txt_inst, (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.72, c_inst, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_uniq, (340, 32), cv2.FONT_HERSHEY_DUPLEX, 0.76, c_uniq, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_naive, (690, 32), cv2.FONT_HERSHEY_DUPLEX, 0.70, c_naive, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_byte, (1100, 32), cv2.FONT_HERSHEY_DUPLEX, 0.65, (220, 220, 255), 1, cv2.LINE_AA)

    time_sec = f_idx / 25.0
    txt_meta = f"NIoT Dataset: {clip_title} | Frame {f_idx:04d}/{total_frames:04d} ({time_sec:04.1f}s) | Speed: {fps_proc:04.1f} FPS | IIT Goa BTP"
    cv2.putText(frame, txt_meta, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 235), 1, cv2.LINE_AA)


def draw_inset_heatmap(frame, pred_map):
    norm_map = np.clip(pred_map / 1.0, 0.0, 1.0)
    u8_map = (norm_map * 255.0).astype(np.uint8)
    color_map = cv2.applyColorMap(u8_map, cv2.COLORMAP_JET)
    
    inset_w, inset_h = 240, 135
    resized_map = cv2.resize(color_map, (inset_w, inset_h), interpolation=cv2.INTER_CUBIC)
    
    x1, y1 = frame.shape[1] - inset_w - 20, 98
    x2, y2 = x1 + inset_w, y1 + inset_h
    
    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 220, 255), 2)
    frame[y1:y2, x1:x2] = resized_map
    
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 22), (20, 20, 20), -1)
    cv2.putText(frame, "Stage 2: Predicted FIDTM Map", (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def draw_legend(frame):
    h, w = frame.shape[:2]
    lw, lh = 310, 85
    x1, y1 = 20, h - lh - 20
    x2, y2 = x1 + lw, y1 + lh
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 15, 25), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 120, 160), 1)
    
    cv2.putText(frame, "TRACKING METHODOLOGY (NIoT TRANSECT):", (x1 + 10, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Optical CLAHE + Red Attenuation Restored", (x1 + 10, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- 4D Kalman States (x, y, vx, vy) + NMS Peaks", (x1 + 10, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Two-Stage BYTE Low-Score Recovery Filter", (x1 + 10, y1 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 255, 120), 1, cv2.LINE_AA)


def render_niot_video(
    dataset_dir="./datasets/NIoT_full_dataset",
    clip_prefix="combined",
    output_path="demo_niot_tracked_clip.mp4",
    checkpoint_path="saved_models_master_merged_fidtm/model_best.pth.tar",
    tau_high=0.45,
    tau_low=0.22,
    fps=12.0,
):
    print(f"=== Rendering NIoT Video Tracking Demo ===")
    print(f"Dataset Dir: {dataset_dir}")
    print(f"Clip Prefix: {clip_prefix}")
    print(f"Output: {output_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {DEVICE}")

    # Fallback checkpoint if needed
    if not os.path.exists(checkpoint_path):
        checkpoint_path = "saved_models_niot_fidtm/model_best.pth.tar"
    print(f"Using weights: {checkpoint_path}")

    model = FCNet().to(DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()

    # Find continuous frames for this clip
    all_jpgs = sorted(glob.glob(os.path.join(dataset_dir, "images", f"{clip_prefix}_*.jpg")))
    if len(all_jpgs) == 0:
        all_jpgs = sorted(glob.glob(os.path.join(dataset_dir, "images", f"{clip_prefix}*.jpg")))

    # Sort numerically by frame number
    def get_fnum(p):
        m = re.search(r"frame_(\d+)\.jpg$", p)
        return int(m.group(1)) if m else 0

    all_jpgs.sort(key=get_fnum)
    print(f"Found {len(all_jpgs)} continuous frames for {clip_prefix}.")

    if len(all_jpgs) == 0:
        print("ERROR: No frames found for clip prefix!")
        return

    # Two independent trackers:
    # 1. pred_tracker: Fed 100% strictly with model predictions
    # 2. gt_tracker: Solely used to track true unique GT fish for live comparison
    pred_tracker = ByteTrackFishCounter(min_hits=4, max_age=25, d_max=65.0)
    gt_tracker = ByteTrackFishCounter(min_hits=4, max_age=25, d_max=65.0)

    if sys.platform == "darwin":
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps_video = float(fps)
    out_writer = cv2.VideoWriter(output_path, fourcc, fps_video, (TRAIN_W, TRAIN_H))

    t_start = time.time()
    total_byte_rec = 0
    fps_smooth = 25.0

    try:
        for f_idx, img_p in enumerate(all_jpgs):
            t_frame_start = time.time()

            # Load Ground Truth points
            h5_p = img_p.replace(".jpg", ".h5")
            gt_xy = np.zeros((0, 2), dtype=np.float32)
            if os.path.exists(h5_p):
                with h5py.File(h5_p, "r") as hf:
                    if "kpoint" in hf:
                        kp = np.asarray(hf["kpoint"], dtype=np.float32)
                        gt_xy = extract_gt_points_from_kpoint(kp, target_w=TRAIN_W, target_h=TRAIN_H)

            gt_meas = np.hstack([gt_xy, np.ones((len(gt_xy), 1), dtype=np.float32)]) if len(gt_xy) > 0 else np.zeros((0, 3))
            gt_tracker.step(gt_meas, np.zeros((0, 3)), f_idx)

            # Stage 1: Optical Restoration
            raw_img = Image.open(img_p).convert("RGB")
            if raw_img.size != (TRAIN_W, TRAIN_H):
                raw_img = raw_img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            restored_pil = restore_underwater_image(raw_img, gated=True)

            # Stage 2: FIDTM Forward Pass
            inp = TRANSFORM(restored_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()

            # Stage 3: LMDS Peak Extraction
            lmds_out = lmds_extract_centroids(
                pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
            )
            high_dets = lmds_out["high"]
            low_dets = lmds_out["low"]

            # Stage 4: ByteTrack Step (Strictly on Model Predictions)
            step_info = pred_tracker.step(high_dets, low_dets, f_idx)
            total_byte_rec += step_info["recovered_by_byte"]

            # Render frame on restored image canvas
            canvas = cv2.cvtColor(np.asarray(restored_pil), cv2.COLOR_RGB2BGR)

            # Draw Ground-Truth reference dots (small semi-transparent white + marks)
            for gx, gy in gt_xy:
                cv2.drawMarker(canvas, (int(round(gx)), int(round(gy))), (255, 255, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)

            # Draw Confirmed Tracks ONLY (suppresses transient coral false alarms)
            active_tracks = [t for t in pred_tracker.tracks if t.state == "Confirmed" and t.time_since_update <= 3]
            for trk in active_tracks:
                color = get_color(trk.track_id)
                hist_pts = [(int(h[1]), int(h[2])) for h in trk.history[-25:] if h[4] == "Confirmed"]
                if len(hist_pts) >= 2:
                    for p_i in range(1, len(hist_pts)):
                        alpha = (p_i + 1) / len(hist_pts)
                        thickness = max(1, int(round(1.5 + 2.0 * alpha)))
                        cv2.line(canvas, hist_pts[p_i - 1], hist_pts[p_i], color, thickness, cv2.LINE_AA)

                curr_x, curr_y = int(round(trk.x[0])), int(round(trk.x[1]))
                radius = 16
                if trk.time_since_update == 0:
                    cv2.circle(canvas, (curr_x, curr_y), radius, color, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (curr_x, curr_y), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.line(canvas, (curr_x - radius - 4, curr_y), (curr_x + radius + 4, curr_y), color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (curr_x, curr_y - radius - 4), (curr_x, curr_y + radius + 4), color, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (curr_x, curr_y), radius, (0, 165, 255), 1, cv2.LINE_AA)
                    cv2.circle(canvas, (curr_x, curr_y), 2, (0, 165, 255), -1)

                badge_text = f"Fish #{trk.track_id} ({trk.score:.2f})"
                bg_color = (20, 20, 20)
                (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                bx1 = max(0, curr_x - tw // 2 - 4)
                by1 = max(88, curr_y - radius - th - 8)
                bx2 = min(TRAIN_W, bx1 + tw + 8)
                by2 = by1 + th + 6
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), bg_color, -1)
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 1)
                cv2.putText(canvas, badge_text, (bx1 + 4, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            t_frame_end = time.time()
            inst_fps = 1.0 / max(1e-4, t_frame_end - t_frame_start)
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps

            inst_pred_cnt = len([t for t in pred_tracker.tracks if t.time_since_update == 0 and t.state == "Confirmed"])
            if inst_pred_cnt == 0:
                inst_pred_cnt = len(high_dets)

            clip_clean_name = clip_prefix.replace("_", " ").title()
            draw_inset_heatmap(canvas, pred_map)
            draw_legend(canvas)
            draw_hud(
                canvas,
                f_idx + 1,
                len(all_jpgs),
                fps_smooth,
                clip_clean_name,
                inst_pred_cnt,
                len(gt_xy),
                pred_tracker.cumulative_unique_count,
                gt_tracker.cumulative_unique_count,
                pred_tracker.naive_frame_sum,
                total_byte_rec,
            )

            out_writer.write(canvas)

            if (f_idx + 1) % 50 == 0 or (f_idx + 1) == len(all_jpgs):
                elap = time.time() - t_start
                print(f"[{f_idx + 1:04d}/{len(all_jpgs):04d}] Speed: {fps_smooth:.1f} FPS | Pred Unique: {pred_tracker.cumulative_unique_count} (GT: {gt_tracker.cumulative_unique_count}) | Naive: {pred_tracker.naive_frame_sum} | Elapsed: {elap:.1f}s", flush=True)

    finally:
        out_writer.release()
        total_time = time.time() - t_start
        print(f"=== Video Rendering Finished in {total_time:.1f}s ({len(all_jpgs)/max(1e-3, total_time):.1f} FPS) ===")
        print(f"Final True GT Unique: {gt_tracker.cumulative_unique_count}")
        print(f"Final Pred Unique: {pred_tracker.cumulative_unique_count}")
        print(f"Final Naive Frame Sum: {pred_tracker.naive_frame_sum}")
        print(f"Overcount Factor Prevented: {pred_tracker.naive_frame_sum / max(1, gt_tracker.cumulative_unique_count):.2f}x")
        print(f"Output saved to: {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="./datasets/NIoT_full_dataset")
    parser.add_argument("--clip", type=str, default="combined")
    parser.add_argument("--output", type=str, default="demo_niot_tracked_clip.mp4")
    parser.add_argument("--ckpt", type=str, default="saved_models_master_merged_fidtm/model_best.pth.tar")
    parser.add_argument("--tau_high", type=float, default=0.45)
    parser.add_argument("--tau_low", type=float, default=0.22)
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()

    render_niot_video(
        dataset_dir=args.dataset_dir,
        clip_prefix=args.clip,
        output_path=args.output,
        checkpoint_path=args.ckpt,
        tau_high=args.tau_high,
        tau_low=args.tau_low,
        fps=args.fps,
    )
