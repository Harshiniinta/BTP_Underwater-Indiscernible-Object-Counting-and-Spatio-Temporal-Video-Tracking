#!/usr/bin/env python3
"""
demo_iocfish5k_tracking.py
==========================
End-to-End Autonomous Fish Counting & Spatio-Temporal Video Tracking Demo
on IOCfish5K Dataset (CVPR 2023) YouTube Video Sequences:
  - Video Sequences sourced directly from:
      * #bugDreamer Films (Marcelo Johan Ogata, e.g. v-id18)
      * Primal Earth Sounds (e.g. v-id23)
      * Benthic Reef Blue Fusiliers (v-id47)
  - Stage 1: Optical Restoration & Underwater CLAHE Gating
  - Stage 2: 200-Epoch FCNet-FIDTM Distance Map Inference
  - Stage 3: Adaptive LMDS Peak Centroid Extraction
  - Stage 4: 4D Linear Kalman Filter + Two-Stage ByteTrack Association
  - Output: 1080p Tracked MP4 Video with Live HUD Telemetry, Trajectory Trails & Inset Heatmap
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
import argparse
import glob
import xml.etree.ElementTree as ET
import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image
import torch
torch.set_num_threads(1)
from torchvision import transforms

from model import FCNet
from stage1_restoration import restore_underwater_image
from fidtm_utils import lmds_extract_centroids
from stage4_tracker import ByteTrackFishCounter

TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

PALETTE = [
    (0, 255, 0), (255, 200, 0), (0, 220, 255), (255, 105, 180),
    (147, 112, 219), (50, 205, 50), (255, 140, 0), (0, 191, 255),
    (255, 215, 0), (218, 112, 214), (0, 255, 127), (255, 99, 71),
    (30, 144, 255), (255, 20, 147), (124, 252, 0), (238, 130, 238)
]


def get_color(track_id):
    return PALETTE[int(track_id) % len(PALETTE)]


def draw_hud(frame, f_idx, total_frames, fps_proc, inst_cnt, uniq_cnt, naive_cnt, byte_rec, vid_tag="v-id18 (#bugDreamer)"):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 82), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.line(frame, (0, 82), (w, 82), (0, 190, 255), 2)

    c_inst = (0, 255, 255)
    c_uniq = (50, 255, 100)
    c_naive = (80, 140, 255)
    
    overcount_ratio = (naive_cnt / max(1, uniq_cnt)) if uniq_cnt > 0 else 1.0

    txt_inst = f"Fish in Frame: {inst_cnt}"
    txt_uniq = f"Unique Tracked Fish: {uniq_cnt}"
    txt_naive = f"Naive Sum: {naive_cnt:,} ({overcount_ratio:.1f}x Overcount Cut)"
    txt_byte = f"BYTE Recoveries: {byte_rec}"

    cv2.putText(frame, txt_inst, (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.72, c_inst, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_uniq, (270, 32), cv2.FONT_HERSHEY_DUPLEX, 0.78, c_uniq, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_naive, (630, 32), cv2.FONT_HERSHEY_DUPLEX, 0.70, c_naive, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_byte, (1050, 32), cv2.FONT_HERSHEY_DUPLEX, 0.65, (200, 200, 255), 1, cv2.LINE_AA)

    time_sec = f_idx / 25.0
    txt_meta = f"Frame {f_idx:04d}/{total_frames:04d} ({time_sec:04.1f}s) | Speed: {fps_proc:04.1f} FPS | IOCfish5K: {vid_tag} | FCNet-FIDTM Tracker"
    cv2.putText(frame, txt_meta, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 215, 230), 1, cv2.LINE_AA)


def draw_inset_heatmap(frame, pred_map):
    norm_map = np.clip(pred_map / 1.0, 0.0, 1.0)
    u8_map = (norm_map * 255.0).astype(np.uint8)
    color_map = cv2.applyColorMap(u8_map, cv2.COLORMAP_JET)
    
    inset_w, inset_h = 240, 135
    resized_map = cv2.resize(color_map, (inset_w, inset_h), interpolation=cv2.INTER_CUBIC)
    
    x1, y1 = frame.shape[1] - inset_w - 20, 96
    x2, y2 = x1 + inset_w, y1 + inset_h
    
    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 220, 255), 2)
    frame[y1:y2, x1:x2] = resized_map
    
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 22), (20, 20, 20), -1)
    cv2.putText(frame, "Stage 2: Predicted FIDTM Map", (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)


def draw_legend(frame):
    h, w = frame.shape[:2]
    lw, lh = 290, 80
    x1, y1 = 20, h - lh - 20
    x2, y2 = x1 + lw, y1 + lh
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 120, 160), 1)
    
    cv2.putText(frame, "TRACKING METHODOLOGY:", (x1 + 10, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "- 4D Kalman Motion State (x, y, vx, vy)", (x1 + 10, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Multi-Cue Hungarian Association Cost", (x1 + 10, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Two-Stage BYTE Low-Score Recovery", (x1 + 10, y1 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 255, 120), 1, cv2.LINE_AA)


def render_iocfish5k_video(dataset_dir="./datasets/IOCfish5K", target_vid="v-id18", output_path="demo_iocfish5k_tracked_clip.mp4", checkpoint_path="saved_models_iocfish5k_fidtm_200e/model_best.pth.tar", gpu=1, max_frames=300, fps=12.0, tau_high=0.35, tau_low=0.15):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Running tracking on device: {device}")
    print(f"Loading weights from: {checkpoint_path}")

    model = FCNet().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    sd = ckpt["state_dict"]
    if list(sd.keys())[0].startswith("module."):
        sd = {k[7:]: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()

    # Find and parse frames for this target_vid
    xml_pattern = os.path.join(dataset_dir, "annotations", "*.xml")
    xml_files = glob.glob(xml_pattern)
    print(f"Scanning {len(xml_files)} annotation files for video '{target_vid}'...")

    sequence_items = []
    for x_path in xml_files:
        try:
            tree = ET.parse(x_path)
            fn = tree.find("filename").text
            if fn.startswith(target_vid + "-frame"):
                frame_num = int(fn.split("-frame")[1])
                img_id = os.path.basename(x_path).replace(".xml", ".jpg")
                img_path = os.path.join(dataset_dir, "images", img_id)
                if os.path.exists(img_path):
                    # Parse GT points
                    pts = []
                    for pt_node in tree.findall(".//point"):
                        x_val = float(pt_node.find("x").text)
                        y_val = float(pt_node.find("y").text)
                        pts.append((x_val, y_val))
                    sequence_items.append({
                        "frame_num": frame_num,
                        "img_path": img_path,
                        "gt_pts": pts,
                    })
        except:
            pass

    sequence_items.sort(key=lambda item: item["frame_num"])
    if len(sequence_items) > max_frames:
        sequence_items = sequence_items[:max_frames]

    print(f"Found {len(sequence_items)} chronological frames for video sequence '{target_vid}'.")
    if len(sequence_items) == 0:
        print("ERROR: No frames found for video ID!")
        return

    # Trackers: model prediction tracker and ground-truth reference tracker
    pred_tracker = ByteTrackFishCounter(min_hits=3, max_age=25, d_max=70.0)
    gt_tracker = ByteTrackFishCounter(min_hits=3, max_age=25, d_max=70.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(output_path, fourcc, float(fps), (TRAIN_W, TRAIN_H))

    t_start = time.time()
    total_byte_rec = 0
    fps_smooth = 25.0
    vid_label = f"{target_vid} (IOCfish5K CVPR '23)"

    try:
        for f_idx, item in enumerate(sequence_items):
            t_frame_start = time.time()
            img_p = item["img_path"]
            gt_pts_orig = item["gt_pts"]

            # Load and resize image to (1280, 720)
            raw_img = Image.open(img_p).convert("RGB")
            orig_w, orig_h = raw_img.size
            scale_x = TRAIN_W / float(orig_w)
            scale_y = TRAIN_H / float(orig_h)

            if (orig_w, orig_h) != (TRAIN_W, TRAIN_H):
                img_res = raw_img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            else:
                img_res = raw_img

            # Map GT points to (1280, 720) canvas
            gt_xy = np.array([[gx * scale_x, gy * scale_y] for gx, gy in gt_pts_orig], dtype=np.float32) if len(gt_pts_orig) > 0 else np.zeros((0, 2), dtype=np.float32)
            gt_meas = np.hstack([gt_xy, np.ones((len(gt_xy), 1), dtype=np.float32)]) if len(gt_xy) > 0 else np.zeros((0, 3), dtype=np.float32)
            gt_tracker.step(gt_meas, np.zeros((0, 3)), f_idx)

            # Stage 1: Optical Restoration
            restored_pil = restore_underwater_image(img_res, gated=True)

            # Stage 2: FIDTM Forward Pass
            inp = TRANSFORM(restored_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                pred_map = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()

            # Stage 3: LMDS Peak Extraction
            lmds_out = lmds_extract_centroids(
                pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=16.0, scale_x=8.0, scale_y=8.0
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

            # Draw Confirmed Tracks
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

                badge_text = f"Fish #{trk.track_id}"
                (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                bx1 = max(0, curr_x - tw // 2 - 4)
                by1 = max(88, curr_y - radius - th - 8)
                bx2 = min(TRAIN_W, bx1 + tw + 8)
                by2 = by1 + th + 6
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 1)
                cv2.putText(canvas, badge_text, (bx1 + 4, by1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            draw_inset_heatmap(canvas, pred_map)
            draw_legend(canvas)

            f_dur = time.time() - t_frame_start
            fps_inst = 1.0 / max(1e-4, f_dur)
            fps_smooth = 0.90 * fps_smooth + 0.10 * fps_inst

            draw_hud(
                canvas,
                f_idx + 1,
                len(sequence_items),
                fps_smooth,
                len(active_tracks),
                pred_tracker.cumulative_unique_count,
                pred_tracker.naive_frame_sum,
                total_byte_rec,
                vid_tag=vid_label,
            )

            out_writer.write(canvas)

            if (f_idx + 1) % 40 == 0 or (f_idx + 1) == len(sequence_items):
                elap = time.time() - t_start
                print(f"[{f_idx + 1:04d}/{len(sequence_items):04d}] Speed: {fps_smooth:.1f} FPS | Pred Unique: {pred_tracker.cumulative_unique_count} (GT: {gt_tracker.cumulative_unique_count}) | Naive: {pred_tracker.naive_frame_sum} | Elapsed: {elap:.1f}s", flush=True)

    finally:
        out_writer.release()
        total_time = time.time() - t_start
        print(f"\n=== Video Rendering Finished in {total_time:.1f}s ({len(sequence_items)/max(1e-3, total_time):.1f} FPS) ===")
        print(f"Sequence: {target_vid} ({len(sequence_items)} frames)")
        print(f"Final True GT Unique: {gt_tracker.cumulative_unique_count}")
        print(f"Final Pred Unique: {pred_tracker.cumulative_unique_count}")
        print(f"Final Naive Frame Sum: {pred_tracker.naive_frame_sum}")
        print(f"Overcount Factor Prevented: {pred_tracker.naive_frame_sum / max(1, pred_tracker.cumulative_unique_count):.2f}x")
        print(f"Output saved to: {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="./datasets/IOCfish5K")
    parser.add_argument("--vid", type=str, default="v-id18")
    parser.add_argument("--output", type=str, default="demo_iocfish5k_tracked_clip.mp4")
    parser.add_argument("--ckpt", type=str, default="saved_models_iocfish5k_fidtm_200e/model_best.pth.tar")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--tau_high", type=float, default=0.35)
    parser.add_argument("--tau_low", type=float, default=0.15)
    args = parser.parse_args()

    render_iocfish5k_video(
        dataset_dir=args.dataset_dir,
        target_vid=args.vid,
        output_path=args.output,
        checkpoint_path=args.ckpt,
        gpu=args.gpu,
        max_frames=args.frames,
        fps=args.fps,
        tau_high=args.tau_high,
        tau_low=args.tau_low,
    )
