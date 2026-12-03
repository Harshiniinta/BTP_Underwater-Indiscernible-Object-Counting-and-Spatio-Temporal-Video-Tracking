#!/usr/bin/env python3
"""
demo_youtube_tracking.py
========================
Robust End-to-End Underwater Fish Counting & Spatio-Temporal Tracking Demo
"""

import os
import sys
import time
import signal
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import FCNet
from stage1_restoration import restore_underwater_image
from fidtm_utils import lmds_extract_centroids
from stage4_tracker import ByteTrackFishCounter

# Graceful termination handling
RUNNING = True
def handle_exit(signum, frame):
    global RUNNING
    print(f"\nCaught signal {signum}, finalizing video gracefully...")
    RUNNING = False

signal.signal(signal.SIGINT, handle_exit)
signal.signal(signal.SIGTERM, handle_exit)
signal.signal(signal.SIGHUP, signal.SIG_IGN)

DEVICE = torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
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


def draw_hud(frame, f_idx, total_frames, fps_proc, inst_cnt, uniq_cnt, naive_cnt, byte_rec):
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
    txt_uniq = f"Unique Fish: {uniq_cnt}"
    txt_naive = f"Naive Sum: {naive_cnt:,} ({overcount_ratio:.1f}x Overcount)"
    txt_byte = f"BYTE Recoveries: {byte_rec}"

    cv2.putText(frame, txt_inst, (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.75, c_inst, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_uniq, (270, 32), cv2.FONT_HERSHEY_DUPLEX, 0.82, c_uniq, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_naive, (560, 32), cv2.FONT_HERSHEY_DUPLEX, 0.72, c_naive, 2, cv2.LINE_AA)
    cv2.putText(frame, txt_byte, (1020, 32), cv2.FONT_HERSHEY_DUPLEX, 0.65, (200, 200, 255), 1, cv2.LINE_AA)

    time_sec = f_idx / 25.0
    txt_meta = f"Frame {f_idx:04d}/{total_frames:04d} ({time_sec:04.1f}s) | Speed: {fps_proc:04.1f} FPS | Stage 1-4 End-to-End Inference | IIT Goa BTP"
    cv2.putText(frame, txt_meta, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 230), 1, cv2.LINE_AA)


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
    cv2.putText(frame, "Stage 2: Predicted FIDTM Map", (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def draw_legend(frame):
    h, w = frame.shape[:2]
    lw, lh = 280, 80
    x1, y1 = 20, h - lh - 20
    x2, y2 = x1 + lw, y1 + lh
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 120, 160), 1)
    
    cv2.putText(frame, "TRACKING METHODOLOGY:", (x1 + 10, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "- 4D Kalman Motion State (x, y, vx, vy)", (x1 + 10, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Multi-Cue Hungarian Association Cost", (x1 + 10, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "- Two-Stage BYTE Low-Score Recovery", (x1 + 10, y1 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 255, 120), 1, cv2.LINE_AA)


def process_video(
    input_path="demo_youtube_raw.mp4",
    output_path="demo_youtube_tracked_clip.mp4",
    checkpoint_path="saved_models_niot_fidtm/model_best.pth.tar",
    max_frames=600,
    tau_high=0.35,
    tau_low=0.15,
):
    global RUNNING
    print(f"=== Running YouTube Video Tracking Demo ===")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Device: {DEVICE}")

    model = FCNet().to(DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    print("Stage 2 FCNet-FIDTM weights successfully loaded!")

    cap = cv2.VideoCapture(input_path)
    total_in_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    num_to_process = min(total_in_frames, max_frames) if max_frames > 0 else total_in_frames
    print(f"Processing {num_to_process} / {total_in_frames} frames at {fps_in} FPS...")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(output_path, fourcc, fps_in, (TRAIN_W, TRAIN_H))

    tracker = ByteTrackFishCounter(min_hits=4, max_age=30, d_max=120.0)

    t_start = time.time()
    total_byte_rec = 0
    fps_smooth = 25.0
    processed_count = 0

    try:
        for f_idx in range(num_to_process):
            if not RUNNING:
                print(f"Early stop requested at frame {f_idx}")
                break

            ret, frame_bgr = cap.read()
            if not ret:
                break

            t_frame_start = time.time()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_raw = Image.fromarray(frame_rgb)
            if pil_raw.size != (TRAIN_W, TRAIN_H):
                pil_raw = pil_raw.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
            restored_pil = restore_underwater_image(pil_raw, gated=True)

            inp_tensor = TRANSFORM(restored_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred_map = torch.clamp(model(inp_tensor, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()

            lmds_out = lmds_extract_centroids(
                pred_map, tau_high=tau_high, tau_low_abs=tau_low, min_dist_px=18.0, scale_x=8.0, scale_y=8.0
            )
            high_dets = lmds_out["high"]
            low_dets = lmds_out["low"]

            step_info = tracker.step(high_dets, low_dets, f_idx)
            total_byte_rec += step_info["recovered_by_byte"]

            canvas = cv2.cvtColor(np.asarray(restored_pil), cv2.COLOR_RGB2BGR)

            active_tracks = [t for t in tracker.tracks if t.time_since_update <= 5 and len(t.history) >= 2]
            
            for trk in active_tracks:
                color = get_color(trk.track_id)
                hist_pts = [(int(h[1]), int(h[2])) for h in trk.history[-25:]]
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

                if trk.state == "Confirmed":
                    badge_text = f"Fish #{trk.track_id} ({trk.score:.2f})"
                    bg_color = (20, 20, 20)
                else:
                    badge_text = f"Init #{trk.track_id}"
                    bg_color = (60, 60, 60)

                (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                bx1 = max(0, curr_x - tw // 2 - 4)
                by1 = max(85, curr_y - radius - th - 8)
                bx2 = min(TRAIN_W, bx1 + tw + 8)
                by2 = by1 + th + 6
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), bg_color, -1)
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 1)
                cv2.putText(canvas, badge_text, (bx1 + 4, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            t_frame_end = time.time()
            inst_fps = 1.0 / max(1e-4, t_frame_end - t_frame_start)
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps

            inst_cnt = len([t for t in tracker.tracks if t.time_since_update == 0 and t.state == "Confirmed"])
            if inst_cnt == 0:
                inst_cnt = len(high_dets)

            draw_inset_heatmap(canvas, pred_map)
            draw_legend(canvas)
            draw_hud(
                canvas,
                f_idx + 1,
                num_to_process,
                fps_smooth,
                inst_cnt,
                tracker.cumulative_unique_count,
                tracker.naive_frame_sum,
                total_byte_rec,
            )

            out_writer.write(canvas)
            processed_count += 1

            if (f_idx + 1) % 50 == 0 or (f_idx + 1) == num_to_process:
                elap = time.time() - t_start
                print(f"[{f_idx + 1:04d}/{num_to_process:04d}] Frame speed: {fps_smooth:.1f} FPS | Unique Fish: {tracker.cumulative_unique_count} | Naive Sum: {tracker.naive_frame_sum} | Elapsed: {elap:.1f}s")
                sys.stdout.flush()

    finally:
        cap.release()
        out_writer.release()
        total_time = time.time() - t_start
        print(f"=== Video Writer Finalized ({processed_count} frames, {total_time:.1f}s, {processed_count / max(1e-3, total_time):.1f} FPS) ===")
        print(f"Final Cumulative Unique Count: {tracker.cumulative_unique_count}")
        print(f"Final Naive Frame Sum: {tracker.naive_frame_sum}")
        print(f"Overcount Factor Prevented: {tracker.naive_frame_sum / max(1, tracker.cumulative_unique_count):.2f}x")
        print(f"Saved tracked demo video to: {output_path}")
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="demo_youtube_raw.mp4")
    parser.add_argument("--output", type=str, default="demo_youtube_tracked_clip.mp4")
    parser.add_argument("--ckpt", type=str, default="saved_models_niot_fidtm/model_best.pth.tar")
    parser.add_argument("--frames", type=int, default=500)  # 20 seconds at 25 fps
    parser.add_argument("--tau_high", type=float, default=0.35)
    parser.add_argument("--tau_low", type=float, default=0.15)
    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_path=args.output,
        checkpoint_path=args.ckpt,
        max_frames=args.frames,
        tau_high=args.tau_high,
        tau_low=args.tau_low,
    )
