#!/usr/bin/env python3
"""
generate_density_map_video.py
=============================
Generates full-resolution diagnostic videos of the FCNet-FIDTM predicted density maps
across the 240 continuous 30-FPS frames of the YouTube source video.

Outputs:
1. `demo_iocfish5k_density_map_video.mp4`:
   Full 1280x720 JET/Turbo colormapped neural density map showing conic distance peaks
   with peak centroid crosshairs and telemetry HUD.
2. `demo_iocfish5k_diagnostic_side_by_side.mp4`:
   Synchronized 2-panel comparison (Top: Original RGB fish with raw peaks;
   Bottom: Neural FIDTM density heatmap) to pinpoint whether missing detections
   stem from neural feature collapse or tracker gating.
"""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FCNET_DIR = os.path.join(PROJECT_DIR, "FCNet", "FCNet")

for p in [SCRIPT_DIR, PROJECT_DIR, FCNET_DIR]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

if os.path.exists(FCNET_DIR):
    os.chdir(FCNET_DIR)

import time
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import FCNet
from fidtm_utils import lmds_extract_centroids

TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def render_density_videos(
    source_video="/Users/harshiniinta/Desktop/BTP/spam/iocfish5k_yt_source_clip.mp4",
    output_heatmap_path="/Users/harshiniinta/Desktop/BTP/demo_iocfish5k_density_map_video.mp4",
    output_split_path="/Users/harshiniinta/Desktop/BTP/demo_iocfish5k_diagnostic_side_by_side.mp4",
    checkpoint_path="/Users/harshiniinta/Desktop/BTP/saved_models_iocfish5k_fidtm_200e/model_best.pth.tar",
    max_frames=240,
):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FCNet on device: {device}")
    model = FCNet().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    sd = ckpt["state_dict"]
    if list(sd.keys())[0].startswith("module."):
        sd = {k[7:]: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()

    cap = cv2.VideoCapture(source_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*("avc1" if sys.platform == "darwin" else "mp4v"))

    # Writer 1: Full 1280x720 pure density map video
    writer_heat = cv2.VideoWriter(output_heatmap_path, fourcc, float(fps), (TRAIN_W, TRAIN_H))

    # Writer 2: Stacked 1280x720 (640x360 top + 640x360 bottom letterboxed or 1280x720 split)
    # Let's make Writer 2 a high-res stacked video: 1280 width x 720 height (360 top, 360 bottom)
    writer_split = cv2.VideoWriter(output_split_path, fourcc, float(fps), (TRAIN_W, TRAIN_H))

    print(f"Rendering {max_frames} frames to {output_heatmap_path} and {output_split_path}...")
    t_start = time.time()

    for f_idx in range(max_frames):
        ret, bgr_frame = cap.read()
        if not ret:
            break

        if (bgr_frame.shape[1], bgr_frame.shape[0]) != (TRAIN_W, TRAIN_H):
            bgr_frame = cv2.resize(bgr_frame, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)

        rgb_pil = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        inp = TRANSFORM(rgb_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_pred = model(inp, "test")
            pmap = torch.clamp(raw_pred, min=0.0, max=1.2)[0, 0].cpu().numpy()

        p_max = float(pmap.max())
        p_mean = float(pmap.mean())

        # Extract LMDS peaks at multiple thresholds to diagnose sensitivity
        out_strong = lmds_extract_centroids(pmap, tau_high=0.25, tau_low_abs=0.18, min_dist_px=30.0, scale_x=8.0, scale_y=8.0)
        out_sensitive = lmds_extract_centroids(pmap, tau_high=0.15, tau_low_abs=0.10, min_dist_px=25.0, scale_x=8.0, scale_y=8.0)

        # Build full 1280x720 JET colormap
        norm_map = np.clip(pmap / 0.95, 0.0, 1.0)
        u8_map = (norm_map * 255.0).astype(np.uint8)
        color_heatmap = cv2.applyColorMap(u8_map, cv2.COLORMAP_JET)
        full_heatmap = cv2.resize(color_heatmap, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_CUBIC)

        # Draw peak markers on the full heatmap
        heat_canvas = full_heatmap.copy()
        for cand in out_sensitive["high"]:
            cx, cy, s = int(round(cand[0])), int(round(cand[1])), float(cand[2])
            # Draw cyan dot for sensitive peaks
            cv2.circle(heat_canvas, (cx, cy), 4, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(heat_canvas, (cx, cy), 12, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(heat_canvas, f"{s:.2f}", (cx + 8, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

        # Top HUD for Heatmap Video
        overlay_h = heat_canvas.copy()
        cv2.rectangle(overlay_h, (0, 0), (TRAIN_W, 72), (10, 15, 25), -1)
        cv2.addWeighted(overlay_h, 0.85, heat_canvas, 0.15, 0, heat_canvas)
        cv2.line(heat_canvas, (0, 72), (TRAIN_W, 72), (0, 200, 255), 2)

        time_sec = (f_idx + 1) / fps
        txt_h1 = f"FCNet-FIDTM Predicted Density Map M(x, y)"
        txt_h2 = f"Frame {f_idx + 1:03d}/{max_frames:03d} ({time_sec:04.1f}s) | Max Peak: {p_max:.3f} | Strong Peaks (>=0.25): {len(out_strong['high'])} | Sensitive (>=0.15): {len(out_sensitive['high'])}"
        cv2.putText(heat_canvas, txt_h1, (20, 28), cv2.FONT_HERSHEY_DUPLEX, 0.68, (0, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(heat_canvas, txt_h2, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 240), 1, cv2.LINE_AA)

        # Colorbar reference on bottom right
        cb_x1, cb_y1 = TRAIN_W - 220, TRAIN_H - 36
        cb_w, cb_h = 180, 14
        grad = np.linspace(0, 255, cb_w, dtype=np.uint8).reshape(1, cb_w)
        grad_bar = cv2.applyColorMap(np.repeat(grad, cb_h, axis=0), cv2.COLORMAP_JET)
        heat_canvas[cb_y1:cb_y1+cb_h, cb_x1:cb_x1+cb_w] = grad_bar
        cv2.rectangle(heat_canvas, (cb_x1 - 1, cb_y1 - 1), (cb_x1 + cb_w + 1, cb_y1 + cb_h + 1), (255, 255, 255), 1)
        cv2.putText(heat_canvas, "0.0", (cb_x1 - 24, cb_y1 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(heat_canvas, "1.0", (cb_x1 + cb_w + 4, cb_y1 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        writer_heat.write(heat_canvas)

        # ========================================================
        # Build Writer 2: Stacked Diagnostic Video (1280x720)
        # Top 360px: Original RGB video with detected peak dots
        # Bottom 360px: FIDTM Density Heatmap
        # ========================================================
        split_canvas = np.zeros((TRAIN_H, TRAIN_W, 3), dtype=np.uint8)

        # Top: Original RGB (scaled to 1280x360)
        top_rgb = cv2.resize(bgr_frame, (TRAIN_W, 360), interpolation=cv2.INTER_AREA)
        # Scale coordinates for top half (y scaled by 360/720 = 0.5)
        for cand in out_sensitive["high"]:
            cx = int(round(cand[0]))
            cy = int(round(cand[1] * (360.0 / 720.0)))
            cv2.circle(top_rgb, (cx, cy), 4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(top_rgb, f"{cand[2]:.2f}", (cx + 6, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1, cv2.LINE_AA)

        # Top label
        cv2.rectangle(top_rgb, (0, 0), (320, 28), (15, 20, 30), -1)
        cv2.putText(top_rgb, "Top: Original RGB Video + Neural Detections", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

        # Bottom: Heatmap (scaled to 1280x360)
        bot_heat = cv2.resize(full_heatmap, (TRAIN_W, 360), interpolation=cv2.INTER_AREA)
        for cand in out_sensitive["high"]:
            cx = int(round(cand[0]))
            cy = int(round(cand[1] * (360.0 / 720.0)))
            cv2.circle(bot_heat, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)

        # Bottom label
        cv2.rectangle(bot_heat, (0, 0), (360, 28), (15, 20, 30), -1)
        cv2.putText(bot_heat, "Bottom: 200-Epoch FCNet-FIDTM Density Map", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

        # Stack top and bottom
        split_canvas[0:360, :] = top_rgb
        split_canvas[360:720, :] = bot_heat
        cv2.line(split_canvas, (0, 360), (TRAIN_W, 360), (0, 200, 255), 2)

        writer_split.write(split_canvas)

        if (f_idx + 1) in (45, 135, 225):
            sample_heat = os.path.join(PROJECT_DIR, f"verify_density_map_frame_{f_idx+1:03d}.jpg")
            sample_split = os.path.join(PROJECT_DIR, f"verify_diagnostic_split_frame_{f_idx+1:03d}.jpg")
            cv2.imwrite(sample_heat, heat_canvas)
            cv2.imwrite(sample_split, split_canvas)

        if (f_idx + 1) % 50 == 0 or (f_idx + 1) == max_frames:
            elap = time.time() - t_start
            print(f"[{f_idx + 1:03d}/{max_frames:03d}] Max Peak: {p_max:.3f} | Peaks: {len(out_sensitive['high'])} | Elapsed: {elap:.1f}s", flush=True)

    cap.release()
    writer_heat.release()
    writer_split.release()

    total_time = time.time() - t_start
    print(f"\nFinished rendering in {total_time:.1f}s ({max_frames / max(1e-3, total_time):.1f} FPS)!")
    print(f"1. Pure Density Map Video: {output_heatmap_path}")
    print(f"2. Stacked Diagnostic Video: {output_split_path}")


if __name__ == "__main__":
    render_density_videos()
