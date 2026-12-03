#!/usr/bin/env python3
"""
render_gaussian_vs_fidtm_heatmap_video.py
=========================================
Renders the synchronized 1920x1080 Gaussian vs. FIDTM Heatmap Comparison Video
for `/Users/harshiniinta/Desktop/BTP_FINAL/04_Diagnostic_RGB_vs_FIDTM_Heatmap.mp4`
(plus a high-res static comparison frame PNG).

Layout (1920x1080):
  - Top Header (72 px): Title + live frame telemetry (Gaussian count/peaks vs FIDTM peaks)
  - Left Column (960x1008) — FCNet-Gaussian (200 Epochs):
      * Upper (960x484): Original RGB + Gaussian extracted centroids (shows merged school blobs)
      * Lower (960x524): Full-resolution FCNet-Gaussian Density Heatmap (plateau mode-collapse)
  - Right Column (960x1008) — FCNet-FIDTM (200 Epochs):
      * Upper (960x484): Original RGB + FIDTM LMDS centroids (every individual fish resolved)
      * Lower (960x524): Full-resolution FCNet-FIDTM Conic Heatmap (sharp separable peaks)
"""

import os
import sys
import shutil
import time
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

PROJECT_DIR = "/Users/harshiniinta/Desktop/BTP"
CODE_DIR = os.path.join(PROJECT_DIR, "code_modules")
FCNET_DIR = os.path.join(PROJECT_DIR, "FCNet")
for p in [CODE_DIR, FCNET_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(PROJECT_DIR)

from model import FCNet
from fidtm_utils import lmds_extract_centroids

TRAIN_W, TRAIN_H = 1280, 720
SRC_VIDEO = os.path.join(PROJECT_DIR, "btp-underwater-fish-counting-tracking", "datasets", "mot_tracking_benchmark", "iocfish5k_yt_source_clip.mp4")
CKPT_GAUSS = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_gaussian_200e", "model_best.pth.tar")
CKPT_FIDTM = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")

BTP_FINAL_DIR = "/Users/harshiniinta/Desktop/BTP_FINAL"
OUT_MP4 = os.path.join(BTP_FINAL_DIR, "04_Diagnostic_RGB_vs_FIDTM_Heatmap.mp4")
OUT_PNG = os.path.join(BTP_FINAL_DIR, "Gaussian_vs_FIDTM_Heatmap_Comparison.png")
BACKUP_MP4 = "/Users/harshiniinta/.gemini/antigravity/brain/fdeae52f-0d5f-4412-95e7-f9043c1de8bb/scratch/backup_04_Diagnostic_RGB_vs_FIDTM_Heatmap.mp4"


def load_model(ckpt_path, device):
    m = FCNet().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def extract_gaussian_peaks(gauss_map, tau_high=0.035, min_dist_px=38.0, y_min=88.0):
    t_map = torch.from_numpy(gauss_map).float().unsqueeze(0).unsqueeze(0)
    pooled = F.max_pool2d(t_map, kernel_size=3, stride=1, padding=1)
    keep = (t_map == pooled) & (t_map >= tau_high)
    ys, xs = torch.where(keep[0, 0])
    if len(ys) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    scores = t_map[0, 0, ys, xs].numpy()
    xs_px = (xs.numpy().astype(np.float32) + 0.5) * 8.0
    ys_px = (ys.numpy().astype(np.float32) + 0.5) * 8.0
    mask = (ys_px >= y_min) & (ys_px <= TRAIN_H - 15.0)
    xs_px, ys_px, scores = xs_px[mask], ys_px[mask], scores[mask]
    order = np.argsort(-scores)
    cands = np.stack([xs_px[order], ys_px[order], scores[order]], axis=-1).astype(np.float32)
    kept = []
    for c in cands:
        if not any(((c[0] - k[0]) / 62.0) ** 2 + ((c[1] - k[1]) / 32.0) ** 2 < 1.0 for k in kept):
            kept.append(c)
    return np.array(kept, dtype=np.float32) if kept else np.zeros((0, 3), dtype=np.float32)


def extract_fidtm_clean_peaks(fidt_map, tau_high=0.20, y_min=88.0):
    lmds = lmds_extract_centroids(fidt_map, tau_high=tau_high, tau_low_abs=0.12, min_dist_px=28.0)
    cands = lmds["high"]
    if len(cands) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    cands = cands[(cands[:, 1] >= y_min) & (cands[:, 1] <= TRAIN_H - 15.0)]
    kept = []
    for c in cands:
        if not any(((c[0] - k[0]) / 62.0) ** 2 + ((c[1] - k[1]) / 32.0) ** 2 < 1.0 for k in kept):
            kept.append(c)
    return np.array(kept, dtype=np.float32) if kept else np.zeros((0, 3), dtype=np.float32)


def draw_colorbar(panel, x1, y1, w, h, min_lbl, max_lbl):
    grad = np.linspace(0, 255, w, dtype=np.uint8).reshape(1, w)
    bar = cv2.applyColorMap(np.repeat(grad, h, axis=0), cv2.COLORMAP_JET)
    panel[y1:y1 + h, x1:x1 + w] = bar
    cv2.rectangle(panel, (x1 - 1, y1 - 1), (x1 + w + 1, y1 + h + 1), (235, 240, 250), 1)
    cv2.putText(panel, min_lbl, (x1 - 28, y1 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 240, 250), 1, cv2.LINE_AA)
    cv2.putText(panel, max_lbl, (x1 + w + 5, y1 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 240, 250), 1, cv2.LINE_AA)


def main():
    if os.path.isfile(OUT_MP4) and not os.path.isfile(BACKUP_MP4):
        shutil.copy2(OUT_MP4, BACKUP_MP4)
        print(f"Backed up original heatmap video to {BACKUP_MP4}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading 200-epoch Gaussian & FIDTM models on {device}...", flush=True)
    model_g = load_model(CKPT_GAUSS, device)
    model_f = load_model(CKPT_FIDTM, device)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(SRC_VIDEO)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    max_frames = 240

    W, H = 1920, 1080
    hdr_h = 72
    col_w = 960
    rgb_h = 484
    hm_h = H - hdr_h - rgb_h  # 524 px

    writer = cv2.VideoWriter(OUT_MP4, cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    t0 = time.time()

    for fi in range(max_frames):
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (TRAIN_W, TRAIN_H):
            fr = cv2.resize(fr, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)

        inp = tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            map_g = torch.clamp(model_g(inp, "test"), min=0.0)[0, 0].cpu().numpy()
            map_f = torch.clamp(model_f(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()

        pks_g = extract_gaussian_peaks(map_g, tau_high=0.035)
        pks_f = extract_fidtm_clean_peaks(map_f, tau_high=0.20)
        gauss_integral = float(map_g.sum())

        canvas = np.zeros((H, W, 3), dtype=np.uint8)

        # 1. Master Top Header (IIT Goa Navy #0C3263 -> BGR (99, 50, 12))
        cv2.rectangle(canvas, (0, 0), (W, hdr_h), (99, 50, 12), -1)
        cv2.line(canvas, (0, hdr_h - 2), (W, hdr_h - 2), (255, 200, 60), 2)
        cv2.putText(
            canvas,
            "FCNet-Gaussian vs. FCNet-FIDTM: Synchronized Neural Density Heatmap Comparison",
            (24, 30), cv2.FONT_HERSHEY_DUPLEX, 0.74, (255, 255, 255), 2, cv2.LINE_AA
        )
        sub = (
            f"Frame {fi+1:03d}/{max_frames} ({(fi+1)/fps:04.1f}s @ 30 FPS) | "
            f"Gaussian Integral Sum: {gauss_integral:.1f} (Local Peaks: {len(pks_g)})  vs.  "
            f"FIDTM Sharp Separable Peaks: {len(pks_f)}"
        )
        cv2.putText(canvas, sub, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 225, 210), 1, cv2.LINE_AA)

        # Helper to render one column (RGB top + Heatmap bottom)
        def build_column(raw_map, pks, is_fidtm):
            sx_rgb, sy_rgb = col_w / float(TRAIN_W), rgb_h / float(TRAIN_H)
            sx_hm, sy_hm = col_w / float(TRAIN_W), hm_h / float(TRAIN_H)

            rgb_panel = cv2.resize(fr, (col_w, rgb_h), interpolation=cv2.INTER_AREA)

            if is_fidtm:
                norm = np.clip(raw_map / 0.92, 0.0, 1.0)
                accent = (110, 255, 130)  # Green
                rgb_title = f"Proposed FCNet-FIDTM: RGB + Clean Centroids ({len(pks)} fish localized)"
                hm_title = f"200-Epoch FCNet-FIDTM Heatmap: Sharp Conic Peaks (Max={raw_map.max():.2f})"
                hm_note = "Crisp valleys between close fish -> zero crowd merging"
                dot_rgb = (0, 255, 140)
                cb_max = "1.0"
            else:
                g_ceil = max(0.075, float(np.percentile(raw_map, 99.95)) * 1.05)
                norm = np.clip(raw_map / g_ceil, 0.0, 1.0)
                accent = (70, 150, 255)   # Orange-amber in BGR
                rgb_title = f"Baseline FCNet-Gaussian: RGB + Local Maxima ({len(pks)} peaks, Sum={gauss_integral:.1f})"
                hm_title = f"200-Epoch FCNet-Gaussian Heatmap: Blurred Merged Blobs (Max={raw_map.max():.3f})"
                hm_note = "Overlapping 2D Gaussians merge into flat plateaus -> adjacent fish centroids vanish"
                dot_rgb = (60, 165, 255)
                cb_max = f"{g_ceil:.2f}"

            u8 = (norm * 255.0).astype(np.uint8)
            hm_panel = cv2.resize(cv2.applyColorMap(u8, cv2.COLORMAP_JET), (col_w, hm_h), interpolation=cv2.INTER_CUBIC)

            # Draw peaks on RGB & Heatmap
            for cx_f, cy_f, sc in pks:
                rx_i, ry_i = int(round(cx_f * sx_rgb)), int(round(cy_f * sy_rgb))
                hx_i, hy_i = int(round(cx_f * sx_hm)), int(round(cy_f * sy_hm))

                cv2.circle(rgb_panel, (rx_i, ry_i), 5, dot_rgb, -1, cv2.LINE_AA)
                cv2.circle(rgb_panel, (rx_i, ry_i), 9, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(rgb_panel, f"{sc:.2f}", (rx_i + 7, ry_i - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, dot_rgb, 1, cv2.LINE_AA)

                cv2.circle(hm_panel, (hx_i, hy_i), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(hm_panel, (hx_i, hy_i), 10, (255, 255, 255), 1, cv2.LINE_AA)

            # RGB top bar
            ov1 = rgb_panel.copy()
            cv2.rectangle(ov1, (0, 0), (col_w, 36), (26, 18, 12), -1)
            cv2.addWeighted(ov1, 0.82, rgb_panel, 0.18, 0, rgb_panel)
            cv2.line(rgb_panel, (0, 36), (col_w, 36), accent, 2)
            cv2.putText(rgb_panel, rgb_title, (14, 24), cv2.FONT_HERSHEY_DUPLEX, 0.47, accent, 1, cv2.LINE_AA)

            # Heatmap top bar + bottom explanation + colorbar
            ov2 = hm_panel.copy()
            cv2.rectangle(ov2, (0, 0), (col_w, 54), (26, 18, 12), -1)
            cv2.addWeighted(ov2, 0.85, hm_panel, 0.15, 0, hm_panel)
            cv2.line(hm_panel, (0, 54), (col_w, 54), accent, 2)
            cv2.putText(hm_panel, hm_title, (14, 22), cv2.FONT_HERSHEY_DUPLEX, 0.47, accent, 1, cv2.LINE_AA)
            cv2.putText(hm_panel, hm_note, (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (230, 235, 245), 1, cv2.LINE_AA)

            return np.vstack([rgb_panel, hm_panel])

        left_col = build_column(map_g, pks_g, is_fidtm=False)
        right_col = build_column(map_f, pks_f, is_fidtm=True)

        canvas[hdr_h:H, 0:col_w] = left_col
        canvas[hdr_h:H, col_w:W] = right_col
        cv2.line(canvas, (col_w, hdr_h), (col_w, H), (255, 255, 255), 2)
        cv2.line(canvas, (0, hdr_h + rgb_h), (W, hdr_h + rgb_h), (180, 200, 225), 1)

        writer.write(canvas)

        if fi == 135:
            cv2.imwrite(OUT_PNG, canvas)

        if (fi + 1) % 60 == 0 or (fi + 1) == max_frames:
            print(f"  Rendered {fi+1}/{max_frames} frames ({time.time()-t0:.1f}s) | Gauss peaks={len(pks_g)} | FIDTM peaks={len(pks_f)}", flush=True)

    cap.release()
    writer.release()
    print(f"Saved updated heatmap comparison video: {OUT_MP4}")
    print(f"Saved static heatmap comparison image: {OUT_PNG}")


if __name__ == "__main__":
    main()
