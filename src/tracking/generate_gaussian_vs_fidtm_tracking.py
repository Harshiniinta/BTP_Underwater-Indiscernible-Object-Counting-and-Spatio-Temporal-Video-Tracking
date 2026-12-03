#!/usr/bin/env python3
"""
generate_gaussian_vs_fidtm_tracking.py
======================================
Generates Comparative Tracking Videos for BTP Defense & Mentor Review:
  1. Side-by-Side Synchronized Comparative Video:
     Left:  FCNet (Gaussian Density Map Baseline) - Shows cluster collapse & track fragmentation
     Right: FCNet-FIDTM (Proposed Method)         - Shows stable persistent 4D Kalman trajectories
  2. Standalone Gaussian Tracking Video:
     Full 1280x720 video demonstrating Gaussian density map tracking behavior.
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
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import FCNet
from fidtm_utils import lmds_extract_centroids
from stage4_tracker import ByteTrackFishCounter

TRAIN_W, TRAIN_H = 1280, 720

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

PALETTE_FIDTM = [
    (0, 255, 120), (0, 215, 255), (255, 190, 0), (255, 105, 180),
    (80, 255, 255), (50, 225, 50), (255, 140, 40), (180, 130, 255),
    (0, 255, 200), (255, 120, 220), (120, 255, 80), (255, 110, 90),
    (60, 180, 255), (255, 220, 80), (140, 252, 60), (238, 150, 238)
]

PALETTE_GAUSS = [
    (0, 140, 255), (50, 100, 255), (0, 180, 255), (120, 120, 255),
    (0, 165, 255), (70, 70, 255), (30, 120, 255), (90, 140, 255),
    (40, 100, 240), (10, 150, 255), (80, 80, 255), (0, 200, 255)
]


def get_color_fidtm(idx):
    return PALETTE_FIDTM[int(idx) % len(PALETTE_FIDTM)]


def get_color_gauss(idx):
    return PALETTE_GAUSS[int(idx) % len(PALETTE_GAUSS)]


def extract_gaussian_centroids(gauss_map, tau_high=0.035, tau_low=0.015, min_dist_px=38.0):
    t_map = torch.from_numpy(gauss_map).float().unsqueeze(0).unsqueeze(0)
    pooled = F.max_pool2d(t_map, kernel_size=3, stride=1, padding=1)
    keep = (t_map == pooled) & (t_map >= tau_low)
    ys, xs = torch.where(keep[0, 0])
    if len(ys) == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return {"all": empty, "high": empty, "low": empty}

    scores = t_map[0, 0, ys, xs].numpy()
    xs_px = (xs.numpy().astype(np.float32) + 0.5) * 8.0
    ys_px = (ys.numpy().astype(np.float32) + 0.5) * 8.0

    order = np.argsort(-scores)
    cands = np.stack([xs_px[order], ys_px[order], scores[order]], axis=-1).astype(np.float32)

    kept = []
    for c in cands:
        if not any(np.hypot(c[0] - k[0], c[1] - k[1]) < min_dist_px for k in kept):
            kept.append(c)
    kept = np.array(kept, dtype=np.float32) if kept else np.zeros((0, 3), dtype=np.float32)

    high = kept[kept[:, 2] >= tau_high] if len(kept) > 0 else np.zeros((0, 3), dtype=np.float32)
    low = kept[(kept[:, 2] < tau_high) & (kept[:, 2] >= tau_low)] if len(kept) > 0 else np.zeros((0, 3), dtype=np.float32)
    return {"all": kept, "high": high, "low": low}


def render_panel(
    frame_bgr,
    pred_map,
    tracker,
    display_id_map,
    smoothed_trails,
    next_disp_id_ref,
    is_fidtm=True,
    model_name="FCNet-FIDTM",
    status_tag="Proposed Method",
    norm_max=0.90,
    naive_sum=0
):
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Inset Heatmap
    norm_map = np.clip(pred_map / norm_max, 0.0, 1.0)
    u8_map = (norm_map * 255.0).astype(np.uint8)
    color_map = cv2.applyColorMap(u8_map, cv2.COLORMAP_JET)

    inset_w, inset_h = 240, 135
    resized_heat = cv2.resize(color_map, (inset_w, inset_h), interpolation=cv2.INTER_LINEAR)
    x1, y1 = w - inset_w - 15, h - inset_h - 15
    x2, y2 = x1 + inset_w, y1 + inset_h

    border_color = (0, 255, 120) if is_fidtm else (0, 140, 255)
    cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), border_color, 2)
    canvas[y1:y2, x1:x2] = resized_heat

    lbl_box = (15, 23, 42)
    cv2.rectangle(canvas, (x1, y1), (x1 + 175, y1 + 22), lbl_box, -1)
    lbl_text = "FIDTM Conic Map" if is_fidtm else "Gaussian Map"
    cv2.putText(canvas, lbl_text, (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # Active confirmed tracks
    active_tracks = [
        t for t in tracker.tracks
        if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 8
    ]

    for trk in active_tracks:
        if trk.track_id not in display_id_map:
            display_id_map[trk.track_id] = next_disp_id_ref[0]
            next_disp_id_ref[0] += 1
        disp_id = display_id_map[trk.track_id]
        color = get_color_fidtm(disp_id) if is_fidtm else get_color_gauss(disp_id)

        raw_x, raw_y = float(trk.x[0]), float(trk.x[1])
        if disp_id not in smoothed_trails:
            smoothed_trails[disp_id] = [(raw_x, raw_y)]
        else:
            px, py = smoothed_trails[disp_id][-1]
            step_dist = float(np.hypot(raw_x - px, raw_y - py))
            alpha_ema = 0.22 if step_dist > 18.0 else 0.45
            sx = alpha_ema * raw_x + (1.0 - alpha_ema) * px
            sy = alpha_ema * raw_y + (1.0 - alpha_ema) * py
            smoothed_trails[disp_id].append((sx, sy))
            if len(smoothed_trails[disp_id]) > 25:
                smoothed_trails[disp_id] = smoothed_trails[disp_id][-25:]

        hist_pts = [(int(round(pt[0])), int(round(pt[1]))) for pt in smoothed_trails[disp_id]]
        if len(hist_pts) >= 2:
            for p_i in range(1, len(hist_pts)):
                alpha = (p_i + 1) / len(hist_pts)
                thickness = max(1, int(round(1.0 + 1.8 * alpha)))
                cv2.line(canvas, hist_pts[p_i - 1], hist_pts[p_i], color, thickness, cv2.LINE_AA)

        curr_x, curr_y = hist_pts[-1]
        cv2.circle(canvas, (curr_x, curr_y), 5, color, -1, cv2.LINE_AA)

        # ID Badge
        id_str = f"#{disp_id}"
        (tw, th), _ = cv2.getTextSize(id_str, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        bx = int(curr_x + 8)
        by = int(curr_y - 8)
        bx = np.clip(bx, 5, w - tw - 10)
        by = np.clip(by, th + 5, h - 5)
        cv2.rectangle(canvas, (bx - 2, by - th - 2), (bx + tw + 2, by + 2), (15, 23, 42), -1)
        cv2.putText(canvas, id_str, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # Panel HUD Banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
    banner_accent = (0, 255, 120) if is_fidtm else (0, 140, 255)
    cv2.line(canvas, (0, 64), (w, 64), banner_accent, 2)

    title_txt = f"{model_name} ({status_tag})"
    cv2.putText(canvas, title_txt, (15, 26), cv2.FONT_HERSHEY_DUPLEX, 0.68, banner_accent, 2, cv2.LINE_AA)

    stats_txt = f"Fish in Frame: {len(active_tracks):2d}  |  Unique Fish Tracked: {tracker.cumulative_unique_count:2d}  |  Naive Dets: {naive_sum:,}"
    cv2.putText(canvas, stats_txt, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 250), 1, cv2.LINE_AA)

    return canvas, len(active_tracks)


def main():
    source_video = "/Users/harshiniinta/Desktop/BTP/spam/iocfish5k_yt_source_clip.mp4"
    out_comparison = "/Users/harshiniinta/Desktop/BTP/demo_iocfish5k_comparison_gaussian_vs_fidtm.mp4"
    out_gaussian_solo = "/Users/harshiniinta/Desktop/BTP/demo_iocfish5k_tracked_gaussian.mp4"

    ckpt_fidtm = "/Users/harshiniinta/Desktop/BTP/saved_models_iocfish5k_fidtm_200e/model_best.pth.tar"
    ckpt_gauss = "/Users/harshiniinta/Desktop/BTP/saved_models_iocfish5k_gaussian_200e/model_best.pth.tar"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=> Using device: {device}")

    # Load FIDTM
    print("=> Loading FCNet-FIDTM (200e checkpoint)...")
    model_f = FCNet().to(device)
    sd_f = torch.load(ckpt_fidtm, map_location=device)["state_dict"]
    if list(sd_f.keys())[0].startswith("module."):
        sd_f = {k[7:]: v for k, v in sd_f.items()}
    model_f.load_state_dict(sd_f, strict=False)
    model_f.eval()

    # Load Gaussian
    print("=> Loading FCNet-Gaussian (200e checkpoint)...")
    model_g = FCNet().to(device)
    sd_g = torch.load(ckpt_gauss, map_location=device)["state_dict"]
    if list(sd_g.keys())[0].startswith("module."):
        sd_g = {k[7:]: v for k, v in sd_g.items()}
    model_g.load_state_dict(sd_g, strict=False)
    model_g.eval()

    cap = cv2.VideoCapture(source_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"=> Source video: {total_frames} frames @ {fps:.1f} FPS")

    # Trackers
    tracker_f = ByteTrackFishCounter(min_hits=4, max_age=55, d_max=48.0, w_motion=0.82, w_topo=0.10, w_dir=0.08)
    tracker_g = ByteTrackFishCounter(min_hits=4, max_age=55, d_max=48.0, w_motion=0.82, w_topo=0.10, w_dir=0.08)

    # State maps
    disp_map_f = {}
    trails_f = {}
    next_id_f = [1]

    disp_map_g = {}
    trails_g = {}
    next_id_g = [1]

    naive_f = 0
    naive_g = 0

    # Video writers
    # Side-by-side dimensions: 1920 x 600 (Master title bar 60px + two 960x540 panels)
    COMP_W = 1920
    COMP_H = 600
    PANEL_W = 960
    PANEL_H = 540

    fourcc = cv2.VideoWriter_fourcc(*("avc1" if sys.platform == "darwin" else "mp4v"))
    writer_comp = cv2.VideoWriter(out_comparison, fourcc, float(fps), (COMP_W, COMP_H))
    writer_gauss = cv2.VideoWriter(out_gaussian_solo, fourcc, float(fps), (TRAIN_W, TRAIN_H))

    sample_frames = [45, 135, 225]

    print("=> Starting frame-by-frame synchronized tracking comparison...")
    t0 = time.time()

    for f_idx in range(total_frames):
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if (frame_bgr.shape[1], frame_bgr.shape[0]) != (TRAIN_W, TRAIN_H):
            frame_bgr = cv2.resize(frame_bgr, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)

        rgb_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inp = TRANSFORM(rgb_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            map_f = torch.clamp(model_f(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
            map_g = torch.clamp(model_g(inp, "test"), min=0.0, max=0.5)[0, 0].cpu().numpy()

        # Detections FIDTM
        lmds_f = lmds_extract_centroids(map_f, tau_high=0.20, tau_low_abs=0.10, min_dist_px=38.0)
        cands_f = lmds_f["all"]
        if len(cands_f) > 0:
            cands_f = cands_f[(cands_f[:, 1] >= 88.0) & (cands_f[:, 1] <= TRAIN_H - 15.0)]
        # Elliptical fish body NMS
        if len(cands_f) > 1:
            kept_f = []
            for c in cands_f:
                if not any(((c[0] - k[0])/62.0)**2 + ((c[1] - k[1])/32.0)**2 < 1.0 for k in kept_f):
                    kept_f.append(c)
            cands_f = np.array(kept_f, dtype=np.float32) if kept_f else np.zeros((0, 3), dtype=np.float32)
        high_f = cands_f[cands_f[:, 2] >= 0.20] if len(cands_f) > 0 else np.zeros((0, 3), dtype=np.float32)
        low_f = cands_f[(cands_f[:, 2] < 0.20) & (cands_f[:, 2] >= 0.10)] if len(cands_f) > 0 else np.zeros((0, 3), dtype=np.float32)
        naive_f += len(cands_f)
        tracker_f.step(high_f, low_f, f_idx)

        # Velocity clamp FIDTM
        for t in tracker_f.tracks:
            t.x[2] = float(np.clip(t.x[2], -4.5, 4.5))
            t.x[3] = float(np.clip(t.x[3], -4.5, 4.5))

        # Detections Gaussian
        lmds_g = extract_gaussian_centroids(map_g, tau_high=0.035, tau_low=0.015, min_dist_px=38.0)
        cands_g = lmds_g["all"]
        if len(cands_g) > 0:
            cands_g = cands_g[(cands_g[:, 1] >= 88.0) & (cands_g[:, 1] <= TRAIN_H - 15.0)]
        if len(cands_g) > 1:
            kept_g = []
            for c in cands_g:
                if not any(((c[0] - k[0])/62.0)**2 + ((c[1] - k[1])/32.0)**2 < 1.0 for k in kept_g):
                    kept_g.append(c)
            cands_g = np.array(kept_g, dtype=np.float32) if kept_g else np.zeros((0, 3), dtype=np.float32)
        high_g = cands_g[cands_g[:, 2] >= 0.035] if len(cands_g) > 0 else np.zeros((0, 3), dtype=np.float32)
        low_g = cands_g[(cands_g[:, 2] < 0.035) & (cands_g[:, 2] >= 0.015)] if len(cands_g) > 0 else np.zeros((0, 3), dtype=np.float32)
        naive_g += len(cands_g)
        tracker_g.step(high_g, low_g, f_idx)

        for t in tracker_g.tracks:
            t.x[2] = float(np.clip(t.x[2], -4.5, 4.5))
            t.x[3] = float(np.clip(t.x[3], -4.5, 4.5))

        # Render full-res panels
        panel_f_full, inst_f = render_panel(
            frame_bgr, map_f, tracker_f, disp_map_f, trails_f, next_id_f,
            is_fidtm=True, model_name="FCNet-FIDTM", status_tag="PROPOSED METHOD",
            norm_max=0.90, naive_sum=naive_f
        )

        panel_g_full, inst_g = render_panel(
            frame_bgr, map_g, tracker_g, disp_map_g, trails_g, next_id_g,
            is_fidtm=False, model_name="FCNet (Gaussian Density Map)", status_tag="MIDTERM BASELINE",
            norm_max=0.08, naive_sum=naive_g
        )

        # Write solo gaussian
        writer_gauss.write(panel_g_full)

        # Compose Side-by-Side Canvas (1920 x 600)
        panel_f_scaled = cv2.resize(panel_f_full, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        panel_g_scaled = cv2.resize(panel_g_full, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)

        comp_canvas = np.zeros((COMP_H, COMP_W, 3), dtype=np.uint8)
        # Fill master header (0..60)
        cv2.rectangle(comp_canvas, (0, 0), (COMP_W, 60), (12, 18, 30), -1)
        cv2.line(comp_canvas, (0, 59), (COMP_W, 59), (40, 70, 110), 1)

        main_title = "IIT Goa BTP Defense: FCNet (Gaussian Density Map) vs. FCNet-FIDTM Video Tracking Comparison"
        cv2.putText(comp_canvas, main_title, (25, 26), cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)

        sub_title = f"Frame {f_idx+1:03d}/{total_frames:03d} ({(f_idx+1)/fps:.1f}s) | Continuous 30-FPS Transect (Marcelo Ogata / bugDreamer Flores Sea) | 200 Epochs"
        cv2.putText(comp_canvas, sub_title, (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 205, 230), 1, cv2.LINE_AA)

        # Place panels side-by-side
        comp_canvas[60:60+PANEL_H, 0:PANEL_W] = panel_g_scaled
        comp_canvas[60:60+PANEL_H, PANEL_W:COMP_W] = panel_f_scaled

        # Dividing line between panels
        cv2.line(comp_canvas, (PANEL_W, 60), (PANEL_W, COMP_H), (0, 190, 255), 2)

        writer_comp.write(comp_canvas)

        if (f_idx + 1) in sample_frames:
            sample_path = f"/Users/harshiniinta/Desktop/BTP/verify_comparison_frame_{f_idx+1:03d}.jpg"
            cv2.imwrite(sample_path, comp_canvas)
            print(f"  Saved verification frame: {sample_path}")

        if (f_idx + 1) % 30 == 0 or (f_idx + 1) == total_frames:
            print(f"  Processed frame {f_idx+1}/{total_frames} | Gaussian Unique: {tracker_g.cumulative_unique_count} | FIDTM Unique: {tracker_f.cumulative_unique_count}")

    cap.release()
    writer_comp.release()
    writer_gauss.release()

    dt = time.time() - t0
    print(f"\n=> Finished generating comparison videos in {dt:.1f}s ({total_frames/dt:.1f} FPS)!")
    print(f"   Side-by-side video: {out_comparison}")
    print(f"   Standalone Gaussian video: {out_gaussian_solo}")
    print(f"   Final FIDTM Unique: {tracker_f.cumulative_unique_count} (Ground Truth: ~20-25)")
    print(f"   Final Gaussian Unique: {tracker_g.cumulative_unique_count} (Fragmentation & Re-ID inflation)")


if __name__ == "__main__":
    main()
