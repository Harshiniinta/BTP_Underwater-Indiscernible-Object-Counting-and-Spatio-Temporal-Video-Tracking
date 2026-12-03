#!/usr/bin/env python3
"""
render_clean_iocfish5k_oc_vs_oa.py
==================================
Produces the clean IOCfish5K 5373.jpg / 2936.jpg demo matching the BTP slide
pipeline:
  Underwater video -> FCNet-FIDTM -> LMDS centroids (x, y, s)
    -> Pseudo-Box 30x30 px [x+-15, y+-15, s] (centroids_to_boxes)
    -> OC-SORT (Left) vs OA-SORT (Right) + Live Bottom Unique Census Graph
       (comparing ByteTrack baseline vs OC-SORT vs OA-SORT).
"""

import os
import sys

# Ensure repository src/* modules are importable when invoked from repo root
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _sub in ("core", "tracking", "evaluation", "training", "data_prep", "extensions"):
    _p = os.path.join(_REPO_ROOT, "src", _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import json
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) if os.path.basename(os.path.abspath(os.path.join(SCRIPT_DIR, ".."))) == "src" else os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FCNET_DIR = os.path.join(PROJECT_DIR, "FCNet")
sys.path.insert(0, FCNET_DIR)
sys.path.insert(0, SCRIPT_DIR)

from model import FCNet
from fidtm_utils import lmds_extract_centroids
from cvpr_trackers import BaseKalmanTrack, OcSortFishTracker, OaSortFishTracker
from stage4_tracker import ByteTrackFishCounter, KalmanCentroidTrack

TRAIN_W, TRAIN_H = 1280, 720
PSEUDO_HALF = 15.0  # 30x30 px pseudo-box [x+-15, y+-15] in 1280x720 space

PALETTE = [
    (0, 255, 140), (0, 215, 255), (255, 200, 40), (255, 115, 195),
    (90, 255, 255), (80, 235, 90), (255, 150, 50), (190, 140, 255),
    (40, 255, 200), (255, 130, 220), (140, 255, 95), (255, 120, 100),
    (70, 185, 255), (255, 225, 90), (150, 250, 70), (240, 160, 240),
]


def get_color(tid):
    return PALETTE[int(tid) % len(PALETTE)]


def centroids_to_boxes(dets, half=PSEUDO_HALF):
    """Slide pipeline block: converts (x, y, s) centroids to 30x30 px pseudo-boxes [x-15, y-15, x+15, y+15, s]."""
    if len(dets) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(
        [[d[0] - half, d[1] - half, d[0] + half, d[1] + half, d[2]] for d in dets],
        dtype=np.float32,
    )


def elliptical_body_nms(all_cands, confirmed_positions, rx=62.0, ry=32.0):
    if len(all_cands) <= 1:
        return all_cands

    def cand_priority(c):
        x_c, y_c, s_c = float(c[0]), float(c[1]), float(c[2])
        if confirmed_positions:
            min_d = min(float(np.hypot(x_c - p[0], y_c - p[1])) for p in confirmed_positions)
            if min_d <= 45.0:
                return s_c + 1.0 - (min_d / 100.0)
        return s_c

    ordered = sorted(all_cands, key=cand_priority, reverse=True)
    kept = []
    for cand in ordered:
        x1, y1 = float(cand[0]), float(cand[1])
        inside = any(((x1 - float(k[0])) / rx) ** 2 + ((y1 - float(k[1])) / ry) ** 2 < 1.0 for k in kept)
        if not inside:
            kept.append(cand)
    return np.array(kept, dtype=np.float32)


def run_clean_tracker(tracker, pmaps, tau_high, tau_low, adaptive_ratio, rx, ry, y_min=88.0):
    logs, seen_ids, lifespans, active_counts = [], set(), {}, []

    for fi, pmap in enumerate(pmaps):
        lmds = lmds_extract_centroids(
            pmap, tau_high=tau_high, tau_low_abs=tau_low, adaptive_ratio=adaptive_ratio, nms_kernel=3, min_dist_px=18.0
        )
        all_cands = lmds["all"]
        if len(all_cands) > 0:
            all_cands = all_cands[(all_cands[:, 1] >= y_min) & (all_cands[:, 1] <= TRAIN_H - 14.0)]

        confirmed_pos = [
            t.pos for t in tracker.tracks
            if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 12
        ]
        all_cands = elliptical_body_nms(all_cands, confirmed_pos, rx=rx, ry=ry)

        high_dets = all_cands[all_cands[:, 2] >= tau_high] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)
        low_dets = all_cands[(all_cands[:, 2] < tau_high) & (all_cands[:, 2] >= tau_low)] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)

        step_info = tracker.step(high_dets, low_dets, fi)

        active_conf = [
            t for t in tracker.tracks
            if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 8
        ]
        kept_tracks = []
        for t in tracker.tracks:
            if not t.counted_unique:
                on_existing = any(
                    ((t.x[0] - ct.x[0]) / (rx + 3.0)) ** 2 + ((t.x[1] - ct.x[1]) / (ry + 2.0)) ** 2 < 1.0
                    for ct in active_conf
                )
                if on_existing:
                    continue
            kept_tracks.append(t)
        tracker.tracks = kept_tracks

        for t in tracker.tracks:
            t.x[2] = float(np.clip(t.x[2], -4.5, 4.5))
            t.x[3] = float(np.clip(t.x[3], -4.5, 4.5))
            t.P[2, 2] = min(float(t.P[2, 2]), 10.0)
            t.P[3, 3] = min(float(t.P[3, 3]), 10.0)

        out_tracks = [
            (int(t.track_id), float(t.x[0]), float(t.x[1]), t.time_since_update > 0, bool(getattr(t, "recovered_by_oao", False)))
            for t in tracker.tracks
            if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 8
        ]

        for tid, _, _, _, _ in out_tracks:
            seen_ids.add(tid)
            lifespans[tid] = lifespans.get(tid, 0) + 1

        active_counts.append(len(out_tracks))
        logs.append({
            "tracks": out_tracks,
            "det_count": len(high_dets),
            "unique_so_far": len(seen_ids),
            "mean_sev": float(step_info.get("mean_occlusion_severity", 0.0)),
            "oos": int(step_info.get("oos_recoveries", 0)),
            "oao": int(step_info.get("offset_compensations", 0)),
        })

    lens = list(lifespans.values())
    return logs, {
        "total_unique_ids": len(seen_ids),
        "mean_active": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
        "max_active": int(max(active_counts)) if active_counts else 0,
        "short_fragments_lt15f": int(sum(1 for x in lens if x < 15)),
        "mean_track_len_frames": round(float(np.mean(lens)), 1) if lens else 0.0,
        "oos_recoveries": logs[-1]["oos"] if logs else 0,
        "oao_compensations": logs[-1]["oao"] if logs else 0,
    }


def run_bytetrack_census(pmaps, tau_high, tau_low, adaptive_ratio, rx, ry, y_min=88.0):
    KalmanCentroidTrack._next_id = 1
    bt = ByteTrackFishCounter(min_hits=4, max_age=25, d_max=48.0)
    seen, series = set(), []
    for fi, pmap in enumerate(pmaps):
        lmds = lmds_extract_centroids(
            pmap, tau_high=tau_high, tau_low_abs=tau_low, adaptive_ratio=adaptive_ratio, nms_kernel=3, min_dist_px=18.0
        )
        all_cands = lmds["all"]
        if len(all_cands) > 0:
            all_cands = all_cands[(all_cands[:, 1] >= y_min) & (all_cands[:, 1] <= TRAIN_H - 14.0)]
        all_cands = elliptical_body_nms(all_cands, [], rx=rx, ry=ry)
        high_dets = all_cands[all_cands[:, 2] >= tau_high] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)
        low_dets = all_cands[(all_cands[:, 2] < tau_high) & (all_cands[:, 2] >= tau_low)] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)
        bt.step(high_dets, low_dets, fi)
        for t in bt.tracks:
            if t.counted_unique and t.state in ("Confirmed", "Buffered"):
                seen.add(int(t.track_id))
        series.append(len(seen))
    return series


def draw_clean_panel(bgr_frame, pmap, entry, state_dict, title_text, accent_col, fi, total_f):
    w, h = 960, 540
    sx, sy = w / float(TRAIN_W), h / float(TRAIN_H)
    canvas = cv2.resize(bgr_frame, (w, h), interpolation=cv2.INTER_AREA)

    disp_map = state_dict["disp_map"]
    trails = state_dict["trails"]
    bw_px, bh_px = int(round(PSEUDO_HALF * sx)), int(round(PSEUDO_HALF * sy))

    for tid, raw_x, raw_y, pred, rec in entry["tracks"]:
        if tid not in disp_map:
            state_dict["next_id"] += 1
            disp_map[tid] = state_dict["next_id"]
        did = disp_map[tid]
        col = get_color(did)

        px, py = raw_x * sx, raw_y * sy
        if did not in trails:
            trails[did] = [(px, py)]
        else:
            ox, oy = trails[did][-1]
            step_d = float(np.hypot(px - ox, py - oy))
            alpha_ema = 0.22 if step_d > 14.0 else 0.45
            nx = alpha_ema * px + (1.0 - alpha_ema) * ox
            ny = alpha_ema * py + (1.0 - alpha_ema) * oy
            trails[did].append((nx, ny))
            if len(trails[did]) > 22:
                trails[did] = trails[did][-22:]

        pts = [(int(round(x)), int(round(y))) for x, y in trails[did]]
        for j in range(1, len(pts)):
            a = (j + 1) / float(len(pts))
            thick = max(1, int(round(1.0 + 1.5 * a)))
            cv2.line(canvas, pts[j - 1], pts[j], col, thick, cv2.LINE_AA)

        cx, cy = pts[-1]
        # 30x30 px Pseudo-Box [x+-15, y+-15] around the FCNet-FIDTM centroid
        cv2.rectangle(canvas, (cx - bw_px, cy - bh_px), (cx + bw_px, cy + bh_px), col, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 4, col, -1, cv2.LINE_AA)

        badge = f"#{did}"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
        bx1 = min(w - tw - 8, max(4, cx + bw_px + 3))
        by1 = max(56, min(h - th - 12, cy - bh_px))
        bx2, by2 = bx1 + tw + 6, by1 + th + 5
        roi = canvas[by1:by2, bx1:bx2]
        if roi.size > 0:
            dark = np.full_like(roi, (16, 20, 28))
            canvas[by1:by2, bx1:bx2] = cv2.addWeighted(dark, 0.72, roi, 0.28, 0)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 1, cv2.LINE_AA)
        cv2.putText(canvas, badge, (bx1 + 3, by1 + th + 2), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    # Live FIDTM Peak Map inset bottom-right
    iw, ih = 152, 86
    ix, iy = w - iw - 12, h - ih - 12
    norm_m = np.clip(pmap / max(0.35, float(pmap.max()) * 0.90), 0.0, 1.0)
    hm_u8 = (norm_m * 255).astype(np.uint8)
    hm_col = cv2.applyColorMap(cv2.resize(hm_u8, (iw, ih), interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_JET)
    canvas[iy:iy + ih, ix:ix + iw] = hm_col
    cv2.rectangle(canvas, (ix, iy), (ix + iw, iy + ih), accent_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (ix, iy - 15), (ix + iw, iy), (15, 23, 42), -1)
    cv2.putText(canvas, "Live FCNet-FIDTM Peaks", (ix + 5, iy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 240, 255), 1, cv2.LINE_AA)

    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (w, 50), (12, 18, 30), -1)
    cv2.addWeighted(ov, 0.84, canvas, 0.16, 0, canvas)
    cv2.line(canvas, (0, 50), (w, 50), accent_col, 2)
    cv2.putText(canvas, title_text, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent_col, 1, cv2.LINE_AA)
    sub = f"Fr {fi + 1:03d}/{total_f} | Active Fish: {len(entry['tracks'])} | Unique IDs: {entry['unique_so_far']} | Pseudo-Box 30x30"
    if entry["mean_sev"] > 0:
        sub += f" | Sev: {entry['mean_sev']:.2f}"
    cv2.putText(canvas, sub, (12, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 230, 242), 1, cv2.LINE_AA)
    return canvas


def draw_census_chart(fi, total_f, bt_series, oc_series, oa_series, active_series):
    """1920x180 bottom live census strip matching slide Figure style."""
    cw, ch = 1920, 180
    panel = np.full((ch, cw, 3), (18, 22, 30), dtype=np.uint8)
    cv2.line(panel, (0, 0), (cw, 0), (55, 70, 95), 2)
    cv2.putText(panel, "Unique fish counted so far (census) | FCNet-FIDTM -> LMDS -> Pseudo-Box (30x30 px)", (28, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 250), 1, cv2.LINE_AA)

    gx1, gy1, gx2, gy2 = 82, 40, 1560, 156
    y_max = max(35, max(bt_series) + 6)

    for frac in (0.0, 0.5, 1.0):
        yy = int(gy2 - frac * (gy2 - gy1))
        cv2.line(panel, (gx1, yy), (gx2, yy), (42, 50, 66), 1)
        val = int(round(frac * y_max))
        cv2.putText(panel, f"{val}", (32, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 175, 195), 1, cv2.LINE_AA)

    # Active fish instantaneous reference
    mean_act = int(round(np.mean(active_series)))
    yy_act = int(gy2 - (mean_act / float(y_max)) * (gy2 - gy1))
    for xx in range(gx1, gx2, 18):
        cv2.line(panel, (xx, yy_act), (min(gx2, xx + 9), yy_act), (130, 145, 165), 1)
    cv2.putText(panel, f"mean visible ~ {mean_act}", (gx2 - 155, yy_act - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 190, 210), 1, cv2.LINE_AA)

    def plot_curve(series, col, thick=2):
        pts = []
        for idx in range(fi + 1):
            px = int(gx1 + (idx / float(max(1, total_f - 1))) * (gx2 - gx1))
            py = int(gy2 - (series[idx] / float(y_max)) * (gy2 - gy1))
            pts.append((px, py))
        if len(pts) >= 2:
            cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, col, thick, cv2.LINE_AA)
        cv2.circle(panel, pts[-1], 4, col, -1, cv2.LINE_AA)

    plot_curve(bt_series, (75, 95, 255), 2)   # ByteTrack (Red-orange)
    plot_curve(oc_series, (0, 215, 255), 2)   # OC-SORT (Cyan)
    plot_curve(oa_series, (80, 255, 140), 2)  # OA-SORT (Green)

    rx = 1600
    cv2.putText(panel, f"ByteTrack:  {bt_series[fi]:3d}", (rx, 66), cv2.FONT_HERSHEY_DUPLEX, 0.62, (75, 95, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"OC-SORT:    {oc_series[fi]:3d}", (rx, 102), cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"OA-SORT:    {oa_series[fi]:3d}", (rx, 138), cv2.FONT_HERSHEY_DUPLEX, 0.62, (80, 255, 140), 1, cv2.LINE_AA)
    return panel


def process_and_render(src_mp4, out_mp4, preview_jpg, label, th, tl, ar, rx, ry, max_f, d_max, min_hits, max_age, y_min):
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    ckpt_p = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")
    model = FCNet().to(device)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}, strict=False)
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    cap = cv2.VideoCapture(src_mp4)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames, pmaps = [], []
    while len(frames) < max_f:
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (TRAIN_W, TRAIN_H):
            fr = cv2.resize(fr, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
        frames.append(fr)
        inp = tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            pm = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
        pmaps.append(pm)
    cap.release()

    BaseKalmanTrack._id_counter = 1
    oc_logs, oc_sum = run_clean_tracker(
        OcSortFishTracker(min_hits=min_hits, max_age=max_age, d_max=d_max, lambda_ocm=0.35),
        pmaps, th, tl, ar, rx, ry, y_min=y_min,
    )
    BaseKalmanTrack._id_counter = 1
    oa_logs, oa_sum = run_clean_tracker(
        OaSortFishTracker(min_hits=min_hits, max_age=max_age, d_max=d_max, sigma_occ=28.0, lambda_ocm=0.30, mu_offset=0.20, beta_cov=2.0),
        pmaps, th, tl, ar, rx, ry, y_min=y_min,
    )
    bt_series = run_bytetrack_census(pmaps, th, tl, ar, rx, ry, y_min=y_min)
    oc_series = [e["unique_so_far"] for e in oc_logs]
    oa_series = [e["unique_so_far"] for e in oa_logs]
    active_series = [len(e["tracks"]) for e in oc_logs]

    print(f"\n[{label}] OC-SORT: {oc_sum}")
    print(f"[{label}] OA-SORT: {oa_sum}")
    print(f"[{label}] ByteTrack Census Final: {bt_series[-1]}")

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    os.makedirs(os.path.dirname(preview_jpg), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"avc1"), fps, (1920, 720))
    st_oc = {"disp_map": {}, "trails": {}, "next_id": 0}
    st_oa = {"disp_map": {}, "trails": {}, "next_id": 0}

    for fi, fr in enumerate(frames):
        pl = draw_clean_panel(fr, pmaps[fi], oc_logs[fi], st_oc, f"IOCfish5K ({label}) | FCNet + OC-SORT", (0, 215, 255), fi, len(frames))
        pr = draw_clean_panel(fr, pmaps[fi], oa_logs[fi], st_oa, f"IOCfish5K ({label}) | FCNet + OA-SORT", (0, 255, 160), fi, len(frames))
        top = np.hstack([pl, pr])
        bot = draw_census_chart(fi, len(frames), bt_series, oc_series, oa_series, active_series)
        full = np.vstack([top, bot])
        writer.write(full)
        if fi == min(120, len(frames) - 1):
            cv2.imwrite(preview_jpg, full)
    writer.release()
    return {"label": label, "frames": len(frames), "fps": fps, "ByteTrack_unique": bt_series[-1], "OC_SORT": oc_sum, "OA_SORT": oa_sum}


def main():
    os.makedirs(os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "frames"), exist_ok=True)
    r1 = process_and_render(
        src_mp4=os.path.join(PROJECT_DIR, "btp-underwater-fish-counting-tracking", "datasets", "mot_tracking_benchmark", "iocfish5k_yt_source_clip.mp4"),
        out_mp4=os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "01_IOCfish5K_5373_Points_OC_vs_OA_SORT.mp4"),
        preview_jpg=os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "frames", "ioc_5373_check.jpg"),
        label="5373.jpg / 2936.jpg | v-id18",
        th=0.20, tl=0.10, ar=0.12, rx=62.0, ry=32.0, max_f=240, d_max=48.0, min_hits=4, max_age=55, y_min=88.0,
    )
    with open(os.path.join(PROJECT_DIR, "benchmark_iocfish5k_clean_results.json"), "w") as fp:
        json.dump(r1, fp, indent=2)
    print("Saved updated IOCfish5K 5373 demo (with 30x30 Pseudo-Boxes + live census plot)!")


if __name__ == "__main__":
    main()
