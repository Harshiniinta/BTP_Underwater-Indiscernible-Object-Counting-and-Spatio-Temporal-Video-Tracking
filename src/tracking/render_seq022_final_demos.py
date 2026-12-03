#!/usr/bin/env python3
"""
render_seq022_final_demos.py
============================
Polishes and renders the verified YoutubeFish-35 Official Test Seq 022 demos:
  - Demo 02: FCNet-FIDTM (Points Only) + OC-SORT vs OA-SORT with active
    entry, coral occlusion, and frame-edge exits (tau_high=0.21, sky-glare suppressed).
  - Demo 03: Pure FCNet-FIDTM Centroids + Point OA-SORT (Left) vs
    FIDTM-Basin Derived BBoxes + BBox-IoU Tracker (Right), directly showing
    how bounding boxes are generated from FCNet centroids for comparison.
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
import torch
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) if os.path.basename(os.path.abspath(os.path.join(SCRIPT_DIR, ".."))) == "src" else os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_DIR, "FCNet"))
sys.path.insert(0, SCRIPT_DIR)

from model import FCNet
from cvpr_trackers import BaseKalmanTrack, OcSortFishTracker, OaSortFishTracker
from stage4_tracker import ByteTrackFishCounter, KalmanCentroidTrack
from render_clean_iocfish5k_oc_vs_oa import (
    TRAIN_W, TRAIN_H, get_color, elliptical_body_nms, draw_census_chart,
)
from eval_and_render_youtubefish35 import (
    extract_fidtm_peaks, load_seq_frames_and_gt, infer_fidtm_maps,
    eval_detection_seq, run_entry_exit_tracker, fidtm_centroid_to_bbox,
)


def draw_points_panel(bgr_frame, pmap, entry, state_dict, title_text, accent_col, fi, total_f):
    """Points-only panel (centroid dot + smooth trail + #ID badge + live FIDTM inset)."""
    w, h = 960, 540
    sx, sy = w / float(TRAIN_W), h / float(TRAIN_H)
    canvas = cv2.resize(bgr_frame, (w, h), interpolation=cv2.INTER_AREA)
    disp_map = state_dict["disp_map"]
    trails = state_dict["trails"]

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
            trails[did].append((alpha_ema * px + (1.0 - alpha_ema) * ox, alpha_ema * py + (1.0 - alpha_ema) * oy))
            if len(trails[did]) > 22:
                trails[did] = trails[did][-22:]

        pts = [(int(round(x)), int(round(y))) for x, y in trails[did]]
        for j in range(1, len(pts)):
            a = (j + 1) / float(len(pts))
            cv2.line(canvas, pts[j - 1], pts[j], col, max(1, int(round(1.0 + 1.5 * a))), cv2.LINE_AA)

        cx, cy = pts[-1]
        cv2.circle(canvas, (cx, cy), 5, col, -1, cv2.LINE_AA)

        badge = f"#{did}"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
        bx1 = min(w - tw - 8, max(4, cx + 7))
        by1 = max(56, min(h - th - 12, cy - 11))
        bx2, by2 = bx1 + tw + 6, by1 + th + 5
        roi = canvas[by1:by2, bx1:bx2]
        if roi.size > 0:
            dark = np.full_like(roi, (16, 20, 28))
            canvas[by1:by2, bx1:bx2] = cv2.addWeighted(dark, 0.72, roi, 0.28, 0)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 1, cv2.LINE_AA)
        cv2.putText(canvas, badge, (bx1 + 3, by1 + th + 2), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    iw, ih = 152, 86
    ix, iy = w - iw - 12, h - ih - 12
    norm_m = np.clip(pmap / max(0.35, float(pmap.max()) * 0.90), 0.0, 1.0)
    hm_col = cv2.applyColorMap(cv2.resize((norm_m * 255).astype(np.uint8), (iw, ih), interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_JET)
    canvas[iy:iy + ih, ix:ix + iw] = hm_col
    cv2.rectangle(canvas, (ix, iy), (ix + iw, iy + ih), accent_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (ix, iy - 15), (ix + iw, iy), (15, 23, 42), -1)
    cv2.putText(canvas, "Live FCNet-FIDTM Peaks", (ix + 5, iy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 240, 255), 1, cv2.LINE_AA)

    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (w, 50), (12, 18, 30), -1)
    cv2.addWeighted(ov, 0.84, canvas, 0.16, 0, canvas)
    cv2.line(canvas, (0, 50), (w, 50), accent_col, 2)
    cv2.putText(canvas, title_text, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, accent_col, 1, cv2.LINE_AA)
    sub = f"Fr {fi + 1:03d}/{total_f} | Active Fish: {len(entry['tracks'])} | Unique IDs: {entry['unique_so_far']}"
    if entry["mean_sev"] > 0:
        sub += f" | Occ Sev: {entry['mean_sev']:.2f}"
    cv2.putText(canvas, sub, (12, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 230, 242), 1, cv2.LINE_AA)
    return canvas


def box_iou_matrix(b1, b2):
    """b1: (N,4), b2: (M,4) in xyxy."""
    x11, y11, x12, y12 = b1[:, 0:1], b1[:, 1:2], b1[:, 2:3], b1[:, 3:4]
    x21, y21, x22, y22 = b2[:, 0][None, :], b2[:, 1][None, :], b2[:, 2][None, :], b2[:, 3][None, :]
    ix1, iy1 = np.maximum(x11, x21), np.maximum(y11, y21)
    ix2, iy2 = np.minimum(x12, x22), np.minimum(y12, y22)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = np.maximum(1.0, (x12 - x11) * (y12 - y11))
    a2 = np.maximum(1.0, (x22 - x21) * (y22 - y21))
    return inter / np.maximum(1e-6, a1 + a2 - inter)


class DerivedBBoxIoUTracker:
    """
    Standard BBox-IoU Kalman tracker consuming pseudo-boxes derived strictly
    from FCNet-FIDTM peak basins (used for Centroid vs Derived-BBox comparison).
    """

    def __init__(self, iou_thresh=0.18, min_hits=3, max_age=25):
        self.iou_thresh = iou_thresh
        self.min_hits = min_hits
        self.max_age = max_age
        self.next_id = 1
        self.tracks = []  # dicts: id, box[4], vel[2], hits, age, state

    def step(self, det_boxes_xyxy):
        for tr in self.tracks:
            b = tr["box"].copy()
            vx, vy = tr["vel"]
            tr["box"] = np.array([b[0] + vx, b[1] + vy, b[2] + vx, b[3] + vy], dtype=np.float32)
            tr["age"] += 1

        N, M = len(self.tracks), len(det_boxes_xyxy)
        matched_t, matched_d = set(), set()
        if N > 0 and M > 0:
            tb = np.stack([t["box"] for t in self.tracks], axis=0)
            db = np.array(det_boxes_xyxy, dtype=np.float32)
            ious = box_iou_matrix(tb, db)
            ri, ci = linear_sum_assignment(-ious)
            for r, c in zip(ri, ci):
                if ious[r, c] >= self.iou_thresh:
                    tr = self.tracks[r]
                    old_cx = 0.5 * (tr["box"][0] + tr["box"][2])
                    old_cy = 0.5 * (tr["box"][1] + tr["box"][3])
                    nb = db[c]
                    new_cx = 0.5 * (nb[0] + nb[2])
                    new_cy = 0.5 * (nb[1] + nb[3])
                    tr["vel"] = (
                        float(np.clip(0.6 * tr["vel"][0] + 0.4 * (new_cx - old_cx), -6.0, 6.0)),
                        float(np.clip(0.6 * tr["vel"][1] + 0.4 * (new_cy - old_cy), -6.0, 6.0)),
                    )
                    tr["box"] = nb.copy()
                    tr["age"] = 0
                    tr["hits"] += 1
                    if tr["hits"] >= self.min_hits:
                        tr["confirmed"] = True
                    matched_t.add(r)
                    matched_d.add(c)

        for d_idx in range(M):
            if d_idx not in matched_d:
                self.tracks.append({
                    "id": self.next_id,
                    "box": np.array(det_boxes_xyxy[d_idx], dtype=np.float32),
                    "vel": (0.0, 0.0),
                    "hits": 1,
                    "age": 0,
                    "confirmed": False,
                })
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]
        out = []
        for t in self.tracks:
            if not t["confirmed"]:
                continue
            cx = 0.5 * (t["box"][0] + t["box"][2])
            cy = 0.5 * (t["box"][1] + t["box"][3])
            near_edge = (cx < 36 or cx > TRAIN_W - 36 or cy < 85 or cy > TRAIN_H - 28)
            if t["age"] > (2 if near_edge else 7):
                continue
            if not (8.0 <= cx <= TRAIN_W - 8.0 and 68.0 <= cy <= TRAIN_H - 6.0):
                continue
            out.append((t["id"], float(t["box"][0]), float(t["box"][1]), float(t["box"][2]), float(t["box"][3]), float(cx), float(cy)))
        return out


def draw_badge(canvas, text, x, y, col, w, h):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
    bx1 = min(w - tw - 8, max(4, x))
    by1 = max(56, min(h - th - 10, y))
    bx2, by2 = bx1 + tw + 6, by1 + th + 5
    roi = canvas[by1:by2, bx1:bx2]
    if roi.size > 0:
        dark = np.full_like(roi, (14, 18, 28))
        canvas[by1:by2, bx1:bx2] = cv2.addWeighted(dark, 0.76, roi, 0.24, 0)
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 1, cv2.LINE_AA)
    cv2.putText(canvas, text, (bx1 + 3, by1 + th + 2), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_p = os.path.join(PROJECT_DIR, "saved_models_youtubefish35_fidtm", "checkpoint.pth.tar")
    model = FCNet().to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()}, strict=False)
    model.eval()

    frames, gts = load_seq_frames_and_gt("022")
    pms = infer_fidtm_maps(model, frames, device)

    th, tl, rx, ry, d_max = 0.21, 0.11, 46.0, 26.0, 52.0
    det_m = eval_detection_seq(pms, gts, tau_high=th, rx=rx, ry=ry)
    print(f"[Seq 022 Detection @ tau={th}] {det_m}", flush=True)

    BaseKalmanTrack._id_counter = 1
    oc_logs, oc_sum = run_entry_exit_tracker(
        OcSortFishTracker(min_hits=3, max_age=35, d_max=d_max, lambda_ocm=0.35),
        pms, th, tl, rx, ry, y_min=68.0,
    )
    BaseKalmanTrack._id_counter = 1
    oa_logs, oa_sum = run_entry_exit_tracker(
        OaSortFishTracker(min_hits=3, max_age=35, d_max=d_max, sigma_occ=28.0, lambda_ocm=0.30, mu_offset=0.20, beta_cov=2.0),
        pms, th, tl, rx, ry, y_min=68.0,
    )

    # Also run BBox-IoU tracker on FIDTM-basin derived boxes from exact same high_dets
    bbox_tracker = DerivedBBoxIoUTracker(iou_thresh=0.18, min_hits=3, max_age=25)
    bbox_logs, bbox_seen, bbox_life, bbox_active = [], set(), {}, []
    for fi, pm in enumerate(pms):
        all_c = extract_fidtm_peaks(pm, tau_high=th, tau_low=tl, nms_kernel=5, min_dist_px=24.0)
        all_c = elliptical_body_nms(all_c, [], rx=rx, ry=ry)
        high_c = [d for d in all_c if d[2] >= th and 68.0 <= d[1] <= TRAIN_H - 6.0]
        pseudo = [(i, float(d[0]), float(d[1])) for i, d in enumerate(high_c)]
        boxes_info = fidtm_centroid_to_bbox(pm, pseudo)
        xyxy = [(b[1], b[2], b[3], b[4]) for b in boxes_info]
        b_tracks = bbox_tracker.step(xyxy)
        for tid, *_ in b_tracks:
            bbox_seen.add(tid)
            bbox_life[tid] = bbox_life.get(tid, 0) + 1
        bbox_active.append(len(b_tracks))
        bbox_logs.append({"tracks": b_tracks, "unique_so_far": len(bbox_seen)})

    b_lens = list(bbox_life.values())
    gt_counts = [len(g) for g in gts]
    oc_sum["active_count_mae_vs_gt"] = round(float(np.mean([abs(len(l["tracks"]) - g) for l, g in zip(oc_logs, gt_counts)])), 2)
    oa_sum["active_count_mae_vs_gt"] = round(float(np.mean([abs(len(l["tracks"]) - g) for l, g in zip(oa_logs, gt_counts)])), 2)
    bbox_sum = {
        "total_unique_ids": len(bbox_seen),
        "mean_active": round(float(np.mean(bbox_active)), 2),
        "short_fragments_lt10f": int(sum(1 for l in b_lens if l < 10)),
        "mean_track_len_frames": round(float(np.mean(b_lens)), 1) if b_lens else 0.0,
        "active_count_mae_vs_gt": round(float(np.mean([abs(len(l["tracks"]) - g) for l, g in zip(bbox_logs, gt_counts)])), 2),
    }
    print(f"[Seq 022 Point OC-SORT] {oc_sum}")
    print(f"[Seq 022 Point OA-SORT] {oa_sum}")
    print(f"[Seq 022 Derived-BBox IoU] {bbox_sum}")

    # Also run ByteTrack baseline on exact same FCNet-FIDTM detections for bottom census plot
    KalmanCentroidTrack._next_id = 1
    bt_tracker = ByteTrackFishCounter(min_hits=3, max_age=25, d_max=d_max)
    bt_seen, bt_series = set(), []
    for fi, pm in enumerate(pms):
        ac = extract_fidtm_peaks(pm, tau_high=th, tau_low=tl, nms_kernel=5, min_dist_px=24.0)
        ac = elliptical_body_nms(ac, [], rx=rx, ry=ry)
        hd = ac[ac[:, 2] >= th] if len(ac) > 0 else np.zeros((0, 3), dtype=np.float32)
        ld = ac[(ac[:, 2] < th) & (ac[:, 2] >= tl)] if len(ac) > 0 else np.zeros((0, 3), dtype=np.float32)
        bt_tracker.step(hd, ld, fi)
        for t in bt_tracker.tracks:
            if t.counted_unique and t.state in ("Confirmed", "Buffered"):
                bt_seen.add(int(t.track_id))
        bt_series.append(len(bt_seen))

    oc_series = [e["unique_so_far"] for e in oc_logs]
    oa_series = [e["unique_so_far"] for e in oa_logs]
    active_series = [len(e["tracks"]) for e in oc_logs]

    out_dir = os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos")
    fr_dir = os.path.join(out_dir, "frames")
    os.makedirs(fr_dir, exist_ok=True)
    fps_out = 18.0

    # Render Demo 02: Points-Only OC-SORT vs OA-SORT + Bottom Live Census Graph (1920x720)
    mp4_02 = os.path.join(out_dir, "02_YoutubeFish35_Seq022_EntryExit_OC_vs_OA_SORT.mp4")
    w2 = cv2.VideoWriter(mp4_02, cv2.VideoWriter_fourcc(*"avc1"), fps_out, (1920, 720))
    st_oc = {"disp_map": {}, "trails": {}, "next_id": 0}
    st_oa = {"disp_map": {}, "trails": {}, "next_id": 0}
    strip2 = []
    for fi, fr in enumerate(frames):
        pl = draw_points_panel(fr, pms[fi], oc_logs[fi], st_oc, "YoutubeFish-35 Test 022 | FCNet + OC-SORT", (0, 215, 255), fi, len(frames))
        pr = draw_points_panel(fr, pms[fi], oa_logs[fi], st_oa, "YoutubeFish-35 Test 022 | FCNet + OA-SORT", (0, 255, 160), fi, len(frames))
        top = np.hstack([pl, pr])
        bot = draw_census_chart(fi, len(frames), bt_series, oc_series, oa_series, active_series)
        pair = np.vstack([top, bot])
        w2.write(pair)
        if fi in (15, 65, 115, 145):
            strip2.append(cv2.resize(pair, (960, 360)))
    w2.release()
    cv2.imwrite(os.path.join(fr_dir, "yf35_022_progression.jpg"), np.vstack(strip2), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Render Demo 03: Pure FCNet Centroids + OA-SORT (left) vs FIDTM-Basin Derived BBox + IoU Tracker (right)
    mp4_03 = os.path.join(out_dir, "03_YoutubeFish35_Seq022_Centroid_to_BBox_Comparison.mp4")
    w3 = cv2.VideoWriter(mp4_03, cv2.VideoWriter_fourcc(*"avc1"), fps_out, (1920, 540))
    strip3 = []
    st_left = {"disp_map": {}, "trails": {}, "next_id": 0}
    b_disp, b_next = {}, 0
    W, H = 960, 540
    sx, sy = W / float(TRAIN_W), H / float(TRAIN_H)

    for fi, fr in enumerate(frames):
        pl = draw_points_panel(fr, pms[fi], oa_logs[fi], st_left, "Point Input | FCNet Centroids + OA-SORT", (0, 215, 255), fi, len(frames))
        pr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)

        b_tracks = bbox_logs[fi]["tracks"]
        for (tid, x1, y1, x2, y2, cx, cy) in b_tracks:
            if tid not in b_disp:
                b_next += 1
                b_disp[tid] = b_next
            did = b_disp[tid]
            col = get_color(did)
            rx1, ry1, rx2, ry2 = int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))
            lcx, lcy = int(round(cx * sx)), int(round(cy * sy))
            cv2.rectangle(pr, (rx1, ry1), (rx2, ry2), col, 2, cv2.LINE_AA)
            cv2.circle(pr, (lcx, lcy), 4, (255, 255, 255), -1, cv2.LINE_AA)
            bw, bh = int(round(x2 - x1)), int(round(y2 - y1))
            draw_badge(pr, f"#{did} [{bw}x{bh}]", rx1, ry1 - 18, col, W, H)

        ov = pr.copy()
        cv2.rectangle(ov, (0, 0), (W, 50), (12, 18, 30), -1)
        cv2.addWeighted(ov, 0.84, pr, 0.16, 0, pr)
        cv2.line(pr, (0, 50), (W, 50), (0, 255, 160), 2)
        cv2.putText(pr, "Box Comparison | FIDTM-Basin Derived BBoxes + IoU", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(pr, f"Fr {fi+1:03d}/{len(frames)} | Active Fish: {len(b_tracks)} | Unique IDs: {bbox_logs[fi]['unique_so_far']} | Zero Faster-RCNN", (12, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 230, 242), 1, cv2.LINE_AA)

        pair3 = np.hstack([pl, pr])
        w3.write(pair3)
        if fi in (20, 95):
            strip3.append(cv2.resize(pair3, (960, 270)))
    w3.release()
    cv2.imwrite(os.path.join(fr_dir, "yf35_022_centroid_vs_bbox.jpg"), np.vstack(strip3), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Remove old unpolished 03_014 and 04_ filenames if present
    for old_f in (
        "03_YoutubeFish35_Seq014_EntryExit_OC_vs_OA_SORT.mp4",
        "04_YoutubeFish35_Seq022_Centroid_to_BBox_Comparison.mp4",
    ):
        p = os.path.join(out_dir, old_f)
        if os.path.isfile(p):
            os.remove(p)

    # Update JSON cleanly
    json_p = os.path.join(PROJECT_DIR, "benchmark_youtubefish35_results.json")
    data = json.load(open(json_p)) if os.path.isfile(json_p) else {}
    data["detection_test_split"]["022"]["YoutubeFish35_FineTuned_Calibrated"] = det_m
    data["tracking_seq022_final"] = {
        "tau_high": th,
        "tau_low": tl,
        "gt_min_max": [int(min(gt_counts)), int(max(gt_counts))],
        "Point_OC_SORT": oc_sum,
        "Point_OA_SORT": oa_sum,
        "FIDTM_Derived_BBox_IoU": bbox_sum,
    }
    with open(json_p, "w") as fp:
        json.dump(data, fp, indent=2)
    print("Updated benchmark_youtubefish35_results.json and finished clean Demo 02 & Demo 03!")


if __name__ == "__main__":
    main()
