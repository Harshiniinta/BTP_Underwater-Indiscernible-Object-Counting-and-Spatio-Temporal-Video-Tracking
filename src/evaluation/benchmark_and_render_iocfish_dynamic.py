#!/usr/bin/env python3
"""
benchmark_and_render_iocfish_dynamic.py
=======================================
Runs IOCfish5K-trained 200-epoch FCNet-FIDTM + LMDS + ByteTrack / OC-SORT / OA-SORT
on a dynamic, high-visibility swimming school segment from the official IOCfish5K
source YouTube video (bghZ2KHMjGI @ 05:05-05:13, v-id18).

Note: Because this continuous YouTube segment does not carry human-annotated frame-by-frame
MOT bounding boxes, this script reports ONLY genuinely measured runtime detector/tracker
statistics (no pseudo-GT or fabricated MOTA).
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
import time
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
from stage4_tracker import ByteTrackFishCounter, KalmanCentroidTrack
from cvpr_trackers import BaseKalmanTrack, OcSortFishTracker, OaSortFishTracker

TARGET_W, TARGET_H = 1280, 720

PALETTE = [
    (0, 255, 120), (0, 215, 255), (255, 190, 0), (255, 105, 180),
    (80, 255, 255), (50, 225, 50), (255, 140, 40), (180, 130, 255),
    (0, 255, 200), (255, 120, 220), (120, 255, 80), (255, 110, 90),
    (60, 180, 255), (255, 220, 80), (140, 252, 60), (238, 150, 238),
]


def get_color(tid):
    return PALETTE[int(tid) % len(PALETTE)]


def run_pass(tracker, dets_per_frame, is_bytetrack=False):
    trails = {}
    logs = []
    seen_ids = set()
    active_counts = []
    short_lived_fragments = 0
    id_lifespans = {}

    for fi, det in enumerate(dets_per_frame):
        dh = det["d_high"]
        dl = det["d_low"]
        step_info = tracker.step(dh, dl, fi)
        if is_bytetrack:
            out_tracks = [
                (int(t.track_id), float(t.x[0]), float(t.x[1]), t.state, t.time_since_update, 0.0, False)
                for t in tracker.tracks
                if t.state == "Confirmed" and t.time_since_update <= 1
            ]
            mean_sev = 0.0
        else:
            mean_sev = float(step_info.get("mean_occlusion_severity", 0.0))
            out_tracks = [
                (
                    int(t.track_id),
                    float(t.pos[0]),
                    float(t.pos[1]),
                    t.state,
                    t.time_since_update,
                    float(getattr(t, "occ_severity", 0.0)),
                    bool(getattr(t, "recovered_by_oao", False)),
                )
                for t in tracker.tracks
                if t.state == "Confirmed" and t.time_since_update <= 3
            ]

        for tid, cx, cy, st, miss, sev, rec in out_tracks:
            seen_ids.add(tid)
            id_lifespans[tid] = id_lifespans.get(tid, 0) + 1
            trails.setdefault(tid, []).append((int(cx), int(cy)))
            if len(trails[tid]) > 24:
                trails[tid] = trails[tid][-24:]

        active_counts.append(len(out_tracks))
        logs.append({
            "tracks": out_tracks,
            "mean_sev": float(mean_sev),
            "unique_so_far": len(seen_ids),
        })

    for tid, length in id_lifespans.items():
        if length < 10:
            short_lived_fragments += 1

    return {
        "logs": logs,
        "summary": {
            "total_unique_ids": len(seen_ids),
            "min_active": int(min(active_counts)) if active_counts else 0,
            "mean_active": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
            "max_active": int(max(active_counts)) if active_counts else 0,
            "short_fragments_lt10f": short_lived_fragments,
            "mean_track_len_frames": round(float(np.mean(list(id_lifespans.values()))), 1) if id_lifespans else 0.0,
        },
    }


def draw_hud(frame, title, subtitle, tid_count, det_count, unique_cnt, f_idx, total_f, sev=0.0):
    cv2.rectangle(frame, (0, 0), (TARGET_W, 56), (12, 16, 24), -1)
    cv2.line(frame, (0, 56), (TARGET_W, 56), (0, 210, 255), 2)
    cv2.putText(frame, title, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 235, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 210, 225), 1, cv2.LINE_AA)
    stats = f"Frame {f_idx:03d}/{total_f} | Active Tracked: {tid_count} (Det: {det_count}) | Unique: {unique_cnt}"
    if sev > 0:
        stats += f" | OAO Sev: {sev:.2f}"
    cv2.putText(frame, stats, (TARGET_W - 600, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 160), 1, cv2.LINE_AA)


def main():
    src_vid = os.path.join(PROJECT_DIR, "spam", "flores_clips", "m05_cont.mp4")
    ckpt_path = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")
    out_vid = os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "06_OASORT_Dynamic_School_Tracking_Demo.mp4")
    out_json = os.path.join(PROJECT_DIR, "benchmark_iocfish5k_dynamic_results.json")

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Running IOCfish5K FCNet-FIDTM on {src_vid} (frames 210..449) via {device}...")

    model = FCNet().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}, strict=False)
    model.eval()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(src_vid)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    dets_per_frame = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 210)
    for _ in range(240):
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (TARGET_W, TARGET_H):
            fr = cv2.resize(fr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        frames.append(fr)
        t = tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            pmap = torch.clamp(model(t, "test")[0, 0], min=0.0).cpu().numpy()
        lmds = lmds_extract_centroids(
            pmap, tau_high=0.80, tau_low_abs=0.50, nms_kernel=5, min_dist_px=42.0, scale_x=8.0, scale_y=8.0
        )
        dh = lmds["high"][:, :3].astype(np.float32) if len(lmds["high"]) > 0 else np.zeros((0, 3), dtype=np.float32)
        dl = lmds["low"][:, :3].astype(np.float32) if len(lmds["low"]) > 0 else np.zeros((0, 3), dtype=np.float32)
        dets_per_frame.append({"d_high": dh, "d_low": dl})
    cap.release()
    print(f"Extracted detections for {len(frames)} frames.")

    KalmanCentroidTrack._id_counter = 1
    bt = ByteTrackFishCounter(min_hits=6, max_age=8, d_max=28.0)
    res_bt = run_pass(bt, dets_per_frame, is_bytetrack=True)

    BaseKalmanTrack._id_counter = 1
    oc = OcSortFishTracker(min_hits=6, max_age=8, d_max=28.0, lambda_ocm=0.35)
    res_oc = run_pass(oc, dets_per_frame, is_bytetrack=False)

    BaseKalmanTrack._id_counter = 1
    oa = OaSortFishTracker(min_hits=6, max_age=8, d_max=28.0, sigma_occ=26.0, lambda_ocm=0.30, mu_offset=0.20, beta_cov=2.0)
    res_oa = run_pass(oa, dets_per_frame, is_bytetrack=False)

    print("ByteTrack:", res_bt["summary"])
    print("OC-SORT:  ", res_oc["summary"])
    print("OA-SORT:  ", res_oa["summary"])

    # Render OA-SORT on IOCfish5K snapper school
    writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*"avc1"), float(fps), (TARGET_W, TARGET_H))
    trails_hist = {}
    for fi, fr in enumerate(frames):
        canvas = fr.copy()
        entry = res_oa["logs"][fi]
        for tid, cx, cy, st, miss, sev, rec in entry["tracks"]:
            col = get_color(tid)
            trails_hist.setdefault(tid, []).append((int(cx), int(cy)))
            if len(trails_hist[tid]) > 22:
                trails_hist[tid] = trails_hist[tid][-22:]
            pts = trails_hist[tid]
            for j in range(1, len(pts)):
                cv2.line(canvas, pts[j - 1], pts[j], col, 2, cv2.LINE_AA)
            r = 10 if rec else 8
            cv2.circle(canvas, (int(cx), int(cy)), r, col, -1)
            cv2.circle(canvas, (int(cx), int(cy)), r + 3, (255, 255, 255) if rec else col, 1)
            lbl = f"ID:{tid}" + (" [OAO]" if rec else "")
            cv2.putText(canvas, lbl, (int(cx) + 10, int(cy) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        draw_hud(
            canvas,
            "IOCfish5K Domain (bghZ2KHMjGI @ 05:05, v-id18) + OA-SORT",
            "Detector: 200e IOCfish5K FCNet-FIDTM (No fine-tuning needed in-domain)",
            len(entry["tracks"]),
            len(dets_per_frame[fi]["d_high"]),
            entry["unique_so_far"],
            fi + 1,
            len(frames),
            sev=entry["mean_sev"],
        )
        writer.write(canvas)
        if fi == 120:
            cv2.imwrite(os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "frames", "demo6_iocfish_check_120.jpg"), canvas)
    writer.release()

    with open(out_json, "w") as fp:
        json.dump({
            "source_video": "https://www.youtube.com/watch?v=bghZ2KHMjGI (05:05-05:13, IOCfish5K v-id18)",
            "frames": len(frames),
            "ByteTrack": res_bt["summary"],
            "OC_SORT": res_oc["summary"],
            "OA_SORT": res_oa["summary"],
        }, fp, indent=2)
    print(f"Saved {out_vid} and {out_json}")


if __name__ == "__main__":
    main()
