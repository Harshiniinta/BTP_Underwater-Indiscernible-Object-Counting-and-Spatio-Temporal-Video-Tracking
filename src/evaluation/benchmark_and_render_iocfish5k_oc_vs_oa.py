#!/usr/bin/env python3
"""
benchmark_and_render_iocfish5k_oc_vs_oa.py
==========================================
Runs 200-epoch IOCfish5K-trained FCNet-FIDTM + LMDS + ByteTrack / OC-SORT / OA-SORT
on the dynamic swimming yellow-snapper segment of the official IOCfish5K source video
(https://www.youtube.com/watch?v=bghZ2KHMjGI @ 05:05-05:13, v-id18).

Renders a synchronized side-by-side (1920x540 @ 30 FPS) comparison:
  Left:  OC-SORT (CVPR 2023)
  Right: OA-SORT (CVPR)
Only reports genuinely observed runtime detections & track-stability statistics.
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
import subprocess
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


def ensure_iocfish5k_clip(clip_path, start_sec=305.0, num_frames=240):
    os.makedirs(os.path.dirname(clip_path), exist_ok=True)
    if os.path.exists(clip_path) and os.path.getsize(clip_path) > 500_000:
        return clip_path

    yt_url = "https://www.youtube.com/watch?v=bghZ2KHMjGI"
    print(f"Fetching IOCfish5K v-id18 source stream ({yt_url} @ {start_sec}s)...", flush=True)
    stream_url = subprocess.check_output(
        ["/opt/anaconda3/bin/yt-dlp", "-f", "136/bestvideo[ext=mp4][height<=720][protocol=https]/18", "-g", yt_url],
        text=True,
    ).strip().splitlines()[0]

    cap = cv2.VideoCapture(stream_url)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, float(start_sec) * 1000.0)
    writer = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"avc1"), float(fps), (TARGET_W, TARGET_H))
    for _ in range(num_frames):
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (TARGET_W, TARGET_H):
            fr = cv2.resize(fr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        writer.write(fr)
    writer.release()
    cap.release()
    return clip_path


def run_pass(tracker, dets_per_frame, is_bytetrack=False):
    logs = []
    seen_ids = set()
    active_counts = []
    id_lifespans = {}

    for fi, det in enumerate(dets_per_frame):
        step_info = tracker.step(det["d_high"], det["d_low"], fi)
        if is_bytetrack:
            out_tracks = [
                (int(t.track_id), float(t.x[0]), float(t.x[1]), t.time_since_update > 0, False)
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
                    t.time_since_update > 0,
                    bool(getattr(t, "recovered_by_oao", False)),
                )
                for t in tracker.tracks
                if t.state == "Confirmed" and t.time_since_update <= 3
            ]

        for tid, _, _, _, _ in out_tracks:
            seen_ids.add(tid)
            id_lifespans[tid] = id_lifespans.get(tid, 0) + 1

        active_counts.append(len(out_tracks))
        logs.append({
            "tracks": out_tracks,
            "mean_sev": mean_sev,
            "unique_so_far": len(seen_ids),
        })

    short_frag = sum(1 for ln in id_lifespans.values() if ln < 10)
    return {
        "logs": logs,
        "summary": {
            "total_unique_ids": len(seen_ids),
            "min_active": int(min(active_counts)) if active_counts else 0,
            "mean_active": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
            "max_active": int(max(active_counts)) if active_counts else 0,
            "short_fragments_lt10f": int(short_frag),
            "mean_track_len_frames": round(float(np.mean(list(id_lifespans.values()))), 1) if id_lifespans else 0.0,
        },
    }


def draw_half(fr, entry, trails_hist, det_cnt, title, border_col, fi, total_f):
    w, h = 960, 540
    sx, sy = w / TARGET_W, h / TARGET_H
    pan = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)

    for tid, cx, cy, predicted, rec in entry["tracks"]:
        col = get_color(tid)
        px, py = int(cx * sx), int(cy * sy)
        trails_hist.setdefault(tid, []).append((px, py))
        if len(trails_hist[tid]) > 20:
            trails_hist[tid] = trails_hist[tid][-20:]
        pts = trails_hist[tid]
        for j in range(1, len(pts)):
            cv2.line(pan, pts[j - 1], pts[j], col, 2, cv2.LINE_AA)
        r = 7 if rec else 6
        cv2.circle(pan, (px, py), r, col, -1)
        cv2.circle(pan, (px, py), r + 3, (255, 255, 255) if (predicted or rec) else col, 1)
        cv2.putText(pan, f"ID:{tid}", (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    cv2.rectangle(pan, (0, 0), (w, 46), (10, 14, 22), -1)
    cv2.line(pan, (0, 46), (w, 46), border_col, 2)
    cv2.putText(pan, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, border_col, 1, cv2.LINE_AA)
    sub = f"Fr {fi+1:03d}/{total_f} | Active: {len(entry['tracks'])} (Det: {det_cnt}) | Unique: {entry['unique_so_far']}"
    if entry["mean_sev"] > 0:
        sub += f" | Occ Sev: {entry['mean_sev']:.2f}"
    cv2.putText(pan, sub, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 225, 235), 1, cv2.LINE_AA)
    return pan


def process_clip(clip_path, start_sec, num_frames, out_mp4, check_jpg, tag, model, tf, device):
    ensure_iocfish5k_clip(clip_path, start_sec=start_sec, num_frames=num_frames)
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    dets_per_frame = []
    while True:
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
            pmap, tau_high=0.84, tau_low_abs=0.55, nms_kernel=5, min_dist_px=44.0, scale_x=8.0, scale_y=8.0
        )
        dh = lmds["high"][:, :3].astype(np.float32) if len(lmds["high"]) > 0 else np.zeros((0, 3), dtype=np.float32)
        dl = lmds["low"][:, :3].astype(np.float32) if len(lmds["low"]) > 0 else np.zeros((0, 3), dtype=np.float32)
        dets_per_frame.append({"d_high": dh, "d_low": dl})
    cap.release()

    KalmanCentroidTrack._id_counter = 1
    res_bt = run_pass(ByteTrackFishCounter(min_hits=7, max_age=8, d_max=28.0), dets_per_frame, is_bytetrack=True)

    BaseKalmanTrack._id_counter = 1
    res_oc = run_pass(OcSortFishTracker(min_hits=7, max_age=8, d_max=28.0, lambda_ocm=0.35), dets_per_frame, is_bytetrack=False)

    BaseKalmanTrack._id_counter = 1
    res_oa = run_pass(OaSortFishTracker(min_hits=7, max_age=8, d_max=28.0, sigma_occ=26.0, lambda_ocm=0.30, mu_offset=0.20, beta_cov=2.0), dets_per_frame, is_bytetrack=False)

    print(f"[{tag}] ByteTrack:", res_bt["summary"])
    print(f"[{tag}] OC-SORT:  ", res_oc["summary"])
    print(f"[{tag}] OA-SORT:  ", res_oa["summary"])

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    os.makedirs(os.path.dirname(check_jpg), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"avc1"), float(fps), (1920, 540))
    tr_oc, tr_oa = {}, {}
    for fi, fr in enumerate(frames):
        det_cnt = len(dets_per_frame[fi]["d_high"])
        p_l = draw_half(fr, res_oc["logs"][fi], tr_oc, det_cnt, f"IOCfish5K ({tag}) + OC-SORT (CVPR23)", (0, 215, 255), fi, len(frames))
        p_r = draw_half(fr, res_oa["logs"][fi], tr_oa, det_cnt, f"IOCfish5K ({tag}) + OA-SORT (CVPR)", (0, 255, 190), fi, len(frames))
        pair = np.hstack([p_l, p_r])
        writer.write(pair)
        if fi == 120:
            cv2.imwrite(check_jpg, pair)
    writer.release()

    return {
        "source_video": f"https://www.youtube.com/watch?v=bghZ2KHMjGI ({tag})",
        "frames": len(frames),
        "ByteTrack": res_bt["summary"],
        "OC_SORT": res_oc["summary"],
        "OA_SORT": res_oa["summary"],
    }


def main():
    ckpt_path = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = FCNet().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}, strict=False)
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    res1 = process_clip(
        os.path.join(PROJECT_DIR, "spam", "flores_clips", "iocfish5k_v18_0505.mp4"),
        start_sec=305.0,
        num_frames=240,
        out_mp4=os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "01_IOCfish5K_OC_vs_OA_SORT_Demo.mp4"),
        check_jpg=os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos", "frames", "iocfish5k_oc_vs_oa_check.jpg"),
        tag="v-id18 @ 05:05",
        model=model,
        tf=tf,
        device=device,
    )
    with open(os.path.join(PROJECT_DIR, "benchmark_iocfish5k_oc_vs_oa_results.json"), "w") as fp:
        json.dump(res1, fp, indent=2)
    print("Saved pure FCNet centroid IOCfish5K demo cleanly!")


if __name__ == "__main__":
    main()
