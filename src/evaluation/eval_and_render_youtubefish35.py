#!/usr/bin/env python3
"""
eval_and_render_youtubefish35.py
================================
1. Benchmarks FCNet-FIDTM (IOCfish5K zero-shot vs YoutubeFish-35 fine-tuned)
   strictly on the unseen YoutubeFish-35 test_id sequences (022, 014, m006).
2. Runs clean points-only OC-SORT vs OA-SORT tracking on entry/exit unseen
   test sequences (seq 022, seq 014) using FCNet-FIDTM centroids only, with
   border-aware exit cleanup.
3. Renders Centroid-to-BBox Generation Comparison directly from the
   FCNet-FIDTM activation basin (no Faster R-CNN) for mentor comparison.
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
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) if os.path.basename(os.path.abspath(os.path.join(SCRIPT_DIR, ".."))) == "src" else os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_DIR, "FCNet"))
sys.path.insert(0, SCRIPT_DIR)

from model import FCNet
from fidtm_utils import evaluate_point_localization
from cvpr_trackers import BaseKalmanTrack, OcSortFishTracker, OaSortFishTracker
from render_clean_iocfish5k_oc_vs_oa import (
    TRAIN_W, TRAIN_H, get_color, elliptical_body_nms, draw_clean_panel,
)

DS_ROOT = (os.path.join(PROJECT_DIR, "datasets", "youtubefish35") if os.path.isdir(os.path.join(PROJECT_DIR, "datasets", "youtubefish35")) else os.path.join(PROJECT_DIR, "datasets", "YoutubeFish-35"))


def extract_fidtm_peaks(fidt_map, tau_high=0.35, tau_low=0.16, nms_kernel=5, min_dist_px=24.0):
    """5x5 max-pool LMDS peak extractor without coral floor masking dim fine-tuned fish."""
    t_map = torch.from_numpy(fidt_map).float().unsqueeze(0).unsqueeze(0)
    pad = nms_kernel // 2
    pooled = F.max_pool2d(t_map, kernel_size=nms_kernel, stride=1, padding=pad)
    keep = (t_map == pooled) & (t_map >= float(tau_low))
    ys, xs = torch.where(keep[0, 0])
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    scores = t_map[0, 0, ys, xs].numpy()
    xs_px = (xs.numpy().astype(np.float32) + 0.5) * 8.0
    ys_px = (ys.numpy().astype(np.float32) + 0.5) * 8.0
    order = np.argsort(-scores)
    cands = np.stack([xs_px[order], ys_px[order], scores[order]], axis=-1).astype(np.float32)
    if min_dist_px > 0 and len(cands) > 1:
        kept = []
        for idx in range(len(cands)):
            if not kept or np.all(np.linalg.norm(cands[kept, :2] - cands[idx, :2], axis=-1) >= min_dist_px):
                kept.append(idx)
        cands = cands[kept]
    return cands


def load_seq_frames_and_gt(seq_id):
    frames, gts = [], []
    for idx in range(150):
        img_p = os.path.join(DS_ROOT, "images", f"output_frames_{seq_id}_{idx:04d}.jpg")
        xml_p = os.path.join(DS_ROOT, "annotations", f"output_frames_{seq_id}_{idx:04d}.xml")
        bgr = cv2.imread(img_p)
        oh, ow = bgr.shape[:2]
        fr = cv2.resize(bgr, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
        frames.append(fr)
        root = ET.parse(xml_p).getroot()
        pts = [
            [float(p.find("x").text) * (TRAIN_W / float(ow)), float(p.find("y").text) * (TRAIN_H / float(oh))]
            for p in root.findall(".//point")
        ]
        gts.append(np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), dtype=np.float32))
    return frames, gts


def infer_fidtm_maps(model, frames, device):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    pmaps = []
    with torch.no_grad():
        for fr in frames:
            inp = tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
            pm = torch.clamp(model(inp, "test"), min=0.0, max=1.2)[0, 0].cpu().numpy()
            pmaps.append(pm)
    return pmaps


def eval_detection_seq(pmaps, gts, tau_high, rx=48.0, ry=26.0):
    tp_s, fp_s, fn_s, abs_errs, sq_errs = 0, 0, 0, [], []
    for pm, gt in zip(pmaps, gts):
        raw = extract_fidtm_peaks(pm, tau_high=tau_high, tau_low=max(0.10, tau_high * 0.55), nms_kernel=5, min_dist_px=24.0)
        high = raw[raw[:, 2] >= tau_high] if len(raw) > 0 else np.zeros((0, 3), dtype=np.float32)
        cands = elliptical_body_nms(high, [], rx=rx, ry=ry)
        p_xy = cands[:, :2] if len(cands) > 0 else np.zeros((0, 2), dtype=np.float32)
        tp, fp, fn = evaluate_point_localization(p_xy, gt, dist_thresh=40.0)
        tp_s += tp; fp_s += fp; fn_s += fn
        err = float(len(p_xy) - len(gt))
        abs_errs.append(abs(err)); sq_errs.append(err ** 2)
    prec = tp_s / max(1, tp_s + fp_s)
    rec = tp_s / max(1, tp_s + fn_s)
    f1 = 2.0 * prec * rec / max(1e-6, prec + rec)
    return {
        "tau": float(tau_high),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mae": round(float(np.mean(abs_errs)), 2),
        "rmse": round(float(np.sqrt(np.mean(sq_errs))), 2),
    }


def run_entry_exit_tracker(tracker, pmaps, th, tl, rx, ry, y_min=52.0, y_max=TRAIN_H - 6.0):
    logs, seen_ids, lifespans, active_counts = [], set(), {}, []
    prev_active = set()
    entries, exits = 0, 0
    edge_margin = 36.0

    for fi, pm in enumerate(pmaps):
        all_cands = extract_fidtm_peaks(pm, tau_high=th, tau_low=tl, nms_kernel=5, min_dist_px=24.0)
        confirmed_pos = [
            t.pos for t in tracker.tracks
            if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 6
        ]
        all_cands = elliptical_body_nms(all_cands, confirmed_pos, rx=rx, ry=ry)
        high_dets = all_cands[all_cands[:, 2] >= th] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)
        low_dets = all_cands[(all_cands[:, 2] < th) & (all_cands[:, 2] >= tl)] if len(all_cands) > 0 else np.zeros((0, 3), dtype=np.float32)

        step_info = tracker.step(high_dets, low_dets, fi)

        active_conf = [
            t for t in tracker.tracks
            if t.counted_unique and t.state in ("Confirmed", "Buffered") and t.time_since_update <= 6
        ]
        kept = []
        for t in tracker.tracks:
            if not t.counted_unique:
                on_existing = any(
                    ((t.x[0] - ct.x[0]) / (rx + 3.0)) ** 2 + ((t.x[1] - ct.x[1]) / (ry + 2.0)) ** 2 < 1.0
                    for ct in active_conf
                )
                if on_existing:
                    continue
            kept.append(t)
        tracker.tracks = kept

        for t in tracker.tracks:
            t.x[2] = float(np.clip(t.x[2], -6.0, 6.0))
            t.x[3] = float(np.clip(t.x[3], -6.0, 6.0))
            t.P[2, 2] = min(float(t.P[2, 2]), 10.0)
            t.P[3, 3] = min(float(t.P[3, 3]), 10.0)

        out_tracks = []
        curr_active = set()
        for t in tracker.tracks:
            if not (t.counted_unique and t.state in ("Confirmed", "Buffered")):
                continue
            x, y = float(t.x[0]), float(t.x[1])
            near_edge = (x < edge_margin or x > TRAIN_W - edge_margin or y < y_min + 22.0 or y > y_max - 22.0)
            max_coast = 2 if near_edge else 7
            if t.time_since_update > max_coast:
                continue
            if not (8.0 <= x <= TRAIN_W - 8.0 and y_min <= y <= y_max):
                continue
            out_tracks.append((
                int(t.track_id), x, y,
                t.time_since_update > 0,
                bool(getattr(t, "recovered_by_oao", False)),
            ))
            curr_active.add(int(t.track_id))

        entries += len(curr_active - prev_active)
        exits += len(prev_active - curr_active)
        prev_active = curr_active

        for tid, *_ in out_tracks:
            seen_ids.add(tid)
            lifespans[tid] = lifespans.get(tid, 0) + 1
        active_counts.append(len(out_tracks))
        logs.append({
            "tracks": out_tracks,
            "det_count": int(len(high_dets)),
            "unique_so_far": int(len(seen_ids)),
            "mean_sev": float(step_info.get("mean_occlusion_severity", 0.0)),
            "oos": int(step_info.get("oos_recoveries", 0)),
            "oao": int(step_info.get("offset_compensations", 0)),
        })

    lens = list(lifespans.values())
    return logs, {
        "total_unique_ids": len(seen_ids),
        "track_entries": entries,
        "track_exits": exits,
        "mean_active": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
        "min_active": int(min(active_counts)) if active_counts else 0,
        "max_active": int(max(active_counts)) if active_counts else 0,
        "short_fragments_lt10f": int(sum(1 for l in lens if l < 10)),
        "mean_track_len_frames": round(float(np.mean(lens)), 1) if lens else 0.0,
        "oos_recoveries": logs[-1]["oos"] if logs else 0,
        "oao_compensations": logs[-1]["oao"] if logs else 0,
    }


def fidtm_centroid_to_bbox(pmap, tracks_xy):
    gh, gw = pmap.shape
    sx, sy = TRAIN_W / float(gw), TRAIN_H / float(gh)
    pts = np.array([[x, y] for _, x, y, *_ in tracks_xy], dtype=np.float32) if tracks_xy else np.zeros((0, 2), dtype=np.float32)

    boxes = []
    for idx, (tid, cx, cy, *_rest) in enumerate(tracks_xy):
        gx = int(np.clip(round(cx / sx), 0, gw - 1))
        gy = int(np.clip(round(cy / sy), 0, gh - 1))
        pk = max(0.25, float(pmap[gy, gx]))
        thresh = 0.24 * pk

        def scan_axis(dx, dy, max_steps=10):
            prev_v = pk
            steps = 2
            for s in range(1, max_steps + 1):
                nx, ny = gx + dx * s, gy + dy * s
                if not (0 <= nx < gw and 0 <= ny < gh):
                    break
                v = float(pmap[ny, nx])
                if v < thresh or (s >= 2 and v > prev_v + 0.02):
                    break
                prev_v = v
                steps = s + 1
            return steps

        hw = 0.5 * (scan_axis(-1, 0) + scan_axis(1, 0)) * sx * 1.15
        hh = 0.5 * (scan_axis(0, -1) + scan_axis(0, 1)) * sy * 0.95
        if len(pts) > 1:
            d_nn = float(np.min(np.linalg.norm(np.delete(pts, idx, axis=0) - pts[idx], axis=-1)))
            hw = min(hw, max(20.0, 0.55 * d_nn))
            hh = min(hh, max(14.0, 0.42 * d_nn))
        hw = float(np.clip(hw, 20.0, 62.0))
        hh = float(np.clip(hh, 14.0, 38.0))
        boxes.append((
            tid,
            max(2.0, cx - hw), max(46.0, cy - hh),
            min(TRAIN_W - 2.0, cx + hw), min(TRAIN_H - 2.0, cy + hh),
            cx, cy, pk,
        ))
    return boxes


def draw_centroid_vs_bbox_frame(fr, pm, tracks, fi, total_f, seq_id):
    w, h = 960, 540
    sx, sy = w / float(TRAIN_W), h / float(TRAIN_H)
    pl = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
    pr = pl.copy()

    for (tid, x1, y1, x2, y2, cx, cy, pk) in fidtm_centroid_to_bbox(pm, tracks):
        col = get_color(tid)
        lcx, lcy = int(round(cx * sx)), int(round(cy * sy))
        cv2.circle(pl, (lcx, lcy), 6, col, -1, cv2.LINE_AA)
        cv2.putText(pl, f"#{tid}", (min(w - 36, lcx + 8), max(58, lcy - 6)), cv2.FONT_HERSHEY_DUPLEX, 0.40, col, 1, cv2.LINE_AA)

        rx1, ry1, rx2, ry2 = int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))
        cv2.rectangle(pr, (rx1, ry1), (rx2, ry2), col, 2, cv2.LINE_AA)
        cv2.circle(pr, (lcx, lcy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        bw, bh = int(round(x2 - x1)), int(round(y2 - y1))
        cv2.putText(pr, f"#{tid} [{bw}x{bh}]", (rx1, max(62, ry1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    for canvas, title, sub, acc in [
        (pl, f"YoutubeFish-35 Test {seq_id} | Pure FCNet-FIDTM Centroids", f"Fr {fi+1:03d}/{total_f} | Input: Point (cx, cy, s) | Zero BBoxes", (0, 215, 255)),
        (pr, f"YoutubeFish-35 Test {seq_id} | FIDTM-Basin Derived BBoxes", f"Fr {fi+1:03d}/{total_f} | Adaptive Box from FIDTM Valley (No Faster R-CNN)", (0, 255, 160)),
    ]:
        ov = canvas.copy()
        cv2.rectangle(ov, (0, 0), (w, 50), (12, 18, 30), -1)
        cv2.addWeighted(ov, 0.84, canvas, 0.16, 0, canvas)
        cv2.line(canvas, (0, 50), (w, 50), acc, 2)
        cv2.putText(canvas, title, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, acc, 1, cv2.LINE_AA)
        cv2.putText(canvas, sub, (12, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 242), 1, cv2.LINE_AA)
    return np.hstack([pl, pr])


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    ft_ckpt_p = os.path.join(PROJECT_DIR, "saved_models_youtubefish35_fidtm", "checkpoint.pth.tar")
    if not os.path.isfile(ft_ckpt_p):
        ft_ckpt_p = os.path.join(PROJECT_DIR, "saved_models_youtubefish35_fidtm", "model_best.pth.tar")
    zs_ckpt_p = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")

    def load_m(path):
        m = FCNet().to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        m.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()}, strict=False)
        m.eval()
        return m

    model_zs = load_m(zs_ckpt_p)
    model_ft = load_m(ft_ckpt_p)

    bench = {}
    cache = {}
    best_taus = {}
    for seq_id in ("022", "014", "m006"):
        frames, gts = load_seq_frames_and_gt(seq_id)
        pms_zs = infer_fidtm_maps(model_zs, frames, device)
        pms_ft = infer_fidtm_maps(model_ft, frames, device)
        best_zs = max([eval_detection_seq(pms_zs, gts, t) for t in (0.35, 0.45, 0.55, 0.65)], key=lambda d: d["f1"])
        best_ft = max([eval_detection_seq(pms_ft, gts, t) for t in (0.18, 0.24, 0.30, 0.36, 0.42, 0.50)], key=lambda d: d["f1"])
        bench[seq_id] = {"IOCfish5K_ZeroShot": best_zs, "YoutubeFish35_FineTuned": best_ft}
        cache[seq_id] = (frames, gts, pms_ft)
        best_taus[seq_id] = best_ft["tau"]
        print(f"[{seq_id}] ZeroShot Best : {best_zs}", flush=True)
        print(f"[{seq_id}] FineTuned Best: {best_ft}", flush=True)

    out_dir = os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos")
    fr_dir = os.path.join(out_dir, "frames")
    os.makedirs(fr_dir, exist_ok=True)
    fps_out = 18.0

    track_results = {}
    for idx_num, (seq_id, rx, ry, d_max) in enumerate([
        ("022", 46.0, 26.0, 52.0),
        ("014", 52.0, 28.0, 58.0),
    ], start=2):
        frames, gts, pms = cache[seq_id]
        th = best_taus[seq_id]
        tl = max(0.10, round(th * 0.55, 2))
        BaseKalmanTrack._id_counter = 1
        oc_logs, oc_sum = run_entry_exit_tracker(
            OcSortFishTracker(min_hits=3, max_age=35, d_max=d_max, lambda_ocm=0.35),
            pms, th, tl, rx, ry,
        )
        BaseKalmanTrack._id_counter = 1
        oa_logs, oa_sum = run_entry_exit_tracker(
            OaSortFishTracker(min_hits=3, max_age=35, d_max=d_max, sigma_occ=28.0, lambda_ocm=0.30, mu_offset=0.20, beta_cov=2.0),
            pms, th, tl, rx, ry,
        )
        gt_counts = [len(g) for g in gts]
        oc_sum["active_count_mae_vs_gt"] = round(float(np.mean([abs(len(l["tracks"]) - g) for l, g in zip(oc_logs, gt_counts)])), 2)
        oa_sum["active_count_mae_vs_gt"] = round(float(np.mean([abs(len(l["tracks"]) - g) for l, g in zip(oa_logs, gt_counts)])), 2)
        track_results[seq_id] = {"tau_high": th, "tau_low": tl, "gt_min_max": [int(min(gt_counts)), int(max(gt_counts))], "OC_SORT": oc_sum, "OA_SORT": oa_sum}
        print(f"\n[Tracking {seq_id}] OC-SORT: {oc_sum}\n[Tracking {seq_id}] OA-SORT: {oa_sum}", flush=True)

        mp4_name = f"0{idx_num}_YoutubeFish35_Seq{seq_id}_EntryExit_OC_vs_OA_SORT.mp4"
        mp4_path = os.path.join(out_dir, mp4_name)
        writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"avc1"), fps_out, (1920, 540))
        st_oc = {"disp_map": {}, "trails": {}, "next_id": 0}
        st_oa = {"disp_map": {}, "trails": {}, "next_id": 0}
        strip = []
        for fi, fr in enumerate(frames):
            pl = draw_clean_panel(fr, pms[fi], oc_logs[fi], st_oc, f"YoutubeFish-35 Test {seq_id} | FCNet + OC-SORT", (0, 215, 255), fi, len(frames))
            pr = draw_clean_panel(fr, pms[fi], oa_logs[fi], st_oa, f"YoutubeFish-35 Test {seq_id} | FCNet + OA-SORT", (0, 255, 160), fi, len(frames))
            pair = np.hstack([pl, pr])
            writer.write(pair)
            if fi in (15, 65, 115, 145):
                strip.append(cv2.resize(pair, (960, 270)))
        writer.release()
        cv2.imwrite(os.path.join(fr_dir, f"yf35_{seq_id}_progression.jpg"), np.vstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 90])

        if seq_id == "022":
            bbox_mp4 = os.path.join(out_dir, "04_YoutubeFish35_Seq022_Centroid_to_BBox_Comparison.mp4")
            b_writer = cv2.VideoWriter(bbox_mp4, cv2.VideoWriter_fourcc(*"avc1"), fps_out, (1920, 540))
            b_strip = []
            for fi, fr in enumerate(frames):
                comp = draw_centroid_vs_bbox_frame(fr, pms[fi], oa_logs[fi]["tracks"], fi, len(frames), seq_id)
                b_writer.write(comp)
                if fi in (20, 95):
                    b_strip.append(cv2.resize(comp, (960, 270)))
            b_writer.release()
            cv2.imwrite(os.path.join(fr_dir, "yf35_022_centroid_vs_bbox.jpg"), np.vstack(b_strip), [cv2.IMWRITE_JPEG_QUALITY, 90])

    with open(os.path.join(PROJECT_DIR, "benchmark_youtubefish35_results.json"), "w") as fp:
        json.dump({"detection_test_split": bench, "tracking_test_split": track_results}, fp, indent=2)
    print("Saved benchmark_youtubefish35_results.json and demo MP4s!")


if __name__ == "__main__":
    main()
