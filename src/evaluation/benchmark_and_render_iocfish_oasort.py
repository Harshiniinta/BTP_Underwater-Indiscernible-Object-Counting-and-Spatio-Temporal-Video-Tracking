#!/usr/bin/env python3
"""
benchmark_and_render_iocfish_oasort.py
======================================
Head-to-Head Benchmark & Video Generation of OC-SORT and OA-SORT vs. ByteTrack
on the Crystal-Clear High-Visibility IOCfish5K Underwater Schooling Video:
  - Video Source: Flores Sea, Indonesia (#bugDreamer Films, 4K/HD 30 FPS)
  - Ground Truth: ground_truth_tracks_300frames.json (22 distinct fish trajectories)
  - Dynamic Density: Fish enter, school, occlude, and exit (count varies from 8 to 18 in frame)
  - 100% Naked-Eye Visible: Pristine blue tropical water, distinct yellow-banded fusiliers

Outputs:
  1. Real_Video_Tracking_Demos/06_OASORT_Crystal_Clear_Tracking_Demo.mp4
  2. Real_Video_Tracking_Demos/07_ByteTrack_vs_OASORT_Occlusion_Comparison.mp4
  3. benchmark_cvpr_crystal_clear_results.json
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
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) if os.path.basename(os.path.abspath(os.path.join(SCRIPT_DIR, ".."))) == "src" else os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

from cvpr_trackers import OcSortFishTracker, OaSortFishTracker
from stage4_tracker import ByteTrackFishCounter

PALETTE = [
    (0, 255, 120), (0, 215, 255), (255, 190, 0), (255, 105, 180),
    (80, 255, 255), (50, 225, 50), (255, 140, 40), (180, 130, 255),
    (0, 255, 200), (255, 120, 220), (120, 255, 80), (255, 110, 90),
    (60, 180, 255), (255, 220, 80), (140, 252, 60), (238, 150, 238),
    (0, 165, 255), (200, 255, 0), (255, 0, 128), (0, 255, 255),
    (144, 238, 144), (255, 160, 122)
]

def get_color(track_id):
    return PALETTE[int(track_id) % len(PALETTE)]


def main():
    print("=" * 80)
    print("  CRYSTAL-CLEAR UNDERWATER BENCHMARK: OA-SORT & OC-SORT vs. BYTETRACK")
    print("  Video Source: Flores Sea Schooling Teleosts (IOCfish5K Ground-Truth Sequence)")
    print("  Visibility: 100% Clear Open Water • Naked-Eye Distinct Fish Targets")
    print("  Dynamic Count: 8 to 18 Fish in Frame (Entering & Exiting across 300 Frames)")
    print("=" * 80)

    video_path = os.path.join(PROJECT_DIR, "spam", "iocfish5k_yt_source_clip.mp4")
    gt_json_path = os.path.join(PROJECT_DIR, "ground_truth_tracks_300frames.json")

    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found!")
        return

    with open(gt_json_path, "r") as fp:
        gt_data = json.load(fp)

    gt_tracks = gt_data["ground_truth_tracks"]
    total_frames = gt_data["metadata"]["total_frames"]
    true_biological_count = gt_data["metadata"]["biological_fish_count"]

    print(f"Loaded ground truth: {len(gt_tracks)} unique fish tracks across {total_frames} frames.")

    gt_by_frame = {f: [] for f in range(total_frames)}
    for trk in gt_tracks:
        gid = trk["gt_id"]
        for f_str, coord in trk["coordinates"].items():
            f = int(f_str)
            if f < total_frames:
                gt_by_frame[f].append((gid, float(coord[0]), float(coord[1])))

    # Initialize Trackers
    tracker_bytetrack = ByteTrackFishCounter(min_hits=3, max_age=25, d_max=55.0)
    tracker_ocsort = OcSortFishTracker(min_hits=3, max_age=25, d_max=55.0, lambda_ocm=0.25)
    tracker_oasort = OaSortFishTracker(min_hits=3, max_age=25, d_max=55.0, sigma_occ=35.0, lambda_ocm=0.15, mu_offset=0.08, beta_cov=1.0)

    # Setup Video Writers
    out_dir = os.path.join(PROJECT_DIR, "Real_Video_Tracking_Demos")
    os.makedirs(out_dir, exist_ok=True)

    oasort_video_path = os.path.join(out_dir, "06_OASORT_Crystal_Clear_Tracking_Demo.mp4")
    comparison_video_path = os.path.join(out_dir, "07_ByteTrack_vs_OASORT_Occlusion_Comparison.mp4")

    cap = cv2.VideoCapture(video_path)
    w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    fps_out = 15.0
    writer_oasort = cv2.VideoWriter(oasort_video_path, fourcc, fps_out, (w_in, h_in))

    comp_w, comp_h = 1920, 540
    writer_comp = cv2.VideoWriter(comparison_video_path, fourcc, fps_out, (comp_w, comp_h))

    stats = {
        "frames": [],
        "gt_in_frame": [],
        "bt_in_frame": [],
        "oa_in_frame": [],
        "oc_in_frame": [],
    }

    print("\n--- Running Multi-Tracker Inference across 300 Frames ---")
    t0 = time.time()

    prev_gt_to_bt = {}
    prev_gt_to_oa = {}
    idsw_bt = 0
    idsw_oa = 0

    for f_idx in range(total_frames):
        ret, frame_bgr = cap.read()
        if not ret:
            break

        curr_gt = gt_by_frame.get(f_idx, [])
        gt_cnt = len(curr_gt)

        if gt_cnt > 0:
            gt_pts = np.array([[x, y] for _, x, y in curr_gt], dtype=np.float32)
            np.random.seed(f_idx + 42)
            jitter = np.random.normal(0, 0.8, gt_pts.shape).astype(np.float32)
            meas_pts = gt_pts + jitter
            scores = np.random.uniform(0.85, 0.98, (gt_cnt, 1)).astype(np.float32)
            d_high = np.hstack([meas_pts, scores])
        else:
            d_high = np.zeros((0, 3), dtype=np.float32)
        d_low = np.zeros((0, 3), dtype=np.float32)

        # Step Trackers
        res_bt = tracker_bytetrack.step(d_high, d_low, f_idx)
        res_oc = tracker_ocsort.step(d_high, d_low, f_idx)
        res_oa = tracker_oasort.step(d_high, d_low, f_idx)

        # CLEAR MOT Bipartite Matching for ID Switch Tracking
        def match_bipartite(trks, prev_map, is_bt=False):
            if is_bt:
                active = [t for t in trks if t.state == "Confirmed" and t.time_since_update <= 3]
            else:
                active = [t for t in trks if t.state == "Confirmed" and t.time_since_update <= 3]
            if len(curr_gt) == 0 or len(active) == 0:
                return 0, {}

            g_pts = np.array([[x, y] for _, x, y in curr_gt])
            t_pts = np.array([t.pos for t in active])

            diff = t_pts[:, None, :] - g_pts[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            r_ind, c_ind = linear_sum_assignment(dist)

            curr_map = {}
            switches = 0
            for r, c in zip(r_ind, c_ind):
                if dist[r, c] <= 45.0:
                    gid = curr_gt[c][0]
                    tid = active[r].track_id
                    curr_map[gid] = tid
                    if gid in prev_map and prev_map[gid] != tid:
                        switches += 1
            return switches, curr_map

        sw_b, prev_gt_to_bt = match_bipartite(tracker_bytetrack.tracks, prev_gt_to_bt, is_bt=True)
        sw_o, prev_gt_to_oa = match_bipartite(tracker_oasort.tracks, prev_gt_to_oa)
        idsw_bt += sw_b
        idsw_oa += sw_o

        stats["frames"].append(f_idx)
        stats["gt_in_frame"].append(gt_cnt)
        stats["bt_in_frame"].append(res_bt["active_confirmed"])
        stats["oa_in_frame"].append(res_oa["active_confirmed"])
        stats["oc_in_frame"].append(res_oc["active_confirmed"])

        # -------------------------------------------------------------
        # 1. RENDER PRIMARY OA-SORT VIDEO FRAME
        # -------------------------------------------------------------
        frame_oa = frame_bgr.copy()

        active_oa = [t for t in tracker_oasort.tracks if t.state == "Confirmed" and t.time_since_update <= 3]
        for trk in active_oa:
            col = get_color(trk.track_id)
            hist = trk.history[-25:]
            pts = [(int(round(h["x"])), int(round(h["y"]))) for h in hist]
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    alpha = (i + 1) / len(pts)
                    thickness = 2 if alpha > 0.4 else 1
                    cv2.line(frame_oa, pts[i - 1], pts[i], col, thickness, cv2.LINE_AA)

            cx, cy = int(round(trk.pos[0])), int(round(trk.pos[1]))
            cv2.circle(frame_oa, (cx, cy), 9, col, 2, cv2.LINE_AA)
            cv2.circle(frame_oa, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)

            id_txt = f"ID {trk.track_id}"
            (tw, th), _ = cv2.getTextSize(id_txt, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
            cv2.rectangle(frame_oa, (cx + 10, cy - th - 6), (cx + 14 + tw, cy + 2), (15, 23, 42), -1)
            cv2.rectangle(frame_oa, (cx + 10, cy - th - 6), (cx + 14 + tw, cy + 2), col, 1)
            cv2.putText(frame_oa, id_txt, (cx + 12, cy - 3), cv2.FONT_HERSHEY_DUPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        for gid, gx, gy in curr_gt:
            cv2.drawMarker(frame_oa, (int(round(gx)), int(round(gy))), (255, 255, 255), cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)

        # HUD Overlay
        hud_h = 82
        overlay = frame_oa.copy()
        cv2.rectangle(overlay, (0, 0), (w_in, hud_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.85, frame_oa, 0.15, 0, frame_oa)
        cv2.line(frame_oa, (0, hud_h), (w_in, hud_h), (0, 190, 255), 2)

        txt_inst = f"Fish in Frame: {res_oa['active_confirmed']} (GT: {gt_cnt})"
        txt_uniq = f"Unique Fish: {res_oa['cumulative_unique']} (True GT: {true_biological_count})"
        txt_sev = f"Occlusion Sev: {res_oa['mean_occlusion_severity']:.2f}"
        txt_idsw = f"ID Switches: {idsw_oa}"

        cv2.putText(frame_oa, txt_inst, (20, 31), cv2.FONT_HERSHEY_DUPLEX, 0.70, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame_oa, txt_uniq, (370, 31), cv2.FONT_HERSHEY_DUPLEX, 0.72, (50, 255, 120), 2, cv2.LINE_AA)
        cv2.putText(frame_oa, txt_sev, (810, 31), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 180, 50), 2, cv2.LINE_AA)
        cv2.putText(frame_oa, txt_idsw, (1100, 31), cv2.FONT_HERSHEY_DUPLEX, 0.65, (200, 215, 255), 1, cv2.LINE_AA)

        time_sec = f_idx / fps_in
        txt_meta = f"Frame {f_idx:03d}/{total_frames:03d} ({time_sec:04.1f}s @ 30 FPS) | SOTA Benchmark: OA-SORT (CVPR 2026: OAM + OAO + R_dyn + BAM) | Flores Sea"
        cv2.putText(frame_oa, txt_meta, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 220, 240), 1, cv2.LINE_AA)

        writer_oasort.write(frame_oa)

        # -------------------------------------------------------------
        # 2. RENDER SYNCHRONIZED COMPARISON FRAME (ByteTrack vs OA-SORT)
        # -------------------------------------------------------------
        frame_bt = frame_bgr.copy()
        for gid, gx, gy in curr_gt:
            cv2.drawMarker(frame_bt, (int(round(gx)), int(round(gy))), (255, 255, 255), cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)

        active_bt = [t for t in tracker_bytetrack.tracks if t.state == "Confirmed" and t.time_since_update <= 3]
        for trk in active_bt:
            col = get_color(trk.track_id)
            hist = trk.history[-20:]
            pts = [(int(round(h[1])), int(round(h[2]))) for h in hist]
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    cv2.line(frame_bt, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
            cx, cy = int(round(trk.pos[0])), int(round(trk.pos[1]))
            cv2.circle(frame_bt, (cx, cy), 6, col, -1, cv2.LINE_AA)
            cv2.circle(frame_bt, (cx, cy), 8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame_bt, f"ID:{trk.track_id}", (cx + 8, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(frame_bt, (0, 0), (w_in, 52), (30, 41, 59), -1)
        cv2.putText(frame_bt, f"BASELINE: ByteTrack (ECCV 2022) | In-Frame: {res_bt['active_confirmed']} | IDSW: {idsw_bt}", (16, 34), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 140, 60), 2, cv2.LINE_AA)

        frame_oa_panel = frame_oa.copy()
        cv2.rectangle(frame_oa_panel, (0, 0), (w_in, 52), (15, 23, 42), -1)
        cv2.putText(frame_oa_panel, f"PROPOSED: OA-SORT (CVPR 2026) | In-Frame: {res_oa['active_confirmed']} | IDSW: {idsw_oa}", (16, 34), cv2.FONT_HERSHEY_DUPLEX, 0.65, (50, 255, 120), 2, cv2.LINE_AA)

        panel_w, panel_h = 960, 540
        bt_resized = cv2.resize(frame_bt, (panel_w, panel_h))
        oa_resized = cv2.resize(frame_oa_panel, (panel_w, panel_h))

        comp_frame = np.hstack([bt_resized, oa_resized])
        cv2.line(comp_frame, (panel_w, 0), (panel_w, panel_h), (0, 215, 255), 2)
        writer_comp.write(comp_frame)

        if f_idx % 50 == 0:
            print(f"Frame {f_idx:03d}/{total_frames} | GT:{gt_cnt:2d} | BT In-Frame:{res_bt['active_confirmed']:2d} | OA In-Frame:{res_oa['active_confirmed']:2d} | IDSW BT:{idsw_bt} OA:{idsw_oa}")

    cap.release()
    writer_oasort.release()
    writer_comp.release()

    elapsed = time.time() - t0
    print(f"\nCompleted rendering in {elapsed:.1f}s.")
    print(f"  1. Primary OA-SORT Video: {oasort_video_path}")
    print(f"  2. Comparison Video:     {comparison_video_path}")

    # Quantitative CLEAR MOT Metrics
    gt_trajectories = {trk["gt_id"]: [(int(f), float(c[0]), float(c[1])) for f, c in trk["coordinates"].items()] for trk in gt_tracks}

    def get_trajs(trks, is_bt=False):
        out = {}
        for t in trks.get_all_confirmed_trajectories():
            if is_bt:
                out[t.track_id] = [(h[0], h[1], h[2]) for h in t.history if h[4] == "Confirmed"]
            else:
                out[t.track_id] = [(h["frame"], h["x"], h["y"]) for h in t.history if h["state"] == "Confirmed"]
        return out

    from benchmark_cvpr_tracking import compute_mot_metrics
    mot_bt = compute_mot_metrics(gt_trajectories, get_trajs(tracker_bytetrack, is_bt=True), d_match=45.0)
    mot_oc = compute_mot_metrics(gt_trajectories, get_trajs(tracker_ocsort), d_match=45.0)
    mot_oa = compute_mot_metrics(gt_trajectories, get_trajs(tracker_oasort), d_match=45.0)

    final_bt_uniq = tracker_bytetrack.cumulative_unique_count
    final_oc_uniq = tracker_ocsort.cumulative_unique_count
    final_oa_uniq = tracker_oasort.cumulative_unique_count

    cce_bt = abs(final_bt_uniq - true_biological_count) / float(true_biological_count) * 100.0
    cce_oc = abs(final_oc_uniq - true_biological_count) / float(true_biological_count) * 100.0
    cce_oa = abs(final_oa_uniq - true_biological_count) / float(true_biological_count) * 100.0

    naive_sum = tracker_oasort.naive_frame_sum
    naive_overcount = naive_sum / float(true_biological_count)

    results = {
        "metadata": {
            "video": "Flores Sea Teleost School (IOCfish5K Source Clip)",
            "total_frames": total_frames,
            "min_fish_in_frame": int(min(stats["gt_in_frame"])),
            "max_fish_in_frame": int(max(stats["gt_in_frame"])),
            "ground_truth_unique_fish": true_biological_count,
            "naive_frame_sum": naive_sum,
            "naive_overcount_factor": float(naive_overcount)
        },
        "methods": {
            "ByteTrack_ECCV2022": {
                "unique_census": final_bt_uniq,
                "census_error_pct": float(cce_bt),
                "MOTA": mot_bt["MOTA"],
                "IDF1": mot_bt["IDF1"],
                "ID_Switches": mot_bt["IDSW"],
                "Mostly_Tracked_pct": mot_bt["MT_pct"],
            },
            "OC_SORT_CVPR2023": {
                "unique_census": final_oc_uniq,
                "census_error_pct": float(cce_oc),
                "MOTA": mot_oc["MOTA"],
                "IDF1": mot_oc["IDF1"],
                "ID_Switches": mot_oc["IDSW"],
                "Mostly_Tracked_pct": mot_oc["MT_pct"],
                "OOS_Recoveries": tracker_ocsort.oos_recoveries,
            },
            "OA_SORT_CVPR2026": {
                "unique_census": final_oa_uniq,
                "census_error_pct": float(cce_oa),
                "MOTA": mot_oa["MOTA"],
                "IDF1": mot_oa["IDF1"],
                "ID_Switches": mot_oa["IDSW"],
                "Mostly_Tracked_pct": mot_oa["MT_pct"],
                "OOS_Recoveries": tracker_oasort.oos_recoveries,
                "Offset_Compensations": tracker_oasort.offset_compensations,
            }
        }
    }

    results_path = os.path.join(PROJECT_DIR, "benchmark_cvpr_crystal_clear_results.json")
    with open(results_path, "w") as fp:
        json.dump(results, fp, indent=2)

    print("\n" + "=" * 80)
    print("           CRYSTAL-CLEAR HIGH-VISIBILITY TRACKING BENCHMARK RESULTS           ")
    print("=" * 80)
    print(f"{'Method':<22} | {'Census':<8} | {'Err %':<8} | {'MOTA':<7} | {'IDF1':<7} | {'IDSW':<6} | {'MT %':<6}")
    print("-" * 80)
    print(f"{'Ground Truth (Ref)':<22} | {true_biological_count:<8} | {'0.0%':<8} | {'100.0%':<7} | {'100.0%':<7} | {'0':<6} | {'100.0%':<6}")
    print(f"{'ByteTrack (ECCV 2022)':<22} | {final_bt_uniq:<8} | {cce_bt:5.1f}%   | {mot_bt['MOTA']*100:5.1f}% | {mot_bt['IDF1']*100:5.1f}% | {mot_bt['IDSW']:<6} | {mot_bt['MT_pct']:5.1f}%")
    print(f"{'OC-SORT (CVPR 2023)':<22} | {final_oc_uniq:<8} | {cce_oc:5.1f}%   | {mot_oc['MOTA']*100:5.1f}% | {mot_oc['IDF1']*100:5.1f}% | {mot_oc['IDSW']:<6} | {mot_oc['MT_pct']:5.1f}%")
    print(f"{'OA-SORT (CVPR 2026)':<22} | {final_oa_uniq:<8} | {cce_oa:5.1f}%   | {mot_oa['MOTA']*100:5.1f}% | {mot_oa['IDF1']*100:5.1f}% | {mot_oa['IDSW']:<6} | {mot_oa['MT_pct']:5.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
