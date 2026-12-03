#!/usr/bin/env python3
"""
build_demo_dashboard_and_plots.py
=================================
Generates:
  1. 100-epoch training convergence & comparative bar charts (PNG)
  2. Interactive HTML Demo Showcase (`index.html`) in
     `/Users/harshiniinta/Desktop/last_meet/OC_vs_OA_SORT_100Epoch_Demo/`
     letting Harshini play both 1080p proof videos side-by-side with speed
     controls (1x, 0.5x, 0.25x), live metrics, and speaking notes.
"""

import os
import json
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = "/Users/harshiniinta/Desktop/BTP"
HIST_JSON = os.path.join(PROJECT_DIR, "saved_models_youtubefish35_fidtm_100e", "train_100e_history.json")
DEMO_DIR = "/Users/harshiniinta/Desktop/last_meet/OC_vs_OA_SORT_100Epoch_Demo"
BENCH_JSON = os.path.join(DEMO_DIR, "benchmark_100epoch_oc_vs_oa_results.json")


def plot_100e_and_benchmark(hist, bench):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: 100-Epoch Training Loss & Validation F1
    ax1 = axes[0]
    ep_loss = [(h["epoch"], h["train_loss"]) for h in hist if h.get("train_loss") is not None]
    ep_f1 = [(h["epoch"], h["f1"] * 100.0) for h in hist if h.get("f1") is not None]

    lns1 = ax1.plot([x[0] for x in ep_loss], [x[1] for x in ep_loss], color="#175EAF", lw=2.2, label="Train Loss")
    ax1.set_xlabel("Epoch (NVIDIA A100-80GB)", fontweight="bold")
    ax1.set_ylabel("Weighted FIDTM Loss", color="#175EAF", fontweight="bold")
    ax1.grid(True, alpha=0.25)

    ax1b = ax1.twinx()
    lns2 = ax1b.plot([x[0] for x in ep_f1], [x[1] for x in ep_f1], color="#059669", lw=2.2, marker="o", ms=3.5, label="Val Loc F1 (%)")
    ax1b.set_ylabel("Validation Localization F1 (%)", color="#059669", fontweight="bold")
    ax1.set_title("1. 100-Epoch FCNet-FIDTM Convergence", fontweight="bold", color="#0C3263", pad=10)
    lns = lns1 + lns2
    ax1.legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.5)

    # Panel 2: Case 1 (OC-SORT Wins - Coral Total Occlusion)
    s_oc = bench["selected_oc_winner_seq"]
    d_oc = bench["sequences"][s_oc]
    ax2 = axes[1]
    metrics_k = ["HOTA", "IDF1", "MOTA", "Precision"]
    x = np.arange(len(metrics_k))
    w = 0.26
    ax2.bar(x - w, [d_oc["ByteTrack"][m] for m in metrics_k], width=w, color="#DC2626", alpha=0.82, label="ByteTrack")
    ax2.bar(x, [d_oc["OC-SORT"][m] for m in metrics_k], width=w, color="#175EAF", label="OC-SORT (Winner)")
    ax2.bar(x + w, [d_oc["OA-SORT"][m] for m in metrics_k], width=w, color="#059669", alpha=0.82, label="OA-SORT")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_k, fontweight="bold")
    ax2.set_ylabel("Score (%)", fontweight="bold")
    ax2.set_title(f"2. Case 1 (Seq {s_oc}): OC-SORT Wins Coral Occlusion", fontweight="bold", color="#175EAF", pad=10)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    # Panel 3: Case 2 (OA-SORT Wins - Dense Schooling Partial Overlap)
    s_oa = bench["selected_oa_winner_seq"]
    d_oa = bench["sequences"][s_oa]
    ax3 = axes[2]
    metrics_k2 = ["HOTA", "IDF1", "MOTA", "Recall"]
    x2 = np.arange(len(metrics_k2))
    ax3.bar(x2 - w, [d_oa["ByteTrack"][m] for m in metrics_k2], width=w, color="#DC2626", alpha=0.82, label="ByteTrack")
    ax3.bar(x2, [d_oa["OC-SORT"][m] for m in metrics_k2], width=w, color="#175EAF", alpha=0.82, label="OC-SORT")
    ax3.bar(x2 + w, [d_oa["OA-SORT"][m] for m in metrics_k2], width=w, color="#059669", label="OA-SORT (Winner)")
    ax3.set_xticks(x2)
    ax3.set_xticklabels(metrics_k2, fontweight="bold")
    ax3.set_ylabel("Score (%)", fontweight="bold")
    ax3.set_title(f"3. Case 2 (Seq {s_oa}): OA-SORT Wins Dense Schooling", fontweight="bold", color="#059669", pad=10)
    ax3.grid(True, axis="y", alpha=0.25)
    ax3.legend(fontsize=8.5)

    plt.tight_layout()
    out_png = os.path.join(DEMO_DIR, "100epoch_oc_vs_oa_comparative_proof.png")
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved summary chart: {out_png}")


def build_html(bench):
    s1 = bench["selected_oc_winner_seq"]
    s2 = bench["selected_oa_winner_seq"]
    d1 = bench["sequences"][s1]
    d2 = bench["sequences"][s2]

    mp4_1 = os.path.basename(sorted(glob.glob(os.path.join(DEMO_DIR, "01_Case1_*.mp4")))[0])
    mp4_2 = os.path.basename(sorted(glob.glob(os.path.join(DEMO_DIR, "02_Case2_*.mp4")))[0])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>100-Epoch FCNet-FIDTM: When OC-SORT Wins vs. When OA-SORT Wins | IIT Goa BTP</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --blue: #175EAF; --navy: #0C3263; --green: #10b981; --amber: #f59e0b; --red: #ef4444;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: #f8fafc; padding: 24px; line-height: 1.5; }}
    .hdr {{ background: linear-gradient(135deg, var(--navy), var(--blue)); padding: 22px 28px; border-radius: 12px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
    .hdr h1 {{ font-size: 22px; font-weight: 700; }}
    .hdr p {{ font-size: 13.5px; color: #dbeafe; margin-top: 4px; }}
    .pill {{ background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.3); padding: 6px 14px; border-radius: 20px; font-size: 12.5px; font-weight: 600; }}
    .tabs {{ display: flex; gap: 10px; margin-bottom: 18px; flex-wrap: wrap; }}
    .tbtn {{ background: var(--card); border: 1px solid var(--border); color: #cbd5e1; padding: 11px 18px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 600; }}
    .tbtn.active {{ background: var(--blue); border-color: #60a5fa; color: #fff; }}
    .panel {{ display: none; }}
    .panel.active {{ display: grid; grid-template-columns: 1.9fr 1.1fr; gap: 20px; }}
    @media (max-width: 1100px) {{ .panel.active {{ grid-template-columns: 1fr; }} }}
    .vcard, .icard {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
    .vcard {{ padding: 0; overflow: hidden; }}
    video {{ width: 100%; display: block; background: #000; }}
    .vbar {{ padding: 12px 16px; background: #141e30; display: flex; justify-content: space-between; align-items: center; font-size: 13px; }}
    .sbtn {{ background: #1e293b; border: 1px solid #475569; color: #e2e8f0; padding: 4px 10px; border-radius: 5px; cursor: pointer; font-size: 12px; margin-left: 4px; }}
    .sbtn:hover {{ background: var(--blue); }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
    th, td {{ padding: 8px 9px; text-align: left; border-bottom: 1px solid #2d3d56; }}
    th {{ color: #94a3b8; font-size: 11.5px; text-transform: uppercase; }}
    .win-oc {{ color: #fbbf24; font-weight: 700; }}
    .win-oa {{ color: #34d399; font-weight: 700; }}
    .note {{ background: rgba(23,94,175,0.16); border-left: 4px solid #60a5fa; padding: 12px 14px; border-radius: 0 8px 8px 0; font-size: 13px; margin-top: 12px; color: #e2e8f0; }}
    img.chart {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; padding: 6px; }}
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>When OC-SORT Wins vs. When OA-SORT Wins — 100-Epoch Empirical Demo</h1>
      <p>100-Epoch FCNet-FIDTM Trained on IIT Goa DGX-1 (NVIDIA A100-80GB) • Identical Detections Fed to Both Trackers</p>
    </div>
    <div class="pill">Harshini Inta • IIT Goa BTP</div>
  </div>

  <div class="tabs">
    <button class="tbtn active" onclick="openTab('case1', this)">Case 1: OC-SORT Wins (Coral Total Occlusion — Seq {s1})</button>
    <button class="tbtn" onclick="openTab('case2', this)">Case 2: OA-SORT Wins (Dense Schooling Overlap — Seq {s2})</button>
    <button class="tbtn" onclick="openTab('charts', this)">100-Epoch Training &amp; Summary Proof Charts</button>
  </div>

  <div id="case1" class="panel active">
    <div class="vcard">
      <video id="v1" controls autoplay loop muted>
        <source src="{mp4_1}" type="video/mp4">
      </video>
      <div class="vbar">
        <span><strong>Unseen Test Seq {s1}:</strong> {d1['description']} (150 frames)</span>
        <div>
          Playback Speed:
          <button class="sbtn" onclick="document.getElementById('v1').playbackRate=1.0">1.0x</button>
          <button class="sbtn" onclick="document.getElementById('v1').playbackRate=0.5">0.5x</button>
          <button class="sbtn" onclick="document.getElementById('v1').playbackRate=0.25">0.25x</button>
        </div>
      </div>
    </div>
    <div class="icard">
      <h3>Why <span class="win-oc">OC-SORT (CVPR 2023)</span> Wins Here</h3>
      <div class="note">
        <strong>Failure Mode: Total Disappearance Behind Coral + Rock Shadow Clutter.</strong><br>
        Fish vanish 100% behind coral structures and hover/turn sharply. <strong>OC-SORT</strong> anchors recovery at the coral entry point (<strong>OCR</strong>), rewinds time across the gap (<strong>ORU</strong>), and rejects faint Stage-2 coral shadow clutter—whereas OA-SORT's low-score recovery picks up rock texture false positives.
      </div>
      <table>
        <tr><th>Metric</th><th>ByteTrack</th><th>OC-SORT</th><th>OA-SORT</th></tr>
        <tr><td><strong>HOTA ↑</strong></td><td>{d1['ByteTrack']['HOTA']}%</td><td class="win-oc">{d1['OC-SORT']['HOTA']}%</td><td>{d1['OA-SORT']['HOTA']}%</td></tr>
        <tr><td><strong>IDF1 ↑</strong></td><td>{d1['ByteTrack']['IDF1']}%</td><td class="win-oc">{d1['OC-SORT']['IDF1']}%</td><td>{d1['OA-SORT']['IDF1']}%</td></tr>
        <tr><td><strong>MOTA ↑</strong></td><td>{d1['ByteTrack']['MOTA']}%</td><td class="win-oc">{d1['OC-SORT']['MOTA']}%</td><td>{d1['OA-SORT']['MOTA']}%</td></tr>
        <tr><td><strong>Precision ↑</strong></td><td>{d1['ByteTrack']['Precision']}%</td><td class="win-oc">{d1['OC-SORT']['Precision']}%</td><td>{d1['OA-SORT']['Precision']}%</td></tr>
        <tr><td><strong>Unique Census (GT={d1['OC-SORT']['N_gt']})</strong></td><td>{d1['ByteTrack']['N_pred']}</td><td class="win-oc">{d1['OC-SORT']['N_pred']} (Err {d1['OC-SORT']['CensusError']})</td><td>{d1['OA-SORT']['N_pred']} (Err {d1['OA-SORT']['CensusError']})</td></tr>
      </table>
    </div>
  </div>

  <div id="case2" class="panel">
    <div class="vcard">
      <video id="v2" controls loop muted>
        <source src="{mp4_2}" type="video/mp4">
      </video>
      <div class="vbar">
        <span><strong>Unseen Test Seq {s2}:</strong> {d2['description']} (150 frames)</span>
        <div>
          Playback Speed:
          <button class="sbtn" onclick="document.getElementById('v2').playbackRate=1.0">1.0x</button>
          <button class="sbtn" onclick="document.getElementById('v2').playbackRate=0.5">0.5x</button>
          <button class="sbtn" onclick="document.getElementById('v2').playbackRate=0.25">0.25x</button>
        </div>
      </div>
    </div>
    <div class="icard">
      <h3>Why <span class="win-oa">OA-SORT (CVPR 2026)</span> Wins Here</h3>
      <div class="note">
        <strong>Failure Mode: Continuous Partial Overlap in Parallel-Swimming Schools.</strong><br>
        Dozens of fish swim side-by-side at the same angle (&Delta;&theta; &approx; 0, so OCM cannot separate neighbours) while partially covering each other. <strong>OA-SORT</strong> models Gaussian overlap severity (<strong>OAM</strong>), corrects shifted centroids (<strong>OAO</strong>), adapts measurement noise (<strong>R_dyn + BAM</strong>), and rescues dimmed overlapped peaks!
      </div>
      <table>
        <tr><th>Metric</th><th>ByteTrack</th><th>OC-SORT</th><th>OA-SORT</th></tr>
        <tr><td><strong>HOTA ↑</strong></td><td>{d2['ByteTrack']['HOTA']}%</td><td>{d2['OC-SORT']['HOTA']}%</td><td class="win-oa">{d2['OA-SORT']['HOTA']}%</td></tr>
        <tr><td><strong>IDF1 ↑</strong></td><td>{d2['ByteTrack']['IDF1']}%</td><td>{d2['OC-SORT']['IDF1']}%</td><td class="win-oa">{d2['OA-SORT']['IDF1']}%</td></tr>
        <tr><td><strong>MOTA ↑</strong></td><td>{d2['ByteTrack']['MOTA']}%</td><td>{d2['OC-SORT']['MOTA']}%</td><td class="win-oa">{d2['OA-SORT']['MOTA']}%</td></tr>
        <tr><td><strong>Recall ↑</strong></td><td>{d2['ByteTrack']['Recall']}%</td><td>{d2['OC-SORT']['Recall']}%</td><td class="win-oa">{d2['OA-SORT']['Recall']}%</td></tr>
        <tr><td><strong>Track Lifespan ↑</strong></td><td>{d2['ByteTrack']['MeanTrackLen']} f</td><td>{d2['OC-SORT']['MeanTrackLen']} f</td><td class="win-oa">{d2['OA-SORT']['MeanTrackLen']} f</td></tr>
      </table>
    </div>
  </div>

  <div id="charts" class="panel" style="grid-template-columns: 1fr;">
    <div class="icard">
      <h3 style="margin-bottom: 12px;">100-Epoch FCNet-FIDTM Training Curve &amp; Dual-Scenario Quantitative Proof</h3>
      <img class="chart" src="100epoch_oc_vs_oa_comparative_proof.png" alt="100 Epoch Proof Charts">
    </div>
  </div>

  <script>
    function openTab(id, btn) {{
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tbtn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
      if (id === 'case2') document.getElementById('v2').play();
    }}
  </script>
</body>
</html>
"""
    out_html = os.path.join(DEMO_DIR, "index.html")
    with open(out_html, "w") as fp:
        fp.write(html)
    print(f"Saved interactive HTML dashboard: {out_html}")


if __name__ == "__main__":
    with open(HIST_JSON) as f1:
        hist = json.load(f1)
    with open(BENCH_JSON) as f2:
        bench = json.load(f2)
    plot_100e_and_benchmark(hist, bench)
    build_html(bench)
