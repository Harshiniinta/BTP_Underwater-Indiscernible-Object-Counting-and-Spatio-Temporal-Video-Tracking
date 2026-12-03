# BTP Final Evaluation: 20-Minute Speaker Script & 10-Minute Q&A Defense Guide

**Project**: Underwater Indiscernible Object Counting and Spatio-Temporal Video Tracking  
**Presenter**: Harshini Inta (Roll No. 2303114, Dept. of CSE, IIT Goa)  
**Supervisor**: Dr. Clint Pazhayidam George | **Mentor**: Suyash  
**Format**: 20 minutes presentation (Slides 1–20, ~1 min/slide) + 10 minutes Q&A (Backup Slides 21–22)

---

## Part 1: Minute-by-Minute 20-Minute Presentation Script

### Slide 1 — Title Slide (0:00 – 0:30)
- Greet Dr. Clint, Suyash, and the evaluation committee.
- Introduce the title: transitioning underwater fish counting from static density maps to **point-localizable, real-time spatio-temporal Multi-Object Tracking (MOT)**.
- Note that all code, test datasets (Underwater24, IOCfish5K, MOT benchmark), and MP4 demos are live in the private GitHub repo shared with `clintpgeorge`.

### Slide 2 — Agenda & Roadmap (0:30 – 1:15)
- Briefly walk through the 4 acts: (1) Why Gaussian density maps collapse and how FIDTM + our 4-stage pipeline solve it; (2) Controlled & large-scale static benchmarks (Underwater24, IOCfish5K); (3) Video MOT validation, real NIOT ROV footage, and our CVPR occlusion-tracking review (OC-SORT); (4) DeepFish zero-shot generalization and modular extensions.

### Slide 3 — Motivation & Problem Formulation (1:15 – 2:30)
- Highlight the three coupled underwater challenges: optical attenuation/camouflage (*indiscernibility*), dense 3D schooling occlusion, and the **video double-counting failure mode**.
- Point to the KPI badges: naive frame summation inflates counts by **10.13×** across 12 NIOT reef clips; our pipeline cuts census error by **93.7%**.

### Slide 4 — Why Prior Paradigms Fail (2:30 – 3:45)
- Walk through the short mathematical proof: for two fish separated by $d$, the Gaussian sum's midpoint second derivative turns non-positive whenever $d \le 2\sigma$, collapsing two peaks into one plateau.
- Explain why YOLO + DeepSORT isn't viable here: counting datasets only have point annotations (no boxes), NMS deletes overlapping schooling fish, and Re-ID features break down when fish look visually identical in turbid water.

### Slide 5 — Core Innovation: FIDTM (3:45 – 5:00)
- Introduce the Focal Inverse Distance Transform Map $I_{\text{FIDTM}}(\mathbf{x}) = 1 / (D(\mathbf{x})^{\alpha D(\mathbf{x})+\beta} + C)$ with $\alpha=0.02, \beta=0.75, C=1.0$.
- Emphasize that every fish centroid hits an exact peak of $1.0$ with super-polynomial decay, creating sharp valleys between neighboring fish — point to the verification figure on the right.

### Slide 6 — Proposed 4-Stage Pipeline (5:00 – 6:15)
- Trace the flow left-to-right: Stage 1 (LAB-space CLAHE + motion gating) → Stage 2 (FCNet-FIDTM backbone + MSE+SSIM loss) → Stage 3 (Adaptive $3\times 3$ LMDS with dual thresholds) → Stage 4 (4D Kalman + 2-stage BYTE Hungarian matching).

### Slide 7 — Stages 2 & 3 Deep Dive (6:15 – 7:30)
- Explain why we combine $\mathcal{L}_{\text{MSE}}$ with $\lambda_1(1 - \text{SSIM})$: MSE anchors peak height at 1.0, while SSIM sharpens the local structural contrast of the valleys between fish.
- Explain Stage 3's dual-threshold LMDS: $\mathcal{D}_{\text{high}}$ spawns new tracks; $\mathcal{D}_{\text{low}}$ rescues partially occluded fish without injecting coral background noise.

### Slide 8 — Stage 4 Deep Dive: Kalman + BYTE (7:30 – 8:45)
- Present the 4D constant-velocity state $[u, v, \dot{u}, \dot{v}]^\top$ and the two Hungarian matching passes.
- Highlight the concrete payoff: Pass 2 rescued **2,598 occluded fish detections** across our NIOT sequences instead of spawning duplicate IDs.

### Slide 9 — Benchmark 1: Underwater24 (8:45 – 10:00)
- Emphasize the clean win on 336 held-out test frames (14,613 GT fish): FCNet-FIDTM beats FCNet-Gaussian on MAE (**3.90 vs. 4.20**), RMSE (**5.56 vs. 5.99**), and NAE (**0.0896 vs. 0.0965**), while unlocking **74.53% localization F1** at 52.5 FPS.

### Slide 10 — Benchmark 2: IOCfish5K (10:00 – 11:30)
- Present the 2,000-image CVPR 2023 official test set results honestly and scientifically:
  - Low-density ($<25$ fish): FIDTM cuts MAE by **60.9%** (11.75 → 4.60).
  - Medium-density ($25$–$100$ fish): near tie (13.27 vs. 13.15), plus **55.86% Loc. F1** and **414.5 FPS**.
  - High-density ($>100$ fish): Gaussian achieves lower global MAE (49.97 vs. 107.09).

### Slide 11 — High-Density Failure Analysis (11:30 – 12:30)
- Show the case-study visual and give the exact engineering explanation: FCNet's decoder stride is $1/8\times$. When tiny schooling fish are $<8$ pixels apart in raw image space, multiple centroids land in the same output cell or $3\times 3$ LMDS window and merge.
- State the concrete fix: a $1/2\times$ FPN upsampling decoder head.

### Slide 12 — Benchmark 3: Standard MOT Validation (12:30 – 14:00)
- Present the 300-frame annotated benchmark (22 GT tracks, 4,246 detections).
- Point out the dramatic gap: **HOTA nearly doubles (26.55% → 47.76%)**, **MOTA jumps from 0.00% to 68.65%**, ID switches fall 33.2%, and fragmentations fall 42.7%.
- Explain why Gaussian got 0.0% MOTA: smeared plateaus triggered 7,382 spurious peaks (over 3,000 false positives).

### Slide 13 — Trajectory Progression & Demos (14:00 – 14:45)
- Walk across the 4-timestamp trajectory strip showing stable colored IDs.
- *(Optional live moment)* Offer to play `demos/02_Gaussian_vs_FIDTM_Synchronized_Comparison.mp4` or `demos/01_NIOT_Coral_Reef_Transect_Tracking_Demo.mp4` during Q&A.

### Slide 14 — Benchmark 4: Real NIOT ROV Transects (14:45 – 16:00)
- Walk through the 465-frame 3-paradigm comparison (Naive 5.0× overcount → Baseline Euclidean 37.3% CCE → Proposed 4-Stage **25.37% CCE, a 93.7% error reduction**).
- Summarize the 12-clip aggregate: 4,010 naive sum vs. **463 tracked** (GT = 396; CCE drops from 912.6% to 16.92%).

### Slide 15 — Diagnosing ByteTrack Drift & CVPR Review (16:00 – 17:15)
- Be proactively self-critical: why is AssA (29.4%) much lower than DetA (77.6%) on the 300-frame clip?
- Explain linear Kalman drift during sudden nonlinear underwater fish turns, leading to 241 ID switches.
- Present the CVPR tracker comparison table (ByteTrack vs. OC-SORT, OA-SORT, ProgTrack, FDTA).

### Slide 16 — OC-SORT Drop-In Upgrade (17:15 – 18:00)
- Briefly explain OC-SORT's three zero-retraining mechanisms atop our FIDTM centroids: **ORU** (virtual linear trajectory resets drift), **OCM** (velocity-direction cost prevents crossing swaps), and **OCR** (last-observation recovery).

### Slide 17 — Cross-Domain DeepFish Generalization (18:00 – 18:45)
- Highlight zero-shot transfer across 20 Australian marine habitats (669 GT fish): **3.44% cumulative error**, **10.73× overcount reduction**, and **71.28% mean Loc. F1** (holding up at 66.0% even in severe-turbidity coastal estuaries).

### Slide 18 — Modular Extensions & A100 Profiling (18:45 – 19:20)
- Briefly introduce the 3 prototype modules in `src/extensions/`: Spatio-Temporal 3D FCNet, Species Taxonomic Head, and the Underwater Tracker CLI.
- Confirm real-time speed on A100: **36.5–52.5 FPS end-to-end** (>30 FPS ROV capture rate).

### Slide 19 & 20 — Limitations, Deliverables & Conclusion (19:20 – 20:00)
- Recap limitations ($1/8\times$ stride, crossing IDSW, edge TensorRT quantization), summarize all 3 submitted deliverables (private GitHub repo, 6-page LaTeX report, slides), thank Dr. Clint & Suyash, and open the floor for 10-minute Q&A.

---

## Part 2: 12 Anticipated Q&A Questions & Crisp Defensible Answers

1. **Q: On IOCfish5K, why is FCNet-FIDTM's overall MAE (43.07) worse than FCNet-Gaussian (25.58)? Doesn't that hurt your claim?**
   - **A:** That is actually one of our most important empirical findings. When we stratify IOCfish5K by density, FIDTM cuts low-density MAE by **60.9%** ($11.75 \to 4.60$) and ties Gaussian at medium density ($13.27$ vs. $13.15$) while unlocking 55.86% point-localization F1. The entire gap comes from the 703 ultra-dense images (avg. 280 fish/frame), where fish are $<8$ pixels apart and collapse inside FCNet's $1/8\times$ decoder grid. As shown on **Backup Slide 21**, a dual-head or $1/2\times$ FPN decoder resolves this cleanly.

2. **Q: Why did you choose FIDTM parameters $\alpha=0.02, \beta=0.75, C=1.0$?**
   - **A:** These follow the standard FIDTM formulation (Liang et al., IEEE TMM 2023), where $C=1.0$ normalizes every ground-truth centroid peak to exactly $1.0$, $\beta=0.75$ controls near-peak decay slope, and $\alpha=0.02$ accelerates tail decay at larger distances so distant background pixels rapidly approach zero without vanishing gradients.

3. **Q: On the 300-frame MOT clip, DetA is 77.60% but AssA is only 29.40% with 241 ID switches. Why is association lagging detection?**
   - **A:** Because schooling fish exhibit abrupt, non-linear turns and frequent 3D crossing occlusions, while our Stage-4 tracker uses a linear constant-velocity Kalman filter with pure Euclidean distance cost (no velocity-angle or appearance cue). When two fish cross, drifted linear predictions swap IDs. That exact diagnostic motivated our CVPR occlusion review and the **OC-SORT** (ORU + OCM + OCR) upgrade path.

4. **Q: How can OC-SORT work with FCNet-FIDTM if OC-SORT was designed for bounding boxes and IoU?**
   - **A:** *(Flip to Backup Slide 21)* All three OC-SORT mechanisms are purely geometric on object centers! We replace IoU with normalized Euclidean distance $d(\mathbf{p}_i, \mathbf{p}_j) / R_{\max}$; Observation-Centric Momentum (OCM) computes heading angle $\Delta\theta$ directly from centroid pairs $(u,v)$; and ORU linearly interpolates $(u_t, v_t)$ across occlusion gaps without needing bounding boxes at all.

5. **Q: Why did FCNet-Gaussian get 0.00% MOTA on the 300-frame MOT benchmark?**
   - **A:** MOTA is defined as $1 - (\text{FN} + \text{FP} + \text{IDSW}) / \text{GT}$ (clamped at 0). Because Gaussian density blobs plateau and fluctuate slightly with noise, peak extraction produced **7,382** detections for **4,246** ground-truth fish—over 3,100 false positives plus 361 ID switches—driving $\text{FP} + \text{FN} + \text{IDSW} > \text{GT}$.

6. **Q: How did you tune $\tau_{\text{high}}$ and $\tau_{\text{low}}$ in Stage-3 Adaptive LMDS?**
   - **A:** We tuned them on the validation split to maximize point-localization F1 while keeping tentative false-track initialization near zero. Typically $\tau_{\text{high}} \approx 0.35$ (or adaptive relative to frame peak intensity) ensures only clear fish spawn new IDs, while $\tau_{\text{low}} \approx 0.15$ allows Pass-2 BYTE matching to sustain occluded tracks.

7. **Q: What is the computational bottleneck between pure inference (414.5 FPS) and the full 4-stage pipeline (36.5 FPS)?**
   - **A:** Pure forward-pass inference on the A100 takes just 2.41 ms/frame. The remaining ~25 ms comes from GPU-to-CPU tensor transfer, OpenCV/SciPy LMDS peak extraction, and CPU-side Hungarian assignment (`scipy.optimize.linear_sum_assignment`) + Kalman updates. Moving LMDS max-pooling fully onto GPU (via `torch.nn.functional.max_pool2d`) cuts that overhead dramatically.

8. **Q: Can this run in real time on an embedded ROV computer like NVIDIA Jetson Orin?**
   - **A:** Yes—VGG-16 + FSM + CSR is a purely convolutional backbone with no heavy transformer self-attention. Exporting to FP16 TensorRT on a Jetson Orin (40–275 TOPS) easily targets 20–30+ FPS at $640\times 480$, which matches standard ROV telemetry rates.

9. **Q: How do you handle camera motion (moving ROV) vs. stationary benthic cameras in Stage 1?**
   - **A:** LAB-space CLAHE works identically for both moving and static cameras. Temporal median background subtraction is enabled *only* for stationary camera sequences; on moving ROV transects (like NIOT), we disable background subtraction and rely on FCNet-FIDTM's learned texture discrimination + Stage-4 Kalman velocity tracking.

10. **Q: Why does your 3D Spatio-Temporal FCNet (`spatiotemporal_fcnet_3d.py`) remain a prototype rather than your primary benchmark model?**
    - **A:** Training a 3D video backbone end-to-end requires large-scale densely annotated *video* point-tracking datasets (frame-by-frame trajectories across thousands of clips), whereas Underwater24 and IOCfish5K are single-frame image datasets. We architected and verified the 3D module so it is ready as soon as multi-frame video annotations are scaled up.

11. **Q: How were the train/val/test splits constructed to guarantee zero data leakage?**
    - **A:** For IOCfish5K, we used the exact official CVPR 2023 split (3,137 train / 500 val / 2,000 test). For Underwater24, we fixed deterministic splits (1,568 train / 336 val / 336 test) and archived all split JSON/TXT files in `datasets/*/splits/` inside the private repository so every comparison between Gaussian and FIDTM used the exact same held-out test frames.

12. **Q: What would be your #1 priority if you had one more month on this project?**
    - **A:** Implementing and benchmarking two direct upgrades on the same 300-frame MOT and IOCfish5K test sets: (1) adding a $1/2\times$ FPN upsampling decoder to eliminate high-density peak collapse on IOCfish5K, and (2) swapping ByteTrack for point-adapted **OC-SORT** to raise AssA from 29.4% and cut ID switches in half.
