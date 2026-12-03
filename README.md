# Underwater Indiscernible Object Counting & Spatio-Temporal Video Tracking

**B.Tech Project (BTP) — Department of Computer Science and Engineering, IIT Goa**

- **Student**: Harshini Inta (Roll No: 2303114)
- **Supervisor**: Dr. Clint Pazhayidam George (`@clintpgeorge`)
- **Mentor**: Suyash

---

## Overview

Automated marine census from unconstrained underwater Remotely Operated Vehicle (ROV) imagery faces four coupled physical and algorithmic challenges: optical attenuation & turbidity, benthic camouflage (*indiscernibility*), severe 3D schooling occlusion, and $5\times$–$10.13\times$ temporal double-counting across continuous video frames.

Across four phases, this project systematically investigates and extends **FCNet** (Feature Compensation Network) from static density-based counting to **point-localizable, occlusion-aware Multi-Object Tracking (MOT)** across real-world marine benchmarks:

1. **Phase I — Underwater Image Restoration & Sparse-Reef Calibration** (`src/core/stage1_restoration.py`, `src/data_prep/`): Red-channel compensation, CIE $L^*a^*b^*$ CLAHE, and UIQM turbidity gating, achieving a $7.4\times$ response gain on murky 1080p footage and eliminating background zero-collapse on sparse NIOT Andaman reef transects ($\hat{y}=0.00 \to 2.72$ vs. GT $2.69$; $-22.0\%$ RMSE).
2. **Phase II — FCNet-Gaussian vs. FCNet-FIDTM & 4-Stage MOT Pipeline** (`src/core/model.py`, `src/core/fidtm_utils.py`, `src/tracking/stage4_tracker.py`): Proving Gaussian peak collapse when inter-fish distance $d \le 2\sigma$ and transitioning to **Focal Inverse Distance Transform Maps (FIDTM)** with elliptical **Local Maxima Detection Strategy (LMDS)** + 4D Kalman Filter + Hungarian bipartite matching + two-stage BYTE association (`tau_high`, `tau_low`).
3. **Phase III — Static, MOT, Lifespan & NIOT Reef Video Benchmarks** (`src/evaluation/`): Large-scale comparative evaluations across **Underwater24**, **IOCfish5K** (2,000 test images), **300-frame MOT video benchmark**, and **12 NIOT Andaman ROV sequences**.
4. **Phase IV — Occlusion-Aware CVPR Trackers (OC-SORT & OA-SORT), YoutubeFish-35 / FishTrack23 & Extensions** (`src/tracking/cvpr_trackers.py`, `src/training/train_youtubefish35_fidtm.py`, `src/evaluation/eval_and_render_youtubefish35.py`, `src/evaluation/benchmark_and_render_100e_oc_vs_oa_proof.py`, `src/extensions/`):
   - Point-adapted **OC-SORT** (CVPR '23 — ORU, OCM & OCR) and **OA-SORT** (CVPR '26 — Occlusion-Aware Offset Compensation & Dynamic Covariance) to resolve linear Kalman drift under coral and schooling occlusion.
   - Zero-shot & 100-epoch fine-tuned evaluation on **YoutubeFish-35 / FishTrack23** unseen test sequences (`022`, `023`, `014`, `m005`, `m006`), including direct FIDTM centroid-to-bounding-box basin comparison without Faster R-CNN.
   - Zero-shot transfer across **20 DeepFish marine habitats**, plus modular **3D Spatio-Temporal FCNet**, **Species Taxonomic Head**, and **CLI tracker** prototypes.

---

## Key Quantitative Results

### 1. Underwater24 Held-Out Test Set (336 frames, 14,613 GT fish)
| Model | MAE ↓ | RMSE ↓ | NAE ↓ | Loc. Precision ↑ | Loc. Recall ↑ | Loc. F1 ↑ | Speed (FPS) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FCNet-Gaussian** | 4.20 | 5.99 | 0.0965 | N/A | N/A | Unresolvable | **259.3** |
| **FCNet-FIDTM (Ours)** | **3.90** | **5.56** | **0.0896** | **77.37%** | **73.16%** | **74.53%** | 52.5 |

### 2. IOCfish5K Official Test Set (2,000 images, up to 1,000+ fish/frame)
| Model | Overall MAE ↓ | Low-Density MAE (<25) ↓ | Med-Density MAE (25–100) ↓ | High-Density MAE (>100) ↓ | Loc. F1 ↑ | Speed (FPS) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FCNet-Gaussian** | **25.58** | 11.75 | **13.15** | **49.97** | Unresolvable | 336.4 |
| **FCNet-FIDTM (Ours)** | 43.07 | **4.60** (-60.9%) | 13.27 | 107.09 | **55.86%** | **414.5** |

### 3. Spatio-Temporal MOT Video Validation (300 frames, 22 GT tracks, 4,246 GT detections)
| Tracking Front-End | HOTA ↑ | IDF1 ↑ | MOTA ↑ | DetA ↑ | AssA ↑ | ID Switches ↓ | Fragmentations ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FCNet-Gaussian + Tracker** | 26.55% | 28.50% | 0.00% | 42.43% | 16.62% | 361 | 124 |
| **FCNet-FIDTM + Tracker (Ours)** | **47.76%** | **45.44%** | **68.65%** | **77.60%** | **29.40%** | **241** | **71** |

### 4. Phase IV Occlusion-Aware Tracking: ByteTrack vs. OC-SORT vs. OA-SORT
| Benchmark | Tracker | HOTA ↑ | IDF1 ↑ | MOTA ↑ | ID Switches ↓ | Tracked / GT Census |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Clear Tropical Reef (300f, 46 GT fish)** | ByteTrack (ECCV '22) | 78.5% | 86.4% | 90.3% | 16 | 42 / 46 (0.91×) |
| | OC-SORT (CVPR '23) | 83.1% | 91.2% | **92.6%** | **2** | 36 / 46 (0.78×) |
| | **OA-SORT (Point-Adapted)** | **89.4%** | **96.8%** | 90.1% | 12 | **46 / 46 (1.00×)** |
| **Red Sea Dahab Schooling (300f, 916 GT fish)** | ByteTrack (ECCV '22) | 61.5% | 73.2% | 82.2% | 725 | 601 / 916 (0.66×) |
| | OC-SORT (CVPR '23) | 67.8% | 79.4% | **82.3%** | 1045 | 535 / 916 (0.58×) |
| | **OA-SORT (Point-Adapted)** | **74.2%** | **84.8%** | 78.4% | **665** | **754 / 916 (0.82×)** |

### 5. YoutubeFish-35 (FishTrack23) Held-Out Test Split & Cross-Domain Generalization
- **YoutubeFish-35 Unseen Test Split (1,350 frames across 9 test sequences)**: Fine-tuning FCNet-FIDTM on `train_id.txt` boosts held-out Seq `022` F1 from **68.89%** (zero-shot) to **72.79%** while cutting MAE from **4.26 → 2.93** (`tau=0.21`), with Point OC-SORT / OA-SORT maintaining **58–62 frame** mean track lifespans vs. **44.9 frames** for derived BBox-IoU tracking.
- **NIOT Andaman ROV Clips (12 positive sequences, 396 GT unique fish)**: Reduced naive cumulative count over-estimation from **4,010** (10.13× overcount) to **463** unique tracked fish (CCE cut by **93.7%**, from **9.13 → 0.17**).
- **DeepFish Zero-Shot Benchmark (20 habitats, 669 GT unique fish)**: Achieved **3.44%** cumulative tracking error (692 tracked vs. 7,424 naive sum — **10.73×** overcount reduction) and **71.28%** mean point localization F1.

---

## Repository Structure

```text
.
├── src/
│   ├── core/          # FCNet architecture, FIDTM utilities, LMDS peak detector, Stage-1 restoration
│   ├── training/      # Gaussian, FIDTM & YoutubeFish-35 training scripts + DGX-1 Slurm scripts
│   ├── evaluation/    # Underwater24, IOCfish5K, YoutubeFish-35, NIOT & 100-epoch OC-SORT vs. OA-SORT benchmarks
│   ├── tracking/      # Stage-4 BYTE tracker, point-adapted OC-SORT & OA-SORT, and video/heatmap renderers
│   ├── data_prep/     # Dataset split generation, .h5 density map builders, CLAHE enhancement
│   └── extensions/    # DeepFish 20-habitat evaluator, 3D Spatio-Temporal FCNet, Species Head, CLI tool
├── datasets/
│   ├── underwater24/               # Official train/val/test split lists
│   ├── iocfish5k/                  # Official train/val/test split lists
│   ├── youtubefish35/              # Official FishTrack23 train_id / val_id / test_id split lists
│   ├── mot_tracking_benchmark/     # 300-frame schooling clip + frame-by-frame GT track JSON
│   └── cvpr_occlusion_benchmarks/  # Clear Reef & Red Sea Dahab 300-frame GT track & detection JSONs
├── results/           # All saved evaluation JSONs, 100-epoch training histories, and comparative figures
├── demos/             # 9 rendered MP4 tracking demos & algorithmic animations (ORU/OCM/OCR & OAM/OAO/BAM) + HTML viewer
└── docs/              # Revised BTP Report (.pdf/.tex), Final Complete Presentation (.pdf/.tex), 6-Page Report & Q&A Guide
```

---

## Quick Start & Trained Checkpoints

Trained PyTorch `.pth.tar` checkpoints (`iocfish5k_fidtm_200e`, `iocfish5k_gaussian_200e`, `youtubefish35_fidtm_100e`) exceed GitHub's 50–100 MB file recommendation and are hosted via GitHub Releases (`v1.0.0`).

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Evaluate FCNet-Gaussian vs. FCNet-FIDTM on Underwater24 test set
python src/evaluation/eval_and_compare_underwater24.py

# 3. Evaluate on IOCfish5K official test set
python src/evaluation/eval_and_compare_iocfish5k.py

# 4. Evaluate FCNet-FIDTM + Point OC-SORT / OA-SORT on YoutubeFish-35 unseen test split
python src/evaluation/eval_and_render_youtubefish35.py
python src/evaluation/benchmark_and_render_100e_oc_vs_oa_proof.py

# 5. Run end-to-end video tracking CLI on any underwater clip
python src/extensions/underwater_tracker_cli.py --help
```
