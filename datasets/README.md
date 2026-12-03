# Evaluation Datasets & Official Splits

This directory contains the **complete held-out test datasets** and official train/val/test split definitions used to test and evaluate all counting models and multi-object tracking algorithms developed in this BTP.

## 1. Underwater24 (`datasets/underwater24/`)
- **Source**: Standard FCNet underwater fish counting benchmark (2,240 annotated frames total: 1,568 train / 336 val / 336 test).
- **Included here**:
  - `splits/`: Exact train/val/test split lists (`underwater24_{train,val,test}_*.{json,txt}`).
  - `test/`: All **336 held-out test images** (`.jpg`) and their corresponding ground-truth density/keypoint `.h5` files (14,613 ground-truth fish total; avg. 43.49 fish/frame).

## 2. IOCfish5K (`datasets/iocfish5k/`)
- **Source**: Sun et al., *"Indiscernible Object Counting in Underwater Scenes"*, CVPR 2023 (5,637 images total: 3,137 train / 500 val / 2,000 test).
- **Included here**:
  - `splits/`: Official train/val/test split lists (`iocfish5k_{train,val,test}_*.{json,txt}`).
  - `test/images/`: All **2,000 official test images** (`.jpg`).
  - `test/annotations/`: All **2,000 official XML point annotations** (`.xml`).
- **Full Training Set**: Downloadable from the official [IOCfish5K repository](https://github.com/GuoleiSun/Indiscernible-Object-Counting).

## 3. YoutubeFish-35 / FishTrack23 (`datasets/youtubefish35/`)
- **Source**: High-definition continuous underwater video sequences (5,250 annotated frames across 35 sequences at 150 frames/sequence: 3,600 train / 300 val / 1,350 test).
- **Included here**:
  - `train_id.txt`, `val_id.txt`, `test_id.txt`: Official zero-leakage sequence split files.
  - `images/`: All **1,350 held-out test frames** (`.jpg`) across all 9 unseen test sequences (`005`, `014`, `015`, `022`, `023`, `c001`, `m005`, `m006`, `m007`).
  - `annotations/`: All **1,350 held-out XML point & bounding-box annotations** (`.xml`) corresponding to `test_id.txt`.

## 4. MOT Video Tracking Benchmark (`datasets/mot_tracking_benchmark/`)
- **Included here**:
  - `iocfish5k_yt_source_clip.mp4`: 300-frame (30 FPS, 10 s) continuous underwater schooling fish video clip.
  - `ground_truth_tracks_300frames.json`: Frame-by-frame ground-truth trajectory annotations (22 unique fish tracks, 4,246 point detections) used to compute HOTA, IDF1, MOTA, DetA, AssA, ID Switches, and Fragmentations.

## 5. CVPR Occlusion-Aware MOT Benchmarks (`datasets/cvpr_occlusion_benchmarks/`)
- **Included here**:
  - `ground_truth_clear_reef_300frames.json` & `clear_reef_detections_300frames.json`: 300-frame Clear Tropical Reef active crossing benchmark (46 unique biological fish, 1–9 fish/frame) used to benchmark ByteTrack vs. OC-SORT vs. OA-SORT.
  - `ground_truth_dahab_school_300frames.json` & `dahab_detections_300frames.json`: 300-frame Red Sea (Dahab) Yellowtail Fusilier dynamic schooling surge benchmark (916 unique fish tracks, surging $5 \to 147 \to 2 \to 35$ fish/frame).

## 6. Additional Cross-Domain Evaluation Data
- **NIOT Andaman Coral Reef ROV Footage**: Proprietary survey footage provided by the National Institute of Ocean Technology (NIOT / MoES). Rendered tracking demo is included in `demos/01_NIOT_Coral_Reef_Transect_Tracking_Demo.mp4`.
- **DeepFish Cross-Domain Benchmark**: 20 Australian marine habitats (669 unique fish across Clear Tropical Reef, Turbid Estuary, and Deep Pelagic environments). Evaluation script and full per-habitat metrics are in `src/extensions/deepfish_benchmark_eval.py` and `results/deepfish_benchmark_results.json`.
