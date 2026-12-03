#!/usr/bin/env python3
"""
process_full_dataset.py
========================
Full dataset preparation pipeline for FCNet using:
  1. Combined_fish_frames directory (465 already-preprocessed frames)
  2. NIoT_Fish_Coral_both zip (1909 frames: 461 fish + 1448 coral)

Both fish AND coral frames are included. Fish counting model counts only
fish annotations (class IDs 0-11). Coral frames act as hard negatives
(ground-truth count = 0).

Class IDs 0-11  => Fish species  (count annotations placed in kpoint)
Class IDs 12-30 => Coral/benthic species (ignored for counting, kept as negatives)

Usage:
    python process_full_dataset.py \
        --combined_dir ~/FCNet/FCNet/Combined_fish_frames \
        --niot_zip    ~/FCNet/FCNet/NIoT_Fish_Coral_both-20260929T082836Z-1-001.zip \
        --output_dir  ~/FCNet/FCNet/datasets/NIoT_full_dataset \
        --sigma 4.0
"""

import os
import sys
import glob
import json
import random
import zipfile
import argparse
import numpy as np
import h5py
from PIL import Image
from scipy.ndimage import gaussian_filter

# ── Class taxonomy ────────────────────────────────────────────────────────────
FISH_CLASSES = {
    0: "Amphiprion_ocellaris",      # Clownfish
    1: "Apogon_doederleini",        # Cardinalfish
    2: "Centropyge_eibli",          # Blacktail Angelfish
    3: "Chromis_margaritifer",      # Bicolor Damselfish
    4: "Chrysiptera_parasema",      # Yellowtail Damselfish
    5: "Chrysiptera_talboti",       # Talbot's Damselfish
    6: "Ctenochaetus_hawaiiensis",  # Chevron Surgeonfish
    7: "Heniochus_acuminatus",      # Pennant Coralfish
    8: "Hoplolatilus_starcki",      # Starck's Tilefish
    9: "Pomacentrus_pavo",          # Sapphire Damselfish
    10: "Scarus_flavipectoralis",   # Yellowfin Parrotfish
    11: "Zebrasoma_xanthurum",      # Purple Tang
}

CORAL_CLASSES = {
    12: "Agaricia_agaricites",
    13: "Agaricia_lamarcki",
    14: "Astreopora_incrustans",
    15: "Bernardpora_stutchburyi",
    16: "Ctenactis_albitentaculata",
    17: "Dichocoenia_stokesii",
    18: "Diploastrea_heliopora",
    19: "Diploria_strigosa",
    20: "Euphyllia_glabrescens",
    21: "Gardineroseris_planulata",
    22: "Holothuria_leucospilota",
    23: "Lobophyllia_recta",
    24: "Pachyseris_rugosa",
    25: "Pocillopora_eydouxi",
    26: "Porites_astreoides",
    27: "Porites_australiensis",
    28: "Porites_porites",
    29: "Siderastrea_siderea",
    30: "Tubipora_musica",
}

MAX_FISH_CLASS_ID = 11   # class IDs 0-11 inclusive are fish


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare full NIoT Fish+Coral dataset (fish+negatives) for FCNet"
    )
    parser.add_argument(
        "--combined_dir",
        type=str,
        default="/home/harshini/FCNet/FCNet/Combined_fish_frames",
        help="Directory containing Combined_fish_frames (already has .h5 files)",
    )
    parser.add_argument(
        "--niot_zip",
        type=str,
        default="/home/harshini/FCNet/FCNet/NIoT_Fish_Coral_both-20260929T082836Z-1-001.zip",
        help="Path to NIoT_Fish_Coral_both zip archive",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./datasets/NIoT_full_dataset",
        help="Destination directory for processed dataset",
    )
    parser.add_argument(
        "--sigma", type=float, default=4.0,
        help="Gaussian filter sigma for density map generation"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train/val/test split"
    )
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_yolo_txt(txt_lines, img_w, img_h):
    """Parse YOLO-format annotation lines → kpoint array and fish count."""
    kpoint = np.zeros((img_h, img_w), dtype=np.float32)
    fish_count = 0
    for line in txt_lines:
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        c_id = int(tokens[0])
        if c_id <= MAX_FISH_CLASS_ID:
            xc = float(tokens[1])
            yc = float(tokens[2])
            px = min(int(round(xc * img_w)), img_w - 1)
            py = min(int(round(yc * img_h)), img_h - 1)
            kpoint[py, px] = 1.0
            fish_count += 1
    return kpoint, fish_count


def save_h5(h5_path, kpoint, density):
    """Write kpoint and density to an h5 file (FCNet format)."""
    with h5py.File(h5_path, 'w') as hf:
        hf.create_dataset('kpoint', data=kpoint)
        hf.create_dataset('density', data=density)


# ── Source 1: Combined_fish_frames ───────────────────────────────────────────

def process_combined_fish_frames(combined_dir, images_dir, sigma):
    """
    Process Combined_fish_frames directory.
    Each frame already has a .jpg, .h5 (with count/density/kpoint), and optionally a .txt.

    We RE-generate kpoint/density from the .txt annotations so the format is
    consistent with what process_zip_source produces (no 'count' key needed by
    image.py — it reads 'kpoint').  If no .txt exists we treat fish count as 0.
    """
    jpg_files = sorted(glob.glob(os.path.join(combined_dir, "*.jpg")))
    print(f"\n[Combined_fish_frames] Found {len(jpg_files)} jpg files")

    processed = []
    fish_total = 0

    for jpg_path in jpg_files:
        stem = os.path.splitext(os.path.basename(jpg_path))[0]
        # Prefix with 'combined_' to avoid name collisions with NIoT frames
        target_img_name = f"combined_{stem}.jpg"
        target_img_path = os.path.join(images_dir, target_img_name)
        target_h5_path = target_img_path.replace('.jpg', '.h5')

        # Copy / re-save image
        pil_img = Image.open(jpg_path).convert('RGB')
        img_w, img_h = pil_img.size
        pil_img.save(target_img_path)

        # Parse .txt annotations (may not exist for coral-only frames)
        txt_path = jpg_path.replace('.jpg', '.txt')
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                lines = f.read().strip().splitlines()
            kpoint, fish_count = parse_yolo_txt(lines, img_w, img_h)
        else:
            kpoint = np.zeros((img_h, img_w), dtype=np.float32)
            fish_count = 0

        density = gaussian_filter(kpoint, sigma=sigma)
        fish_total += fish_count
        save_h5(target_h5_path, kpoint, density)
        processed.append((target_img_path, fish_count))

        if len(processed) % 50 == 0:
            print(f"  Processed {len(processed)} Combined frames "
                  f"(fish so far: {fish_total})...")

    print(f"  Done. {len(processed)} frames | {fish_total} fish annotations")
    return processed


# ── Source 2: NIoT zip ────────────────────────────────────────────────────────

def process_niot_zip(zip_path, images_dir, sigma):
    """
    Process ALL frames from NIoT_Fish_Coral_both zip (fish + coral).
    Fish annotations (class 0-11) → kpoint/density.
    Coral frames → kpoint all-zeros (hard negatives, count=0).
    """
    print(f"\n[NIoT zip] Opening: {zip_path}")
    zf = zipfile.ZipFile(zip_path, 'r')
    namelist = zf.namelist()

    jpg_files = [n for n in namelist if n.endswith('.jpg') and 'moved_fish_coral_both' in n]
    print(f"[NIoT zip] Total jpg files: {len(jpg_files)}")

    processed = []
    fish_total = 0
    coral_frame_count = 0

    for jpg_name in jpg_files:
        parts = jpg_name.split('/')
        folder_name = parts[-2]        # e.g. "18_Diploastrea_heliopora"
        file_stem = os.path.splitext(os.path.basename(jpg_name))[0]

        # Identify if the source folder is a coral class
        try:
            folder_class_id = int(folder_name.split('_')[0])
        except ValueError:
            continue

        is_coral_folder = folder_class_id > MAX_FISH_CLASS_ID
        if is_coral_folder:
            coral_frame_count += 1

        # Target paths (prefix 'niot_' to distinguish from Combined frames)
        target_img_name = f"niot_{folder_name}_{file_stem}.jpg"
        target_img_path = os.path.join(images_dir, target_img_name)
        target_h5_path = target_img_path.replace('.jpg', '.h5')

        # Extract and save image
        with zf.open(jpg_name) as img_f:
            pil_img = Image.open(img_f).convert('RGB')
            img_w, img_h = pil_img.size
            pil_img.save(target_img_path)

        # Parse annotations (fish only, regardless of folder class)
        txt_name = jpg_name.replace('.jpg', '.txt')
        if txt_name in namelist:
            with zf.open(txt_name) as txt_f:
                lines = txt_f.read().decode('utf-8').strip().splitlines()
            kpoint, fish_count = parse_yolo_txt(lines, img_w, img_h)
        else:
            kpoint = np.zeros((img_h, img_w), dtype=np.float32)
            fish_count = 0

        density = gaussian_filter(kpoint, sigma=sigma)
        fish_total += fish_count
        save_h5(target_h5_path, kpoint, density)
        processed.append((target_img_path, fish_count))

        if len(processed) % 100 == 0:
            print(f"  Processed {len(processed)} NIoT frames "
                  f"(fish: {fish_total}, coral folders so far: {coral_frame_count})...")

    zf.close()
    print(f"  Done. {len(processed)} frames | {fish_total} fish annotations | "
          f"{coral_frame_count} coral-folder frames (zero-count hard negatives)")
    return processed


# ── Split generation ──────────────────────────────────────────────────────────

def generate_splits(processed_images, output_dir, seed=42):
    random.seed(seed)
    shuffled = processed_images.copy()
    random.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * 0.70)
    n_val = int(total * 0.15)

    train_pairs = shuffled[:n_train]
    val_pairs   = shuffled[n_train:n_train + n_val]
    test_pairs  = shuffled[n_train + n_val:]

    splits = {
        'density_train_list.json': [p[0] for p in train_pairs],
        'density_val_list.json':   [p[0] for p in val_pairs],
        'density_test_list.json':  [p[0] for p in test_pairs],
    }

    print("\n--- Split Statistics ---")
    for name, pairs in [('Train', train_pairs), ('Val', val_pairs), ('Test', test_pairs)]:
        counts = [p[1] for p in pairs]
        avg = sum(counts) / len(counts) if counts else 0
        zero_count = sum(1 for c in counts if c == 0)
        print(f"{name:5s}: {len(pairs):5d} frames | Total Fish: {sum(counts):5d} | "
              f"Avg Fish/Img: {avg:.2f} | Zero-count (negatives): {zero_count}")

    for filename, paths in splits.items():
        out_file = os.path.join(output_dir, filename)
        with open(out_file, 'w') as f:
            json.dump(paths, f, indent=2)
        print(f"Saved: {out_file}")

    return train_pairs, val_pairs, test_pairs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 70)
    print(" FCNet Full Dataset Preprocessing (Fish + Coral Hard Negatives) ")
    print("=" * 70)
    print(f"Combined fish frames dir : {args.combined_dir}")
    print(f"NIoT zip                 : {args.niot_zip}")
    print(f"Output dir               : {args.output_dir}")
    print(f"Sigma                    : {args.sigma}")
    print(f"Seed                     : {args.seed}")
    print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)
    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    all_processed = []

    # --- Source 1: Combined_fish_frames ---
    if os.path.isdir(args.combined_dir):
        combined = process_combined_fish_frames(args.combined_dir, images_dir, args.sigma)
        all_processed.extend(combined)
    else:
        print(f"[WARNING] Combined_fish_frames dir not found: {args.combined_dir}")

    # --- Source 2: NIoT zip ---
    if os.path.isfile(args.niot_zip):
        niot = process_niot_zip(args.niot_zip, images_dir, args.sigma)
        all_processed.extend(niot)
    else:
        print(f"[WARNING] NIoT zip not found: {args.niot_zip}")

    print(f"\n{'='*70}")
    print(f"TOTAL frames in combined dataset : {len(all_processed)}")
    total_fish = sum(p[1] for p in all_processed)
    total_zeros = sum(1 for p in all_processed if p[1] == 0)
    print(f"TOTAL fish annotations           : {total_fish}")
    print(f"Frames with zero fish (negatives): {total_zeros}")
    print(f"{'='*70}")

    generate_splits(all_processed, args.output_dir, seed=args.seed)

    print("\n✅ Full dataset ready for FCNet training & evaluation.")
    print(f"   Train/val/test JSON files written to: {args.output_dir}")


if __name__ == "__main__":
    main()
