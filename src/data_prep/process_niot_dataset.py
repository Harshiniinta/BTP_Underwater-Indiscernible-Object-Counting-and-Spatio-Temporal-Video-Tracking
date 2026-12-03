#!/usr/bin/env python3
"""
process_niot_dataset.py
========================
Automated dataset preparation pipeline for NIoT_Fish_Coral_both dataset for FCNet.

Key Responsibilities:
1. Dissects NIoT_Fish_Coral_both into Fish vs. Coral categories.
2. Extracts bounding box centroids from YOLO .txt annotations (Class 0-11 for fish).
3. Synthesizes ground truth discrete point map ('kpoint') and Gaussian density maps ('density', sigma=4).
4. Saves pair-matched .h5 files for every .jpg image.
5. Generates train/val/test splits (70% / 15% / 15%) in JSON format for FCNet.

Usage:
    python process_niot_dataset.py --source /path/to/NIoT_Fish_Coral_both.zip --mode fish_only
    python process_niot_dataset.py --source /path/to/extracted_dir --mode fish_only
"""

import os
import sys
import glob
import json
import random
import shutil
import zipfile
import argparse
import numpy as np
import h5py
from PIL import Image
from scipy.ndimage import gaussian_filter

# Class definitions from NIoT data.yaml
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
    11: "Zebrasoma_xanthurum"       # Purple Tang
}

CORAL_BENTHIC_CLASSES = {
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
    22: "Holothuria_leucospilota",  # Sea Cucumber
    23: "Lobophyllia_recta",
    24: "Pachyseris_rugosa",
    25: "Pocillopora_eydouxi",
    26: "Porites_astreoides",
    27: "Porites_australiensis",
    28: "Porites_porites",
    29: "Siderastrea_siderea",
    30: "Tubipora_musica"
}

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare NIoT Fish/Coral dataset for FCNet")
    parser.add_argument("--source", type=str, default="NIoT_Fish_Coral_both-20260929T082836Z-1-001.zip",
                        help="Path to zip file or extracted directory")
    parser.add_argument("--output_dir", type=str, default="./datasets/NIoT_fish_only",
                        help="Destination directory for processed dataset")
    parser.add_argument("--mode", type=str, choices=["fish_only", "full_with_negatives"], default="fish_only",
                        help="'fish_only' extracts 461 fish frames; 'full_with_negatives' uses all 1909 frames with 0 count on corals")
    parser.add_argument("--sigma", type=float, default=4.0,
                        help="Gaussian filter sigma for density generation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val/test split")
    return parser.parse_args()

def process_zip_source(zip_path, output_dir, mode, sigma):
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    print(f"Opening zip archive: {zip_path}")
    zf = zipfile.ZipFile(zip_path, 'r')
    
    # Map all image files to their txt counterparts
    namelist = zf.namelist()
    jpg_files = [n for n in namelist if n.endswith('.jpg') and 'moved_fish_coral_both' in n]
    
    print(f"Total jpg files found in archive: {len(jpg_files)}")
    
    processed_images = []
    fish_instance_total = 0
    
    for i, jpg_name in enumerate(jpg_files):
        parts = jpg_name.split('/')
        folder_name = parts[-2]
        file_stem = os.path.splitext(os.path.basename(jpg_name))[0]
        class_id = int(folder_name.split('_')[0])
        
        # Filtering logic
        is_fish_species = (class_id <= 11)
        if mode == "fish_only" and not is_fish_species:
            continue
            
        # Target paths
        target_img_name = f"{folder_name}_{file_stem}.jpg"
        target_img_path = os.path.abspath(os.path.join(images_dir, target_img_name))
        target_h5_path = target_img_path.replace('.jpg', '.h5')
        
        # Read image to obtain dimensions
        with zf.open(jpg_name) as img_f:
            pil_img = Image.open(img_f).convert('RGB')
            w, h = pil_img.size
            pil_img.save(target_img_path)
            
        # Read corresponding annotation .txt
        txt_name = jpg_name.replace('.jpg', '.txt')
        kpoint = np.zeros((h, w), dtype=np.float32)
        fish_count_in_frame = 0
        
        if txt_name in namelist:
            with zf.open(txt_name) as txt_f:
                lines = txt_f.read().decode('utf-8').strip().splitlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    tokens = line.split()
                    c_id = int(tokens[0])
                    xc = float(tokens[1])
                    yc = float(tokens[2])
                    
                    # Only place points for fish
                    if c_id <= 11:
                        px = min(int(round(xc * w)), w - 1)
                        py = min(int(round(yc * h)), h - 1)
                        kpoint[py, px] = 1.0
                        fish_count_in_frame += 1
                        
        density = gaussian_filter(kpoint, sigma=sigma)
        fish_instance_total += fish_count_in_frame
        
        # Save .h5
        with h5py.File(target_h5_path, 'w') as hf:
            hf.create_dataset('kpoint', data=kpoint)
            hf.create_dataset('density', data=density)
            
        processed_images.append((target_img_path, fish_count_in_frame))
        
        if (len(processed_images)) % 50 == 0:
            print(f"Processed {len(processed_images)} frames (Current total fish instances: {fish_instance_total})...")
            
    print(f"\nProcessing complete!")
    print(f"Total frames generated: {len(processed_images)}")
    print(f"Total fish instances annotated: {fish_instance_total}")
    return processed_images

def generate_splits(processed_images, output_dir, seed=42):
    random.seed(seed)
    # Shuffle image list
    shuffled = processed_images.copy()
    random.shuffle(shuffled)
    
    total = len(shuffled)
    n_train = int(total * 0.70)
    n_val = int(total * 0.15)
    
    train_pairs = shuffled[:n_train]
    val_pairs = shuffled[n_train:n_train + n_val]
    test_pairs = shuffled[n_train + n_val:]
    
    splits = {
        'density_train_list.json': [p[0] for p in train_pairs],
        'density_val_list.json': [p[0] for p in val_pairs],
        'density_test_list.json': [p[0] for p in test_pairs],
    }
    
    print("\n--- Split Statistics ---")
    for name, pairs in [('Train', train_pairs), ('Val', val_pairs), ('Test', test_pairs)]:
        counts = [p[1] for p in pairs]
        avg = sum(counts) / len(counts) if counts else 0
        print(f"{name:5s}: {len(pairs):4d} frames | Total Fish: {sum(counts):4d} | Avg Fish/Img: {avg:.2f}")
        
    for filename, paths in splits.items():
        out_file = os.path.join(output_dir, filename)
        with open(out_file, 'w') as f:
            json.dump(paths, f, indent=2)
        print(f"Saved: {out_file}")

def process_dir_source(source_dir, output_dir, mode, sigma):
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    jpg_files = glob.glob(os.path.join(source_dir, "**", "*.jpg"), recursive=True)
    print(f"Total jpg files found in directory: {len(jpg_files)}")
    
    processed_images = []
    fish_instance_total = 0
    
    for jpg_path in sorted(jpg_files):
        folder_name = os.path.basename(os.path.dirname(jpg_path))
        file_stem = os.path.splitext(os.path.basename(jpg_path))[0]
        try:
            class_id = int(folder_name.split('_')[0])
        except Exception:
            continue
            
        is_fish_species = (class_id <= 11)
        if mode == "fish_only" and not is_fish_species:
            continue
            
        target_img_name = f"{folder_name}_{file_stem}.jpg"
        target_img_path = os.path.abspath(os.path.join(images_dir, target_img_name))
        target_h5_path = target_img_path.replace('.jpg', '.h5')
        
        pil_img = Image.open(jpg_path).convert('RGB')
        w, h = pil_img.size
        pil_img.save(target_img_path)
        
        txt_path = jpg_path.replace('.jpg', '.txt')
        kpoint = np.zeros((h, w), dtype=np.float32)
        fish_count_in_frame = 0
        
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                lines = f.read().strip().splitlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    tokens = line.split()
                    c_id = int(tokens[0])
                    xc, yc = float(tokens[1]), float(tokens[2])
                    if c_id <= 11:
                        px = min(int(round(xc * w)), w - 1)
                        py = min(int(round(yc * h)), h - 1)
                        kpoint[py, px] = 1.0
                        fish_count_in_frame += 1
                        
        density = gaussian_filter(kpoint, sigma=sigma)
        fish_instance_total += fish_count_in_frame
        
        with h5py.File(target_h5_path, 'w') as hf:
            hf.create_dataset('kpoint', data=kpoint)
            hf.create_dataset('density', data=density)
            
        processed_images.append((target_img_path, fish_count_in_frame))
        if len(processed_images) % 50 == 0:
            print(f"Processed {len(processed_images)} frames (Current total fish instances: {fish_instance_total})...")
            
    print(f"\nProcessing complete!")
    print(f"Total frames generated: {len(processed_images)}")
    print(f"Total fish instances annotated: {fish_instance_total}")
    return processed_images

def main():
    args = parse_args()
    print("=" * 65)
    print(" NIoT Fish vs. Coral Automated Dataset Preprocessing Pipeline ")
    print("=" * 65)
    print(f"Source:     {args.source}")
    print(f"Output Dir: {args.output_dir}")
    print(f"Mode:       {args.mode}")
    print(f"Sigma:      {args.sigma}")
    print("=" * 65)
    
    if args.source.endswith('.zip') and os.path.exists(args.source):
        processed = process_zip_source(args.source, args.output_dir, args.mode, args.sigma)
    elif os.path.isdir(args.source):
        processed = process_dir_source(args.source, args.output_dir, args.mode, args.sigma)
    else:
        print(f"Error: Source '{args.source}' not found!")
        sys.exit(1)
        
    generate_splits(processed, args.output_dir, args.seed)
    print("\n✅ Dataset successfully generated and ready for FCNet training & evaluation.")

if __name__ == "__main__":
    main()
