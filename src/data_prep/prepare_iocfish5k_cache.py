#!/usr/bin/env python3
import os
import sys
import time
import json
import xml.etree.ElementTree as ET
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter, distance_transform_edt

DATA_ROOT = os.path.expanduser('~/FCNet/FCNet/datasets/IOCfish5K')
OUT_DIR = os.path.expanduser('~/FCNet/FCNet/datasets/IOCfish5K_cache')
os.makedirs(OUT_DIR, exist_ok=True)

OUT_W, OUT_H = 160, 90  # 1/8 resolution of 1280x720 (FCNet standard)
ALPHA = 0.02
BETA = 0.75
SCALE = 2.5
SIGMA_GAUSS = 1.5

def parse_xml_points(xml_path, orig_w=1920.0, orig_h=1080.0):
    if not os.path.exists(xml_path):
        return np.zeros((0, 2), dtype=np.float32)
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size_elem = root.find('size')
        if size_elem is not None:
            w_node = size_elem.find('width')
            h_node = size_elem.find('height')
            if w_node is not None and h_node is not None:
                orig_w = float(w_node.text) or orig_w
                orig_h = float(h_node.text) or orig_h
        pts = []
        for p in root.findall('.//point'):
            x = float(p.find('x').text)
            y = float(p.find('y').text)
            pts.append([x, y])
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        pts = np.array(pts, dtype=np.float32)
        # Normalize/scale to OUT_W, OUT_H
        scaled_pts = pts.copy()
        scaled_pts[:, 0] = pts[:, 0] * (float(OUT_W) / float(orig_w))
        scaled_pts[:, 1] = pts[:, 1] * (float(OUT_H) / float(orig_h))
        return scaled_pts
    except Exception as e:
        print(f'Error reading {xml_path}: {e}')
        return np.zeros((0, 2), dtype=np.float32)

def make_gaussian_map(pts_xy, h=OUT_H, w=OUT_W, sigma=SIGMA_GAUSS):
    grid = np.zeros((h, w), dtype=np.float32)
    if pts_xy is None or len(pts_xy) == 0:
        return grid
    for x, y in pts_xy:
        gx = int(np.clip(round(x), 0, w - 1))
        gy = int(np.clip(round(y), 0, h - 1))
        grid[gy, gx] += 1.0
    gauss = gaussian_filter(grid, sigma=sigma)
    orig_sum = float(len(pts_xy))
    if orig_sum > 0 and gauss.sum() > 0:
        gauss = gauss * (orig_sum / gauss.sum())
    return gauss.astype(np.float32)

def make_fidtm_map(pts_xy, h=OUT_H, w=OUT_W, alpha=ALPHA, beta=BETA, scale_to_full=SCALE):
    if pts_xy is None or len(pts_xy) == 0:
        return np.zeros((h, w), dtype=np.float32)
    grid_kpoint = np.zeros((h, w), dtype=np.uint8)
    for x, y in pts_xy:
        gx = int(np.clip(round(x), 0, w - 1))
        gy = int(np.clip(round(y), 0, h - 1))
        grid_kpoint[gy, gx] = 1
    dist_grid = distance_transform_edt(grid_kpoint == 0).astype(np.float32) * float(scale_to_full)
    exponent = alpha * dist_grid + beta
    fidtm = 1.0 / (np.power(dist_grid, exponent) + 1.0)
    fidtm[fidtm < 0.02] = 0.0
    return fidtm.astype(np.float32)

def process_split(split_file, split_name):
    print(f'=== Processing {split_name} from {split_file} ===')
    with open(split_file, 'r') as f:
        lines = [x.strip() for x in f if x.strip()]
    
    h5_path = os.path.join(OUT_DIR, f'{split_name}_targets.h5')
    meta_path = os.path.join(OUT_DIR, f'{split_name}_metadata.json')
    
    metadata = []
    t0 = time.time()
    
    with h5py.File(h5_path, 'w') as h5f:
        for idx, img_name in enumerate(lines):
            img_rel = f'images/{img_name}'
            img_full = os.path.join(DATA_ROOT, img_rel)
            base_id = os.path.splitext(img_name)[0]
            xml_full = os.path.join(DATA_ROOT, f'annotations/{base_id}.xml')
            
            pts = parse_xml_points(xml_full)
            gt_count = int(len(pts))
            
            gauss = make_gaussian_map(pts)
            fidtm = make_fidtm_map(pts)
            
            grp = h5f.create_group(base_id)
            grp.create_dataset('gaussian', data=gauss.astype(np.float16), compression='gzip')
            grp.create_dataset('fidtm', data=fidtm.astype(np.float16), compression='gzip')
            grp.create_dataset('pts', data=pts.astype(np.float16), compression='gzip')
            grp.attrs['count'] = gt_count
            grp.attrs['img_path'] = img_full
            
            metadata.append({
                'id': base_id,
                'img_path': img_full,
                'count': gt_count,
            })
            
            if (idx + 1) % 500 == 0 or (idx + 1) == len(lines):
                elapsed = time.time() - t0
                print(f'[{split_name}] {idx + 1}/{len(lines)} processed in {elapsed:.1f}s ({elapsed/(idx+1)*1000:.1f} ms/frame)')
    
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'Saved {split_name} cache: {h5_path} and {meta_path}\n')

if __name__ == '__main__':
    t_start = time.time()
    process_split(os.path.join(DATA_ROOT, 'val_id.txt'), 'val')
    process_split(os.path.join(DATA_ROOT, 'train_id.txt'), 'train')
    process_split(os.path.join(DATA_ROOT, 'test_id.txt'), 'test')
    total_time = time.time() - t_start
    print(f'=== All splits pre-computed successfully in {total_time:.1f}s! ===')
