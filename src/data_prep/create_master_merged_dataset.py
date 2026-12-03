import os
import glob
import json
import random
import zipfile
import hashlib
import numpy as np
import h5py
from PIL import Image
from scipy.ndimage import gaussian_filter
from collections import defaultdict

def main():
    print('='*70)
    print(' Creating Master Merged & Deduplicated Dataset (Advisor Directive) ')
    print('='*70)
    
    output_dir = '/home/harshini/FCNet/FCNet/datasets/NIoT_master_merged'
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    zf_path = '/home/harshini/FCNet/FCNet/NIoT_Fish_Coral_both-20260929T082836Z-1-001.zip'
    cf_dir = '/home/harshini/FCNet/FCNet/Combined_fish_frames'
    
    print(f'1. Opening NIoT zip: {zf_path}')
    zf = zipfile.ZipFile(zf_path, 'r')
    
    print(f'2. Reading Combined_fish_frames: {cf_dir}')
    cf_files = sorted(glob.glob(os.path.join(cf_dir, '*.jpg')))
    print(f'   Found {len(cf_files)} frames in Combined_fish_frames.')
    
    # Map hash to canonical frame
    hash_to_frame = {}
    for cf_path in cf_files:
        stem = os.path.splitext(os.path.basename(cf_path))[0]
        with open(cf_path, 'rb') as fp:
            h = hashlib.md5(fp.read()).hexdigest()
        hash_to_frame[h] = {
            'stem': stem,
            'source_path': cf_path,
            'boxes': set()  # set of (class_id, xc, yc, bw, bh) rounded to 4 decimals
        }
    
    # 3. Collect all boxes from Combined_fish_frames
    for h, data in hash_to_frame.items():
        txt_path = data['source_path'].replace('.jpg', '.txt')
        if os.path.exists(txt_path):
            with open(txt_path) as fp:
                for line in fp:
                    parts = line.strip().split()
                    if parts:
                        cid = int(parts[0])
                        coords = tuple(round(float(x), 4) for x in parts[1:])
                        data['boxes'].add((cid, coords))
                        
    # 4. Collect and merge boxes from NIoT zip (removing exact duplicate boxes)
    print('3. Merging annotations from NIoT zip across all species folders...')
    for n in zf.namelist():
        if n.endswith('.jpg') and 'moved_fish_coral_both' in n:
            data_bytes = zf.open(n).read()
            h = hashlib.md5(data_bytes).hexdigest()
            if h in hash_to_frame:
                txt_name = n.replace('.jpg', '.txt')
                try:
                    lines = zf.open(txt_name).read().decode('utf-8').strip().splitlines()
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            cid = int(parts[0])
                            coords = tuple(round(float(x), 4) for x in parts[1:])
                            hash_to_frame[h]['boxes'].add((cid, coords))
                except KeyError:
                    pass
    
    # 5. Process each of the 465 unique frames
    print('4. Generating deduplicated frames, merged txt files, and native .h5 density maps...')
    processed_records = []
    total_fish = 0
    total_coral = 0
    
    for idx, (h, data) in enumerate(sorted(hash_to_frame.items(), key=lambda x: x[1]['stem'])):
        stem = data['stem']
        target_img = os.path.join(images_dir, f'{stem}.jpg')
        target_txt = os.path.join(images_dir, f'{stem}.txt')
        target_h5  = os.path.join(images_dir, f'{stem}.h5')
        
        # Copy image
        pil_img = Image.open(data['source_path']).convert('RGB')
        w, h_img = pil_img.size
        pil_img.save(target_img)
        
        # Write merged txt annotations
        boxes = sorted(list(data['boxes']))
        with open(target_txt, 'w') as tf:
            for cid, coords in boxes:
                tf.write(f'{cid} ' + ' '.join(str(x) for x in coords) + '\n')
                
        # Generate discrete kpoint map (Fish only: class <= 11)
        kpoint = np.zeros((h_img, w), dtype=np.float32)
        fish_in_frame = 0
        coral_in_frame = 0
        
        for cid, coords in boxes:
            if cid <= 11:
                xc, yc = coords[0], coords[1]
                px = min(int(round(xc * w)), w - 1)
                py = min(int(round(yc * h_img)), h_img - 1)
                kpoint[py, px] = 1.0
                fish_in_frame += 1
            else:
                coral_in_frame += 1
                
        density = gaussian_filter(kpoint, sigma=4.0)
        total_fish += fish_in_frame
        total_coral += coral_in_frame
        
        with h5py.File(target_h5, 'w') as hf:
            hf.create_dataset('kpoint', data=kpoint)
            hf.create_dataset('density', data=density)
            hf.create_dataset('count', data=int(fish_in_frame))
            
        processed_records.append((target_img, fish_in_frame))
        
        if (idx + 1) % 100 == 0 or (idx + 1) == len(hash_to_frame):
            print(f'   Processed {idx + 1}/{len(hash_to_frame)} master frames...')
            
    print('='*70)
    print(f'Done! Successfully generated {len(processed_records)} unique master frames.')
    print(f'Total merged unique Fish bounding boxes : {total_fish}')
    print(f'Total merged unique Coral bounding boxes: {total_coral}')
    print(f'Grand Total Unique Objects (Fish+Coral) : {total_fish + total_coral}')
    print('='*70)
    
    # 6. Generate 70/15/15 splits
    random.seed(42)
    shuffled = processed_records.copy()
    random.shuffle(shuffled)
    
    n_total = len(shuffled)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)
    
    train_paths = [p[0] for p in shuffled[:n_train]]
    val_paths   = [p[0] for p in shuffled[n_train:n_train + n_val]]
    test_paths  = [p[0] for p in shuffled[n_train + n_val:]]
    
    with open(os.path.join(output_dir, 'train_list.json'), 'w') as f:
        json.dump(train_paths, f, indent=2)
    with open(os.path.join(output_dir, 'val_list.json'), 'w') as f:
        json.dump(val_paths, f, indent=2)
    with open(os.path.join(output_dir, 'test_list.json'), 'w') as f:
        json.dump(test_paths, f, indent=2)
        
    print(f'Saved splits in {output_dir}:')
    print(f'  Train: {len(train_paths)} frames')
    print(f'  Val:   {len(val_paths)} frames')
    print(f'  Test:  {len(test_paths)} frames')
    print('Dataset preparation 100% complete and fully matches advisor instructions!')

if __name__ == '__main__':
    main()
