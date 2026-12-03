import random
import os
from PIL import Image
import numpy as np
import h5py
import cv2

TRAIN_W = 1280
TRAIN_H = 720

def load_data(img_path, train=True):
    gt_path = img_path.replace('.jpg', '.h5')
    img = Image.open(img_path).convert('RGB')
    with h5py.File(gt_path, 'r') as gt_file:
        if 'density' in gt_file:
            target = np.asarray(gt_file['density'], dtype=np.float32)
        else:
            target = np.asarray(gt_file['kpoint'], dtype=np.float32)
        
    orig_count = float(target.sum())
    orig_W, orig_H = img.size
    
    if orig_W != TRAIN_W or orig_H != TRAIN_H:
        img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)
        target = cv2.resize(target, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_LINEAR)
        if orig_count > 0 and target.sum() > 0:
            target = target * (orig_count / target.sum())
            
    if train:
        ratio = 0.5
        crop_w, crop_h = int(TRAIN_W * ratio), int(TRAIN_H * ratio)
        if orig_count > 0:
            # Target-aware cropping: ensure the crop captures positive target instances
            pts = np.argwhere(target > 1e-4)
            if len(pts) > 0:
                pt = pts[random.randint(0, len(pts) - 1)]  # (y, x)
                dx = int(pt[1] - crop_w / 2) + random.randint(-40, 40)
                dy = int(pt[0] - crop_h / 2) + random.randint(-40, 40)
                dx = max(0, min(TRAIN_W - crop_w, dx))
                dy = max(0, min(TRAIN_H - crop_h, dy))
            else:
                dx = random.randint(0, TRAIN_W - crop_w)
                dy = random.randint(0, TRAIN_H - crop_h)
        else:
            dx = random.randint(0, TRAIN_W - crop_w)
            dy = random.randint(0, TRAIN_H - crop_h)
        img = img.crop((dx, dy, dx + crop_w, dy + crop_h))
        target = target[dy:dy + crop_h, dx:dx + crop_w]
        if random.random() > 0.5:
            target = np.fliplr(target)
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            
    # Scale to 1/8 output feature resolution (90x160 for 720x1280)
    out_w, out_h = int(target.shape[1] / 8), int(target.shape[0] / 8)
    sub_count = float(target.sum())
    target_out = cv2.resize(target, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    if sub_count > 0 and target_out.sum() > 0:
        target_out = target_out * (sub_count / target_out.sum())
    else:
        target_out = np.maximum(target_out, 0.0)
        
    return img, target_out
