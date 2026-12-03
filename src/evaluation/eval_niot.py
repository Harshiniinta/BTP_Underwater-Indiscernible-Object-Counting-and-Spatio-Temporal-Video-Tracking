"""
eval_niot.py
============
Evaluates FCNet on the full NIoT Fish-only dataset (all 461 frames).
Prints and saves: MAE, RMSE, NAE, Avg Fish/Img (GT), Avg Fish/Img (Pred), FPS.

Usage:
    python eval_niot.py --data_dir ./datasets/NIoT_fish_only/images \
                        --output ./saved_models_fish_combined_enhanced/ \
                        --save_path ./results_niot_full.txt
"""

import os
import glob
import time
import argparse
import numpy as np
import h5py
import torch
from PIL import Image
from torchvision import transforms
from model import FCNet

IM_NORM_MEAN = [0.485, 0.456, 0.406]
IM_NORM_STD  = [0.229, 0.224, 0.225]

def main():
    parser = argparse.ArgumentParser(description='Evaluate FCNet on NIoT full fish dataset')
    parser.add_argument('--data_dir', type=str, default='./datasets/NIoT_fish_only/images',
                        help='Directory containing all processed .jpg and .h5 files')
    parser.add_argument('--output', type=str, default='./saved_models_fish_combined_enhanced/',
                        help='Directory containing model_best.pth.tar checkpoint')
    parser.add_argument('--save_path', type=str, default='./results_niot_full.txt',
                        help='Path to save the final results')
    args = parser.parse_args()

    # --- Gather all image paths ---
    img_paths = sorted(glob.glob(os.path.join(args.data_dir, '*.jpg')))
    if len(img_paths) == 0:
        print(f"ERROR: No images found in {args.data_dir}")
        return
    print(f"Total frames to evaluate: {len(img_paths)}")

    # --- Load Model ---
    model = FCNet()
    model = model.cuda()
    ckpt_path = os.path.join(args.output, 'model_best.pth.tar')
    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    print("Model loaded successfully.")

    # --- Transform (resize to max 600px, normalize) ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IM_NORM_MEAN, std=IM_NORM_STD)
    ])

    def resize_to_max600(img):
        W, H = img.size
        if max(W, H) > 600:
            scale = 600.0 / max(W, H)
            new_W = 8 * int(W * scale / 8)
            new_H = 8 * int(H * scale / 8)
            img = img.resize((new_W, new_H), Image.BILINEAR)
        return img

    # --- Run Evaluation ---
    gt_counts   = []
    pred_counts = []
    t_start = time.time()

    with torch.no_grad():
        for i, img_path in enumerate(img_paths):
            # Load and resize image
            pil_img = Image.open(img_path).convert('RGB')
            pil_img = resize_to_max600(pil_img)
            img_tensor = transform(pil_img).unsqueeze(0).cuda()

            # Model prediction
            pred_density = model(img_tensor, 'test').data.cpu().numpy()
            pred_cnt = float(pred_density.sum())

            # Ground truth from .h5
            h5_path = img_path.replace('.jpg', '.h5')
            with h5py.File(h5_path, 'r') as hf:
                gt_density = np.asarray(hf['density'])
                gt_cnt = float(np.sum(gt_density))

            gt_counts.append(gt_cnt)
            pred_counts.append(pred_cnt)

            if (i + 1) % 100 == 0 or (i + 1) == len(img_paths):
                print(f"  Evaluated [{i+1}/{len(img_paths)}] | GT: {gt_cnt:.1f} | Pred: {pred_cnt:.2f}")

    total_time = time.time() - t_start

    # --- Compute Metrics ---
    gt   = np.array(gt_counts)
    pred = np.array(pred_counts)
    mae  = float(np.mean(np.abs(gt - pred)))
    rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))

    # NAE averaged over frames where GT > 0
    valid = gt > 0
    nae  = float(np.mean(np.abs(gt[valid] - pred[valid]) / gt[valid])) if valid.sum() > 0 else float('nan')

    fps = len(img_paths) / total_time
    avg_gt   = float(gt.mean())
    avg_pred = float(pred.mean())

    # --- Print Results ---
    result_str = (
        "\n" + "=" * 55 + "\n"
        "  RESULTS: FCNet on Full NIoT Fish Dataset (461 Frames)\n"
        + "=" * 55 + "\n"
        f"  Total Frames Evaluated : {len(img_paths)}\n"
        f"  Avg Fish / Img (GT)    : {avg_gt:.4f}\n"
        f"  Avg Fish / Img (Pred)  : {avg_pred:.4f}\n"
        f"  MAE                    : {mae:.4f}\n"
        f"  RMSE                   : {rmse:.4f}\n"
        f"  NAE                    : {nae:.4f}  ({nae*100:.1f}%)\n"
        f"  Inference Time         : {total_time/len(img_paths)*1000:.1f} ms/frame\n"
        f"  Inference Speed        : {fps:.2f} FPS\n"
        + "=" * 55
    )

    print(result_str)

    # --- Save Results ---
    with open(args.save_path, 'w') as f:
        f.write(result_str)
    print(f"\nResults saved to: {args.save_path}")

if __name__ == '__main__':
    main()
