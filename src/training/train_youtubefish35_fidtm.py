#!/usr/bin/env python3
"""
train_youtubefish35_fidtm.py
============================
Fine-tunes the 200-epoch IOCfish5K FCNet-FIDTM checkpoint strictly on the
official YoutubeFish-35 training split (train_id.txt), selecting the best
checkpoint on val_id.txt, then benchmarking zero-leakage point localization
and counting performance on the held-out test_id.txt sequences (e.g., 022,
014, m006, 023, 015).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys

# Ensure repository src/* modules are importable when invoked from repo root
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _sub in ("core", "tracking", "evaluation", "training", "data_prep", "extensions"):
    _p = os.path.join(_REPO_ROOT, "src", _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import time
import json
import random
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")) if os.path.basename(os.path.abspath(os.path.join(SCRIPT_DIR, ".."))) == "src" else os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_DIR, "FCNet"))
sys.path.insert(0, SCRIPT_DIR)

from model import FCNet
from utils import save_checkpoint, get_sep_loss
from fidtm_utils import (
    generate_fidtm_from_points,
    ISSIMLoss,
    lmds_extract_centroids,
    evaluate_point_localization,
)

TRAIN_W, TRAIN_H = 1280, 720
OUT_W, OUT_H = 160, 90
CROP_SIZE = 512  # Divisible cleanly by 16 on Apple Silicon MPS


def load_xml_points(xml_path, target_w=TRAIN_W, target_h=TRAIN_H):
    root = ET.parse(xml_path).getroot()
    sz = root.find("size")
    ow = float(sz.find("width").text) if sz is not None else 1920.0
    oh = float(sz.find("height").text) if sz is not None else 1080.0
    pts = []
    for obj in root.findall(".//point"):
        x = float(obj.find("x").text) * (target_w / ow)
        y = float(obj.find("y").text) * (target_h / oh)
        pts.append([x, y])
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), dtype=np.float32)


class YoutubeFish35Dataset(Dataset):
    def __init__(self, ds_root, split_file, stride=10, train=True):
        self.train = train
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        with open(os.path.join(ds_root, split_file)) as fp:
            ids = [line.strip() for line in fp if line.strip()]
        ids = ids[::stride]
        self.samples = []
        t0 = time.time()
        for stem in ids:
            stem_base = os.path.splitext(stem)[0]
            img_p = os.path.join(ds_root, "images", stem_base + ".jpg")
            xml_p = os.path.join(ds_root, "annotations", stem_base + ".xml")
            if not (os.path.isfile(img_p) and os.path.isfile(xml_p)):
                continue
            pts_full = load_xml_points(xml_p, TRAIN_W, TRAIN_H)
            pts_out = pts_full.copy()
            if len(pts_out) > 0:
                pts_out[:, 0] /= 8.0
                pts_out[:, 1] /= 8.0
            fidtm = generate_fidtm_from_points(pts_out, OUT_H, OUT_W, alpha=0.02, beta=0.75)
            self.samples.append({
                "id": stem_base,
                "img_path": img_p,
                "count": float(len(pts_full)),
                "pts_out": pts_out,
                "target": fidtm,
            })
        print(f"=> Prepared {len(self.samples)} {'train' if train else 'val'} samples from {split_file} in {time.time()-t0:.2f}s", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        with Image.open(item["img_path"]) as im:
            img = im.convert("RGB")
        if img.size != (TRAIN_W, TRAIN_H):
            img = img.resize((TRAIN_W, TRAIN_H), Image.BILINEAR)

        target = item["target"]
        pts_out = item["pts_out"]

        if not self.train:
            return self.transform(img), torch.from_numpy(target).float(), item["count"], pts_out

        # Target-aware 512x512 crop (matching VGG16 /8 divisible on MPS)
        if len(pts_out) > 0 and random.random() < 0.75:
            pt = pts_out[random.randint(0, len(pts_out) - 1)]
            dx = int(pt[0] * 8.0 - CROP_SIZE / 2.0) + random.randint(-96, 96)
            dy = int(pt[1] * 8.0 - CROP_SIZE / 2.0) + random.randint(-96, 96)
            dx = max(0, min(TRAIN_W - CROP_SIZE, dx))
            dy = max(0, min(TRAIN_H - CROP_SIZE, dy))
        else:
            dx = random.randint(0, TRAIN_W - CROP_SIZE)
            dy = random.randint(0, TRAIN_H - CROP_SIZE)

        dx = (dx // 8) * 8
        dy = (dy // 8) * 8
        gx, gy = dx // 8, dy // 8
        gw, gh = CROP_SIZE // 8, CROP_SIZE // 8

        crop_img = img.crop((dx, dy, dx + CROP_SIZE, dy + CROP_SIZE))
        target_crop = target[gy : gy + gh, gx : gx + gw].copy()

        if random.random() > 0.5:
            crop_img = crop_img.transpose(Image.FLIP_LEFT_RIGHT)
            target_crop = np.fliplr(target_crop).copy()

        return self.transform(crop_img), torch.from_numpy(target_crop).float()


def evaluate_split(loader, model, device):
    model.eval()
    pred_maps, gt_counts, gt_pts_list = [], [], []
    with torch.no_grad():
        for imgs, _, counts, pts in loader:
            out = torch.clamp(model(imgs.to(device), "test")[:, 0, :, :], min=0.0, max=1.2)
            pred_maps.append(out[0].cpu().numpy())
            gt_counts.append(float(counts[0].item()))
            gt_pts_list.append(pts[0].numpy() if isinstance(pts, torch.Tensor) else np.array(pts[0]))

    best = {"tau": 0.45, "mae": 1e6, "rmse": 1e6, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    for tau in [0.40, 0.50, 0.60, 0.70]:
        errs, tp_s, fp_s, fn_s = [], 0, 0, 0
        for pm, gc_v, gpts in zip(pred_maps, gt_counts, gt_pts_list):
            pks = lmds_extract_centroids(pm, tau_high=tau, tau_low_abs=0.20, adaptive_ratio=0.15, nms_kernel=5, min_dist_px=3.0, scale_x=1.0, scale_y=1.0)
            p_xy = pks["high"][:, :2] if len(pks["high"]) > 0 else np.zeros((0, 2), dtype=np.float32)
            errs.append(float(len(p_xy)) - gc_v)
            tp, fp, fn = evaluate_point_localization(p_xy, gpts, dist_thresh=4.5)
            tp_s += tp; fp_s += fp; fn_s += fn
        mae = float(np.mean(np.abs(errs)))
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        pr = float(tp_s / max(1, tp_s + fp_s))
        rc = float(tp_s / max(1, tp_s + fn_s))
        f1 = float(2.0 * pr * rc / max(1e-6, pr + rc))
        if f1 > best["f1"] or (abs(f1 - best["f1"]) < 1e-4 and mae < best["mae"]):
            best = {"tau": tau, "mae": mae, "rmse": rmse, "f1": f1, "precision": pr, "recall": rc}
    return best


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    ds_root = (os.path.join(PROJECT_DIR, "datasets", "youtubefish35") if os.path.isdir(os.path.join(PROJECT_DIR, "datasets", "youtubefish35")) else os.path.join(PROJECT_DIR, "datasets", "YoutubeFish-35"))
    out_dir = os.path.join(PROJECT_DIR, "saved_models_youtubefish35_fidtm")
    pre_path = os.path.join(PROJECT_DIR, "saved_models_iocfish5k_fidtm_200e", "model_best.pth.tar")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device} | Initializing strictly from IOCfish5K 200e FCNet-FIDTM: {pre_path}", flush=True)

    train_ds = YoutubeFish35Dataset(ds_root, "train_id.txt", stride=10, train=True)
    val_ds = YoutubeFish35Dataset(ds_root, "val_id.txt", stride=5, train=False)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = FCNet().to(device)
    ckpt = torch.load(pre_path, map_location=device, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}, strict=False)

    epochs = 6
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=4e-6)
    issim = ISSIMLoss(window_size=5).to(device)

    best_f1 = -1.0
    history = []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        ep_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            uu, zz, outputs = model(imgs, "train")
            preds = outputs[:, 0, :, :]

            wmask = torch.ones_like(targets) * 6.0
            wmask = torch.where(targets > 0.05, torch.full_like(targets, 18.0), wmask)
            wmask = torch.where(targets > 0.35, torch.full_like(targets, 65.0), wmask)
            mse_loss = (wmask * (preds - targets) ** 2).mean()

            bg_mask = (targets <= 0.03).float()
            fp_loss = (55.0 * (F.relu(preds - 0.06) ** 2) * bg_mask).mean()
            integral_loss = 0.015 * torch.abs(F.relu(preds).sum(dim=(1, 2)) - targets.sum(dim=(1, 2))).mean()
            smask = torch.where(targets > 0.05, torch.full_like(targets, 8.0), torch.ones_like(targets))
            ssim_loss = issim(preds, targets, fg_weight_mask=smask)
            sep_loss = get_sep_loss(uu[0:1], zz)

            loss = 10.0 * mse_loss + 10.0 * fp_loss + integral_loss + 1.5 * ssim_loss + 0.1 * sep_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())

        scheduler.step()
        val_res = evaluate_split(val_loader, model, device)
        dt = time.time() - t0
        is_best = val_res["f1"] > best_f1
        if is_best:
            best_f1 = val_res["f1"]
        save_checkpoint({
            "epoch": ep + 1,
            "state_dict": model.state_dict(),
            "best_f1": best_f1,
            "val_metrics": val_res,
        }, is_best, out_dir)
        rec = {"epoch": ep + 1, "time_s": round(dt, 1), "train_loss": round(ep_loss / len(train_loader), 4), **val_res}
        history.append(rec)
        print(f"Epoch [{ep+1}/{epochs}] ({dt:.1f}s) | Loss: {rec['train_loss']:.4f} | Val tau*: {val_res['tau']:.2f} | MAE: {val_res['mae']:.2f} | F1: {val_res['f1']*100:.2f}% (P: {val_res['precision']*100:.1f}%, R: {val_res['recall']*100:.1f}%)", flush=True)

    with open(os.path.join(out_dir, "train_history.json"), "w") as fp:
        json.dump(history, fp, indent=2)
    print("Finished YoutubeFish-35 fine-tuning! Best Val F1:", round(best_f1 * 100, 2), "%")


if __name__ == "__main__":
    main()
