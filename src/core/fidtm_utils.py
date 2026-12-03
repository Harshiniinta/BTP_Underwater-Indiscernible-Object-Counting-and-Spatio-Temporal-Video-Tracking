#!/usr/bin/env python3
"""
fidtm_utils.py
==============
Stages 2 & 3 of the Post-Midsem 4-Stage Pipeline:
  - Stage 2: Focal Inverse Distance Transform Map (FIDTM) ground-truth generation
             M(x, y) = 1 / (d(x, y)^(alpha * d(x, y) + beta) + 1), alpha=0.02, beta=0.75
             and Local Structural Similarity (I-SSIM) Loss for sharp peak preservation.
  - Stage 3: Local Maxima Detection Strategy (LMDS) using 3x3 Max-Pooling NMS +
             Adaptive Thresholding + Minimum Inter-Peak Distance Suppression for discrete
             fish centroid extraction and Hungarian F1 localization evaluation.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment


def extract_gt_points_from_kpoint(kpoint, target_w=None, target_h=None):
    """
    Extracts list of (x, y) fish centroids from a binary kpoint matrix.
    Optionally scales coordinates from kpoint's (H, W) to (target_w, target_h).
    """
    orig_h, orig_w = kpoint.shape
    ys, xs = np.where(kpoint > 0.5)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=-1)
    if target_w is not None and target_h is not None:
        pts[:, 0] = pts[:, 0] * (float(target_w) / float(orig_w))
        pts[:, 1] = pts[:, 1] * (float(target_h) / float(orig_h))
    return pts


def generate_fidtm_from_points(pts_xy, out_h, out_w, alpha=0.02, beta=0.75, scale_to_full=2.5):
    """
    Generates an exact Focal Inverse Distance Transform Map (FIDTM) on an (out_h, out_w) grid:
        M(x, y) = 1 / (d(x, y)^(alpha * d(x, y) + beta) + 1)
    where d(x, y) is the scaled Euclidean distance to the nearest fish center.
    At every fish center cell, d = 0 => M(x_p, y_p) = 1.0 strictly, decaying steeply to 0
    on background coral.
    On empty coral frames (len(pts_xy) == 0), returns an all-zero map.
    """
    if pts_xy is None or len(pts_xy) == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    grid_kpoint = np.zeros((out_h, out_w), dtype=np.uint8)
    valid_count = 0
    for x, y in pts_xy:
        gx = int(np.clip(round(x), 0, out_w - 1))
        gy = int(np.clip(round(y), 0, out_h - 1))
        grid_kpoint[gy, gx] = 1
        valid_count += 1

    if valid_count == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    dist_grid = distance_transform_edt(grid_kpoint == 0).astype(np.float32) * float(scale_to_full)
    exponent = alpha * dist_grid + beta
    fidtm = 1.0 / (np.power(dist_grid, exponent) + 1.0)
    # Suppress distant background tail below 0.02 to keep coral background clean
    fidtm[fidtm < 0.02] = 0.0
    return fidtm.astype(np.float32)


class ISSIMLoss(nn.Module):
    """
    Local Structural Similarity (I-SSIM) Loss (Stage 2) to enforce sharp peak gradients
    and prevent flat Gaussian-like blurring around fish centroids.
    """
    def __init__(self, window_size=5, C1=0.01 ** 2, C2=0.03 ** 2):
        super(ISSIMLoss, self).__init__()
        self.window_size = window_size
        self.pad = window_size // 2
        self.C1 = C1
        self.C2 = C2

    def forward(self, pred, target, fg_weight_mask=None):
        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
        if target.dim() == 3:
            target = target.unsqueeze(1)

        mu_x = F.avg_pool2d(pred, self.window_size, stride=1, padding=self.pad)
        mu_y = F.avg_pool2d(target, self.window_size, stride=1, padding=self.pad)

        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.avg_pool2d(pred * pred, self.window_size, stride=1, padding=self.pad) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(target * target, self.window_size, stride=1, padding=self.pad) - mu_y_sq
        sigma_xy = F.avg_pool2d(pred * target, self.window_size, stride=1, padding=self.pad) - mu_xy

        ssim_map = ((2.0 * mu_xy + self.C1) * (2.0 * sigma_xy + self.C2)) / (
            (mu_x_sq + mu_y_sq + self.C1) * (sigma_x_sq + sigma_y_sq + self.C2) + 1e-8
        )
        loss_map = torch.clamp(1.0 - ssim_map, min=0.0, max=2.0)
        if fg_weight_mask is not None:
            if fg_weight_mask.dim() == 3:
                fg_weight_mask = fg_weight_mask.unsqueeze(1)
            return (loss_map * fg_weight_mask).mean()
        return loss_map.mean()


def lmds_extract_centroids(
    fidt_map,
    tau_high=0.45,
    tau_low_abs=0.25,
    adaptive_ratio=100.0 / 255.0,
    nms_kernel=3,
    min_dist_px=18.0,
    scale_x=8.0,
    scale_y=8.0,
):
    """
    Stage 3: Local Maxima Detection Strategy (LMDS).
      1. 3x3 Max-Pooling Non-Maximum Suppression (NMS)
      2. Coral Noise Gate: If max activation in frame < 0.40, frame is pure background.
      3. Greedy spatial radius suppression (min_dist_px) to prevent multiple peaks on a single
         large fish body while preserving closely schooling fish.
      4. Partitions extracted peaks into D_high (s_i >= tau_high) and D_low (tau_low <= s_i < tau_high)
         for Stage 4 Two-Stage BYTE association.
    """
    if isinstance(fidt_map, np.ndarray):
        t_map = torch.from_numpy(fidt_map).float()
    else:
        t_map = fidt_map.detach().cpu().float()

    if t_map.dim() == 2:
        t_map = t_map.unsqueeze(0).unsqueeze(0)
    elif t_map.dim() == 3:
        t_map = t_map.unsqueeze(0)

    max_val = float(t_map.max().item())

    # Coral Noise Floor: suppress pure coral frames from triggering false detections
    coral_floor = max(0.40, float(tau_low_abs))
    if max_val < coral_floor:
        empty = np.zeros((0, 3), dtype=np.float32)
        return {
            "all": empty,
            "high": empty,
            "low": empty,
            "count_high": 0,
            "count_all": 0,
            "tau_low_used": coral_floor,
        }

    tau_low = max(float(tau_low_abs), min(0.35, float(adaptive_ratio) * max_val))

    pad = nms_kernel // 2
    pooled = F.max_pool2d(t_map, kernel_size=nms_kernel, stride=1, padding=pad)
    keep = (t_map == pooled) & (t_map >= tau_low)

    ys, xs = torch.where(keep[0, 0])
    scores = t_map[0, 0, ys, xs].numpy()
    xs_px = (xs.numpy().astype(np.float32) + 0.5) * float(scale_x)
    ys_px = (ys.numpy().astype(np.float32) + 0.5) * float(scale_y)

    # Sort descending by confidence score
    order = np.argsort(-scores)
    candidates = np.stack([xs_px[order], ys_px[order], scores[order]], axis=-1).astype(np.float32)

    # Greedy minimum-distance suppression to prevent duplicate peaks along one fish body
    if min_dist_px > 0 and len(candidates) > 1:
        kept_indices = []
        for idx in range(len(candidates)):
            if len(kept_indices) == 0:
                kept_indices.append(idx)
            else:
                kept_pts = candidates[kept_indices, :2]
                dists = np.linalg.norm(kept_pts - candidates[idx, :2], axis=-1)
                if np.all(dists >= min_dist_px):
                    kept_indices.append(idx)
        all_dets = candidates[kept_indices]
    else:
        all_dets = candidates

    high_mask = all_dets[:, 2] >= tau_high
    low_mask = (all_dets[:, 2] >= tau_low) & (all_dets[:, 2] < tau_high)

    d_high = all_dets[high_mask]
    d_low = all_dets[low_mask]

    return {
        "all": all_dets,
        "high": d_high,
        "low": d_low,
        "count_high": int(len(d_high)),
        "count_all": int(len(all_dets)),
        "tau_low_used": float(tau_low),
    }


def evaluate_point_localization(pred_xy, gt_xy, dist_thresh=35.0):
    """
    Matches predicted centroids (N, 2) against ground-truth centroids (M, 2)
    using the Hungarian algorithm within Euclidean distance threshold `dist_thresh`.
    Returns (tp, fp, fn) counts for dataset-wide Precision, Recall, and F1 calculation.
    """
    n_pred = len(pred_xy)
    n_gt = len(gt_xy)
    if n_pred == 0 and n_gt == 0:
        return 0, 0, 0
    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0

    diff = pred_xy[:, None, :2] - gt_xy[None, :, :2]
    dist_matrix = np.linalg.norm(diff, axis=-1)

    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    tp = 0
    for r, c in zip(row_ind, col_ind):
        if dist_matrix[r, c] <= dist_thresh:
            tp += 1
    fp = n_pred - tp
    fn = n_gt - tp
    return int(tp), int(fp), int(fn)
