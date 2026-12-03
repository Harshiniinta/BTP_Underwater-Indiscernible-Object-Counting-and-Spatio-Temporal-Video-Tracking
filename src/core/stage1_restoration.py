#!/usr/bin/env python3
"""
stage1_restoration.py
=====================
Stage 1 of Post-Midsem 4-Stage Pipeline:
Quality-Gated Underwater Optical Restoration (Red Channel Compensation + CIE L*a*b* CLAHE).

Addresses the pre-midsem finding that unconditional CLAHE improves murky water (Combined Fish
NAE -22.0%) but over-sharpens clean water (FCNet MAE 3.81 -> 4.70).
"""

import cv2
import numpy as np
from PIL import Image


def compute_underwater_degradation_index(img_rgb_float):
    """
    Computes red-channel attenuation (mean_G - mean_R) and luminance std
    to gate optical enhancement selectively on murky/attenuated frames.
    """
    r_mean = float(np.mean(img_rgb_float[:, :, 0]))
    g_mean = float(np.mean(img_rgb_float[:, :, 1]))
    b_mean = float(np.mean(img_rgb_float[:, :, 2]))
    red_deficit = max(g_mean, b_mean) - r_mean
    lum_std = float(np.std(0.299 * img_rgb_float[:, :, 0] + 0.587 * img_rgb_float[:, :, 1] + 0.114 * img_rgb_float[:, :, 2]))
    return red_deficit, lum_std


def restore_underwater_image(pil_img, alpha_red=1.0, clip_limit=2.0, tile_grid=(8, 8), gated=True):
    """
    Applies Stage 1 Optical Restoration:
      1. Red Channel Compensation: I_R'(x) = I_R(x) + alpha * (mean_G - mean_R) * (1 - I_R(x)) * I_G(x)
      2. CIE L*a*b* CLAHE on L* channel (8x8 tiles, clip limit 2.0)
    If gated=True, dynamically scales enhancement strength based on water turbidity/red attenuation.
    """
    img_np = np.asarray(pil_img, dtype=np.float32) / 255.0
    red_deficit, lum_std = compute_underwater_degradation_index(img_np)

    if gated:
        # Clean water with balanced channels and high contrast -> bypass or light blend
        if red_deficit < 0.04 and lum_std > 0.18:
            return pil_img
        blend_weight = float(np.clip((red_deficit - 0.02) / 0.12, 0.25, 1.0))
    else:
        blend_weight = 1.0

    # Step 1: Red Channel Compensation
    r = img_np[:, :, 0]
    g = img_np[:, :, 1]
    b = img_np[:, :, 2]
    r_mean, g_mean = np.mean(r), np.mean(g)
    if g_mean > r_mean:
        r_comp = np.clip(r + alpha_red * (g_mean - r_mean) * (1.0 - r) * g, 0.0, 1.0)
    else:
        r_comp = r

    comp_rgb = np.stack([r_comp, g, b], axis=-1)
    comp_u8 = np.clip(comp_rgb * 255.0, 0, 255).astype(np.uint8)

    # Step 2: CIE L*a*b* CLAHE on L* channel
    lab = cv2.cvtColor(comp_u8, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_clahe = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_clahe, a_chan, b_chan))
    restored_u8 = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    if blend_weight < 1.0:
        orig_u8 = np.asarray(pil_img, dtype=np.uint8)
        restored_u8 = np.clip(
            blend_weight * restored_u8.astype(np.float32) + (1.0 - blend_weight) * orig_u8.astype(np.float32),
            0, 255
        ).astype(np.uint8)

    return Image.fromarray(restored_u8)
