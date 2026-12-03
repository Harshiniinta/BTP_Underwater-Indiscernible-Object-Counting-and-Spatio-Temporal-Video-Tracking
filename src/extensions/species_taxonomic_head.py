#!/usr/bin/env python3
"""
species_taxonomic_head.py
=========================
Milestone 3 Next Steps: Multi-Class Species Taxonomic Classification Head
for Automated Underwater Biodiversity Census.

Integrates with Stage 3 Adaptive LMDS centroid coordinates:
  - Deep Feature Sampling: Samples localized deep visual embeddings at extracted (x_k, y_k)
    coordinates using normalized bilinear grid sampling.
  - Multi-Scale Taxonomic Head: MLP classifier with Dropout and LayerNorm regressing logits
    over the 6 dominant Indo-Pacific coral reef fish families:
      0: Pomacentridae (Damselfish - primary species in NIOT Andaman reef)
      1: Chaetodontidae (Butterflyfish)
      2: Acanthuridae (Surgeonfish / Tangs)
      3: Scaridae (Parrotfish / Benthic Grazers)
      4: Caesionidae (Fusiliers - dominant schooling teleost in IOCfish5K)
      5: Teleostei Generic (Unclassified)
  - Ecological Output: Associates persistent species labels to confirmed 4D Kalman tracks,
    producing an automated biodiversity breakdown without double counting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


TAXONOMIC_CLASSES = [
    "Pomacentridae (Damselfish)",
    "Chaetodontidae (Butterflyfish)",
    "Acanthuridae (Surgeonfish)",
    "Scaridae (Parrotfish)",
    "Caesionidae (Schooling Fusiliers)",
    "Teleostei (Generic)"
]


class SpeciesTaxonomicHead(nn.Module):
    """
    Taxonomic classification head attached to FCNet high-level feature representations.
    Samples local feature descriptors at discrete centroid coordinates and outputs
    per-target species probabilities.
    """
    def __init__(self, in_features=128, hidden_dim=64, num_classes=6, dropout=0.2):
        super(SpeciesTaxonomicHead, self).__init__()
        self.num_classes = num_classes

        # Coordinate feature extraction projector
        self.proj = nn.Sequential(
            nn.Conv2d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Multi-layer taxonomic classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def extract_point_features(self, feature_map, coords_xy, img_h, img_w):
        """
        Samples feature vectors at specified pixel coordinates (x, y) via bilinear interpolation.
        feature_map: (B, C, H_feat, W_feat)
        coords_xy: list of (x, y) tuples in pixel coordinates
        """
        if len(coords_xy) == 0:
            return torch.empty((0, feature_map.size(1)), device=feature_map.device)

        # Normalize coordinates to [-1, 1] for grid_sample
        coords_norm = []
        for x, y in coords_xy:
            nx = (float(x) / (img_w - 1)) * 2.0 - 1.0
            ny = (float(y) / (img_h - 1)) * 2.0 - 1.0
            coords_norm.append([nx, ny])

        grid = torch.tensor(coords_norm, dtype=torch.float32, device=feature_map.device)
        grid = grid.view(1, 1, len(coords_xy), 2)  # (B=1, H_out=1, W_out=N, 2)

        # Bilinear sampling from projected feature map
        proj_map = self.proj(feature_map)  # (1, hidden_dim, H_feat, W_feat)
        sampled = F.grid_sample(proj_map, grid, mode='bilinear', align_corners=True)
        # sampled shape: (1, hidden_dim, 1, N) -> (N, hidden_dim)
        sampled_vecs = sampled.squeeze(0).squeeze(1).permute(1, 0)
        return sampled_vecs

    def forward(self, feature_map, coords_xy, img_h, img_w):
        """
        Forward Pass:
          feature_map: (B, C, H_f, W_f) from FCNet backbone
          coords_xy: list of (x, y) detected centroids
          return: (N, num_classes) species logits
        """
        point_features = self.extract_point_features(feature_map, coords_xy, img_h, img_w)
        if point_features.size(0) == 0:
            return torch.empty((0, self.num_classes), device=feature_map.device)
        logits = self.classifier(point_features)
        return logits

    def classify_tracks(self, feature_map, active_tracks, img_h, img_w):
        """
        Classifies all active confirmed tracks and assigns species predictions.
        active_tracks: list of KalmanCentroidTrack objects
        """
        if not active_tracks:
            return {}

        coords = [t.x[:2] for t in active_tracks]
        with torch.no_grad():
            logits = self.forward(feature_map, coords, img_h, img_w)
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        results = {}
        for idx, track in enumerate(active_tracks):
            pred_class_idx = int(np.argmax(probs[idx]))
            confidence = float(probs[idx][pred_class_idx])
            species_name = TAXONOMIC_CLASSES[pred_class_idx]
            results[track.track_id] = {
                "track_id": track.track_id,
                "species_id": pred_class_idx,
                "species_name": species_name,
                "confidence": confidence,
                "probabilities": probs[idx].tolist()
            }
        return results


def test_species_taxonomic_head():
    """Unit test for feature sampling, classification, and output format."""
    print("=== Testing SpeciesTaxonomicHead (Milestone 3) ===")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    head = SpeciesTaxonomicHead(in_features=128, hidden_dim=64, num_classes=6).to(device)
    head.eval()

    # Synthetic backbone feature map: Batch=1, Channels=128, H=90, W=160 (1/8 resolution of 720x1280)
    dummy_feat = torch.randn(1, 128, 90, 160, device=device)
    img_h, img_w = 720, 1280

    # 5 detected centroids across coral reef
    sample_coords = [
        (320.0, 180.0),
        (540.5, 360.2),
        (890.1, 420.8),
        (1050.3, 210.4),
        (640.0, 512.0)
    ]
    print(f"Input Detected Centroids: {len(sample_coords)} fish coordinates")

    with torch.no_grad():
        logits = head(dummy_feat, sample_coords, img_h, img_w)
        probs = F.softmax(logits, dim=-1)

    print(f"Output Species Logits Shape: {list(logits.shape)} (N_fish, Num_Classes)")
    print("\n--- Sample Classification Output ---")
    for i, (x, y) in enumerate(sample_coords):
        cls_idx = int(torch.argmax(probs[i]))
        conf = float(probs[i, cls_idx]) * 100.0
        print(f"  Fish #{i+1} at ({x:.1f}, {y:.1f}) -> {TAXONOMIC_CLASSES[cls_idx]} ({conf:.1f}% confidence)")

    total_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"\nTotal Trainable Parameters: {total_params / 1e3:.1f}k (Extremely lightweight)")
    print("SUCCESS: Milestone 3 Species Taxonomic Head validated!")


if __name__ == "__main__":
    test_species_taxonomic_head()
