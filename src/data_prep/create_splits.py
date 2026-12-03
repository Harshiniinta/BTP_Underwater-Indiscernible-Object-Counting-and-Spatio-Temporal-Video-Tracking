"""
Create train/val/test split JSON files for FCNet training.
Splits image paths into 70% train, 15% val, 15% test.
"""
import os
import json
import glob
import random

dataset_dir = "/Users/harshiniinta/Desktop/FCNet/FCNet/datasets/dataset"
output_dir = "/Users/harshiniinta/Desktop/FCNet/FCNet/datasets"

# Get all image paths
img_paths = sorted(glob.glob(os.path.join(dataset_dir, "*.jpg")))
print(f"Found {len(img_paths)} images")

# Shuffle with fixed seed for reproducibility
random.seed(42)
random.shuffle(img_paths)

# Split: 70% train, 15% val, 15% test
n = len(img_paths)
n_train = int(0.7 * n)
n_val = int(0.15 * n)

train_list = img_paths[:n_train]
val_list = img_paths[n_train:n_train + n_val]
test_list = img_paths[n_train + n_val:]

print(f"Train: {len(train_list)}, Val: {len(val_list)}, Test: {len(test_list)}")

os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(output_dir, "density_train_list.json"), "w") as f:
    json.dump(train_list, f, indent=2)

with open(os.path.join(output_dir, "density_val_list.json"), "w") as f:
    json.dump(val_list, f, indent=2)

with open(os.path.join(output_dir, "density_test_list.json"), "w") as f:
    json.dump(test_list, f, indent=2)

print("Done! Created density_train_list.json, density_val_list.json, density_test_list.json")
