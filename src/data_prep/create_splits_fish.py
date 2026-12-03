import os
import json
import glob
import random

dataset_dir = "/home/harshini/FCNet/FCNet/Combined_fish_frames"
output_dir = "/home/harshini/FCNet/FCNet/datasets"

img_paths = sorted(glob.glob(os.path.join(dataset_dir, "*.jpg")))
valid_img_paths = [p for p in img_paths if os.path.exists(os.path.splitext(p)[0] + ".h5")]
print(f"Found {len(valid_img_paths)} valid images with .h5 ground truths")

random.seed(42)
random.shuffle(valid_img_paths)

n = len(valid_img_paths)
n_train = int(0.70 * n)
n_val = int(0.15 * n)

train_list = valid_img_paths[:n_train]
val_list = valid_img_paths[n_train:n_train + n_val]
test_list = valid_img_paths[n_train + n_val:]

print(f"Splits -> Train: {len(train_list)}, Val: {len(val_list)}, Test: {len(test_list)}")

os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(output_dir, "fish_train_list.json"), "w") as f:
    json.dump(train_list, f, indent=2)

with open(os.path.join(output_dir, "fish_val_list.json"), "w") as f:
    json.dump(val_list, f, indent=2)

with open(os.path.join(output_dir, "fish_test_list.json"), "w") as f:
    json.dump(test_list, f, indent=2)

print("Successfully created fish_train_list.json, fish_val_list.json, and fish_test_list.json!")
