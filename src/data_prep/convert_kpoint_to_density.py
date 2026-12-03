"""
Convert existing kpoint annotations in h5 files to Gaussian-filtered density maps.
This does the same thing as Json_to_density.py but works with the existing h5 dataset format.
Adds a 'density' key with Gaussian-filtered density map to each h5 file.
"""
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter
import os
import glob

dataset_dir = "/Users/harshiniinta/Desktop/FCNet/FCNet/datasets/dataset"

h5_files = sorted(glob.glob(os.path.join(dataset_dir, "*.h5")))
print(f"Found {len(h5_files)} h5 files")

for i, h5_path in enumerate(h5_files):
    with h5py.File(h5_path, "r+") as hf:
        if "density" in hf:
            continue  # already processed

        kpoint = np.asarray(hf["kpoint"], dtype=np.float64)
        density = gaussian_filter(kpoint, sigma=4)
        hf.create_dataset("density", data=density)

    if (i + 1) % 200 == 0 or (i + 1) == len(h5_files):
        print(f"Processed {i + 1}/{len(h5_files)}")

print("Done! All h5 files now have 'density' key.")
