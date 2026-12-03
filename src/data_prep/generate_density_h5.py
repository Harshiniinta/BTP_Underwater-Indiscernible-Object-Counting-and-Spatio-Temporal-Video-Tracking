import os
import glob
import argparse
import numpy as np
import h5py
from PIL import Image
from scipy.ndimage import gaussian_filter

def generate_density_maps(data_dir, sigma=4.0, overwrite=True):
    jpg_files = sorted(glob.glob(os.path.join(data_dir, "*.jpg")))
    print(f"Found {len(jpg_files)} images in {data_dir}")
    
    if len(jpg_files) == 0:
        print("No images found. Please check data directory.")
        return

    total_images = len(jpg_files)
    annotated_count = 0
    zero_count = 0
    total_fish = 0
    max_fish = 0

    for idx, img_path in enumerate(jpg_files):
        h5_path = os.path.splitext(img_path)[0] + ".h5"
        txt_path = os.path.splitext(img_path)[0] + ".txt"

        if not overwrite and os.path.exists(h5_path):
            continue

        # Get image dimensions
        with Image.open(img_path) as img:
            w, h = img.size

        # Create discrete density map (all zeros initially)
        kpoint = np.zeros((h, w), dtype=np.float32)
        fish_in_frame = 0

        # Read annotation if txt exists
        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                lines = [line.strip().split() for line in f if line.strip()]

            for parts in lines:
                if len(parts) >= 3:
                    # YOLO format: class_id x_center y_center width height
                    xc = float(parts[1])
                    yc = float(parts[2])
                    x = min(max(int(round(xc * w)), 0), w - 1)
                    y = min(max(int(round(yc * h)), 0), h - 1)
                    kpoint[y, x] += 1.0
                    fish_in_frame += 1

        if fish_in_frame > 0:
            annotated_count += 1
            total_fish += fish_in_frame
            if fish_in_frame > max_fish:
                max_fish = fish_in_frame
        else:
            zero_count += 1

        # Generate Gaussian filtered continuous density map
        density = gaussian_filter(kpoint, sigma=sigma)

        # Save to H5 file
        with h5py.File(h5_path, "w") as hf:
            hf.create_dataset("kpoint", data=kpoint, compression="gzip", compression_opts=4)
            hf.create_dataset("density", data=density, compression="gzip", compression_opts=4)
            hf.create_dataset("count", data=fish_in_frame)

        if (idx + 1) % 50 == 0 or (idx + 1) == total_images:
            print(f"[{idx + 1}/{total_images}] Processed {os.path.basename(img_path)} (Fish count: {fish_in_frame})")

    print("\n" + "=" * 50)
    print("SUMMARY OF DENSITY MAP GENERATION")
    print("=" * 50)
    print(f"Total images processed  : {total_images}")
    print(f"Frames with fish        : {annotated_count}")
    print(f"Frames without fish     : {zero_count}")
    print(f"Total fish annotated    : {total_fish}")
    print(f"Max fish in single frame: {max_fish}")
    print(f"Average fish per frame  : {total_fish / total_images:.2f}")
    print("All .h5 files successfully generated with 'kpoint' and 'density' datasets!")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate discrete and continuous density maps from YOLO annotations into H5")
    parser.add_argument("--data_dir", type=str, default="/home/harshini/FCNet/FCNet/Combined_fish_frames",
                        help="Directory containing .jpg and .txt files")
    parser.add_argument("--sigma", type=float, default=4.0, help="Gaussian filter sigma for continuous density map")
    parser.add_argument("--no_overwrite", action="store_true", help="Skip already generated .h5 files")
    args = parser.parse_args()

    generate_density_maps(args.data_dir, sigma=args.sigma, overwrite=not args.no_overwrite)
