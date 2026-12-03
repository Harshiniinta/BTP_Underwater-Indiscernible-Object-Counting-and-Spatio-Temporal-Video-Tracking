import os
import glob
import json
import cv2
import numpy as np

def enhance_underwater_image(img_bgr):
    """
    Enhances underwater images using:
    1. Red-Channel Compensation (fixing water red-light attenuation)
    2. CLAHE in LAB color space (boosting local contrast of fish bodies)
    """
    img_float = img_bgr.astype(np.float32) / 255.0
    b, g, r = cv2.split(img_float)

    # Red Channel Compensation based on Green channel average
    g_mean = np.mean(g)
    r_mean = np.mean(r)
    r_comp = r + (g_mean - r_mean) * (1.0 - r) * g
    r_comp = np.clip(r_comp, 0, 1)

    comp_bgr = cv2.merge([b, g, r_comp])
    comp_uint8 = (comp_bgr * 255).astype(np.uint8)

    # Convert to LAB for CLAHE contrast enhancement on L channel
    lab = cv2.cvtColor(comp_uint8, cv2.COLOR_BGR2LAB)
    l, a, b_lab = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)

    lab_enhanced = cv2.merge([l_clahe, a, b_lab])
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    return enhanced_bgr

def main():
    src_dir = "/home/harshini/FCNet/FCNet/Combined_fish_frames"
    dst_dir = "/home/harshini/FCNet/FCNet/Combined_fish_frames_enhanced"
    os.makedirs(dst_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(src_dir, "*.jpg")))
    print(f"Found {len(img_paths)} images to enhance in {src_dir}")

    for idx, path in enumerate(img_paths):
        base_name = os.path.basename(path)
        out_img_path = os.path.join(dst_dir, base_name)
        
        # Read & Enhance Image
        img_bgr = cv2.imread(path)
        if img_bgr is not None:
            enhanced_bgr = enhance_underwater_image(img_bgr)
            cv2.imwrite(out_img_path, enhanced_bgr)
        
        # Link corresponding .h5 ground truth file
        h5_name = os.path.splitext(base_name)[0] + ".h5"
        h5_src = os.path.join(src_dir, h5_name)
        h5_dst = os.path.join(dst_dir, h5_name)
        
        if os.path.exists(h5_src) and not os.path.exists(h5_dst):
            os.symlink(h5_src, h5_dst)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(img_paths):
            print(f"Processed [{idx + 1}/{len(img_paths)}] images...")

    print("Image enhancement complete for Combined_fish_frames!")

    # Create enhanced split json files
    splits_dir = "/home/harshini/FCNet/FCNet/datasets"
    for split_name in ["fish_train_list.json", "fish_val_list.json", "fish_test_list.json"]:
        src_json = os.path.join(splits_dir, split_name)
        dst_json = os.path.join(splits_dir, split_name.replace(".json", "_enhanced.json"))
        
        with open(src_json, "r") as f:
            paths_list = json.load(f)
            
        enhanced_paths_list = [
            os.path.join(dst_dir, os.path.basename(p)) for p in paths_list
        ]
        
        with open(dst_json, "w") as f:
            json.dump(enhanced_paths_list, f, indent=2)
            
        print(f"Created {os.path.basename(dst_json)} ({len(enhanced_paths_list)} images)")

if __name__ == '__main__':
    main()
