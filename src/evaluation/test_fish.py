import h5py
import numpy as np
import os
import json
import time
import argparse
from PIL import Image
import torch
from torchvision import transforms

from model import FCNet

parser = argparse.ArgumentParser(description='Evaluate FCNet on Fish Test Set')
parser.add_argument('--test_json', type=str, default='./datasets/density_test_list.json', help='path to test json')
parser.add_argument('--model_path', type=str, default='./saved_models_fish/model_best.pth.tar', help='path to checkpoint')
parser.add_argument('--gpu', type=int, default=7, help='GPU device ID to use')

def main():
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on {device} (Physical GPU {args.gpu})")

    with open(args.test_json, 'r') as f:
        img_paths = json.load(f)

    print(f"Loaded {len(img_paths)} test images from {args.test_json}")

    model = FCNet().to(device)
    if not os.path.exists(args.model_path):
        print(f"Checkpoint not found at {args.model_path}. Train the model first!")
        return

    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    mae = 0.0
    mse = 0.0
    latencies = []

    print(f"{'Image':<20} {'GT Count':<10} {'Pred Count':<12} {'Abs Error':<10}")
    print("-" * 55)

    with torch.no_grad():
        for path in img_paths:
            t0 = time.time()
            img = Image.open(path).convert('RGB')
            tensor = transform(img).unsqueeze(0).to(device)
            density = model(tensor, "test").cpu().numpy()
            pred_count = float(density.sum())
            t1 = time.time()
            latencies.append(t1 - t0)

            # Ground truth
            h5_path = os.path.splitext(path)[0] + '.h5'
            with h5py.File(h5_path, 'r') as hf:
                if 'density' in hf:
                    gt_count = float(np.asarray(hf['density']).sum())
                elif 'kpoint' in hf:
                    gt_count = float(np.asarray(hf['kpoint']).sum())
                else:
                    gt_count = float(hf['count'][()])

            err = abs(pred_count - gt_count)
            mae += err
            mse += err ** 2
            print(f"{os.path.basename(path):<20} {gt_count:<10.1f} {pred_count:<12.2f} {err:<10.2f}")

    n = len(img_paths)
    final_mae = mae / n
    final_rmse = (mse / n) ** 0.5
    avg_latency = np.mean(latencies) * 1000

    print("-" * 55)
    print(f"Overall MAE      : {final_mae:.3f}")
    print(f"Overall RMSE     : {final_rmse:.3f}")
    print(f"Average Latency  : {avg_latency:.1f} ms ({1000 / avg_latency:.1f} FPS)")

if __name__ == '__main__':
    main()
