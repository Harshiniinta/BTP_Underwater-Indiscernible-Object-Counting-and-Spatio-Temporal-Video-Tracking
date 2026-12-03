import os
import json
import time
import h5py
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import FCNet

MODELS_CONFIG = [
    {
        "name": "FCNet Baseline (50 Epochs)",
        "dataset_type": "FCNet Original",
        "model_path": "./saved_models_fcnet/model_best.pth.tar",
        "test_json": "./datasets/density_test_list.json"
    },
    {
        "name": "FCNet Extended (100 Epochs)",
        "dataset_type": "FCNet Original",
        "model_path": "./saved_models_fcnet_100/model_best.pth.tar",
        "test_json": "./datasets/density_test_list.json"
    },
    {
        "name": "FCNet Enhanced (CLAHE + Red Comp)",
        "dataset_type": "FCNet Enhanced",
        "model_path": "./saved_models_fcnet_enhanced/model_best.pth.tar",
        "test_json": "./datasets/density_test_list_enhanced.json"
    },
    {
        "name": "Combined Fish Frames (Original 100 Epochs)",
        "dataset_type": "Combined Fish Original",
        "model_path": "./saved_models_fish_combined_100/model_best.pth.tar",
        "test_json": "./datasets/fish_test_list.json"
    },
    {
        "name": "Combined Fish Frames (Enhanced 100 Epochs)",
        "dataset_type": "Combined Fish Enhanced",
        "model_path": "./saved_models_fish_combined_enhanced/model_best.pth.tar",
        "test_json": "./datasets/fish_test_list_enhanced.json"
    }
]

def evaluate_model(config, device):
    name = config["name"]
    model_path = os.path.join("/home/harshini/FCNet/FCNet", config["model_path"])
    test_json = os.path.join("/home/harshini/FCNet/FCNet", config["test_json"])

    if not os.path.exists(model_path):
        return {"name": name, "status": "Model path not found", "mae": None, "rmse": None, "fps": None}

    if not os.path.exists(test_json):
        return {"name": name, "status": "Test json not found", "mae": None, "rmse": None, "fps": None}

    with open(test_json, 'r') as f:
        img_paths = json.load(f)

    model = FCNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    mae = 0.0
    mse = 0.0
    latencies = []

    with torch.no_grad():
        for path in img_paths:
            t0 = time.time()
            img = Image.open(path).convert('RGB')
            tensor = transform(img).unsqueeze(0).to(device)
            output = model(tensor, "test")
            pred_count = float(output.cpu().numpy().sum())
            t1 = time.time()
            latencies.append(t1 - t0)

            h5_path = os.path.splitext(path)[0] + '.h5'
            gt_count = 0.0
            if os.path.exists(h5_path):
                with h5py.File(h5_path, 'r') as hf:
                    if 'density' in hf:
                        gt_count = float(np.asarray(hf['density']).sum())
                    elif 'kpoint' in hf:
                        gt_count = float(np.asarray(hf['kpoint']).sum())
                    elif 'count' in hf:
                        gt_count = float(hf['count'][()])

            err = abs(pred_count - gt_count)
            mae += err
            mse += err ** 2
            del img, tensor, output

    n = len(img_paths)
    final_mae = mae / n
    final_rmse = (mse / n) ** 0.5
    avg_latency = np.mean(latencies) * 1000
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0

    epoch_trained = checkpoint.get('epoch', 'N/A')
    val_mae = checkpoint.get('best_prec1', None)

    return {
        "name": name,
        "status": "Success",
        "epoch": epoch_trained,
        "val_mae": val_mae,
        "test_mae": final_mae,
        "test_rmse": final_rmse,
        "latency_ms": avg_latency,
        "fps": fps,
        "num_test_samples": n
    }

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating all models on device: {device}\n")

    results = []
    for cfg in MODELS_CONFIG:
        print(f"Evaluating: {cfg['name']}...")
        res = evaluate_model(cfg, device)
        results.append(res)

    print("\n" + "="*85)
    print(f"{'Model Description':<42} {'Epoch':<7} {'Val MAE':<10} {'Test MAE':<10} {'Test RMSE':<10} {'FPS':<7}")
    print("="*85)
    for r in results:
        if r["status"] == "Success":
            val_str = f"{r['val_mae']:.3f}" if r['val_mae'] is not None else "N/A"
            print(f"{r['name']:<42} {str(r['epoch']):<7} {val_str:<10} {r['test_mae']:<10.3f} {r['test_rmse']:<10.3f} {r['fps']:<7.1f}")
        else:
            print(f"{r['name']:<42} {r['status']}")
    print("="*85)

    with open("/home/harshini/FCNet/FCNet/evaluation_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to evaluation_summary.json!")

if __name__ == '__main__':
    main()
