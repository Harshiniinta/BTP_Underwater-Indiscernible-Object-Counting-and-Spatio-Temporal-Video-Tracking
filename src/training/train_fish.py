import sys
import os
import time
import argparse
import json
import warnings
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from model import FCNet
from utils import save_checkpoint, get_sep_loss
import dataset

parser = argparse.ArgumentParser(description='PyTorch FCNet Fish Density Training')
parser.add_argument('--train_json', type=str, default='./datasets/density_train_list.json', help='path to train json')
parser.add_argument('--val_json', type=str, default='./datasets/density_val_list.json', help='path to val json')
parser.add_argument('--test_json', type=str, default='./datasets/density_test_list.json', help='path to test json')
parser.add_argument('--output', type=str, default='./saved_models_fish/', help='output directory for checkpoints')
parser.add_argument('--epochs', type=int, default=50, help='number of training epochs')
parser.add_argument('--batch_size', type=int, default=4, help='batch size')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--decay', type=float, default=5e-4, help='weight decay')
parser.add_argument('--gpu', type=int, default=7, help='GPU device ID to use (default: 7 for free 80GB A100)')
parser.add_argument('--workers', type=int, default=4, help='number of data loading workers')
parser.add_argument('--print_freq', type=int, default=20, help='print frequency')
parser.add_argument('--pre', type=str, default=None, help='path to pretrained checkpoint')

class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def train(train_loader, model, criterion, optimizer, epoch, device, print_freq):
    losses = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    model.train()
    end = time.time()

    for i, (img, target, img_path) in enumerate(train_loader):
        data_time.update(time.time() - end)
        img = img.to(device)
        target = target.type(torch.FloatTensor).to(device)

        uu, zz, output = model(img, "train")
        output = output[:, 0, :, :]

        count_loss = criterion(output, target)
        
        # Spatially adapt background prototype feature to match feature map dimensions
        if zz.shape[2:] != uu.shape[2:]:
            zz_matched = F.interpolate(zz, size=(uu.shape[2], uu.shape[3]), mode='bilinear', align_corners=False)
        else:
            zz_matched = zz
            
        sep_loss = get_sep_loss(uu[0, :, :, :].unsqueeze(0), zz_matched)
        total_loss = count_loss + sep_loss

        losses.update(total_loss.item(), img.size(0))
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0 or (i + 1) == len(train_loader):
            print(f"Epoch: [{epoch + 1}][{i + 1}/{len(train_loader)}]  "
                  f"Time: {batch_time.val:.3f}s (avg: {batch_time.avg:.3f}s)  "
                  f"Total Loss: {losses.val:.4f} (avg: {losses.avg:.4f})  "
                  f"[Count Loss: {count_loss.item():.4f}, Sep Loss: {sep_loss.item():.4f}]")

def validate(val_loader, model, device):
    print("Evaluating on validation set...")
    model.eval()
    mae = 0.0
    mse = 0.0
    total_samples = len(val_loader)

    with torch.no_grad():
        for i, (img, target, img_path) in enumerate(val_loader):
            img = img.to(device)
            density = model(img, "val").data.cpu().numpy()
            pred_count = density.sum()
            gt_count = target.sum().item()
            err = abs(pred_count - gt_count)
            mae += err
            mse += err ** 2

    mae = mae / total_samples
    rmse = (mse / total_samples) ** 0.5
    print(f" * Validation MAE: {mae:.3f}, RMSE: {rmse:.3f}")
    return mae

def main():
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using GPU: {device} (Physical GPU {args.gpu})")

    os.makedirs(args.output, exist_ok=True)

    with open(args.train_json, 'r') as f:
        train_list = json.load(f)
    with open(args.val_json, 'r') as f:
        val_list = json.load(f)

    print(f"Loaded {len(train_list)} train images and {len(val_list)} val images.")

    model = FCNet()
    model = model.to(device)

    criterion = nn.MSELoss(reduction='sum').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)

    best_mae = 1e6
    start_epoch = 0

    if args.pre and os.path.isfile(args.pre):
        print(f"=> Loading checkpoint '{args.pre}'")
        checkpoint = torch.load(args.pre, map_location=device)
        start_epoch = checkpoint.get('epoch', 0)
        best_mae = checkpoint.get('best_prec1', 1e6)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"=> Loaded checkpoint '{args.pre}' (epoch {start_epoch})")

    train_loader = torch.utils.data.DataLoader(
        dataset.listDataset(train_list,
                            shuffle=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]),
                            train=True),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]),
                            train=False),
        batch_size=1,
        num_workers=0
    )

    for epoch in range(start_epoch, args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} (LR: {args.lr}) ---")
        train(train_loader, model, criterion, optimizer, epoch, device, args.print_freq)
        val_mae = validate(val_loader, model, device)

        is_best = val_mae < best_mae
        best_mae = min(val_mae, best_mae)

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_prec1': best_mae,
            'optimizer': optimizer.state_dict(),
        }, is_best, args.output, filename='checkpoint.pth.tar')
        print(f"Checkpoint saved to {args.output}. Current Best MAE: {best_mae:.3f}")

    print("\nTraining completed successfully!")

if __name__ == '__main__':
    main()
