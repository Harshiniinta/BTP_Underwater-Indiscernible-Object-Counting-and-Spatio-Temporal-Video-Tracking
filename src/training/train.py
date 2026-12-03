import sys
import os
import h5py
import warnings

from model import FCNet

from utils import save_checkpoint, gt_orth_loss, gt_sim_loss, get_sep_loss,get_sim_loss

import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision import datasets, transforms

import numpy as np
import argparse
import json
import cv2
import dataset
import time
import signal
signal.signal(signal.SIGHUP, signal.SIG_IGN)
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')
print(f"Using device: {DEVICE}")

parser = argparse.ArgumentParser(description='PyTorch FCNet')

parser.add_argument('--train_json', type=str, default='./datasets/density_train_list.json', metavar='TRAIN',
                    help='path to train json')

parser.add_argument('--val_json', type=str, default='./datasets/density_val_list.json', metavar='VAL',
                    help='path to val json')

parser.add_argument('--test_json', type=str, default='./datasets/density_test_list.json', metavar='TEST',
                    help='path to test json')

parser.add_argument('--output', type=str, default="./saved_modelss/", metavar='VAL',
                    help='path output')

parser.add_argument('--pre', '-p', metavar='PRETRAINED', default=None, type=str,
                    help='path to the pretrained model')

parser.add_argument('--best', '-b', metavar='PRETRAINED', default=None, type=str,
                    help='path to the pretrained model')

parser.add_argument('--initial', '-i', metavar='PRETRAINED', default=None, type=int,
                    help='initial start epoch')
parser.add_argument('--epochs', type=int, default=100,
                    help='number of total epochs to run (default: 100)')
parser.add_argument('--batch_size', type=int, default=1,
                    help='batch size for training (default: 1)')
parser.add_argument('--lr', type=float, default=2e-5,
                    help='learning rate (default: 2e-5)')
tf = open("image_class.json", "r")
class_dict = json.load(tf)

def main():
    global args, best_prec1

    best_prec1 = 1e6
    args = parser.parse_args()
    args.decay = 5 * 1e-4
    if args.initial is not None:
        args.start_epoch = args.initial
    else:
        args.start_epoch = 0
    args.workers = 2
    args.seed = int(time.time())
    args.print_freq = 50
    os.makedirs(args.output, exist_ok=True)

    with open(args.train_json, 'r') as outfile:
        train_list = json.load(outfile)

    # Balance positive (fish) and negative (coral) frames
    pos_samples = []
    neg_samples = []
    for p in train_list:
        h5_p = p.replace('.jpg', '.h5')
        if os.path.exists(h5_p):
            try:
                with h5py.File(h5_p, 'r') as hf:
                    if 'density' in hf and float(np.asarray(hf['density']).sum()) > 0:
                        pos_samples.append(p)
                    elif 'kpoint' in hf and float(np.asarray(hf['kpoint']).sum()) > 0:
                        pos_samples.append(p)
                    else:
                        neg_samples.append(p)
            except Exception:
                neg_samples.append(p)
        else:
            neg_samples.append(p)

    if len(pos_samples) > 0 and len(neg_samples) > len(pos_samples):
        multiplier = max(1, len(neg_samples) // len(pos_samples))
        train_list = (pos_samples * multiplier) + neg_samples
        print(f"=> Balanced training set: {len(pos_samples)*multiplier} positive / {len(neg_samples)} negative frames (Total: {len(train_list)})")

    with open(args.val_json, 'r') as outfile:
        val_list = json.load(outfile)

    torch.manual_seed(args.seed)

    model = FCNet()

    model = model.to(DEVICE)

    criterion = nn.MSELoss(reduction='sum').to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), args.lr,
                                 weight_decay=args.decay)


    ###########
    if args.best:
        print("=> loading best checkpoint '{}'".format(args.best))

        checkpoint = torch.load(os.path.join(args.output, 'model_best.pth.tar'))

        model.load_state_dict(checkpoint['state_dict'])

        best_prec1 = validate(val_list, model, criterion)

        print(' * best MAE {mae:.3f} '
              .format(mae=best_prec1))

    if args.pre:
        if os.path.isfile(args.pre):
            print("=> loading pretrained weights from '{}'".format(args.pre))
            checkpoint = torch.load(args.pre)
            model.load_state_dict(checkpoint['state_dict'])
            if args.initial is not None:
                args.start_epoch = args.initial
                best_prec1 = checkpoint.get('best_prec1', 1e6)
            else:
                args.start_epoch = 0
                best_prec1 = 1e6
            print("=> successfully initialized weights, starting fine-tuning from epoch {}".format(args.start_epoch))
        else:
            print("=> no checkpoint found at '{}'".format(args.pre))

    for epoch in range(args.start_epoch, args.epochs):
        train(train_list, model, criterion, optimizer, epoch)

        prec1, avg_pred = validate(val_list, model, criterion)

        # Only select as best model if it maintains valid fish detection (avg_pred > 0.5)
        is_best = (prec1 < best_prec1) and (avg_pred > 0.5)

        if is_best:
            best_prec1 = prec1
            print(' * New Best Checkpoint! MAE={mae:.3f}, Avg Pred={pred:.2f} '
                  .format(mae=best_prec1, pred=avg_pred))
        else:
            print(' * Current Best MAE {mae:.3f} '
                  .format(mae=best_prec1))

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_prec1': best_prec1,
            'optimizer': optimizer.state_dict(),
        }, is_best, args.output, filename='checkpoint.pth.tar')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print('Train process finished')


def train(train_list, model, criterion, optimizer, epoch):
    losses = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    train_loader = torch.utils.data.DataLoader(
        dataset.listDataset(train_list,
                            shuffle=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                            std=[0.229, 0.224, 0.225]),
                            ]),
                            train=True,
                            seen=model.seen,
                            batch_size=args.batch_size,
                            num_workers=args.workers),
        batch_size=args.batch_size)

    print('epoch %d, processed %d samples, lr %.10f' % (epoch, epoch * len(train_loader.dataset), args.lr))

    model.train()
    end = time.time()

    for i, (img, target, img_path) in enumerate(train_loader):
        data_time.update(time.time() - end)
        img = img.to(DEVICE)
        img = Variable(img)
        uu, zz, output = model(img, "train")
        output = output[:,0,:,:]

        target = target.type(torch.FloatTensor).to(DEVICE)
        target = Variable(target)

        pos_mask = (target > 1e-4).float()
        neg_mask = 1.0 - pos_mask

        # Strongly penalize missing fish targets + downweighted background suppression
        fg_loss = 50.0 * ((output - target) ** 2 * pos_mask).sum()
        bg_loss = 0.02 * ((output ** 2) * neg_mask).sum()
        pred_cnt = torch.clamp(output, min=0.0).sum()
        count_reg = 3.0 * torch.abs(pred_cnt - target.sum())
        sep_loss = get_sep_loss(uu[0,:,:,:].unsqueeze(0), zz)

        loss = fg_loss + bg_loss + count_reg + sep_loss

        losses.update(loss.item(), img.size(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                .format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses))


def validate(val_list, model, criterion):
    print('begin val')
    val_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                            std=[0.229, 0.224, 0.225]),
                            ]), train=False),
        batch_size=1)

    model.eval()

    mae = 0
    mse = 0
    total_gt = 0
    total_pred = 0

    with torch.no_grad():
        for i, (img, target, img_path) in enumerate(val_loader):
            img = Variable(img.to(DEVICE))
            density = torch.clamp(model(img, ""), min=0.0).data.cpu().numpy()
            pred_sum = float(density.sum())
            gt_sum = float(target.sum().item())
            err = abs(pred_sum - gt_sum)
            mae += err
            mse += err ** 2
            total_gt += gt_sum
            total_pred += pred_sum

    n = len(val_loader)
    mae = mae / n
    rmse = (mse / n) ** 0.5
    avg_gt = total_gt / n
    avg_pred = total_pred / n
    print(' * Validation: MAE={:.3f} | RMSE={:.3f} | Avg GT={:.2f} | Avg Pred={:.2f}'.format(mae, rmse, avg_gt, avg_pred))

    return mae, avg_pred


class AverageMeter(object):
    """Computes and stores the average and current value"""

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


if __name__ == '__main__':
    main()


