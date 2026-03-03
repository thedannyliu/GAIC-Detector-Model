#!/usr/bin/env python3
"""
Phase 1 fine-tuning: train only the AIDE classifier head.

Loads pretrained AIDE weights (e.g., from GenImage training), freezes all
backbone layers, and trains only the convnext_proj and fc layers on a
custom YouTube real/fake video frame dataset.

Usage:
    python scripts/train_phase1.py \
        --data_path data/frames/train \
        --eval_data_path data/frames/val/youtube_v1 \
        --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
        --convnext_path laion2b_s34b_b82k_augreg_soup \
        --resume external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
        --output_dir results/phase1_youtube_v1 \
        --batch_size 32 --epochs 30
"""

import argparse
import datetime
import json
import numpy as np
import os
import sys
import time
from pathlib import Path
import logging
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='torchvision')
warnings.filterwarnings('ignore', category=UserWarning, module='torch.functional')
os.environ['PYTHONWARNINGS'] = 'ignore'

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import torch.nn as nn

# Add AIDE and project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data.datasets import TrainDataset, TestDataset
from aide_phase1_utils import build_aide_phase1, get_trainable_params

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_args_parser():
    parser = argparse.ArgumentParser('AIDE Phase 1 Fine-tuning', add_help=False)

    # Data
    parser.add_argument('--data_path', default='data/frames/train', type=str,
                        help='Training data path (parent directory containing dataset sub-folders)')
    parser.add_argument('--eval_data_path', default='data/frames/val/youtube_v1', type=str,
                        help='Validation data path (directory with 0_real/ and 1_fake/)')

    # Model weights
    parser.add_argument('--resnet_path', required=True, type=str,
                        help='Path to ResNet50 SRM pretrained weights')
    parser.add_argument('--convnext_path', required=True, type=str,
                        help='Open CLIP ConvNeXt weights (local path or pretrained string)')

    # Training hyperparameters
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (default: 64)')
    parser.add_argument('--epochs', default=30, type=int,
                        help='Maximum number of training epochs')
    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR',
                        help='Learning rate (default: 5e-4)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay / L2 regularization (default: 1e-4)')
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='Number of linear warm-up epochs')

    # Optimizer
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw")')

    # Infrastructure
    parser.add_argument('--output_dir', default='results/phase1_youtube_v1',
                        help='Directory to save checkpoints and metrics')
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training (cuda / cpu)')
    parser.add_argument('--seed', default=42, type=int, help='Random seed')
    parser.add_argument('--num_workers', default=4, type=int,
                        help='DataLoader worker count')
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for faster GPU transfers')
    parser.add_argument('--resume', default='',
                        help='Path to checkpoint to resume from (or pretrained weights)')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Starting epoch (overridden when resuming)')
    parser.add_argument('--eval_freq', default=1, type=int,
                        help='Evaluate every N epochs (default: 1)')
    parser.add_argument('--save_freq', default=5, type=int,
                        help='Save checkpoint every N epochs (default: 5)')

    # Early stopping
    parser.add_argument('--early_stop_patience', default=5, type=int,
                        help='Stop training if val accuracy does not improve for this many epochs')
    parser.add_argument('--early_stop_delta', default=0.001, type=float,
                        help='Minimum improvement in val accuracy to reset patience (default: 0.001)')

    return parser


def train_one_epoch(model, data_loader, optimizer, device, epoch, args):
    """Train for one epoch and return averaged metrics."""

    model.train()
    criterion = nn.CrossEntropyLoss()

    metric_logger = MetricLogger(delimiter="  ")
    header = f'Epoch: [{epoch}]'

    for batch_idx, (images, labels) in enumerate(metric_logger.log_every(data_loader, 50, header)):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()
        accuracy = 100. * correct / labels.size(0)

        metric_logger.update(loss=loss.item())
        metric_logger.update(acc=accuracy)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, data_loader, device):
    """Evaluate the model and return averaged metrics."""

    model.eval()
    criterion = nn.CrossEntropyLoss()

    metric_logger = MetricLogger(delimiter="  ")
    header = 'Val:'

    all_preds = []
    all_labels = []

    for images, labels in metric_logger.log_every(data_loader, 50, header):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()
        accuracy = 100. * correct / labels.size(0)

        metric_logger.update(loss=loss.item())
        metric_logger.update(acc=accuracy)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Per-class metrics for fake class (class 1)
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    avg_loss = metric_logger.meters['loss'].global_avg
    avg_acc = metric_logger.meters['acc'].global_avg

    logger.info(
        f'Val Loss: {avg_loss:.4f}  '
        f'Acc: {avg_acc:.2f}%  '
        f'Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}'
    )

    return {
        'loss': avg_loss,
        'acc': avg_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


class MetricLogger:
    """Accumulate and display training metrics."""

    def __init__(self, delimiter="\t"):
        self.meters = {}
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.meters:
                self.meters[k] = SmoothedValue()
            self.meters[k].update(v)

    def __str__(self):
        parts = [f"{name}: {meter.global_avg:.4f}" for name, meter in self.meters.items()]
        return self.delimiter.join(parts)

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'

        log_msg = self.delimiter.join([
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
        ])

        for obj in iterable:
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                logger.info(log_msg.format(
                    i, len(iterable), eta=eta_string,
                    meters=str(self),
                    time=str(iter_time)))
            i += 1
            end = time.time()

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        logger.info(f'{header} Total time: {total_time_str}')


class SmoothedValue:
    """Track a series of values and compute windowed / global averages."""

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = []
        self.total = 0.0
        self.count = 0
        self.fmt = fmt
        self.window_size = window_size

    def update(self, value, n=1):
        self.deque.append(value)
        if len(self.deque) > self.window_size:
            self.deque.pop(0)
        self.count += n
        self.total += value * n

    @property
    def median(self):
        return np.median(self.deque) if self.deque else 0

    @property
    def avg(self):
        return np.mean(self.deque) if self.deque else 0

    @property
    def global_avg(self):
        return self.total / self.count if self.count > 0 else 0

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg)


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    cudnn.benchmark = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    (output_dir / 'metrics').mkdir(exist_ok=True)

    with open(output_dir / 'args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    logger.info(f"Args: {args}")

    logger.info("Building model...")
    model = build_aide_phase1(
        resnet_path=args.resnet_path,
        convnext_path=args.convnext_path,
        device=device
    )

    logger.info("Creating datasets...")
    train_dataset = TrainDataset(is_train=True, args=args)
    val_dataset = TestDataset(is_train=False, args=args)

    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset:   {len(val_dataset)} samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem
    )

    trainable_params = get_trainable_params(model)
    logger.info(f"Optimizing {len(trainable_params)} parameter group(s)")

    if args.opt == 'adamw':
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:
        raise NotImplementedError(f"Optimizer '{args.opt}' is not implemented")

    start_epoch = args.start_epoch
    best_acc = 0.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'])

        if 'optimizer' in checkpoint:
            # Resuming from a training checkpoint (not just pretrained weights)
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint.get('best_acc', 0.0)
            logger.info(f"Resumed training from {args.resume} (epoch {start_epoch})")
        else:
            logger.info(f"Loaded pretrained weights from {args.resume} (fresh training)")
            start_epoch = 0

    logger.info("Starting training...")
    logger.info(f"Max epochs: {args.epochs}")
    logger.info(f"Early stopping: patience={args.early_stop_patience}, delta={args.early_stop_delta}")

    train_stats_all = []
    val_stats_all = []

    epochs_no_improve = 0
    early_stop = False

    for epoch in range(start_epoch, args.epochs):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, epoch, args)
        train_stats_all.append(train_stats)

        if epoch % args.eval_freq == 0 or epoch == args.epochs - 1:
            val_stats = evaluate(model, val_loader, device)
            val_stats_all.append({'epoch': epoch, **val_stats})

            if val_stats['acc'] > best_acc + args.early_stop_delta:
                best_acc = val_stats['acc']
                epochs_no_improve = 0
                checkpoint_path = output_dir / 'checkpoints' / 'ckpt_best.pth'
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'best_acc': best_acc,
                    'args': args,
                }, checkpoint_path)
                logger.info(f"Saved best checkpoint (acc={best_acc:.2f}%) -> {checkpoint_path}")
            else:
                epochs_no_improve += 1
                logger.info(
                    f"No improvement for {epochs_no_improve} epoch(s) "
                    f"(best: {best_acc:.2f}%, current: {val_stats['acc']:.2f}%)"
                )

                if epochs_no_improve >= args.early_stop_patience:
                    logger.info("=" * 60)
                    logger.info(f"Early stopping: no improvement for {args.early_stop_patience} epochs")
                    logger.info(f"Best validation accuracy: {best_acc:.2f}%")
                    logger.info("=" * 60)
                    early_stop = True

        if (epoch + 1) % args.save_freq == 0 or epoch == args.epochs - 1:
            checkpoint_path = output_dir / 'checkpoints' / f'ckpt_epoch_{epoch:03d}.pth'
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'best_acc': best_acc,
                'args': args,
            }, checkpoint_path)
            logger.info(f"Saved checkpoint -> {checkpoint_path}")

        if early_stop:
            break

    with open(output_dir / 'metrics' / 'train_stats.json', 'w') as f:
        json.dump(train_stats_all, f, indent=2)
    with open(output_dir / 'metrics' / 'val_stats.json', 'w') as f:
        json.dump(val_stats_all, f, indent=2)

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"Best validation accuracy: {best_acc:.2f}%")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('AIDE Phase 1 training', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
