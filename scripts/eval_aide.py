#!/usr/bin/env python3
"""
Evaluate an AIDE model (baseline or fine-tuned) on a test set.

Computes: accuracy, per-class precision/recall/F1, macro averages,
ROC-AUC, average precision, and confusion matrix.

Usage examples:

  # Evaluate the GenImage pretrained baseline
  python scripts/eval_aide.py \
      --eval_data_path data/frames/test \
      --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
      --convnext_path laion2b_s34b_b82k_augreg_soup \
      --checkpoint external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
      --output_dir results/baseline_genimage

  # Evaluate a fine-tuned checkpoint
  python scripts/eval_aide.py \
      --eval_data_path data/frames/test \
      --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
      --convnext_path laion2b_s34b_b82k_augreg_soup \
      --checkpoint results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth \
      --output_dir results/phase1_youtube_v1_v2
"""

import argparse
import json
import numpy as np
import sys
from pathlib import Path
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data.datasets import TestDataset
from aide_phase1_utils import build_aide_phase1

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_args_parser():
    parser = argparse.ArgumentParser('AIDE Model Evaluation', add_help=False)

    parser.add_argument('--eval_data_path', required=True, type=str,
                        help='Test data path (e.g. data/frames/test/youtube_v1)')
    parser.add_argument('--resnet_path', required=True, type=str,
                        help='Path to ResNet50 SRM weights')
    parser.add_argument('--convnext_path', required=True, type=str,
                        help='Open CLIP ConvNeXt weights (local path or pretrained string)')
    parser.add_argument('--checkpoint', default='', type=str,
                        help='Checkpoint to evaluate. If empty, uses the baseline (no fine-tuning).')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size')
    parser.add_argument('--num_workers', default=4, type=int, help='DataLoader workers')
    parser.add_argument('--output_dir', required=True, type=str,
                        help='Directory to save metrics JSON')
    parser.add_argument('--device', default='cuda', type=str)
    # Compatibility argument (unused but required by AIDE dataset classes)
    parser.add_argument('--data_path', default='', type=str,
                        help='Unused; kept for compatibility with AIDE argument parsers')

    return parser


@torch.no_grad()
def evaluate_model(model, data_loader, device):
    """Run inference and compute all evaluation metrics."""

    model.eval()
    criterion = nn.CrossEntropyLoss()

    all_losses = []
    all_preds = []
    all_labels = []
    all_probs = []  # Probability of fake class (class 1)

    logger.info("Running evaluation...")

    for images, labels in tqdm(data_loader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_losses.append(loss.item())
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    metrics = {}

    metrics['loss'] = float(np.mean(all_losses))
    metrics['accuracy'] = float(accuracy_score(all_labels, all_preds))

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=[0, 1]
    )
    metrics['precision_real'] = float(precision[0])
    metrics['precision_fake'] = float(precision[1])
    metrics['recall_real'] = float(recall[0])
    metrics['recall_fake'] = float(recall[1])
    metrics['f1_real'] = float(f1[0])
    metrics['f1_fake'] = float(f1[1])
    metrics['support_real'] = int(support[0])
    metrics['support_fake'] = int(support[1])

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro'
    )
    metrics['precision_macro'] = float(prec_macro)
    metrics['recall_macro'] = float(rec_macro)
    metrics['f1_macro'] = float(f1_macro)

    try:
        metrics['roc_auc'] = float(roc_auc_score(all_labels, all_probs))
    except Exception:
        metrics['roc_auc'] = None
        logger.warning("Could not compute ROC AUC")

    try:
        metrics['average_precision'] = float(average_precision_score(all_labels, all_probs))
    except Exception:
        metrics['average_precision'] = None
        logger.warning("Could not compute Average Precision")

    cm = confusion_matrix(all_labels, all_preds)
    metrics['confusion_matrix'] = cm.tolist()

    return metrics


def print_metrics(metrics):
    """Print a human-readable summary of the evaluation metrics."""

    logger.info("\n" + "=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)

    logger.info(f"\nOverall:")
    logger.info(f"  Loss:     {metrics['loss']:.4f}")
    logger.info(f"  Accuracy: {metrics['accuracy']*100:.2f}%")

    logger.info(f"\nPer-class Metrics:")
    for cls, key in [("Real (0)", "real"), ("Fake (1)", "fake")]:
        logger.info(f"  {cls}:")
        logger.info(f"    Precision: {metrics[f'precision_{key}']:.4f}")
        logger.info(f"    Recall:    {metrics[f'recall_{key}']:.4f}")
        logger.info(f"    F1:        {metrics[f'f1_{key}']:.4f}")
        logger.info(f"    Support:   {metrics[f'support_{key}']}")

    logger.info(f"\nMacro Average:")
    logger.info(f"  Precision: {metrics['precision_macro']:.4f}")
    logger.info(f"  Recall:    {metrics['recall_macro']:.4f}")
    logger.info(f"  F1:        {metrics['f1_macro']:.4f}")

    if metrics.get('roc_auc') is not None:
        logger.info(f"\nROC AUC:           {metrics['roc_auc']:.4f}")
    if metrics.get('average_precision') is not None:
        logger.info(f"Average Precision: {metrics['average_precision']:.4f}")

    logger.info(f"\nConfusion Matrix (rows=true, cols=predicted):")
    logger.info(f"  {metrics['confusion_matrix']}")

    logger.info("=" * 60)


def main(args):
    device = torch.device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'eval_args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    logger.info(f"Args: {args}")

    logger.info("Building model...")
    model = build_aide_phase1(
        resnet_path=args.resnet_path,
        convnext_path=args.convnext_path,
        device=device
    )

    if args.checkpoint:
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')

        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        logger.info("Checkpoint loaded successfully")
        model_type = "Fine-tuned"
    else:
        logger.info("Using baseline model (no fine-tuning applied)")
        model_type = "Baseline"

    logger.info("Building test dataset...")
    test_dataset = TestDataset(is_train=False, args=args)
    logger.info(f"Test samples: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    metrics = evaluate_model(model, test_loader, device)

    metrics['model_type'] = model_type
    metrics['eval_data_path'] = args.eval_data_path
    metrics['num_samples'] = len(test_dataset)

    print_metrics(metrics)

    output_file = output_dir / 'metrics_test.json'
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"\nResults saved to: {output_file}")

    return metrics['accuracy']


if __name__ == '__main__':
    parser = argparse.ArgumentParser('AIDE evaluation', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
