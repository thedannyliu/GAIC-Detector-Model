#!/usr/bin/env python3
"""
評估 AIDE 模型（可用於 baseline 或 fine-tuned 模型）

根據 master_plan.md Section 9 的規格實作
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

# 將 AIDE 和 project root 加入 path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data.datasets import TestDataset
from aide_phase1_utils import build_aide_phase1

# 設定 logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_args_parser():
    parser = argparse.ArgumentParser('AIDE Model Evaluation', add_help=False)
    
    # 資料相關
    parser.add_argument('--eval_data_path', required=True, type=str,
                        help='測試資料路徑（例如 data/frames/test/youtube_v1）')
    
    # 模型相關
    parser.add_argument('--resnet_path', required=True, type=str,
                        help='ResNet50 SRM 權重路徑')
    parser.add_argument('--convnext_path', required=True, type=str,
                        help='Open CLIP ConvNeXt 權重路徑')
    parser.add_argument('--checkpoint', default='', type=str,
                        help='Fine-tuned checkpoint 路徑（留空則為 baseline）')
    
    # 其他
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size')
    parser.add_argument('--num_workers', default=4, type=int,
                        help='DataLoader num_workers')
    parser.add_argument('--output_dir', required=True, type=str,
                        help='結果輸出目錄')
    parser.add_argument('--device', default='cuda', type=str,
                        help='Device')
    parser.add_argument('--data_path', default='', type=str,
                        help='Dummy argument for compatibility')
    
    return parser


@torch.no_grad()
def evaluate_model(model, data_loader, device):
    """評估模型並計算各種指標"""
    
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    all_losses = []
    all_preds = []
    all_labels = []
    all_probs = []  # For AUC
    
    logger.info("開始評估...")
    
    for images, labels in tqdm(data_loader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Forward
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 取得預測
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        # 收集結果
        all_losses.append(loss.item())
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of fake class
    
    # 轉成 numpy array
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 計算指標
    metrics = {}
    
    # Loss
    metrics['loss'] = float(np.mean(all_losses))
    
    # Accuracy
    metrics['accuracy'] = float(accuracy_score(all_labels, all_preds))
    
    # Precision, Recall, F1 (macro and for each class)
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
    
    # Macro average
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro'
    )
    metrics['precision_macro'] = float(precision_macro)
    metrics['recall_macro'] = float(recall_macro)
    metrics['f1_macro'] = float(f1_macro)
    
    # ROC AUC
    try:
        metrics['roc_auc'] = float(roc_auc_score(all_labels, all_probs))
    except:
        metrics['roc_auc'] = None
        logger.warning("無法計算 ROC AUC")
    
    # Average Precision (AP)
    try:
        metrics['average_precision'] = float(average_precision_score(all_labels, all_probs))
    except:
        metrics['average_precision'] = None
        logger.warning("無法計算 Average Precision")
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def print_metrics(metrics):
    """印出評估指標"""
    
    logger.info("\n" + "=" * 60)
    logger.info("評估結果")
    logger.info("=" * 60)
    
    logger.info(f"\nOverall:")
    logger.info(f"  Loss: {metrics['loss']:.4f}")
    logger.info(f"  Accuracy: {metrics['accuracy']*100:.2f}%")
    
    logger.info(f"\nPer-class Metrics:")
    logger.info(f"  Real (class 0):")
    logger.info(f"    Precision: {metrics['precision_real']:.4f}")
    logger.info(f"    Recall: {metrics['recall_real']:.4f}")
    logger.info(f"    F1: {metrics['f1_real']:.4f}")
    logger.info(f"    Support: {metrics['support_real']}")
    
    logger.info(f"  Fake (class 1):")
    logger.info(f"    Precision: {metrics['precision_fake']:.4f}")
    logger.info(f"    Recall: {metrics['recall_fake']:.4f}")
    logger.info(f"    F1: {metrics['f1_fake']:.4f}")
    logger.info(f"    Support: {metrics['support_fake']}")
    
    logger.info(f"\nMacro Average:")
    logger.info(f"  Precision: {metrics['precision_macro']:.4f}")
    logger.info(f"  Recall: {metrics['recall_macro']:.4f}")
    logger.info(f"  F1: {metrics['f1_macro']:.4f}")
    
    if metrics['roc_auc'] is not None:
        logger.info(f"\nROC AUC: {metrics['roc_auc']:.4f}")
    
    if metrics['average_precision'] is not None:
        logger.info(f"Average Precision: {metrics['average_precision']:.4f}")
    
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  {metrics['confusion_matrix']}")
    logger.info(f"  (rows: true label, cols: predicted label)")
    
    logger.info("=" * 60)


def main(args):
    # 設定 device
    device = torch.device(args.device)
    
    # 建立輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 儲存 args
    with open(output_dir / 'eval_args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    logger.info(f"Args: {args}")
    
    # 建立模型
    logger.info("\n建立模型...")
    model = build_aide_phase1(
        resnet_path=args.resnet_path,
        convnext_path=args.convnext_path,
        device=device
    )
    
    # 載入 checkpoint（如果有）
    if args.checkpoint:
        logger.info(f"\n載入 checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        
        # 處理不同格式的 checkpoint
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict)
        logger.info("✓ Checkpoint 載入成功")
        model_type = "Fine-tuned"
    else:
        logger.info("\n使用 baseline 模型（未 fine-tune）")
        model_type = "Baseline"
    
    # 建立 dataset
    logger.info("\n建立測試 dataset...")
    test_dataset = TestDataset(is_train=False, args=args)
    logger.info(f"測試資料: {len(test_dataset)} 樣本")
    
    # 建立 dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 評估
    metrics = evaluate_model(model, test_loader, device)
    
    # 加入額外資訊
    metrics['model_type'] = model_type
    metrics['eval_data_path'] = args.eval_data_path
    metrics['num_samples'] = len(test_dataset)
    
    # 印出結果
    print_metrics(metrics)
    
    # 儲存結果
    output_file = output_dir / 'metrics_test.json'
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"\n✓ 結果已儲存到: {output_file}")
    
    # 返回準確率（用於比較）
    return metrics['accuracy']


if __name__ == '__main__':
    parser = argparse.ArgumentParser('AIDE evaluation', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
