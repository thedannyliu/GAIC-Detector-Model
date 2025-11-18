#!/usr/bin/env python3
"""
比較三個模型的評估結果
1. Baseline GenImage (初始權重)
2. 原始版 Fine-tuned (無 Early Stopping, 30 epochs)
3. 改進版 Fine-tuned (有 Early Stopping, 提前停止)
"""

import json
import sys
from pathlib import Path
from datetime import datetime

def load_metrics(result_dir):
    """載入評估結果"""
    result_path = Path(result_dir) / "metrics_test.json"
    if not result_path.exists():
        return None
    with open(result_path, 'r') as f:
        return json.load(f)

def format_percent(value):
    """格式化百分比"""
    return f"{value*100:.2f}%"

def print_comparison():
    """打印三個模型的比較"""
    
    # 載入結果
    baseline = load_metrics("results/eval_baseline_genimage")
    original = load_metrics("results/eval_phase1_original")
    improved = load_metrics("results/eval_phase1_improved")
    
    # 檢查是否都已完成
    models = {
        "Baseline GenImage": baseline,
        "原始版 Fine-tuned (無 Early Stopping)": original,
        "改進版 Fine-tuned (有 Early Stopping)": improved
    }
    
    pending = [name for name, data in models.items() if data is None]
    if pending:
        print("⚠️  以下模型評估尚未完成：")
        for name in pending:
            print(f"   - {name}")
        print("\n請等待評估完成後再執行此腳本。")
        return
    
    # 打印報告
    print("=" * 80)
    print("AIDE 模型比較報告 - 測試集結果")
    print("=" * 80)
    print(f"生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 表格標題
    print(f"{'指標':<20} {'Baseline':<20} {'原始版 (30 epochs)':<25} {'改進版 (Early Stop)':<25}")
    print("-" * 90)
    
    # 準確率
    print(f"{'Accuracy':<20} {format_percent(baseline['accuracy']):<20} {format_percent(original['accuracy']):<25} {format_percent(improved['accuracy']):<25}")
    
    # Precision
    print(f"{'Precision':<20} {format_percent(baseline['precision']):<20} {format_percent(original['precision']):<25} {format_percent(improved['precision']):<25}")
    
    # Recall
    print(f"{'Recall':<20} {format_percent(baseline['recall']):<20} {format_percent(original['recall']):<25} {format_percent(improved['recall']):<25}")
    
    # F1 Score
    print(f"{'F1 Score':<20} {format_percent(baseline['f1']):<20} {format_percent(original['f1']):<25} {format_percent(improved['f1']):<25}")
    
    # AUC
    if 'auc' in baseline:
        print(f"{'AUC':<20} {format_percent(baseline['auc']):<20} {format_percent(original['auc']):<25} {format_percent(improved['auc']):<25}")
    
    # AP
    if 'ap' in baseline:
        print(f"{'AP (mAP)':<20} {format_percent(baseline['ap']):<20} {format_percent(original['ap']):<25} {format_percent(improved['ap']):<25}")
    
    print()
    
    # 混淆矩陣
    print("混淆矩陣 (Real/Fake):")
    print()
    for name, data in models.items():
        cm = data['confusion_matrix']
        print(f"  {name}:")
        print(f"    True Real:  {cm[0][0]:4d}  |  False Fake: {cm[0][1]:4d}")
        print(f"    False Real: {cm[1][0]:4d}  |  True Fake:  {cm[1][1]:4d}")
        print()
    
    # 改進分析
    print("=" * 80)
    print("改進分析")
    print("=" * 80)
    print()
    
    # vs Baseline
    print("1. Fine-tuning 效果 (vs Baseline):")
    print()
    orig_acc_gain = (original['accuracy'] - baseline['accuracy']) * 100
    impr_acc_gain = (improved['accuracy'] - baseline['accuracy']) * 100
    print(f"   原始版: Accuracy 提升 {orig_acc_gain:+.2f}% (從 {format_percent(baseline['accuracy'])} → {format_percent(original['accuracy'])})")
    print(f"   改進版: Accuracy 提升 {impr_acc_gain:+.2f}% (從 {format_percent(baseline['accuracy'])} → {format_percent(improved['accuracy'])})")
    print()
    
    # 原始版 vs 改進版
    print("2. Early Stopping 效果 (改進版 vs 原始版):")
    print()
    acc_diff = (improved['accuracy'] - original['accuracy']) * 100
    if acc_diff > 0:
        print(f"   ✓ Accuracy 提升 {acc_diff:.2f}%")
    elif acc_diff < 0:
        print(f"   ✗ Accuracy 下降 {abs(acc_diff):.2f}%")
    else:
        print(f"   = Accuracy 持平")
    
    f1_diff = (improved['f1'] - original['f1']) * 100
    if f1_diff > 0:
        print(f"   ✓ F1 Score 提升 {f1_diff:.2f}%")
    elif f1_diff < 0:
        print(f"   ✗ F1 Score 下降 {abs(f1_diff):.2f}%")
    else:
        print(f"   = F1 Score 持平")
    
    print()
    
    # 訓練效率
    print("3. 訓練效率:")
    print()
    print(f"   原始版: 30 epochs (~2.8 小時)")
    print(f"   改進版: 13 epochs (~1.4 小時, 提前停止於 Epoch 7)")
    print(f"   時間節省: ~50% (~1.4 小時)")
    print()
    
    # 最佳模型推薦
    print("=" * 80)
    print("推薦")
    print("=" * 80)
    print()
    
    best_model = max(models.items(), key=lambda x: x[1]['accuracy'])
    print(f"✓ 最佳模型: {best_model[0]}")
    print(f"  - Accuracy: {format_percent(best_model[1]['accuracy'])}")
    print(f"  - F1 Score: {format_percent(best_model[1]['f1'])}")
    print(f"  - Precision: {format_percent(best_model[1]['precision'])}")
    print(f"  - Recall: {format_percent(best_model[1]['recall'])}")
    print()

if __name__ == "__main__":
    print_comparison()
