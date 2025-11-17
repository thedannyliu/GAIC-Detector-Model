#!/usr/bin/env python3
"""
比較 Baseline 與 Phase 1 fine-tuned 模型的結果

根據 master_plan.md Section 9.3 的規格實作
"""

import argparse
import json
from pathlib import Path
import logging

# 設定 logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_metrics(metrics_file):
    """載入 metrics JSON 檔案"""
    
    with open(metrics_file, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def compare_metrics(baseline_metrics, phase1_metrics):
    """比較兩個 metrics"""
    
    logger.info("\n" + "=" * 80)
    logger.info("Baseline vs Phase 1 Fine-tuned 比較")
    logger.info("=" * 80)
    
    # 表頭
    logger.info(f"\n{'Metric':<25} {'Baseline':<15} {'Phase 1':<15} {'Improvement':<15}")
    logger.info("-" * 80)
    
    # 主要指標
    metrics_to_compare = [
        ('accuracy', 'Accuracy', True),
        ('precision_macro', 'Precision (macro)', True),
        ('recall_macro', 'Recall (macro)', True),
        ('f1_macro', 'F1 (macro)', True),
        ('precision_fake', 'Precision (fake)', True),
        ('recall_fake', 'Recall (fake)', True),
        ('f1_fake', 'F1 (fake)', True),
        ('roc_auc', 'ROC AUC', True),
        ('average_precision', 'Average Precision', True),
        ('loss', 'Loss', False),  # Lower is better
    ]
    
    comparison_results = {}
    
    for metric_key, metric_name, higher_is_better in metrics_to_compare:
        baseline_val = baseline_metrics.get(metric_key)
        phase1_val = phase1_metrics.get(metric_key)
        
        if baseline_val is None or phase1_val is None:
            logger.info(f"{metric_name:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15}")
            continue
        
        # 計算改進
        if higher_is_better:
            improvement = phase1_val - baseline_val
            improvement_pct = (improvement / baseline_val * 100) if baseline_val != 0 else 0
        else:
            # For loss, lower is better
            improvement = baseline_val - phase1_val
            improvement_pct = (improvement / baseline_val * 100) if baseline_val != 0 else 0
        
        # 格式化輸出
        if metric_key in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                          'precision_fake', 'recall_fake', 'f1_fake', 'roc_auc', 'average_precision']:
            baseline_str = f"{baseline_val:.4f}"
            phase1_str = f"{phase1_val:.4f}"
            improvement_str = f"+{improvement:.4f} ({improvement_pct:+.2f}%)" if improvement >= 0 else f"{improvement:.4f} ({improvement_pct:.2f}%)"
        else:
            baseline_str = f"{baseline_val:.4f}"
            phase1_str = f"{phase1_val:.4f}"
            improvement_str = f"{improvement:.4f} ({improvement_pct:+.2f}%)"
        
        logger.info(f"{metric_name:<25} {baseline_str:<15} {phase1_str:<15} {improvement_str:<15}")
        
        comparison_results[metric_key] = {
            'baseline': baseline_val,
            'phase1': phase1_val,
            'improvement': improvement,
            'improvement_pct': improvement_pct
        }
    
    logger.info("=" * 80)
    
    # Per-class 詳細比較
    logger.info("\n" + "=" * 80)
    logger.info("Per-class 詳細比較")
    logger.info("=" * 80)
    
    for class_name in ['real', 'fake']:
        logger.info(f"\n{class_name.upper()} class:")
        logger.info(f"{'Metric':<20} {'Baseline':<15} {'Phase 1':<15} {'Improvement':<15}")
        logger.info("-" * 70)
        
        for metric_type in ['precision', 'recall', 'f1']:
            metric_key = f"{metric_type}_{class_name}"
            baseline_val = baseline_metrics.get(metric_key, 0)
            phase1_val = phase1_metrics.get(metric_key, 0)
            improvement = phase1_val - baseline_val
            improvement_pct = (improvement / baseline_val * 100) if baseline_val != 0 else 0
            
            baseline_str = f"{baseline_val:.4f}"
            phase1_str = f"{phase1_val:.4f}"
            improvement_str = f"+{improvement:.4f} ({improvement_pct:+.2f}%)" if improvement >= 0 else f"{improvement:.4f} ({improvement_pct:.2f}%)"
            
            logger.info(f"{metric_type.capitalize():<20} {baseline_str:<15} {phase1_str:<15} {improvement_str:<15}")
    
    logger.info("=" * 80)
    
    # Confusion Matrix 比較
    logger.info("\n" + "=" * 80)
    logger.info("Confusion Matrix 比較")
    logger.info("=" * 80)
    
    logger.info("\nBaseline:")
    cm_baseline = baseline_metrics.get('confusion_matrix', [[0, 0], [0, 0]])
    logger.info(f"  Predicted:  Real  Fake")
    logger.info(f"  Real:      {cm_baseline[0][0]:5d} {cm_baseline[0][1]:5d}")
    logger.info(f"  Fake:      {cm_baseline[1][0]:5d} {cm_baseline[1][1]:5d}")
    
    logger.info("\nPhase 1:")
    cm_phase1 = phase1_metrics.get('confusion_matrix', [[0, 0], [0, 0]])
    logger.info(f"  Predicted:  Real  Fake")
    logger.info(f"  Real:      {cm_phase1[0][0]:5d} {cm_phase1[0][1]:5d}")
    logger.info(f"  Fake:      {cm_phase1[1][0]:5d} {cm_phase1[1][1]:5d}")
    
    logger.info("=" * 80)
    
    return comparison_results


def generate_markdown_report(baseline_metrics, phase1_metrics, comparison_results, output_file):
    """產生 Markdown 格式的報告"""
    
    with open(output_file, 'w') as f:
        f.write("# Baseline vs Phase 1 Fine-tuned 模型比較\n\n")
        
        # 總覽
        f.write("## 總覽\n\n")
        f.write(f"- **Baseline 模型**: 原始 AIDE 權重\n")
        f.write(f"- **Phase 1 模型**: 只訓練 classifier head\n")
        f.write(f"- **測試資料**: {baseline_metrics.get('eval_data_path', 'N/A')}\n")
        f.write(f"- **測試樣本數**: {baseline_metrics.get('num_samples', 'N/A')}\n\n")
        
        # 主要指標比較表
        f.write("## 主要指標比較\n\n")
        f.write("| Metric | Baseline | Phase 1 | Improvement |\n")
        f.write("|--------|----------|---------|-------------|\n")
        
        metrics_order = [
            ('accuracy', 'Accuracy'),
            ('f1_macro', 'F1 (macro)'),
            ('precision_macro', 'Precision (macro)'),
            ('recall_macro', 'Recall (macro)'),
            ('roc_auc', 'ROC AUC'),
            ('average_precision', 'Average Precision'),
        ]
        
        for metric_key, metric_name in metrics_order:
            if metric_key in comparison_results:
                result = comparison_results[metric_key]
                f.write(f"| {metric_name} | "
                       f"{result['baseline']:.4f} | "
                       f"{result['phase1']:.4f} | "
                       f"{result['improvement']:+.4f} ({result['improvement_pct']:+.2f}%) |\n")
        
        # Per-class 指標
        f.write("\n## Per-class 指標\n\n")
        
        for class_name, class_label in [('Real', 'real'), ('Fake', 'fake')]:
            f.write(f"\n### {class_name} Class\n\n")
            f.write("| Metric | Baseline | Phase 1 | Improvement |\n")
            f.write("|--------|----------|---------|-------------|\n")
            
            for metric_type in ['precision', 'recall', 'f1']:
                metric_key = f"{metric_type}_{class_label}"
                if metric_key in comparison_results:
                    result = comparison_results[metric_key]
                    f.write(f"| {metric_type.capitalize()} | "
                           f"{result['baseline']:.4f} | "
                           f"{result['phase1']:.4f} | "
                           f"{result['improvement']:+.4f} ({result['improvement_pct']:+.2f}%) |\n")
        
        # Confusion Matrix
        f.write("\n## Confusion Matrix\n\n")
        
        f.write("### Baseline\n\n")
        cm = baseline_metrics.get('confusion_matrix', [[0, 0], [0, 0]])
        f.write("```\n")
        f.write("Predicted:  Real  Fake\n")
        f.write(f"Real:      {cm[0][0]:5d} {cm[0][1]:5d}\n")
        f.write(f"Fake:      {cm[1][0]:5d} {cm[1][1]:5d}\n")
        f.write("```\n\n")
        
        f.write("### Phase 1\n\n")
        cm = phase1_metrics.get('confusion_matrix', [[0, 0], [0, 0]])
        f.write("```\n")
        f.write("Predicted:  Real  Fake\n")
        f.write(f"Real:      {cm[0][0]:5d} {cm[0][1]:5d}\n")
        f.write(f"Fake:      {cm[1][0]:5d} {cm[1][1]:5d}\n")
        f.write("```\n\n")
        
        # 結論
        f.write("## 結論\n\n")
        acc_improvement = comparison_results.get('accuracy', {}).get('improvement_pct', 0)
        if acc_improvement > 0:
            f.write(f"Phase 1 fine-tuning 提升了 **{acc_improvement:.2f}%** 的準確率。\n")
        else:
            f.write(f"Phase 1 fine-tuning 降低了 **{abs(acc_improvement):.2f}%** 的準確率。\n")
    
    logger.info(f"\n✓ Markdown 報告已儲存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='比較 Baseline 與 Phase 1 結果')
    parser.add_argument('--baseline_metrics', required=True, type=str,
                        help='Baseline metrics JSON 檔案')
    parser.add_argument('--phase1_metrics', required=True, type=str,
                        help='Phase 1 metrics JSON 檔案')
    parser.add_argument('--output_dir', default='results/comparison', type=str,
                        help='輸出目錄')
    
    args = parser.parse_args()
    
    # 建立輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 載入 metrics
    logger.info(f"載入 baseline metrics: {args.baseline_metrics}")
    baseline_metrics = load_metrics(args.baseline_metrics)
    
    logger.info(f"載入 Phase 1 metrics: {args.phase1_metrics}")
    phase1_metrics = load_metrics(args.phase1_metrics)
    
    # 比較
    comparison_results = compare_metrics(baseline_metrics, phase1_metrics)
    
    # 儲存比較結果
    comparison_output = output_dir / 'comparison_results.json'
    with open(comparison_output, 'w') as f:
        json.dump({
            'baseline': baseline_metrics,
            'phase1': phase1_metrics,
            'comparison': comparison_results
        }, f, indent=2)
    
    logger.info(f"\n✓ 比較結果已儲存到: {comparison_output}")
    
    # 產生 Markdown 報告
    markdown_output = output_dir / 'comparison_report.md'
    generate_markdown_report(baseline_metrics, phase1_metrics, comparison_results, markdown_output)
    
    logger.info("\n✓ 比較完成！")


if __name__ == '__main__':
    main()
