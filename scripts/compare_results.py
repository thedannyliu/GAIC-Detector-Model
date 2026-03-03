#!/usr/bin/env python3
"""
Compare evaluation metrics across multiple AIDE model checkpoints.

Loads metrics JSON files produced by eval_aide.py and generates a
side-by-side comparison table plus a Markdown report.

Usage (two models):
    python scripts/compare_results.py \
        --baseline_metrics results/baseline_genimage/metrics_test.json \
        --phase1_metrics results/phase1_youtube_v1_v2/metrics_test.json \
        --output_dir results/comparison

Usage (three models — baseline + two fine-tuned versions):
    python scripts/compare_results.py \
        --baseline_metrics results/baseline_genimage/metrics_test.json \
        --phase1_metrics results/phase1_youtube_v1/metrics_test.json \
        --phase1_improved_metrics results/phase1_youtube_v1_v2/metrics_test.json \
        --output_dir results/comparison
"""

import argparse
import json
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_metrics(metrics_file):
    """Load a metrics JSON file produced by eval_aide.py."""
    with open(metrics_file, 'r') as f:
        return json.load(f)


def compare_metrics(models: dict):
    """
    Compare metrics across multiple models.

    Args:
        models: OrderedDict mapping model name -> metrics dict

    Returns:
        comparison_results: dict mapping metric_key -> {model_name: value}
    """

    model_names = list(models.keys())
    first_model = model_names[0]

    logger.info("\n" + "=" * 80)
    logger.info("Model Comparison")
    logger.info("=" * 80)

    METRICS = [
        ('accuracy',          'Accuracy',           True),
        ('precision_macro',   'Precision (macro)',   True),
        ('recall_macro',      'Recall (macro)',       True),
        ('f1_macro',          'F1 (macro)',           True),
        ('precision_fake',    'Precision (fake)',     True),
        ('recall_fake',       'Recall (fake)',        True),
        ('f1_fake',           'F1 (fake)',            True),
        ('roc_auc',           'ROC AUC',              True),
        ('average_precision', 'Average Precision',    True),
        ('loss',              'Loss',                 False),  # Lower is better
    ]

    # Header
    col_w = 14
    header = f"{'Metric':<25}" + "".join(f"{n:<{col_w}}" for n in model_names)
    logger.info(f"\n{header}")
    logger.info("-" * (25 + col_w * len(model_names)))

    comparison_results = {}

    for metric_key, metric_name, higher_is_better in METRICS:
        values = {name: models[name].get(metric_key) for name in model_names}
        if any(v is None for v in values.values()):
            row = f"{metric_name:<25}" + "".join(f"{'N/A':<{col_w}}" for _ in model_names)
            logger.info(row)
            continue

        row = f"{metric_name:<25}"
        for name in model_names:
            v = values[name]
            row += f"{v:<{col_w}.4f}"
        logger.info(row)

        # Compute improvement relative to first (baseline) model
        baseline_val = values[first_model]
        comparison_results[metric_key] = {}
        for name in model_names:
            v = values[name]
            if higher_is_better:
                improvement = v - baseline_val
            else:
                improvement = baseline_val - v
            improvement_pct = (improvement / baseline_val * 100) if baseline_val != 0 else 0
            comparison_results[metric_key][name] = {
                'value': v,
                'improvement': improvement,
                'improvement_pct': improvement_pct
            }

    logger.info("=" * 80)

    # Per-class detail
    logger.info("\n" + "=" * 80)
    logger.info("Per-class Detail")
    logger.info("=" * 80)

    for cls_name, cls_key in [('REAL', 'real'), ('FAKE', 'fake')]:
        logger.info(f"\n{cls_name} class:")
        sub_header = f"{'Metric':<20}" + "".join(f"{n:<{col_w}}" for n in model_names)
        logger.info(sub_header)
        logger.info("-" * (20 + col_w * len(model_names)))

        for metric_type in ['precision', 'recall', 'f1']:
            key = f"{metric_type}_{cls_key}"
            row = f"{metric_type.capitalize():<20}"
            for name in model_names:
                v = models[name].get(key, 0)
                row += f"{v:<{col_w}.4f}"
            logger.info(row)

    # Confusion matrices
    logger.info("\n" + "=" * 80)
    logger.info("Confusion Matrices")
    logger.info("=" * 80)

    for name in model_names:
        cm = models[name].get('confusion_matrix', [[0, 0], [0, 0]])
        logger.info(f"\n{name}:")
        logger.info(f"  Predicted:  Real  Fake")
        logger.info(f"  Real:      {cm[0][0]:5d} {cm[0][1]:5d}")
        logger.info(f"  Fake:      {cm[1][0]:5d} {cm[1][1]:5d}")

    logger.info("=" * 80)

    return comparison_results


def generate_markdown_report(models: dict, comparison_results: dict, output_file: Path):
    """Write a Markdown comparison report."""

    model_names = list(models.keys())
    first_model = model_names[0]

    with open(output_file, 'w') as f:
        f.write("# Model Comparison Report\n\n")

        f.write("## Overview\n\n")
        for name, metrics in models.items():
            f.write(f"- **{name}**: {metrics.get('eval_data_path', 'N/A')}"
                    f" ({metrics.get('num_samples', 'N/A')} samples)\n")
        f.write("\n")

        # Main metrics table
        f.write("## Key Metrics\n\n")
        header = "| Metric |" + "".join(f" {n} |" for n in model_names)
        sep    = "|--------|" + "".join(f"---------|" for _ in model_names)
        f.write(header + "\n")
        f.write(sep + "\n")

        METRICS_ORDER = [
            ('accuracy',          'Accuracy'),
            ('f1_macro',          'F1 (macro)'),
            ('precision_macro',   'Precision (macro)'),
            ('recall_macro',      'Recall (macro)'),
            ('roc_auc',           'ROC AUC'),
            ('average_precision', 'Average Precision'),
        ]
        for metric_key, metric_name in METRICS_ORDER:
            if metric_key not in comparison_results:
                continue
            row = f"| {metric_name} |"
            for name in model_names:
                v = comparison_results[metric_key][name]['value']
                row += f" {v:.4f} |"
            f.write(row + "\n")

        f.write("\n")

        # Improvement relative to baseline
        if len(model_names) > 1:
            f.write(f"## Improvement vs. {first_model}\n\n")
            header2 = "| Metric |" + "".join(f" {n} |" for n in model_names[1:])
            sep2    = "|--------|" + "".join(f"---------|" for _ in model_names[1:])
            f.write(header2 + "\n")
            f.write(sep2 + "\n")

            for metric_key, metric_name in METRICS_ORDER:
                if metric_key not in comparison_results:
                    continue
                row = f"| {metric_name} |"
                for name in model_names[1:]:
                    r = comparison_results[metric_key][name]
                    sign = "+" if r['improvement'] >= 0 else ""
                    row += f" {sign}{r['improvement']:.4f} ({sign}{r['improvement_pct']:.2f}%) |"
                f.write(row + "\n")
            f.write("\n")

        # Per-class metrics
        f.write("## Per-class Metrics\n\n")
        for cls_name, cls_key in [('Real', 'real'), ('Fake', 'fake')]:
            f.write(f"### {cls_name} Class\n\n")
            h = "| Metric |" + "".join(f" {n} |" for n in model_names)
            s = "|--------|" + "".join(f"---------|" for _ in model_names)
            f.write(h + "\n")
            f.write(s + "\n")
            for metric_type in ['precision', 'recall', 'f1']:
                key = f"{metric_type}_{cls_key}"
                row = f"| {metric_type.capitalize()} |"
                for name in model_names:
                    v = models[name].get(key, 0)
                    row += f" {v:.4f} |"
                f.write(row + "\n")
            f.write("\n")

        # Confusion matrices
        f.write("## Confusion Matrices\n\n")
        for name in model_names:
            cm = models[name].get('confusion_matrix', [[0, 0], [0, 0]])
            f.write(f"### {name}\n\n")
            f.write("```\n")
            f.write("Predicted:  Real  Fake\n")
            f.write(f"Real:      {cm[0][0]:5d} {cm[0][1]:5d}\n")
            f.write(f"Fake:      {cm[1][0]:5d} {cm[1][1]:5d}\n")
            f.write("```\n\n")

    logger.info(f"Markdown report saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Compare AIDE model evaluation results')
    parser.add_argument('--baseline_metrics', required=True, type=str,
                        help='Path to baseline model metrics JSON')
    parser.add_argument('--phase1_metrics', required=True, type=str,
                        help='Path to Phase 1 fine-tuned model metrics JSON')
    parser.add_argument('--phase1_improved_metrics', default='', type=str,
                        help='(Optional) Path to a second fine-tuned model metrics JSON '
                             'for three-way comparison')
    parser.add_argument('--output_dir', default='results/comparison', type=str,
                        help='Directory to save comparison results')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build ordered model dict
    models = {}
    models['GenImage Baseline'] = load_metrics(args.baseline_metrics)
    logger.info(f"Loaded baseline metrics: {args.baseline_metrics}")

    models['Phase 1'] = load_metrics(args.phase1_metrics)
    logger.info(f"Loaded Phase 1 metrics: {args.phase1_metrics}")

    if args.phase1_improved_metrics:
        models['Phase 1 Improved'] = load_metrics(args.phase1_improved_metrics)
        logger.info(f"Loaded Phase 1 Improved metrics: {args.phase1_improved_metrics}")

    # Compare
    comparison_results = compare_metrics(models)

    # Save raw comparison JSON
    comparison_output = output_dir / 'comparison_results.json'
    with open(comparison_output, 'w') as f:
        json.dump({
            'models': {name: metrics for name, metrics in models.items()},
            'comparison': comparison_results
        }, f, indent=2)
    logger.info(f"Comparison data saved to: {comparison_output}")

    # Generate Markdown report
    markdown_output = output_dir / 'comparison_report.md'
    generate_markdown_report(models, comparison_results, markdown_output)

    logger.info("\nComparison complete!")


if __name__ == '__main__':
    main()
