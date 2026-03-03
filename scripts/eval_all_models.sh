#!/usr/bin/env bash
# Evaluate all three models locally (requires a GPU in the current session).
# On PACE Phoenix, use sbatch scripts/submit_eval.sh instead.

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "Activating conda environment..."
eval "$(conda shell.bash hook)"
conda activate gaic-detector

# Paths
TEST_DATA="data/frames/test"
RESNET_PATH="external/AIDE/pretrained_ckpts/resnet50.pth"
CONVNEXT_PATH="laion2b_s34b_b82k_augreg_soup"
GENIMAGE_CKPT="external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth"
ORIGINAL_CKPT="results/phase1_youtube_v1/checkpoints/ckpt_best.pth"
IMPROVED_CKPT="results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth"

echo "================================================================"
echo "AIDE Model Evaluation — Three-Way Comparison"
echo "================================================================"
echo ""

# Evaluate GenImage Baseline
echo ">>> 1/3 Evaluating GenImage Baseline..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$GENIMAGE_CKPT" \
    --output_dir "results/baseline_genimage" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "Baseline evaluation complete."
echo ""

# Evaluate Phase 1 Original (no early stopping)
echo ">>> 2/3 Evaluating Phase 1 Original (no early stopping)..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$ORIGINAL_CKPT" \
    --output_dir "results/phase1_youtube_v1" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "Phase 1 Original evaluation complete."
echo ""

# Evaluate Phase 1 Improved (with early stopping)
echo ">>> 3/3 Evaluating Phase 1 Improved (with early stopping)..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$IMPROVED_CKPT" \
    --output_dir "results/phase1_youtube_v1_v2" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "Phase 1 Improved evaluation complete."
echo ""

echo "================================================================"
echo "All evaluations complete!"
echo "================================================================"
echo ""
echo "Results:"
echo "  GenImage Baseline:  results/baseline_genimage/"
echo "  Phase 1 Original:   results/phase1_youtube_v1/"
echo "  Phase 1 Improved:   results/phase1_youtube_v1_v2/"
echo ""
echo "Run the following to generate a comparison report:"
echo "  python scripts/compare_results.py \\"
echo "    --baseline_metrics results/baseline_genimage/metrics_test.json \\"
echo "    --phase1_metrics results/phase1_youtube_v1/metrics_test.json \\"
echo "    --phase1_improved_metrics results/phase1_youtube_v1_v2/metrics_test.json \\"
echo "    --output_dir results/comparison"
echo ""
