#!/usr/bin/env bash
# 評估並比較三個模型：Baseline GenImage、原始版 Fine-tuned、改進版 Fine-tuned

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# 激活環境
echo "激活 conda 環境..."
eval "$(conda shell.bash hook)"
conda activate gaic-detector

# 參數設定
TEST_DATA="data/frames/test"
RESNET_PATH="external/AIDE/pretrained_ckpts/resnet50.pth"
CONVNEXT_PATH="laion2b_s34b_b82k_augreg_soup"
GENIMAGE_CKPT="external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth"
ORIGINAL_CKPT="results/phase1_youtube_v1/checkpoints/ckpt_best.pth"
IMPROVED_CKPT="results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth"

echo "================================================================"
echo "AIDE Model Evaluation - Three-Way Comparison"
echo "================================================================"
echo ""

# 1. 評估 Baseline GenImage
echo "▶ 1/3 評估 Baseline GenImage Model..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$GENIMAGE_CKPT" \
    --output_dir "results/eval_baseline_genimage" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "✓ Baseline 評估完成"
echo ""

# 2. 評估原始版 Fine-tuned (無 early stopping)
echo "▶ 2/3 評估原始版 Fine-tuned Model (無 Early Stopping)..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$ORIGINAL_CKPT" \
    --output_dir "results/eval_phase1_original" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "✓ 原始版評估完成"
echo ""

# 3. 評估改進版 Fine-tuned (有 early stopping)
echo "▶ 3/3 評估改進版 Fine-tuned Model (有 Early Stopping)..."
echo "----------------------------------------"
python scripts/eval_aide.py \
    --eval_data_path "$TEST_DATA" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --checkpoint "$IMPROVED_CKPT" \
    --output_dir "results/eval_phase1_improved" \
    --batch_size 64 \
    --num_workers 4

echo ""
echo "✓ 改進版評估完成"
echo ""

echo "================================================================"
echo "所有評估完成！"
echo "================================================================"
echo ""
echo "結果位置："
echo "  - Baseline GenImage:      results/eval_baseline_genimage/"
echo "  - 原始版 Fine-tuned:       results/eval_phase1_original/"
echo "  - 改進版 Fine-tuned:       results/eval_phase1_improved/"
echo ""
echo "執行以下命令查看比較："
echo "  python scripts/compare_three_models.py"
echo ""
