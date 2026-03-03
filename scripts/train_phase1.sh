#!/usr/bin/env bash
# Phase 1 training shell wrapper.
# Activates the conda environment and launches train_phase1.py with sensible defaults.
# All parameters can be overridden via environment variables.
#
# Example (override batch size and output dir):
#   BATCH_SIZE=32 OUTPUT_DIR=results/my_run bash scripts/train_phase1.sh

set -e  # Exit immediately on error

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Activate conda environment
echo "Activating conda environment: gaic-detector"
eval "$(conda shell.bash hook)"
conda activate gaic-detector

# Default parameters (override via environment variables)
DATA_PATH="${DATA_PATH:-data/frames/train}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:-data/frames/val}"
RESNET_PATH="${RESNET_PATH:-external/AIDE/pretrained_ckpts/resnet50.pth}"
CONVNEXT_PATH="${CONVNEXT_PATH:-laion2b_s34b_b82k_augreg_soup}"   # pretrained string
PRETRAINED_CKPT="${PRETRAINED_CKPT:-external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-results/phase1_youtube_v1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-5e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"

echo "================================================================"
echo "AIDE Phase 1 Training (fine-tune from GenImage checkpoint)"
echo "================================================================"
echo "Data path:          $DATA_PATH"
echo "Eval data path:     $EVAL_DATA_PATH"
echo "Pretrained ckpt:    $PRETRAINED_CKPT"
echo "ResNet path:        $RESNET_PATH"
echo "ConvNeXt path:      $CONVNEXT_PATH"
echo "Output dir:         $OUTPUT_DIR"
echo "Batch size:         $BATCH_SIZE"
echo "Epochs:             $EPOCHS"
echo "Learning rate:      $LR"
echo "================================================================"

# Check for GenImage pretrained checkpoint
if [ ! -f "$PRETRAINED_CKPT" ]; then
    echo "Warning: GenImage pretrained checkpoint not found: $PRETRAINED_CKPT"
    echo "Training will start from backbone weights only."
    RESUME_ARG=""
else
    echo "Found GenImage pretrained checkpoint."
    RESUME_ARG="--resume $PRETRAINED_CKPT"
fi

# If not resuming from a full checkpoint, ResNet weights must exist for model init
if [ -z "$RESUME_ARG" ]; then
    if [ ! -f "$RESNET_PATH" ]; then
        echo "Error: ResNet weights not found: $RESNET_PATH"
        echo "See docs/download_weights.md for download instructions."
        exit 1
    fi
fi

# Validate data directories
if [ ! -d "$DATA_PATH" ]; then
    echo "Error: Training data directory not found: $DATA_PATH"
    echo "Run python scripts/split_dataset.py first."
    exit 1
fi

if [ ! -d "$EVAL_DATA_PATH" ]; then
    echo "Error: Validation data directory not found: $EVAL_DATA_PATH"
    echo "Run python scripts/split_dataset.py first."
    exit 1
fi

echo ""
echo "Starting training..."
echo ""

python scripts/train_phase1.py \
    --data_path "$DATA_PATH" \
    --eval_data_path "$EVAL_DATA_PATH" \
    --resnet_path "$RESNET_PATH" \
    --convnext_path "$CONVNEXT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --num_workers "$NUM_WORKERS" \
    --pin_mem \
    $RESUME_ARG \
    "$@"  # Forward any extra arguments

echo ""
echo "================================================================"
echo "Training complete! Results saved to: $OUTPUT_DIR"
echo "================================================================"
