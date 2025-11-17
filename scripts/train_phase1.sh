#!/usr/bin/env bash
# Phase 1 訓練 shell wrapper

set -e  # 遇到錯誤立即退出

# 專案根目錄
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# 激活 conda 環境
echo "激活 conda 環境: gaic-detector"
eval "$(conda shell.bash hook)"
conda activate gaic-detector

# 預設參數（可以透過環境變數覆寫）
DATA_PATH="${DATA_PATH:-data/frames/train}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:-data/frames/val/youtube_v1}"
RESNET_PATH="${RESNET_PATH:-external/AIDE/pretrained_ckpts/resnet50.pth}"
CONVNEXT_PATH="${CONVNEXT_PATH:-laion2b_s34b_b82k_augreg_soup}"  # 使用 pretrained 字串
PRETRAINED_CKPT="${PRETRAINED_CKPT:-external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth}"  # GenImage pretrained model
OUTPUT_DIR="${OUTPUT_DIR:-results/phase1_youtube_v1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-5e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"

echo "="================================================================
echo "AIDE Phase 1 Training (Fine-tune from GenImage)"
echo "="================================================================
echo "Data path: $DATA_PATH"
echo "Eval data path: $EVAL_DATA_PATH"
echo "Pretrained checkpoint: $PRETRAINED_CKPT"
echo "ResNet path: $RESNET_PATH"
echo "ConvNeXt path: $CONVNEXT_PATH"
echo "Output dir: $OUTPUT_DIR"
echo "Batch size: $BATCH_SIZE"
echo "Epochs: $EPOCHS"
echo "Learning rate: $LR"
echo "="================================================================

# 檢查預訓練 checkpoint 是否存在
if [ ! -f "$PRETRAINED_CKPT" ]; then
    echo "警告: GenImage pretrained checkpoint 不存在: $PRETRAINED_CKPT"
    echo "將從頭訓練（使用 backbone 權重）"
    RESUME_ARG=""
else
    echo "✓ 找到 GenImage pretrained checkpoint"
    RESUME_ARG="--resume $PRETRAINED_CKPT"
fi

# 檢查權重檔案是否存在（僅在從頭訓練時需要）
if [ -z "$RESUME_ARG" ]; then
    if [ ! -f "$RESNET_PATH" ]; then
        echo "錯誤: ResNet 權重不存在: $RESNET_PATH"
        echo "請參考 docs/download_weights.md 下載權重"
        exit 1
    fi
fi

# 檢查資料目錄是否存在
if [ ! -d "$DATA_PATH" ]; then
    echo "錯誤: 訓練資料目錄不存在: $DATA_PATH"
    echo "請先執行: python scripts/split_dataset.py"
    exit 1
fi

if [ ! -d "$EVAL_DATA_PATH" ]; then
    echo "錯誤: 驗證資料目錄不存在: $EVAL_DATA_PATH"
    echo "請先執行: python scripts/split_dataset.py"
    exit 1
fi

# 執行訓練
echo ""
echo "開始訓練..."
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
    "$@"  # 傳遞額外參數

echo ""
echo "="================================================================
echo "訓練完成！"
echo "結果儲存在: $OUTPUT_DIR"
echo "="================================================================
