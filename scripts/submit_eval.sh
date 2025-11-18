#!/bin/bash
#SBATCH --job-name=aide_eval
#SBATCH --account=gts-agarg35-ideas_l40s
#SBATCH --partition=gpu-l40s
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=2:00:00
#SBATCH --output=logs/slurm_eval_%j.out
#SBATCH --error=logs/slurm_eval_%j.err
#SBATCH --exclude=atl1-1-03-004-31-0
#SBATCH --nodelist=atl1-1-01-010-31-0

# 激活環境
eval "$(conda shell.bash hook)"
conda activate gaic-detector

# 進入專案目錄
cd /storage/home/hcoda1/9/eliu354/r-agarg35-0/projects/GAICD-Detector-Model

echo "================================="
echo "AIDE Model Evaluation"
echo "================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "================================="

# 共用參數
TEST_DATA="data/frames/test"
RESNET_PATH="external/AIDE/pretrained_ckpts/resnet50.pth"
CONVNEXT_PATH="laion2b_s34b_b82k_augreg_soup"
BATCH_SIZE=32

# 1. 評估 GenImage Baseline
echo ""
echo "=== 1/3: Evaluating GenImage Baseline ==="
python scripts/eval_aide.py \
  --eval_data_path $TEST_DATA \
  --resnet_path $RESNET_PATH \
  --convnext_path $CONVNEXT_PATH \
  --checkpoint external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
  --output_dir results/baseline_genimage \
  --batch_size $BATCH_SIZE

# 2. 評估 Phase 1 Original (無 Early Stopping)
echo ""
echo "=== 2/3: Evaluating Phase 1 Original (No Early Stopping) ==="
python scripts/eval_aide.py \
  --eval_data_path $TEST_DATA \
  --resnet_path $RESNET_PATH \
  --convnext_path $CONVNEXT_PATH \
  --checkpoint results/phase1_youtube_v1/checkpoints/ckpt_best.pth \
  --output_dir results/phase1_youtube_v1 \
  --batch_size $BATCH_SIZE

# 3. 評估 Phase 1 Improved (有 Early Stopping)
echo ""
echo "=== 3/3: Evaluating Phase 1 Improved (With Early Stopping) ==="
python scripts/eval_aide.py \
  --eval_data_path $TEST_DATA \
  --resnet_path $RESNET_PATH \
  --convnext_path $CONVNEXT_PATH \
  --checkpoint results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth \
  --output_dir results/phase1_youtube_v1_v2 \
  --batch_size $BATCH_SIZE

echo ""
echo "================================="
echo "All evaluations completed!"
echo "End time: $(date)"
echo "================================="

# 生成比較報告
echo ""
echo "=== Generating Comparison Report ==="
python scripts/compare_results.py \
  --baseline results/baseline_genimage/metrics_test.json \
  --phase1_original results/phase1_youtube_v1/metrics_test.json \
  --phase1_improved results/phase1_youtube_v1_v2/metrics_test.json \
  --output_dir results/comparison

echo ""
echo "✓ All done! Check results in:"
echo "  - results/baseline_genimage/"
echo "  - results/phase1_youtube_v1/"
echo "  - results/phase1_youtube_v1_v2/"
echo "  - results/comparison/"
