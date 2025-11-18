#!/bin/bash
#SBATCH --job-name=aide_phase1
#SBATCH --account=gts-agarg35-ideas_l40s
#SBATCH --partition=gpu-l40s
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodelist=atl1-1-01-010-31-0

# 載入模組
module load anaconda3

# 激活環境
source activate gaic-detector

# 切換到專案目錄
cd /storage/home/hcoda1/9/eliu354/r-agarg35-0/projects/GAICD-Detector-Model

# 設定環境變數
export CUDA_VISIBLE_DEVICES=0

# 執行訓練
echo "開始訓練 Phase 1..."
echo "使用 GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "="================================================================

bash scripts/train_phase1.sh

echo "="================================================================
echo "訓練完成！"
