#!/bin/bash
# SLURM job script for Phase 1 training on PACE Phoenix cluster.
#
# Usage:
#   sbatch scripts/submit_train.sh
#
# Customize the SBATCH directives below for your account and resource needs.
# See: https://docs.pace.gatech.edu/
#
#SBATCH --job-name=aide_phase1
#SBATCH --account=YOUR_ACCOUNT       # e.g. gts-XXXXX-ideas_l40s
#SBATCH --partition=gpu-l40s         # Adjust for your cluster partition
#SBATCH --qos=inferno                # QoS level (check with your PI)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
# Optional: pin to a specific node or exclude a faulty node
# #SBATCH --nodelist=<node-name>
# #SBATCH --exclude=<node-name>

# Load required modules
module load anaconda3

# Activate conda environment
source activate gaic-detector

# Change to project directory
cd /storage/home/hcoda1/9/eliu354/r-agarg35-0/projects/GAICD-Detector-Model

export CUDA_VISIBLE_DEVICES=0

echo "Starting Phase 1 training..."
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================"

bash scripts/train_phase1.sh

echo "================================================================"
echo "Training complete!"
