# Scripts

This directory contains all project scripts for the GAICD-Detector pipeline.

## Pipeline Scripts (run in order)

| Script | Description |
|--------|-------------|
| `extract_frames.py` | Extract frames from real/fake videos at a target FPS with near-duplicate filtering |
| `split_dataset.py` | Split extracted frames into train/val/test at the video level (no leakage) |
| `train_phase1.py` | Fine-tune AIDE classifier head while keeping all backbones frozen |
| `eval_aide.py` | Evaluate any AIDE checkpoint and save metrics JSON |
| `compare_results.py` | Compare 2 or 3 model evaluation results and generate a Markdown report |

## Utility Modules

| File | Description |
|------|-------------|
| `aide_phase1_utils.py` | Model builder with Phase 1 freezing strategy; re-used by train and eval scripts |

## Shell Wrappers

| Script | Description |
|--------|-------------|
| `train_phase1.sh` | Convenience wrapper for `train_phase1.py` with configurable environment variables |
| `eval_all_models.sh` | Evaluate all three checkpoints locally (requires an interactive GPU session) |
| `submit_train.sh` | SLURM job script for training on PACE Phoenix |
| `submit_eval.sh` | SLURM job script for evaluating all models on PACE Phoenix |
