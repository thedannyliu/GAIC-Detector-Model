# Scripts

This directory contains the end-to-end pipeline for data preparation, training, evaluation, and reporting.

## Execution Order

Run scripts in this order:

1. `extract_frames.py`
2. `split_dataset.py`
3. `train_phase1.py` (or `train_phase1.sh` / `submit_train.sh`)
4. `eval_aide.py` (or `eval_all_models.sh` / `submit_eval.sh`)
5. `compare_results.py`

## Core Python Scripts

| Script | Description |
|--------|-------------|
| `extract_frames.py` | Extract frames from real/fake videos at a target FPS with near-duplicate filtering |
| `split_dataset.py` | Split extracted frames into train/val/test at the video level (no leakage) |
| `train_phase1.py` | Fine-tune AIDE classifier head while keeping all backbones frozen |
| `eval_aide.py` | Evaluate one checkpoint and save `metrics_test.json` |
| `compare_results.py` | Compare 2 or 3 `metrics_test.json` files and generate a Markdown report |

## Utility Module

| File | Description |
|------|-------------|
| `aide_phase1_utils.py` | Model builder with Phase 1 freezing strategy; reused by train and eval scripts |

## Shell Wrappers

| Script | Description |
|--------|-------------|
| `train_phase1.sh` | Convenience wrapper for `train_phase1.py` with configurable environment variables |
| `eval_all_models.sh` | Evaluate baseline + two fine-tuned checkpoints locally |
| `submit_train.sh` | SLURM job script for training on PACE Phoenix |
| `submit_eval.sh` | SLURM job script for evaluating all models on PACE Phoenix |

## Path Conventions (Important)

- `train_phase1.py --data_path` should point to a split root such as `data/frames/train`.
- `train_phase1.py --eval_data_path` should point to `data/frames/val` (or `data/frames/val/youtube_v1`).
- `eval_aide.py --eval_data_path` can point to `data/frames/test` or `data/frames/test/youtube_v1`.
- The expected class directories are `0_real/` and `1_fake/`.

## Common CLI Pitfalls

- `compare_results.py` always requires `--phase1_metrics`.
- If `--phase1_improved_metrics` is provided, you still must pass `--phase1_metrics`.
- For SLURM scripts, update `--account` and the hard-coded project `cd` path before submission.
