# GAICD Detector Model

Fine-tuning [AIDE](https://github.com/shilinyan99/AIDE) (A Sanity Check for AI-generated Image Detection) on a real-world YouTube video dataset to improve detection of AI-generated video content.

## Overview

This project adapts the AIDE model — originally trained on the GenImage academic dataset — to a real-world YouTube scenario. We fine-tune only the classifier head (freezing all backbone networks) on frame data extracted from 50 YouTube videos labeled as real or AI-generated.

**Best result (Phase 1):** 79.92% accuracy and 0.9447 ROC-AUC on the test set, a 9.26% accuracy improvement over the out-of-domain GenImage baseline.

### Model Architecture

AIDE combines three parallel feature extractors:

| Component | Role |
|-----------|------|
| HPF (High-Pass Filter) | Detects high-frequency AI generation artifacts |
| ResNet50 (SRM) | Extracts spatial rich model features |
| ConvNeXt XXL (CLIP) | Provides rich visual representations (pretrained on LAION-2B) |

The outputs are fused and passed to a two-layer MLP classifier.

**Phase 1 fine-tuning** freezes all three backbones and trains only:
- `convnext_proj` — 3072 → 256 projection layer
- `fc` — final classifier MLP (2048+256 → 1024 → 2)

---

## Dataset

Videos were manually curated from YouTube:

| Class | Videos | Frames (after dedup) |
|-------|--------|--------------------|
| Real  | 24     | 3,541              |
| Fake  | 26     | 1,365              |
| **Total** | **50** | **4,906**      |

The dataset was split at the video level (no leakage between splits):

| Split | Real | Fake | Total |
|-------|------|------|-------|
| Train | 2,804 | 806 | 3,610 |
| Val   | 84   | 435  | 519   |
| Test  | 653  | 124  | 777   |

---

## Results

| Model | Accuracy | ROC-AUC | Improvement |
|-------|----------|---------|-------------|
| GenImage Baseline | 70.66% | 0.7653 | — |
| Phase 1 (no early stopping) | 77.86% | 0.9271 | +7.20% |
| **Phase 1 Improved** ✅ | **79.92%** | **0.9447** | **+9.26%** |

The best checkpoint is `results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth`
(best validation epoch: 7, early stopping triggered after epoch 12).

---

## Requirements

- Python 3.10
- CUDA-enabled GPU (tested on NVIDIA L40s 48 GB)
- Conda (for environment management)

Install dependencies:

```bash
# Clone this repository
git clone https://github.com/thedannyliu/GAICD-Detector-Model.git
cd GAICD-Detector-Model

# Install AIDE's requirements
pip install -r external/AIDE/requirements.txt

# Install additional project dependencies
pip install -r requirements.txt
```

---

## Project Structure

```
GAICD-Detector-Model/
├── data/                        # Video and frame data (gitignored)
│   ├── fake_video/
│   │   ├── real/                # Real YouTube videos
│   │   └── fake/                # AI-generated YouTube videos
│   ├── frames_raw/              # Extracted frames before split
│   ├── frames/                  # Train/val/test frames (AIDE format)
│   └── metadata/                # CSV metadata files
├── docs/
│   └── download_weights.md      # Instructions for downloading AIDE weights
├── external/
│   └── AIDE/                    # Vendored AIDE source code
├── scripts/
│   ├── aide_phase1_utils.py     # Model builder with Phase 1 freezing
│   ├── extract_frames.py        # Video → frame extraction + deduplication
│   ├── split_dataset.py         # Video-level train/val/test split
│   ├── train_phase1.py          # Phase 1 training script
│   ├── eval_aide.py             # Evaluation script
│   ├── compare_results.py       # Comparison report generator
│   ├── train_phase1.sh          # Training shell wrapper
│   ├── eval_all_models.sh       # Local evaluation of all checkpoints
│   ├── submit_train.sh          # SLURM job script (training)
│   └── submit_eval.sh           # SLURM job script (evaluation)
├── results/                     # Checkpoints and metrics (gitignored)
├── requirements.txt
└── README.md
```

---

## Usage

### Step 1 — Set up AIDE

This repository already vendors AIDE under `external/AIDE`.
If the folder is missing (or you want to refresh it from upstream), clone it into `external/`:

```bash
mkdir -p external
git clone https://github.com/shilinyan99/AIDE.git external/AIDE
```

Download pretrained AIDE weights (see [docs/download_weights.md](docs/download_weights.md)):

```bash
# Expected locations after download:
external/AIDE/pretrained_ckpts/resnet50.pth
external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth
```

### Step 2 — Prepare your data

Place your videos in:
```
data/fake_video/real/   ← real videos (.mp4, .mkv, .avi, etc.)
data/fake_video/fake/   ← AI-generated videos
```

### Step 3 — Extract frames

```bash
python scripts/extract_frames.py \
    --input_root data/fake_video \
    --output_root data/frames_raw \
    --fps 2.0 \
    --dedupe_threshold 0.05
```

### Step 4 — Split dataset

```bash
python scripts/split_dataset.py \
    --frames_index_raw data/metadata/frames_index_raw.csv \
    --frames_split_root data/frames \
    --train_ratio 0.70 --val_ratio 0.15 --test_ratio 0.15
```

### Step 5 — Train (PACE Phoenix / SLURM)

Edit `scripts/submit_train.sh` to set your SLURM account and partition, then submit:

```bash
sbatch scripts/submit_train.sh
```

Or run locally (requires a GPU in the current session):

```bash
bash scripts/train_phase1.sh
```

Key environment variables you can override:

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_PATH` | `data/frames/train` | Training root (must contain dataset sub-folders like `youtube_v1/`) |
| `EVAL_DATA_PATH` | `data/frames/val` | Validation root (must contain dataset sub-folders like `youtube_v1/`) |
| `BATCH_SIZE` | 64 | Batch size per GPU |
| `EPOCHS` | 30 | Max training epochs |
| `LR` | 5e-4 | Learning rate |
| `OUTPUT_DIR` | `results/phase1_youtube_v1` | Output directory |

Important:
- For training, pass the split root (`data/frames/train`), not a class-leaf directory.
- `data/frames/train/youtube_v1` may fail in `TrainDataset` because of AIDE's directory parsing logic.

### Step 6 — Evaluate

```bash
# Submit evaluation as a SLURM job (evaluates all 3 checkpoints):
sbatch scripts/submit_eval.sh

# Or run locally:
bash scripts/eval_all_models.sh
```

Individual evaluation:

```bash
python scripts/eval_aide.py \
    --eval_data_path data/frames/test/youtube_v1 \
    --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
    --convnext_path laion2b_s34b_b82k_augreg_soup \
    --checkpoint results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth \
    --output_dir results/phase1_youtube_v1_v2
```

### Step 7 — Compare results

```bash
python scripts/compare_results.py \
    --baseline_metrics results/baseline_genimage/metrics_test.json \
    --phase1_metrics results/phase1_youtube_v1/metrics_test.json \
    --phase1_improved_metrics results/phase1_youtube_v1_v2/metrics_test.json \
    --output_dir results/comparison
```

`--phase1_metrics` is required. If you run a 3-way comparison, pass both `--phase1_metrics` and `--phase1_improved_metrics`.

---

## PACE Phoenix Cluster Notes

This project was developed on Georgia Tech's [PACE Phoenix](https://docs.pace.gatech.edu/) cluster. Key points:

- **Login nodes have no GPU resources.** Always submit GPU jobs via `sbatch`.
- The SLURM scripts in `scripts/submit_*.sh` target the `gpu-l40s` partition. Edit `--account`, `--partition`, and `--qos` to match your allocation.
- Optionally use `--nodelist` and `--exclude` directives if you encounter faulty GPU nodes.
- Activate the environment with `conda activate gaic-detector` (or adjust to your environment name).

---

## Known Pitfalls

- `train_phase1.py --data_path` expects a split root (for example, `data/frames/train`), not `.../0_real` or image-level paths.
- `compare_results.py` always requires `--phase1_metrics` even when `--phase1_improved_metrics` is provided.
- In `eval_aide.py`, `metrics_test.json:model_type` currently reflects whether a checkpoint was loaded, not whether the run is truly "baseline" vs "fine-tuned". Use the checkpoint path for ground truth.

---

## Citation

If you use this project, please also cite the original AIDE paper:

```bibtex
@article{yan2024aide,
  title={A Sanity Check for AI-generated Image Detection},
  author={Yan, Shilin and others},
  journal={arXiv:2406.19435},
  year={2024}
}
```

## License

This project follows the AIDE repository's [license](external/AIDE/LICENSE). The fine-tuning code is provided for research purposes.

## Acknowledgements

- [AIDE](https://github.com/shilinyan99/AIDE) — base detection model
- [LAION-2B](https://laion.ai/blog/laion-5b/) — ConvNeXt XXL pretraining dataset
- [Georgia Tech PACE](https://docs.pace.gatech.edu/) — computing infrastructure
