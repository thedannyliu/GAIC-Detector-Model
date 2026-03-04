# Pretrained Weights Download Guide

AIDE requires large pretrained weights that are not included in this repository.

## What You Need

| File | Size | Purpose |
|------|------|---------|
| `GenImage_train.pth` | ~3.4 GB | Full AIDE model pretrained on GenImage dataset (used for fine-tuning) |
| `resnet50.pth` | ~100 MB | ResNet50 SRM backbone (used for model initialization) |

## Download

Download the weights from the official AIDE Google Drive:

**Link:** https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link

### Option A — Manual download (recommended)

1. Open the Google Drive link above.
2. Download the archive.
3. Extract and place files under `external/AIDE/pretrained_ckpts/`:

```
external/AIDE/pretrained_ckpts/
├── resnet50.pth
└── AIDE_checkpoints/
    └── GenImage_train.pth
```

### Option B — Using `gdown`

```bash
pip install gdown

mkdir -p external/AIDE/pretrained_ckpts/AIDE_checkpoints

# Download from the shared Drive link (FILE_ID: 1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz)
gdown --fuzzy "https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link" \
  -O external/AIDE/pretrained_ckpts/aide_weights.zip

cd external/AIDE/pretrained_ckpts
unzip aide_weights.zip
```

## Verify

After downloading, check that the required files exist:

```bash
ls -lh external/AIDE/pretrained_ckpts/resnet50.pth
ls -lh external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth
```

If either file is missing after unzip, move/copy it into the expected path above before training.

## Notes

- These files are excluded from version control via `.gitignore`.
- For more details on the AIDE model and its weights, see the  
  [AIDE GitHub repository](https://github.com/shilinyan99/AIDE) and  
  [arXiv:2406.19435](https://arxiv.org/abs/2406.19435).
