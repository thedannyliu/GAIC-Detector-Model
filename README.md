# GAICD Detector Model

## 專案簡介

本專案使用 **AIDE** (A Sanity Check for AI-generated Image Detection) 模型，在自行收集的 YouTube Real/Fake 影片資料集上進行 fine-tuning，以提升 AI 生成圖像的偵測能力。

## 專案目標

- **Phase 1**：只訓練 AIDE 的 classifier head（凍結所有 backbone）
- **比較評估**：原始 AIDE 權重 vs. Fine-tuned 模型在我們資料集上的準確率
- **可重現流程**：從影片抽取 frame → 訓練 → 評估

## 資料集

- **來源**：YouTube 影片
- **分類**：
  - Real：完全沒有 AI 生成內容的影片（24 支，約 779 MB）
  - Fake：完全由 AI 生成的影片（26 支，約 269 MB）
- **影片長度**：從幾秒到 5 分鐘不等

## 環境設置

### Conda 環境

```bash
conda activate gaic-detector
```

### 安裝依賴

```bash
# AIDE 依賴
cd external/AIDE
pip install -r requirements.txt

# 額外依賴
pip install opencv-python pandas tqdm scikit-learn
```

## 專案結構

```
GAICD-Detector-Model/
├── data/                    # 資料目錄（.gitignore）
│   ├── fake_video/          # 原始影片
│   │   ├── real/           # Real 影片
│   │   └── fake/           # Fake 影片
│   ├── frames_raw/          # 抽取的 frame（中間產物）
│   ├── frames/              # Split 後的 frame
│   └── metadata/            # Metadata CSV
├── docs/                    # 文件
│   ├── master_plan.md      # 完整工程計畫
│   └── A Sanity Check...pdf # AIDE 論文
├── external/
│   └── AIDE/               # AIDE 原始 repo
├── scripts/                 # 工具 script
├── results/                 # 訓練結果（.gitignore）
├── .gitignore
└── README.md               # 本文件
```

## 使用流程

詳細步驟請參考 [`docs/master_plan.md`](docs/master_plan.md)

### 快速開始

1. **Frame 抽取**：
   ```bash
   python scripts/extract_frames.py
   ```

2. **Dataset Split**：
   ```bash
   python scripts/split_dataset.py
   ```

3. **Phase 1 訓練**：
   ```bash
   bash scripts/train_phase1.sh
   ```

4. **評估與比較**：
   ```bash
   python scripts/eval_aide_baseline.py
   python scripts/eval_aide_phase1.py
   python scripts/compare_results.py
   ```

## 參考資料

- **AIDE 論文**：[arXiv:2406.19435v3](https://arxiv.org/abs/2406.19435)
- **AIDE GitHub**：https://github.com/shilinyan99/AIDE
- **原始權重**：[Google Drive](https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link)

## 授權

本專案遵循 AIDE 的 LICENSE。

## 聯絡

如有問題請參考 `docs/master_plan.md` 的 FAQ 部分。
