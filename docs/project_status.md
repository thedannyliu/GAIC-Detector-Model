# 專案狀態

**最後更新**：2025-11-17

## ✅ 已完成

### 1. Git 與專案初始化
- [x] 建立 `.gitignore`（排除 data/, results/ 等大檔案）
- [x] Git 初始化並設定 remote
- [x] 整合 AIDE repository 到 `external/AIDE`
- [x] 提交初始專案結構
- [x] 建立開發分支 `dev`

### 2. 文件
- [x] 完成 `docs/master_plan.md`（詳細工程計畫）
- [x] 建立 `README.md`（專案說明）
- [x] 下載並放置 AIDE 論文 PDF
- [x] 建立 `docs/download_weights.md`（權重下載指南）
- [x] 建立 `docs/project_status.md`（專案狀態追蹤）

### 3. 環境設置
- [x] Conda 環境 `gaic-detector` 已建立
- [x] 建立 `requirements.txt`
- [x] 安裝所有必要套件（torch, opencv, pandas, kornia 等）
- [x] 驗證 AIDE 模型可以成功 import
- [x] 建立環境檢查 script (`scripts/check_environment.py`)
- [x] 建立權重檢查 script (`scripts/check_aide_weights.py`)

### 4. 資料準備
- [x] 影片已放置在 `data/fake_video/real/` (24 支, 779 MB)
- [x] 影片已放置在 `data/fake_video/fake/` (26 支, 269 MB)
- [x] 建立必要的目錄結構

### 5. 核心功能實作（dev branch）
- [x] `scripts/extract_frames.py` - Frame 抽取與 dedupe
- [x] `scripts/split_dataset.py` - Dataset split（train/val/test）
- [x] `scripts/aide_phase1_utils.py` - Phase 1 模型建構（凍結 backbone）
- [x] `scripts/train_phase1.py` - Phase 1 訓練主程式
- [x] `scripts/train_phase1.sh` - 訓練 shell wrapper
- [x] `scripts/eval_aide.py` - 模型評估（可用於 baseline 和 Phase 1）
- [x] `scripts/compare_results.py` - 結果比較與報告生成

### 6. Git Commits (dev branch)
```
8c7be83 - feat: implement evaluation and comparison scripts
5e6191a - feat: implement Phase 1 training script and shell wrapper
d562e45 - feat: implement Phase 1 model builder with backbone freezing
52a7bd0 - feat: implement dataset split with video-level separation
f7af68d - feat: implement frame extraction with dedupe support
48c675b - docs: add weights download guide and check script
d2dc0ba - feat: add requirements.txt with all dependencies
```

## 📋 下一步（按順序執行）

### Step 1: 下載 AIDE 預訓練權重 ⚠️ **需手動執行**
- 從 Google Drive 下載權重：https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link
- 放置到 `external/AIDE/pretrained_ckpts/`
- 驗證：`python scripts/check_aide_weights.py`

**預估時間**：0.5 天

### Step 2: 執行 Frame 抽取
```bash
conda activate gaic-detector
python scripts/extract_frames.py
```

這會：
- 從 `data/fake_video/real/` 和 `fake/` 抽取 frame（2 fps）
- 進行 dedupe（threshold=0.05）
- 輸出到 `data/frames_raw/`
- 產生 `data/metadata/frames_index_raw.csv`

**預估時間**：0.5-1 天（執行 + 驗證）

### Step 3: 執行 Dataset Split
```bash
python scripts/split_dataset.py
```

這會：
- 以影片為單位做 70/15/15 split
- 輸出到 `data/frames/train/val/test/youtube_v1/`
- 產生 `data/metadata/frames_index.csv`

**預估時間**：0.5 天

### Step 4: 執行 Phase 1 訓練
```bash
bash scripts/train_phase1.sh
```

這會：
- 凍結所有 backbone
- 只訓練 classifier head
- 訓練 30 epochs（可調整）
- 儲存 checkpoint 到 `results/phase1_youtube_v1/`

**預估時間**：1-3 天（視 GPU 而定）

### Step 5: 評估 Baseline 模型
```bash
python scripts/eval_aide.py \
  --eval_data_path data/frames/test/youtube_v1 \
  --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
  --convnext_path external/AIDE/pretrained_ckpts/open_clip_pytorch_model.bin \
  --output_dir results/baseline_youtube_v1
```

**預估時間**：0.5 天

### Step 6: 評估 Phase 1 模型
```bash
python scripts/eval_aide.py \
  --eval_data_path data/frames/test/youtube_v1 \
  --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
  --convnext_path external/AIDE/pretrained_ckpts/open_clip_pytorch_model.bin \
  --checkpoint results/phase1_youtube_v1/checkpoints/ckpt_best.pth \
  --output_dir results/phase1_youtube_v1
```

**預估時間**：0.5 天

### Step 7: 比較結果
```bash
python scripts/compare_results.py \
  --baseline_metrics results/baseline_youtube_v1/metrics_test.json \
  --phase1_metrics results/phase1_youtube_v1/metrics_test.json \
  --output_dir results/comparison
```

這會產生：
- `comparison_results.json` - 詳細比較數據
- `comparison_report.md` - Markdown 報告

**預估時間**：0.5 天

### Step 8: Merge 到 main branch
```bash
git checkout main
git merge dev
git push origin main
```

## 📊 資料統計

### 影片資料
- **Real 影片**：24 支，778.6 MB
- **Fake 影片**：26 支，268.5 MB
- **Class imbalance**：約 2.9:1（Real:Fake）

### 預估 Frame 數量（2 fps）
假設平均影片長度：
- Real: 平均約 32 MB/支 → 估計平均 2-3 分鐘 → 約 240-360 frames/支
- Fake: 平均約 10 MB/支 → 估計平均 1-2 分鐘 → 約 120-240 frames/支

扣除 dedupe（假設丟掉 30%）：
- Real: 24 支 × 200 frames ≈ 4,800 frames
- Fake: 26 支 × 150 frames ≈ 3,900 frames
- **總計**：約 8,700 frames

Split 後：
- Train: 約 6,090 frames
- Val: 約 1,305 frames
- Test: 約 1,305 frames

## 🔧 開發建議

### Git Workflow
每完成一個主要功能就 commit：
```bash
git add <files>
git commit -m "feat: <description>"
git push
```

### 測試策略
- 先用 1-2 支影片測試
- 確認參數合理後再跑全部
- 每個 script 都加上 `--help` 說明

### Debug Tips
參考 `docs/master_plan.md` 的 Section 15（常見問題與 Debug 策略）

## 📝 注意事項

1. **Data augmentation**：Phase 1 從輕微參數開始（直接用 AIDE 預設）
2. **Class imbalance**：先不處理，等 frame 抽取後再評估
3. **Dedupe threshold**：從 0.05 開始，視結果調整
4. **訓練超參數**：batch_size=64, lr=5e-4, epochs=20-30

## 🎯 成功指標

Phase 1 完成的標準：
- [ ] Frame 抽取成功，metadata 正確
- [ ] Train/Val/Test split 合理且乾淨
- [ ] Phase 1 模型訓練收斂
- [ ] Baseline vs Fine-tuned 比較完成
- [ ] 所有步驟都有 git 記錄
- [ ] 文件更新（記錄實驗結果）

## 📞 聯絡與支援

如有問題，參考：
- `docs/master_plan.md`：完整工程計畫
- `README.md`：專案概述
- `scripts/check_environment.py`：環境檢查

---

**團隊成員**：照著 `master_plan.md` Section 10 的工作拆解來分工。
