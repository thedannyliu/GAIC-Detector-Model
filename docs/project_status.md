# 專案狀態

**最後更新**：2025-11-17

## ✅ 已完成

### 1. Git 與專案初始化
- [x] 建立 `.gitignore`（排除 data/, results/ 等大檔案）
- [x] Git 初始化並設定 remote
- [x] Clone AIDE repository 到 `external/AIDE`
- [x] 提交初始專案結構

### 2. 文件
- [x] 完成 `docs/master_plan.md`（詳細工程計畫）
- [x] 建立 `README.md`（專案說明）
- [x] 下載並放置 AIDE 論文 PDF

### 3. 環境設置
- [x] Conda 環境 `gaic-detector` 已建立
- [x] 安裝所有必要套件（torch, opencv, pandas, kornia 等）
- [x] 驗證 AIDE 模型可以成功 import
- [x] 建立環境檢查 script (`scripts/check_environment.py`)

### 4. 資料準備
- [x] 影片已放置在 `data/fake_video/real/` (24 支, 779 MB)
- [x] 影片已放置在 `data/fake_video/fake/` (26 支, 269 MB)
- [x] 建立必要的目錄結構

### 5. Git Commits
```
b70e9ad - feat: add environment check script
5382bfd - docs: add README.md and scripts directory structure
f098540 - feat: initial project structure with master plan
f048dcd - chore: add .gitignore
```

## 📋 下一步（按順序執行）

### Step 1: 實作 Frame 抽取 Script
建立 `scripts/extract_frames.py`：
- 從 `data/fake_video/real/` 和 `fake/` 抽取 frame
- 使用 2 fps 抽取
- 實作 dedupe（threshold=0.05）
- 輸出到 `data/frames_raw/`
- 產生 `data/metadata/frames_index_raw.csv`

**預估時間**：1-2 天（開發 + 測試）

### Step 2: 執行 Frame 抽取
```bash
conda activate gaic-detector
python scripts/extract_frames.py
```

**預估時間**：0.5-1 天（執行 + 驗證）

### Step 3: 實作 Dataset Split Script
建立 `scripts/split_dataset.py`：
- 以影片為單位做 70/15/15 split
- 輸出到 `data/frames/train/val/test/`
- 產生 `data/metadata/frames_index.csv`

**預估時間**：0.5-1 天

### Step 4: 下載 AIDE 預訓練權重
- 從 Google Drive 下載權重
- 放置到 `external/AIDE/pretrained_ckpts/`

**預估時間**：0.5 天

### Step 5: 實作 Phase 1 訓練
建立以下檔案：
- `scripts/aide_phase1_utils.py`（模型凍結）
- `scripts/train_phase1.py`（訓練主程式）
- `scripts/train_phase1.sh`（Shell wrapper）

**預估時間**：1-2 天

### Step 6: 執行 Phase 1 訓練
```bash
bash scripts/train_phase1.sh
```

**預估時間**：1-3 天（視 GPU 而定）

### Step 7: 實作評估 Scripts
建立：
- `scripts/eval_aide_baseline.py`
- `scripts/eval_aide_phase1.py`
- `scripts/compare_results.py`

**預估時間**：1 天

### Step 8: 執行評估與結果整理
```bash
python scripts/eval_aide_baseline.py
python scripts/eval_aide_phase1.py
python scripts/compare_results.py
```

**預估時間**：0.5-1 天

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
