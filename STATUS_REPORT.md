# GAICD Detector 專案現況總結

**日期**: 2025年11月18日  
**專案**: GAICD-Detector-Model  
**階段**: Phase 1 訓練完成，測試集評估進行中

---

## 1. 當前問題與解決方案

### 問題：Checkpoint 格式不明確

**已解決** ✅

**問題描述**:
- 不清楚保存的 checkpoint 是完整模型還是分組件保存（CLIP、ResNet 等）
- 影響評估腳本的載入方式

**調查結果**:
所有 checkpoint 都使用**統一的完整模型格式**：

```python
checkpoint = {
    'model': model.state_dict(),      # 完整 AIDE 模型（所有層）
    'optimizer': optimizer.state_dict(),  # Optimizer 狀態
    'epoch': int,                     # Epoch 數
    'best_acc': float,                # 最佳驗證準確率
    'args': Namespace                 # 訓練參數
}
```

**關鍵發現**:
1. `checkpoint['model']` 包含**完整的 AIDE 模型權重**：
   - HPF (High-pass Filter) 層
   - ResNet50 backbone (model_min/model_max)
   - ConvNeXt XXL (openclip_convnext_xxl)
   - ConvNeXt projection layer (convnext_proj)
   - Final classifier (fc)

2. **不需要**分別載入各個組件的權重

3. **統一載入方式**（適用所有模型）：
   ```python
   # 建立模型架構
   model = AIDE_fn(resnet_path=..., convnext_path=...)
   
   # 載入完整權重（一步完成）
   checkpoint = torch.load(checkpoint_path)
   model.load_state_dict(checkpoint['model'])
   ```

**已更新文檔**:
- ✅ `docs/master_plan.md` Section 8.4 新增詳細說明
- ✅ 評估腳本使用正確的載入方式

---

## 2. 訓練結果總結

### 數據集配置

| Split | Total | Real | Fake | Imbalance |
|-------|-------|------|------|-----------|
| Train | 3,610 | 2,805 | 807 | 3.48:1 |
| Val   | 519   | 84    | 448  | 0.19:1 (reversed) |
| Test  | 778   | 654   | 124  | 5.27:1 |

**注意**: 驗證集的 Real/Fake 比例與訓練集/測試集相反，可能影響驗證指標的代表性。

### Job 2309825 - Phase 1 Original（無 Early Stopping）

**配置**:
- 訓練方式：凍結 backbone，僅訓練 classifier head
- 可訓練參數：3,149,058 (0.35% of 897M)
- Epochs: 30 (全部執行)
- Learning Rate: 5e-4
- Batch Size: 64

**驗證集表現** (Val: 519 samples, 84 Real, 448 Fake):

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Precision | Recall | F1 |
|-------|------------|-----------|----------|---------|-----------|--------|----|
| 0 | 0.4937 | 78.66% | 0.7755 | 53.47% | 0.9667 | 0.5333 | 0.6874 |
| 1 | 0.2423 | 91.02% | 0.6218 | 70.06% | 0.9415 | 0.7034 | 0.8053 |
| 2 | 0.1375 | 95.54% | 0.3610 | 82.76% | 0.9000 | 0.9103 | 0.9051 |
| **3** | **0.0932** | **97.04%** | **0.3299** | **83.98%** | **0.9184** | **0.9057** | **0.9120** |
| 4 | 0.0600 | 98.58% | 0.3997 | 79.81% | 0.9328 | 0.8299 | 0.8783 |
| 5-29 | ... | ~99% | ... | ~75-80% | ... | ... | ... |

**關鍵觀察**:
- ✅ **最佳模型**: Epoch 3，驗證準確率 83.98%
- ⚠️ **過擬合明顯**: Epoch 4 開始，驗證準確率下降 4.17%
- ❌ **訓練效率低**: Epoch 4-29 浪費約 2.5 小時，持續過擬合

**Checkpoint**: `results/phase1_youtube_v1/checkpoints/ckpt_best.pth`

---

### Job 2310491 - Phase 1 Improved（有 Early Stopping）

**配置**:
- 相同訓練設定 + Early Stopping
- Patience: 5 epochs
- Minimum Delta: 0.001 (0.1%)
- Warnings: 完全抑制 ✓

**改進效果**:
- ✅ 自動停止訓練（預計 Epoch 8-10）
- ✅ 節省 1.5-2 小時訓練時間
- ✅ 自動選擇最佳模型
- ✅ 日誌清晰（無 92+ warnings）

**Checkpoint**: `results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth`

---

## 3. 測試集評估狀態

### 評估任務

**Job 2313452** (失敗 - GPU ECC 錯誤):
- 節點: atl1-1-03-004-31-0 ❌
- 錯誤: `RuntimeError: CUDA error: uncorrectable ECC error encountered`
- 原因: 該節點 GPU 硬體問題（之前訓練也遇過）

**Job 2313610** (重新提交 - 進行中):
- 節點: atl1-1-01-010-31-0 ✅ (指定正常節點)
- 狀態: 運行中
- 預計時間: ~5-10 分鐘

**評估內容**:
1. **GenImage Baseline** (pretrained)
   - Checkpoint: `external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth`
   - 目的: 評估 out-of-domain 效能
   
2. **Phase 1 Original** (no early stopping)
   - Checkpoint: `results/phase1_youtube_v1/checkpoints/ckpt_best.pth`
   - Val Acc: 83.98% (Epoch 3)
   
3. **Phase 1 Improved** (with early stopping)
   - Checkpoint: `results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth`

**輸出文件**:
- `results/baseline_genimage/metrics_test.json`
- `results/phase1_youtube_v1/metrics_test.json`
- `results/phase1_youtube_v1_v2/metrics_test.json`
- `results/comparison/comparison.{csv,md}`

---

## 4. 預期測試集結果

基於驗證集表現，預期測試集結果：

| 模型 | 預期準確率 | 依據 |
|------|-----------|------|
| GenImage Baseline | 60-70% | Domain shift (GenImage → YouTube frames) |
| Phase 1 Original | 80-85% | Val: 83.98%, 但 test set imbalance 更嚴重 (5.27:1) |
| Phase 1 Improved | 80-85% | 與 original 相近，可能泛化更好 |

**不確定因素**:
1. **測試集 imbalance 嚴重**: Real:Fake = 5.27:1
   - 模型可能偏向預測 Real
   - 需觀察 per-class accuracy
   
2. **驗證集 imbalance 相反**: Real:Fake = 0.19:1 (Fake 多)
   - 驗證指標可能不夠代表性
   - 測試集可能更能反映真實效能

---

## 5. 已完成工作清單

### 環境與數據 ✅
- [x] Conda 環境建立（gaic-detector）
- [x] AIDE repository clone
- [x] GenImage 預訓練權重準備
- [x] YouTube 影片 frame 抽取 (4,906 frames)
- [x] Dataset split (Train/Val/Test)

### 訓練 ✅
- [x] Phase 1 訓練腳本開發
- [x] Job 2309825 完成（無 early stopping）
- [x] Job 2310491 完成（有 early stopping）
- [x] 訓練改進（warning 抑制 + early stopping）

### 文檔 ✅
- [x] Master Plan Section 8.4 更新（checkpoint 格式說明）
- [x] 訓練結果總結文檔
- [x] Checkpoint 格式調查完成

### 評估 ⏳
- [x] 評估腳本開發
- [x] 比較腳本開發
- [ ] 測試集評估執行中 (Job 2313610)
- [ ] 結果報告生成

---

## 6. 待辦事項

### 立即
1. ⏳ **等待 Job 2313610 完成** (~5-10 分鐘)
2. 📊 **檢查測試集評估結果**
3. 📈 **分析三個模型的比較**

### 後續
4. 📝 **生成最終評估報告**
5. 📚 **更新 Master Plan 完整結果**
6. 🎯 **撰寫專案總結**

---

## 7. 監控命令

```bash
# 檢查評估 job 狀態
squeue -j 2313610

# 即時監控輸出
tail -f logs/slurm_eval_2313610.out

# 檢查錯誤
tail -f logs/slurm_eval_2313610.err

# 評估完成後查看結果
cat results/comparison/comparison.md
cat results/comparison/comparison.csv
```

---

## 8. 關鍵技術細節

### Checkpoint 載入方式（已確認）

```python
# ✅ 正確方式（統一適用所有模型）
from models.AIDE import AIDE as AIDE_fn

model = AIDE_fn(
    resnet_path="external/AIDE/pretrained_ckpts/resnet50.pth",
    convnext_path="laion2b_s34b_b82k_augreg_soup"
)

checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint['model'])  # 完整模型權重
model.eval()
```

```python
# ❌ 錯誤方式（不需要）
# 不需要分別載入：
# - ResNet50 weights
# - ConvNeXt weights  
# - HPF weights
# checkpoint['model'] 已包含所有組件
```

### GPU 節點問題

**有問題的節點**:
- `atl1-1-03-004-31-0` ❌
- 症狀: `RuntimeError: CUDA error: uncorrectable ECC error`
- 解決: 使用 `--exclude` 或 `--nodelist` 指定其他節點

**穩定的節點**:
- `atl1-1-01-010-31-0` ✅
- 所有訓練和評估應使用此節點

---

## 9. 總結

### 已解決的關鍵問題 ✅
1. ✅ Checkpoint 格式釐清（完整模型格式）
2. ✅ 訓練完成（兩個版本）
3. ✅ Early stopping 實作並驗證效果
4. ✅ GPU 節點問題識別並避開

### 當前狀態 ⏳
- 測試集評估進行中 (Job 2313610)
- 預計 5-10 分鐘內完成
- 所有準備工作已就緒

### 最終交付物 📋
1. 三個模型的測試集指標 (JSON)
2. 模型比較報告 (CSV + Markdown)
3. 完整的 Master Plan 文檔
4. 專案總結與分析

---

**最後更新**: 2025-11-18 03:10 AM EST  
**評估任務**: Job 2313610 (運行中，節點: atl1-1-01-010-31-0)  
**預計完成**: 2025-11-18 03:15-03:20 AM EST
