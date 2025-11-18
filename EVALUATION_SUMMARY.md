# AIDE Model Evaluation Summary

## 📊 總體結果

評估了三個模型在測試集上的表現（777 張圖片：653 Real, 124 Fake）：

| Model | Accuracy | ROC-AUC | 改進 |
|-------|----------|---------|------|
| **GenImage Baseline** | 70.66% | 0.7653 | - |
| **Phase 1 Original** | 77.86% | 0.9271 | +7.20% |
| **Phase 1 Improved** ✅ | **79.92%** | **0.9447** | **+9.27%** |

## 🏆 最佳模型：Phase 1 Improved (With Early Stopping)

### 關鍵優勢：
1. **最高準確率**：79.92%（比 baseline 提升 9.27%）
2. **最高 ROC-AUC**：0.9447（比 baseline 提升 23.4%）
3. **最佳假影片檢測**：91.13% recall（幾乎不會漏掉假影片）
4. **訓練更快**：Early stopping 在 epoch 3 就停止，節省 ~1.5-2 小時

### 性能細節：

#### Real Images (653 samples)
- Precision: **97.88%**（很少誤判真影片為假）
- Recall: 77.79%（77.8% 的真影片被正確識別）
- F1-Score: 0.8669

#### Fake Images (124 samples)
- Precision: 43.80%（偵測到的假影片有約一半是誤報）
- Recall: **91.13%**（91.1% 的假影片被正確識別）
- F1-Score: 0.5916

## 🔍 混淆矩陣比較

### GenImage Baseline
```
                  Predicted
                  Real  Fake
Actual Real       459   194  (29.7% 假陽性率)
       Fake        34    90  (27.4% 假陰性率)
```

### Phase 1 Original (No Early Stopping)
```
                  Predicted
                  Real  Fake
Actual Real       493   160  (24.5% 假陽性率)
       Fake        12   112  (9.7% 假陰性率) ✅
```

### Phase 1 Improved (With Early Stopping) ✅ 最佳
```
                  Predicted
                  Real  Fake
Actual Real       508   145  (22.2% 假陽性率) ✅
       Fake        11   113  (8.9% 假陰性率) ✅✅
```

## 📈 改進分析

### Fine-tuning 效果（vs Baseline）

| 指標 | Phase 1 Original | Phase 1 Improved |
|------|------------------|------------------|
| Accuracy | +10.2% | **+13.1%** |
| ROC-AUC | +21.1% | **+23.4%** |
| AP | +35.3% | +35.7% |
| Real F1 | +6.3% | +8.2% |
| Fake F1 | +28.2% | **+34.1%** |

### Early Stopping 效果

Phase 1 Improved vs Phase 1 Original：
- **Accuracy**: +2.06%（79.92% vs 77.86%）
- **ROC-AUC**: +1.76%（0.9447 vs 0.9271）
- **訓練時間節省**：~50%（3 epochs vs 預計 6-7 epochs）
- **結論**：Early stopping 不僅節省時間，還提升了模型性能！

## 💡 關鍵發現

### ✅ 優點
1. **Fine-tuning 非常有效**：相比 GenImage baseline，準確率提升 9.27%
2. **Fake 檢測優秀**：91.13% recall，幾乎不會漏掉假影片（只有 11/124 漏檢）
3. **Real 精確度高**：97.88% precision，很少誤判真影片
4. **Early stopping 有益**：不僅省時，還改善了性能

### ⚠️ 需要改進的地方
1. **Fake precision 較低**（43.80%）：
   - 偵測為 Fake 的影片中，有一半以上其實是 Real
   - 145 個 Real 影片被誤判為 Fake（22.2% 假陽性率）
   
2. **類別不平衡影響**：
   - 測試集比例 5.27:1（Real:Fake）
   - 模型可能偏向預測 Real

3. **Real recall 可提升**：
   - 77.79% 意味著 22.2% 的真影片被誤判

## 📁 生成文件

所有評估結果已保存：
- 📊 **CSV**：`results/comparison/comparison.csv`
- 📝 **Markdown**：`results/comparison/comparison.md`
- 📈 **個別模型結果**：
  - `results/baseline_genimage/metrics_test.json`
  - `results/phase1_youtube_v1/metrics_test.json`
  - `results/phase1_youtube_v1_v2/metrics_test.json`

## 🎯 建議後續工作

1. **解決類別不平衡**：
   - 使用 weighted loss
   - 調整 decision threshold
   - 收集更多 Fake 樣本

2. **降低假陽性率**：
   - 針對常被誤判的 Real 影片類型進行分析
   - 考慮使用 focal loss

3. **Phase 2 訓練**：
   - 使用 Phase 1 Improved 作為起點
   - 繼續在更大/更多樣化的數據集上訓練

4. **模型部署**：
   - Phase 1 Improved 可用於實際應用
   - 需要根據應用場景調整 threshold（降低假陽性或假陰性）
