# AIDE 預訓練權重下載指南

## 權重來源

**Google Drive 連結**：https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link

## 下載方式

### 方法 1：手動下載（推薦）

1. 點擊上面的 Google Drive 連結
2. 下載檔案（可能是 `aide_weights.zip` 或類似名稱）
3. 解壓縮後，將權重檔案放置到以下目錄：
   ```
   external/AIDE/pretrained_ckpts/
   ```

### 方法 2：使用 gdown（如果環境支援）

```bash
# 安裝 gdown
pip install gdown

# 建立目錄
mkdir -p external/AIDE/pretrained_ckpts

# 下載（需要替換成正確的檔案 ID）
gdown 1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz -O external/AIDE/pretrained_ckpts/aide_weights.zip

# 解壓縮
cd external/AIDE/pretrained_ckpts
unzip aide_weights.zip
```

## 預期的權重檔案

下載並解壓後，應該包含以下檔案：

```
external/AIDE/pretrained_ckpts/
├── resnet50.pth              # ResNet50 SRM backbone
├── open_clip_pytorch_model.bin  # Open CLIP ConvNeXt weights
└── (可選) aide_base.pth      # AIDE 整體 checkpoint
```

## 驗證權重

下載完成後，執行以下命令驗證：

```bash
python scripts/check_aide_weights.py
```

## 注意事項

- 權重檔案通常很大（數百 MB 到數 GB），下載需要時間
- 這些檔案已被 `.gitignore` 排除，不會被推到 GitHub
- 如果檔案結構不同，請參考 AIDE 官方文件調整路徑
