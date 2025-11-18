## GAICD Detector – Master Plan (v1.0)

### 專案目標

在本專案中整合 **AIDE 模型**（A Sanity Check for AI-generated Image Detection），使用自行從 YouTube 蒐集的 Real/Fake 影片 frame，完成：

- **Phase 1**：只訓練最後 classifier head 的 finetune（凍結所有 backbone）。
- **比較評估**：「原始 AIDE 權重」與「finetune 後模型」在你資料集上的效能（主要指標：Accuracy，輔助：Precision/Recall/F1/AP）。
- **可重現流程**：從 raw video → frame extraction → dedupe → train/val/test split → training → evaluation。

本文件是給專案成員的**工程執行指南**，照順序執行即可。

### 資料收集背景

- **來源**：YouTube 影片（盡量從同幾個平台、同幾種樣式搜尋，但不完美）
- **分類假設**（Phase 1 簡化）：
  - **Real 影片**：整支影片中完全沒有 AI 生成圖像
  - **Fake 影片**：整支影片中每一幀都視為 AI 生成圖像
- **影片長度**：從幾秒到 5 分鐘不等
- **影片大小**：
  - Real: 約 780 MB
  - Fake: 約 280 MB
  - **Class imbalance**：Real 約為 Fake 的 2.8 倍，但最終要看抽取後的 frame 數量來決定是否需要處理

### 參考資料

- **AIDE 論文**：[arXiv:2406.19435v3](https://arxiv.org/abs/2406.19435)
- **AIDE GitHub**：https://github.com/shilinyan99/AIDE
- **AIDE 原始權重**：[Google Drive](https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link)

本文件是給專案成員的工程執行指南，照順序做即可。

---

## 0. 重要配置資訊

### 0.0 SLURM 計算資源配置

**GPU 資源**：
- **使用 GPU**：L40s
- **Account**：`gts-agarg35-ideas_l40s`
- **Partition**：`gpu-l40s`
- **QOS**：`inferno`

**SLURM 提交腳本配置**（`scripts/submit_train.sh`）：
```bash
#SBATCH --account=gts-agarg35-ideas_l40s
#SBATCH --partition=gpu-l40s
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
```

**預訓練權重路徑**：
- **GenImage checkpoint**：`external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth`
- 這是 AIDE 官方在 GenImage 資料集上預訓練的完整模型（3.4GB）
- **直接使用此權重進行 fine-tune**，無需下載其他權重檔案

## 0. Repo 結構與總覽

### 0.1 目前的 repo 結構

在 `GAICD-Detector-Model` 目錄下，目標結構如下：

```text
GAICD-Detector-Model/
  data/                    # 原始影片 & frame 資料（全部 .gitignore）
    fake_video/            # 原始影片目錄（目前已有）
      real/                # Real 影片，來源：YouTube（約 780 MB）
      fake/                # Fake 影片，來源：YouTube（約 280 MB）
    frames_raw/            # 抽出的 frame（中間產物，dedupe 前）
      real/
        {video_id}/
          {video_id}_t{timestamp}.jpg
      fake/
        {video_id}/
          {video_id}_t{timestamp}.jpg
    frames/                # 最終 split 好的 frame（給 AIDE 訓練用）
      train/
        youtube_v1/
          0_real/
          1_fake/
      val/
        youtube_v1/
          0_real/
          1_fake/
      test/
        youtube_v1/
          0_real/
          1_fake/
    metadata/
      videos.csv           # 每支影片的基本資訊（id, label, duration, fps, 等）
      frames_index_raw.csv # 抽取後所有 frame 的 metadata（dedupe 前）
      frames_index.csv     # 最終 split 後的 frame metadata
  docs/
    A Sanity Check for AI-generated Image Detection (AIDE) 2406.19435v3.pdf
    master_plan.md         # 本文件
  external/
    AIDE/                  # 從 https://github.com/shilinyan99/AIDE clone 下來
      .git/                # AIDE 的 git history（保留，但不上傳本專案 repo）
      models/
      data/
      scripts/
      ...
  scripts/                 # 本專案的工具 script
    aide_phase1_utils.py   # Phase 1 模型凍結與建構
    extract_frames.py      # 影片 → frame 抽取 + dedupe
    split_dataset.py       # train/val/test split
    train_phase1.py        # Phase 1 訓練主程式
    train_phase1.sh        # Phase 1 訓練 shell wrapper
    eval_aide_baseline.py  # 評估 baseline AIDE
    eval_aide_phase1.py    # 評估 Phase 1 fine-tuned AIDE
    compare_results.py     # 比較結果並生成報告
  results/                 # 訓練結果與 checkpoint（.gitignore）
    baseline_youtube_v1/
      metrics_test.json
    phase1_youtube_v1/
      checkpoints/
        ckpt_epoch_XX.pth
        ckpt_best.pth
      logs/
        train.log
      metrics/
        val_metrics.json
        test_metrics.json
  .gitignore
  README.md                # 專案說明（之後可補）
```

### 0.2 重要說明

- **`data/` 整個目錄**都 **不進 git**，只在本機或實驗機上存在
- **`results/` 整個目錄**也不進 git（checkpoint 和 log 太大）
- **`external/AIDE`** 是原始 AIDE repo：
  - 我們**盡量不改動**裡面的原始碼，而是在本專案 `scripts/` 中寫包裝層
  - AIDE 的 `.git/` 會保留（方便追蹤上游更新），但不會被推到本專案 repo
  - 若未來真的需要 patch AIDE，在此 repo 中改動，並在 commit message 註明 "patched external/AIDE for GAICD"

---

## 1. Git 與專案初始化

### 1.1 初始化 git 與設定 .gitignore

**步驟 1.1.1：建立 .gitignore**

在專案根目錄建立 `.gitignore`，內容如下：

```gitignore
# Data directories (too large, contains video and frames)
data/

# Results and outputs (checkpoints, logs)
results/
outputs/
logs/

# Python
*.pyc
__pycache__/
*.pyo
*.pyd
.Python
*.so
*.egg-info/
dist/
build/

# Jupyter Notebook
.ipynb_checkpoints/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# AIDE submodule git (keep AIDE's git history but don't push to our repo)
external/AIDE/.git/

# Environment
.env
*.log
```

**步驟 1.1.2：初始化 git**

```bash
cd /storage/home/hcoda1/9/eliu354/r-agarg35-0/projects/GAICD-Detector-Model
git init
git add .gitignore
git commit -m "chore: add .gitignore"
```

**步驟 1.1.3：設定 remote**

```bash
git remote add origin git@github.com:thedannyliu/GAIC-Detector-Model.git
git branch -M main
```

**步驟 1.1.4：第一次 push（專案結構）**

```bash
git add .
git commit -m "feat: initial project structure with master plan"
git push -u origin main
```

### 1.2 Clone AIDE repository

將 AIDE 官方 repo clone 到 `external/` 目錄：

```bash
mkdir -p external
cd external
git clone https://github.com/shilinyan99/AIDE.git
cd ..
```

記錄此步驟到 git：

```bash
git add external/AIDE  # 只會 add AIDE 的檔案，不會 add .git/
git commit -m "feat: clone AIDE repository to external/"
git push
```

> **注意**：因為 `.gitignore` 已排除 `external/AIDE/.git/`，所以 AIDE 的 git history 不會被推到本專案 repo。

---

## 2. 環境建置（conda + AIDE）

### 2.1 建立 conda 環境

專案統一使用：`gaic-detector`

```bash
conda create -n gaic-detector python=3.10 -y
conda activate gaic-detector
```

### 2.2 安裝 AIDE 依賴

在 `GAICD-Detector-Model` 根目錄：

```bash
cd external/AIDE
pip install -r requirements.txt
```

另外建議安裝影片與影像處理套件：

```bash
pip install opencv-python ffmpeg-python tqdm pandas
```

> 若實驗機沒有系統層 ffmpeg，可另外安裝（例如 `sudo apt-get install ffmpeg`），或改用 OpenCV 的解碼器。

### 2.3 測試 AIDE 可否 import

在專案根目錄下開 Python：

```python
import sys
sys.path.append("external/AIDE")
import models.AIDE as aide
```

若沒有錯誤，就代表可以在本 repo 直接使用 AIDE 模型。

---

## 3. 原始資料（Video）規劃

### 3.1 資料條件與假設（Phase 1）

根據你的資料收集流程，Phase 1 採用以下**簡化假設**：

- **Real 影片**：整支影片中**完全沒有** AI 生成圖像
- **Fake 影片**：整支影片中**每一幀**都視為 AI 生成圖像
- **影片長度**：從幾秒到 5 分鐘不等
- **資料來源**：YouTube（盡量從同幾個平台、同幾種樣式搜尋，但不完美）
- **資料大小**：
  - Real: 約 780 MB
  - Fake: 約 280 MB
  - **Class imbalance**：Real 約為 Fake 的 **2.8 倍**
  - 最終是否需要處理 imbalance，要等抽取 frame 後再評估

**Phase 1 暫不處理的情境**（留待未來 Phase 2+）：

- 轉場黑畫面、全白畫面、純文字片頭片尾的 filter
- 影片內混合實拍與 AI 圖像（例如「實拍 + 中間插一段 AI slide」）
- 更精細的時間段切割

### 3.2 原始影片目錄（已有）

你目前的影片已放置在：

```
data/fake_video/
  real/    # Real 影片（約 780 MB）
  fake/    # Fake 影片（約 280 MB）
```

**無需移動**，後續 `extract_frames.py` 會直接從此目錄讀取。

### 3.3 影片 metadata（videos.csv）

在 `data/metadata/videos.csv` 記錄每支影片的基本資訊，欄位示意：

```text
video_id,split,label,path,platform,source_url,duration_sec,fps,width,height,notes
```

- `video_id`：自訂，例如檔名去掉副檔名。
- `split`：先留空，之後 split script 再寫入 train/val/test。
- `label`：0（real）、1（fake）。
- `path`：相對路徑，例如 `data/raw_videos/fake/xxx.mp4`。
- `platform`：YouTube 等。
- `source_url`：原始影片網址。
- `notes`：備註（例如「全為 slide」、「風格：anime」）。

這個表之後可用來做分析與 debug。

---

## 4. Frame 抽取與去重流程

本專案的核心是把影片轉成 frame，讓 AIDE 能吃「圖像」來訓練。

### 4.1 抽 frame 策略

**目標**：從每支影片中抽取固定幀率的 frame，確保畫面變化足夠豐富，但不會過於密集導致重複。

**建議幀率**：

- Phase 1：**2 fps**（每秒 2 幀）
- 理由：
  - 5 分鐘影片（300 秒）→ 約 600 張 frame
  - 如果有 100 支影片，單一 split 約 6 萬張 frame，對 AIDE 規模合理
  - 你的影片畫面變化已相當豐富，2 fps 足夠覆蓋多樣性
  - 不需要「抽得很密」（例如 4 fps），避免相鄰 frame 幾乎一樣

**抽取規則**：

- 每支影片**固定 fps 抽取**（例如 `fps=2`）
- 時間戳均勻分布：0.0s, 0.5s, 1.0s, 1.5s, ...
- **不要太緊密**，確保相鄰 frame 有明顯差異

### 4.2 去掉重複度太高的 frame（輕量 dedupe）

**目的**：避免同一張臉微動、或靜態畫面的 frame 大量重複，讓資料更多樣化。

**Dedupe 流程**（對每支影片）：

1. 依時間排序所有抽出的 frame（天然就是排序好的）
2. 逐一比較**相鄰兩張** frame：
   - 將兩張圖片 resize 到 `64×64`（足夠小以加速計算，又不會太模糊）
   - 轉成 `float32` 並縮放到 `[0,1]`
   - 計算 **normalized L2 distance**：
     ```
     diff = ||img1 - img2||_2 / sqrt(64*64*3)
     ```
   - 若 `diff < threshold`，視為「幾乎一樣」，**丟掉後者**（保留前者）

**建議 threshold 值**：

- **起始值：0.05**（較寬鬆，只丟掉幾乎完全一樣的）
- 可選範圍：
  - `0.02`：非常嚴格，只保留變化明顯的 frame（可能丟掉太多）
  - `0.05`：中等，丟掉靜態或微動的 frame
  - `0.10`：寬鬆，只丟掉幾乎完全相同的 frame

**實驗方式**：

- 用 3~5 支影片（real + fake 各幾支）測試不同 threshold
- 檢查：
  - Dedupe 前後 frame 數量變化（例如從 600 張變成 400 張，丟掉 33%）
  - 隨機抽幾張被丟掉的 frame，視覺檢查是否真的很相似
- 根據結果調整 threshold，確保保留的 frame 多樣但不過度丟棄

**說明**：

- 此策略簡單且有效，不會太複雜
- 讓保留的 frame 更多樣，避免模型學到「同一張臉的微動」而不是「真假差異」

### 4.3 暫時先不做的 filter（之後 Phase 2 可加）

基於你的指示：「先不用做」的部份，只在此備註，不在 Phase 1 實作：

- 去掉：
  - 轉場黑畫面。
  - 全白畫面。
  - 只有文字的片頭片尾。
- 更精準處理「實拍 + AI slide 混在一起」的影片。

未來若要做，可以：

- 黑/白畫面：計算整張圖的平均亮度 + 標準差，小於/大於某門檻直接丟掉。
- 文字畫面：用 OCR 或 text density 判斷，但這會拉高工程複雜度。

### 4.4 抽 frame + dedupe Script 設計

建立 `scripts/extract_frames.py`（之後實作）

**輸入參數：**

- `--input_root`: 影片根目錄，預設 `data/fake_video`
- `--output_root`: Frame 輸出目錄，預設 `data/frames_raw`
- `--metadata_out`: Metadata CSV 輸出路徑，預設 `data/metadata/frames_index_raw.csv`
- `--fps`: 抽取幀率，預設 `2.0`
- `--dedupe_threshold`: Dedupe L2 門檻，預設 `0.05`
- `--dedupe_size`: Dedupe 時 resize 大小，預設 `64`

**輸出：**

1. **Frame 檔案**：
   - 格式：`data/frames_raw/{label_name}/{video_id}/{video_id}_t{timestamp:06.2f}.jpg`
   - `label_name` = `real` or `fake`
   - `timestamp` = 時間戳（秒），例如 `001.50` = 1.5 秒

2. **Metadata CSV**：`data/metadata/frames_index_raw.csv`
   - 欄位：
     ```
     frame_id,video_id,label,path,timestamp_sec,width,height,dedup_kept
     ```
   - `frame_id`：唯一 ID，例如 `{video_id}_t{timestamp}`
   - `label`：0（real）或 1（fake）
   - `dedup_kept`：布林（True/False），是否通過 dedupe 被保留

3. **統計報告**（印在終端或寫入 log）：
   - 每支影片：原始抽取數、dedupe 後保留數、丟棄率
   - 整體：Real/Fake 各多少 frame、總數

**核心步驟（邏輯）：**

1. 掃描 `data/fake_video/real/` 和 `data/fake_video/fake/` 中的所有影片檔案
2. 對每支影片：
   a. 用 OpenCV (`cv2.VideoCapture`) 或 ffmpeg 讀取
   b. 取得影片 FPS、總幀數、解析度
   c. 計算抽取間隔：`interval = video_fps / target_fps`
   d. 按間隔抽取 frame，存入記憶體或暫存
   e. 對抽取的 frame 做 dedupe：
      - Resize 到 64×64，計算相鄰 L2 distance
      - 若 `diff < threshold`，標記後者為 `dedup_kept=False`
   f. 將保留的 frame 存成 JPEG 檔案
   g. 記錄到 CSV
3. 最後匯出 `frames_index_raw.csv` 與統計報告

**實作建議：**

- 用 `tqdm` 顯示進度條
- 用 `multiprocessing` 或 `ThreadPoolExecutor` 加速（如果影片數量多）
- 先用 1~2 支影片測試，確認 fps 和 dedupe threshold 合理

---

## 5. Dataset Split（train/val/test）

### 5.1 為什麼要以「影片」為單位切分

重點：**絕對不能讓同一支影片的 frame 同時出現在 train 和 test**，否則模型會看到相同畫面，只是不同 frame，導致評估嚴重樂觀。

所以：

- Split 單位 = `video_id`。
- 將 video 分到 train/val/test，再把其下所有 frame 依照影片的 split 一起分配。

### 5.2 Split 比例

建議：

- **Train:Val:Test = 70% : 15% : 15%**（以影片數量計）
- **Real / Fake 分開抽樣**：
  - 分別在 real / fake 影片集合內做 70/15/15
  - 再合併為最終 split，確保每個 split 中 real/fake 比例近似原始比例（約 2.8:1）

**Class imbalance 處理**：

- 目前 Real:Fake ≈ 2.8:1（780MB:280MB）
- **Phase 1 先不處理** class imbalance（不做 oversampling/undersampling）
- 理由：
  - 最終 frame 數量可能因為 dedupe 和影片長度差異而改變
  - 等抽取完 frame 後，再評估實際的 class distribution
  - 如果最終 imbalance 嚴重（例如 >5:1），可在訓練時用 weighted loss 或 balanced sampling

### 5.3 Split Script 設計

建立 `scripts/split_dataset.py`

**輸入參數：**

- `--frames_index_raw`: 原始 frame metadata，預設 `data/metadata/frames_index_raw.csv`
- `--frames_raw_root`: 原始 frame 目錄，預設 `data/frames_raw`
- `--frames_split_root`: Split 後的目錄，預設 `data/frames`
- `--metadata_out`: 輸出的 frame index，預設 `data/metadata/frames_index.csv`
- `--train_ratio`: Train 比例，預設 `0.70`
- `--val_ratio`: Val 比例，預設 `0.15`
- `--test_ratio`: Test 比例，預設 `0.15`
- `--seed`: Random seed，預設 `42`
- `--use_symlink`: 是否用 symlink 而非複製，預設 `False`

**輸出：**

1. **更新的 metadata**：`data/metadata/frames_index.csv`
   - 新增 `split` 欄位（train/val/test）

2. **Split 後的 frame 目錄**（AIDE-friendly 結構）：
   ```
   data/frames/
     train/youtube_v1/
       0_real/*.jpg
       1_fake/*.jpg
     val/youtube_v1/
       0_real/*.jpg
       1_fake/*.jpg
     test/youtube_v1/
       0_real/*.jpg
       1_fake/*.jpg
   ```

3. **統計報告**（印在終端或寫入 log）：
   - Train/Val/Test 各有多少支影片
   - Train/Val/Test 各有多少 frame（Real/Fake 分別）
   - Class distribution（確認 Real:Fake 比例）

**核心步驟（邏輯）：**

1. 讀取 `frames_index_raw.csv`
2. 取得所有唯一的 `video_id`，並按 `label` 分組（Real/Fake）
3. 對 Real 和 Fake 分別做 train/val/test split（70/15/15）：
   - 用 `sklearn.model_selection.train_test_split` 或手動 shuffle + 切割
4. 將每個 `video_id` 的所有 frame 分配到對應的 split
5. 根據 split 和 label，將 frame 複製（或 symlink）到目標目錄：
   - `data/frames/{split}/youtube_v1/{label}_*/`
6. 產生最終的 `frames_index.csv`（加上 split 欄位）
7. 印出統計報告

**實作建議**：

- 用 `pandas` 處理 CSV
- 用 `shutil.copy2` 或 `os.symlink` 處理檔案
- 如果檔案系統支援 symlink，建議使用（節省空間）
- 加入 progress bar（`tqdm`）顯示複製進度

### 5.4 與 AIDE 的資料格式對齊

AIDE 的 `TrainDataset` / `TestDataset`（見 `external/AIDE/data/datasets.py`）約定：

- `data_path`（train）是一個目錄，其中每個子目錄代表一個 dataset，例如 `progan` / `stylegan` / `youtube_v1`。
- 在子目錄底下要有 `0_real` 與 `1_fake`。

所以我們可以這樣設定：

- Train:
  - `data_path = data/frames/train`
  - 其中 `youtube_v1/0_real`、`youtube_v1/1_fake` 存放 frame。
- Val/Test:
  - `eval_data_path = data/frames/val/youtube_v1`（或 `data/frames/test/youtube_v1`）。

這樣就能直接重用 AIDE 的 `TrainDataset` / `TestDataset`。

---

## 6. Data Augmentation 策略

你的需求：

- Data aug 參數「從很輕微開始」。
- 架構上 AIDE 本身已經有少量擾動（Gaussian blur, JPEG degradation）。

### 6.1 AIDE 內建的 augmentation（目前狀況）

在 `external/AIDE/data/datasets.py` 可看到：

- `transform_before` 使用 `kornia` 的 `RandomGaussianBlur`、`RandomJPEG`，各自 `p=0.1`。
- 接著將影像 resize 成 256×256 並做 normalize。
- 這些 augmentation 已經包含輕度 blur / 壓縮 artifacts。

### 6.2 建議 Phase 1 設定

**核心原則**：Data augmentation **從很輕微的參數開始**。

為了保持穩定與簡單，Phase 1 先：

- **直接沿用 AIDE 目前的 augmentation 設定**：
  - `RandomGaussianBlur`（`p=0.1`, `kernel_size=3`, `sigma=0.5`）
  - `RandomJPEG`（`p=0.1`, `jpeg_quality=(30, 100)`）
- **不額外加強 augmentation**（例如不加 ColorJitter、RandomRotation 等）
- 優先把重點放在：
  - Frame 抽取品質
  - Dedupe 是否合理
  - Train/Val/Test 分割是否乾淨
  - 模型是否能收斂

**若之後發現 overfitting 或泛化不好**，再考慮（Phase 2）：

- **增加輕度的 brightness/contrast jitter**：
  - 例如 `ColorJitter(brightness=0.05, contrast=0.05)`（非常輕微）
  - 或 `ColorJitter(brightness=0.1, contrast=0.1)`（稍微明顯）
- **微量 random crop / resize jitter**：
  - 例如 `RandomResizedCrop(224, scale=(0.9, 1.0))`
- **增加 blur/JPEG 的機率**：
  - 將 `p=0.1` 提高到 `p=0.2` 或 `p=0.3`

**注意**：你的影片有不同格式（短影音直式、正常橫式），AIDE 會統一 resize 到 256×256，所以不需要額外處理長寬比。

### 6.3 若要加輕量亮度 / 對比度 jitter（之後階段）

可在 `transform_before` 前或中間增加一個步驟（原始 AIDE repo 內或在本 repo 包一層 Dataset），例如使用 `torchvision.transforms.ColorJitter`，但這部分留到 Phase 2 之後再調整。

---

## 7. AIDE 模型與權重整合

### 7.1 使用 AIDE GenImage 預訓練權重

**重要更新**：我們直接使用 AIDE 官方在 GenImage 資料集上預訓練的權重，無需從頭訓練或下載多個分散的權重檔案。

**使用的權重**：
- **GenImage_train.pth**（3.4GB）：AIDE 官方在 GenImage 資料集上預訓練的完整模型
  - 路徑：`external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth`
  - 包含所有組件：
    - HPF (High-pass Filter)
    - ResNet50 backbone (model_min/model_max)
    - ConvNeXt XXL (openclip_convnext_xxl)
    - ConvNeXt projection layer (convnext_proj)
    - Final classifier (fc)

**為什麼這樣做**：
- GenImage_train.pth 是一個完整的 checkpoint，已經包含所有必要的權重
- 直接在這個 checkpoint 上 fine-tune，比從零開始訓練或組合多個權重檔案更簡單
- GenImage 資料集本身就是一個大型 AI 生成圖像檢測資料集，是很好的起點

**不需要額外下載**：
- ~~ResNet50 SRM 權重~~（已包含在 GenImage_train.pth 中）
- ~~Open CLIP ConvNeXt 權重~~（已包含在 GenImage_train.pth 中）
- ~~AIDE base checkpoint~~（直接用 GenImage_train.pth）

> 這個資料夾也可以被 git ignore（例如在專案根 `.gitignore` 加上 `external/AIDE/pretrained_ckpts/`），避免把權重 push 上去。

### 7.2 載入 AIDE GenImage 預訓練模型

使用 `--resume` 參數載入 GenImage_train.pth：

```python
import sys
sys.path.append("external/AIDE")
from models.AIDE import AIDE as AIDE_fn

# 建立模型（使用 pretrained string for ConvNeXt）
model = AIDE_fn(
    resnet_path="external/AIDE/pretrained_ckpts/resnet50.pth",  # 用於架構定義
    convnext_path="laion2b_s34b_b82k_augreg_soup",  # 使用 pretrained string
)

# 載入完整的 GenImage checkpoint
checkpoint = torch.load("external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth")
model.load_state_dict(checkpoint['model'])
model.eval()
```

**訓練時使用 `--resume` 參數**：
```bash
python scripts/train_phase1.py \
  --resume external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
  ...
```

這樣會載入所有預訓練的權重，然後只 fine-tune classifier head。

---

## 8. Phase 1 – 只訓練 classifier head

目標：在你資料集上做「最小侵入」的 finetune：

- 凍結：
  - CLIP backbone（ConvNeXt / open_clip 視覺 trunk） → 在原始 AIDE 中已經 `requires_grad=False`。
  - 高頻 / 低頻 patch CNN backbone（`model_min`、`model_max`）。
  - HPF 卷積層。
- 僅更新：
  - ConvNeXt feature 投影層：`convnext_proj`（Linear, 3072 → 256）。
  - 最終 classifier MLP：`fc`（`Mlp(2048+256, 1024, 2)`）。

### 8.1 決定要改在哪裡凍結

不直接修改 `external/AIDE/models/AIDE.py`，而是在本 repo 寫一個 helper，專門做「Phase 1 凍結策略」：

新增檔案：`scripts/aide_phase1_utils.py`（未來實作），包含：

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "external" / "AIDE"))

from models.AIDE import AIDE as AIDE_fn

def build_aide_phase1(resnet_path: str, convnext_path: str):
    model = AIDE_fn(resnet_path=resnet_path, convnext_path=convnext_path)

    # 1. 先全部凍結
    for p in model.parameters():
        p.requires_grad = False

    # 2. 開啟 convnext_proj + fc 的訓練
    for p in model.convnext_proj.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True

    return model
```

這樣：

- 不動原始 AIDE code。
- Phase 1 非常乾淨：只學最後的 Linear / MLP，外加一層 convnext_proj。

### 8.2 與 AIDE training loop 整合

原始訓練程式在 `external/AIDE/main_finetune.py`，主要流程：

- 建立 model。
- 建 dataset / dataloader。
- 建 optimizer。
- 迴圈訓練。

我們在本 repo 新增一個 Phase 1 wrapper，如 `scripts/train_phase1.py`，流程：

1. 使用 `argparse` 接收：
   - `--data_path`: 例如 `data/frames/train`
   - `--eval_data_path`: 例如 `data/frames/val/youtube_v1`
   - `--resnet_path`, `--convnext_path`
   - `--output_dir`: 例如 `results/phase1_youtube_v1`
   - 其他必要超參數（batch_size, epochs, lr 等）
2. `sys.path.append("external/AIDE")`，import：
   - `TrainDataset`, `TestDataset`
   - optimizer 與 engine（可以直接引用 `external/AIDE/engine_finetune.py` 與 `optim_factory.py`）
3. 使用 `build_aide_phase1` 建立已凍結好 backbones 的 AIDE 模型。
4. 只把 `model.parameters()` 中 `requires_grad=True` 的部分交給 optimizer。

> 因為我們在 `build_aide_phase1` 裡已經把不該訓練的層 `requires_grad=False`，optimizer 只會更新 head。

### 8.3 超參數建議（Phase 1）

初始建議（可之後依實驗調整）：

- Batch size：64（若 GPU memory 不夠，可降到 32 或 16）。
- Epochs：20–30（因為只訓練小 head，一般來說收斂較快）。
- Base LR（blr）：5e-4（可沿用 AIDE 預設）。
- Optimizer：AdamW（沿用 AIDE）。
- Weight decay：1e-4。

將命令封裝在 `scripts/train_phase1.sh`（已實作）：

```bash
#!/usr/bin/env bash
set -e

conda activate gaic-detector
python scripts/train_phase1.py \
  --data_path data/frames/train/youtube_v1 \
  --eval_data_path data/frames/val/youtube_v1 \
  --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
  --convnext_path laion2b_s34b_b82k_augreg_soup \
  --resume external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
  --output_dir results/phase1_youtube_v1 \
  --batch_size 64 \
  --epochs 30
```

**重要參數說明**：
- `--resume`：載入 GenImage 預訓練權重，從這個 checkpoint 開始 fine-tune
- `--data_path`：必須指向包含 `0_real` 和 `1_fake` 子目錄的目錄
- `--convnext_path`：使用 pretrained string 而非本地路徑（AIDE 會自動下載）

### 8.4 Checkpoint 與 log 存放

建議所有 Phase 1 結果放在：

```text
results/phase1_youtube_v1/
  checkpoints/
    ckpt_epoch_XX.pth
    ckpt_best.pth
  logs/
    train.log
    tensorboard/  # 若有需要
  metrics/
    val_metrics.json
```

這個目錄可以在 `.gitignore` 中忽略，只透過 summary 表格記錄關鍵數值。

---

## 8.4 Checkpoint 格式說明

**所有 checkpoint 的統一格式**：

所有保存的 checkpoint（包括 GenImage_train.pth 和訓練產生的 checkpoint）都使用**完整模型格式**：

```python
checkpoint = {
    'model': model.state_dict(),      # 完整的 AIDE 模型權重（所有層）
    'optimizer': optimizer.state_dict(),  # Optimizer 狀態（可選）
    'epoch': int,                     # Epoch 數
    'best_acc': float,                # 最佳驗證準確率（可選）
    'args': Namespace,                # 訓練參數（可選）
}
```

**重要說明**：

1. **`'model'` 包含完整權重**：
   - HPF (High-pass Filter) 層
   - ResNet50 backbone (model_min/model_max)
   - ConvNeXt XXL (openclip_convnext_xxl)
   - ConvNeXt projection layer (convnext_proj)
   - Final classifier (fc)
   - **所有層都在一個 state_dict 中，不需要分別載入**

2. **載入方式**（統一）：
   ```python
   from models.AIDE import AIDE as AIDE_fn
   
   # 建立模型架構
   model = AIDE_fn(
       resnet_path="external/AIDE/pretrained_ckpts/resnet50.pth",
       convnext_path="laion2b_s34b_b82k_augreg_soup"
   )
   
   # 載入權重
   checkpoint = torch.load(checkpoint_path, map_location='cpu')
   model.load_state_dict(checkpoint['model'])
   model.eval()
   ```

3. **不需要**分別載入：
   - ❌ 不需要單獨載入 ResNet50 weights
   - ❌ 不需要單獨載入 ConvNeXt weights
   - ❌ 不需要單獨載入 HPF weights
   - ✅ 一次 `load_state_dict()` 就載入所有組件

4. **三個 checkpoint 的區別**：
   - **GenImage_train.pth**：AIDE 官方在 GenImage 資料集上訓練的完整模型
   - **phase1_youtube_v1/ckpt_best.pth**：在 YouTube frames 上 fine-tune 後的模型（無 early stopping）
   - **phase1_youtube_v1_v2/ckpt_best.pth**：在 YouTube frames 上 fine-tune 後的模型（有 early stopping）

---

## 9. Baseline vs Fine-tuned 評估

目標：量化比較「原始 AIDE」與「Phase 1 finetuned AIDE」在你 frame dataset 上的表現。

### 9.1 Baseline（GenImage 預訓練模型）評估

步驟：

1. 使用相同的 frame dataset（test set 已準備好）。
2. 載入「GenImage 預訓練模型」：
   - 使用 `GenImage_train.pth`，不做任何 fine-tune
   - 這個模型已經在 GenImage 資料集上訓練過，代表「out-of-domain」效能
3. 執行評估：
   ```bash
   python scripts/eval_aide.py \
     --eval_data_path data/frames/test/youtube_v1 \
     --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
     --convnext_path laion2b_s34b_b82k_augreg_soup \
     --resume external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth \
     --output_dir results/baseline_youtube_v1
   ```
4. 計算指標：
   - Accuracy
   - Precision / Recall / F1（for fake class）
   - AP (Average Precision)
5. 將結果存成：`results/baseline_youtube_v1/metrics_test.json`

**Baseline 的意義**：
- 評估 GenImage 預訓練模型在 YouTube 影片 frames 上的「零樣本」效能
- 與 Phase 1 fine-tune 後的效能比較，量化 domain adaptation 的提升

### 9.2 Fine-tuned 模型評估

訓練完成（Phase 1）後：

1. 使用相同的 test set：`data/frames/test/youtube_v1`。
2. 執行評估：
   ```bash
   python scripts/eval_aide.py \
     --eval_data_path data/frames/test/youtube_v1 \
     --resnet_path external/AIDE/pretrained_ckpts/resnet50.pth \
     --convnext_path laion2b_s34b_b82k_augreg_soup \
     --checkpoint results/phase1_youtube_v1/checkpoints/ckpt_best.pth \
     --output_dir results/phase1_youtube_v1
   ```
   **注意**：使用 `--checkpoint` 載入 fine-tuned 模型（而非 `--resume`）
3. 存成：`results/phase1_youtube_v1/metrics_test.json`。

### 9.3 結果比較與整理

撰寫一個簡單的 `scripts/compare_baseline_finetune.py`：

- 讀入兩個 JSON：
  - Baseline metrics。
  - Phase 1 metrics。
- 在終端與 `docs/` 中輸出摘要表，例如（可放在未來 `docs/results_phase1.md`）：

```text
Metric       Baseline   Phase1-Finetune
---------------------------------------
Accuracy     0.78       0.86
Precision    0.80       0.88
Recall       0.76       0.85
F1           0.78       0.86
AP           0.81       0.89
```

這樣就可以清楚呈現「AIDE 原始模型」在你資料上的表現與 finetune 後的提升。

---

## 10. 專案工作拆解（給團隊分工）

可以把整個專案切成幾個「相對獨立」的模組，由不同同事負責：

1. **環境與 AIDE 整合負責人**
   - 完成 conda 環境建立與 `external/AIDE` clone。
   - 下載與管理預訓練權重。
   - 撰寫 `aide_phase1_utils.py`、`train_phase1.py` 的骨架。
2. **資料工程負責人（Video → Frames）**
   - 規劃並實作 `scripts/extract_frames.py`。
   - 定義並維護 `data/metadata/videos.csv`、`frames_index_raw.csv`。
   - 確定 dedupe 門檻合理（用幾支影片試跑、視覺檢查）。
3. **Dataset split & 結構負責人**
   - 實作 `scripts/split_dataset.py`。
   - 最終確保 `data/frames/...` 的結構符合 AIDE `TrainDataset` / `TestDataset` 的需求。
4. **訓練與實驗負責人**
   - 撰寫 `scripts/train_phase1.sh`。
   - 負責挑選超參數、跑實驗、記錄結果。
5. **評估與報告負責人**
   - 實作 baseline 與 Phase 1 的 eval script。
   - 撰寫結果整理文件（例如 `docs/results_phase1.md`）。

每完成一個模組，建議產出：

- 一份簡短 README / doc（放在對應目錄，例如 `scripts/README.md`）。
- 至少一個可以一鍵執行的 script（例如 `bash scripts/train_phase1.sh`）。

---

## 11. 未來 Phase 2+ 的可能延伸（暫不實作）

在 Phase 1 穩定運作後，可以考慮：

1. **Frame 清洗強化**
   - 自動丟棄轉場黑畫面、白畫面、文字居多的畫面。
   - 用 heuristic（亮度 / 對比度 / 文字比例）實作。
2. **影片內混合實拍與 AI 圖像**
   - 對單支影片做更細粒度的時間切割，只保留 AI 圖像的時間段。
   - 需要人工標註或半自動偵測（較花時間）。
3. **解凍部分 backbone**
   - Phase 2：解凍 ResNet 的最後幾層 block，微調高頻 / 低頻 patch CNN。
   - Phase 3：視資料量與成效，再考慮解凍 ConvNeXt 的部分層。
4. **Data augmentation 強化**
   - 根據 overfitting 程度調整 blur / noise / color jitter 的強度與機率。

這些都可以在 Phase 1 完成並確認 pipeline 穩定後，再逐步加入。

---

## 12. Git Workflow（貫穿整個專案）

建議在每個主要步驟完成後都 commit 並 push，方便追蹤進度和回溯。

### 12.1 建議的 commit 節點

| 步驟 | Commit Message | 說明 |
|------|----------------|------|
| 初始化 | `chore: add .gitignore` | 建立 .gitignore |
| 初始化 | `feat: initial project structure with master plan` | 提交專案結構和 master_plan.md |
| Clone AIDE | `feat: clone AIDE repository to external/` | 加入 AIDE 原始碼 |
| 下載權重 | `docs: add pretrained weights download instructions` | 更新文件說明如何下載權重 |
| Frame 抽取 | `feat: add frame extraction script` | 完成 `scripts/extract_frames.py` |
| Frame 抽取 | `docs: add frame extraction results` | 記錄抽取統計（可放在 `docs/` 或 README） |
| Dataset split | `feat: add dataset split script` | 完成 `scripts/split_dataset.py` |
| Dataset split | `docs: add dataset split statistics` | 記錄 train/val/test 分布 |
| Phase 1 模型 | `feat: add Phase 1 model builder and training script` | 完成 `aide_phase1_utils.py` 和 `train_phase1.py` |
| Phase 1 訓練 | `docs: add Phase 1 training results` | 記錄訓練結果（可在 `docs/results_phase1.md`） |
| 評估 | `feat: add baseline and Phase 1 evaluation scripts` | 完成 eval 相關 script |
| 評估 | `docs: add baseline vs Phase 1 comparison` | 記錄最終比較結果 |

### 12.2 Commit 範例

```bash
# 每完成一個功能
git add scripts/extract_frames.py
git commit -m "feat: add frame extraction with dedupe support"
git push

# 更新文件
git add docs/master_plan.md
git commit -m "docs: update master plan with frame extraction details"
git push
```

---

## 13. 完整執行 Checklist

在開始實作前，用下面 Checklist 確認方向一致：

### 13.1 環境準備

- [ ] conda 環境 `gaic-detector` 已建立
- [ ] 已安裝 AIDE 依賴：`pip install -r external/AIDE/requirements.txt`
- [ ] 已安裝其他依賴：`pip install opencv-python pandas tqdm scikit-learn`
- [ ] 可以成功 `import sys; sys.path.append("external/AIDE"); from models.AIDE import AIDE`

### 13.2 資料準備

- [ ] `data/fake_video/real/` 和 `data/fake_video/fake/` 已放好影片
- [ ] 已建立 `data/metadata/` 目錄
- [ ] （可選）已建立 `data/metadata/videos.csv` 記錄影片資訊

### 13.3 Frame 抽取

- [ ] `scripts/extract_frames.py` 已實作
- [ ] 對 1~2 支影片測試，確認：
  - [ ] FPS 設定合理（2 fps）
  - [ ] Dedupe threshold 合理（0.05，可調整）
  - [ ] 輸出的 frame 品質良好
- [ ] 對所有影片執行 `extract_frames.py`
- [ ] `data/metadata/frames_index_raw.csv` 已產生
- [ ] 檢查統計：Real/Fake 各有多少 frame、dedupe 丟棄率

### 13.4 Dataset Split

- [ ] `scripts/split_dataset.py` 已實作
- [ ] 執行 split，產生：
  - [ ] `data/frames/train/youtube_v1/0_real/` 和 `1_fake/`
  - [ ] `data/frames/val/youtube_v1/0_real/` 和 `1_fake/`
  - [ ] `data/frames/test/youtube_v1/0_real/` 和 `1_fake/`
- [ ] `data/metadata/frames_index.csv` 已產生（含 split 欄位）
- [ ] 檢查統計：
  - [ ] Train/Val/Test 影片數量比例正確（70/15/15）
  - [ ] Train/Val/Test frame 數量合理
  - [ ] Real/Fake 在各 split 中比例接近原始比例

### 13.5 AIDE 模型準備

- [x] 已確認 AIDE GenImage 預訓練權重：
  - [x] GenImage_train.pth（3.4GB）已下載
  - [x] 位於 `external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth`
  - [x] 包含所有必要組件（HPF, ResNet, ConvNeXt, classifier）
- [x] `scripts/train_phase1.py` 已實作（使用 AIDE 原始訓練邏輯）
- [x] 測試可以成功載入模型並使用

### 13.6 Phase 1 訓練

- [ ] `scripts/train_phase1.py` 已實作
- [ ] `scripts/train_phase1.sh` 已建立（方便一鍵執行）
- [ ] 確認只有 `convnext_proj` 和 `fc` 的參數 `requires_grad=True`
- [ ] 執行訓練，產生：
  - [ ] `results/phase1_youtube_v1/checkpoints/ckpt_best.pth`
  - [ ] `results/phase1_youtube_v1/logs/train.log`
  - [ ] `results/phase1_youtube_v1/metrics/val_metrics.json`
- [ ] 檢查訓練曲線：Loss 下降、Val Accuracy 提升

### 13.7 評估與比較

- [ ] `scripts/eval_aide_baseline.py` 已實作
- [ ] 執行 baseline 評估，產生 `results/baseline_youtube_v1/metrics_test.json`
- [ ] `scripts/eval_aide_phase1.py` 已實作（或用同一個 script 但載入不同 checkpoint）
- [ ] 執行 Phase 1 評估，產生 `results/phase1_youtube_v1/metrics_test.json`
- [ ] `scripts/compare_results.py` 已實作（比較兩個結果）
- [ ] 產生結果摘要表格（可放在 `docs/results_phase1.md`）

### 13.8 文件與交付

- [ ] `docs/master_plan.md` 已完成並更新
- [ ] （可選）`README.md` 已完成，說明專案目標與使用方式
- [ ] （可選）`docs/results_phase1.md` 已完成，記錄實驗結果
- [ ] 所有重要步驟都有 git commit 記錄
- [ ] 最終版本已 push 到 GitHub

---

## 14. 預期的時間分配（供參考）

| 階段 | 預估時間 | 說明 |
|------|---------|------|
| 環境設置 + AIDE 整合 | 0.5~1 天 | conda, 下載權重, 測試 import |
| Frame 抽取 script 開發 | 1~2 天 | 實作、測試、調整 fps 和 dedupe threshold |
| Frame 抽取執行 | 0.5~1 天 | 對所有影片執行（視影片數量和機器速度） |
| Dataset split script 開發 | 0.5~1 天 | 實作、測試 |
| Dataset split 執行 | 0.5 天 | 執行並驗證結果 |
| Phase 1 訓練 script 開發 | 1~2 天 | 實作模型凍結、訓練流程 |
| Phase 1 訓練執行 | 1~3 天 | 視 GPU 和資料量（20~30 epochs） |
| 評估 script 開發 | 1 天 | 實作 baseline 和 Phase 1 評估 |
| 評估執行與結果整理 | 0.5~1 天 | 執行評估、產生報告 |
| **總計** | **7~13 天** | 實際時間視團隊人數和經驗而定 |

---

## 15. 常見問題與 Debug 策略

### Q1: Frame 抽取太慢怎麼辦？

**可能原因**：
- 影片解碼慢（尤其高解析度影片）
- Dedupe 計算慢

**解決方法**：
- 用多進程（`multiprocessing`）並行處理多支影片
- 降低 dedupe resize 大小（例如從 64 降到 32）
- 用 GPU 加速 dedupe（若有 CUDA）

### Q2: Dedupe 丟掉太多或太少 frame？

**診斷**：
- 視覺檢查被丟掉的 frame，看是否真的很相似
- 調整 threshold：
  - 太少：降低 threshold（例如從 0.05 降到 0.03）
  - 太多：提高 threshold（例如從 0.05 升到 0.08）

### Q3: Train/Val/Test 的 class distribution 差異太大？

**可能原因**：
- Real/Fake 影片長度差異大
- Dedupe 對 Real/Fake 的影響不同

**解決方法**：
- 在 split 時，不僅按影片數量，也考慮 frame 數量
- 用 stratified split（`sklearn` 提供）

### Q4: 訓練時 Loss 不下降或 Val Accuracy 不提升？

**可能原因**：
- Learning rate 太大或太小
- Batch size 太小（不穩定）
- 資料品質問題（例如 Real/Fake 難以區分）

**解決方法**：
- 調整 learning rate（試 1e-4, 5e-4, 1e-3）
- 增加 batch size（若 GPU memory 允許）
- 檢查幾張 Real/Fake frame，確認標籤正確
- 檢查 AIDE 的 data augmentation 是否太強

### Q5: Baseline AIDE 在我的資料上表現很差？

**可能原因**：
- YouTube 影片與 AIDE 訓練資料分布差異大
- 影片壓縮、解析度、風格不同

**解決方法**：
- 這是正常的，正好說明 finetune 的必要性
- 確保 frame 品質良好（不要有黑畫面、文字居多的 frame）
- 檢查資料標籤是否正確

---

## 16. 結語

以上是針對你目前專案設定的**完整工程計畫**：

- **資料來源**：YouTube Real/Fake 影片（Real 780MB, Fake 280MB）
- **Phase 1 目標**：只訓練 AIDE 的 classifier head（凍結所有 backbone）
- **評估目標**：比較原始 AIDE 與 finetune 後的 AIDE 在你資料集上的準確率

**整體流程**：
```
Raw Videos (YouTube)
  ↓ (extract_frames.py)
Frames (2 fps, dedupe)
  ↓ (split_dataset.py)
Train/Val/Test Split
  ↓ (train_phase1.py)
Phase 1 Fine-tuned Model
  ↓ (eval scripts)
Baseline vs Phase 1 Comparison
```

**下一步**：
1. 執行 Section 1（Git 初始化 + .gitignore + clone AIDE）
2. 執行 Section 2（環境建置）
3. 開始實作 Section 4（Frame 抽取）

專案成員可以照著這份文件**一步一步執行**，遇到問題參考 Section 15 的 Debug 策略。祝順利！🚀

