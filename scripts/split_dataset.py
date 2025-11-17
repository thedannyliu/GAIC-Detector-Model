#!/usr/bin/env python3
"""
將抽取的 frame 分割成 train/val/test set

根據 master_plan.md Section 5 的規格實作
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import logging
from sklearn.model_selection import train_test_split

# 設定 logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetSplitter:
    """Dataset 分割器"""
    
    def __init__(
        self,
        frames_index_raw: Path,
        frames_raw_root: Path,
        frames_split_root: Path,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        use_symlink: bool = False
    ):
        self.frames_index_raw = Path(frames_index_raw)
        self.frames_raw_root = Path(frames_raw_root)
        self.frames_split_root = Path(frames_split_root)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.use_symlink = use_symlink
        
        # 驗證比例總和為 1
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(f"Split 比例總和必須為 1.0，目前為 {total_ratio}")
        
        np.random.seed(seed)
        
    def load_frames_metadata(self) -> pd.DataFrame:
        """載入 frame metadata"""
        
        if not self.frames_index_raw.exists():
            raise FileNotFoundError(f"找不到 metadata 檔案: {self.frames_index_raw}")
        
        df = pd.read_csv(self.frames_index_raw)
        logger.info(f"載入 {len(df)} 張 frame 的 metadata")
        
        # 只保留 dedup_kept=True 的 frame
        df = df[df['dedup_kept'] == True].copy()
        logger.info(f"保留 {len(df)} 張通過 dedupe 的 frame")
        
        return df
    
    def split_videos(self, df: pd.DataFrame) -> pd.DataFrame:
        """以影片為單位進行 split"""
        
        logger.info("\n" + "=" * 60)
        logger.info("以影片為單位進行 split")
        logger.info("=" * 60)
        
        # 取得所有唯一的 video_id 並按 label 分組
        video_groups = df.groupby(['video_id', 'label']).size().reset_index(name='frame_count')
        
        real_videos = video_groups[video_groups['label'] == 0]['video_id'].values
        fake_videos = video_groups[video_groups['label'] == 1]['video_id'].values
        
        logger.info(f"\nReal 影片: {len(real_videos)} 支")
        logger.info(f"Fake 影片: {len(fake_videos)} 支")
        
        # 分別對 Real 和 Fake 做 split
        real_train, real_temp = train_test_split(
            real_videos,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.seed
        )
        
        real_val, real_test = train_test_split(
            real_temp,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.seed
        )
        
        fake_train, fake_temp = train_test_split(
            fake_videos,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.seed
        )
        
        fake_val, fake_test = train_test_split(
            fake_temp,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.seed
        )
        
        # 建立 video_id -> split 的映射
        video_split_map = {}
        
        for vid in real_train:
            video_split_map[vid] = 'train'
        for vid in real_val:
            video_split_map[vid] = 'val'
        for vid in real_test:
            video_split_map[vid] = 'test'
        
        for vid in fake_train:
            video_split_map[vid] = 'train'
        for vid in fake_val:
            video_split_map[vid] = 'val'
        for vid in fake_test:
            video_split_map[vid] = 'test'
        
        # 將 split 資訊加入 dataframe
        df['split'] = df['video_id'].map(video_split_map)
        
        # 印出統計
        logger.info(f"\nSplit 結果（影片數量）:")
        logger.info(f"  Train: Real={len(real_train)}, Fake={len(fake_train)}, Total={len(real_train)+len(fake_train)}")
        logger.info(f"  Val:   Real={len(real_val)}, Fake={len(fake_val)}, Total={len(real_val)+len(fake_val)}")
        logger.info(f"  Test:  Real={len(real_test)}, Fake={len(fake_test)}, Total={len(real_test)+len(fake_test)}")
        
        return df
    
    def copy_frames_to_split_dirs(self, df: pd.DataFrame):
        """將 frame 複製到 split 目錄"""
        
        logger.info("\n" + "=" * 60)
        logger.info("複製 frame 到 split 目錄")
        logger.info("=" * 60)
        
        # AIDE 需要的目錄結構
        # data/frames/{split}/youtube_v1/{label_dir}/
        
        dataset_name = 'youtube_v1'
        
        splits = ['train', 'val', 'test']
        label_dirs = {0: '0_real', 1: '1_fake'}
        
        # 建立目錄
        for split in splits:
            for label_int, label_dir in label_dirs.items():
                target_dir = self.frames_split_root / split / dataset_name / label_dir
                target_dir.mkdir(parents=True, exist_ok=True)
        
        # 複製檔案
        copy_count = 0
        error_count = 0
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="複製 frames"):
            split = row['split']
            label_int = row['label']
            label_dir = label_dirs[label_int]
            
            # 原始路徑
            # path 欄位格式: data/frames_raw/real/video_id/frame.jpg
            source_path = Path(row['path'])
            if not source_path.is_absolute():
                # 如果是相對路徑，需要從專案根目錄開始
                project_root = self.frames_index_raw.parents[1]
                source_path = project_root / source_path
            
            # 目標路徑
            frame_filename = source_path.name
            target_path = self.frames_split_root / split / dataset_name / label_dir / frame_filename
            
            # 複製或 symlink
            try:
                if self.use_symlink:
                    if target_path.exists():
                        target_path.unlink()
                    target_path.symlink_to(source_path.resolve())
                else:
                    shutil.copy2(source_path, target_path)
                copy_count += 1
            except Exception as e:
                logger.error(f"複製失敗: {source_path} -> {target_path}")
                logger.error(f"  錯誤: {e}")
                error_count += 1
        
        method = "Symlink" if self.use_symlink else "複製"
        logger.info(f"\n✓ {method} 完成: {copy_count} 個檔案")
        if error_count > 0:
            logger.warning(f"⚠ 失敗: {error_count} 個檔案")
    
    def print_final_statistics(self, df: pd.DataFrame):
        """印出最終統計"""
        
        logger.info("\n" + "=" * 60)
        logger.info("最終統計")
        logger.info("=" * 60)
        
        for split in ['train', 'val', 'test']:
            split_df = df[df['split'] == split]
            real_count = len(split_df[split_df['label'] == 0])
            fake_count = len(split_df[split_df['label'] == 1])
            total = len(split_df)
            ratio = real_count / fake_count if fake_count > 0 else 0
            
            logger.info(f"\n{split.upper()}:")
            logger.info(f"  Real: {real_count} frames")
            logger.info(f"  Fake: {fake_count} frames")
            logger.info(f"  Total: {total} frames")
            logger.info(f"  Real:Fake 比例: {ratio:.2f}:1")
        
        logger.info("\n" + "=" * 60)
    
    def run(self, metadata_out: Path):
        """執行完整的 split 流程"""
        
        # 1. 載入 metadata
        df = self.load_frames_metadata()
        
        # 2. 以影片為單位做 split
        df = self.split_videos(df)
        
        # 3. 複製 frame 到 split 目錄
        self.copy_frames_to_split_dirs(df)
        
        # 4. 儲存更新後的 metadata
        metadata_out = Path(metadata_out)
        metadata_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(metadata_out, index=False)
        logger.info(f"\n✓ 更新的 metadata 已儲存到: {metadata_out}")
        
        # 5. 印出統計
        self.print_final_statistics(df)
        
        logger.info("\n✓ Dataset split 完成！")


def main():
    parser = argparse.ArgumentParser(
        description='將抽取的 frame 分割成 train/val/test set',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--frames_index_raw',
        type=str,
        default='data/metadata/frames_index_raw.csv',
        help='原始 frame metadata CSV'
    )
    
    parser.add_argument(
        '--frames_raw_root',
        type=str,
        default='data/frames_raw',
        help='原始 frame 目錄'
    )
    
    parser.add_argument(
        '--frames_split_root',
        type=str,
        default='data/frames',
        help='Split 後的 frame 目錄'
    )
    
    parser.add_argument(
        '--metadata_out',
        type=str,
        default='data/metadata/frames_index.csv',
        help='輸出的 frame metadata CSV'
    )
    
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.70,
        help='Train set 比例'
    )
    
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Validation set 比例'
    )
    
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='Test set 比例'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    parser.add_argument(
        '--use_symlink',
        action='store_true',
        help='使用 symlink 而非複製檔案（節省空間）'
    )
    
    args = parser.parse_args()
    
    # 建立 DatasetSplitter
    splitter = DatasetSplitter(
        frames_index_raw=args.frames_index_raw,
        frames_raw_root=args.frames_raw_root,
        frames_split_root=args.frames_split_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        use_symlink=args.use_symlink
    )
    
    # 執行 split
    splitter.run(metadata_out=args.metadata_out)
    
    logger.info(f"\n下一步: 下載 AIDE 權重並執行 python scripts/train_phase1.py")


if __name__ == '__main__':
    main()
