#!/usr/bin/env python3
"""
Split extracted frames into train / val / test sets.

The split is performed at the video level so that no video's frames appear
in more than one split. This prevents data leakage from temporally similar
frames of the same video appearing in both training and evaluation sets.

Real and fake videos are split independently to preserve class balance
across all splits.

Output directory structure (AIDE-compatible):
    data/frames/
      train/youtube_v1/0_real/  1_fake/
      val/youtube_v1/0_real/    1_fake/
      test/youtube_v1/0_real/   1_fake/

Usage:
    python scripts/split_dataset.py \
        --frames_index_raw data/metadata/frames_index_raw.csv \
        --frames_split_root data/frames \
        --metadata_out data/metadata/frames_index.csv \
        --train_ratio 0.70 --val_ratio 0.15 --test_ratio 0.15
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetSplitter:
    """Split a frame collection into train/val/test at the video level."""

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

        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

        np.random.seed(seed)

    def load_frames_metadata(self) -> pd.DataFrame:
        """Load and filter the raw frame metadata CSV."""

        if not self.frames_index_raw.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.frames_index_raw}")

        df = pd.read_csv(self.frames_index_raw)
        logger.info(f"Loaded metadata for {len(df)} frames")

        # Keep only frames that passed deduplication
        df = df[df['dedup_kept'] == True].copy()
        logger.info(f"Kept {len(df)} frames after dedup filter")

        return df

    def split_videos(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign a split label to each frame based on its source video."""

        logger.info("\n" + "=" * 60)
        logger.info("Splitting at the video level")
        logger.info("=" * 60)

        video_groups = df.groupby(['video_id', 'label']).size().reset_index(name='frame_count')

        real_videos = video_groups[video_groups['label'] == 0]['video_id'].values
        fake_videos = video_groups[video_groups['label'] == 1]['video_id'].values

        logger.info(f"\nReal videos: {len(real_videos)}")
        logger.info(f"Fake videos: {len(fake_videos)}")

        # Split real and fake independently to preserve class balance
        real_train, real_temp = train_test_split(
            real_videos, test_size=(self.val_ratio + self.test_ratio), random_state=self.seed
        )
        real_val, real_test = train_test_split(
            real_temp,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.seed
        )

        fake_train, fake_temp = train_test_split(
            fake_videos, test_size=(self.val_ratio + self.test_ratio), random_state=self.seed
        )
        fake_val, fake_test = train_test_split(
            fake_temp,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.seed
        )

        video_split_map = {}
        for vid in real_train: video_split_map[vid] = 'train'
        for vid in real_val:   video_split_map[vid] = 'val'
        for vid in real_test:  video_split_map[vid] = 'test'
        for vid in fake_train: video_split_map[vid] = 'train'
        for vid in fake_val:   video_split_map[vid] = 'val'
        for vid in fake_test:  video_split_map[vid] = 'test'

        df['split'] = df['video_id'].map(video_split_map)

        logger.info(f"\nVideo split result:")
        logger.info(f"  Train: Real={len(real_train)}, Fake={len(fake_train)}, Total={len(real_train)+len(fake_train)}")
        logger.info(f"  Val:   Real={len(real_val)}, Fake={len(fake_val)}, Total={len(real_val)+len(fake_val)}")
        logger.info(f"  Test:  Real={len(real_test)}, Fake={len(fake_test)}, Total={len(real_test)+len(fake_test)}")

        return df

    def copy_frames_to_split_dirs(self, df: pd.DataFrame):
        """Copy (or symlink) frames into the AIDE-compatible directory structure."""

        logger.info("\n" + "=" * 60)
        logger.info("Copying frames to split directories")
        logger.info("=" * 60)

        dataset_name = 'youtube_v1'
        splits = ['train', 'val', 'test']
        label_dirs = {0: '0_real', 1: '1_fake'}

        # Create target directories
        for split in splits:
            for label_int, label_dir in label_dirs.items():
                target_dir = self.frames_split_root / split / dataset_name / label_dir
                target_dir.mkdir(parents=True, exist_ok=True)

        copy_count = 0
        error_count = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Copying frames"):
            split = row['split']
            label_int = row['label']
            label_dir = label_dirs[label_int]

            source_path = Path(row['path'])
            if not source_path.is_absolute():
                project_root = self.frames_index_raw.parents[1]
                source_path = project_root / source_path

            frame_filename = source_path.name
            target_path = self.frames_split_root / split / dataset_name / label_dir / frame_filename

            try:
                if self.use_symlink:
                    if target_path.exists():
                        target_path.unlink()
                    target_path.symlink_to(source_path.resolve())
                else:
                    shutil.copy2(source_path, target_path)
                copy_count += 1
            except Exception as e:
                logger.error(f"Failed: {source_path} -> {target_path}: {e}")
                error_count += 1

        method = "Symlinked" if self.use_symlink else "Copied"
        logger.info(f"\n{method} {copy_count} files")
        if error_count > 0:
            logger.warning(f"Failed: {error_count} files")

    def print_final_statistics(self, df: pd.DataFrame):
        """Print per-split frame counts and class balance."""

        logger.info("\n" + "=" * 60)
        logger.info("Final Statistics")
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
            logger.info(f"  Real:Fake ratio: {ratio:.2f}:1")

        logger.info("\n" + "=" * 60)

    def run(self, metadata_out: Path):
        """Run the full split pipeline."""

        df = self.load_frames_metadata()
        df = self.split_videos(df)
        self.copy_frames_to_split_dirs(df)

        metadata_out = Path(metadata_out)
        metadata_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(metadata_out, index=False)
        logger.info(f"\nUpdated metadata saved to: {metadata_out}")

        self.print_final_statistics(df)

        logger.info("\nDataset split complete!")


def main():
    parser = argparse.ArgumentParser(
        description='Split extracted frames into train/val/test at the video level',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--frames_index_raw', type=str,
                        default='data/metadata/frames_index_raw.csv',
                        help='Raw frame metadata CSV from extract_frames.py')
    parser.add_argument('--frames_raw_root', type=str, default='data/frames_raw',
                        help='Directory containing raw extracted frames')
    parser.add_argument('--frames_split_root', type=str, default='data/frames',
                        help='Output root for split frame directories')
    parser.add_argument('--metadata_out', type=str,
                        default='data/metadata/frames_index.csv',
                        help='Path to save the updated metadata CSV with split labels')
    parser.add_argument('--train_ratio', type=float, default=0.70,
                        help='Fraction of videos for training')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Fraction of videos for validation')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Fraction of videos for testing')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--use_symlink', action='store_true',
                        help='Use symlinks instead of copying files (saves disk space)')

    args = parser.parse_args()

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

    splitter.run(metadata_out=args.metadata_out)

    logger.info("\nNext step: download AIDE weights and run python scripts/train_phase1.py")


if __name__ == '__main__':
    main()
