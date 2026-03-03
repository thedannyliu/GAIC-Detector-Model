#!/usr/bin/env python3
"""
Extract frames from videos with near-duplicate filtering.

Reads real and fake videos from the raw video directory, extracts frames
at a given FPS, removes near-duplicates using normalized L2 distance, and
saves the kept frames together with a metadata CSV.

Usage:
    python scripts/extract_frames.py \
        --input_root  data/fake_video \
        --output_root data/frames_raw \
        --metadata_out data/metadata/frames_index_raw.csv \
        --fps 2.0 \
        --dedupe_threshold 0.05
"""

import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys
import logging
from typing import List, Tuple, Dict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FrameExtractor:
    """Extract frames from a collection of videos with deduplication."""

    def __init__(
        self,
        input_root: Path,
        output_root: Path,
        fps: float = 2.0,
        dedupe_threshold: float = 0.05,
        dedupe_size: int = 64
    ):
        self.input_root = Path(input_root)
        self.output_root = Path(output_root)
        self.fps = fps
        self.dedupe_threshold = dedupe_threshold
        self.dedupe_size = dedupe_size

        self.output_root.mkdir(parents=True, exist_ok=True)
        self.frames_metadata = []

    def get_video_files(self, label: str) -> List[Path]:
        """Return all video files in the given label sub-directory."""
        video_dir = self.input_root / label
        if not video_dir.exists():
            logger.warning(f"Directory not found: {video_dir}")
            return []

        video_extensions = ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv']
        video_files = []
        for ext in video_extensions:
            video_files.extend(video_dir.glob(f"*{ext}"))
            video_files.extend(video_dir.glob(f"*{ext.upper()}"))

        return sorted(video_files)

    def extract_frames_from_video(
        self,
        video_path: Path,
        label: str,
        label_int: int
    ) -> Dict:
        """Extract and deduplicate frames from a single video.

        Returns a dict with extraction statistics, or None on failure.
        """

        video_id = video_path.stem
        logger.info(f"Processing: {video_id} (label={label})")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        logger.info(f"  Info: {width}x{height}, {video_fps:.2f} fps, {duration:.2f}s")

        frame_interval = video_fps / self.fps if video_fps > 0 else 1

        output_dir = self.output_root / label / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Extract frames at the target FPS
        extracted_frames = []
        frame_idx = 0
        extracted_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / video_fps if video_fps > 0 else frame_idx

            if frame_idx % int(frame_interval) == 0:
                extracted_frames.append({
                    'frame': frame,
                    'timestamp': timestamp,
                    'frame_idx': frame_idx
                })
                extracted_count += 1

            frame_idx += 1

        cap.release()
        logger.info(f"  Extracted {extracted_count} frames (interval={frame_interval:.2f})")

        # Remove near-duplicates
        deduped_frames = self.dedupe_frames(extracted_frames)
        logger.info(
            f"  After dedup: {len(deduped_frames)} kept, "
            f"{extracted_count - len(deduped_frames)} discarded"
        )

        # Save frames and collect metadata
        for frame_data in deduped_frames:
            timestamp = frame_data['timestamp']
            frame = frame_data['frame']

            frame_filename = f"{video_id}_t{timestamp:06.2f}.jpg"
            frame_path = output_dir / frame_filename

            cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            frame_id = f"{video_id}_t{timestamp:06.2f}"
            self.frames_metadata.append({
                'frame_id': frame_id,
                'video_id': video_id,
                'label': label_int,
                'path': str(frame_path.relative_to(self.output_root.parent)),
                'timestamp_sec': timestamp,
                'width': width,
                'height': height,
                'dedup_kept': True
            })

        return {
            'video_id': video_id,
            'label': label,
            'extracted': extracted_count,
            'kept': len(deduped_frames),
            'discarded': extracted_count - len(deduped_frames),
            'duration': duration,
            'fps': video_fps,
            'width': width,
            'height': height
        }

    def dedupe_frames(self, frames: List[Dict]) -> List[Dict]:
        """Remove consecutive frames that are too similar.

        Compares each frame to the last kept frame using normalized L2
        distance on a downsampled version. Frames below the threshold are
        discarded.
        """

        if len(frames) <= 1:
            return frames

        kept_frames = [frames[0]]  # Always keep the first frame

        for i in range(1, len(frames)):
            curr_frame = frames[i]['frame']
            prev_frame = kept_frames[-1]['frame']

            if self.frames_are_similar(prev_frame, curr_frame):
                continue  # Too similar — discard
            else:
                kept_frames.append(frames[i])

        return kept_frames

    def frames_are_similar(self, frame1: np.ndarray, frame2: np.ndarray) -> bool:
        """Return True if two frames are visually very similar."""

        small1 = cv2.resize(frame1, (self.dedupe_size, self.dedupe_size))
        small2 = cv2.resize(frame2, (self.dedupe_size, self.dedupe_size))

        small1 = small1.astype(np.float32) / 255.0
        small2 = small2.astype(np.float32) / 255.0

        diff = np.linalg.norm(small1 - small2)
        normalized_diff = diff / np.sqrt(self.dedupe_size * self.dedupe_size * 3)

        return normalized_diff < self.dedupe_threshold

    def process_all_videos(self):
        """Process all real and fake videos."""

        logger.info("=" * 60)
        logger.info("Starting frame extraction")
        logger.info("=" * 60)

        logger.info("\nProcessing real videos...")
        real_videos = self.get_video_files('real')
        logger.info(f"Found {len(real_videos)} real videos")

        real_stats = []
        for video_path in tqdm(real_videos, desc="Real videos"):
            stats = self.extract_frames_from_video(video_path, 'real', label_int=0)
            if stats:
                real_stats.append(stats)

        logger.info("\nProcessing fake videos...")
        fake_videos = self.get_video_files('fake')
        logger.info(f"Found {len(fake_videos)} fake videos")

        fake_stats = []
        for video_path in tqdm(fake_videos, desc="Fake videos"):
            stats = self.extract_frames_from_video(video_path, 'fake', label_int=1)
            if stats:
                fake_stats.append(stats)

        return real_stats, fake_stats

    def save_metadata(self, output_path: Path):
        """Save frame metadata to a CSV file."""

        df = pd.DataFrame(self.frames_metadata)
        df.to_csv(output_path, index=False)
        logger.info(f"\nMetadata saved to: {output_path}")
        logger.info(f"  Total frames: {len(df)}")

    def print_summary(self, real_stats: List[Dict], fake_stats: List[Dict]):
        """Print extraction statistics."""

        logger.info("\n" + "=" * 60)
        logger.info("Extraction Summary")
        logger.info("=" * 60)

        if real_stats:
            total_extracted_real = sum(s['extracted'] for s in real_stats)
            total_kept_real = sum(s['kept'] for s in real_stats)
            total_discarded_real = sum(s['discarded'] for s in real_stats)
            discard_rate_real = (total_discarded_real / total_extracted_real * 100) if total_extracted_real > 0 else 0

            logger.info(f"\nReal videos:")
            logger.info(f"  Count:     {len(real_stats)}")
            logger.info(f"  Extracted: {total_extracted_real}")
            logger.info(f"  Kept:      {total_kept_real}")
            logger.info(f"  Discarded: {total_discarded_real} ({discard_rate_real:.1f}%)")

        if fake_stats:
            total_extracted_fake = sum(s['extracted'] for s in fake_stats)
            total_kept_fake = sum(s['kept'] for s in fake_stats)
            total_discarded_fake = sum(s['discarded'] for s in fake_stats)
            discard_rate_fake = (total_discarded_fake / total_extracted_fake * 100) if total_extracted_fake > 0 else 0

            logger.info(f"\nFake videos:")
            logger.info(f"  Count:     {len(fake_stats)}")
            logger.info(f"  Extracted: {total_extracted_fake}")
            logger.info(f"  Kept:      {total_kept_fake}")
            logger.info(f"  Discarded: {total_discarded_fake} ({discard_rate_fake:.1f}%)")

        if real_stats and fake_stats:
            total_kept = total_kept_real + total_kept_fake
            ratio = total_kept_real / total_kept_fake if total_kept_fake > 0 else 0

            logger.info(f"\nTotal kept frames: {total_kept}")
            logger.info(f"Real:Fake ratio:   {ratio:.2f}:1")

        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Extract frames from videos with near-duplicate filtering',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--input_root', type=str, default='data/fake_video',
                        help='Root directory containing real/ and fake/ video folders')
    parser.add_argument('--output_root', type=str, default='data/frames_raw',
                        help='Output directory for extracted frames')
    parser.add_argument('--metadata_out', type=str, default='data/metadata/frames_index_raw.csv',
                        help='Path to save the frame metadata CSV')
    parser.add_argument('--fps', type=float, default=2.0,
                        help='Frames to extract per second')
    parser.add_argument('--dedupe_threshold', type=float, default=0.05,
                        help='Normalized L2 distance threshold for duplicate detection (0.02=strict, 0.10=loose)')
    parser.add_argument('--dedupe_size', type=int, default=64,
                        help='Image size for fast deduplication comparison')

    args = parser.parse_args()

    Path(args.metadata_out).parent.mkdir(parents=True, exist_ok=True)

    extractor = FrameExtractor(
        input_root=args.input_root,
        output_root=args.output_root,
        fps=args.fps,
        dedupe_threshold=args.dedupe_threshold,
        dedupe_size=args.dedupe_size
    )

    real_stats, fake_stats = extractor.process_all_videos()
    extractor.save_metadata(Path(args.metadata_out))
    extractor.print_summary(real_stats, fake_stats)

    logger.info("\nFrame extraction complete!")
    logger.info("Next step: python scripts/split_dataset.py")


if __name__ == '__main__':
    main()
