#!/usr/bin/env python3
"""
從影片中抽取 frame 並進行 dedupe

根據 master_plan.md Section 4 的規格實作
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

# 設定 logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FrameExtractor:
    """影片 Frame 抽取器"""
    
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
        
        # 確保輸出目錄存在
        self.output_root.mkdir(parents=True, exist_ok=True)
        
        # 用於收集 metadata
        self.frames_metadata = []
        
    def get_video_files(self, label: str) -> List[Path]:
        """取得指定標籤的所有影片檔案"""
        video_dir = self.input_root / label
        if not video_dir.exists():
            logger.warning(f"目錄不存在: {video_dir}")
            return []
        
        # 支援的影片格式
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
        """從單一影片抽取 frame"""
        
        video_id = video_path.stem
        logger.info(f"處理影片: {video_id} (label={label})")
        
        # 開啟影片
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"無法開啟影片: {video_path}")
            return None
        
        # 取得影片資訊
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / video_fps if video_fps > 0 else 0
        
        logger.info(f"  影片資訊: {width}x{height}, {video_fps:.2f} fps, {duration:.2f}s")
        
        # 計算抽取間隔
        frame_interval = video_fps / self.fps if video_fps > 0 else 1
        
        # 建立輸出目錄
        output_dir = self.output_root / label / video_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 抽取 frame
        extracted_frames = []
        frame_idx = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 計算時間戳
            timestamp = frame_idx / video_fps if video_fps > 0 else frame_idx
            
            # 判斷是否需要抽取此 frame
            if frame_idx % int(frame_interval) == 0:
                extracted_frames.append({
                    'frame': frame,
                    'timestamp': timestamp,
                    'frame_idx': frame_idx
                })
                extracted_count += 1
            
            frame_idx += 1
        
        cap.release()
        logger.info(f"  抽取了 {extracted_count} 張 frame（間隔={frame_interval:.2f}）")
        
        # Dedupe
        deduped_frames = self.dedupe_frames(extracted_frames)
        logger.info(f"  Dedupe 後保留 {len(deduped_frames)} 張 frame（丟棄 {extracted_count - len(deduped_frames)} 張）")
        
        # 儲存 frame 並收集 metadata
        for frame_data in deduped_frames:
            timestamp = frame_data['timestamp']
            frame = frame_data['frame']
            
            # 檔名格式: {video_id}_t{timestamp:06.2f}.jpg
            frame_filename = f"{video_id}_t{timestamp:06.2f}.jpg"
            frame_path = output_dir / frame_filename
            
            # 儲存 JPEG
            cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            # 記錄 metadata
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
        """去除重複度高的 frame"""
        
        if len(frames) <= 1:
            return frames
        
        kept_frames = [frames[0]]  # 永遠保留第一張
        
        for i in range(1, len(frames)):
            curr_frame = frames[i]['frame']
            prev_frame = kept_frames[-1]['frame']
            
            # 比較兩張 frame 的相似度
            if self.frames_are_similar(prev_frame, curr_frame):
                # 太相似，丟棄
                continue
            else:
                # 不相似，保留
                kept_frames.append(frames[i])
        
        return kept_frames
    
    def frames_are_similar(self, frame1: np.ndarray, frame2: np.ndarray) -> bool:
        """判斷兩張 frame 是否相似"""
        
        # Resize 到小尺寸加速計算
        small1 = cv2.resize(frame1, (self.dedupe_size, self.dedupe_size))
        small2 = cv2.resize(frame2, (self.dedupe_size, self.dedupe_size))
        
        # 轉成 float 並正規化到 [0, 1]
        small1 = small1.astype(np.float32) / 255.0
        small2 = small2.astype(np.float32) / 255.0
        
        # 計算 normalized L2 distance
        diff = np.linalg.norm(small1 - small2)
        normalized_diff = diff / np.sqrt(self.dedupe_size * self.dedupe_size * 3)
        
        return normalized_diff < self.dedupe_threshold
    
    def process_all_videos(self):
        """處理所有影片"""
        
        logger.info("=" * 60)
        logger.info("開始抽取 Frame")
        logger.info("=" * 60)
        
        # 處理 Real 影片
        logger.info("\n處理 Real 影片...")
        real_videos = self.get_video_files('real')
        logger.info(f"找到 {len(real_videos)} 支 Real 影片")
        
        real_stats = []
        for video_path in tqdm(real_videos, desc="Real videos"):
            stats = self.extract_frames_from_video(video_path, 'real', label_int=0)
            if stats:
                real_stats.append(stats)
        
        # 處理 Fake 影片
        logger.info("\n處理 Fake 影片...")
        fake_videos = self.get_video_files('fake')
        logger.info(f"找到 {len(fake_videos)} 支 Fake 影片")
        
        fake_stats = []
        for video_path in tqdm(fake_videos, desc="Fake videos"):
            stats = self.extract_frames_from_video(video_path, 'fake', label_int=1)
            if stats:
                fake_stats.append(stats)
        
        return real_stats, fake_stats
    
    def save_metadata(self, output_path: Path):
        """儲存 metadata 到 CSV"""
        
        df = pd.DataFrame(self.frames_metadata)
        df.to_csv(output_path, index=False)
        logger.info(f"\n✓ Metadata 已儲存到: {output_path}")
        logger.info(f"  總共 {len(df)} 張 frame")
    
    def print_summary(self, real_stats: List[Dict], fake_stats: List[Dict]):
        """印出統計摘要"""
        
        logger.info("\n" + "=" * 60)
        logger.info("抽取結果統計")
        logger.info("=" * 60)
        
        if real_stats:
            total_extracted_real = sum(s['extracted'] for s in real_stats)
            total_kept_real = sum(s['kept'] for s in real_stats)
            total_discarded_real = sum(s['discarded'] for s in real_stats)
            discard_rate_real = (total_discarded_real / total_extracted_real * 100) if total_extracted_real > 0 else 0
            
            logger.info(f"\nReal 影片:")
            logger.info(f"  影片數量: {len(real_stats)}")
            logger.info(f"  抽取 frame: {total_extracted_real}")
            logger.info(f"  保留 frame: {total_kept_real}")
            logger.info(f"  丟棄 frame: {total_discarded_real} ({discard_rate_real:.1f}%)")
        
        if fake_stats:
            total_extracted_fake = sum(s['extracted'] for s in fake_stats)
            total_kept_fake = sum(s['kept'] for s in fake_stats)
            total_discarded_fake = sum(s['discarded'] for s in fake_stats)
            discard_rate_fake = (total_discarded_fake / total_extracted_fake * 100) if total_extracted_fake > 0 else 0
            
            logger.info(f"\nFake 影片:")
            logger.info(f"  影片數量: {len(fake_stats)}")
            logger.info(f"  抽取 frame: {total_extracted_fake}")
            logger.info(f"  保留 frame: {total_kept_fake}")
            logger.info(f"  丟棄 frame: {total_discarded_fake} ({discard_rate_fake:.1f}%)")
        
        if real_stats and fake_stats:
            total_kept = total_kept_real + total_kept_fake
            ratio = total_kept_real / total_kept_fake if total_kept_fake > 0 else 0
            
            logger.info(f"\n總計:")
            logger.info(f"  保留 frame: {total_kept}")
            logger.info(f"  Real:Fake 比例: {ratio:.2f}:1")
        
        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='從影片中抽取 frame 並進行 dedupe',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input_root',
        type=str,
        default='data/fake_video',
        help='影片根目錄'
    )
    
    parser.add_argument(
        '--output_root',
        type=str,
        default='data/frames_raw',
        help='Frame 輸出目錄'
    )
    
    parser.add_argument(
        '--metadata_out',
        type=str,
        default='data/metadata/frames_index_raw.csv',
        help='Metadata CSV 輸出路徑'
    )
    
    parser.add_argument(
        '--fps',
        type=float,
        default=2.0,
        help='抽取幀率（每秒幾張）'
    )
    
    parser.add_argument(
        '--dedupe_threshold',
        type=float,
        default=0.05,
        help='Dedupe L2 距離門檻（0.02-0.10）'
    )
    
    parser.add_argument(
        '--dedupe_size',
        type=int,
        default=64,
        help='Dedupe 時 resize 的大小'
    )
    
    args = parser.parse_args()
    
    # 建立 metadata 目錄
    Path(args.metadata_out).parent.mkdir(parents=True, exist_ok=True)
    
    # 建立 FrameExtractor
    extractor = FrameExtractor(
        input_root=args.input_root,
        output_root=args.output_root,
        fps=args.fps,
        dedupe_threshold=args.dedupe_threshold,
        dedupe_size=args.dedupe_size
    )
    
    # 處理所有影片
    real_stats, fake_stats = extractor.process_all_videos()
    
    # 儲存 metadata
    extractor.save_metadata(Path(args.metadata_out))
    
    # 印出統計
    extractor.print_summary(real_stats, fake_stats)
    
    logger.info("\n✓ Frame 抽取完成！")
    logger.info(f"\n下一步: python scripts/split_dataset.py")


if __name__ == '__main__':
    main()
