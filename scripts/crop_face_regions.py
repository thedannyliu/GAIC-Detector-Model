#!/usr/bin/env python3
"""
檢測並裁剪人臉區域（針對局部 fake 問題）

對於局部 fake 的影片，只保留包含人臉的區域
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

def detect_faces(image_path, face_cascade=None):
    """
    檢測圖片中的人臉
    
    Returns:
        list: 人臉邊界框列表 [(x, y, w, h), ...]
    """
    if face_cascade is None:
        # 使用 OpenCV 預訓練的 Haar Cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
    
    img = cv2.imread(str(image_path))
    if img is None:
        return []
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    return faces


def crop_face_region(image_path, output_path, face_bbox, margin=1.5):
    """
    根據人臉邊界框裁剪圖片
    
    Args:
        image_path: 輸入圖片路徑
        output_path: 輸出圖片路徑
        face_bbox: 人臉邊界框 (x, y, w, h)
        margin: 裁剪邊距倍數
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    
    h, w = img.shape[:2]
    x, y, fw, fh = face_bbox
    
    # 擴大邊界框
    center_x = x + fw // 2
    center_y = y + fh // 2
    new_w = int(fw * margin)
    new_h = int(fh * margin)
    
    x1 = max(0, center_x - new_w // 2)
    y1 = max(0, center_y - new_h // 2)
    x2 = min(w, center_x + new_w // 2)
    y2 = min(h, center_y + new_h // 2)
    
    # 裁剪
    cropped = img[y1:y2, x1:x2]
    
    # 儲存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cropped)
    
    return True


def process_frames_with_face_detection(frames_root, output_root, labels_to_process=['fake']):
    """
    處理 frames，只保留包含人臉的區域
    
    Args:
        frames_root: 原始 frames 根目錄
        output_root: 輸出根目錄
        labels_to_process: 需要處理的標籤列表（預設只處理 fake）
    """
    frames_root = Path(frames_root)
    output_root = Path(output_root)
    
    # 載入人臉檢測器
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    stats = {
        'processed': 0,
        'with_faces': 0,
        'without_faces': 0,
        'failed': 0
    }
    
    for label in labels_to_process:
        label_dir = frames_root / label
        if not label_dir.exists():
            print(f"警告: {label_dir} 不存在")
            continue
        
        print(f"\n處理 {label} 影片的 frames...")
        output_label_dir = output_root / label
        
        # 取得所有圖片
        image_files = list(label_dir.rglob("*.jpg"))
        
        for img_path in tqdm(image_files, desc=f"Processing {label}"):
            stats['processed'] += 1
            
            # 檢測人臉
            faces = detect_faces(img_path, face_cascade)
            
            if len(faces) == 0:
                # 沒有檢測到人臉，保留原圖
                stats['without_faces'] += 1
                # 複製到輸出目錄
                rel_path = img_path.relative_to(label_dir)
                output_path = output_label_dir / rel_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                img = cv2.imread(str(img_path))
                if img is not None:
                    cv2.imwrite(str(output_path), img)
            else:
                # 檢測到人臉，裁剪最大的人臉
                stats['with_faces'] += 1
                largest_face = max(faces, key=lambda f: f[2] * f[3])
                
                rel_path = img_path.relative_to(label_dir)
                output_path = output_label_dir / rel_path
                
                success = crop_face_region(img_path, output_path, largest_face)
                if not success:
                    stats['failed'] += 1
    
    return stats


def print_stats(stats):
    """印出統計資訊"""
    print("\n" + "=" * 60)
    print("人臉檢測統計")
    print("=" * 60)
    print(f"處理圖片數: {stats['processed']}")
    print(f"包含人臉: {stats['with_faces']} ({stats['with_faces']/stats['processed']*100:.1f}%)")
    print(f"無人臉: {stats['without_faces']} ({stats['without_faces']/stats['processed']*100:.1f}%)")
    print(f"失敗: {stats['failed']}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="檢測並裁剪人臉區域")
    parser.add_argument('--frames_root', default='data/frames_raw', help='原始 Frames 根目錄')
    parser.add_argument('--output_root', default='data/frames_face_crop', help='輸出根目錄')
    parser.add_argument('--labels', nargs='+', default=['fake'], help='要處理的標籤')
    parser.add_argument('--margin', type=float, default=1.5, help='人臉裁剪邊距倍數')
    
    args = parser.parse_args()
    
    print("注意: 此腳本會檢測並裁剪人臉區域，針對局部 fake 問題")
    print(f"處理標籤: {args.labels}")
    print(f"輸出目錄: {args.output_root}")
    
    stats = process_frames_with_face_detection(
        args.frames_root,
        args.output_root,
        args.labels
    )
    
    print_stats(stats)
    
    print(f"\n✓ 完成！裁剪後的 frames 已儲存到: {args.output_root}")
    print("\n下一步: 使用 frames_face_crop 目錄進行訓練")
