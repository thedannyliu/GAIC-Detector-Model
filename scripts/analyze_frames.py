#!/usr/bin/env python3
"""
統計並過濾全黑圖片

檢查所有抽取的 frames，過濾掉全黑或幾乎全黑的圖片
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

def is_black_image(image_path, threshold=10, black_ratio=0.95):
    """
    判斷圖片是否為全黑圖片
    
    Args:
        image_path: 圖片路徑
        threshold: 像素值閾值（低於此值視為黑色）
        black_ratio: 黑色像素比例閾值（超過此比例視為全黑圖片）
    
    Returns:
        bool: True 表示是全黑圖片
    """
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return True  # 無法讀取的圖片也算問題圖片
        
        # 轉換為灰度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 計算黑色像素比例
        black_pixels = np.sum(gray < threshold)
        total_pixels = gray.size
        ratio = black_pixels / total_pixels
        
        return ratio >= black_ratio
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return True


def analyze_frames(frames_root):
    """分析並統計 frames"""
    frames_root = Path(frames_root)
    
    results = {
        'real': {'total': 0, 'black': 0, 'valid': 0, 'black_images': []},
        'fake': {'total': 0, 'black': 0, 'valid': 0, 'black_images': []}
    }
    
    for label in ['real', 'fake']:
        label_dir = frames_root / label
        if not label_dir.exists():
            print(f"警告: {label_dir} 不存在")
            continue
        
        print(f"\n處理 {label} 影片的 frames...")
        
        # 取得所有圖片
        image_files = list(label_dir.rglob("*.jpg"))
        results[label]['total'] = len(image_files)
        
        # 檢查每張圖片
        for img_path in tqdm(image_files, desc=f"Checking {label}"):
            if is_black_image(img_path):
                results[label]['black'] += 1
                results[label]['black_images'].append(str(img_path.relative_to(frames_root)))
            else:
                results[label]['valid'] += 1
    
    return results


def print_report(results):
    """印出統計報告"""
    print("\n" + "=" * 60)
    print("Frame 統計報告")
    print("=" * 60)
    
    total_all = 0
    valid_all = 0
    black_all = 0
    
    for label in ['real', 'fake']:
        data = results[label]
        total_all += data['total']
        valid_all += data['valid']
        black_all += data['black']
        
        print(f"\n{label.upper()} 影片:")
        print(f"  總共: {data['total']} 張")
        print(f"  有效: {data['valid']} 張 ({data['valid']/data['total']*100:.1f}%)")
        print(f"  全黑: {data['black']} 張 ({data['black']/data['total']*100:.1f}%)")
    
    print(f"\n總計:")
    print(f"  總共: {total_all} 張")
    print(f"  有效: {valid_all} 張 ({valid_all/total_all*100:.1f}%)")
    print(f"  全黑: {black_all} 張 ({black_all/total_all*100:.1f}%)")
    
    print("\n" + "=" * 60)


def save_results(results, output_path):
    """儲存結果到 JSON"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 詳細結果已儲存到: {output_path}")


def delete_black_images(results, dry_run=True):
    """刪除全黑圖片"""
    if dry_run:
        print("\n[DRY RUN] 以下圖片將被刪除（使用 --delete 參數實際刪除）:")
    else:
        print("\n刪除全黑圖片...")
    
    deleted_count = 0
    for label in ['real', 'fake']:
        for img_rel_path in results[label]['black_images']:
            img_path = Path('data/frames_raw') / img_rel_path
            if img_path.exists():
                if dry_run:
                    print(f"  {img_rel_path}")
                else:
                    img_path.unlink()
                deleted_count += 1
    
    if dry_run:
        print(f"\n總共 {deleted_count} 張全黑圖片")
    else:
        print(f"\n✓ 已刪除 {deleted_count} 張全黑圖片")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="統計並過濾全黑圖片")
    parser.add_argument('--frames_root', default='data/frames_raw', help='Frames 根目錄')
    parser.add_argument('--output', default='data/metadata/frame_analysis.json', help='輸出 JSON 路徑')
    parser.add_argument('--threshold', type=int, default=10, help='黑色像素閾值')
    parser.add_argument('--black_ratio', type=float, default=0.95, help='全黑圖片比例閾值')
    parser.add_argument('--delete', action='store_true', help='實際刪除全黑圖片')
    
    args = parser.parse_args()
    
    # 分析 frames
    results = analyze_frames(args.frames_root)
    
    # 印出報告
    print_report(results)
    
    # 儲存結果
    save_results(results, args.output)
    
    # 刪除全黑圖片（可選）
    delete_black_images(results, dry_run=not args.delete)
