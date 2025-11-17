#!/usr/bin/env python3
"""
檢查 AIDE 環境是否正確設置
"""

import sys
from pathlib import Path

# 將 AIDE 加入 path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))

def check_imports():
    """檢查必要的套件是否可以 import"""
    print("=== 檢查 Python 套件 ===")
    
    packages = [
        "torch",
        "torchvision",
        "cv2",
        "numpy",
        "pandas",
        "tqdm",
        "sklearn",
        "kornia",
        "PIL",
    ]
    
    failed = []
    for pkg_name in packages:
        try:
            __import__(pkg_name)
            print(f"✓ {pkg_name}")
        except ImportError as e:
            print(f"✗ {pkg_name}: {e}")
            failed.append(pkg_name)
    
    if failed:
        print(f"\n⚠️  以下套件需要安裝: {', '.join(failed)}")
        return False
    else:
        print("\n✓ 所有套件都已安裝")
        return True

def check_aide_import():
    """檢查 AIDE 模型是否可以 import"""
    print("\n=== 檢查 AIDE 模型 ===")
    
    try:
        from models.AIDE import AIDE
        print("✓ AIDE 模型可以成功 import")
        return True
    except Exception as e:
        print(f"✗ AIDE 模型 import 失敗: {e}")
        return False

def check_directories():
    """檢查必要的目錄結構"""
    print("\n=== 檢查目錄結構 ===")
    
    required_dirs = [
        "data/fake_video/real",
        "data/fake_video/fake",
        "external/AIDE",
        "scripts",
    ]
    
    optional_dirs = [
        "data/frames_raw",
        "data/frames",
        "data/metadata",
        "results",
    ]
    
    all_good = True
    
    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        if full_path.exists():
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} (缺少)")
            all_good = False
    
    for dir_path in optional_dirs:
        full_path = PROJECT_ROOT / dir_path
        if full_path.exists():
            print(f"✓ {dir_path}")
        else:
            print(f"○ {dir_path} (將自動建立)")
    
    return all_good

def check_video_data():
    """檢查影片資料"""
    print("\n=== 檢查影片資料 ===")
    
    real_dir = PROJECT_ROOT / "data" / "fake_video" / "real"
    fake_dir = PROJECT_ROOT / "data" / "fake_video" / "fake"
    
    if real_dir.exists():
        real_files = list(real_dir.glob("*"))
        real_videos = [f for f in real_files if f.suffix.lower() in ['.mp4', '.mkv', '.avi', '.mov', '.webm']]
        print(f"✓ Real 影片: {len(real_videos)} 個檔案")
        
        if real_videos:
            total_size = sum(f.stat().st_size for f in real_videos)
            print(f"  總大小: {total_size / 1024 / 1024:.1f} MB")
    else:
        print(f"✗ Real 影片目錄不存在")
        return False
    
    if fake_dir.exists():
        fake_files = list(fake_dir.glob("*"))
        fake_videos = [f for f in fake_files if f.suffix.lower() in ['.mp4', '.mkv', '.avi', '.mov', '.webm']]
        print(f"✓ Fake 影片: {len(fake_videos)} 個檔案")
        
        if fake_videos:
            total_size = sum(f.stat().st_size for f in fake_videos)
            print(f"  總大小: {total_size / 1024 / 1024:.1f} MB")
    else:
        print(f"✗ Fake 影片目錄不存在")
        return False
    
    return True

def main():
    print("=" * 60)
    print("GAICD Detector Model - 環境檢查")
    print("=" * 60)
    
    checks = [
        ("Python 套件", check_imports),
        ("AIDE 模型", check_aide_import),
        ("目錄結構", check_directories),
        ("影片資料", check_video_data),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"\n✗ {name} 檢查時發生錯誤: {e}")
            results[name] = False
    
    print("\n" + "=" * 60)
    print("檢查結果總結")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:10} - {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("\n🎉 所有檢查都通過！可以開始執行 frame 抽取。")
        print("\n下一步：")
        print("  python scripts/extract_frames.py --help")
    else:
        print("\n⚠️  部分檢查未通過，請先解決上述問題。")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
