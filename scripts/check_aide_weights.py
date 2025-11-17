#!/usr/bin/env python3
"""
檢查 AIDE 預訓練權重是否正確下載
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
CKPT_DIR = AIDE_ROOT / "pretrained_ckpts"

def check_weights():
    """檢查權重檔案是否存在"""
    print("=" * 60)
    print("AIDE 預訓練權重檢查")
    print("=" * 60)
    
    required_files = [
        "resnet50.pth",
    ]
    
    # ConvNeXt 可使用 pretrained 字串，不需要檔案
    convnext_info = [
        "open_clip_pytorch_model.bin (可選)",
    ]
    
    optional_files = [
        "aide_base.pth",
        "checkpoint.pth",
    ]
    
    print(f"\n檢查目錄: {CKPT_DIR}")
    
    if not CKPT_DIR.exists():
        print(f"\n✗ 權重目錄不存在！")
        print(f"  請先建立目錄: mkdir -p {CKPT_DIR}")
        return False
    
    print(f"\n必要檔案:")
    all_required_exist = True
    for filename in required_files:
        filepath = CKPT_DIR / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1024 / 1024
            print(f"  ✓ {filename} ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ {filename} (缺少)")
            all_required_exist = False
    
    # 顯示 ConvNeXt 資訊
    print(f"\nConvNeXt 權重:")
    for info in convnext_info:
        filepath = CKPT_DIR / info.split()[0]
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1024 / 1024
            print(f"  ✓ {info} ({size_mb:.1f} MB)")
        else:
            print(f"  ℹ {info}")
            print(f"    → 可使用 'laion2b_s34b_b82k_augreg_soup' 讓 open_clip 自動下載")
    
    print(f"\n可選檔案:")
    for filename in optional_files:
        filepath = CKPT_DIR / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1024 / 1024
            print(f"  ✓ {filename} ({size_mb:.1f} MB)")
        else:
            print(f"  ○ {filename} (無)")
    
    # 列出目錄中的所有檔案
    print(f"\n目錄中的所有檔案:")
    all_files = list(CKPT_DIR.glob("*"))
    if not all_files:
        print("  (空目錄)")
    else:
        for f in all_files:
            if f.is_file():
                size_mb = f.stat().st_size / 1024 / 1024
                print(f"  - {f.name} ({size_mb:.1f} MB)")
    
    print("\n" + "=" * 60)
    
    if all_required_exist:
        print("✓ 所有必要權重檔案都已就緒！")
        print("\n下一步：執行 python scripts/extract_frames.py")
        return True
    else:
        print("✗ 缺少必要權重檔案！")
        print("\n請參考 docs/download_weights.md 下載權重")
        print("Google Drive: https://drive.google.com/file/d/1ZJCJmzyIrbSOROS7bKTgSm-Fe6yHsVXz/view?usp=drive_link")
        return False

if __name__ == "__main__":
    success = check_weights()
    sys.exit(0 if success else 1)
