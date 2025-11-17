#!/usr/bin/env python3
"""
AIDE Phase 1 工具函數

根據 master_plan.md Section 8 的規格實作
Phase 1: 只訓練 classifier head，凍結所有 backbone
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# 將 AIDE 加入 path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))

from models.AIDE import AIDE as AIDE_fn


def build_aide_phase1(resnet_path: str, convnext_path: str, device='cuda'):
    """
    建立 Phase 1 的 AIDE 模型
    
    Phase 1 策略:
    - 凍結所有 backbone (CLIP ConvNeXt, ResNet SRM, HPF)
    - 只訓練:
      1. convnext_proj (Linear, 3072 → 256)
      2. fc (Mlp, 2048+256 → 1024 → 2)
    
    Args:
        resnet_path: ResNet50 SRM 權重路徑
        convnext_path: Open CLIP ConvNeXt 權重路徑
        device: 'cuda' or 'cpu'
    
    Returns:
        model: 已凍結好 backbone 的 AIDE 模型
    """
    
    print("=" * 60)
    print("建立 AIDE Phase 1 模型")
    print("=" * 60)
    
    # 建立模型
    print(f"\n載入 AIDE 模型...")
    print(f"  ResNet 權重: {resnet_path}")
    print(f"  ConvNeXt 權重: {convnext_path}")
    
    model = AIDE_fn(
        resnet_path=resnet_path,
        convnext_path=convnext_path
    )
    
    # 1. 先全部凍結
    print(f"\n凍結所有參數...")
    for name, param in model.named_parameters():
        param.requires_grad = False
    
    # 2. 開啟 convnext_proj 的訓練
    print(f"\n解凍 convnext_proj...")
    if hasattr(model, 'convnext_proj'):
        for param in model.convnext_proj.parameters():
            param.requires_grad = True
    else:
        print("  ⚠ Warning: model 沒有 convnext_proj 屬性")
    
    # 3. 開啟 fc (classifier head) 的訓練
    print(f"解凍 fc (classifier head)...")
    if hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        print("  ⚠ Warning: model 沒有 fc 屬性")
    
    # 移到指定 device
    model = model.to(device)
    
    # 印出可訓練參數統計
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / total_params if total_params > 0 else 0
    
    print(f"\n參數統計:")
    print(f"  可訓練參數: {trainable_params:,} ({trainable_percent:.2f}%)")
    print(f"  總參數: {total_params:,}")
    print(f"  凍結參數: {total_params - trainable_params:,}")
    
    # 印出可訓練的層
    print(f"\n可訓練的層:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  ✓ {name}: {param.shape}")
    
    print("=" * 60)
    
    return model


def get_trainable_params(model):
    """
    取得所有可訓練的參數
    
    Args:
        model: AIDE 模型
    
    Returns:
        list of parameters that require grad
    """
    return [p for p in model.parameters() if p.requires_grad]


def print_model_summary(model):
    """
    印出模型結構摘要
    
    Args:
        model: AIDE 模型
    """
    
    print("\n" + "=" * 60)
    print("AIDE 模型結構摘要")
    print("=" * 60)
    
    print("\n主要模組:")
    
    # HPF
    if hasattr(model, 'hpf'):
        print(f"  ✓ HPF (High Pass Filter)")
    
    # ResNet backbones
    if hasattr(model, 'model_min'):
        print(f"  ✓ model_min (Low-freq ResNet)")
    if hasattr(model, 'model_max'):
        print(f"  ✓ model_max (High-freq ResNet)")
    
    # CLIP ConvNeXt
    if hasattr(model, 'vit'):
        print(f"  ✓ vit (CLIP ConvNeXt backbone)")
    
    # Projection & Classifier
    if hasattr(model, 'convnext_proj'):
        print(f"  ✓ convnext_proj (ConvNeXt feature projection)")
    if hasattr(model, 'fc'):
        print(f"  ✓ fc (Final classifier)")
    
    print("=" * 60)


def verify_phase1_setup(model):
    """
    驗證 Phase 1 設置是否正確
    
    Args:
        model: AIDE 模型
    
    Returns:
        bool: True if setup is correct
    """
    
    print("\n" + "=" * 60)
    print("驗證 Phase 1 設置")
    print("=" * 60)
    
    issues = []
    
    # 檢查 convnext_proj 是否可訓練
    if hasattr(model, 'convnext_proj'):
        proj_trainable = any(p.requires_grad for p in model.convnext_proj.parameters())
        if proj_trainable:
            print("  ✓ convnext_proj 可訓練")
        else:
            print("  ✗ convnext_proj 不可訓練")
            issues.append("convnext_proj should be trainable")
    else:
        print("  ✗ 找不到 convnext_proj")
        issues.append("convnext_proj not found")
    
    # 檢查 fc 是否可訓練
    if hasattr(model, 'fc'):
        fc_trainable = any(p.requires_grad for p in model.fc.parameters())
        if fc_trainable:
            print("  ✓ fc (classifier) 可訓練")
        else:
            print("  ✗ fc (classifier) 不可訓練")
            issues.append("fc should be trainable")
    else:
        print("  ✗ 找不到 fc")
        issues.append("fc not found")
    
    # 檢查 backbone 是否凍結
    backbone_modules = ['hpf', 'model_min', 'model_max', 'vit']
    for module_name in backbone_modules:
        if hasattr(model, module_name):
            module = getattr(model, module_name)
            if hasattr(module, 'parameters'):
                frozen = all(not p.requires_grad for p in module.parameters())
                if frozen:
                    print(f"  ✓ {module_name} 已凍結")
                else:
                    print(f"  ✗ {module_name} 未凍結")
                    issues.append(f"{module_name} should be frozen")
    
    print("=" * 60)
    
    if issues:
        print("\n⚠ 發現問題:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("\n✓ Phase 1 設置正確！")
        return True


def test_forward(model, batch_size=2, device='cuda'):
    """
    測試模型 forward pass
    
    Args:
        model: AIDE 模型
        batch_size: batch size
        device: 'cuda' or 'cpu'
    
    Returns:
        bool: True if forward pass succeeds
    """
    
    print("\n" + "=" * 60)
    print("測試模型 forward pass")
    print("=" * 60)
    
    try:
        # AIDE 的輸入 shape: [B, 5, 3, 256, 256]
        # 5 張圖片的 batch
        dummy_input = torch.randn(batch_size, 5, 3, 256, 256).to(device)
        
        print(f"\n輸入 shape: {dummy_input.shape}")
        
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"輸出 shape: {output.shape}")
        print(f"輸出範圍: [{output.min().item():.4f}, {output.max().item():.4f}]")
        
        print("\n✓ Forward pass 成功！")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ Forward pass 失敗:")
        print(f"  {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    """
    測試 Phase 1 模型建立
    """
    
    import argparse
    
    parser = argparse.ArgumentParser(description='測試 AIDE Phase 1 模型建立')
    parser.add_argument('--resnet_path', type=str, required=True, help='ResNet50 權重路徑')
    parser.add_argument('--convnext_path', type=str, required=True, help='ConvNeXt 權重路徑')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    
    args = parser.parse_args()
    
    # 建立模型
    model = build_aide_phase1(
        resnet_path=args.resnet_path,
        convnext_path=args.convnext_path,
        device=args.device
    )
    
    # 印出摘要
    print_model_summary(model)
    
    # 驗證設置
    verify_phase1_setup(model)
    
    # 測試 forward
    test_forward(model, batch_size=2, device=args.device)
