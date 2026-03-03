#!/usr/bin/env python3
"""
AIDE Phase 1 utility functions.

Implements Phase 1 fine-tuning strategy from the project plan:
- Freeze all backbone layers (HPF, ResNet SRM, ConvNeXt)
- Train only: convnext_proj (Linear 3072→256) and fc (classifier MLP)
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# Add AIDE to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = PROJECT_ROOT / "external" / "AIDE"
sys.path.insert(0, str(AIDE_ROOT))

from models.AIDE import AIDE as AIDE_fn


def build_aide_phase1(resnet_path: str, convnext_path: str, device='cuda'):
    """
    Build the AIDE model with Phase 1 freezing strategy.

    Phase 1 strategy:
    - Freeze all backbone parameters (CLIP ConvNeXt, ResNet SRM, HPF)
    - Unfreeze only:
        1. convnext_proj  (Linear, 3072 -> 256)
        2. fc             (Mlp, 2048+256 -> 1024 -> 2)

    Args:
        resnet_path: Path to ResNet50 SRM pretrained weights
        convnext_path: Open CLIP ConvNeXt weights (path or pretrained string)
        device: 'cuda' or 'cpu'

    Returns:
        model: AIDE model with frozen backbones, ready for Phase 1 training
    """

    print("=" * 60)
    print("Building AIDE Phase 1 model")
    print("=" * 60)

    print(f"\nLoading AIDE model...")
    print(f"  ResNet path: {resnet_path}")
    print(f"  ConvNeXt path: {convnext_path}")

    model = AIDE_fn(
        resnet_path=resnet_path,
        convnext_path=convnext_path
    )

    # Step 1: Freeze all parameters
    print(f"\nFreezing all parameters...")
    for name, param in model.named_parameters():
        param.requires_grad = False

    # Step 2: Unfreeze convnext_proj
    print(f"\nUnfreezing convnext_proj...")
    if hasattr(model, 'convnext_proj'):
        for param in model.convnext_proj.parameters():
            param.requires_grad = True
    else:
        print("  Warning: model has no convnext_proj attribute")

    # Step 3: Unfreeze fc (classifier head)
    print(f"Unfreezing fc (classifier head)...")
    if hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        print("  Warning: model has no fc attribute")

    # Move to device
    model = model.to(device)

    # Print parameter statistics
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / total_params if total_params > 0 else 0

    print(f"\nParameter summary:")
    print(f"  Trainable: {trainable_params:,} ({trainable_percent:.2f}%)")
    print(f"  Total:     {total_params:,}")
    print(f"  Frozen:    {total_params - trainable_params:,}")

    print(f"\nTrainable layers:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  + {name}: {param.shape}")

    print("=" * 60)

    return model


def get_trainable_params(model):
    """
    Return all trainable parameters of the model.

    Args:
        model: AIDE model

    Returns:
        list of parameters with requires_grad=True
    """
    return [p for p in model.parameters() if p.requires_grad]


def print_model_summary(model):
    """
    Print a summary of the AIDE model structure.

    Args:
        model: AIDE model
    """

    print("\n" + "=" * 60)
    print("AIDE Model Structure Summary")
    print("=" * 60)

    print("\nMain modules:")

    if hasattr(model, 'hpf'):
        print(f"  - HPF (High Pass Filter)")
    if hasattr(model, 'model_min'):
        print(f"  - model_min (Low-freq ResNet)")
    if hasattr(model, 'model_max'):
        print(f"  - model_max (High-freq ResNet)")
    if hasattr(model, 'vit'):
        print(f"  - vit (CLIP ConvNeXt backbone)")
    if hasattr(model, 'convnext_proj'):
        print(f"  - convnext_proj (ConvNeXt feature projection) [TRAINABLE]")
    if hasattr(model, 'fc'):
        print(f"  - fc (Final classifier) [TRAINABLE]")

    print("=" * 60)


def verify_phase1_setup(model):
    """
    Verify that the Phase 1 freezing strategy is correctly applied.

    Args:
        model: AIDE model

    Returns:
        bool: True if setup is correct
    """

    print("\n" + "=" * 60)
    print("Verifying Phase 1 setup")
    print("=" * 60)

    issues = []

    # Check convnext_proj is trainable
    if hasattr(model, 'convnext_proj'):
        proj_trainable = any(p.requires_grad for p in model.convnext_proj.parameters())
        if proj_trainable:
            print("  OK: convnext_proj is trainable")
        else:
            print("  FAIL: convnext_proj is NOT trainable")
            issues.append("convnext_proj should be trainable")
    else:
        print("  FAIL: convnext_proj not found")
        issues.append("convnext_proj not found")

    # Check fc is trainable
    if hasattr(model, 'fc'):
        fc_trainable = any(p.requires_grad for p in model.fc.parameters())
        if fc_trainable:
            print("  OK: fc (classifier) is trainable")
        else:
            print("  FAIL: fc (classifier) is NOT trainable")
            issues.append("fc should be trainable")
    else:
        print("  FAIL: fc not found")
        issues.append("fc not found")

    # Check backbones are frozen
    backbone_modules = ['hpf', 'model_min', 'model_max', 'vit']
    for module_name in backbone_modules:
        if hasattr(model, module_name):
            module = getattr(model, module_name)
            if hasattr(module, 'parameters'):
                frozen = all(not p.requires_grad for p in module.parameters())
                if frozen:
                    print(f"  OK: {module_name} is frozen")
                else:
                    print(f"  FAIL: {module_name} is NOT frozen")
                    issues.append(f"{module_name} should be frozen")

    print("=" * 60)

    if issues:
        print("\nIssues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("\nPhase 1 setup is correct!")
        return True


def test_forward(model, batch_size=2, device='cuda'):
    """
    Run a test forward pass to verify the model works.

    Args:
        model: AIDE model
        batch_size: batch size to test
        device: 'cuda' or 'cpu'

    Returns:
        bool: True if forward pass succeeds
    """

    print("\n" + "=" * 60)
    print("Testing model forward pass")
    print("=" * 60)

    try:
        # AIDE expects input shape: [B, 5, 3, 256, 256]
        dummy_input = torch.randn(batch_size, 5, 3, 256, 256).to(device)

        print(f"\nInput shape: {dummy_input.shape}")

        model.eval()
        with torch.no_grad():
            output = model(dummy_input)

        print(f"Output shape: {output.shape}")
        print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

        print("\nForward pass succeeded!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\nForward pass FAILED:")
        print(f"  {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    """
    Quick test: build the Phase 1 model and verify setup.
    """

    import argparse

    parser = argparse.ArgumentParser(description='Test AIDE Phase 1 model setup')
    parser.add_argument('--resnet_path', type=str, required=True, help='Path to ResNet50 weights')
    parser.add_argument('--convnext_path', type=str, required=True, help='ConvNeXt weights (path or pretrained string)')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])

    args = parser.parse_args()

    model = build_aide_phase1(
        resnet_path=args.resnet_path,
        convnext_path=args.convnext_path,
        device=args.device
    )

    print_model_summary(model)
    verify_phase1_setup(model)
    test_forward(model, batch_size=2, device=args.device)
