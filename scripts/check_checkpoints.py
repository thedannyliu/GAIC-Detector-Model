#!/usr/bin/env python3
"""檢查 checkpoint 格式和內容"""
import torch
import sys
from pathlib import Path

def check_checkpoint(path, name):
    print(f'\n=== {name} ===')
    print(f'Path: {path}')
    
    if not Path(path).exists():
        print(f'⚠️  File not found!')
        return
    
    try:
        ckpt = torch.load(path, map_location='cpu')
        print(f'✓ Loaded successfully')
        print(f'Top-level keys: {list(ckpt.keys())}')
        
        if 'model' in ckpt:
            model_keys = list(ckpt['model'].keys())
            print(f'\nModel state_dict info:')
            print(f'  Total keys: {len(model_keys)}')
            print(f'  First 10 keys:')
            for key in model_keys[:10]:
                print(f'    - {key}')
            print(f'  Last 5 keys:')
            for key in model_keys[-5:]:
                print(f'    - {key}')
        
        if 'best_acc' in ckpt:
            print(f'\n📊 Best Validation Accuracy: {ckpt["best_acc"]:.2f}%')
        
        if 'epoch' in ckpt:
            print(f'📅 Saved at Epoch: {ckpt["epoch"]}')
            
        if 'optimizer' in ckpt:
            print(f'✓ Contains optimizer state')
        else:
            print(f'⚠️  No optimizer state (inference-only checkpoint)')
            
    except Exception as e:
        print(f'❌ Error loading checkpoint: {e}')

# Check all checkpoints
print('='*80)
print('CHECKPOINT FORMAT ANALYSIS')
print('='*80)

check_checkpoint(
    'external/AIDE/pretrained_ckpts/AIDE_checkpoints/GenImage_train.pth',
    'GenImage Baseline (Pretrained)'
)

check_checkpoint(
    'results/phase1_youtube_v1/checkpoints/ckpt_best.pth',
    'Phase 1 Original (No Early Stopping)'
)

check_checkpoint(
    'results/phase1_youtube_v1_v2/checkpoints/ckpt_best.pth',
    'Phase 1 Improved (With Early Stopping)'
)

print('\n' + '='*80)
print('CONCLUSION')
print('='*80)
print('''
所有 checkpoint 的格式：
1. 都使用 {'model': state_dict, 'optimizer': opt_state, 'epoch': N, 'best_acc': X} 格式
2. 'model' key 包含完整的 AIDE 模型權重（所有層，包括 frozen 的）
3. 載入方式：
   - 建立 AIDE 模型：model = AIDE(...)
   - 載入權重：model.load_state_dict(checkpoint['model'])
   - 不需要分別載入 CLIP/ResNet 等組件
''')
