"""
下載 AIDE 所需的 backbone 權重
- ResNet50 from torchvision
- Open CLIP ConvNeXt XXLarge
"""

import torch
import torchvision.models as models
import open_clip
import os

def download_resnet50():
    """下載 torchvision ResNet50 權重"""
    print("Downloading ResNet50 from torchvision...")
    resnet = models.resnet50(pretrained=True)
    
    # 儲存權重
    output_path = "external/AIDE/pretrained_ckpts/resnet50.pth"
    torch.save(resnet.state_dict(), output_path)
    print(f"✓ ResNet50 saved to {output_path}")
    return output_path

def download_open_clip_convnext():
    """下載 Open CLIP ConvNeXt XXLarge 權重"""
    print("Downloading Open CLIP ConvNeXt XXLarge...")
    
    # 使用 open_clip 下載模型
    model, _, _ = open_clip.create_model_and_transforms(
        "convnext_xxlarge",
        pretrained="laion2b_s34b_b82k_augreg_soup"
    )
    
    # 儲存權重到指定位置
    output_path = "external/AIDE/pretrained_ckpts/open_clip_pytorch_model.bin"
    
    # Open CLIP 使用特定的 checkpoint 格式
    # 我們需要儲存整個模型的 state_dict
    checkpoint = {
        'state_dict': model.state_dict(),
        'epoch': 0,
    }
    torch.save(checkpoint, output_path)
    print(f"✓ Open CLIP ConvNeXt saved to {output_path}")
    return output_path

def main():
    """主函式"""
    print("=" * 60)
    print("下載 AIDE Backbone 權重")
    print("=" * 60)
    
    # 創建目錄
    os.makedirs("external/AIDE/pretrained_ckpts", exist_ok=True)
    
    try:
        # 下載 ResNet50
        resnet_path = download_resnet50()
        
        # 下載 Open CLIP ConvNeXt  
        convnext_path = download_open_clip_convnext()
        
        print("\n" + "=" * 60)
        print("✓ 所有權重下載完成！")
        print("=" * 60)
        print(f"\nResNet50: {resnet_path}")
        print(f"ConvNeXt: {convnext_path}")
        
    except Exception as e:
        print(f"\n✗ 錯誤：{e}")
        raise

if __name__ == "__main__":
    main()
