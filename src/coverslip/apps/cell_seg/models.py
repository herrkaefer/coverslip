"""PyTorch U-Net architectures for 2D biomedical cell segmentation & instance separation.

This module provides TWO models sharing the exact same input/output contract:
    Input:  x of shape (B, 3, H, W)  -> normalized RGB microscopy image
    Output: y of shape (B, 2, H, W)  -> raw unnormalized logits:
            - Channel 0: foreground cell mask logits (pass through sigmoid -> probability in [0, 1])
            - Channel 1: center distance-map logits (pass through sigmoid -> peak at cell center)

Why two models?
1. `ScratchUNet` (~1.9M params): clean, self-contained U-Net written from scratch so every
   PyTorch layer (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `Upsample`, `torch.cat`) is transparent.
2. `ResNetUNet` (~24M params): replaces the encoder with a pretrained ImageNet ResNet-34
   backbone, demonstrating transfer learning, encoder freezing, and differential learning rates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class DoubleConv(nn.Module):
    """Standard U-Net building block: [Conv3x3 -> BatchNorm -> ReLU] repeated twice.

    Why `bias=False` inside Conv2d when followed by BatchNorm2d?
    BatchNorm subtracts the channel mean before scaling/shifting with its own learnable `beta`,
    which mathematically cancels out any additive bias term in the preceding Conv2d.
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        # Optional spatial dropout (Dropout2d drops whole feature maps, better for CNNs).
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        # nn.Sequential runs each layer in order: x -> conv -> bn -> relu -> conv -> bn -> relu.
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """U-Net decoder step: upsample coarse features, fuse with encoder skip features, refine.

    Why bilinear `F.interpolate` + `Conv2d` instead of `ConvTranspose2d`?
    1. Avoids "checkerboard artifacts" caused by uneven kernel overlap in transposed convolutions.
    2. Dynamically matches the exact `(H, W)` of the skip tensor, so odd input resolutions
       (e.g. 130x130) never crash with a 1-pixel shape mismatch!
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # After concatenating upsampled features and skip features along channel dim (dim=1),
        # total channels = in_channels + skip_channels.
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample x to match the exact spatial height & width of the encoder skip tensor.
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        # Skip connection: concatenate along channel axis (dim=1 in (B, C, H, W)).
        fused = torch.cat([x_up, skip], dim=1)
        return self.conv(fused)


class ScratchUNet(nn.Module):
    """Clean 4-level U-Net written from scratch for transparent PyTorch learning & fast M4 runs.

    Shape trace for input (B, 3, 256, 256) with base_channels=32:
        enc1: (B,  32, 256, 256)  <-- high-resolution edges saved for skip connection
        enc2: (B,  64, 128, 128)
        enc3: (B, 128,  64,  64)
        bottleneck: (B, 256, 32, 32)  <-- widest receptive field ("what is in the scene?")
        dec3: (B, 128,  64,  64)  <-- fuse bottleneck + enc3
        dec2: (B,  64, 128, 128)  <-- fuse dec3 + enc2
        dec1: (B,  32, 256, 256)  <-- fuse dec2 + enc1 ("exact pixel boundaries")
        head: (B,   2, 256, 256)  <-- 1x1 conv -> [mask_logits, dist_logits]
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c = base_channels

        # Encoder path (downsampling): doubles channels while halving H and W at each stage.
        self.enc1 = DoubleConv(in_channels, c)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(c, c * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(c * 2, c * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck: deepest semantic representation (dropout helps prevent overfitting).
        self.bottleneck = DoubleConv(c * 4, c * 8, dropout=dropout)

        # Decoder path (upsampling): restores H and W using skip connections from encoder.
        self.up3 = UpBlock(in_channels=c * 8, skip_channels=c * 4, out_channels=c * 4)
        self.up2 = UpBlock(in_channels=c * 4, skip_channels=c * 2, out_channels=c * 2)
        self.up1 = UpBlock(in_channels=c * 2, skip_channels=c, out_channels=c)

        # Final 1x1 convolution maps feature channels -> raw output logits (NO sigmoid here!).
        # Leaving outputs as raw logits allows numerically stable BCEWithLogitsLoss during training.
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))

        # Bottleneck
        b = self.bottleneck(self.pool3(s3))

        # Decoder with skip connections
        d3 = self.up3(b, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)

        return self.head(d1)


class ResNetUNet(nn.Module):
    """Transfer-learning U-Net using a pretrained ImageNet ResNet-34 encoder + lightweight decoder.

    Why use a pretrained encoder on biomedical microscopy?
    Real datasets often have only hundreds of labeled images. Early ResNet layers already know
    universal edges, blobs, and textures learned from 1.2M ImageNet photos, improving accuracy
    and generalization across different microscope stains.
    """

    def __init__(self, out_channels: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        # Break ResNet-34 into 5 multi-scale feature extraction stages (strides: 2, 4, 8, 16, 32).
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64 ch, H/2
        self.pool0 = backbone.maxpool  # H/4
        self.enc1 = backbone.layer1  # 64 ch, H/4
        self.enc2 = backbone.layer2  # 128 ch, H/8
        self.enc3 = backbone.layer3  # 256 ch, H/16
        self.enc4 = backbone.layer4  # 512 ch, H/32 (bottleneck)

        # Group encoder modules so we can freeze/unfreeze or assign a lower learning rate easily.
        self.encoder_modules = nn.ModuleList(
            [self.enc0, self.enc1, self.enc2, self.enc3, self.enc4]
        )

        # U-Net decoder stages fusing coarse deep features with shallow encoder skip features.
        self.up3 = UpBlock(in_channels=512, skip_channels=256, out_channels=256)
        self.up2 = UpBlock(in_channels=256, skip_channels=128, out_channels=128)
        self.up1 = UpBlock(in_channels=128, skip_channels=64, out_channels=64)
        self.up0 = UpBlock(in_channels=64, skip_channels=64, out_channels=32)

        # Final refinement after upsampling from H/2 back to full input resolution (H, W).
        self.final_conv = DoubleConv(32, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

        self.decoder_modules = nn.ModuleList(
            [self.up3, self.up2, self.up1, self.up0, self.final_conv, self.head]
        )

    def freeze_encoder(self) -> None:
        """Freeze pretrained encoder weights (Phase 1 of transfer learning: warm up decoder)."""
        for param in self.encoder_modules.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder weights for end-to-end fine-tuning with a smaller encoder LR."""
        for param in self.encoder_modules.parameters():
            param.requires_grad = True

    def parameter_groups(
        self, encoder_lr: float = 1e-4, decoder_lr: float = 1e-3
    ) -> list[dict[str, object]]:
        """Return differential learning-rate parameter groups for PyTorch optimizers.

        Best practice: give the pretrained encoder a 5x-10x smaller learning rate than the
        randomly initialized decoder so we don't destroy useful pretrained features early on.
        """
        return [
            {
                "params": [p for p in self.encoder_modules.parameters() if p.requires_grad],
                "lr": encoder_lr,
            },
            {
                "params": [p for p in self.decoder_modules.parameters() if p.requires_grad],
                "lr": decoder_lr,
            },
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]

        # Encoder multi-scale feature pyramid
        s0 = self.enc0(x)  # (B,  64, H/2,  W/2)
        s1 = self.enc1(self.pool0(s0))  # (B,  64, H/4,  W/4)
        s2 = self.enc2(s1)  # (B, 128, H/8,  W/8)
        s3 = self.enc3(s2)  # (B, 256, H/16, W/16)
        b = self.enc4(s3)  # (B, 512, H/32, W/32)

        # Decoder fusing skip connections back up to H/2
        d3 = self.up3(b, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)

        # Upsample from H/2 to exact original (H, W) and produce 2-channel raw logits.
        d_full = F.interpolate(d0, size=input_hw, mode="bilinear", align_corners=False)
        return self.head(self.final_conv(d_full))


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters (handy for sanity checks & memory estimation)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
