from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ScanlineTemporalProjector(nn.Module):
    """
    Projects a 2D spatial feature grid [B, C, H, W] into a 1D temporal latent sequence
    of shape [B, latent_dim=128, target_frames=75].

    How it works:
      1. Snake-scans (boustrophedon ordering) the HxW spatial patches so adjacent spatial
         locations remain temporally adjacent (simulating a physical stylus sliding across the patch).
      2. Interpolates the spatial sequence to `target_frames` (75 steps).
      3. Adds learnable temporal positional embeddings and refines the sequence with
         residual 1D depthwise-separable convolutions + multi-head self-attention.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int = 128,
        target_frames: int = 75,
        num_heads: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames

        self.channel_proj = nn.Sequential(
            nn.Conv1d(in_channels, latent_dim, kernel_size=1),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Learnable temporal scan positional embedding [1, 128, 75]
        self.pos_embedding = nn.Parameter(torch.randn(1, latent_dim, target_frames) * 0.02)

        # Multi-head self-attention over the 75 temporal frames to model periodic surface patterns
        self.norm1 = nn.LayerNorm(latent_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=num_heads, dropout=0.1, batch_first=True
        )

        # Local temporal refinement conv block
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(latent_dim, latent_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(latent_dim),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def _snake_flatten(self, feat_map: torch.Tensor) -> torch.Tensor:
        """
        Converts [B, C, H, W] into a continuous snake-scan sequence [B, C, H*W]
        by reversing alternate rows so the virtual stylus never teleports across edges.
        """
        b, c, h, w = feat_map.shape
        rows = []
        for r in range(h):
            row = feat_map[:, :, r, :]  # [B, C, W]
            if r % 2 == 1:
                row = torch.flip(row, dims=[-1])
            rows.append(row)
        return torch.cat(rows, dim=-1)  # [B, C, H*W]

    def forward(self, spatial_feat: torch.Tensor) -> torch.Tensor:
        # 1. Snake-scan 2D grid -> 1D spatial sequence [B, C, H*W]
        seq = self._snake_flatten(spatial_feat)

        # 2. Project channels to latent_dim (128)
        seq = self.channel_proj(seq)  # [B, 128, H*W]

        # 3. Interpolate spatial sequence length to exact target_frames (75)
        seq_75 = F.interpolate(
            seq, size=self.target_frames, mode="linear", align_corners=False
        )  # [B, 128, 75]

        # 4. Add learnable scanline positional encoding
        x = seq_75 + self.pos_embedding  # [B, 128, 75]

        # 5. Self-attention across the 75 frames
        x_perm = x.permute(0, 2, 1)  # [B, 75, 128]
        x_norm = self.norm1(x_perm)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = (x_perm + attn_out).permute(0, 2, 1)  # [B, 128, 75]

        # 6. Residual temporal conv refinement
        x = self.act(x + self.temporal_conv(x))  # [B, 128, 75]
        return x


class ImageToLatentEncoder(nn.Module):
    """
    Visual Texture Encoder that maps a [B, 3, 224, 224] RGB image to a [B, 128, 75]
    latent representation compatible with the SEANet Tactile Decoder.

    Extracts both mid-level (layer3: fine texture grain) and high-level (layer4: macro structure)
    features from a pre-trained ResNet backbone, plus global pooling for conditioning.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        latent_dim: int = 128,
        target_frames: int = 75,
        freeze_early_layers: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.latent_dim = latent_dim
        self.target_frames = target_frames

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
            c_layer3, c_layer4 = 1024, 2048
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            c_layer3, c_layer4 = 256, 512
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        # Split ResNet stages to capture multi-scale texture cues
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3  # Output: [B, c_layer3, 14, 14]
        self.layer4 = backbone.layer4  # Output: [B, c_layer4, 7, 7]

        # Global feature projector (for material-level global conditioning)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_proj = nn.Sequential(
            nn.Linear(c_layer4, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        if freeze_early_layers:
            for module in [self.stem, self.layer1, self.layer2]:
                for param in module.parameters():
                    param.requires_grad = False

        total_fused_channels = c_layer3 + c_layer4
        self.projector = ScanlineTemporalProjector(
            in_channels=total_fused_channels,
            latent_dim=latent_dim,
            target_frames=target_frames,
        )

    def forward(
        self, images: torch.Tensor, return_global: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            images: FloatTensor [B, 3, 224, 224]
            return_global: Whether to return [B, 256] global visual feature embedding
        Returns:
            latent: FloatTensor [B, 128, 75]
            (optional) global_emb: FloatTensor [B, 256]
        """
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        f3 = self.layer3(x)  # [B, C3, 14, 14]
        f4 = self.layer4(f3)  # [B, C4, 7, 7]

        # Upsample f4 to 14x14 so we preserve fine 14x14 spatial resolution
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        fused_spatial = torch.cat([f3, f4_up], dim=1)  # [B, C3+C4, 14, 14]

        latent = self.projector(fused_spatial)  # [B, 128, 75]

        if return_global:
            g_pool = self.global_pool(f4).flatten(1)  # [B, C4]
            global_emb = self.global_proj(g_pool)     # [B, 256]
            return latent, global_emb

        return latent
