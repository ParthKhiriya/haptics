from pathlib import Path
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.image_encoder import ImageToLatentEncoder


class MultimodalLatentFusion(nn.Module):
    """
    Adaptive fusion module that combines audio latents [B, 128, 75] and visual latents [B, 128, 75].
    Uses channel-wise gating and cross-attention to allow visual features (surface grain, micro-roughness)
    to modulate the acoustic temporal trajectory.
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        # Channel-wise adaptive gate
        self.gate = nn.Sequential(
            nn.Conv1d(latent_dim * 2, latent_dim, kernel_size=1),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=1),
            nn.Sigmoid(),
        )

        # Cross-modal residual refinement block
        self.refine = nn.Sequential(
            nn.Conv1d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=1),
        )

    def forward(self, audio_latents: torch.Tensor, visual_latents: torch.Tensor) -> torch.Tensor:
        # Align lengths if needed
        min_len = min(audio_latents.shape[-1], visual_latents.shape[-1])
        a = audio_latents[:, :, :min_len]
        v = visual_latents[:, :, :min_len]

        cat = torch.cat([a, v], dim=1)  # [B, 256, min_len]
        alpha = self.gate(cat)          # [B, 128, min_len] in (0, 1)

        fused = alpha * a + (1.0 - alpha) * v
        out = fused + 0.2 * self.refine(fused)
        return out


class SEANetResnetBlock1D(nn.Module):
    """1D Residual Dilated Convolution Block with LeakyReLU activations."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv1d(channels, channels // 2, kernel_size=kernel_size, dilation=dilation, padding=padding),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(channels // 2, channels, kernel_size=1),
        )
        self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.block(x)


class SEANetUpsampleBlock1D(nn.Module):
    """Upsampling stage using ConvTranspose1d followed by dilated residual blocks."""

    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        kernel_size = stride * 2
        padding = stride // 2
        output_padding = stride % 2

        self.upsample = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.ConvTranspose1d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
            ),
        )
        self.res_blocks = nn.Sequential(
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=1),
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=3),
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.res_blocks(x)
        return x


class SEANetTactileDecoder(nn.Module):
    """
    Stand-alone SEANet Tactile Decoder:
      - Input: Latent tensor [Batch, 128, 75]
      - 2-layer LSTM for long-range temporal rhythm modeling
      - Residual Transposed Convolution upsampling
      - LeakyReLU activations throughout, unconstrained output
    """

    def __init__(
        self,
        latent_dim: int = 128,
        target_length: int = 4800,
        upsample_strides: Tuple[int, ...] = (4, 4, 4),
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_length = target_length

        self.in_conv = nn.Conv1d(latent_dim, 256, kernel_size=7, padding=3)

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
        )

        channels = [256, 128, 64, 32]
        up_layers = []
        for i, stride in enumerate(upsample_strides):
            up_layers.append(SEANetUpsampleBlock1D(channels[i], channels[i + 1], stride=stride))
        self.upsampler = nn.Sequential(*up_layers)

        self.out_conv = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv1d(channels[len(upsample_strides)], 1, kernel_size=7, padding=3),
        )

    def forward(self, z: torch.Tensor, audio: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.in_conv(z)
        x_seq = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x_seq)
        x = x + lstm_out.permute(0, 2, 1)

        x = self.upsampler(x)

        if x.shape[-1] != self.target_length:
            x = F.interpolate(x, size=self.target_length, mode="linear", align_corners=False)

        out = self.out_conv(x)
        return out


def build_decoder(
    target_length: int = 4800,
    latent_dim: int = 128,
    prefer_sliding_seanet: bool = True,
) -> nn.Module:
    """
    Builds the tactile decoder. Defaults to SlidingSEANetDecoder from src.models.decoder_sliding
    to allow 100% parameter loading from checkpoints/best_sliding_decoder.pt.
    Falls back to SEANetTactileDecoder.
    """
    if prefer_sliding_seanet:
        try:
            from src.models.decoder_sliding import SlidingSEANetDecoder
            decoder = SlidingSEANetDecoder(
                latent_dim=latent_dim,
                hidden_dim=256,
                target_length=target_length,
                num_tactile_bands=40,
                output_dim=1,
            )
            return decoder
        except Exception as e:
            print(f"[build_decoder] Falling back to SEANetTactileDecoder due to: {e}")

    return SEANetTactileDecoder(latent_dim=latent_dim, target_length=target_length)


class ImageToHapticModel(nn.Module):
    """
    Multimodal Image + Audio to Haptic Generator:
      - Takes Texture Image [B, 3, 224, 224] AND/OR Audio [B, 1, 16000]
      - Encodes Image via ImageToLatentEncoder -> [B, 128, 75]
      - Encodes Audio via FrozenAudioEncoder (EnCodec) -> [B, 128, 75]
      - Fuses multimodal representations via MultimodalLatentFusion
      - Generates 1D Vibrotactile Waveform [B, 1, target_length] via SlidingSEANetDecoder
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained_backbone: bool = True,
        latent_dim: int = 128,
        target_frames: int = 75,
        target_length: int = 4800,
        freeze_early_backbone: bool = True,
        use_audio_encoder: bool = True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames
        self.target_length = target_length

        # 1. Visual Encoder
        self.encoder = ImageToLatentEncoder(
            backbone_name=backbone_name,
            pretrained=pretrained_backbone,
            latent_dim=latent_dim,
            target_frames=target_frames,
            freeze_early_layers=freeze_early_backbone,
        )

        # 2. Audio Encoder (Frozen EnCodec from controlled sliding)
        self.audio_encoder = None
        if use_audio_encoder:
            try:
                from src.models.encodec_wrapper import FrozenAudioEncoder
                self.audio_encoder = FrozenAudioEncoder(target_bandwidth=1.5, input_sr=16000)
            except Exception as e:
                print(f"[ImageToHapticModel] Audio encoder optional load skipped: {e}")

        # 3. Multimodal Fusion
        self.fusion = MultimodalLatentFusion(latent_dim=latent_dim)

        # 4. Decoder (warm-startable from best_sliding_decoder.pt)
        self.decoder = build_decoder(
            target_length=target_length,
            latent_dim=latent_dim,
            prefer_sliding_seanet=True,
        )

    def load_pretrained_sliding_decoder(self, checkpoint_path: Union[str, Path]) -> Tuple[int, int]:
        """
        Warm-starts the tactile decoder using weights from `checkpoints/best_sliding_decoder.pt`.
        Returns (num_loaded_keys, total_decoder_keys).
        """
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            print(f"[ImageToHapticModel] Checkpoint not found at {ckpt_path}; training from scratch.")
            return 0, len(self.decoder.state_dict())

        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "decoder_state_dict" in state:
            state = state["decoder_state_dict"]

        decoder_dict = self.decoder.state_dict()
        compatible = {}
        for k, v in state.items():
            # Match directly or strip 'decoder.' prefix
            target_k = k if k in decoder_dict else k.replace("decoder.", "")
            if target_k in decoder_dict and v.shape == decoder_dict[target_k].shape:
                compatible[target_k] = v

        decoder_dict.update(compatible)
        self.decoder.load_state_dict(decoder_dict, strict=False)
        print(
            f"[ImageToHapticModel] Warm-started decoder from {ckpt_path.name}: "
            f"loaded {len(compatible)}/{len(decoder_dict)} parameter tensors."
        )
        return len(compatible), len(decoder_dict)

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass supporting:
          - Multimodal Audio + Image -> Haptic (when both provided)
          - Image-only -> Haptic (when audio is None)
          - Audio-only -> Haptic (when images is None)
        """
        visual_latent = None
        if images is not None:
            visual_latent = self.encoder(images)  # [B, 128, 75]

        audio_latent = None
        if audio is not None and self.audio_encoder is not None:
            # Check audio is non-zero
            if audio.abs().max() > 1e-6:
                with torch.no_grad():
                    audio_latent = self.audio_encoder(audio)  # [B, 128, 75]

        # Combine or select latents
        if visual_latent is not None and audio_latent is not None:
            latent = self.fusion(audio_latent, visual_latent)
        elif visual_latent is not None:
            latent = visual_latent
        elif audio_latent is not None:
            latent = audio_latent
        else:
            raise ValueError("Must provide either `images` or `audio` (or both).")

        # Decode to 1D tactile waveform
        waveform = self.decoder(latent, audio=audio)

        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.shape[-1] != self.target_length:
            waveform = F.interpolate(
                waveform, size=self.target_length, mode="linear", align_corners=False
            )

        if return_latent:
            return waveform, latent
        return waveform
