from typing import List, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleSTFTLoss(nn.Module):
    """
    Computes Spectral Convergence Loss and Log-STFT Magnitude Loss at a single resolution.
    """

    def __init__(self, fft_size: int, hop_size: int, win_length: int):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def _stft_mag(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T]
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x,
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
        )
        return torch.abs(spec) + 1e-7  # [B, F, Frames]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_mag = self._stft_mag(pred)
        targ_mag = self._stft_mag(target)

        # Spectral convergence loss
        sc_loss = torch.norm(targ_mag - pred_mag, p="fro") / (torch.norm(targ_mag, p="fro") + 1e-7)

        # Log-STFT magnitude loss
        log_mag_loss = F.l1_loss(torch.log(pred_mag), torch.log(targ_mag))
        return sc_loss, log_mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    """
    Phase-invariant Multi-Resolution STFT loss across multiple window scales.
    Crucial for Image-to-Haptic synthesis where static image crops are not phase-locked to tactile recordings.
    """

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (64, 128, 256, 512),
        win_lengths: Tuple[int, ...] = (256, 512, 1024, 2048),
    ):
        super().__init__()
        self.losses = nn.ModuleList(
            [
                SingleSTFTLoss(f, h, w)
                for f, h, w in zip(fft_sizes, hop_sizes, win_lengths)
            ]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        total_sc = 0.0
        total_mag = 0.0
        for loss_fn in self.losses:
            sc, mag = loss_fn(pred, target)
            total_sc = total_sc + sc
            total_mag = total_mag + mag

        return (total_sc + total_mag) / len(self.losses)


class BiomimeticMechanoreceptorLoss(nn.Module):
    """
    Weights frequency-domain errors according to human skin mechanoreceptor sensitivity:
      - Meissner Corpuscles (RA-I): 10 - 100 Hz (flutter / coarse roughness)
      - Pacinian Corpuscles (PC):   100 - 500 Hz (peak sensitivity ~200-250 Hz, micro-roughness)
      - Upper tactile band:        500 - 800 Hz
    """

    def __init__(self, sample_rate: int = 16000, n_fft: int = 2048):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft

        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # [F]
        weights = torch.zeros_like(freqs)

        # Meissner band (10 - 100 Hz): weight 1.5
        meissner_mask = (freqs >= 10.0) & (freqs < 100.0)
        weights[meissner_mask] = 1.5

        # Pacinian band (100 - 500 Hz, peak at 250 Hz): weight 2.5
        pacinian_mask = (freqs >= 100.0) & (freqs <= 500.0)
        weights[pacinian_mask] = 2.5

        # Upper tactile band (500 - 800 Hz): weight 1.0
        upper_mask = (freqs > 500.0) & (freqs <= 800.0)
        weights[upper_mask] = 1.0

        # Sub-10Hz or >800Hz: small penalty (0.2) to suppress non-tactile noise
        other_mask = (freqs < 10.0) | (freqs > 800.0)
        weights[other_mask] = 0.2

        self.register_buffer("freq_weights", weights.unsqueeze(0), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        pred_fft = torch.abs(torch.fft.rfft(pred, n=self.n_fft)) + 1e-7
        targ_fft = torch.abs(torch.fft.rfft(target, n=self.n_fft)) + 1e-7

        w = self.freq_weights.to(device=pred.device, dtype=pred.dtype)
        weighted_diff = w * torch.abs(torch.log(pred_fft) - torch.log(targ_fft))
        return torch.mean(weighted_diff)


class HapticTextureLoss(nn.Module):
    """
    Combined loss function for Image (+ Audio) to Haptic synthesis:
      L_total = w_stft * L_MR_STFT + w_bio * L_Biomimetic + w_env * L_RMS_Envelope + w_l1 * L_Time_L1
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        w_stft: float = 1.0,
        w_bio: float = 0.8,
        w_env: float = 0.5,
        w_l1: float = 0.2,
    ):
        super().__init__()
        self.mr_stft = MultiResolutionSTFTLoss()
        self.bio_loss = BiomimeticMechanoreceptorLoss(sample_rate=sample_rate)
        self.w_stft = w_stft
        self.w_bio = w_bio
        self.w_env = w_env
        self.w_l1 = w_l1

        # 10 ms RMS window
        self.env_win = max(8, int(0.010 * sample_rate))

    def _rms_envelope(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T]
        if x.dim() == 2:
            x = x.unsqueeze(1)
        sq = x**2
        mean_sq = F.avg_pool1d(sq, kernel_size=self.env_win, stride=self.env_win // 2)
        return torch.sqrt(mean_sq + 1e-7)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_stft = self.mr_stft(pred, target)
        l_bio = self.bio_loss(pred, target)

        pred_env = self._rms_envelope(pred)
        targ_env = self._rms_envelope(target)
        l_env = F.l1_loss(pred_env, targ_env) + F.l1_loss(
            torch.mean(pred_env, dim=-1), torch.mean(targ_env, dim=-1)
        )

        l_l1 = F.l1_loss(pred, target)

        total = (
            self.w_stft * l_stft
            + self.w_bio * l_bio
            + self.w_env * l_env
            + self.w_l1 * l_l1
        )

        metrics = {
            "loss_total": float(total.detach().cpu()),
            "loss_stft": float(l_stft.detach().cpu()),
            "loss_bio": float(l_bio.detach().cpu()),
            "loss_env": float(l_env.detach().cpu()),
            "loss_l1": float(l_l1.detach().cpu()),
        }
        return total, metrics
