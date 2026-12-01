from __future__ import annotations

import math

import torch
from torch import nn
from torchaudio.transforms import InverseSpectrogram, Spectrogram


class SpectralLowbandMerge(nn.Module):
    def __init__(
        self,
        *,
        n_fft: int = 2048,
        hop_length: int = 480,
        win_length: int = 2048,
        sample_rate: int = 48000,
        threshold: float = 0.99,
        transition_hz: float = 500.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.transition_hz = transition_hz
        self.stft = Spectrogram(
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power=None,
            pad_mode="constant",
        )
        self.istft = InverseSpectrogram(
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            pad_mode="constant",
        )

    def cutoff_bins(self, spec: torch.Tensor) -> torch.Tensor:
        energy = spec.abs().sum(dim=-1).cumsum(dim=-1)
        cutoff = torch.searchsorted(
            energy.contiguous(),
            (energy[:, -1:] * self.threshold).contiguous(),
        ).squeeze(-1)
        return cutoff.clamp(0, spec.size(1)).long()

    def _hz_to_bin(self, hz: float, num_bins: int) -> float:
        bin_hz = self.sample_rate / float(self.n_fft)
        return max(0.0, min(float(num_bins - 1), hz / bin_hz))

    def forward(
        self,
        generated: torch.Tensor,
        source: torch.Tensor,
        *,
        length: int,
        cutoff_hz: float | None = None,
        normalize: bool = False,
    ) -> torch.Tensor:
        if generated.ndim != 2 or source.ndim != 2:
            raise ValueError("generated and source must have shape [B, T]")

        gen_spec = self.stft(generated)
        src_spec = self.stft(source)

        frames = min(gen_spec.size(-1), src_spec.size(-1))
        gen_spec = gen_spec[:, :, :frames]
        src_spec = src_spec[:, :, :frames]

        num_bins = gen_spec.size(1)
        if cutoff_hz is not None:
            cutoff = torch.full(
                (gen_spec.size(0),),
                self._hz_to_bin(cutoff_hz, num_bins),
                device=gen_spec.device,
                dtype=torch.float32,
            )
        else:
            cutoff = self.cutoff_bins(src_spec).to(dtype=torch.float32)

        freq_idx = torch.arange(
            num_bins, device=gen_spec.device, dtype=torch.float32
        ).view(1, -1, 1)
        cutoff_col = cutoff.view(-1, 1, 1)

        transition_bins = max(
            0.0, self.transition_hz / (self.sample_rate / float(self.n_fft))
        )
        if transition_bins > 0.0:
            start = (cutoff_col - transition_bins).clamp_min(0.0)
            span = (cutoff_col - start).clamp_min(1e-6)
            t = ((freq_idx - start) / span).clamp(0.0, 1.0)
            w_src = torch.cos(t * (math.pi / 2.0))
            w_gen = torch.sin(t * (math.pi / 2.0))
            merged = src_spec * w_src + gen_spec * w_gen
        else:
            use_source = freq_idx < cutoff_col
            merged = torch.where(use_source, src_spec, gen_spec)

        audio = self.istft(merged, length=length)
        if normalize:
            peak = audio.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            return audio / peak * 0.99
        return audio
