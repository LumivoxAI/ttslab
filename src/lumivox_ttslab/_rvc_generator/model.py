"""RVC v2 inference adapted from AI Hispano Applio 3.6.5 (LICENSE-Applio)."""

from typing import Any
from pathlib import Path

import torch
from torch import nn

from lumivox_ttslab._rvc_generator.encoders import TextEncoder
from lumivox_ttslab._rvc_generator.residuals import ResidualCouplingBlock
from lumivox_ttslab._rvc_generator.generators.hifigan_nsf import HiFiGANNSFGenerator


class Generator(nn.Module):
    """Inference-only v2/F0 HiFi-GAN RVC generator."""

    def __init__(self, config: list[Any], speakers: int, sample_rate: int, rng: torch.Generator) -> None:
        super().__init__()
        (
            spec_channels,
            _segment_size,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            _resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            _spk_embed_dim,
            gin_channels,
        ) = config[:17]
        del spec_channels, _resblock
        self.enc_p = TextEncoder(
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            768,
            f0=True,
        )
        self.dec = HiFiGANNSFGenerator(
            inter_channels,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sample_rate,
        )
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(speakers, gin_channels)
        self.rng = rng
        self.dec.m_source.l_sin_gen.rng = rng

    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        noise = torch.empty_like(m_p).normal_(generator=self.rng)
        z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        return self.dec(z * x_mask, nsff0, g=g)


def load(path: Path, device: torch.device) -> tuple[nn.Module, int]:
    """Load a local RVC v2/F0 HiFi-GAN checkpoint without executing pickle code."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != "v2" or checkpoint.get("f0") != 1:
        raise ValueError("RVC checkpoint must be v2 with F0")
    config = checkpoint["config"]
    sample_rate = int(config[-1])
    if sample_rate not in (40_000, 48_000):
        raise ValueError(f"unsupported RVC sample rate: {sample_rate}")
    if checkpoint.get("vocoder", "HiFi-GAN") != "HiFi-GAN":
        raise ValueError("only the HiFi-GAN vocoder is supported")
    weights = checkpoint["weight"]
    rng = torch.Generator(device=device).manual_seed(42)
    generator = Generator(config, weights["emb_g.weight"].shape[0], sample_rate, rng)
    generator.load_state_dict(weights, strict=True)
    generator.to(device=device, dtype=torch.float32).eval()
    return generator, sample_rate
