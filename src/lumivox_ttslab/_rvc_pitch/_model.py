"""RMVPE inference adapted from AI Hispano Applio 3.6.5 (LICENSE-Applio)."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float32]
N_MELS = 128
N_CLASS = 360


def _mel_basis() -> Tensor:
    """Build librosa's HTK mel triangles with Slaney area normalization."""
    fft_hz = np.linspace(0.0, 8000.0, 513)
    mel_min = 2595.0 * np.log10(1.0 + 30.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + 8000.0 / 700.0)
    mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    ramps = hz_points[:, None] - fft_hz[None, :]
    widths = np.diff(hz_points)
    lower = -ramps[:-2] / widths[:-1, None]
    upper = ramps[2:] / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
    weights *= (2.0 / (hz_points[2:] - hz_points[:-2]))[:, None]
    return torch.from_numpy(weights)


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.is_shortcut = in_channels != out_channels
        if self.is_shortcut:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) + (self.shortcut(x) if self.is_shortcut else x)


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.conv = nn.ModuleList(
            [ConvBlockRes(in_channels, out_channels, momentum)]
            + [ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)]
        )
        self.pool = nn.AvgPool2d(kernel_size) if kernel_size is not None else None

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        for block in self.conv:
            x = block(x)
        return x if self.pool is None else (x, self.pool(x))


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_channel = out_channels

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = self.bn(x)
        skips: list[Tensor] = []
        for layer in self.layers:
            result = layer(x)
            assert isinstance(result, tuple)
            skip, x = result
            skips.append(skip)
        return x, skips


class Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int, momentum: float = 0.01):
        super().__init__()
        self.layers = nn.ModuleList(
            [ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)]
            + [ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum) for _ in range(n_inters - 1)]
        )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            result = layer(x)
            assert isinstance(result, Tensor)
            x = result
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: tuple[int, int], n_blocks: int = 1, momentum: float = 0.01
    ):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, 3, stride=stride, padding=1, output_padding=out_padding, bias=False
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList(
            [ConvBlockRes(out_channels * 2, out_channels, momentum)]
            + [ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)]
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.conv1(x)
        x = torch.cat((x, skip), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self, in_channels: int, n_decoders: int, stride: tuple[int, int], n_blocks: int, momentum: float = 0.01
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: Tensor, skips: list[Tensor]) -> Tensor:
        for layer, skip in zip(self.layers, reversed(skips)):
            x = layer(x, skip)
        return x


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int):
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.gru(x)[0]


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: Tensor) -> Tensor:
        x, skips = self.encoder(x)
        return self.decoder(self.intermediate(x), skips)


class E2E(nn.Module):
    def __init__(self, n_blocks: int, n_gru: int, kernel_size: tuple[int, int]):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks)
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.fc = nn.Sequential(
            BiGRU(3 * N_MELS, 256, n_gru),
            nn.Linear(512, N_CLASS),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel: Tensor) -> Tensor:
        x = self.cnn(self.unet(mel.transpose(-1, -2).unsqueeze(1)))
        return self.fc(x.transpose(1, 2).flatten(-2))


class MelSpectrogram(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mel_basis", _mel_basis())
        # Match the checkpoint frontend: construct on CPU, then move with the model.
        self.register_buffer("window", torch.hann_window(1024))

    def forward(self, audio: Tensor) -> Tensor:
        spectrum = torch.stft(
            audio, n_fft=1024, hop_length=160, win_length=1024, window=self.window, center=True, return_complex=True
        )
        magnitude = torch.sqrt(spectrum.real.pow(2) + spectrum.imag.pow(2))
        return torch.log(torch.clamp(torch.matmul(self.mel_basis, magnitude), min=1e-5))


class RMVPE(nn.Module):
    """RMVPE F0 extractor for mono 16 kHz float32 audio."""

    def __init__(self) -> None:
        super().__init__()
        self.model = E2E(4, 1, (2, 2))
        self.mel_extractor = MelSpectrogram()
        self.cents_mapping = np.pad(20 * np.arange(N_CLASS, dtype=np.float64) + 1997.3794084376191, (4, 4))

    def infer_from_audio(self, audio: FloatArray, thred: float = 0.03) -> NDArray[np.float64]:
        mel = self.mel_extractor(torch.from_numpy(audio).to(self.mel_extractor.mel_basis.device).unsqueeze(0))
        n_frames = mel.shape[-1]
        pad_frames = 32 * ((n_frames - 1) // 32 + 1)
        if pad_frames > n_frames:
            mel = F.pad(mel, (0, pad_frames - n_frames), mode="reflect")
        chunks = [self.model(mel[..., start : start + 32000]) for start in range(0, pad_frames, 32000)]
        output = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
        salience = output[:, :n_frames].squeeze(0).cpu().numpy()
        center = np.argmax(salience, axis=1) + 4
        padded = np.pad(salience, ((0, 0), (4, 4)))
        offsets = np.arange(-4, 5)
        indexes = center[:, None] + offsets[None, :]
        local = padded[np.arange(padded.shape[0])[:, None], indexes]
        mapping = self.cents_mapping
        cents = np.sum(local * mapping[indexes], axis=1) / np.sum(local, axis=1)
        cents[np.max(salience, axis=1) <= thred] = 0
        f0 = 10.0 * np.power(2.0, cents / 1200.0)
        f0[f0 == 10.0] = 0.0
        return f0
