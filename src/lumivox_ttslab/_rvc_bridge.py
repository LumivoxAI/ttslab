"""Shared Silero acoustic → RVC feature graph. W640 deployment."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


def inputs(states: torch.Tensor) -> torch.Tensor:
    # Two acoustic samples per ContentVec frame to retain within-pair changes.
    samples = len(states) * 200
    count = (samples + 31600) // 320 + 1
    pos = 320 * torch.arange(count, device=states.device) - 16000
    end = samples - 1
    grid = torch.stack((pos + 40, pos + 200), 1)
    t = (((grid + end) % (2 * end) - end).abs() / 200 - 0.5).clamp(0, len(states) - 1)
    pair = torch.lerp(states[t.long()], states[t.ceil().long()], t.frac().unsqueeze(-1))
    center = pos + 200
    inside = (center >= 0) & (center < samples)
    distance = torch.stack((center, samples - center), 1) / 16000
    return torch.cat((pair.flatten(1), inside[:, None], distance.clamp(-1, 1)), 1)


class Residual(nn.Module):  # type: ignore[misc]
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.mix = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = (self.norm(x) * mask).transpose(1, 2)
        return x + self.mix(F.gelu(self.conv(y).transpose(1, 2)))


class Attention(nn.Module):  # type: ignore[misc]
    """Bidirectional context over one utterance, including its reflected margins."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n, t, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(n, t, 3, width // 64, 64).permute(2, 0, 3, 1, 4).unbind()
        valid = mask.transpose(1, 2).unsqueeze(1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
        return x + self.out(y.transpose(1, 2).reshape(n, t, width))


class Bridge(nn.Module):  # type: ignore[misc]
    def __init__(self, width: int = 256, attention: bool = False) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(387))
        self.register_buffer("scale", torch.ones(387))
        self.project = nn.Linear(387, width)
        layout: tuple[int, ...] = (1, 2, 1, 4, 8, 16, 8, 4, 2, 1)
        if attention:
            layout = (1, 2, 1, 4, 1, 0, 2, 4, 8, 0, 4, 2, 1, 0, 1)
        self.blocks = nn.ModuleList(Residual(width, d) if d else Attention(width) for d in layout)
        self.pitch = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 4))
        self.features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 768))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.project((x - self.mean) / self.scale)
        for i, block in enumerate(self.blocks):
            h = block(h, valid.unsqueeze(-1))
            if i == 3:
                voice, pitch = self.pitch(h).float().chunk(2, -1)
        return self.features(h).float(), voice, pitch

    def predict(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = inputs(states)[None]
        content, voice, pitch = self(x, torch.ones_like(x[:, :, 0], dtype=torch.bool))
        return content, (200 * (pitch / 5).exp() * (voice > 0)).reshape(1, -1)


def load(path: Path, device: torch.device) -> Bridge:
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip().lower()
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Silero bridge SHA-256 mismatch")
    with torch.device("meta"):
        graph = Bridge(width=640, attention=True)
    graph.load_state_dict(load_file(path, device=str(device)), assign=True)
    graph.eval()
    return graph
