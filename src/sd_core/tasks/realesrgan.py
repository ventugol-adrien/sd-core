"""Shared tiled inference for local Real-ESRGAN x4plus RRDB checkpoints."""

from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F


def _conv(inputs: int, outputs: int) -> nn.Conv2d:
    return nn.Conv2d(inputs, outputs, 3, padding=1)


class _DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(4):
            self.add_module(f"conv{i + 1}", _conv(64 + 32 * i, 32))
        self.conv5 = _conv(192, 64)

    def forward(self, x: Tensor) -> Tensor:
        features = x
        for i in range(1, 5):
            layer = self.get_submodule(f"conv{i}")
            features = torch.cat((features, F.leaky_relu(layer(features), 0.2)), dim=1)
        return x + 0.2 * self.conv5(features)


class _RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1 = _DenseBlock()
        self.rdb2 = _DenseBlock()
        self.rdb3 = _DenseBlock()

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class _X4Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = _conv(3, 64)
        self.body = nn.Sequential(*(_RRDB() for _ in range(23)))
        self.conv_body = _conv(64, 64)
        self.conv_up1 = _conv(64, 64)
        self.conv_up2 = _conv(64, 64)
        self.conv_hr = _conv(64, 64)
        self.conv_last = _conv(64, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


def load_model(path: Path) -> _X4Plus:
    weights = torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = _X4Plus()
    model.load_state_dict(weights.get("params_ema", weights.get("params", weights)), assign=True)
    return model.eval().to(device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32)


def enhance(model: _X4Plus, image: Image.Image, scale: float) -> Image.Image:
    device = next(model.parameters()).device
    width, height = image.size
    result = Image.new("RGB", (4 * width, 4 * height))
    # Discard the 10-pixel halo after inference so tile edges have context.
    for y in range(0, height, 512):
        for x in range(0, width, 512):
            left, top = max(0, x - 10), max(0, y - 10)
            right, bottom = min(width, x + 512), min(height, y + 512)
            tile = image.crop((left, top, min(width, right + 10), min(height, bottom + 10)))
            pixels = torch.frombuffer(bytearray(tile.tobytes()), dtype=torch.uint8)
            rgb = pixels.view(tile.height, tile.width, 3).permute(2, 0, 1)
            output = model(rgb.unsqueeze(0).to(device, torch.float32) / 255)[0]
            core = output[:, 4 * (y - top):4 * (bottom - top), 4 * (x - left):4 * (right - left)]
            data = core.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu()
            size = (4 * (right - x), 4 * (bottom - y))
            result.paste(Image.frombytes("RGB", size, data.numpy().tobytes()), (4 * x, 4 * y))
    if scale == 4:
        return result
    return result.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
