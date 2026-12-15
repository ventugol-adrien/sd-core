import torch
from torch import nn
from torch.nn import functional as F


class Fp8Linear(nn.Module):
    """Keep FP8 weights resident and apply scalar or per-channel scales at inference."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn)
        )
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16) if bias else None)
        self.register_buffer("lora_A", None, persistent=False)
        self.register_buffer("lora_B", None, persistent=False)
        self.lora_scale = 0.0

    def attach_lora(self, lora_A: torch.Tensor, lora_B: torch.Tensor, scale: float) -> None:
        self.lora_A = lora_A.to(device=self.weight.device, dtype=torch.bfloat16)
        self.lora_B = lora_B.to(device=self.weight.device, dtype=torch.bfloat16)
        self.lora_scale = float(scale)

    def detach_lora(self) -> None:
        self.lora_A = None
        self.lora_B = None
        self.lora_scale = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight_scale.to(x.dtype)
        if scale.ndim == 1:
            scale = scale.unsqueeze(1)
        weight = self.weight.to(x.dtype) * scale
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, weight, bias)
        if self.lora_A is not None:
            lora = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            out.add_(lora, alpha=self.lora_scale)
        return out

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.weight = self.weight.to(torch.float8_e4m3fn)
        self.weight_scale = self.weight_scale.to(torch.float32)
        return self
