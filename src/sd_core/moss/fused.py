"""Inference-only Triton kernels for MOSS BF16 transformer blocks."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rotate(X, Rope, Out, HEADS: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, HALF)
    pos = row // HEADS * (2 * HALF) + col
    offset = row * (2 * HALF) + col
    a = tl.load(X + offset).to(tl.float32)
    b = tl.load(X + offset + HALF).to(tl.float32)
    sin = tl.load(Rope + pos).to(tl.float32)
    cos = tl.load(Rope + pos + HALF).to(tl.float32)
    # Round both products before addition, as in the BF16 reference.
    lo = (a * cos).to(tl.bfloat16).to(tl.float32) - (b * sin).to(tl.bfloat16).to(tl.float32)
    hi = (b * cos).to(tl.bfloat16).to(tl.float32) + (a * sin).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, lo)
    tl.store(Out + offset + HALF, hi)


def rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    batch, tokens, heads, dim = x.shape
    if batch != 1 or dim != 128 or rope.shape != (1, tokens, dim):
        raise ValueError("Expected a single MOSS sequence with 128-wide rotary features")
    if not x.is_contiguous() or not rope.is_contiguous():
        raise ValueError("Expected contiguous rotary inputs")
    out = torch.empty_like(x)
    _rotate[(tokens * heads,)](x, rope, out, heads, dim // 2, num_warps=1)
    return out


@triton.jit
def _rms(X, W, Scale, Shift, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * N + col
    x = tl.load(X + offset, col < N, other=0.).to(tl.float32)
    w = tl.load(W + col, col < N, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1.e-6)
    # Preserve the eager BF16 rounding boundaries before modulation.
    y = (x * inv).to(tl.bfloat16).to(tl.float32) * w
    if Scale is not None:
        scale = tl.load(Scale + col, col < N, other=0.).to(tl.float32)
        shift = tl.load(Shift + col, col < N, other=0.).to(tl.float32)
        factor = (1. + scale).to(tl.bfloat16).to(tl.float32)
        y = y.to(tl.bfloat16).to(tl.float32) * factor
        y = y.to(tl.bfloat16).to(tl.float32) + shift
    tl.store(Out + offset, y, col < N)


def rms(x: torch.Tensor, weight: torch.Tensor, scale=None, shift=None) -> torch.Tensor:
    n = x.shape[-1]
    if not x.is_contiguous() or weight.shape != (n,) or not weight.is_contiguous():
        raise ValueError("Expected contiguous MOSS features and RMS weights")
    if scale is not None and (shift is None or scale.numel() != n or shift.numel() != n
                              or not scale.is_contiguous() or not shift.is_contiguous()):
        raise ValueError("Expected one contiguous modulation vector per feature")
    out = torch.empty_like(x)
    _rms[(x.numel() // n,)](
        x, weight, scale, shift, out, n, triton.next_power_of_2(n),
        num_warps=1 if n <= 128 else 4,
    )
    return out


@triton.jit
def _situ(H, G, Out, Stride, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * Stride + col
    h = tl.load(H + offset, col < N, other=0.).to(tl.float32)
    g = tl.load(G + offset, col < N, other=0.).to(tl.float32)
    a = libdevice.tanh(g / 4.).to(tl.bfloat16).to(tl.float32) * 4.
    b = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    c = libdevice.tanh((h / 25.).to(tl.bfloat16).to(tl.float32))
    d = c.to(tl.bfloat16).to(tl.float32) * 25.
    y = (a * b).to(tl.bfloat16).to(tl.float32) * d.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * N + col, y, col < N)


def situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    n = hidden.shape[-1]
    if hidden.shape != gate.shape or hidden.stride() != gate.stride() or hidden.stride(-1) != 1:
        raise ValueError("Expected matching MOSS projection halves")
    out = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    hidden, gate = hidden.view(-1, n), gate.view(-1, n)
    _situ[(hidden.numel() // n, triton.cdiv(n, 1024))](hidden, gate, out, hidden.stride(0), n, 1024)
    return out
