"""Attention building blocks; integration choices are tracked in docs/evidence.md.

ContextualTransformer is adapted from JDAI-CV/CoTNet models/cotnet.py:
Copyright [2021], [JD.com, Inc., JD AI], Apache License 2.0.
See references/cot_LICENSE for the upstream license and notices.
Changes: pure PyTorch local aggregation, explicit validation, no timm/CuPy.
This is the cited CoT implementation, NOT verified YO-CSA author code.
"""
import torch
from torch import nn
from torch.nn import functional as F


def local_aggregation(x, weights, kernel_size=3):
    """Zero-padded dynamic local convolution, stride 1, one attention head.

    x: B,C,H,W; weights: B,G,K*K,H,W. Channels share weights by
    channel_index % G, matching the upstream CUDA kernel, not contiguous groups.
    Unfold is a reference implementation; its memory cost is not real-time evidence.
    """
    if x.ndim != 4 or weights.ndim != 5:
        raise ValueError("Expected x[B,C,H,W], weights[B,G,K*K,H,W]")
    b, c, h, w = x.shape
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be positive and odd")
    if weights.shape[0] != b or weights.shape[2:] != (kernel_size**2, h, w):
        raise ValueError("Weight dimensions do not match input")
    g = weights.shape[1]
    if g < 1 or c % g:
        raise ValueError("Weight group count must divide channels")
    patches = F.unfold(x, kernel_size, padding=kernel_size // 2)
    patches = patches.reshape(b, c // g, g, kernel_size**2, h, w)
    return (patches * weights.unsqueeze(1)).sum(3).reshape(b, c, h, w)


class ContextualTransformer(nn.Module):
    """CoTNet CotLayer structure with CPU-compatible local aggregation."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        if channels % 8 or channels < 8:
            raise ValueError("CoT reference configuration requires channels divisible by 8")
        self.kernel_size = kernel_size
        self.channels = channels
        self.key = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                      groups=4, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        groups = channels // 8
        self.weights = nn.Sequential(
            nn.Conv2d(2 * channels, channels // 2, 1, bias=False),
            nn.BatchNorm2d(channels // 2), nn.ReLU(),
            nn.Conv2d(channels // 2, kernel_size**2 * groups, 1),
            nn.GroupNorm(groups, kernel_size**2 * groups))
        self.value = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                   nn.BatchNorm2d(channels))
        self.dynamic = nn.Sequential(nn.BatchNorm2d(channels), nn.SiLU())
        hidden = max(channels // 2, 32)
        self.fusion = nn.Sequential(nn.Conv2d(channels, hidden, 1),
                                    nn.BatchNorm2d(hidden), nn.ReLU(),
                                    nn.Conv2d(hidden, 2 * channels, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        static = self.key(x)
        weights = self.weights(torch.cat((x, static), 1))
        weights = weights.reshape(b, c // 8, self.kernel_size**2, h, w)
        dynamic = self.dynamic(local_aggregation(self.value(x), weights, self.kernel_size))
        pair = torch.stack((dynamic, static), dim=2)
        pooled = pair.sum(2).mean((2, 3), keepdim=True)
        gates = self.fusion(pooled).reshape(b, c, 2, 1, 1).softmax(2)
        return (pair * gates).sum(2)


class SpatialGroupEnhance(nn.Module):
    """SGE paper mechanism. Group count is configurable, not supplied by YO-CSA-T.

    Local-to-global correlation is standardized per group then affine-gated.
    Population variance avoids NaN on 1x1 features; this is an explicit choice.
    """

    def __init__(self, groups=8, eps=1e-5):
        super().__init__()
        if groups < 1 or eps <= 0:
            raise ValueError("groups and eps must be positive")
        self.groups, self.eps = groups, eps
        self.scale = nn.Parameter(torch.zeros(1, groups, 1, 1))
        self.bias = nn.Parameter(torch.ones(1, groups, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        if c % self.groups:
            raise ValueError("SGE groups must divide channels")
        grouped = x.reshape(b, self.groups, c // self.groups, h, w)
        descriptor = grouped.mean((-2, -1), keepdim=True)
        score = (grouped * descriptor).sum(2)
        mean = score.mean((-2, -1), keepdim=True)
        # Epsilon inside sqrt also keeps gradients finite for constant features.
        std = (score.var((-2, -1), correction=0, keepdim=True) + self.eps**2).sqrt()
        score = (score - mean) / std
        gate = (score * self.scale + self.bias).sigmoid().unsqueeze(2)
        return (grouped * gate).reshape_as(x)
