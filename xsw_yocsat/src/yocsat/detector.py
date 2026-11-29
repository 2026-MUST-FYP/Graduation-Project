"""YO-CSA reconstruction on pinned Ultralytics 8.3.0 (AGPL-3.0).

The architecture choices below are hypotheses, not recovered author settings.
No site-packages monkey patches and no implicit weight downloads are used.
"""
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from ultralytics.nn.modules import Conv, Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from .attention import ContextualTransformer, SpatialGroupEnhance


class CoT2f(nn.Module):
    """Factor nested concatenations into one concat, preserving channel order.

    diagram_concat: [bypass, branch, CoT(CBS(branch))], one CoT block.
    residual_c2f: repeated residual transforms, YOLOv8s repeat counts.
    Fig.2 does not uniquely determine either interpretation; keep both explicit.
    """
    def __init__(self, c1, c2, n=1, variant="diagram_concat"):
        super().__init__()
        if variant not in {"diagram_concat", "residual_c2f"}:
            raise ValueError("Unknown CoT2f variant")
        self.variant = variant
        hidden = c2 // 2
        count = 1 if variant == "diagram_concat" else n
        self.cv1 = Conv(c1, 2 * hidden, 1)
        self.blocks = nn.ModuleList(nn.Sequential(Conv(hidden, hidden, 1),
                                  ContextualTransformer(hidden)) for _ in range(count))
        self.cv2 = Conv((2 + count) * hidden, c2, 1)

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, 1))
        for block in self.blocks:
            y = block(parts[-1])
            parts.append(parts[-1] + y if self.variant == "residual_c2f" else y)
        return self.cv2(torch.cat(parts, 1))


class SGEBottleneck(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.transform = nn.Sequential(Conv(channels, channels // 2, 1),
                                      Conv(channels // 2, channels, 3),
                                      SpatialGroupEnhance(groups))

    def forward(self, x):
        return x + self.transform(x)


class C2fSGE(nn.Module):
    def __init__(self, c1, c2, n=1, groups=8):
        super().__init__()
        hidden = c2 // 2
        self.cv1 = Conv(c1, hidden * 2, 1)
        self.blocks = nn.ModuleList(SGEBottleneck(hidden, groups) for _ in range(n))
        self.cv2 = Conv((n + 2) * hidden, c2, 1)

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, 1))
        for block in self.blocks:
            parts.append(block(parts[-1]))
        return self.cv2(torch.cat(parts, 1))


class SGEDetect(Detect):
    def __init__(self, nc=1, ch=(), groups=8):
        super().__init__(nc, ch)
        self.sge = nn.ModuleList(SpatialGroupEnhance(groups) for _ in ch)

    def forward(self, x):
        return super().forward([gate(feature) for gate, feature in zip(self.sge, x)])


def _replace(model, index, replacement):
    old = model.model[index]
    for attr in ("i", "f"):
        setattr(replacement, attr, getattr(old, attr))
    replacement.type = type(replacement).__name__
    replacement.np = sum(p.numel() for p in replacement.parameters())
    model.model[index] = replacement


class YOCSA(DetectionModel):
    def __init__(self, nc=1, variant="diagram_concat", groups=8, verbose=False, ablation="full"):
        if ablation not in {"baseline", "cot", "sge", "full"}:
            raise ValueError("Unknown ablation")
        super().__init__("yolov8s.yaml", nc=nc, verbose=verbose)
        self.reconstruction = {"nc": nc, "variant": variant, "groups": groups, "ablation": ablation}
        for idx in (2, 4, 6, 8, 12, 15, 18, 21):
            if idx < 10 and ablation not in {"cot", "full"}:
                continue
            if idx >= 10 and ablation not in {"sge", "full"}:
                continue
            old = self.model[idx]
            c1, c2, n = old.cv1.conv.in_channels, old.cv2.conv.out_channels, len(old.m)
            block = CoT2f(c1, c2, n, variant) if idx < 10 else C2fSGE(c1, c2, n, groups)
            _replace(self, idx, block)
        if ablation in {"sge", "full"}:
            old_head = self.model[-1]
            channels = tuple(branch[0].conv.in_channels for branch in old_head.cv2)
            head = SGEDetect(nc, channels, groups)
            head.stride = old_head.stride.clone()
            head.bias_init()
            _replace(self, len(self.model) - 1, head)
        self.args = get_cfg()
        self.names = {i: "shuttlecock" if nc == 1 else str(i) for i in range(nc)}

    def save_weights(self, path):
        """Save tensors and reconstruction settings; no serialized module objects."""
        torch.save({"format": "yocsat-v1", "config": deepcopy(self.reconstruction),
                    "state_dict": self.state_dict()}, Path(path))

    @classmethod
    def load_weights(cls, path, device="cpu"):
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload.get("format") != "yocsat-v1":
            raise ValueError("Not a reconstruction checkpoint")
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"], strict=True)
        return model.to(device)
