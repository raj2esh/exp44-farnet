"""LoRA as a weight parametrization.

Implemented with torch.nn.utils.parametrize so that it also works for attention
blocks that read ``linear.weight`` directly (timm's EvaAttention, used by the
DINOv3 ViTs, calls F.linear(x, self.qkv.weight, bias) when q/v biases exist, so
wrapping the module's forward would silently do nothing).

W = W0 + (alpha / r) * B @ A, with B = 0 at init, so the adapted model starts
exactly equal to the pretrained one (Hu et al., LoRA, ICLR 2022).
"""
import math
import re
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRAParam(nn.Module):
    def __init__(self, out_features, in_features, r=8, alpha=16.0):
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.enabled = True

    def forward(self, W):
        if not self.enabled:
            return W
        return W + self.scale * (self.B @ self.A).to(W.dtype)


def inject_lora(model, r=8, alpha=16.0, pattern=r"attn\.qkv$"):
    """Add LoRA to every nn.Linear whose module name matches ``pattern``.

    Returns the list of LoRAParam modules (their A/B are the trainable params).
    """
    rx = re.compile(pattern)
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and rx.search(n)]
    if not targets:
        raise RuntimeError(f"inject_lora: no nn.Linear matched pattern {pattern!r}")
    loras = []
    for _, lin in targets:
        p = LoRAParam(lin.out_features, lin.in_features, r=r, alpha=alpha)
        p.to(lin.weight.device)
        parametrize.register_parametrization(lin, "weight", p)
        lin.parametrizations.weight.original.requires_grad_(False)
        loras.append(p)
    return loras


@contextmanager
def lora_disabled(loras):
    """Temporarily run the pretrained (un-adapted) weights."""
    prev = [p.enabled for p in loras]
    for p in loras:
        p.enabled = False
    try:
        yield
    finally:
        for p, e in zip(loras, prev):
            p.enabled = e
