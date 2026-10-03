"""Optimiser groups, schedule, EMA and sharpness-aware minimisation."""
import math
from contextlib import contextmanager

import torch


def build_optimizer(model, lr=5e-4, lr_lora=2e-4, weight_decay=1e-4):
    """AdamW with three groups: decoder weights (decay), norms/biases (no decay), LoRA (no decay)."""
    lora = list(model.encoder.lora_parameters())
    lora_ids = {id(p) for p in lora}
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in lora_ids:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    groups = [{"params": decay, "lr": lr, "weight_decay": weight_decay},
              {"params": no_decay, "lr": lr, "weight_decay": 0.0}]
    if lora:
        groups.append({"params": lora, "lr": lr_lora, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999))


def warmup_cosine(optimizer, warmup_steps, total_steps, min_ratio=0.01):
    """Linear warm-up then ONE cosine decay (no restarts).

    Exp.42's Train.py schedule re-peaked at epochs 80 and 160, and the epoch-160
    checkpoint was 0.02-0.03 Sm below the best one; a single decay avoids that.
    """
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


class EMA:
    """EMA of the trainable parameters only (the frozen backbone is shared, not copied)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.step = 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach(), 1 - d)

    @contextmanager
    def swap(self, model):
        """Temporarily load the EMA weights into ``model`` (teacher forward / evaluation)."""
        params = {n: p for n, p in model.named_parameters() if n in self.shadow}
        backup = {n: p.detach().clone() for n, p in params.items()}
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(self.shadow[n])
        try:
            yield model
        finally:
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(backup[n])

    def state_dict(self):
        return {"decay": self.decay, "step": self.step, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay, self.step = sd["decay"], sd["step"]
        for n, v in sd["shadow"].items():
            self.shadow[n].copy_(v)


class SharpnessAware:
    """Sharpness-Aware Minimisation (Foret et al., ICLR 2021) as a two-call helper.

    Named SharpnessAware to avoid confusion with Segment Anything. Motivation here
    is label noise: SAM-the-optimiser is reported to resist fitting noisy labels
    (Baek, Kolter & Raghunathan, ICLR 2024), and Exp.42's validation MAE rose
    after epoch 64, consistent with memorising pseudo-label noise.

    Usage per step:
        loss.backward(); sa.perturb(); optimizer.zero_grad()
        loss2 = closure(); loss2.backward(); sa.restore(); optimizer.step()
    Costs one extra forward/backward.
    """

    def __init__(self, params, rho=0.05):
        self.params = [p for p in params if p.requires_grad]
        self.rho = rho
        self._e = []

    @torch.no_grad()
    def perturb(self):
        grads = [p.grad for p in self.params if p.grad is not None]
        if not grads:
            self._e = []
            return
        norm = torch.sqrt(sum(g.float().pow(2).sum() for g in grads)).clamp_min(1e-12)
        self._e = []
        for p in self.params:
            if p.grad is None:
                continue
            e = (self.rho / norm) * p.grad
            p.add_(e)
            self._e.append((p, e))

    @torch.no_grad()
    def restore(self):
        for p, e in self._e:
            p.sub_(e)
        self._e = []
