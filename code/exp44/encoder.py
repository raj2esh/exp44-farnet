"""Frozen foundation ViT encoder with LoRA and multi-layer taps."""
import timm
import torch
import torch.nn as nn

from .lora import inject_lora, lora_disabled


class FoundationEncoder(nn.Module):
    """Frozen isotropic ViT (DINOv3 / DINOv2 through timm) + LoRA.

    forward(x) -> list of 4 feature maps (B, C, H/p, W/p), shallow to deep.
    All backbone weights are frozen; only LoRA A/B matrices are trainable.
    """

    def __init__(self, name="vit_large_patch16_dinov3.lvd1689m", pretrained=True,
                 taps=None, lora_r=8, lora_alpha=16.0, lora_pattern=r"attn\.qkv$",
                 grad_checkpointing=False):
        super().__init__()
        try:
            self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0,
                                         dynamic_img_size=True)
        except TypeError:
            self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0)
        for p in self.vit.parameters():
            p.requires_grad_(False)
        depth = len(self.vit.blocks)
        self.taps = list(taps) if taps is not None else [
            depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        self.embed_dim = self.vit.embed_dim
        ps = self.vit.patch_embed.patch_size
        self.patch = ps[0] if isinstance(ps, (tuple, list)) else ps
        cfg = getattr(self.vit, "pretrained_cfg", {}) or {}
        self.mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
        self.std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))
        self.loras = inject_lora(self.vit, lora_r, lora_alpha, lora_pattern) if lora_r > 0 else []
        if grad_checkpointing and hasattr(self.vit, "set_grad_checkpointing"):
            self.vit.set_grad_checkpointing(True)
        self.vit.eval()

    def train(self, mode=True):
        # The backbone always stays in eval mode (no drop-path / dropout).
        super().train(mode)
        self.vit.eval()
        return self

    def lora_parameters(self):
        for p in self.loras:
            yield p.A
            yield p.B

    def _features(self, x):
        H, W = x.shape[-2:]
        if H % self.patch or W % self.patch:
            raise ValueError(f"input {H}x{W} must be a multiple of patch size {self.patch}")
        return self.vit.forward_intermediates(
            x, indices=self.taps, intermediates_only=True, output_fmt="NCHW", norm=True)

    def forward(self, x, use_lora=True):
        if use_lora or not self.loras:
            return self._features(x)
        with lora_disabled(self.loras):
            return self._features(x)

    @torch.no_grad()
    def frozen_features(self, x):
        """Pretrained features with LoRA switched off (used as an independent label source)."""
        return self.forward(x, use_lora=False)
