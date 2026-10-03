"""FAR-Net model."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import FoundationEncoder
from .modules import DetailStem, LayerMix, SimplePyramid, TopDownDecoder


class FARNet(nn.Module):
    """Frozen foundation ViT (+LoRA) -> layer mix -> simple pyramid -> top-down decoder.

    forward(x) returns a dict:
      logits : list of 4 logit maps at strides p, p/2, p/4, 2 (coarse to fine)
      final  : logits upsampled to the input size (use this for inference)
      feat   : L2-normalised, detached deepest ViT feature map (for affinity losses)
    """

    def __init__(self, encoder="vit_large_patch16_dinov3.lvd1689m", pretrained=True,
                 mix_dim=256, dec_dim=96, lora_r=8, lora_alpha=16.0,
                 grad_checkpointing=False, taps=None):
        super().__init__()
        self.encoder = FoundationEncoder(encoder, pretrained, taps, lora_r, lora_alpha,
                                         grad_checkpointing=grad_checkpointing)
        self.mix = LayerMix(self.encoder.embed_dim, mix_dim, len(self.encoder.taps))
        self.pyramid = SimplePyramid(mix_dim, dec_dim)
        self.stem = DetailStem()
        self.decoder = TopDownDecoder(dec_dim, self.stem.channels)
        self.patch = self.encoder.patch

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x):
        feats = self.encoder(x)
        p16, p8, p4 = self.pyramid(self.mix(feats))
        logits = self.decoder(p16, p8, p4, self.stem(x))
        final = F.interpolate(logits[-1], size=x.shape[-2:], mode="bilinear", align_corners=False)
        feat = F.normalize(feats[-1].detach().float(), dim=1)
        return {"logits": logits, "final": final, "feat": feat}

    @torch.no_grad()
    def predict(self, x, flip=False):
        """Probability map at the input size. Optional horizontal-flip averaging."""
        p = torch.sigmoid(self.forward(x)["final"].float())
        if flip:
            p = 0.5 * (p + torch.sigmoid(self.forward(x.flip(-1))["final"].float()).flip(-1))
        return p

    def trainable_state_dict(self):
        """Only LoRA + decoder weights (a few MB), not the frozen backbone."""
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}

    def load_trainable_state_dict(self, sd):
        missing = [k for k in sd if k not in self.state_dict()]
        if missing:
            raise KeyError(f"unexpected keys in checkpoint: {missing[:5]}")
        self.load_state_dict(sd, strict=False)


def build_model(**kw):
    return FARNet(**kw)
