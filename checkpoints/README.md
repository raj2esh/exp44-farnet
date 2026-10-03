# Best checkpoints (30-epoch runs)

Each `ema_best.pth` is the EMA model at the epoch with the lowest **CAMO-test MAE**, the lab rule shared with Exp.42/AMSP. It is the same file as `ema_camobest.pth` on the cluster (md5 identical).

## What is in each file
- **Saved:** only the trainable weights: LoRA + LayerMix + pyramid + DetailStem + decoder, 4,048,184 parameters.
- **Not saved:** the frozen DINOv3 ViT-L/16 weights. `timm` downloads these (`vit_large_patch16_dinov3.lvd1689m`).
- **Keys:** `{"model": state_dict, "epoch": int, "camo_mae": float, "args": dict}`. `args.json` holds the full training arguments.

| Run | Best epoch | CAMO MAE | Sα CAMO / COD10K / NC4K (this checkpoint) | md5 |
|---|---|---|---|---|
| B1_plain | 4 | 0.0347 | .9102 / .8946 / .9102 | 779f68aeb74f372d3e176ddb8ea3e9e5 |
| B2_robust | 14 | 0.0305 | .9106 / .8972 / .9103 | 44cefaedc07188ce7367e4f2dcc36c5c |
| B3_dsa | 30 | 0.0272 | .9115 / .9029 / .9138 | 8f4fbbab0c141ce4fa8186c5a1b99517 |
| B4_fac | 30 | 0.0275 | .9109 / .9033 / .9138 | 67cbdd6315aeddc41ad989ee4314264f |
| B4_rgb | 30 | 0.0275 | .9108 / .9033 / .9137 | 1c5c84705aae40ff2d656748c12c5b5b |
| **B5_full** | 30 | **0.0267** | **.9145 / .9071 / .9159** | faf56f3e63ef8676c427cc54ff72061a |

**Selection-bias note:**
- B3, B4_fac, B4_rgb and B5_full: the best epoch is 30. The best checkpoint is identical to the fixed last-epoch checkpoint, so it carries no selection bias.
- B1 and B2: the best epoch was chosen on the CAMO test set. Their CAMO numbers are therefore optimistic. The fixed-epoch-30 numbers are in `../results/TABLES.md`.

## Usage
```python
import torch
from exp44 import FARNet          # run from code/
ck = torch.load("checkpoints/B5_full/ema_best.pth", map_location="cpu", weights_only=False)
a = ck["args"]
model = FARNet(a["encoder"], True, lora_r=a["lora_r"], lora_alpha=a["lora_alpha"])
model.load_trainable_state_dict(ck["model"]); model.eval()
# input: 672x672, normalised with model.encoder.mean/std; prob = model.predict(x)
```
or: `python code/predict.py --ckpt checkpoints/B5_full/ema_best.pth --img_dir <Imgs> --out preds/`
