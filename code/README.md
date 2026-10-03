# Exp.44 FAR-Net

Scribble-supervised camouflaged object detection with a frozen foundation ViT.
Self-contained: it does not import or modify the Exp.42 code.

**Status: code is tested on CPU with synthetic data only (11 tests pass). It has not been
trained on COD data or run on a GPU. Nothing here is a result yet.**

## Layout

| File | What it is |
|---|---|
| `exp44/encoder.py`, `lora.py` | Frozen DINOv3 / DINOv2 ViT through timm, LoRA (r = 8) on every attention `qkv`, four layer taps |
| `exp44/modules.py`, `model.py` | Detail stem, layer mix, simple pyramid, top-down decoder, `FARNet` |
| `exp44/alp.py` | Affinity Label Propagation: scribbles diffused over frozen-feature k-NN graph |
| `exp44/losses.py` | Partial BCE, GCE, Dual-Source Arbitrated loss, feature-affinity coherence, UAL, `FARLoss` |
| `exp44/zoom.py` | Zoom distillation (EMA teacher on an object crop -> student global view) |
| `exp44/optim.py` | AdamW groups, warm-up + single cosine, EMA of trainable weights, sharpness-aware step |
| `exp44/select.py` | Checkpoint score from held-out training scribbles and pseudo-masks (no GT, no test set) |
| `tools/precompute_alp.py` | Writes ALP maps and the go/no-go audit |
| `train.py`, `predict.py` | Training and PNG prediction |
| `tests/test_exp44.py` | `python tests/test_exp44.py` |

## Requirements

`pip install torch torchvision timm pillow numpy` (optional: `pysodmetrics`).
The default encoder `vit_large_patch16_dinov3.lvd1689m` is downloaded by timm from Hugging Face;
check its licence and whether the repo needs access approval. Fallback with an Apache-2.0 licence:
`--encoder vit_large_patch14_reg4_dinov2.lvd142m --size 672` (672 = 48 x 14).

## Run order

```bash
# 0. tests (CPU, ~1 min)
python tests/test_exp44.py

# 1. ALP maps + audit. GT is read ONLY for the diagnostic block of the summary.
python tools/precompute_alp.py --img_dir $D/Imgs --scribble_dir $D/Scribble --out $D/ALP \
    --pseudo_dir $D/AMSP --gt_dir $D/GT

# 2. timing check before any long run
python train.py --img_dir $D/Imgs --scribble_dir $D/Scribble --pseudo_dir $D/AMSP --alp_dir $D/ALP \
    --out runs/timing --max_steps 50

# 3. ablation ladder (one GPU each, seed 0)
C="--img_dir $D/Imgs --scribble_dir $D/Scribble --pseudo_dir $D/AMSP --seed 0"
python train.py $C --out runs/B1_plain   --no_alp --q 0 --rho 0 --w_fac 0 --w_zoom 0
python train.py $C --out runs/B2_robust  --no_alp           --w_fac 0 --w_zoom 0
python train.py $C --out runs/B3_dsa     --alp_dir $D/ALP   --w_fac 0 --w_zoom 0
python train.py $C --out runs/B4_fac     --alp_dir $D/ALP             --w_zoom 0
python train.py $C --out runs/B5_full    --alp_dir $D/ALP
python train.py $C --out runs/B4_rgb     --alp_dir $D/ALP --fac_kernel rgb --w_zoom 0
python train.py $C --out runs/B1_vitb    --no_alp --q 0 --rho 0 --w_fac 0 --w_zoom 0 \
    --encoder vit_base_patch16_dinov3.lvd1689m

# 4. predictions from the fixed last-epoch EMA checkpoint (primary result)
python predict.py --ckpt runs/B5_full/ema_last.pth --img_dir $T/CAMO/Imgs --out preds/B5/CAMO
```

Evaluate the PNGs with the evaluation code already verified on Exp.42
(it must first reproduce CAMO 0.8672 / COD10K 0.8570 / NC4K 0.8748 on Exp.42's own PNGs).

## Things to check on your data before trusting a run

- Scribble encoding. Defaults are foreground = 1, background = 2. `train.py` stops if those
  values are not found in the first files; set `--scribble_fg / --scribble_bg`.
- All masks must be named `<image stem>.png`.
- `--size` must be a multiple of the patch size (16 for DINOv3, 14 for DINOv2).
- 10 % of the training images are held out for weak-label checkpoint scoring, so training uses
  about 3,636 of the 4,040 images. Use `--holdout_pct 0` to train on all of them.
- `--rho 0.05` (sharpness-aware) doubles the cost of each step. `--grad_ckpt` trades time for memory.
