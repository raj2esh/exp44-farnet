# Exp.44 FAR-Net — scribble-supervised camouflaged object detection

FAR-Net (Exp.44) is a weakly supervised COD model. Training uses only **S-COD scribbles**; dense targets come from two automatic pseudo-label sources. GT masks are never read during training.

## Architecture

**Encoder:** frozen DINOv3 ViT-L/16 (`timm vit_large_patch16_dinov3.lvd1689m`).
- LoRA (r = 8) on every attention `qkv`.
- Four taps, at blocks 6, 12, 18 and 24.

**Decoder:** LayerMix, then a ViTDet-style simple pyramid (s16 / s8 / s4), then a plain top-down decoder.
- A CNN DetailStem adds features at s2, s4 and s8.
- Deep supervision on four heads.
- Trainable parameters: 4.05 M of 307 M.

## Supervision
- **Clean labels:** partial BCE on scribble pixels.
- **AMSP pseudo-masks:** SAM ViT-H prompted by scribble points; produced offline in Exp.42 and not included here.
- **ALP maps:** scribbles propagated over a k-NN graph of frozen DINOv3 features (`tools/precompute_alp.py`).

## Loss
- **DSA (dual-source arbitrated) loss:**
  - GCE (q = 0.5) plus weighted IoU on the AMSP mask.
  - Per-pixel weight `w = 1 − |2a − 1|` wherever AMSP and ALP disagree.
  - Confident EMA-teacher relabelling of the pixels ALP flags.
- **Optional terms:** FAC coherence loss, zoom distillation.
- **Optimisation:** sharpness-aware step, one warm-up epoch plus a single cosine decay, 30 epochs, EMA 0.999.

## Results (fixed epoch-30 EMA checkpoint, base inference, seed 0)

| Run | Adds | CAMO Sα | COD10K Sα | NC4K Sα |
|---|---|---|---|---|
| B0 honest (Exp.42 recipe, PVTv2-B3, 3 seeds) | baseline | .8436 | .8436 | .8610 |
| Exp.42 best (checkpoint selected on CAMO-test) | reference | .8672 | .8570 | .8748 |
| B1_plain | DINOv3 + LoRA, plain loss | .8998 | .8944 | .9042 |
| B2_robust | + GCE + sharpness-aware | .9076 | .8978 | .9090 |
| B3_dsa | + ALP / DSA + teacher | .9115 | .9029 | .9138 |
| B4_fac | + FAC (feature kernel) | .9109 | .9033 | .9138 |
| B4_rgb | B4 with an RGB kernel | .9108 | .9033 | .9137 |
| **B5_full** | + zoom distillation | **.9145** | **.9071** | **.9159** |

**Rung-to-rung contrasts** (paired bootstrap, 10k resamples):

| Step | Contrast | Change in Sα (CAMO / COD10K / NC4K) | Significant? |
|---|---|---|---|
| Encoder | B1 − B0 | +.056 / +.051 / +.043 | yes |
| Noise-robust training | B2 − B1 | +.008 / +.003 / +.005 | yes |
| Arbitration (DSA) | B3 − B2 | +.004 / +.005 / +.005 | yes |
| FAC | B4 − B3 | ≈ 0 | no gain |
| Zoom distillation | B5 − B4 | +.004 / +.004 / +.002 | yes |
| Kernel hypothesis (H-B) | B4_fac − B4_rgb | ≈ 0 | not supported |

Full tables are in `results/TABLES.md` and `results/REPORT_B4_B5_B4rgb.md`. Per-image scores are in `results/per_image_*.csv`, and per-epoch logs in `results/<run>.log`.

**Caveats:**
- These results come from a single seed.
- The comparison with published methods is not backbone-matched.
- CAMO-test MAE was monitored every epoch. It produced the `*_camobest` checkpoints, which are reported separately as selection-biased, and it drove the decision to extend runs to 100 epochs.

Runs in progress (as of 3 Oct 2026):
- 100-epoch versions of B3, B4 and B5.
- Queued: the ViT-B control (`B1_vitb`) and the seed runs.

## Layout
```
code/
  exp44/            model, encoder + LoRA, decoder modules, losses, ALP, zoom, optimiser/EMA/SAM, weak-label selection
  train.py          training (patched: --camo_val_root -> per-epoch CAMO MAE + ema_camobest.pth; log.jsonl)
  train.py.orig     the design version before those additive patches
  predict.py, tools/precompute_alp.py, tests/test_exp44.py (11 CPU tests)
  rj/               cluster tooling: run_one.sh, eval_exp44.py, reports, orchestrator (orch44.py), figure scripts
results/            tables, reports, per-image CSVs, stdout logs, ALP audit (A1), orchestrator decisions
docs/DESIGN.md      design, evidence and pre-registered go/no-go rules (written before training)
docs/presentation/  progress-review deck (pptx/pdf), outline + speaker notes, guide Q&A, references
docs/figures/       result plots
checkpoints/        best (CAMO-MAE) EMA checkpoint of each finished 30-epoch run (16 MB each, trainable weights only)
```

## Running
See `code/README.md` for the full run order. Quick start:
```bash
python code/tests/test_exp44.py
python code/tools/precompute_alp.py --img_dir $D/Imgs --scribble_dir $D/Scribble --out $D/ALP
python code/train.py --img_dir $D/Imgs --scribble_dir $D/Scribble --pseudo_dir $D/AMSP_Mask --alp_dir $D/ALP --out runs/B5_full --seed 0
```
The scripts in `code/rj/` contain absolute cluster paths (`/scratch/t25089/RJ/...`); adjust these before running them elsewhere.

## Not included
- Checkpoints other than the best ones in `checkpoints/` (per-5-epoch, last, weak-best, and the 100-epoch runs still in progress).
- Datasets (CAMO, COD10K, NC4K, S-COD scribbles).
- AMSP pseudo-masks and ALP maps.
- F-curve `.npz` files (235 MB).
