# Exp.44 FAR-Net on the cluster (GPU 7)

**Source:** `/home/raj/Desktop/RJ/Research/Exp42_AMSP/Research/exp44_farnet/exp44`, copied to
`/scratch/t25089/RJ/exp44_farnet/code`. All 11 unit tests pass on the cluster.

**Environment:**
- `/scratch/t25089/RJ/env` plus timm 1.0.30 and pysodmetrics 1.6.2 (installed `--no-deps`; OpenCV kept at 5.0.0.93).
- Encoder `vit_large_patch16_dinov3.lvd1689m`, downloaded via timm (not gated). Hugging Face cache:
  `/scratch/t25089/RJ/hf_cache`.

**Data:** `/scratch/t25089/RJ/data/TrainDataset`
- Imgs; Scribble (0 = unlabelled / 1 = fg / 2 = bg, checked); AMSP_Mask; GT (A1 diagnostic only).
- 4038 images (the design text says 4040). With the 10 % hold-out: 3638 train / 400 held out.

**Change to the design code (the user's standing rule):**
- `train.py` gains `--camo_val_root`: per-epoch EMA CAMO-test MAE (Train.py `val()` style) and `ema_camobest.pth`.
- Additive only; the original is kept as `train.py.orig`.
- The design's primary result remains `ema_last.pth`; `ema_weakbest.pth` is unchanged. All three checkpoints are
  evaluated and labelled.

**Eval:** `rj/eval_exp44.py`, using the verified WSCOD metric code (`b0_common.metric_job`: T1 Sm / wFm / MAE / Em + F
curve), base inference. Checkpoints are loaded with `weights_only=False` (our own files; torch 2.11 defaults to True).

**Plan (design §5)** on GPU 7, tmux `exp44`, `rj/run_gpu7.sh`:
1. A1: ALP precompute + audit.
2. A2: 50-step timing.
3. B1: plain loss, 30 epochs.
4. Eval, then the report.

**B1 rule:** beat the honest B0 seed-mean by ≥ 0.020 Sm (CI > 0) on ≥ 2 of 3 sets; otherwise the plan stops.
Launched Fri  2 Oct 14:28:07 UTC 2026
- 2026-10-02 16:05 UTC: train.py log.csv bug found: header comes from epoch 1 only, so when teacher/zoom terms switch on
  (epoch 3) later rows are column-shifted (B3 epoch 4 showed camo_mae 0.763 in the CSV; true value 0.0309 per stdout).
  Training, checkpoints and evaluation are unaffected. Patch: each epoch also appended to runs/RUN/log.jsonl (rj/exp44_patch_jsonl.py);
  applies to runs started after 16:05 (B1/B2/B3 already running use stdout results/RUN.log as the reliable per-epoch record).
