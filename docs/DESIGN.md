# Exp.44 FAR-Net — design, evidence and test plan

> **Historical document:** written on 2 Oct 2026, before any training. Results are in `../results/` and the top-level README.

**Date:** 2026-10-02  **Status:** code written and unit-tested on CPU with synthetic data (11 tests pass). **Not trained on COD data, not run on a GPU. No result exists yet.**

Labels: **FACT** (measured by us or checked in a paper), **AUTHOR CLAIM**, **OUR INTERPRETATION**, **HYPOTHESIS** (untested).
Numbers from other papers were read through a web-fetch summary of the arXiv HTML; check them against the tables before citing.

---

## 1. What Exp.42 told us

| # | Evidence | Label | Consequence for the design |
|---|---|---|---|
| 1 | From-scratch B0 (seed 2, EMA, epoch 200) is 0.844 / 0.843 / 0.861 Sm; the reported 0.867 / 0.857 / 0.875 is the epoch-64 checkpoint selected on CAMO-test MAE | FACT (one seed, preliminary) | The number to beat honestly is B0. No test-set selection in Exp.44 |
| 2 | Validation MAE rose from 0.0487 (epoch 64) to 0.0544 (epoch 174) | FACT | — |
| 3 | That rise is the model memorising pseudo-label noise | OUR INTERPRETATION | Short schedule, noise-robust loss and optimiser, frozen encoder |
| 4 | P4 EPR is 0.44–0.57: about half of the pixels wrong at the 14×14 stage are still wrong at the output | FACT | The bottleneck is coarse semantics, not fine detail |
| 5 | Oracle gate +0.035 / +0.023 / +0.026 Sm; learned gates (frozen, learned-strength, fixed-strength) gave ≤ +0.001 | FACT | No learned inter-stage gate in the new decoder |
| 6 | Reliability heads beat entropy at error detection (COD10K P4 AUROC 0.956 vs 0.913) but AP is only 0.3–0.5 | FACT | Detection did not become correction; use reliability on the *labels*, not on the decoder |
| 7 | Test-time detect-then-zoom: +0.010 Sm on COD10K, about 0 on CAMO and NC4K | FACT | Small objects benefit from zoom; move it into training |
| 8 | Train.py's LR schedule re-peaks at epochs 80 and 160; epoch 160 is 0.02–0.03 Sm below best | FACT | One warm-up and one cosine decay |

## 2. Where the field is (Oct 2026)

| Method | Supervision | Encoder / input | CAMO | COD10K | NC4K | Source |
|---|---|---|---|---|---|---|
| Exp.42 best (test-selected) | scribble + AMSP | PVTv2-B3 / 448 | 0.867 | 0.857 | 0.875 | ours |
| B0 honest (seed 2) | scribble + AMSP | PVTv2-B3 / 448 | 0.844 | 0.843 | 0.861 | ours, preliminary |
| SAM-COD (ECCV 2024) | scribble | PVTv2-B4 / 512 | 0.836 | 0.833 | 0.859 | D³ETOR Tab. I |
| D³ETOR (arXiv 2512.20260) | scribble | ViT-B (DeiT); SAM ViT-H + Qwen2.5-VL-7B for labels | 0.868 | 0.863 | 0.890 | its Tab. I |
| BoxSAM / MGNet (arXiv 2605.25385) | box | — | 0.859 | 0.857 | 0.877 | its Tab. 1 |
| ZoomNeXt (TPAMI 2024) | full | PVTv2-B3 / 384 | 0.885 | 0.895 | 0.900 | Exp.42 roadmap |
| CFRN-DINOv3 + CATS (arXiv 2604.16854) | full | DINOv3 / 768 | 0.911 | 0.903 | 0.914 | its table |
| SAM3-Adapter (arXiv 2511.19425) | full | frozen SAM3 encoder | 0.919 | 0.927 | — | its table |
| SALT-DINOv3 (arXiv 2607.02708) | full | frozen DINOv3 ViT-L/16 + LoRA r=8 / 672 | 0.927 | 0.932 | 0.943 | its Tab. 4 |

- **FACT:** fully supervised COD with a frozen DINOv3 ViT-L and about 3–6 M trainable parameters is reported 3–4 Sm points above the best PVTv2-B3 result.
- **AUTHOR CLAIM** (arXiv 2607.02708): isotropic ViTs keep improving from 336 to 672 px; hierarchical encoders (SAM2 Hiera) saturate by 512 px; a fully frozen backbone without LoRA is clearly worse.
- **AUTHOR CLAIM** (arXiv 2401.12535): a frozen self-supervised ViT with a light head is more robust to noisy pseudo-labels than a fully trained segmenter (WSSS on VOC).
- **Not found** in the searches run today: a scribble-supervised COD paper that uses a frozen DINOv2/DINOv3 encoder. "Not found" is not proof of absence.
- OUR INTERPRETATION: findings 3 and 4 above and these two claims point at the same change. The encoder is the largest available lever, and it is not a novelty.

## 3. Architecture

```
image ─┬─► frozen ViT-L/16 (DINOv3) + LoRA r=8 on every attention qkv
       │      taps at blocks 6/12/18/24 ─► LayerMix ─► SimplePyramid (s16, s8, s4)
       └─► DetailStem (image + high-frequency residual; s2, s4, s8)
                              └────────────► TopDownDecoder ─► logits at s16, s8, s4, s2 ─► final
```

| Module | File | What it does | Prior art | Novel? |
|---|---|---|---|---|
| FoundationEncoder + LoRA | `encoder.py`, `lora.py` | Frozen ViT, LoRA as a weight parametrisation, 4 taps | LoRA; SALT; SAM-Adapter | No |
| LayerMix, SimplePyramid | `modules.py` | Softmax-weighted mix of taps; ViTDet pyramid | DPT; ViTDet | No |
| DetailStem | `modules.py` | CNN side stem on image + high-frequency residual | ViT-Adapter; SAM-Adapter; SALT | No |
| TopDownDecoder | `modules.py` | Plain fusion, deep supervision, **no gate** (finding 5) | FPN / U-Net | No |
| **ALP** | `alp.py` | Scribbles diffused over a k-NN graph of frozen features (LoRA off): a second, SAM-independent label source | Zhou et al. 2003 label propagation; AFA / STEGO-style feature affinity | Application |
| **DSA loss** | `losses.py` | AMSP pixels are trusted where ALP agrees; where ALP confidently disagrees they are down-weighted and relabelled by a confident EMA teacher | Co-teaching family; ELN; CSL; SEE; ST-SAM; D³ETOR debate | **HYPOTHESIS, category C** — see §4 |
| **FAC loss** | `losses.py` | Pairwise coherence with a frozen-feature kernel instead of a colour kernel | LSC loss (SCWSSOD, AAAI 2021); CRNet context-affinity + semantic-significance | Incremental (B) |
| **Zoom distillation** | `zoom.py` | EMA teacher on an object-centred crop supervises the student's single global pass | ZoomNeXt (mixed scale, full supervision); region-to-image distillation for MLLMs (arXiv 2602.11858); our own T1 | **HYPOTHESIS, C** |
| Noise-robust optimisation | `losses.py`, `optim.py` | GCE (q = 0.5) + sharpness-aware step | GCE (NeurIPS 2018); SAM (ICLR 2021); Baek et al. (ICLR 2024); Noisy-PL COD (ECCV 2024) | No |
| Weak-label checkpoint score | `select.py` | Held-out training scribbles + pseudo-mask IoU; no GT, no test image | Unsupervised model selection in UDA | Protocol, not method |

Trainable parameters: 4.05 M of 307 M with ViT-L (LoRA 0.79 M); 3.29 M of 89 M with ViT-B. **FACT** (counted).

Training defaults (my choices unless marked): 672 px, 30 epochs, batch 8, AdamW, decoder LR 5e-4 (SALT), LoRA LR 2e-4, weight decay 1e-4 (SALT), 1 warm-up epoch, single cosine, EMA 0.999, bf16 autocast, GroupNorm, gradient clip 1.0, teacher terms from epoch 3.

## 4. What could be claimed, and what cannot

**Cannot claim**
- The encoder swap as a contribution.
- "First reliability-aware WSCOD" (CamoTeacher, SEE, ST-SAM, D³ETOR, PD-RPNet all weight or select labels).
- FAC as new: it is the LSC / CRNet loss with a different kernel.
- Any state-of-the-art statement before D³ETOR's 0.868 / 0.863 / 0.890 is beaten with a fixed-epoch checkpoint.

**Hypotheses worth a paper only if the tests in §5 pass**
- **H-A (label arbitration).** Disagreement between a SAM-family mask (AMSP) and a DINO-family propagation (ALP) localises AMSP errors without GT, because the two sources fail differently. This fits the Step 2 audit's open item (H2, category C): no WSCOD paper found evaluates a trust signal against GT at pixel level.
- **H-B (camouflage and colour).** A colour-kernel coherence loss is weaker than a feature-kernel one on camouflage, because colour similarity is what camouflage defeats. Tested by the `--fac_kernel rgb` ablation.
- **H-C (amortised zoom).** Zoom distillation recovers the +0.010 COD10K gain of test-time zoom in a single pass.

**Reviewer risks to answer in advance**
- "The gain is the backbone." Answer with B1 (same encoder, plain loss) and a ViT-B run; D³ETOR's segmenter is ViT-B.
- Benchmark contamination: DINOv3's web-scale pretraining data may contain test images, as with SAM. Not checkable; state it.
- AMSP is still undefined in our own documents; the method section must define it.

## 5. Test plan and go/no-go rules

Thresholds are **my proposals**, not literature values. Primary result is always the fixed last-epoch EMA checkpoint.

| Step | Run | Cost | Rule |
|---|---|---|---|
| A1 | `tools/precompute_alp.py` with the audit | Inference on 4,040 images | DSA goes ahead only if the AMSP error rate where ALP confidently disagrees is ≥ 3× the rate where they agree, **and** ≥ 20 % of AMSP errors are flagged. Tune k, τ, α on the held-out-scribble accuracy, never on GT |
| A2 | `--max_steps 50` | Minutes | Gives the real epoch time and memory. Unknown until run |
| B1 | Encoder + plain BCE/IoU on AMSP + scribble | 1 GPU | Must beat honest B0 by ≥ 0.020 Sm on 2 of 3 sets; otherwise the encoder premise fails and the plan stops |
| B2 | + GCE + sharpness-aware | 1 GPU | Each added piece is kept only if it adds ≥ 0.003 Sm on 2 of 3 sets, paired bootstrap CI excluding 0 |
| B3 | + ALP / DSA | 1 GPU | Same rule. Compare with oracle X1b (ignore pixels where AMSP ≠ GT) to state recovered fraction |
| B4 | + FAC (feature kernel) and B4-rgb | 2 GPUs | H-B holds only if feature kernel > rgb kernel with CI excluding 0 |
| B5 | + zoom distillation | 1 GPU | H-C: gain concentrated on COD10K |
| B1-ViT-B | B1 with ViT-B/16 | 1 GPU | Fair-backbone reference |
| Seeds | 3 seeds of B1 and of the best variant | 6 GPU-runs | Seed spread reported; claims only on differences larger than it |

Also log, per epoch, the weak-label score next to test Sm for the saved checkpoints, and report their rank correlation. That is the evidence for or against label-free checkpoint selection.

## 6. Known limits of the code

- Tested on CPU with a randomly initialised ViT-S and synthetic rectangles. Real DINOv3 weights were not loaded here.
- Randomly initialised DINOv3/DINOv2 ViTs have LayerScale 1e-5, which hides LoRA; the tests set it to 1. Pretrained weights are not affected.
- The scribble encoding (1 = foreground, 2 = background) is an assumption about S-COD; `train.py` stops if it does not match.
- ALP is patch-resolution (16 px at the working size), so it is a semantic second opinion, not a boundary label.
- No detect-then-zoom at inference in `predict.py`; the existing T1 pipeline can be applied to the PNGs.

## Sources

- SALT / frozen-backbone resolution study: <https://arxiv.org/html/2607.02708>
- SAM3-Adapter: <https://arxiv.org/abs/2511.19425>
- CATS / CFRN-DINOv3: <https://arxiv.org/html/2604.16854>
- Self-supervised ViTs under imperfect labels: <https://arxiv.org/html/2401.12535v1>
- D³ETOR: <https://arxiv.org/html/2512.20260v2>
- BoxSAM / MGNet: <https://arxiv.org/html/2605.25385>
- MiNet (ACM MM 2024): <https://openreview.net/pdf?id=TInX4ZyNZB>
- CRNet / S-COD: <https://arxiv.org/abs/2207.14083>
- Tree Energy Loss: <https://arxiv.org/abs/2203.10739>
- Why is SAM Robust to Label Noise?: <https://arxiv.org/abs/2405.03676>
- Region-to-image distillation: <https://arxiv.org/abs/2602.11858>
- DINOv3 weights in timm: <https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m>