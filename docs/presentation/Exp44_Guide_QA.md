# Exp.44 — Guide Q&A (30 difficult questions)

Answers use only evidence from the code, run arguments, logs and result tables (as of 3 Oct 2026). "Not verified" / "evidence insufficient" is stated where applicable.

**Q1. Why is Exp.44 weakly supervised?**

The only human label read during training is the S-COD scribble (1.56% of pixels on average). Dense targets come from two automatic sources: AMSP masks (SAM ViT-H prompted by scribble points, made offline in Exp.42) and ALP maps (scribbles propagated over frozen DINOv3 features). Verified from train.py/data.py and a file-descriptor audit of the running processes, which showed no GT files open.

**Q2. What exactly is the weak annotation?**

S-COD scribbles from CRNet (AAAI 2023): one PNG per training image, 1 = foreground, 2 = background, 0 = unlabelled. train.py checks these values at start-up (it found [0, 1, 2]). Foreground covers 0.90% of pixels on average, background 0.66%.

**Q3. Where does GT enter?**

In four places, none of them training. (1) Final test metrics. (2) Per-epoch CAMO-test MAE monitoring, which writes ema_camobest and drove the 100-epoch extension decision. (3) Diagnostic numbers of the ALP audit (A1), computed after the ALP maps were saved. (4) Illustration panels in this deck. It is not used in the loader, the losses, either pseudo-label generator, or weak validation.

**Q4. Is GT used during pseudo-label generation?**

No. The AMSP generator has no GT path (checked by grep; md5 5b8da60b…). precompute_alp.py writes each ALP map before the optional GT diagnostic block opens GT. The separate FCL-box side experiment did use GT-derived boxes, and that is exactly why it is not part of Exp.44.

**Q5. Is GT used during training?**

No. FARLoss has no GT argument and WSCODTrain does not load GT. The 400 held-out training images are scored with scribbles plus AMSP only (select.py).

**Q6. Is GT used for checkpoint selection?**

Not for the reported numbers: they come from the fixed epoch-30 EMA checkpoint (ema_last). A CAMO-test-selected checkpoint (ema_camobest) is saved under the lab rule and reported separately as biased. For B3, B4, B4_rgb and B5 it is the same epoch-30 checkpoint.

**Q7. Is the test set used during training?**

Test images are never used for gradient updates. The CAMO test set is evaluated every epoch for monitoring only. One test-informed decision exists: which runs were extended to 100 epochs.

**Q8. How are pseudo-labels generated?**

AMSP: sample 8 foreground and 8 background scribble points, run SAM ViT-H, analyse holes, islands, thin parts and boundary uncertainty, add corrective points, run SAM again, and fuse (0.4/0.6). ALP: a k-NN graph (k = 32) on frozen DINOv3 last-tap features at 896 px, then 50 iterations of F ← 0.95·S·F + 0.05·Y from class-balanced scribble seeds.

**Q9. Why are pseudo-labels noisy?**

SAM is not trained for camouflage. It often segments salient background structure (e.g., an anemone instead of a fish) or misses thin parts. Some scribbles also lack a class. AMSP reaches mIoU 0.76 against GT with a 2.4% pixel error rate, and its errors are concentrated in a minority of images.

**Q10. How does Exp.44 handle noisy labels?**

Four mechanisms, ablated in steps: (1) a bounded GCE loss (q = 0.5) and a sharpness-aware optimiser (B2: +0.003 to +0.008 Sα); (2) per-pixel trust from AMSP–ALP agreement (B3); (3) confident EMA-teacher relabelling where ALP disagrees (B3; B3 total +0.004 to +0.005); (4) a short 30-epoch schedule with a frozen backbone, so little capacity can memorise noise.

**Q11. Why was each module introduced?**

Encoder: Phase 0 showed coarse semantic errors dominate. LoRA: a fully frozen encoder adapts poorly. LayerMix/pyramid/stem: a ViT gives one stride-16 map. Plain decoder: learned gates failed. ALP/DSA: SAM errors are invisible to SAM itself. FAC: colour cues fail under camouflage. Zoom: test-time zoom helped small objects. Each motivation is written in the design doc dated 2 Oct, before training.

**Q12. What happens if each module is removed?**

Measured: encoder +0.043 to +0.056 Sα (B1 vs B0); GCE+SAM-opt +0.003 to +0.008; ALP/DSA +0.004 to +0.005; FAC ≈ 0; zoom +0.002 to +0.004. Not measured (no ablation run): LoRA, LayerMix, the stem, deep supervision, and GCE separately from SAM-opt or weighting separately from teacher. For those the evidence is insufficient.

**Q13. Why this backbone?**

Fully supervised COD reports a large gain from a frozen DINOv3 ViT-L with LoRA at 672 px (SALT, author claim). Self-supervised features are reported to be robust to noisy labels. Our B1 confirms a +0.043 to +0.056 Sα gain over honest B0. Whether DINOv3 specifically matters, rather than model size, is being tested with B1_vitb.

**Q14. Why this loss?**

Partial BCE anchors training to the clean scribbles. GCE bounds the pull of wrong labels. The weighted IoU adds region-level overlap. Arbitration weights and the teacher term use the second source. Deep supervision stabilises the coarse heads. Zoom distillation transfers high-resolution teacher views. The UAL term is disabled (weight 0).

**Q15. Why confidence weighting?**

The audit shows AMSP is wrong at 10.4% of pixels where ALP confidently disagrees, versus 0.74% where the two agree (14.1×). Down-weighting the flagged 14.7% of pixels removes 64% of AMSP errors from full-weight supervision. Weighting by |2a−1| means an uncertain ALP barely changes the weight.

**Q16. Why boundary information?**

Exp.44 has no explicit boundary loss. Boundary detail comes from the DetailStem (high-frequency residual) and the fine decoder heads. FAC was the coherence term and gave no gain. Boundary-aware trust estimation is listed as future work.

**Q17. Why consistency learning?**

Exp.44's consistency is teacher–student: an EMA teacher relabels distrusted pixels, and zoom distillation enforces agreement between the global view and the zoomed crop. Zoom gives +0.002 to +0.004 Sα. The relabelling effect is not isolated from ALP weighting.

**Q18. Why does Exp.44 improve over previous experiments?**

Mostly the encoder: B1 alone is +0.043 to +0.056 over B0 and +0.029 to +0.037 over test-selected Exp.42. The rest comes from label-noise handling (+0.012 to +0.015 cumulative, B1→B5). The analysis shows the largest gains on tiny objects and on whole-object recovery.

**Q19. Could the improvement come from leakage?**

Checkpoint selection: no, because the reported checkpoint is a fixed epoch. Training: no GT is read. The CAMO-test-best epoch equals the fixed epoch for B3–B5. Remaining unknowns: DINOv3's web pre-training could contain benchmark images (not checkable), and the 100-epoch extension choice was test-informed. NC4K is never trained on and shows the same gain pattern.

**Q20. Is Exp.44 genuinely better or just evaluated differently?**

Same evaluation code for all models. It reproduces Exp.42's T1 numbers exactly. Same base inference, same test images, paired bootstrap. Exp.44 uses 672 px against 448 for Exp.42; that is part of the method. Compared with papers, protocols and backbones differ, so treat those comparisons as approximate.

**Q21. What is the clean evaluation protocol?**

Train, select on a validation set that excludes the test sets (or fix the epoch in advance), then evaluate on the test sets once. Exp.44 currently uses a fixed epoch. A training-split validation with a GT-free score is proposed, but the present weak score is biased toward agreement with AMSP.

**Q22. What is actually novel?**

Potentially: cross-family pseudo-label arbitration (SAM masks trusted only where DINO-based propagation agrees), validated at pixel level, plus amortised zoom distillation for WSCOD. Not novel: the encoder, LoRA, the pyramid, the decoder, GCE, SAM-opt, EMA, label propagation and FAC. Novelty is not established until seeds, the oracle comparison and a literature check are done.

**Q23. What is only engineering?**

LoRA as a torch parametrisation for timm's DINOv3 attention, the self-contained code base and tests, the orchestrator, the log.jsonl fix, and the evaluation harness. These are necessary but not research claims.

**Q24. What is the biggest limitation?**

Single seed combined with an unmatched backbone. The encoder gain is solid, but the component gains (0.002 to 0.008) and comparisons with published methods are not yet robust. Methodologically, the main limitation is the dependence on SAM pseudo-labels plus a patch-level second source that cannot judge boundaries.

**Q25. What experiment should be performed next?**

Seeds of B1 and B5 and the ViT-B control (both queued). Then split the confounded steps (GCE vs SAM-opt; weighting vs teacher) and run DSA against the oracle X1b to measure what fraction of the oracle gain arbitration recovers.

**Q26. How will you prove generalisation?**

NC4K is already never trained on and shows the same ranking. Next: cross-dataset training (CAMO-only to COD10K/NC4K), the ViT-B encoder, and a different label source (no-AMSP run).

**Q27. How does Exp.44 compare with published WSCOD methods?**

Exp.44 B5 is 0.915/0.907/0.916 Sα. FCL-COD (box, SAM-H) is 0.862/0.878/0.885. D³ETOR (scribble) is 0.868/0.863/0.890. SAM-COD is 0.836/0.833/0.859. WS-SAM is 0.759/0.803/0.829. Fully supervised SALT-DINOv3 is 0.927/0.932/0.943. These comparisons are not encoder-matched, and even our B1 exceeds the weakly supervised numbers, so the margin is mostly the encoder.

**Q28. Can Exp.44 work without SAM?**

Not tested. Inference never uses SAM. Training uses SAM-derived AMSP masks. ALP alone is coarse (mIoU 0.34 vs GT), so an ALP-only run would likely be much worse; a no-AMSP run is proposed.

**Q29. How sensitive is Exp.44 to pseudo-label quality?**

Not measured directly, because no run with degraded or improved AMSP exists. Indirect evidence: arbitration that removes trust from the flagged 14.7% of pixels improves Sα by about 0.005, and AMSP failures on images with missing-class scribbles are trusted fully. A controlled noise-injection or oracle (X1b) experiment is needed.

**Q30. What happens when pseudo-labels are wrong?**

If ALP confidently disagrees, the AMSP pixel's weight falls to 1 − |2a−1|, and a confident teacher (≥ 0.8) relabels it. If ALP agrees with a wrong AMSP pixel (0.74% error rate among agreeing pixels) or is undefined (missing scribble class), the wrong label is learned with full weight; GCE only limits its gradient. 36% of AMSP errors are not flagged.
