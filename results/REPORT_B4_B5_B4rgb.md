# Exp.44 — full report: B4_fac, B5_full, B4_rgb (30 epochs)

All three: frozen DINOv3 ViT-L/16 + LoRA r=8, 672 px, batch 8, AdamW, 1 warm-up epoch + single cosine, EMA 0.999, seed 0, trained on the Exp.42 data (4038 images; 3638 train / 400 weak-label hold-out), weakly supervised (scribbles + AMSP masks + ALP; no GT). Base inference, T1 metrics. Checkpoints: last = fixed epoch-30 EMA (design primary); weakbest = best held-out weak-label score (no GT); camobest = best CAMO-test MAE (user rule; its CAMO numbers are selection-biased). Paired bootstrap 10,000 resamples, seed 0.

## 1. Settings

```
Run       ALP/DSA  GCE q  SAM rho  FAC w  FAC kernel  zoom w  status
B4_fac    on       0.5    0.05     0.3    feature     0.0     DONE
B5_full   on       0.5    0.05     0.3    feature     0.5     DONE
B4_rgb    on       0.5    0.05     0.3    rgb         0.0     training (30/30 epochs logged)
```
B3_dsa (reference) = ALP/DSA on, q 0.5, rho 0.05, FAC 0, zoom 0. B4_fac adds FAC (feature kernel); B5_full adds zoom distillation on top of B4_fac; B4_rgb = B4_fac with an RGB kernel.

## 2. Training: per-epoch CAMO-test MAE (EMA) and weak-label score

```
epoch    B4_fac MAE   B4_fac weak   B5_full MAE  B5_full weak    B4_rgb MAE   B4_rgb weak
    1        0.0359        0.8557        0.0357        0.8554        0.0357        0.8556
    2        0.0329        0.8674        0.0330        0.8677        0.0328        0.8678
    3        0.0312        0.8707        0.0310        0.8711        0.0308        0.8716
    4        0.0303        0.8731        0.0304        0.8748        0.0303        0.8742
    5        0.0307        0.8761        0.0307        0.8780        0.0306        0.8761
    6        0.0309        0.8766        0.0303        0.8794        0.0305        0.8771
    7        0.0306        0.8772        0.0299        0.8803        0.0304        0.8778
    8        0.0298        0.8774        0.0291        0.8811        0.0296        0.8783
    9        0.0291        0.8783        0.0287        0.8821        0.0290        0.8792
   10        0.0288        0.8791        0.0282        0.8830        0.0290        0.8798
   11        0.0287        0.8796        0.0281        0.8836        0.0286        0.8803
   12        0.0284        0.8802        0.0279        0.8841        0.0285        0.8807
   13        0.0284        0.8808        0.0278        0.8848        0.0284        0.8815
   14        0.0283        0.8815        0.0275        0.8854        0.0280        0.8819
   15        0.0285        0.8819        0.0276        0.8859        0.0282        0.8823
   16        0.0283        0.8824        0.0275        0.8863        0.0282        0.8826
   17        0.0279        0.8828        0.0274        0.8867        0.0280        0.8830
   18        0.0278        0.8833        0.0271        0.8870        0.0279        0.8834
   19        0.0278        0.8834        0.0270        0.8873        0.0278        0.8836
   20        0.0278        0.8838        0.0269        0.8876        0.0278        0.8839
   21        0.0277        0.8841        0.0269        0.8879        0.0277        0.8841
   22        0.0277        0.8843        0.0268        0.8881        0.0276        0.8843
   23        0.0277        0.8846        0.0268        0.8883        0.0276        0.8844
   24        0.0277        0.8848        0.0268        0.8884        0.0276        0.8845
   25        0.0277        0.8848        0.0268        0.8884        0.0276        0.8846
   26        0.0276        0.8849        0.0267        0.8884        0.0276        0.8847
   27        0.0276        0.8850        0.0268        0.8885        0.0276        0.8848
   28        0.0275        0.8850        0.0267        0.8885        0.0276        0.8850
   29        0.0275        0.8851        0.0267        0.8886        0.0275        0.8850
   30        0.0275        0.8852        0.0267        0.8886        0.0275        0.8851
```

```
Run       best CAMO MAE @epoch  best weak @epoch  last-5 contains best MAE?  s/epoch
B4_fac           0.0275     30     0.8852     30         yes -> e100 queued      695
B5_full          0.0267     30     0.8886     29         yes -> e100 queued      748
B4_rgb           0.0275     30     0.8851     30         yes -> e100 queued      722
```

## 3. Evaluation on the three test sets

```
Model                Dataset      N      Sm     wFm     MAE      Em   Max F  Mean F
Exp.42 best (test-sel.) CAMO       250  0.8672  0.8225  0.0485  0.9207  0.8675  0.8548
B3_dsa last          CAMO       250  0.9115  0.8964  0.0273  0.9584  0.9194  0.9049
B0 honest (3 seeds)  CAMO       250  0.8436  0.7955  0.0575  0.9009
B4_fac_last          CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B4_fac_weakbest      CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B4_fac_camobest      CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B5_full_last         CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B5_full_weakbest     CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B5_full_camobest     CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B4_rgb_last          CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036
B4_rgb_weakbest      CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036
B4_rgb_camobest      CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036

Exp.42 best (test-sel.) COD10K    2026  0.8570  0.7736  0.0260  0.9183  0.8232  0.8103
B3_dsa last          COD10K    2026  0.9029  0.8611  0.0153  0.9588  0.8890  0.8730
B0 honest (3 seeds)  COD10K    2026  0.8436  0.7510  0.0296  0.9031
B4_fac_last          COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B4_fac_weakbest      COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B4_fac_camobest      COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B5_full_last         COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B5_full_weakbest     COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B5_full_camobest     COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B4_rgb_last          COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733
B4_rgb_weakbest      COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733
B4_rgb_camobest      COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733

Exp.42 best (test-sel.) NC4K      4121  0.8748  0.8234  0.0373  0.9207  0.8670  0.8568
B3_dsa last          NC4K      4121  0.9138  0.8932  0.0223  0.9589  0.9156  0.9038
B0 honest (3 seeds)  NC4K      4121  0.8610  0.8070  0.0431  0.9078
B4_fac_last          NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B4_fac_weakbest      NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B4_fac_camobest      NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B5_full_last         NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
B5_full_weakbest     NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
B5_full_camobest     NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
B4_rgb_last          NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036
B4_rgb_weakbest      NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036
B4_rgb_camobest      NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036

```

Checkpoint epochs: B4_fac: last=30, weakbest=30, camobest=30; B5_full: last=30, weakbest=29, camobest=30; B4_rgb: last=30, weakbest=30, camobest=30

## 4. Paired bootstrap contrasts (fixed last-epoch EMA checkpoints)

```
Dataset  Contrast                       Metric     N   Δ Mean   95% CI                 Excl 0?
CAMO     B4_fac − B3_dsa                Sm       250 -0.0006   [-0.0020, +0.0005]   no
CAMO     B4_fac − B3_dsa                wFm      250 -0.0015   [-0.0035, +0.0002]   no
CAMO     B4_fac − B3_dsa                MAE      250 +0.0002   [-0.0003, +0.0009]   no
CAMO     B4_fac − B3_dsa                Em       250 -0.0007   [-0.0020, +0.0003]   no
COD10K   B4_fac − B3_dsa                Sm      2026 +0.0004   [+0.0000, +0.0009]   yes
COD10K   B4_fac − B3_dsa                wFm     2026 +0.0008   [+0.0002, +0.0014]   yes
COD10K   B4_fac − B3_dsa                MAE     2026 -0.0001   [-0.0002, -0.0000]   yes
COD10K   B4_fac − B3_dsa                Em      2026 +0.0003   [-0.0000, +0.0008]   no
NC4K     B4_fac − B3_dsa                Sm      4121 -0.0000   [-0.0004, +0.0004]   no
NC4K     B4_fac − B3_dsa                wFm     4121 +0.0003   [-0.0003, +0.0010]   no
NC4K     B4_fac − B3_dsa                MAE     4121 -0.0000   [-0.0002, +0.0002]   no
NC4K     B4_fac − B3_dsa                Em      4121 +0.0000   [-0.0005, +0.0006]   no
CAMO     B5_full − B4_fac               Sm       250 +0.0035   [+0.0021, +0.0052]   yes
CAMO     B5_full − B4_fac               wFm      250 +0.0048   [+0.0026, +0.0072]   yes
CAMO     B5_full − B4_fac               MAE      250 -0.0010   [-0.0017, -0.0003]   yes
CAMO     B5_full − B4_fac               Em       250 +0.0032   [+0.0017, +0.0048]   yes
COD10K   B5_full − B4_fac               Sm      2026 +0.0038   [+0.0032, +0.0043]   yes
COD10K   B5_full − B4_fac               wFm     2026 +0.0037   [+0.0027, +0.0046]   yes
COD10K   B5_full − B4_fac               MAE     2026 -0.0004   [-0.0006, -0.0002]   yes
COD10K   B5_full − B4_fac               Em      2026 +0.0014   [+0.0006, +0.0022]   yes
NC4K     B5_full − B4_fac               Sm      4121 +0.0021   [+0.0017, +0.0026]   yes
NC4K     B5_full − B4_fac               wFm     4121 +0.0020   [+0.0013, +0.0026]   yes
NC4K     B5_full − B4_fac               MAE     4121 -0.0003   [-0.0006, -0.0002]   yes
NC4K     B5_full − B4_fac               Em      4121 +0.0014   [+0.0008, +0.0020]   yes
CAMO     B4_fac − B4_rgb                Sm       250 +0.0001   [-0.0015, +0.0017]   no
CAMO     B4_fac − B4_rgb                wFm      250 -0.0002   [-0.0022, +0.0019]   no
CAMO     B4_fac − B4_rgb                MAE      250 -0.0001   [-0.0008, +0.0007]   no
CAMO     B4_fac − B4_rgb                Em       250 +0.0003   [-0.0010, +0.0019]   no
COD10K   B4_fac − B4_rgb                Sm      2026 +0.0000   [-0.0003, +0.0004]   no
COD10K   B4_fac − B4_rgb                wFm     2026 +0.0003   [-0.0001, +0.0009]   no
COD10K   B4_fac − B4_rgb                MAE     2026 -0.0001   [-0.0002, -0.0000]   yes
COD10K   B4_fac − B4_rgb                Em      2026 +0.0003   [-0.0000, +0.0007]   no
NC4K     B4_fac − B4_rgb                Sm      4121 +0.0001   [-0.0002, +0.0005]   no
NC4K     B4_fac − B4_rgb                wFm     4121 +0.0005   [-0.0001, +0.0012]   no
NC4K     B4_fac − B4_rgb                MAE     4121 -0.0002   [-0.0003, -0.0000]   yes
NC4K     B4_fac − B4_rgb                Em      4121 +0.0004   [-0.0002, +0.0010]   no
CAMO     B4_fac − B0                    Sm       250 +0.0673   [+0.0558, +0.0793]   yes
CAMO     B4_fac − B0                    wFm      250 +0.0994   [+0.0825, +0.1166]   yes
CAMO     B4_fac − B0                    MAE      250 -0.0299   [-0.0368, -0.0231]   yes
CAMO     B4_fac − B0                    Em       250 +0.0568   [+0.0457, +0.0680]   yes
COD10K   B4_fac − B0                    Sm      2026 +0.0598   [+0.0557, +0.0640]   yes
COD10K   B4_fac − B0                    wFm     2026 +0.1108   [+0.1032, +0.1185]   yes
COD10K   B4_fac − B0                    MAE     2026 -0.0145   [-0.0162, -0.0129]   yes
COD10K   B4_fac − B0                    Em      2026 +0.0560   [+0.0510, +0.0610]   yes
NC4K     B4_fac − B0                    Sm      4121 +0.0528   [+0.0500, +0.0557]   yes
NC4K     B4_fac − B0                    wFm     4121 +0.0866   [+0.0819, +0.0912]   yes
NC4K     B4_fac − B0                    MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B4_fac − B0                    Em      4121 +0.0512   [+0.0479, +0.0545]   yes
CAMO     B5_full − B0                   Sm       250 +0.0708   [+0.0592, +0.0831]   yes
CAMO     B5_full − B0                   wFm      250 +0.1041   [+0.0874, +0.1216]   yes
CAMO     B5_full − B0                   MAE      250 -0.0309   [-0.0377, -0.0241]   yes
CAMO     B5_full − B0                   Em       250 +0.0599   [+0.0487, +0.0714]   yes
COD10K   B5_full − B0                   Sm      2026 +0.0635   [+0.0594, +0.0677]   yes
COD10K   B5_full − B0                   wFm     2026 +0.1145   [+0.1069, +0.1222]   yes
COD10K   B5_full − B0                   MAE     2026 -0.0148   [-0.0165, -0.0132]   yes
COD10K   B5_full − B0                   Em      2026 +0.0574   [+0.0525, +0.0624]   yes
NC4K     B5_full − B0                   Sm      4121 +0.0549   [+0.0521, +0.0578]   yes
NC4K     B5_full − B0                   wFm     4121 +0.0885   [+0.0838, +0.0932]   yes
NC4K     B5_full − B0                   MAE     4121 -0.0211   [-0.0226, -0.0196]   yes
NC4K     B5_full − B0                   Em      4121 +0.0526   [+0.0493, +0.0559]   yes
CAMO     B4_rgb − B0                    Sm       250 +0.0672   [+0.0558, +0.0791]   yes
CAMO     B4_rgb − B0                    wFm      250 +0.0995   [+0.0828, +0.1167]   yes
CAMO     B4_rgb − B0                    MAE      250 -0.0299   [-0.0366, -0.0232]   yes
CAMO     B4_rgb − B0                    Em       250 +0.0565   [+0.0455, +0.0676]   yes
COD10K   B4_rgb − B0                    Sm      2026 +0.0597   [+0.0556, +0.0639]   yes
COD10K   B4_rgb − B0                    wFm     2026 +0.1105   [+0.1029, +0.1181]   yes
COD10K   B4_rgb − B0                    MAE     2026 -0.0143   [-0.0161, -0.0128]   yes
COD10K   B4_rgb − B0                    Em      2026 +0.0557   [+0.0508, +0.0607]   yes
NC4K     B4_rgb − B0                    Sm      4121 +0.0527   [+0.0499, +0.0555]   yes
NC4K     B4_rgb − B0                    wFm     4121 +0.0861   [+0.0814, +0.0907]   yes
NC4K     B4_rgb − B0                    MAE     4121 -0.0206   [-0.0221, -0.0191]   yes
NC4K     B4_rgb − B0                    Em      4121 +0.0508   [+0.0474, +0.0541]   yes
CAMO     B4_fac − Exp42                 Sm       250 +0.0437   [+0.0329, +0.0551]   yes
CAMO     B4_fac − Exp42                 wFm      250 +0.0724   [+0.0569, +0.0883]   yes
CAMO     B4_fac − Exp42                 MAE      250 -0.0209   [-0.0278, -0.0144]   yes
CAMO     B4_fac − Exp42                 Em       250 +0.0369   [+0.0265, +0.0478]   yes
COD10K   B4_fac − Exp42                 Sm      2026 +0.0463   [+0.0427, +0.0502]   yes
COD10K   B4_fac − Exp42                 wFm     2026 +0.0882   [+0.0815, +0.0950]   yes
COD10K   B4_fac − Exp42                 MAE     2026 -0.0108   [-0.0122, -0.0096]   yes
COD10K   B4_fac − Exp42                 Em      2026 +0.0409   [+0.0365, +0.0453]   yes
NC4K     B4_fac − Exp42                 Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B4_fac − Exp42                 wFm     4121 +0.0702   [+0.0658, +0.0746]   yes
NC4K     B4_fac − Exp42                 MAE     4121 -0.0151   [-0.0163, -0.0138]   yes
NC4K     B4_fac − Exp42                 Em      4121 +0.0383   [+0.0352, +0.0413]   yes
CAMO     B5_full − Exp42                Sm       250 +0.0472   [+0.0361, +0.0591]   yes
CAMO     B5_full − Exp42                wFm      250 +0.0771   [+0.0618, +0.0935]   yes
CAMO     B5_full − Exp42                MAE      250 -0.0219   [-0.0288, -0.0154]   yes
CAMO     B5_full − Exp42                Em       250 +0.0401   [+0.0296, +0.0511]   yes
COD10K   B5_full − Exp42                Sm      2026 +0.0501   [+0.0464, +0.0539]   yes
COD10K   B5_full − Exp42                wFm     2026 +0.0919   [+0.0852, +0.0988]   yes
COD10K   B5_full − Exp42                MAE     2026 -0.0112   [-0.0125, -0.0100]   yes
COD10K   B5_full − Exp42                Em      2026 +0.0422   [+0.0379, +0.0466]   yes
NC4K     B5_full − Exp42                Sm      4121 +0.0412   [+0.0386, +0.0437]   yes
NC4K     B5_full − Exp42                wFm     4121 +0.0722   [+0.0677, +0.0766]   yes
NC4K     B5_full − Exp42                MAE     4121 -0.0154   [-0.0166, -0.0142]   yes
NC4K     B5_full − Exp42                Em      4121 +0.0397   [+0.0367, +0.0427]   yes
CAMO     B4_rgb − Exp42                 Sm       250 +0.0436   [+0.0328, +0.0549]   yes
CAMO     B4_rgb − Exp42                 wFm      250 +0.0725   [+0.0573, +0.0884]   yes
CAMO     B4_rgb − Exp42                 MAE      250 -0.0209   [-0.0276, -0.0144]   yes
CAMO     B4_rgb − Exp42                 Em       250 +0.0367   [+0.0265, +0.0472]   yes
COD10K   B4_rgb − Exp42                 Sm      2026 +0.0463   [+0.0427, +0.0501]   yes
COD10K   B4_rgb − Exp42                 wFm     2026 +0.0879   [+0.0812, +0.0947]   yes
COD10K   B4_rgb − Exp42                 MAE     2026 -0.0107   [-0.0121, -0.0095]   yes
COD10K   B4_rgb − Exp42                 Em      2026 +0.0405   [+0.0362, +0.0449]   yes
NC4K     B4_rgb − Exp42                 Sm      4121 +0.0389   [+0.0363, +0.0415]   yes
NC4K     B4_rgb − Exp42                 wFm     4121 +0.0697   [+0.0652, +0.0741]   yes
NC4K     B4_rgb − Exp42                 MAE     4121 -0.0149   [-0.0161, -0.0137]   yes
NC4K     B4_rgb − Exp42                 Em      4121 +0.0379   [+0.0348, +0.0409]   yes
```

## 5. Verdicts

```
B4_fac vs B3_dsa (design rule: keep FAC if >= +0.003 Sm on 2/3): Sm CAMO -0.0006 [-0.0020,+0.0005] | COD10K +0.0004 [+0.0000,+0.0009] | NC4K -0.0000 [-0.0004,+0.0004] -> no gain
B5_full vs B4_fac (H-C: zoom gain concentrated on COD10K): Sm CAMO +0.0035 [+0.0021,+0.0052] | COD10K +0.0038 [+0.0032,+0.0043] | NC4K +0.0021 [+0.0017,+0.0026] -> significant Sm gain on ['CAMO', 'COD10K', 'NC4K']
B4_fac vs B4_rgb (H-B: feature kernel > RGB kernel, CI excl 0): Sm CAMO +0.0001 [-0.0015,+0.0017] | COD10K +0.0000 [-0.0003,+0.0004] | NC4K +0.0001 [-0.0002,+0.0005] -> feature > RGB with CI > 0 on none
```
