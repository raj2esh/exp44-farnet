# Exp.44 FAR-Net tables

Inference: predict() at the training size, prob resized to image size; T1 metrics. Tags: *_last = fixed last-epoch EMA (design primary), *_weakbest = weak-label selected, *_camobest = CAMO-test-MAE selected (user rule; CAMO numbers selection-biased).

```
Model            Dataset      N      Sm     wFm     MAE      Em   Max F  Mean F
B1_camobest      CAMO       250  0.9102  0.8797  0.0344  0.9434  0.9156  0.9017
B1_camobest      COD10K    2026  0.8946  0.8478  0.0178  0.9495  0.8834  0.8745
B1_camobest      NC4K      4121  0.9102  0.8812  0.0268  0.9484  0.9142  0.9049
B1_last          CAMO       250  0.8998  0.8716  0.0375  0.9367  0.9077  0.8962
B1_last          COD10K    2026  0.8944  0.8491  0.0185  0.9461  0.8844  0.8764
B1_last          NC4K      4121  0.9042  0.8758  0.0288  0.9441  0.9085  0.9009
B1_weakbest      CAMO       250  0.9064  0.8782  0.0356  0.9411  0.9129  0.9000
B1_weakbest      COD10K    2026  0.8966  0.8515  0.0179  0.9478  0.8861  0.8782
B1_weakbest      NC4K      4121  0.9093  0.8819  0.0272  0.9474  0.9139  0.9055
B2_robust_camobest CAMO       250  0.9106  0.8924  0.0303  0.9542  0.9185  0.9104
B2_robust_camobest COD10K    2026  0.8972  0.8589  0.0165  0.9529  0.8905  0.8832
B2_robust_camobest NC4K      4121  0.9103  0.8896  0.0244  0.9545  0.9169  0.9110
B2_robust_last   CAMO       250  0.9076  0.8901  0.0312  0.9510  0.9170  0.9097
B2_robust_last   COD10K    2026  0.8978  0.8585  0.0166  0.9516  0.8912  0.8833
B2_robust_last   NC4K      4121  0.9090  0.8881  0.0251  0.9527  0.9162  0.9100
B2_robust_weakbest CAMO       250  0.9076  0.8901  0.0312  0.9510  0.9170  0.9097
B2_robust_weakbest COD10K    2026  0.8978  0.8585  0.0166  0.9516  0.8912  0.8833
B2_robust_weakbest NC4K      4121  0.9090  0.8881  0.0251  0.9527  0.9162  0.9100
B3_dsa_camobest  CAMO       250  0.9115  0.8964  0.0273  0.9584  0.9194  0.9049
B3_dsa_camobest  COD10K    2026  0.9029  0.8611  0.0153  0.9588  0.8890  0.8730
B3_dsa_camobest  NC4K      4121  0.9138  0.8932  0.0223  0.9589  0.9156  0.9038
B3_dsa_last      CAMO       250  0.9115  0.8964  0.0273  0.9584  0.9194  0.9049
B3_dsa_last      COD10K    2026  0.9029  0.8611  0.0153  0.9588  0.8890  0.8730
B3_dsa_last      NC4K      4121  0.9138  0.8932  0.0223  0.9589  0.9156  0.9038
B3_dsa_weakbest  CAMO       250  0.9115  0.8964  0.0273  0.9584  0.9194  0.9049
B3_dsa_weakbest  COD10K    2026  0.9029  0.8611  0.0153  0.9588  0.8890  0.8730
B3_dsa_weakbest  NC4K      4121  0.9138  0.8932  0.0223  0.9589  0.9156  0.9038
B4_fac_camobest  CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B4_fac_camobest  COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B4_fac_camobest  NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B4_fac_last      CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B4_fac_last      COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B4_fac_last      NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B4_fac_weakbest  CAMO       250  0.9109  0.8948  0.0275  0.9576  0.9188  0.9034
B4_fac_weakbest  COD10K    2026  0.9033  0.8618  0.0152  0.9591  0.8896  0.8735
B4_fac_weakbest  NC4K      4121  0.9138  0.8936  0.0223  0.9590  0.9157  0.9041
B4_rgb_camobest  CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036
B4_rgb_camobest  COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733
B4_rgb_camobest  NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036
B4_rgb_last      CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036
B4_rgb_last      COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733
B4_rgb_last      NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036
B4_rgb_weakbest  CAMO       250  0.9108  0.8950  0.0276  0.9574  0.9181  0.9036
B4_rgb_weakbest  COD10K    2026  0.9033  0.8615  0.0153  0.9588  0.8897  0.8733
B4_rgb_weakbest  NC4K      4121  0.9137  0.8931  0.0224  0.9586  0.9158  0.9036
B5_full_camobest CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B5_full_camobest COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B5_full_camobest NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
B5_full_last     CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B5_full_last     COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B5_full_last     NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
B5_full_weakbest CAMO       250  0.9145  0.8996  0.0266  0.9608  0.9225  0.9090
B5_full_weakbest COD10K    2026  0.9071  0.8655  0.0148  0.9605  0.8965  0.8811
B5_full_weakbest NC4K      4121  0.9159  0.8955  0.0219  0.9604  0.9185  0.9088
```

## Paired bootstrap vs honest B0 (seed-mean, ep200 EMA) and vs Exp.42 best

```
Dataset  Contrast                           Metric     N   Δ Mean   95% CI                 Excl 0?
CAMO     B1_camobest − B0 (3-seed mean)     Sm       250 +0.0666   [+0.0553, +0.0781]   yes
CAMO     B1_camobest − B0 (3-seed mean)     wFm      250 +0.0842   [+0.0679, +0.1008]   yes
CAMO     B1_camobest − B0 (3-seed mean)     MAE      250 -0.0231   [-0.0292, -0.0171]   yes
CAMO     B1_camobest − B0 (3-seed mean)     Em       250 +0.0425   [+0.0329, +0.0526]   yes
CAMO     B1_camobest − Exp.42 best          Sm       250 +0.0429   [+0.0327, +0.0538]   yes
CAMO     B1_camobest − Exp.42 best          wFm      250 +0.0572   [+0.0426, +0.0726]   yes
CAMO     B1_camobest − Exp.42 best          MAE      250 -0.0141   [-0.0200, -0.0085]   yes
CAMO     B1_camobest − Exp.42 best          Em       250 +0.0227   [+0.0134, +0.0324]   yes
COD10K   B1_camobest − B0 (3-seed mean)     Sm      2026 +0.0510   [+0.0470, +0.0551]   yes
COD10K   B1_camobest − B0 (3-seed mean)     wFm     2026 +0.0968   [+0.0892, +0.1044]   yes
COD10K   B1_camobest − B0 (3-seed mean)     MAE     2026 -0.0118   [-0.0133, -0.0104]   yes
COD10K   B1_camobest − B0 (3-seed mean)     Em      2026 +0.0464   [+0.0415, +0.0513]   yes
COD10K   B1_camobest − Exp.42 best          Sm      2026 +0.0376   [+0.0341, +0.0412]   yes
COD10K   B1_camobest − Exp.42 best          wFm     2026 +0.0742   [+0.0676, +0.0809]   yes
COD10K   B1_camobest − Exp.42 best          MAE     2026 -0.0082   [-0.0094, -0.0071]   yes
COD10K   B1_camobest − Exp.42 best          Em      2026 +0.0312   [+0.0270, +0.0355]   yes
NC4K     B1_camobest − B0 (3-seed mean)     Sm      4121 +0.0492   [+0.0465, +0.0520]   yes
NC4K     B1_camobest − B0 (3-seed mean)     wFm     4121 +0.0742   [+0.0696, +0.0788]   yes
NC4K     B1_camobest − B0 (3-seed mean)     MAE     4121 -0.0162   [-0.0176, -0.0149]   yes
NC4K     B1_camobest − B0 (3-seed mean)     Em      4121 +0.0406   [+0.0374, +0.0437]   yes
NC4K     B1_camobest − Exp.42 best          Sm      4121 +0.0354   [+0.0329, +0.0379]   yes
NC4K     B1_camobest − Exp.42 best          wFm     4121 +0.0579   [+0.0535, +0.0622]   yes
NC4K     B1_camobest − Exp.42 best          MAE     4121 -0.0105   [-0.0116, -0.0095]   yes
NC4K     B1_camobest − Exp.42 best          Em      4121 +0.0277   [+0.0247, +0.0306]   yes
CAMO     B1_last − B0 (3-seed mean)         Sm       250 +0.0562   [+0.0458, +0.0673]   yes
CAMO     B1_last − B0 (3-seed mean)         wFm      250 +0.0761   [+0.0607, +0.0924]   yes
CAMO     B1_last − B0 (3-seed mean)         MAE      250 -0.0199   [-0.0258, -0.0144]   yes
CAMO     B1_last − B0 (3-seed mean)         Em       250 +0.0358   [+0.0264, +0.0459]   yes
CAMO     B1_last − Exp.42 best              Sm       250 +0.0326   [+0.0223, +0.0438]   yes
CAMO     B1_last − Exp.42 best              wFm      250 +0.0491   [+0.0337, +0.0653]   yes
CAMO     B1_last − Exp.42 best              MAE      250 -0.0109   [-0.0170, -0.0053]   yes
CAMO     B1_last − Exp.42 best              Em       250 +0.0160   [+0.0065, +0.0261]   yes
COD10K   B1_last − B0 (3-seed mean)         Sm      2026 +0.0508   [+0.0467, +0.0549]   yes
COD10K   B1_last − B0 (3-seed mean)         wFm     2026 +0.0981   [+0.0906, +0.1055]   yes
COD10K   B1_last − B0 (3-seed mean)         MAE     2026 -0.0111   [-0.0126, -0.0097]   yes
COD10K   B1_last − B0 (3-seed mean)         Em      2026 +0.0430   [+0.0381, +0.0479]   yes
COD10K   B1_last − Exp.42 best              Sm      2026 +0.0374   [+0.0337, +0.0410]   yes
COD10K   B1_last − Exp.42 best              wFm     2026 +0.0755   [+0.0687, +0.0822]   yes
COD10K   B1_last − Exp.42 best              MAE     2026 -0.0075   [-0.0087, -0.0064]   yes
COD10K   B1_last − Exp.42 best              Em      2026 +0.0278   [+0.0234, +0.0323]   yes
NC4K     B1_last − B0 (3-seed mean)         Sm      4121 +0.0431   [+0.0404, +0.0459]   yes
NC4K     B1_last − B0 (3-seed mean)         wFm     4121 +0.0688   [+0.0643, +0.0734]   yes
NC4K     B1_last − B0 (3-seed mean)         MAE     4121 -0.0143   [-0.0156, -0.0129]   yes
NC4K     B1_last − B0 (3-seed mean)         Em      4121 +0.0363   [+0.0331, +0.0394]   yes
NC4K     B1_last − Exp.42 best              Sm      4121 +0.0294   [+0.0268, +0.0319]   yes
NC4K     B1_last − Exp.42 best              wFm     4121 +0.0524   [+0.0479, +0.0570]   yes
NC4K     B1_last − Exp.42 best              MAE     4121 -0.0085   [-0.0097, -0.0074]   yes
NC4K     B1_last − Exp.42 best              Em      4121 +0.0234   [+0.0204, +0.0264]   yes
CAMO     B1_weakbest − B0 (3-seed mean)     Sm       250 +0.0628   [+0.0517, +0.0743]   yes
CAMO     B1_weakbest − B0 (3-seed mean)     wFm      250 +0.0828   [+0.0669, +0.0994]   yes
CAMO     B1_weakbest − B0 (3-seed mean)     MAE      250 -0.0218   [-0.0279, -0.0159]   yes
CAMO     B1_weakbest − B0 (3-seed mean)     Em       250 +0.0402   [+0.0300, +0.0507]   yes
CAMO     B1_weakbest − Exp.42 best          Sm       250 +0.0392   [+0.0280, +0.0505]   yes
CAMO     B1_weakbest − Exp.42 best          wFm      250 +0.0558   [+0.0399, +0.0719]   yes
CAMO     B1_weakbest − Exp.42 best          MAE      250 -0.0128   [-0.0190, -0.0070]   yes
CAMO     B1_weakbest − Exp.42 best          Em       250 +0.0204   [+0.0101, +0.0308]   yes
COD10K   B1_weakbest − B0 (3-seed mean)     Sm      2026 +0.0530   [+0.0488, +0.0572]   yes
COD10K   B1_weakbest − B0 (3-seed mean)     wFm     2026 +0.1005   [+0.0928, +0.1082]   yes
COD10K   B1_weakbest − B0 (3-seed mean)     MAE     2026 -0.0117   [-0.0132, -0.0102]   yes
COD10K   B1_weakbest − B0 (3-seed mean)     Em      2026 +0.0447   [+0.0398, +0.0497]   yes
COD10K   B1_weakbest − Exp.42 best          Sm      2026 +0.0396   [+0.0359, +0.0434]   yes
COD10K   B1_weakbest − Exp.42 best          wFm     2026 +0.0778   [+0.0709, +0.0847]   yes
COD10K   B1_weakbest − Exp.42 best          MAE     2026 -0.0081   [-0.0093, -0.0070]   yes
COD10K   B1_weakbest − Exp.42 best          Em      2026 +0.0295   [+0.0251, +0.0340]   yes
NC4K     B1_weakbest − B0 (3-seed mean)     Sm      4121 +0.0483   [+0.0455, +0.0511]   yes
NC4K     B1_weakbest − B0 (3-seed mean)     wFm     4121 +0.0749   [+0.0701, +0.0794]   yes
NC4K     B1_weakbest − B0 (3-seed mean)     MAE     4121 -0.0158   [-0.0172, -0.0145]   yes
NC4K     B1_weakbest − B0 (3-seed mean)     Em      4121 +0.0396   [+0.0364, +0.0428]   yes
NC4K     B1_weakbest − Exp.42 best          Sm      4121 +0.0345   [+0.0319, +0.0371]   yes
NC4K     B1_weakbest − Exp.42 best          wFm     4121 +0.0585   [+0.0540, +0.0630]   yes
NC4K     B1_weakbest − Exp.42 best          MAE     4121 -0.0101   [-0.0112, -0.0089]   yes
NC4K     B1_weakbest − Exp.42 best          Em      4121 +0.0267   [+0.0237, +0.0297]   yes
CAMO     B2_robust_camobest − B0 (3-seed mean) Sm       250 +0.0670   [+0.0557, +0.0786]   yes
CAMO     B2_robust_camobest − B0 (3-seed mean) wFm      250 +0.0970   [+0.0808, +0.1135]   yes
CAMO     B2_robust_camobest − B0 (3-seed mean) MAE      250 -0.0272   [-0.0335, -0.0208]   yes
CAMO     B2_robust_camobest − B0 (3-seed mean) Em       250 +0.0533   [+0.0428, +0.0642]   yes
CAMO     B2_robust_camobest − Exp.42 best   Sm       250 +0.0433   [+0.0331, +0.0542]   yes
CAMO     B2_robust_camobest − Exp.42 best   wFm      250 +0.0700   [+0.0554, +0.0855]   yes
CAMO     B2_robust_camobest − Exp.42 best   MAE      250 -0.0182   [-0.0243, -0.0124]   yes
CAMO     B2_robust_camobest − Exp.42 best   Em       250 +0.0335   [+0.0239, +0.0436]   yes
COD10K   B2_robust_camobest − B0 (3-seed mean) Sm      2026 +0.0536   [+0.0495, +0.0577]   yes
COD10K   B2_robust_camobest − B0 (3-seed mean) wFm     2026 +0.1079   [+0.1002, +0.1157]   yes
COD10K   B2_robust_camobest − B0 (3-seed mean) MAE     2026 -0.0131   [-0.0148, -0.0116]   yes
COD10K   B2_robust_camobest − B0 (3-seed mean) Em      2026 +0.0498   [+0.0449, +0.0548]   yes
COD10K   B2_robust_camobest − Exp.42 best   Sm      2026 +0.0402   [+0.0366, +0.0439]   yes
COD10K   B2_robust_camobest − Exp.42 best   wFm     2026 +0.0853   [+0.0785, +0.0921]   yes
COD10K   B2_robust_camobest − Exp.42 best   MAE     2026 -0.0095   [-0.0108, -0.0084]   yes
COD10K   B2_robust_camobest − Exp.42 best   Em      2026 +0.0347   [+0.0303, +0.0391]   yes
NC4K     B2_robust_camobest − B0 (3-seed mean) Sm      4121 +0.0493   [+0.0465, +0.0520]   yes
NC4K     B2_robust_camobest − B0 (3-seed mean) wFm     4121 +0.0826   [+0.0779, +0.0872]   yes
NC4K     B2_robust_camobest − B0 (3-seed mean) MAE     4121 -0.0186   [-0.0201, -0.0172]   yes
NC4K     B2_robust_camobest − B0 (3-seed mean) Em      4121 +0.0467   [+0.0435, +0.0498]   yes
NC4K     B2_robust_camobest − Exp.42 best   Sm      4121 +0.0355   [+0.0329, +0.0380]   yes
NC4K     B2_robust_camobest − Exp.42 best   wFm     4121 +0.0662   [+0.0618, +0.0706]   yes
NC4K     B2_robust_camobest − Exp.42 best   MAE     4121 -0.0129   [-0.0141, -0.0118]   yes
NC4K     B2_robust_camobest − Exp.42 best   Em      4121 +0.0338   [+0.0308, +0.0368]   yes
CAMO     B2_robust_last − B0 (3-seed mean)  Sm       250 +0.0639   [+0.0530, +0.0755]   yes
CAMO     B2_robust_last − B0 (3-seed mean)  wFm      250 +0.0946   [+0.0788, +0.1114]   yes
CAMO     B2_robust_last − B0 (3-seed mean)  MAE      250 -0.0263   [-0.0326, -0.0201]   yes
CAMO     B2_robust_last − B0 (3-seed mean)  Em       250 +0.0501   [+0.0400, +0.0605]   yes
CAMO     B2_robust_last − Exp.42 best       Sm       250 +0.0403   [+0.0301, +0.0514]   yes
CAMO     B2_robust_last − Exp.42 best       wFm      250 +0.0676   [+0.0531, +0.0833]   yes
CAMO     B2_robust_last − Exp.42 best       MAE      250 -0.0173   [-0.0236, -0.0115]   yes
CAMO     B2_robust_last − Exp.42 best       Em       250 +0.0303   [+0.0208, +0.0402]   yes
COD10K   B2_robust_last − B0 (3-seed mean)  Sm      2026 +0.0542   [+0.0501, +0.0584]   yes
COD10K   B2_robust_last − B0 (3-seed mean)  wFm     2026 +0.1075   [+0.0998, +0.1152]   yes
COD10K   B2_robust_last − B0 (3-seed mean)  MAE     2026 -0.0130   [-0.0146, -0.0115]   yes
COD10K   B2_robust_last − B0 (3-seed mean)  Em      2026 +0.0485   [+0.0436, +0.0534]   yes
COD10K   B2_robust_last − Exp.42 best       Sm      2026 +0.0408   [+0.0372, +0.0445]   yes
COD10K   B2_robust_last − Exp.42 best       wFm     2026 +0.0849   [+0.0781, +0.0916]   yes
COD10K   B2_robust_last − Exp.42 best       MAE     2026 -0.0094   [-0.0106, -0.0082]   yes
COD10K   B2_robust_last − Exp.42 best       Em      2026 +0.0333   [+0.0290, +0.0377]   yes
NC4K     B2_robust_last − B0 (3-seed mean)  Sm      4121 +0.0480   [+0.0452, +0.0507]   yes
NC4K     B2_robust_last − B0 (3-seed mean)  wFm     4121 +0.0811   [+0.0765, +0.0858]   yes
NC4K     B2_robust_last − B0 (3-seed mean)  MAE     4121 -0.0180   [-0.0194, -0.0166]   yes
NC4K     B2_robust_last − B0 (3-seed mean)  Em      4121 +0.0449   [+0.0417, +0.0481]   yes
NC4K     B2_robust_last − Exp.42 best       Sm      4121 +0.0342   [+0.0317, +0.0367]   yes
NC4K     B2_robust_last − Exp.42 best       wFm     4121 +0.0648   [+0.0603, +0.0692]   yes
NC4K     B2_robust_last − Exp.42 best       MAE     4121 -0.0123   [-0.0134, -0.0111]   yes
NC4K     B2_robust_last − Exp.42 best       Em      4121 +0.0320   [+0.0290, +0.0350]   yes
CAMO     B2_robust_weakbest − B0 (3-seed mean) Sm       250 +0.0639   [+0.0530, +0.0755]   yes
CAMO     B2_robust_weakbest − B0 (3-seed mean) wFm      250 +0.0946   [+0.0788, +0.1114]   yes
CAMO     B2_robust_weakbest − B0 (3-seed mean) MAE      250 -0.0263   [-0.0326, -0.0201]   yes
CAMO     B2_robust_weakbest − B0 (3-seed mean) Em       250 +0.0501   [+0.0400, +0.0605]   yes
CAMO     B2_robust_weakbest − Exp.42 best   Sm       250 +0.0403   [+0.0301, +0.0514]   yes
CAMO     B2_robust_weakbest − Exp.42 best   wFm      250 +0.0676   [+0.0531, +0.0833]   yes
CAMO     B2_robust_weakbest − Exp.42 best   MAE      250 -0.0173   [-0.0236, -0.0115]   yes
CAMO     B2_robust_weakbest − Exp.42 best   Em       250 +0.0303   [+0.0208, +0.0402]   yes
COD10K   B2_robust_weakbest − B0 (3-seed mean) Sm      2026 +0.0542   [+0.0501, +0.0584]   yes
COD10K   B2_robust_weakbest − B0 (3-seed mean) wFm     2026 +0.1075   [+0.0998, +0.1152]   yes
COD10K   B2_robust_weakbest − B0 (3-seed mean) MAE     2026 -0.0130   [-0.0146, -0.0115]   yes
COD10K   B2_robust_weakbest − B0 (3-seed mean) Em      2026 +0.0485   [+0.0436, +0.0534]   yes
COD10K   B2_robust_weakbest − Exp.42 best   Sm      2026 +0.0408   [+0.0372, +0.0445]   yes
COD10K   B2_robust_weakbest − Exp.42 best   wFm     2026 +0.0849   [+0.0781, +0.0916]   yes
COD10K   B2_robust_weakbest − Exp.42 best   MAE     2026 -0.0094   [-0.0106, -0.0082]   yes
COD10K   B2_robust_weakbest − Exp.42 best   Em      2026 +0.0333   [+0.0290, +0.0377]   yes
NC4K     B2_robust_weakbest − B0 (3-seed mean) Sm      4121 +0.0480   [+0.0452, +0.0507]   yes
NC4K     B2_robust_weakbest − B0 (3-seed mean) wFm     4121 +0.0811   [+0.0765, +0.0858]   yes
NC4K     B2_robust_weakbest − B0 (3-seed mean) MAE     4121 -0.0180   [-0.0194, -0.0166]   yes
NC4K     B2_robust_weakbest − B0 (3-seed mean) Em      4121 +0.0449   [+0.0417, +0.0481]   yes
NC4K     B2_robust_weakbest − Exp.42 best   Sm      4121 +0.0342   [+0.0317, +0.0367]   yes
NC4K     B2_robust_weakbest − Exp.42 best   wFm     4121 +0.0648   [+0.0603, +0.0692]   yes
NC4K     B2_robust_weakbest − Exp.42 best   MAE     4121 -0.0123   [-0.0134, -0.0111]   yes
NC4K     B2_robust_weakbest − Exp.42 best   Em      4121 +0.0320   [+0.0290, +0.0350]   yes
CAMO     B3_dsa_camobest − B0 (3-seed mean) Sm       250 +0.0679   [+0.0564, +0.0798]   yes
CAMO     B3_dsa_camobest − B0 (3-seed mean) wFm      250 +0.1009   [+0.0840, +0.1182]   yes
CAMO     B3_dsa_camobest − B0 (3-seed mean) MAE      250 -0.0302   [-0.0369, -0.0234]   yes
CAMO     B3_dsa_camobest − B0 (3-seed mean) Em       250 +0.0575   [+0.0464, +0.0690]   yes
CAMO     B3_dsa_camobest − Exp.42 best      Sm       250 +0.0443   [+0.0335, +0.0558]   yes
CAMO     B3_dsa_camobest − Exp.42 best      wFm      250 +0.0739   [+0.0585, +0.0900]   yes
CAMO     B3_dsa_camobest − Exp.42 best      MAE      250 -0.0212   [-0.0280, -0.0146]   yes
CAMO     B3_dsa_camobest − Exp.42 best      Em       250 +0.0377   [+0.0273, +0.0485]   yes
COD10K   B3_dsa_camobest − B0 (3-seed mean) Sm      2026 +0.0593   [+0.0553, +0.0635]   yes
COD10K   B3_dsa_camobest − B0 (3-seed mean) wFm     2026 +0.1100   [+0.1024, +0.1177]   yes
COD10K   B3_dsa_camobest − B0 (3-seed mean) MAE     2026 -0.0144   [-0.0161, -0.0128]   yes
COD10K   B3_dsa_camobest − B0 (3-seed mean) Em      2026 +0.0557   [+0.0507, +0.0607]   yes
COD10K   B3_dsa_camobest − Exp.42 best      Sm      2026 +0.0459   [+0.0423, +0.0497]   yes
COD10K   B3_dsa_camobest − Exp.42 best      wFm     2026 +0.0874   [+0.0808, +0.0942]   yes
COD10K   B3_dsa_camobest − Exp.42 best      MAE     2026 -0.0108   [-0.0121, -0.0095]   yes
COD10K   B3_dsa_camobest − Exp.42 best      Em      2026 +0.0405   [+0.0361, +0.0449]   yes
NC4K     B3_dsa_camobest − B0 (3-seed mean) Sm      4121 +0.0528   [+0.0500, +0.0556]   yes
NC4K     B3_dsa_camobest − B0 (3-seed mean) wFm     4121 +0.0862   [+0.0816, +0.0908]   yes
NC4K     B3_dsa_camobest − B0 (3-seed mean) MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B3_dsa_camobest − B0 (3-seed mean) Em      4121 +0.0511   [+0.0479, +0.0544]   yes
NC4K     B3_dsa_camobest − Exp.42 best      Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B3_dsa_camobest − Exp.42 best      wFm     4121 +0.0698   [+0.0655, +0.0742]   yes
NC4K     B3_dsa_camobest − Exp.42 best      MAE     4121 -0.0151   [-0.0163, -0.0139]   yes
NC4K     B3_dsa_camobest − Exp.42 best      Em      4121 +0.0382   [+0.0352, +0.0412]   yes
CAMO     B3_dsa_last − B0 (3-seed mean)     Sm       250 +0.0679   [+0.0564, +0.0798]   yes
CAMO     B3_dsa_last − B0 (3-seed mean)     wFm      250 +0.1009   [+0.0840, +0.1182]   yes
CAMO     B3_dsa_last − B0 (3-seed mean)     MAE      250 -0.0302   [-0.0369, -0.0234]   yes
CAMO     B3_dsa_last − B0 (3-seed mean)     Em       250 +0.0575   [+0.0464, +0.0690]   yes
CAMO     B3_dsa_last − Exp.42 best          Sm       250 +0.0443   [+0.0335, +0.0558]   yes
CAMO     B3_dsa_last − Exp.42 best          wFm      250 +0.0739   [+0.0585, +0.0900]   yes
CAMO     B3_dsa_last − Exp.42 best          MAE      250 -0.0212   [-0.0280, -0.0146]   yes
CAMO     B3_dsa_last − Exp.42 best          Em       250 +0.0377   [+0.0273, +0.0485]   yes
COD10K   B3_dsa_last − B0 (3-seed mean)     Sm      2026 +0.0593   [+0.0553, +0.0635]   yes
COD10K   B3_dsa_last − B0 (3-seed mean)     wFm     2026 +0.1100   [+0.1024, +0.1177]   yes
COD10K   B3_dsa_last − B0 (3-seed mean)     MAE     2026 -0.0144   [-0.0161, -0.0128]   yes
COD10K   B3_dsa_last − B0 (3-seed mean)     Em      2026 +0.0557   [+0.0507, +0.0607]   yes
COD10K   B3_dsa_last − Exp.42 best          Sm      2026 +0.0459   [+0.0423, +0.0497]   yes
COD10K   B3_dsa_last − Exp.42 best          wFm     2026 +0.0874   [+0.0808, +0.0942]   yes
COD10K   B3_dsa_last − Exp.42 best          MAE     2026 -0.0108   [-0.0121, -0.0095]   yes
COD10K   B3_dsa_last − Exp.42 best          Em      2026 +0.0405   [+0.0361, +0.0449]   yes
NC4K     B3_dsa_last − B0 (3-seed mean)     Sm      4121 +0.0528   [+0.0500, +0.0556]   yes
NC4K     B3_dsa_last − B0 (3-seed mean)     wFm     4121 +0.0862   [+0.0816, +0.0908]   yes
NC4K     B3_dsa_last − B0 (3-seed mean)     MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B3_dsa_last − B0 (3-seed mean)     Em      4121 +0.0511   [+0.0479, +0.0544]   yes
NC4K     B3_dsa_last − Exp.42 best          Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B3_dsa_last − Exp.42 best          wFm     4121 +0.0698   [+0.0655, +0.0742]   yes
NC4K     B3_dsa_last − Exp.42 best          MAE     4121 -0.0151   [-0.0163, -0.0139]   yes
NC4K     B3_dsa_last − Exp.42 best          Em      4121 +0.0382   [+0.0352, +0.0412]   yes
CAMO     B3_dsa_weakbest − B0 (3-seed mean) Sm       250 +0.0679   [+0.0564, +0.0798]   yes
CAMO     B3_dsa_weakbest − B0 (3-seed mean) wFm      250 +0.1009   [+0.0840, +0.1182]   yes
CAMO     B3_dsa_weakbest − B0 (3-seed mean) MAE      250 -0.0302   [-0.0369, -0.0234]   yes
CAMO     B3_dsa_weakbest − B0 (3-seed mean) Em       250 +0.0575   [+0.0464, +0.0690]   yes
CAMO     B3_dsa_weakbest − Exp.42 best      Sm       250 +0.0443   [+0.0335, +0.0558]   yes
CAMO     B3_dsa_weakbest − Exp.42 best      wFm      250 +0.0739   [+0.0585, +0.0900]   yes
CAMO     B3_dsa_weakbest − Exp.42 best      MAE      250 -0.0212   [-0.0280, -0.0146]   yes
CAMO     B3_dsa_weakbest − Exp.42 best      Em       250 +0.0377   [+0.0273, +0.0485]   yes
COD10K   B3_dsa_weakbest − B0 (3-seed mean) Sm      2026 +0.0593   [+0.0553, +0.0635]   yes
COD10K   B3_dsa_weakbest − B0 (3-seed mean) wFm     2026 +0.1100   [+0.1024, +0.1177]   yes
COD10K   B3_dsa_weakbest − B0 (3-seed mean) MAE     2026 -0.0144   [-0.0161, -0.0128]   yes
COD10K   B3_dsa_weakbest − B0 (3-seed mean) Em      2026 +0.0557   [+0.0507, +0.0607]   yes
COD10K   B3_dsa_weakbest − Exp.42 best      Sm      2026 +0.0459   [+0.0423, +0.0497]   yes
COD10K   B3_dsa_weakbest − Exp.42 best      wFm     2026 +0.0874   [+0.0808, +0.0942]   yes
COD10K   B3_dsa_weakbest − Exp.42 best      MAE     2026 -0.0108   [-0.0121, -0.0095]   yes
COD10K   B3_dsa_weakbest − Exp.42 best      Em      2026 +0.0405   [+0.0361, +0.0449]   yes
NC4K     B3_dsa_weakbest − B0 (3-seed mean) Sm      4121 +0.0528   [+0.0500, +0.0556]   yes
NC4K     B3_dsa_weakbest − B0 (3-seed mean) wFm     4121 +0.0862   [+0.0816, +0.0908]   yes
NC4K     B3_dsa_weakbest − B0 (3-seed mean) MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B3_dsa_weakbest − B0 (3-seed mean) Em      4121 +0.0511   [+0.0479, +0.0544]   yes
NC4K     B3_dsa_weakbest − Exp.42 best      Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B3_dsa_weakbest − Exp.42 best      wFm     4121 +0.0698   [+0.0655, +0.0742]   yes
NC4K     B3_dsa_weakbest − Exp.42 best      MAE     4121 -0.0151   [-0.0163, -0.0139]   yes
NC4K     B3_dsa_weakbest − Exp.42 best      Em      4121 +0.0382   [+0.0352, +0.0412]   yes
CAMO     B4_fac_camobest − B0 (3-seed mean) Sm       250 +0.0673   [+0.0558, +0.0793]   yes
CAMO     B4_fac_camobest − B0 (3-seed mean) wFm      250 +0.0994   [+0.0825, +0.1166]   yes
CAMO     B4_fac_camobest − B0 (3-seed mean) MAE      250 -0.0299   [-0.0368, -0.0231]   yes
CAMO     B4_fac_camobest − B0 (3-seed mean) Em       250 +0.0568   [+0.0457, +0.0680]   yes
CAMO     B4_fac_camobest − Exp.42 best      Sm       250 +0.0437   [+0.0329, +0.0551]   yes
CAMO     B4_fac_camobest − Exp.42 best      wFm      250 +0.0724   [+0.0569, +0.0883]   yes
CAMO     B4_fac_camobest − Exp.42 best      MAE      250 -0.0209   [-0.0278, -0.0144]   yes
CAMO     B4_fac_camobest − Exp.42 best      Em       250 +0.0369   [+0.0265, +0.0478]   yes
COD10K   B4_fac_camobest − B0 (3-seed mean) Sm      2026 +0.0598   [+0.0557, +0.0640]   yes
COD10K   B4_fac_camobest − B0 (3-seed mean) wFm     2026 +0.1108   [+0.1032, +0.1185]   yes
COD10K   B4_fac_camobest − B0 (3-seed mean) MAE     2026 -0.0145   [-0.0162, -0.0129]   yes
COD10K   B4_fac_camobest − B0 (3-seed mean) Em      2026 +0.0560   [+0.0510, +0.0610]   yes
COD10K   B4_fac_camobest − Exp.42 best      Sm      2026 +0.0463   [+0.0427, +0.0502]   yes
COD10K   B4_fac_camobest − Exp.42 best      wFm     2026 +0.0882   [+0.0815, +0.0950]   yes
COD10K   B4_fac_camobest − Exp.42 best      MAE     2026 -0.0108   [-0.0122, -0.0096]   yes
COD10K   B4_fac_camobest − Exp.42 best      Em      2026 +0.0409   [+0.0365, +0.0453]   yes
NC4K     B4_fac_camobest − B0 (3-seed mean) Sm      4121 +0.0528   [+0.0500, +0.0557]   yes
NC4K     B4_fac_camobest − B0 (3-seed mean) wFm     4121 +0.0866   [+0.0819, +0.0912]   yes
NC4K     B4_fac_camobest − B0 (3-seed mean) MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B4_fac_camobest − B0 (3-seed mean) Em      4121 +0.0512   [+0.0479, +0.0545]   yes
NC4K     B4_fac_camobest − Exp.42 best      Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B4_fac_camobest − Exp.42 best      wFm     4121 +0.0702   [+0.0658, +0.0746]   yes
NC4K     B4_fac_camobest − Exp.42 best      MAE     4121 -0.0151   [-0.0163, -0.0138]   yes
NC4K     B4_fac_camobest − Exp.42 best      Em      4121 +0.0383   [+0.0352, +0.0413]   yes
CAMO     B4_fac_last − B0 (3-seed mean)     Sm       250 +0.0673   [+0.0558, +0.0793]   yes
CAMO     B4_fac_last − B0 (3-seed mean)     wFm      250 +0.0994   [+0.0825, +0.1166]   yes
CAMO     B4_fac_last − B0 (3-seed mean)     MAE      250 -0.0299   [-0.0368, -0.0231]   yes
CAMO     B4_fac_last − B0 (3-seed mean)     Em       250 +0.0568   [+0.0457, +0.0680]   yes
CAMO     B4_fac_last − Exp.42 best          Sm       250 +0.0437   [+0.0329, +0.0551]   yes
CAMO     B4_fac_last − Exp.42 best          wFm      250 +0.0724   [+0.0569, +0.0883]   yes
CAMO     B4_fac_last − Exp.42 best          MAE      250 -0.0209   [-0.0278, -0.0144]   yes
CAMO     B4_fac_last − Exp.42 best          Em       250 +0.0369   [+0.0265, +0.0478]   yes
COD10K   B4_fac_last − B0 (3-seed mean)     Sm      2026 +0.0598   [+0.0557, +0.0640]   yes
COD10K   B4_fac_last − B0 (3-seed mean)     wFm     2026 +0.1108   [+0.1032, +0.1185]   yes
COD10K   B4_fac_last − B0 (3-seed mean)     MAE     2026 -0.0145   [-0.0162, -0.0129]   yes
COD10K   B4_fac_last − B0 (3-seed mean)     Em      2026 +0.0560   [+0.0510, +0.0610]   yes
COD10K   B4_fac_last − Exp.42 best          Sm      2026 +0.0463   [+0.0427, +0.0502]   yes
COD10K   B4_fac_last − Exp.42 best          wFm     2026 +0.0882   [+0.0815, +0.0950]   yes
COD10K   B4_fac_last − Exp.42 best          MAE     2026 -0.0108   [-0.0122, -0.0096]   yes
COD10K   B4_fac_last − Exp.42 best          Em      2026 +0.0409   [+0.0365, +0.0453]   yes
NC4K     B4_fac_last − B0 (3-seed mean)     Sm      4121 +0.0528   [+0.0500, +0.0557]   yes
NC4K     B4_fac_last − B0 (3-seed mean)     wFm     4121 +0.0866   [+0.0819, +0.0912]   yes
NC4K     B4_fac_last − B0 (3-seed mean)     MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B4_fac_last − B0 (3-seed mean)     Em      4121 +0.0512   [+0.0479, +0.0545]   yes
NC4K     B4_fac_last − Exp.42 best          Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B4_fac_last − Exp.42 best          wFm     4121 +0.0702   [+0.0658, +0.0746]   yes
NC4K     B4_fac_last − Exp.42 best          MAE     4121 -0.0151   [-0.0163, -0.0138]   yes
NC4K     B4_fac_last − Exp.42 best          Em      4121 +0.0383   [+0.0352, +0.0413]   yes
CAMO     B4_fac_weakbest − B0 (3-seed mean) Sm       250 +0.0673   [+0.0558, +0.0793]   yes
CAMO     B4_fac_weakbest − B0 (3-seed mean) wFm      250 +0.0994   [+0.0825, +0.1166]   yes
CAMO     B4_fac_weakbest − B0 (3-seed mean) MAE      250 -0.0299   [-0.0368, -0.0231]   yes
CAMO     B4_fac_weakbest − B0 (3-seed mean) Em       250 +0.0568   [+0.0457, +0.0680]   yes
CAMO     B4_fac_weakbest − Exp.42 best      Sm       250 +0.0437   [+0.0329, +0.0551]   yes
CAMO     B4_fac_weakbest − Exp.42 best      wFm      250 +0.0724   [+0.0569, +0.0883]   yes
CAMO     B4_fac_weakbest − Exp.42 best      MAE      250 -0.0209   [-0.0278, -0.0144]   yes
CAMO     B4_fac_weakbest − Exp.42 best      Em       250 +0.0369   [+0.0265, +0.0478]   yes
COD10K   B4_fac_weakbest − B0 (3-seed mean) Sm      2026 +0.0598   [+0.0557, +0.0640]   yes
COD10K   B4_fac_weakbest − B0 (3-seed mean) wFm     2026 +0.1108   [+0.1032, +0.1185]   yes
COD10K   B4_fac_weakbest − B0 (3-seed mean) MAE     2026 -0.0145   [-0.0162, -0.0129]   yes
COD10K   B4_fac_weakbest − B0 (3-seed mean) Em      2026 +0.0560   [+0.0510, +0.0610]   yes
COD10K   B4_fac_weakbest − Exp.42 best      Sm      2026 +0.0463   [+0.0427, +0.0502]   yes
COD10K   B4_fac_weakbest − Exp.42 best      wFm     2026 +0.0882   [+0.0815, +0.0950]   yes
COD10K   B4_fac_weakbest − Exp.42 best      MAE     2026 -0.0108   [-0.0122, -0.0096]   yes
COD10K   B4_fac_weakbest − Exp.42 best      Em      2026 +0.0409   [+0.0365, +0.0453]   yes
NC4K     B4_fac_weakbest − B0 (3-seed mean) Sm      4121 +0.0528   [+0.0500, +0.0557]   yes
NC4K     B4_fac_weakbest − B0 (3-seed mean) wFm     4121 +0.0866   [+0.0819, +0.0912]   yes
NC4K     B4_fac_weakbest − B0 (3-seed mean) MAE     4121 -0.0208   [-0.0223, -0.0193]   yes
NC4K     B4_fac_weakbest − B0 (3-seed mean) Em      4121 +0.0512   [+0.0479, +0.0545]   yes
NC4K     B4_fac_weakbest − Exp.42 best      Sm      4121 +0.0390   [+0.0365, +0.0416]   yes
NC4K     B4_fac_weakbest − Exp.42 best      wFm     4121 +0.0702   [+0.0658, +0.0746]   yes
NC4K     B4_fac_weakbest − Exp.42 best      MAE     4121 -0.0151   [-0.0163, -0.0138]   yes
NC4K     B4_fac_weakbest − Exp.42 best      Em      4121 +0.0383   [+0.0352, +0.0413]   yes
CAMO     B4_rgb_camobest − B0 (3-seed mean) Sm       250 +0.0672   [+0.0558, +0.0791]   yes
CAMO     B4_rgb_camobest − B0 (3-seed mean) wFm      250 +0.0995   [+0.0828, +0.1167]   yes
CAMO     B4_rgb_camobest − B0 (3-seed mean) MAE      250 -0.0299   [-0.0366, -0.0232]   yes
CAMO     B4_rgb_camobest − B0 (3-seed mean) Em       250 +0.0565   [+0.0455, +0.0676]   yes
CAMO     B4_rgb_camobest − Exp.42 best      Sm       250 +0.0436   [+0.0328, +0.0549]   yes
CAMO     B4_rgb_camobest − Exp.42 best      wFm      250 +0.0725   [+0.0573, +0.0884]   yes
CAMO     B4_rgb_camobest − Exp.42 best      MAE      250 -0.0209   [-0.0276, -0.0144]   yes
CAMO     B4_rgb_camobest − Exp.42 best      Em       250 +0.0367   [+0.0265, +0.0472]   yes
COD10K   B4_rgb_camobest − B0 (3-seed mean) Sm      2026 +0.0597   [+0.0556, +0.0639]   yes
COD10K   B4_rgb_camobest − B0 (3-seed mean) wFm     2026 +0.1105   [+0.1029, +0.1181]   yes
COD10K   B4_rgb_camobest − B0 (3-seed mean) MAE     2026 -0.0143   [-0.0161, -0.0128]   yes
COD10K   B4_rgb_camobest − B0 (3-seed mean) Em      2026 +0.0557   [+0.0508, +0.0607]   yes
COD10K   B4_rgb_camobest − Exp.42 best      Sm      2026 +0.0463   [+0.0427, +0.0501]   yes
COD10K   B4_rgb_camobest − Exp.42 best      wFm     2026 +0.0879   [+0.0812, +0.0947]   yes
COD10K   B4_rgb_camobest − Exp.42 best      MAE     2026 -0.0107   [-0.0121, -0.0095]   yes
COD10K   B4_rgb_camobest − Exp.42 best      Em      2026 +0.0405   [+0.0362, +0.0449]   yes
NC4K     B4_rgb_camobest − B0 (3-seed mean) Sm      4121 +0.0527   [+0.0499, +0.0555]   yes
NC4K     B4_rgb_camobest − B0 (3-seed mean) wFm     4121 +0.0861   [+0.0814, +0.0907]   yes
NC4K     B4_rgb_camobest − B0 (3-seed mean) MAE     4121 -0.0206   [-0.0221, -0.0191]   yes
NC4K     B4_rgb_camobest − B0 (3-seed mean) Em      4121 +0.0508   [+0.0474, +0.0541]   yes
NC4K     B4_rgb_camobest − Exp.42 best      Sm      4121 +0.0389   [+0.0363, +0.0415]   yes
NC4K     B4_rgb_camobest − Exp.42 best      wFm     4121 +0.0697   [+0.0652, +0.0741]   yes
NC4K     B4_rgb_camobest − Exp.42 best      MAE     4121 -0.0149   [-0.0161, -0.0137]   yes
NC4K     B4_rgb_camobest − Exp.42 best      Em      4121 +0.0379   [+0.0348, +0.0409]   yes
CAMO     B4_rgb_last − B0 (3-seed mean)     Sm       250 +0.0672   [+0.0558, +0.0791]   yes
CAMO     B4_rgb_last − B0 (3-seed mean)     wFm      250 +0.0995   [+0.0828, +0.1167]   yes
CAMO     B4_rgb_last − B0 (3-seed mean)     MAE      250 -0.0299   [-0.0366, -0.0232]   yes
CAMO     B4_rgb_last − B0 (3-seed mean)     Em       250 +0.0565   [+0.0455, +0.0676]   yes
CAMO     B4_rgb_last − Exp.42 best          Sm       250 +0.0436   [+0.0328, +0.0549]   yes
CAMO     B4_rgb_last − Exp.42 best          wFm      250 +0.0725   [+0.0573, +0.0884]   yes
CAMO     B4_rgb_last − Exp.42 best          MAE      250 -0.0209   [-0.0276, -0.0144]   yes
CAMO     B4_rgb_last − Exp.42 best          Em       250 +0.0367   [+0.0265, +0.0472]   yes
COD10K   B4_rgb_last − B0 (3-seed mean)     Sm      2026 +0.0597   [+0.0556, +0.0639]   yes
COD10K   B4_rgb_last − B0 (3-seed mean)     wFm     2026 +0.1105   [+0.1029, +0.1181]   yes
COD10K   B4_rgb_last − B0 (3-seed mean)     MAE     2026 -0.0143   [-0.0161, -0.0128]   yes
COD10K   B4_rgb_last − B0 (3-seed mean)     Em      2026 +0.0557   [+0.0508, +0.0607]   yes
COD10K   B4_rgb_last − Exp.42 best          Sm      2026 +0.0463   [+0.0427, +0.0501]   yes
COD10K   B4_rgb_last − Exp.42 best          wFm     2026 +0.0879   [+0.0812, +0.0947]   yes
COD10K   B4_rgb_last − Exp.42 best          MAE     2026 -0.0107   [-0.0121, -0.0095]   yes
COD10K   B4_rgb_last − Exp.42 best          Em      2026 +0.0405   [+0.0362, +0.0449]   yes
NC4K     B4_rgb_last − B0 (3-seed mean)     Sm      4121 +0.0527   [+0.0499, +0.0555]   yes
NC4K     B4_rgb_last − B0 (3-seed mean)     wFm     4121 +0.0861   [+0.0814, +0.0907]   yes
NC4K     B4_rgb_last − B0 (3-seed mean)     MAE     4121 -0.0206   [-0.0221, -0.0191]   yes
NC4K     B4_rgb_last − B0 (3-seed mean)     Em      4121 +0.0508   [+0.0474, +0.0541]   yes
NC4K     B4_rgb_last − Exp.42 best          Sm      4121 +0.0389   [+0.0363, +0.0415]   yes
NC4K     B4_rgb_last − Exp.42 best          wFm     4121 +0.0697   [+0.0652, +0.0741]   yes
NC4K     B4_rgb_last − Exp.42 best          MAE     4121 -0.0149   [-0.0161, -0.0137]   yes
NC4K     B4_rgb_last − Exp.42 best          Em      4121 +0.0379   [+0.0348, +0.0409]   yes
CAMO     B4_rgb_weakbest − B0 (3-seed mean) Sm       250 +0.0672   [+0.0558, +0.0791]   yes
CAMO     B4_rgb_weakbest − B0 (3-seed mean) wFm      250 +0.0995   [+0.0828, +0.1167]   yes
CAMO     B4_rgb_weakbest − B0 (3-seed mean) MAE      250 -0.0299   [-0.0366, -0.0232]   yes
CAMO     B4_rgb_weakbest − B0 (3-seed mean) Em       250 +0.0565   [+0.0455, +0.0676]   yes
CAMO     B4_rgb_weakbest − Exp.42 best      Sm       250 +0.0436   [+0.0328, +0.0549]   yes
CAMO     B4_rgb_weakbest − Exp.42 best      wFm      250 +0.0725   [+0.0573, +0.0884]   yes
CAMO     B4_rgb_weakbest − Exp.42 best      MAE      250 -0.0209   [-0.0276, -0.0144]   yes
CAMO     B4_rgb_weakbest − Exp.42 best      Em       250 +0.0367   [+0.0265, +0.0472]   yes
COD10K   B4_rgb_weakbest − B0 (3-seed mean) Sm      2026 +0.0597   [+0.0556, +0.0639]   yes
COD10K   B4_rgb_weakbest − B0 (3-seed mean) wFm     2026 +0.1105   [+0.1029, +0.1181]   yes
COD10K   B4_rgb_weakbest − B0 (3-seed mean) MAE     2026 -0.0143   [-0.0161, -0.0128]   yes
COD10K   B4_rgb_weakbest − B0 (3-seed mean) Em      2026 +0.0557   [+0.0508, +0.0607]   yes
COD10K   B4_rgb_weakbest − Exp.42 best      Sm      2026 +0.0463   [+0.0427, +0.0501]   yes
COD10K   B4_rgb_weakbest − Exp.42 best      wFm     2026 +0.0879   [+0.0812, +0.0947]   yes
COD10K   B4_rgb_weakbest − Exp.42 best      MAE     2026 -0.0107   [-0.0121, -0.0095]   yes
COD10K   B4_rgb_weakbest − Exp.42 best      Em      2026 +0.0405   [+0.0362, +0.0449]   yes
NC4K     B4_rgb_weakbest − B0 (3-seed mean) Sm      4121 +0.0527   [+0.0499, +0.0555]   yes
NC4K     B4_rgb_weakbest − B0 (3-seed mean) wFm     4121 +0.0861   [+0.0814, +0.0907]   yes
NC4K     B4_rgb_weakbest − B0 (3-seed mean) MAE     4121 -0.0206   [-0.0221, -0.0191]   yes
NC4K     B4_rgb_weakbest − B0 (3-seed mean) Em      4121 +0.0508   [+0.0474, +0.0541]   yes
NC4K     B4_rgb_weakbest − Exp.42 best      Sm      4121 +0.0389   [+0.0363, +0.0415]   yes
NC4K     B4_rgb_weakbest − Exp.42 best      wFm     4121 +0.0697   [+0.0652, +0.0741]   yes
NC4K     B4_rgb_weakbest − Exp.42 best      MAE     4121 -0.0149   [-0.0161, -0.0137]   yes
NC4K     B4_rgb_weakbest − Exp.42 best      Em      4121 +0.0379   [+0.0348, +0.0409]   yes
CAMO     B5_full_camobest − B0 (3-seed mean) Sm       250 +0.0708   [+0.0592, +0.0831]   yes
CAMO     B5_full_camobest − B0 (3-seed mean) wFm      250 +0.1041   [+0.0874, +0.1216]   yes
CAMO     B5_full_camobest − B0 (3-seed mean) MAE      250 -0.0309   [-0.0377, -0.0241]   yes
CAMO     B5_full_camobest − B0 (3-seed mean) Em       250 +0.0599   [+0.0487, +0.0714]   yes
CAMO     B5_full_camobest − Exp.42 best     Sm       250 +0.0472   [+0.0361, +0.0591]   yes
CAMO     B5_full_camobest − Exp.42 best     wFm      250 +0.0771   [+0.0618, +0.0935]   yes
CAMO     B5_full_camobest − Exp.42 best     MAE      250 -0.0219   [-0.0288, -0.0154]   yes
CAMO     B5_full_camobest − Exp.42 best     Em       250 +0.0401   [+0.0296, +0.0511]   yes
COD10K   B5_full_camobest − B0 (3-seed mean) Sm      2026 +0.0635   [+0.0594, +0.0677]   yes
COD10K   B5_full_camobest − B0 (3-seed mean) wFm     2026 +0.1145   [+0.1069, +0.1222]   yes
COD10K   B5_full_camobest − B0 (3-seed mean) MAE     2026 -0.0148   [-0.0165, -0.0132]   yes
COD10K   B5_full_camobest − B0 (3-seed mean) Em      2026 +0.0574   [+0.0525, +0.0624]   yes
COD10K   B5_full_camobest − Exp.42 best     Sm      2026 +0.0501   [+0.0464, +0.0539]   yes
COD10K   B5_full_camobest − Exp.42 best     wFm     2026 +0.0919   [+0.0852, +0.0988]   yes
COD10K   B5_full_camobest − Exp.42 best     MAE     2026 -0.0112   [-0.0125, -0.0100]   yes
COD10K   B5_full_camobest − Exp.42 best     Em      2026 +0.0422   [+0.0379, +0.0466]   yes
NC4K     B5_full_camobest − B0 (3-seed mean) Sm      4121 +0.0549   [+0.0521, +0.0578]   yes
NC4K     B5_full_camobest − B0 (3-seed mean) wFm     4121 +0.0885   [+0.0838, +0.0932]   yes
NC4K     B5_full_camobest − B0 (3-seed mean) MAE     4121 -0.0211   [-0.0226, -0.0196]   yes
NC4K     B5_full_camobest − B0 (3-seed mean) Em      4121 +0.0526   [+0.0493, +0.0559]   yes
NC4K     B5_full_camobest − Exp.42 best     Sm      4121 +0.0412   [+0.0386, +0.0437]   yes
NC4K     B5_full_camobest − Exp.42 best     wFm     4121 +0.0722   [+0.0677, +0.0766]   yes
NC4K     B5_full_camobest − Exp.42 best     MAE     4121 -0.0154   [-0.0166, -0.0142]   yes
NC4K     B5_full_camobest − Exp.42 best     Em      4121 +0.0397   [+0.0367, +0.0427]   yes
CAMO     B5_full_last − B0 (3-seed mean)    Sm       250 +0.0708   [+0.0592, +0.0831]   yes
CAMO     B5_full_last − B0 (3-seed mean)    wFm      250 +0.1041   [+0.0874, +0.1216]   yes
CAMO     B5_full_last − B0 (3-seed mean)    MAE      250 -0.0309   [-0.0377, -0.0241]   yes
CAMO     B5_full_last − B0 (3-seed mean)    Em       250 +0.0599   [+0.0487, +0.0714]   yes
CAMO     B5_full_last − Exp.42 best         Sm       250 +0.0472   [+0.0361, +0.0591]   yes
CAMO     B5_full_last − Exp.42 best         wFm      250 +0.0771   [+0.0618, +0.0935]   yes
CAMO     B5_full_last − Exp.42 best         MAE      250 -0.0219   [-0.0288, -0.0154]   yes
CAMO     B5_full_last − Exp.42 best         Em       250 +0.0401   [+0.0296, +0.0511]   yes
COD10K   B5_full_last − B0 (3-seed mean)    Sm      2026 +0.0635   [+0.0594, +0.0677]   yes
COD10K   B5_full_last − B0 (3-seed mean)    wFm     2026 +0.1145   [+0.1069, +0.1222]   yes
COD10K   B5_full_last − B0 (3-seed mean)    MAE     2026 -0.0148   [-0.0165, -0.0132]   yes
COD10K   B5_full_last − B0 (3-seed mean)    Em      2026 +0.0574   [+0.0525, +0.0624]   yes
COD10K   B5_full_last − Exp.42 best         Sm      2026 +0.0501   [+0.0464, +0.0539]   yes
COD10K   B5_full_last − Exp.42 best         wFm     2026 +0.0919   [+0.0852, +0.0988]   yes
COD10K   B5_full_last − Exp.42 best         MAE     2026 -0.0112   [-0.0125, -0.0100]   yes
COD10K   B5_full_last − Exp.42 best         Em      2026 +0.0422   [+0.0379, +0.0466]   yes
NC4K     B5_full_last − B0 (3-seed mean)    Sm      4121 +0.0549   [+0.0521, +0.0578]   yes
NC4K     B5_full_last − B0 (3-seed mean)    wFm     4121 +0.0885   [+0.0838, +0.0932]   yes
NC4K     B5_full_last − B0 (3-seed mean)    MAE     4121 -0.0211   [-0.0226, -0.0196]   yes
NC4K     B5_full_last − B0 (3-seed mean)    Em      4121 +0.0526   [+0.0493, +0.0559]   yes
NC4K     B5_full_last − Exp.42 best         Sm      4121 +0.0412   [+0.0386, +0.0437]   yes
NC4K     B5_full_last − Exp.42 best         wFm     4121 +0.0722   [+0.0677, +0.0766]   yes
NC4K     B5_full_last − Exp.42 best         MAE     4121 -0.0154   [-0.0166, -0.0142]   yes
NC4K     B5_full_last − Exp.42 best         Em      4121 +0.0397   [+0.0367, +0.0427]   yes
CAMO     B5_full_weakbest − B0 (3-seed mean) Sm       250 +0.0708   [+0.0592, +0.0831]   yes
CAMO     B5_full_weakbest − B0 (3-seed mean) wFm      250 +0.1041   [+0.0874, +0.1216]   yes
CAMO     B5_full_weakbest − B0 (3-seed mean) MAE      250 -0.0309   [-0.0377, -0.0241]   yes
CAMO     B5_full_weakbest − B0 (3-seed mean) Em       250 +0.0599   [+0.0487, +0.0714]   yes
CAMO     B5_full_weakbest − Exp.42 best     Sm       250 +0.0472   [+0.0361, +0.0591]   yes
CAMO     B5_full_weakbest − Exp.42 best     wFm      250 +0.0771   [+0.0618, +0.0935]   yes
CAMO     B5_full_weakbest − Exp.42 best     MAE      250 -0.0219   [-0.0288, -0.0154]   yes
CAMO     B5_full_weakbest − Exp.42 best     Em       250 +0.0401   [+0.0296, +0.0511]   yes
COD10K   B5_full_weakbest − B0 (3-seed mean) Sm      2026 +0.0635   [+0.0594, +0.0677]   yes
COD10K   B5_full_weakbest − B0 (3-seed mean) wFm     2026 +0.1145   [+0.1069, +0.1222]   yes
COD10K   B5_full_weakbest − B0 (3-seed mean) MAE     2026 -0.0148   [-0.0165, -0.0132]   yes
COD10K   B5_full_weakbest − B0 (3-seed mean) Em      2026 +0.0574   [+0.0525, +0.0624]   yes
COD10K   B5_full_weakbest − Exp.42 best     Sm      2026 +0.0501   [+0.0464, +0.0539]   yes
COD10K   B5_full_weakbest − Exp.42 best     wFm     2026 +0.0919   [+0.0852, +0.0988]   yes
COD10K   B5_full_weakbest − Exp.42 best     MAE     2026 -0.0112   [-0.0125, -0.0100]   yes
COD10K   B5_full_weakbest − Exp.42 best     Em      2026 +0.0422   [+0.0379, +0.0466]   yes
NC4K     B5_full_weakbest − B0 (3-seed mean) Sm      4121 +0.0549   [+0.0521, +0.0578]   yes
NC4K     B5_full_weakbest − B0 (3-seed mean) wFm     4121 +0.0885   [+0.0838, +0.0932]   yes
NC4K     B5_full_weakbest − B0 (3-seed mean) MAE     4121 -0.0211   [-0.0226, -0.0196]   yes
NC4K     B5_full_weakbest − B0 (3-seed mean) Em      4121 +0.0526   [+0.0493, +0.0559]   yes
NC4K     B5_full_weakbest − Exp.42 best     Sm      4121 +0.0412   [+0.0386, +0.0437]   yes
NC4K     B5_full_weakbest − Exp.42 best     wFm     4121 +0.0722   [+0.0677, +0.0766]   yes
NC4K     B5_full_weakbest − Exp.42 best     MAE     4121 -0.0154   [-0.0166, -0.0142]   yes
NC4K     B5_full_weakbest − Exp.42 best     Em      4121 +0.0397   [+0.0367, +0.0427]   yes
```

B1 rule (design §5): beat honest B0 by >= 0.020 Sm (CI > 0) on >= 2 of 3 sets:
```
B1_camobest      meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B1_last          meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B1_weakbest      meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B2_robust_camobest meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B2_robust_last   meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B2_robust_weakbest meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B3_dsa_camobest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B3_dsa_last      meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B3_dsa_weakbest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_fac_camobest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_fac_last      meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_fac_weakbest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_rgb_camobest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_rgb_last      meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B4_rgb_weakbest  meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B5_full_camobest meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B5_full_last     meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
B5_full_weakbest meets on ['CAMO', 'COD10K', 'NC4K'] -> PASS
```

## Rung-to-rung contrasts (fixed last-epoch EMA checkpoints; paired bootstrap 10k, seed 0)

```
Dataset  Contrast                       Metric     N   Δ Mean   95% CI                 Excl 0?
CAMO     B2_robust − B1_plain           Sm       250 +0.0077   [+0.0045, +0.0112]   yes
CAMO     B2_robust − B1_plain           wFm      250 +0.0185   [+0.0134, +0.0242]   yes
CAMO     B2_robust − B1_plain           MAE      250 -0.0064   [-0.0080, -0.0048]   yes
CAMO     B2_robust − B1_plain           Em       250 +0.0143   [+0.0106, +0.0183]   yes
COD10K   B2_robust − B1_plain           Sm      2026 +0.0034   [+0.0020, +0.0049]   yes
COD10K   B2_robust − B1_plain           wFm     2026 +0.0094   [+0.0071, +0.0119]   yes
COD10K   B2_robust − B1_plain           MAE     2026 -0.0019   [-0.0024, -0.0014]   yes
COD10K   B2_robust − B1_plain           Em      2026 +0.0055   [+0.0039, +0.0072]   yes
NC4K     B2_robust − B1_plain           Sm      4121 +0.0048   [+0.0038, +0.0059]   yes
NC4K     B2_robust − B1_plain           wFm     4121 +0.0123   [+0.0106, +0.0141]   yes
NC4K     B2_robust − B1_plain           MAE     4121 -0.0037   [-0.0043, -0.0032]   yes
NC4K     B2_robust − B1_plain           Em      4121 +0.0086   [+0.0073, +0.0101]   yes
CAMO     B3_dsa − B2_robust             Sm       250 +0.0040   [+0.0010, +0.0073]   yes
CAMO     B3_dsa − B2_robust             wFm      250 +0.0063   [+0.0022, +0.0108]   yes
CAMO     B3_dsa − B2_robust             MAE      250 -0.0039   [-0.0055, -0.0025]   yes
CAMO     B3_dsa − B2_robust             Em       250 +0.0074   [+0.0039, +0.0115]   yes
COD10K   B3_dsa − B2_robust             Sm      2026 +0.0051   [+0.0038, +0.0065]   yes
COD10K   B3_dsa − B2_robust             wFm     2026 +0.0026   [+0.0006, +0.0046]   yes
COD10K   B3_dsa − B2_robust             MAE     2026 -0.0014   [-0.0016, -0.0011]   yes
COD10K   B3_dsa − B2_robust             Em      2026 +0.0072   [+0.0056, +0.0088]   yes
NC4K     B3_dsa − B2_robust             Sm      4121 +0.0048   [+0.0040, +0.0057]   yes
NC4K     B3_dsa − B2_robust             wFm     4121 +0.0051   [+0.0038, +0.0064]   yes
NC4K     B3_dsa − B2_robust             MAE     4121 -0.0028   [-0.0032, -0.0025]   yes
NC4K     B3_dsa − B2_robust             Em      4121 +0.0062   [+0.0052, +0.0074]   yes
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
```

Keep rule (>= +0.003 Sm, CI > 0, on >= 2 of 3 sets):
```
B2_robust vs B1_plain            meets on ['CAMO', 'COD10K', 'NC4K'] of 3 -> KEEP
B3_dsa vs B2_robust              meets on ['CAMO', 'COD10K', 'NC4K'] of 3 -> KEEP
B4_fac vs B3_dsa                 meets on none of 3 -> no gain
B5_full vs B4_fac                meets on ['CAMO', 'COD10K'] of 3 -> KEEP
B4_fac vs B4_rgb                 meets on none of 3 -> no gain
```

## A1 ALP audit (_alp_summary.json)

```
{
 "images": 4038,
 "skipped_no_seed": 11,
 "size": 896,
 "params": {
  "k": 32,
  "tau": 0.07,
  "alpha": 0.95,
  "iters": 50,
  "spatial_sigma": null
 },
 "heldout_scribble_acc_fg": 0.9763875307081356,
 "heldout_scribble_acc_bg": 0.9503171247357294,
 "heldout_scribble_bal_acc": 0.9633523277219325,
 "DIAGNOSTIC_uses_GT": {
  "mIoU_AMSP_vs_GT": 0.759730845942527,
  "mIoU_ALP_vs_GT": 0.337569410188199,
  "AMSP_error_rate_all": 0.023806769341546543,
  "AMSP_error_rate_where_sources_agree": 0.007369683829835547,
  "AMSP_error_rate_where_ALP_confidently_disagrees": 0.10427554879897577,
  "share_of_pixels_flagged": 0.14699863827240622,
  "share_of_AMSP_errors_flagged": 0.6438657618195547,
  "AUROC_disagreement_detects_AMSP_error": 0.8050399014782704
 }
}
```
