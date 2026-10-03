#!/bin/bash
# Evaluate a run's periodic EMA checkpoints (ema_epNNN.pth) on the 3 test sets, then the weak-score / test-Sm
# rank correlation (design §5: evidence for or against label-free checkpoint selection).
# Usage: bash rj/run_corr.sh <run> <gpu>
cd /scratch/t25089/RJ/exp44_farnet/code
source /scratch/t25089/RJ/env/bin/activate
NAME=$1; export HF_HOME=/scratch/t25089/RJ/hf_cache CUDA_VISIBLE_DEVICES=$2
RUNS=/scratch/t25089/RJ/exp44_farnet/runs; C=/scratch/t25089/RJ/exp44_farnet/results/corr; mkdir -p $C
for ck in $RUNS/$NAME/ema_ep*.pth; do
  e=$(basename $ck .pth | sed 's/ema_//'); for d in CAMO COD10K NC4K; do
    [ -f $C/per_image_${NAME}_${e}_$d.csv ] || python -u rj/eval_exp44.py --ckpt $ck --tag ${NAME}_$e --dataset $d --out $C >> $C/${NAME}_eval.log 2>&1 || echo "EVAL_FAILED ${NAME}_$e $d"
  done
done
python rj/corr_exp44.py $NAME && echo "CORR_${NAME}_DONE $(date -u)"
