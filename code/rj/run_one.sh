#!/bin/bash
# One Exp.44 ablation run on one GPU: train (with CAMO-test best per user rule) -> eval last/weakbest/camobest -> report.
# Usage: bash rj/run_one.sh <run_name> <gpu> <extra train.py args...>
cd /scratch/t25089/RJ/exp44_farnet/code
source /scratch/t25089/RJ/env/bin/activate
NAME=$1; G=$2; shift 2
export HF_HOME=/scratch/t25089/RJ/hf_cache CUDA_VISIBLE_DEVICES=$G
D=/scratch/t25089/RJ/data/TrainDataset; RS=/scratch/t25089/RJ/exp44_farnet/results; RUNS=/scratch/t25089/RJ/exp44_farnet/runs
echo "[$NAME] train on GPU $G $(date -u): $*"
[ -f $RUNS/$NAME/ema_last.pth ] || python -u train.py --img_dir $D/Imgs --scribble_dir $D/Scribble --pseudo_dir $D/AMSP_Mask --seed 0 \
   --out $RUNS/$NAME --camo_val_root /scratch/t25089/RJ/data/TestDataset/CAMO "$@" > $RS/$NAME.log 2>&1 || { echo "${NAME}_TRAIN_FAILED"; exit 1; }
echo "[$NAME] eval $(date -u)"
for k in last weakbest camobest; do for d in CAMO COD10K NC4K; do
  [ -f $RS/per_image_${NAME}_${k}_$d.csv ] || python -u rj/eval_exp44.py --ckpt $RUNS/$NAME/ema_$k.pth --tag ${NAME}_$k --dataset $d --out $RS >> $RS/${NAME}_eval.log 2>&1 || echo "EVAL_FAILED ${NAME}_$k $d"
done; done
python rj/report_exp44.py && echo "${NAME}_DONE $(date -u)"
