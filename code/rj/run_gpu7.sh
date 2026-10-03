#!/bin/bash
# Exp.44 on GPU 7, following the design's test plan (§5): A1 ALP + audit -> A2 timing (50 steps) -> B1 plain (30 epochs,
# + CAMO-test MAE best per user rule) -> eval (last / weakbest / camobest) -> report with the B1 go/no-go rule.
cd /scratch/t25089/RJ/exp44_farnet/code
source /scratch/t25089/RJ/env/bin/activate
export HF_HOME=/scratch/t25089/RJ/hf_cache CUDA_VISIBLE_DEVICES=7
D=/scratch/t25089/RJ/data/TrainDataset; ALP=$D/ALP_exp44; RS=/scratch/t25089/RJ/exp44_farnet/results; RUNS=/scratch/t25089/RJ/exp44_farnet/runs
mkdir -p $RS $RUNS
C="--img_dir $D/Imgs --scribble_dir $D/Scribble --pseudo_dir $D/AMSP_Mask --seed 0"
CAMO="--camo_val_root /scratch/t25089/RJ/data/TestDataset/CAMO"
echo "[A1] $(date -u)"
[ -f $ALP/_alp_summary.json ] || python -u tools/precompute_alp.py --img_dir $D/Imgs --scribble_dir $D/Scribble --out $ALP \
   --pseudo_dir $D/AMSP_Mask --gt_dir $D/GT > $RS/A1_alp.log 2>&1 || { echo A1_FAILED; exit 1; }
echo "[A2] $(date -u)"
[ -f $RUNS/A2_timing/log.csv ] || python -u train.py $C --alp_dir $ALP --out $RUNS/A2_timing --max_steps 50 > $RS/A2_timing.log 2>&1 || { echo A2_FAILED; exit 1; }
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n 8p >> $RS/A2_timing.log
echo "[B1] $(date -u)"
[ -f $RUNS/B1_plain/ema_last.pth ] || python -u train.py $C --out $RUNS/B1_plain --no_alp --q 0 --rho 0 --w_fac 0 --w_zoom 0 $CAMO \
   > $RS/B1_plain.log 2>&1 || { echo B1_FAILED; exit 1; }
echo "[eval] $(date -u)"
for k in last weakbest camobest; do for d in CAMO COD10K NC4K; do
  [ -f $RS/per_image_B1_$k\_$d.csv ] || python -u rj/eval_exp44.py --ckpt $RUNS/B1_plain/ema_$k.pth --tag B1_$k --dataset $d --out $RS >> $RS/B1_eval.log 2>&1 || echo "EVAL_FAILED B1_$k $d"
done; done
python rj/report_exp44.py && echo "EXP44_GPU7_DONE $(date -u)"
