#!/bin/bash
# Fine-tune every student on the labelled val days, 5 user folds x 3 seeds (out-of-fold val scores, fold-mean test scores):
# ft24 = 4 epochs on 24.09 only, fte2 = 2 epochs on both days.  usage: 40_finetune.sh name name ...  (spread over 4 GPUs)
source $(dirname $0)/env.sh; export AVITO_FEAT=$W/feat_hz32 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
N=("$@"); for g in 0 1 2 3; do
  ( for ((i=g; i<${#N[@]}; i+=4)); do n=${N[$i]}
      CUDA_VISIBLE_DEVICES=$g step ft24_$n python src/finetune.py $n --tag ft24 --train_days 20720 20721
      CUDA_VISIBLE_DEVICES=$g step fte2_$n python src/finetune.py $n --tag fte2 --epochs 2
    done ) &
done; wait; say "FINETUNE_DONE"
