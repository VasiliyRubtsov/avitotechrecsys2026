#!/bin/bash
# Train nets, two per GPU sharing one copy of the data.  usage: train_pairs.sh FEATDIR CONFIG "GPU name:seed name:seed" ...
# e.g. train_pairs.sh /root/work/feat configs/t_full.json "0 tf_s101:101 tf_s102:102" "1 tf_s103:103 tf_s104:104"
source $(dirname $0)/env.sh; FD=$1; CFG=$2; shift 2
for job in "$@"; do set -- $job; g=$1; shift
  ( export AVITO_FEAT=$FD CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    step train_${1%%:*} python src/train.py $CFG --jobs "$@" ) &
done; wait
