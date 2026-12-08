#!/bin/bash
# Train-side variant "hz32": future pool 1/32 of train feeds, per-feed horizon U(0, 96 h) (POOL_HZ=1), seed 7 (verified against the
# original hz_feed.npy). Run after ALL base train columns exist (incl. enc_* and the audience columns). -> $W/feat_hz32
source $(dirname $0)/env.sh
D=$W/feat_hz32; mkdir -p $D/train; for s in val test; do ln -sfn $W/feat/$s $D/$s; done
export AVITO_FEAT=$D POOL_HZ=1 POOL_THIN=32 POOL_SEED=7 POOL_SPLITS=train
step hz32_traj python src/feats_traj.py train --thin 32 --no2 || exit 1
step hz32_aftp python src/feats_pop.py counts_after_pool || exit 1
for f in $W/feat/train/*.npy; do [ -e $D/train/$(basename $f) ] || ln -s $(readlink -f $f) $D/train/; done
say "HZ32_DONE: $(find $D/train -type f | wc -l) own files"
