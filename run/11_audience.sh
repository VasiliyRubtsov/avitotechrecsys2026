#!/bin/bash
# 37 "item audience" columns (aud2 15, aud3 6, hau 6, hub 10). Needs only $W/flat + item embeddings; ~45 min on 128 cores, ~250 GB RAM.
# Deterministic. Scripts keep their original fixed paths (/root/kit, /root/work/prep, /root/work/s2feat) -> W must be /root/work.
source $(dirname $0)/env.sh
ln -sfn $REPO/src/aud /root/kit; mkdir -p $W/prep/{train,val,test} $W/s2feat
step aud2_raw env RAW_ONLY=1 python src/aud/aud2.py || exit 1
step aud2 python src/aud/aud2.py || exit 1
step aud3 python src/aud/aud3.py || exit 1
step hau python src/aud/hau.py || exit 1
step hub python src/aud/hub.py || exit 1
for s in train val test; do mkdir -p $W/feat/$s; for f in $W/s2feat/$s/*.npy; do ln -sfn $f $W/feat/$s/; done; done
say "AUDIENCE_DONE: $(ls $W/s2feat/test/*.npy | wc -l) columns"
