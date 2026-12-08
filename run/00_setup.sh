#!/bin/bash
# Python packages + competition data. Put the organisers' archive at /data/competition.zip (or set DATA to an unpacked copy:
# $DATA/{train,val,test}/..., sample_submission.parquet).
set -e; source $(dirname $0)/env.sh
pip install -q --root-user-action=ignore --break-system-packages polars pyarrow numpy scipy scikit-learn pandas lightgbm numba
apt-get install -y -qq pigz unzip >/dev/null 2>&1 || true
if [ ! -d $DATA/train ]; then
  mkdir -p /data/unz; unzip -q -o /data/competition.zip -d /data/unz
  d=$(dirname $(find /data/unz -maxdepth 4 -type d -name train | head -1)); mkdir -p $(dirname $DATA); rm -rf $DATA; mv $d $DATA
fi
ls $DATA; say "SETUP_DONE"
