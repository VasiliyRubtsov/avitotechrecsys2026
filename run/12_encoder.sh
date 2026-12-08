#!/bin/bash
# Trajectory encoder inputs enc_*: corpora (CPU) -> 4 encoders on 4 GPUs (all: val/test; w1,w2,w3: train day blocks) -> merge.
source $(dirname $0)/env.sh
step enc_tables python src/enc_corpus.py tables || exit 1
step enc_corpus python src/enc_corpus.py corpus all w1 w2 w3 || exit 1
( export CUDA_VISIBLE_DEVICES=${G0:-0}; step enc_all bash -c "python src/encoder.py train all && python src/encoder.py score all val && python src/encoder.py score all test && python src/encoder.py inputs val && python src/encoder.py inputs test" ) &
( export CUDA_VISIBLE_DEVICES=${G1:-1}; step enc_w1 bash -c "python src/encoder.py train w1 && python src/encoder.py score w1 train --days 20705 20708" ) &
( export CUDA_VISIBLE_DEVICES=${G2:-2}; step enc_w2 bash -c "python src/encoder.py train w2 && python src/encoder.py score w2 train --days 20708 20713" ) &
( export CUDA_VISIBLE_DEVICES=${G3:-3}; step enc_w3 bash -c "python src/encoder.py train w3 && python src/encoder.py score w3 train --days 20713 999999" ) &
wait
step enc_merge bash -c "python src/encoder.py merge train && python src/encoder.py inputs train" && say "ENCODER_DONE"
