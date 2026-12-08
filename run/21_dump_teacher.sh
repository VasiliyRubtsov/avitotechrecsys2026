#!/bin/bash
# Score all train candidates with the 14 teachers (in-sample, as in the original t_v2) and average -> $W/teachers/t_v2.npy.
# Needs $W/runs/<name>/final.pt of all 14 (copy them onto one host first).
source $(dirname $0)/env.sh
T="tf_s101 tf_s102 tf_s103 tf_s104 tf_s105 tf_s106 tl_s201 tl_s202 tn_s301 tn_s302 tn_s303 tn_s304 tn_s305 tn_s306"
set -- $T; i=0
for g in 0 1 2 3; do sub=""; for k in 1 2 3 4; do [ $# -gt 0 ] && { sub="$sub $1"; shift; }; done
  [ -n "$sub" ] && ( step dump_g$g python src/dump_teacher.py $sub --out $W/teachers/part_g$g.npy --device cuda:$g ) &
done; wait
step dump_teacher python src/dump_teacher.py $T --out $W/teachers/t_v2.npy && say "TEACHER_DONE"
