#!/bin/bash
# CPU features (base folder $W/feat, train "future pool" thinned 1/55, seed 7) + random-order model (explore). ~2 h on 128+ cores.
source $(dirname $0)/env.sh
step flatten python src/flatten.py --data $DATA --out $W/flat --threads 64 || exit 1
step explore python src/explore.py &
( step counts python src/feats_pop.py counts && step counts_time python src/feats_pop.py counts_time ) &
step exposure python src/feats_pop.py exposure &
step covis python src/feats_pop.py covis &
( step traj_eval python src/feats_traj.py eval && step dens_eval python src/feats_traj.py dens_eval \
  && step traj_train python src/feats_traj.py train --thin 55 ) &
step aftp python src/feats_pop.py counts_after_pool &
wait
n=$(ls $W/logs/{explore,counts,counts_time,exposure,covis,traj_eval,dens_eval,traj_train,aftp}.done 2>/dev/null | wc -l)
[ $n = 9 ] && say "FEATURES_DONE" || { say "FEATURES_FAILED ($n/9)"; exit 1; }
