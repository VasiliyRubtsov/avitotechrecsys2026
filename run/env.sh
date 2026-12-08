# common environment for all stages (paths can be overridden before sourcing)
export REPO=${REPO:-/root/final_repo} DATA=${DATA:-/data/competition} W=${W:-/root/work}
export AVITO_DATA=$DATA AVITO_FLAT=$W/flat AVITO_FEAT=$W/feat AVITO_RUNS=$W/runs AVITO_EXPLORE=$W/explore/p_random.npy
export FEAT_THREADS=${FEAT_THREADS:-48} EXPLORE_THREADS=${EXPLORE_THREADS:-40} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p $W/logs $W/flat $W/feat $W/runs $W/explore $W/teachers
cd $REPO
say(){ echo "$(date -u +%F' '%T) $*" | tee -a $W/logs/pipeline.log; }
step(){ local n=$1; shift; [ -f $W/logs/$n.done ] && { say "skip $n"; return 0; }; say "start $n"; local t=$(date +%s)
        if "$@" > $W/logs/$n.log 2>&1; then touch $W/logs/$n.done; say "done $n ($(( ($(date +%s)-t)/60 )) min)"; else say "FAILED $n (see $W/logs/$n.log)"; return 1; fi; }
