#!/bin/bash
# Variant students with the candidate<->history-event matching block (model.xb, ret_heads 4, slots 32): recipe s_h_aud_hm.json,
# ONE net per GPU (two do not fit into 32 GB), ~2.9 h.  usage: HOST=e|f 31_students_hm.sh
source $(dirname $0)/env.sh
case ${HOST:-e} in
  e) J=("0 hm_s981:981" "1 hm_s983:983" "2 hm_s985:985" "3 hm_s987:987");;
  f) J=("0 hm_s991:991" "1 hm_s993:993" "2 hm_s995:995" "3 hm_s997:997");;
esac
bash run/train_pairs.sh $W/feat_hz32 configs/s_h_aud_hm.json "${J[@]}"; say "STUDENTS_HM_${HOST:-e}_DONE"
