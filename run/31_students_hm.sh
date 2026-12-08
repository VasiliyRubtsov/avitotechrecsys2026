#!/bin/bash
# Variant students with the candidate<->history-event matching block (model.xb, ret_heads 4, slots 32): recipe s_h_aud_hm.json,
# ~5.6 h per pair.  usage: HOST=e|f 31_students_hm.sh
source $(dirname $0)/env.sh
case ${HOST:-e} in
  e) J=("0 hm_s981:981 hm_s982:982" "1 hm_s983:983 hm_s984:984" "2 hm_s985:985 hm_s986:986" "3 hm_s987:987 hm_s988:988");;
  f) J=("0 hm_s991:991 hm_s992:992" "1 hm_s993:993 hm_s994:994" "2 hm_s995:995 hm_s996:996" "3 hm_s997:997 hm_s998:998");;
esac
bash run/train_pairs.sh $W/feat_hz32 configs/s_h_aud_hm.json "${J[@]}"; say "STUDENTS_HM_${HOST:-e}_DONE"
