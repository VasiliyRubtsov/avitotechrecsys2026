#!/bin/bash
# Students: recipe configs/s_h_aud.json (view H: 34 base inputs + 37 audience columns + 3 presence flags, distilled from t_v2 with
# weight 0.5, 10 epochs), feature folder hz32. Two nets per GPU, ~4.5 h.  usage: HOST=a|b|c|d 30_students.sh
source $(dirname $0)/env.sh
case ${HOST:-a} in
  a) J=("0 ha_s901:901 ha_s902:902" "1 ha_s903:903 ha_s904:904" "2 ha_s905:905 ha_s906:906" "3 ha_s907:907 ha_s908:908");;
  b) J=("0 ha_s911:911 ha_s912:912" "1 ha_s913:913 ha_s914:914" "2 ha_s915:915 ha_s916:916" "3 ha_s917:917 ha_s918:918");;
  c) J=("0 ha_s961:961 ha_s962:962" "1 ha_s963:963 ha_s964:964" "2 ha_s965:965 ha_s966:966" "3 ha_s967:967 ha_s968:968");;
  d) J=("0 ha_s971:971 ha_s972:972" "1 ha_s973:973 ha_s974:974" "2 ha_s975:975 ha_s976:976" "3 ha_s977:977 ha_s978:978");;
esac
bash run/train_pairs.sh $W/feat_hz32 configs/s_h_aud.json "${J[@]}"; say "STUDENTS_${HOST:-a}_DONE"
