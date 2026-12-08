#!/bin/bash
# Teacher t_v2 = mean of 14 click-label nets (d=128, 10 epochs, base feature folder): tf_s101..106 (t_full), tl_s201,202 (t_light),
# tn_s301..306 (t_full_n). One wave on 8 GPUs (~2.5 h): HOST=a runs tf + tl, HOST=b runs tn (+ GPU 3 free for the encoder).
source $(dirname $0)/env.sh
case ${HOST:-a} in
  a) bash run/train_pairs.sh $W/feat configs/t_full.json "0 tf_s101:101 tf_s102:102" "1 tf_s103:103 tf_s104:104" "2 tf_s105:105 tf_s106:106" &
     bash run/train_pairs.sh $W/feat configs/t_light.json "3 tl_s201:201 tl_s202:202" & ;;
  b) bash run/train_pairs.sh $W/feat configs/t_full_n.json "0 tn_s301:301 tn_s302:302" "1 tn_s303:303 tn_s304:304" "2 tn_s305:305 tn_s306:306" & ;;
esac
wait; say "TEACHERS_${HOST:-a}_DONE"
