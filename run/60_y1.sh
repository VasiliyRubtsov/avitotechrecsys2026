#!/bin/bash
# Second model family ("y1"): its own students (d384, 4 layers, history up to 256, distilled from t_v2) -> one epoch on clicks with
# the 37 audience columns + 16 extra inputs ("click step", 2 seeds per student) -> val fine-tune (5 user folds x 4 seeds) ->
# z-mean of 24 predictions -> $W/stage2/{val,test}.npy.  One 4-GPU host, ~2.5 h.  Needs: run/10, 11, 12 done, teacher t_v2.
# The scripts keep their original fixed layout: cwd /root/work, /root/kit (kit.py + val_fold.npy), /root/work/p_random.npy.
source $(dirname $0)/env.sh
ln -sfn $REPO/src/aud /root/kit; cp $REPO/src/y1/*.py $W/; ln -sfn $W/explore/p_random.npy $W/p_random.npy; cd $W
step y1_prep python prep.py fit train val test || exit 1
step y1_all4 python -c "
import numpy as np
for s in ('train','val','test'):
    P=f'/root/work/prep/{s}/extra_'; np.save(P+'all4.npy', np.concatenate([np.load(P+k+'.npy') for k in ('aud2','aud3','hau','hub')],1))" || exit 1
C="--frac 1 --distill 1.0 --lr 5e-4 --hcap 256 --d 384 --L 4 --mcap 200 --save_pred 1"
( CUDA_VISIBLE_DEVICES=0 step y1_s37 python y1.py --name g1d0_bigh256_s37 $C --drop 0 --epochs 5 --seed 37 ) &
( CUDA_VISIBLE_DEVICES=1 step y1_s32 python y1.py --name g3d0_bigh256_s32 $C --drop 0 --epochs 5 --seed 32 ) &
( CUDA_VISIBLE_DEVICES=2 step y1_s11 python y1.py --name g1_bigh256_s11 $C --drop 0.1 --epochs 6 --seed 11 ) &
wait
A=tj2_fc_d,tj2_fc_has,tj2_fc_lgap,tj2_mn_d,tj2_mx_d,tj2_n48,tj2_pmn_d,tj2_pmx_d,tj2_up_share,it_hist_et5_luo,it_hist_et6_luo,it_hist_et7_luo,it_hist_et8_luo,it_hist_et9_luo,it_hist_et10_luo,xp_imp
click(){ CUDA_VISIBLE_DEVICES=$1 step y1_$2 python y1.py --name $2 --init runs/$3/ema.pt --init_arch 1 --drop 0 --frac 1 --rand_only 0 \
         --epochs 1 --lr 5e-5 --feats_ft $A --loss xs --extra all4 --seed $4 --save_pred 1 --workers 12; }
( click 0 p_faxall4_s37 g1d0_bigh256_s37 0;   click 0 p_faxall4_s11_b g1_bigh256_s11 108 ) &
( click 1 p_faxall4_s37_b g1d0_bigh256_s37 104 ) &
( click 2 p_faxall4_s32 g3d0_bigh256_s32 0;   click 2 p_faxall4_s32_b g3d0_bigh256_s32 105 ) &
( click 3 p_faxall4_s11 g1_bigh256_s11 0 ) &
wait
M="p_faxall4_s37 p_faxall4_s32 p_faxall4_s11 p_faxall4_s37_b p_faxall4_s32_b p_faxall4_s11_b"; g=0
for n in $M; do
  ( for k in 0 1 2 3; do pre=ftnd$([ $k = 0 ] || echo $((k+1)))_
      CUDA_VISIBLE_DEVICES=$g step y1_${pre}$n python finetune.py --ckpt runs/$n/ema.pt --name ${pre}$n --lr 5e-5 --epochs 4 --drop 0.1 --seed $k
    done ) &
  g=$(( (g+1) % 4 ))
done; wait
step y1_ens python ensft.py stage2 ftnd_,ftnd2_,ftnd3_,ftnd4_ $M && say "Y1_DONE"
