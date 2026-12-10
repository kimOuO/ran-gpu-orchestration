#!/bin/bash
# eucal_1201b.sh（11-30 新增，[8a1fe1·c39cc8]，P150／P151；由 eucal_v2.sh 的 train／gen 兩段改寫，原檔未動；eunoia_pred_v2.py 程式不改）：
#   Eunoia 預測器在新 TDD（DDDSUUDDDD）、新調整段（madrid_1201b，2021-04-06 16:22:30 起 3600 s）上重訓與產生遮罩軌跡。
#   為什麼要重訓：特徵含「0.5 ms 格點在 10 ms 訊框內的位置」one-hot（eunoia_pred_v2.py TDD=20）；舊模型只見過 DDDSU 的 U 位置（每 2.5 ms：格點 0／5／10／15），
#   新 TDD 的 U 位置是 4／5／14／15，舊模型在新位置的輸入分布沒見過。
#   train（CPU，nice 19、BLAS 2 執行緒、taskset 30-31）：標籤＝v2/eu/e1tpc_v2.csv（GPU 實測的 TPC 遮罩延遲，與 TDD 無關，照用）；只用調整段 TRACE（P88，檔名必須含 _tune_ 且在 madrid_1201b/）
#          → v2/eu/model_1201b_tpc_b<bud>.npz（＋train_1201b_tpc_b<bud>.log）。預算清單 EU_BUDS 預設 "600 500 450 400 700"（＝eu_tags_v2.txt 現用的五個）。
#   gen  （CPU）：對 GEN_TRACE（預設＝TRACE；評估段檔也可，gen 只是套用已訓練好的模型、不訓練）產生遮罩軌跡，lead 0.5 ms、--mul c；
#          標籤名 <檔名去 sched_>_1201b_b<bud>l05，寫到 v2/eu/eu_tags_1201b_<段>.txt（不碰 eu_tags_v2.txt）。
# 用法：eucal_1201b.sh train ｜ eucal_1201b.sh gen [c，預設 16]    PLAN=1：只印指令
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; V=$S/v2
TRACE=${TRACE:-$S/madrid_1201b/sched_tune_median_main_c16.txt}; LAB=$V/eu/e1tpc_v2.csv; BUDS=${EU_BUDS:-600 500 450 400 700}
case $TRACE in $S/madrid_1201b/sched_*_tune_*|$S/madrid_1201b/sched_tune_*) ;; *) echo "EUCAL1201_ERROR TRACE 必須是 madrid_1201b/ 的調整段檔（P88）：$TRACE"; exit 2;; esac
X(){ if [ "$PLAN" = 1 ]; then echo "PLAN $*"; else "$@"; fi; }
PYC(){ X env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 taskset -c 30-31 bash -c "ulimit -v 8000000; cd $S && python3 -B v2/eunoia_pred_v2.py $*"; }
case $1 in
  train)
    [ -s $LAB ] && [ -s $TRACE ] || { echo "EUCAL1201_STOP 缺 $LAB 或 $TRACE"; exit 3; }
    for b in $BUDS; do M=$V/eu/model_1201b_tpc_b$b.npz; [ -s $M ] && { echo "EUCAL1201_SKIP 已有 $M"; continue; }
      PYC train --label $LAB --bud $b --trainsched $TRACE:${EU_MUL:-16} --out $M ${EU_TRAIN_ARGS} > $([ "$PLAN" = 1 ] && echo /dev/stdout || echo $V/eu/train_1201b_tpc_b$b.log) 2>&1 || { echo "EUCAL1201_STOP 訓練 b$b 失敗（看 eu/train_1201b_tpc_b$b.log）"; exit 3; }
      [ "$PLAN" = 1 ] || grep -h "TRAINFIT\|寫出" $V/eu/train_1201b_tpc_b$b.log | cut -c1-300; done; echo "EUCAL1201_TRAIN_OK";;
  gen)
    C=${2:-16}; GT=${GEN_TRACE:-$TRACE}; [ -s "$GT" ] || { echo "EUCAL1201_STOP 缺 $GT"; exit 3; }
    case $(basename $GT) in *_tune_*|sched_tune*) SEG=tune;; *_eval_*|sched_eval*) SEG=eval;; *) SEG=any;; esac
    B=$(basename $GT .txt); B=${B#sched_}; TF=$V/eu/eu_tags_1201b_$SEG.txt; [ "$PLAN" = 1 ] && TF=/dev/null
    for b in $BUDS; do T=${B}_1201b_b${b}l05; M=$V/eu/model_1201b_tpc_b$b.npz
      [ "$PLAN" = 1 ] || [ -s $M ] || { echo "EUCAL1201_STOP 缺 $M（先跑 train）"; exit 3; }
      [ -s $V/trajEu/$T.json ] || PYC gen $GT --tag $T --model $M --bud $b --label $LAB --lead 0.5 --mul $C > $([ "$PLAN" = 1 ] && echo /dev/stdout || echo $V/eu/gen_$T.log) 2>&1 || { echo "EUCAL1201_STOP gen $T 失敗（看 eu/gen_$T.log）"; exit 3; }
      grep -qx "$T" $TF 2>/dev/null || echo $T >> $TF; echo "EUCAL1201_TAG $T"; done; echo "EUCAL1201_GEN_OK $SEG";;
  *) sed -n 2,10p $0; exit 2;;
esac
