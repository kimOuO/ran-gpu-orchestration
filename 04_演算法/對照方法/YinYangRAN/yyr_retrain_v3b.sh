#!/bin/bash
# yyr_retrain_v3b.sh（12-02 00:0x，[8a1fe1·c39cc8]）：yyr_retrain_v3.sh 的複本，只差 lite 步驟的窗改由 LITEWINS 指定、預設只做調整段 tune_median tune_busy（評估段不讀；P155／階段三再產生 eval 窗軌跡：LITEWINS="eval_median eval_busy"）。
# yyr_retrain_v3.sh（12-01 新增，[8a1fe1·c39cc8]；P162 (2)③ 的 CPU 部分；本 session 只寫好，資料還沒有、沒有執行）
# 接在 yyr_dsall_v3.sh（GPU）之後：資料集 A3（static×all，新資料、新設定）→ 訓練估計器 → 與舊估計器（資料集 E：static×ours2、舊 TDD）比較所選份額 → 產生新資料四窗的正式 Lite 軌跡。
# 與 yyrprep_v2.sh 的差異：資料來源 Y3A_<窗>_all_s<L>（第二層 all）取代 ${P3}_yyrE_<L>（第二層 ours2）；資料集代號 v3A_d1（OURS=1 的對照組 v3O_d1）；
#   Lite 名稱 yyr_v3_<窗>_main_c16_lite_d1_e<ε>（不帶 _estv2E 尾碼＝正式）；其餘（yyr.py data／yyr_train.sh／κ 由留出閘門挑）不變。
# 用法：[WINS="tune_median tune_busy"] [EPS="0.1 0.05 0.02"] [PLAN=1] yyr_retrain_v3.sh data|train|cmpest|lite|all
#   data    yyr.py data → YYR/YYR_ds_v3A_d1.npz（有 Y3A_*_o3e_* 時另建 YYR_ds_v3O_d1.npz）
#   train   yyr_train.sh v3A_d1（pytorch 容器、只用 CPU、NVIDIA_VISIBLE_DEVICES=void、2 核、nice 19；約 3–6 分鐘 ◐）；有 v3O 也訓練
#   cmpest  yyr.py cmpest 在新調整段 tune_median 上比較：舊 v2E_d1 vs 新 v3A_d1（＋ v3O_d1 vs v3A_d1：只差第二層）；寫 YYR/cmpest_v3.txt
#   lite    以 v3A_d1 產生四窗（tune/eval × median/busy）× EPS 的 Lite 軌跡（yyr.py plan --alg lite --r 0.5；r 只是成本式參數，Lite 不用）
# 判讀（寫進報告）：cmpest「逐週期相同」高（≥90%）且平均份額差 ≤2 SM → 第二層換成 all 對估計器影響小；否則以 v3A 為正式估計器，並在差異表寫明。
# 規則：nice -n 19、ulimit -v 8000000、OMP 2 執行緒；不碰 GPU。
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; V=$S/v2; WINS=${WINS:-tune_median}; EPS=${EPS:-"0.1 0.05 0.02"}
X(){ if [ "$PLAN" = 1 ]; then echo "PLAN $*"; else "$@"; fi; }
PY(){ X nice -n 19 bash -c "ulimit -v 8000000; cd $S && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -B yyr.py $* --delta 1"; }
pairs(){ local p="" w L f; for w in $WINS; do for L in 16 24 32 48 64; do f=$V/out/Y3A_${w}_$1_s${L}_ldpc.csv; [ "$PLAN" = 1 ] || [ -s $f ] || return 1; p="$p $L:$f"; done; done; echo $p; }
TR=$S/madrid_1201b/sched_tune_median_main_c16.txt
step_data(){ local p; p=$(pairs all) || { echo "YRT3_STOP 缺 Y3A_*_all_* 的 ldpc.csv（先跑 yyr_dsall_v3.sh）"; return 3; }
  [ -s $S/YYR/YYR_ds_v3A_d1.npz ] && echo "YRT3_SKIP 已有 YYR_ds_v3A_d1.npz" || PY data YYR/YYR_ds_v3A_d1.npz $p || return 3
  if p=$(pairs o3e); then [ -s $S/YYR/YYR_ds_v3O_d1.npz ] || PY data YYR/YYR_ds_v3O_d1.npz $p; fi; echo YRT3_DATA_OK; }
step_train(){ local k; for k in v3A_d1 v3O_d1; do [ -s $S/YYR/YYR_ds_$k.npz ] || [ "$PLAN" = 1 ] || continue; [ -s $S/YYR/YYR_qnet_$k.npz ] && { echo "YRT3_SKIP 已有 YYR_qnet_$k.npz"; continue; }
  X bash -c "cd $S && YYR_CPUS=2 ./yyr_train.sh $k" || { echo "YRT3_STOP 估計器 $k 訓練或品質閘未過（看 YYR/YYR_train_$k.log）"; return 3; }; done; echo YRT3_TRAIN_OK; }
step_cmpest(){ local o=$S/YYR/cmpest_v3.txt
  { PY cmpest $TR qnet:YYR/YYR_qnet_v2E_d1.npz qnet:YYR/YYR_qnet_v3A_d1.npz --eps $(echo $EPS | tr ' ' ,)
    [ -s $S/YYR/YYR_qnet_v3O_d1.npz ] && PY cmpest $TR qnet:YYR/YYR_qnet_v3O_d1.npz qnet:YYR/YYR_qnet_v3A_d1.npz --eps $(echo $EPS | tr ' ' ,); } | tee -a $o
  echo "YRT3_CMPEST_OK（甲＝舊 v2E 或 v3O，乙＝v3A）→ $o"; }
step_lite(){ local w e n; for w in ${LITEWINS:-tune_median tune_busy}; do for e in $EPS; do n=yyr_v3_${w}_main_c16_lite_d1_e$(echo $e | tr -d .)
  [ -s $V/traj/$n.npy ] && { echo "YRT3_SKIP $n"; continue; }
  PY plan $S/madrid_1201b/sched_${w}_main_c16.txt v2/yyr/sched_$n.txt $n --est qnet:YYR/YYR_qnet_v3A_d1.npz --alg lite --eps $e --r 0.5 --trajdir v2/traj || return 3; done; done; echo YRT3_LITE_OK; }
case $1 in data) step_data;; train) step_train;; cmpest) step_cmpest;; lite) step_lite;; all) step_data && step_train && step_cmpest && step_lite;; *) sed -n 2,12p $0; exit 2;; esac
