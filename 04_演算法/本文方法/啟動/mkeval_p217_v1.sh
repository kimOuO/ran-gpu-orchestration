#!/bin/bash
# mkeval_p217_v1.sh（12-06 新增，[8a1fe1·c39cc8]；P217 評估段檔案產生）：只在兩卡都沒在跑時執行（安靜規則）。全部沿用調整段的產生方法與參數，輸入只有 madrid_1203e 的排程檔與 ue npz（不讀 parquet、不讀任何結果）。
#   步驟 0 重現檢查：用同一指令重產調整段 st1 t1、Weaver d200、YYR ε0.05，與既有檔逐值比對（新名加 p217chk，不覆寫既有檔）；作業檔 ρ1 種子 1 重產比對。
#   步驟 1–6：推論計畫、st1、Weaver d200／d60、YYR ε0.05（估計器 v3A）、holdz:20 保留區、作業檔（種子 2：ρ0.5／0.625／0.75／1；種子 3、4：ρ0.625／1；--sync ρ1）。
ulimit -v 8000000; export OPENBLAS_NUM_THREADS=1
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; V=$S/v2; M=$S/madrid_1203e; cd $V; L=$V/mkeval_p217.log
say(){ echo "$(date '+%F %T') $*" | tee -a $L; }; die(){ say "失敗：$*"; exit 1; }
N="nice -n 19 python3 -B"
say "開始 PID $$"
# 0 重現檢查
T1=$S/madrid_1201b/sched_tune_median_main_c16.txt
[ -s traj/st1_p217chk_tune_median_main_c16_t1.npy ] || $N slottier_v1.py make $T1 st1_p217chk_tune_median_main_c16_t1 --tail 1 >> $L 2>&1 || die st1 重產
[ -s traj/wv8_tune_median_main_c16_p217chk_d200.npy ] || $N weaver_shape_v8.py shape $T1 --tag p217chk_d200 --thr 320 --decr 200 --hcap 32 --lead 3 --count all --lut ceil --lutsrc e8 >> $L 2>&1 || die Weaver 重產
[ -s traj/yyr_v3_p217chk_tune_median_main_c16_lite_d1_e005.npy ] || ( cd $S && $N yyr.py plan $T1 v2/yyr/sched_yyr_v3_p217chk_tune_median_main_c16_lite_d1_e005.txt yyr_v3_p217chk_tune_median_main_c16_lite_d1_e005 --est qnet:YYR/YYR_qnet_v3A_d1.npz --alg lite --eps 0.05 --r 0.5 --trajdir v2/traj --delta 1 ) >> $L 2>&1 || die YYR 重產
$N - <<'PY' >> $L 2>&1 || die "重現比對不相同"
import numpy as np, sys
pairs=[("st1_tune_median_main_c16_t1","st1_p217chk_tune_median_main_c16_t1"),("wv8_tune_median_main_c16_p187_d200","wv8_tune_median_main_c16_p217chk_d200"),("yyr_v3_tune_median_main_c16_lite_d1_e005","yyr_v3_p217chk_tune_median_main_c16_lite_d1_e005")]
bad=0
for a,b in pairs:
    x=np.load(f"traj/{a}.npy"); y=np.load(f"traj/{b}.npy"); ok=x.shape==y.shape and np.array_equal(x,y); bad+=not ok
    print("REPRO", a, "相同" if ok else f"不同 shape {x.shape} {y.shape} 相同比例 {float((x[:min(len(x),len(y))]==y[:min(len(x),len(y))]).mean()):.4f}")
sys.exit(1 if bad else 0)
PY
say "重現檢查通過（st1、Weaver d200、YYR ε0.05 逐值相同）"
EST="beam=48.3719,lstm64=0.6733,qoe=0.4084"; ESRC="est_v3_sp_tdd2.json 2026-12-01 21:27:14"
$N mkjobs_v3d.py --T beam=324.1,lstm64=324.1,qoe=324.1 --c 16 --dur 3590 --seed 1 --steps qoe=60 --est $EST --estsrc "$ESRC" --name jobs_c16_f05_p167_rho1_T324.1_D3590_s1.json >> $L 2>&1 || die "作業檔產生方法無法重現既有 ρ1 種子 1"
say "作業檔重現檢查通過"
# 1 推論計畫
$N mkinf_1203e_v1.py eval_busyB eval_median2 >> $L 2>&1 || die mkinf
for W in eval_busyB eval_median2; do SC=$M/sched_${W}_main_c16.txt
  # 2 st1
  [ -s traj/st1_${W}_main_c16_1203e_t1.npy ] || $N slottier_v1.py make $SC st1_${W}_main_c16_1203e_t1 --tail 1 >> $L 2>&1 || die "st1 $W"
  # 3 Weaver d200、d60（同調整段指令）
  for d in 200 60; do [ -s traj/wv8_${W}_main_c16_1203e_d$d.npy ] || $N weaver_shape_v8.py shape $SC --tag 1203e_d$d --thr 320 --decr $d --hcap 32 --lead 3 --count all --lut ceil --lutsrc e8 >> $L 2>&1 || die "Weaver $W d$d"; done
  # 4 YYR ε0.05（估計器 v3A，核對檔第五節）
  YN=yyr_v3_${W}_main_c16_1203e_lite_d1_e005
  [ -s traj/$YN.npy ] || ( cd $S && $N yyr.py plan $SC v2/yyr/sched_$YN.txt $YN --est qnet:YYR/YYR_qnet_v3A_d1.npz --alg lite --eps 0.05 --r 0.5 --trajdir v2/traj --delta 1 ) >> $L 2>&1 || die "YYR $W"
  # 5 holdz:20 保留區（gcG、Corun）
  $N mkplanz_v3.py make $SC 20 >> $L 2>&1 || die "holdz $W"
  say "$W 軌跡完成"
done
# 6 作業檔（W、B、est、步數同調整段 ρ 系列，只換種子）
for x in "0.5 648.2 2" "0.625 518.6 2" "0.75 432.1 2" "1 324.1 2" "0.625 518.6 3" "1 324.1 3" "0.625 518.6 4" "1 324.1 4"; do set -- $x
  $N mkjobs_v3d.py --T beam=$2,lstm64=$2,qoe=$2 --c 16 --dur 3590 --seed $3 --steps qoe=60 --est $EST --estsrc "$ESRC" --name jobs_c16_f05_p217_rho$1_T$2_D3590_s$3.json >> $L 2>&1 || die "jobs ρ$1 s$3"; done
$N mkjobs_v3d.py --T beam=324.1,lstm64=324.1,qoe=324.1 --c 16 --dur 3590 --sync --steps qoe=60 --est $EST --estsrc "$ESRC" --name jobs_c16_f05_p217_rho1_T324.1_D3590_sync.json >> $L 2>&1 || die "jobs sync"
say "MKEVAL_DONE"
