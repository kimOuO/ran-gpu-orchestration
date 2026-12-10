#!/bin/bash
# run_p217_v1.sh（12-06 新增，[8a1fe1·c39cc8]；P217 評估段）：用法 run_p217_v1.sh <card1|card2> <方法:窗:ρ:種子> …
#   評估段（STAGE=eval；SCEN=eval_median_main_c16_1201b 只供 C／DUR／TDD 解析，流量由 SCHED3／INF3 覆寫為 madrid_1203e 的評估窗）。全部參數依 P214 凍結，表與估計器沿用調整段。
#   方法：ours＝st1＋ours3e、m4、表 m4；wvo＝Weaver d200＋ours3e（表 W2v8，限卡 2）；wv60＝Weaver 原樣 decr 60＋all（限卡 2）；gcg＝GPUColo gcG Lref 75（holdz:20）；
#         cor＝Corun cbatch 288（holdz:20）；yyro＝YinYangRAN ε0.05＋ours3e（表 W2）；yyr＝YinYangRAN ε0.05 原樣（all）。
#   窗：bB＝eval_busyB、m2＝eval_median2。ρ：r05／r0625／r075／r1。種子：s2／s3／s4／sync。chain A、DUR 3590。
#   每個（方法, 窗）在本卡第一次正式輪前先 300 s 煙霧（評估窗前 300 s，只看能否跑）；失敗判準同 P211：rc≠0、缺 _sum／_ctl、缺 RESV3E OK、有 ABORT／JOBMISSING／Traceback → 失敗，寫進度檔，該方法在本卡其餘輪跳過。
#   停止：建立 STOP_P217_<卡>（目前一輪跑完才停）。SM 讀數由 dcgmwatch_v1.sh 自動記錄。評估段結果只計算入檔，不調任何東西。
ulimit -v 8000000; export OPENBLAS_NUM_THREADS=1
V=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2; S=${V%/v2}; E=/home/mitlab/stress_test/kubeflow/standalone/external_1127; T=$V/tab; cd $V
PROG=/home/mitlab/stress_test/kubeflow/hotpatch_gpu_allocator/方案B_進度.md; LANE=$1; shift
case $LANE in
  card2) C=GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84; MF=$E/MAIN_USES_CARD2; WF=$E/WEAVER_TRACK_ON_CARD2;;
  card1) C=GPU-29ffee3e-bee4-e341-917a-fe7e43e977af; MF=$E/MAIN_USES_CARD1; WF=$E/.p203_card1_no_weaver_flag;;
  *) echo "用法 card1|card2"; exit 2;;
esac
LOG=$V/run_p217_$LANE.log; STOPF=$V/STOP_P217_$LANE
say(){ echo "$(date '+%F %T') $*" >> $LOG; }
prog(){ echo "[8a1fe1·c39cc8] $(date '+%m-%d %H:%M') P217 評估段 $LANE：$*" >> "$PROG"; }
only_mps(){ local o; o=$(nvidia-smi --query-compute-apps=gpu_uuid,process_name --format=csv,noheader 2>/dev/null | grep $C | grep -v nvidia-cuda-mps-server); [ -z "$o" ]; }
pj(){ python3 -B -c "import json,sys;d=json.load(open(sys.argv[1]));print(d$2)" "$1"; }
say "開始 PID $$ 輪數 $#"; t0=$(date +%s)
grep -q MKEVAL_DONE $V/mkeval_p217.log 2>/dev/null || { say "評估段檔案未產生完成（mkeval_p217.log 無 MKEVAL_DONE）"; prog "評估段檔案未完成，停"; exit 3; }
MI=$(python3 -c "print(f'{float(\"$(pj $T/gcid_sp_tdd2_iso.json "['m']")\"):.8f}')"); FFU=$(pj $T/ffdemand_fix.json "['ffu']")
while :; do
  if [ ! -e $MF ] && [ ! -e $WF ] && only_mps; then
    if ( set -o noclobber; echo "$(date '+%F %T') run_p217 PID $$" > $MF ) 2>/dev/null; then break; fi; fi
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { say "GIVEUP 等卡超過 4 小時"; prog "等卡超時，停"; exit 4; }; sleep 30
done
trap 'rm -f $MF' EXIT; trap 'exit 143' TERM INT HUP
say "取得 $LANE"
export STAGE=eval SYNCMODE=block INFPICK=batch GPU_UUID=$C CHAIN=1 CHAINW=1 SCEN=eval_median_main_c16_1201b
win(){ case $1 in bB) echo eval_busyB;; m2) echo eval_median2;; *) return 1;; esac; }
cfg(){ local W=$2_main_c16_1203e; M=1; QS=; case $1 in
  ours) RS=run_v3ec.sh; L1=traj:st1_${W}_t1; POL=ours3e; CA="--tab $T/tab_W2_sp_tdd2_c16_m4.json --rwin 1000"; M=4;;
  wvo)  RS=run_v3ewc.sh; L1=traj:wv8_${W}_d200; POL=ours3e; CA="--tab $T/tab_W2v8_sp_tdd2_c16.json --rwin 1000";;
  wv60) RS=run_v3ewc.sh; L1=traj:wv8_${W}_d60; POL=all; CA=;;
  gcg)  RS=run_v3ec.sh; L1=holdz:20; POL=gpucoloF; CA="--lref 75 --m $MI --ffu $FFU"; QS="beam:5 lstm64:60 qoe:60";;
  cor)  RS=run_v3ec.sh; L1=holdz:20; POL=corunK; CA="--tab $T/tab_Corun_orig_sp_tdd2_c16.json --ckey hold:20 --cbatch 288";;
  yyro) RS=run_v3ec.sh; L1=traj:yyr_v3_${W}_lite_d1_e005; POL=ours3e; CA="--tab $T/tab_W2_sp_tdd2_c16.json --rwin 1000";;
  yyr)  RS=run_v3ec.sh; L1=traj:yyr_v3_${W}_lite_d1_e005; POL=all; CA=;;
  *) return 1;; esac; }
jbf(){ local r; case $1 in r05) r=0.5_T648.2;; r0625) r=0.625_T518.6;; r075) r=0.75_T432.1;; r1) r=1_T324.1;; *) return 1;; esac; echo $V/jobs/jobs_c16_f05_p217_rho${r}_D3590_$2.json; }
go1(){ local n=$1 jb=$2 du=$3; [ -n "$QS" ] && export QSMAP="$QS" || unset QSMAP
  say "START $n $RS $L1 $POL MICRO=$M SCHED3=$(basename $SCHED3) CTLARGS=$CA $(basename $jb)"
  SCHED3=$SCHED3 INF3=$INF3 MICRO=$M CTLARGS="$CA" JOBS=$jb DUR=$du nice -n 19 $V/$RS $n $L1 $POL > $V/out/$n.runlog 2>&1; RC=$?
  ng=$(grep -l Traceback $V/out/${n}_wlog_* 2>/dev/null | wc -l)
  if [ $RC = 0 ] && [ -s $V/out/${n}_sum.json ] && [ -s $V/out/${n}_ctl.json ] && grep -qE "^RESV3E .*OK SERVE" $V/out/$n.runlog && ! grep -qE "ABORT|JOBMISSING" $V/out/$n.runlog && [ $ng = 0 ]; then return 0; fi
  say "失敗 $n rc $RC sum $( [ -s $V/out/${n}_sum.json ] && echo 有 || echo 無) Traceback $ng $(grep -E 'ABORT|JOBMISSING|ab |拒' $V/out/$n.runlog | head -1 | cut -c1-200)"; prog "$n 失敗（rc $RC；輸出或 RESV3E 缺漏），$1 所屬方法在本卡其餘輪跳過"; return 1; }
declare -A SM BAD
for q in "$@"; do
  IFS=: read -r m w r sd <<< "$q"; W=$(win $w) || { say "未知窗 $q"; continue; }
  [ $m = wvo -o $m = wv60 ] && [ $LANE != card2 ] && { say "Weaver 限卡 2，略過 $q"; prog "Weaver 限卡 2，$q 未跑"; continue; }
  cfg $m $W || { say "未知方法 $q"; continue; }; jb=$(jbf $r $sd) || { say "未知 ρ $q"; continue; }
  [ -s "$jb" ] || { say "缺作業檔 $jb"; prog "缺作業檔 $(basename $jb)，停"; exit 3; }
  SCHED3=$S/madrid_1203e/sched_${W}_main_c16.txt; INF3=$V/inf/${W}_main_c16_1203e_c16.npz
  [ -e $STOPF ] && { say "見 STOP 檔"; prog "見 STOP 檔，停"; exit 0; }
  [ "${BAD[$m]}" = 1 ] && { say "SKIP $q（方法已失敗）"; continue; }
  if [ "${SM[$m:$w]}" != 1 ]; then go1 E217SMK_${w}_$m $V/jobs/jobs_smoke_p198_T100_D300.json 300 && { SM[$m:$w]=1; prog "煙霧 $m $w 通過"; say "煙霧 $m $w 通過"; } || { BAD[$m]=1; prog "煙霧 $m $w 沒過，該方法本卡跳過"; continue; }; fi
  n=E217_${w}_${r}_${m}_$sd
  [ -s $V/out/${n}_sum.json ] && { say "SKIP $n 已有"; continue; }
  prog "$n 開始"; if go1 $n $jb 3590; then nice -n 19 python3 -B $V/fresh_v1.py $n $jb 3590 >> $V/out/$n.runlog 2>&1; [ -s $V/out/${n}_fresh.json ] || { say "fresh 缺 $n"; prog "$n 指標檔缺"; }; prog "$n 完成"; say "END $n"; else BAD[$m]=1; fi
done
say "ALLDONE $LANE"; rm -f $MF; trap - EXIT; touch $V/P217_DONE_$LANE; prog "本卡評估段輪表跑完，放回旗標"
if [ -e $V/P217_DONE_card1 ] && [ -e $V/P217_DONE_card2 ] && ( set -o noclobber; echo $$ > $V/.p217_final ) 2>/dev/null; then echo "[8a1fe1·c39cc8] $(date '+%m-%d %H:%M') P217 評估段完成、兩卡空閒" >> "$PROG"; fi
