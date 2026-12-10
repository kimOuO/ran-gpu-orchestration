#!/bin/bash
# tune_p226_v1.sh（12-09 新增，[8a1fe1·c39cc8]；P226 (3)；由 tune_p225_v1.sh 改寫）：P214 現行設定下的第二層排序／回填消融，負載 1、P224 作業檔 s5、調整段 tune_median、st1＋m4＋m4 表、rwin 1000。只換第二層策略：ours3eb＝EDF＋回填；ours3r＝所需速度排序＋回填。對照 P224_base_s5（ours3e＝EDF、不回填）。只用 card1。
ulimit -v 8000000; export OPENBLAS_NUM_THREADS=1
V=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2; E=/home/mitlab/stress_test/kubeflow/standalone/external_1127; T=$V/tab; cd $V
PROG=/home/mitlab/stress_test/kubeflow/hotpatch_gpu_allocator/方案B_進度.md; LANE=$1
case $LANE in
  card2) C=GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84; MF=$E/MAIN_USES_CARD2; SD=5;;
  card1) C=GPU-29ffee3e-bee4-e341-917a-fe7e43e977af; MF=$E/MAIN_USES_CARD1; SD=5;;
  *) echo "用法 card1|card2"; exit 2;;
esac
LOG=$V/tune_p226_$LANE.log; STOPF=$V/STOP_P226_$LANE
say(){ echo "$(date '+%F %T') $*" >> $LOG; }
prog(){ echo "[8a1fe1·c39cc8] $(date '+%m-%d %H:%M') P226 $LANE：$*" >> "$PROG"; }
only_mps(){ local o; o=$(nvidia-smi --query-compute-apps=gpu_uuid,process_name --format=csv,noheader 2>/dev/null | grep $C | grep -v nvidia-cuda-mps-server); [ -z "$o" ]; }
say "開始 PID $$"
until [ ! -e $MF ] && only_mps && ( set -o noclobber; echo "$(date '+%F %T') tune_p226 PID $$（P226）" > $MF ) 2>/dev/null; do sleep 30; done
trap 'rm -f $MF' EXIT; trap 'exit 143' TERM INT HUP
say "取得 $LANE"
export STAGE=tune SYNCMODE=block INFPICK=batch GPU_UUID=$C CHAIN=1 CHAINW=1 MICRO=4 SCEN=tune_median_main_c16_1201b
L1=traj:st1_tune_median_main_c16_t1; JB=$V/jobs/jobs_c16_f05_p224_rho0.5_T648.2_D3590_s$SD.json; L1B=traj:st1_tune_median_main_c16_t1; TB="--tab $T/tab_W2_sp_tdd2_c16_m4.json"
run1(){ local n=$1 rs=$2 ca=$3 jb=$4 du=$5 L1=${6:-$L1} POL=${7:-ours3e}
  [ -e $STOPF ] && { say "見 STOP 檔（$n 前）"; prog "見 STOP 檔，停"; exit 0; }; [ -s $V/out/${n}_sum.json ] && { say "SKIP $n 已有"; return 0; }
  say "START $n $rs CTLARGS=$ca JOBS=$jb"; prog "$n 開始"
  CTLARGS="$ca" JOBS=$jb DUR=$du nice -n 19 $V/$rs $n $L1 $POL > $V/out/$n.runlog 2>&1; RC=$?
  nice -n 19 python3 -B $V/fresh_v1.py $n $jb $du >> $V/out/$n.runlog 2>&1
  grep -E "^(V3ERUN|RESV3E|JOBMISSING)|TIMEOUT|ABORT" $V/out/$n.runlog | cut -c1-900 >> $LOG; say "END $n rc $RC"; prog "$n 完成 rc $RC"; }
phy1(){ local n=$1; [ -e $STOPF ] && { say "見 STOP 檔（$n 前）"; exit 0; }; [ -s $V/out/${n}_ldpc.csv ] && { say "SKIP $n 已有"; return 0; }
  local S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121 W=/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119 CU=/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119
  local CUT=$V/cut/${n}_sched.txt; awk -v c=3590 '$1+0 < c*1e6' $V/st/sched_st1_tune_median_main_c16_t1.txt > $CUT; local T0=$(python3 -c "import time;print(time.time()+40)")
  say "START $n 只跑實體層（同 run_v3ec.sh 的實體層容器指令；無推論、無訓練）"; prog "$n 開始"
  timeout 3800 docker run --rm --ipc=host --gpus "device=$C" -v /run/nvidia-mps/$C:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps -e CUDA_MPS_CLIENT_PRIORITY=0 \
    -v $CU/src/a_25.3.2:/opt/nvidia/cuBB -v $W:/w -v $S:/s -w /opt/nvidia/cuBB/build.x86_64 --entrypoint /bin/bash nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb \
    -c "/s/v2/hp/bin/ldpc_slot_hp --mode trace --rate 0.67 --maxcw 640 --sched /s/v2/cut/${n}_sched.txt --smset 16,24,32,48,64 --t0 $T0 --out /s/v2/out/${n}_ldpc.csv" > $V/out/$n.runlog 2>&1; RC=$?
  say "END $n rc $RC rows $(($(wc -l < $V/out/${n}_ldpc.csv 2>/dev/null || echo 1)-1))"; prog "$n 完成 rc $RC"; }
case $LANE in
  card1) run1 P226_o3eb_s$SD run_v3ec.sh "$TB --rwin 1000" $JB 3590 $L1 ours3eb
         run1 P226_o3r_s$SD run_v3ec.sh "$TB --rwin 1000" $JB 3590 $L1 ours3r;;
  *) echo "只用 card1"; exit 2;;
esac
say "ALLDONE $LANE"; prog "佇列跑完，放回旗標"; rm -f $MF; trap - EXIT
