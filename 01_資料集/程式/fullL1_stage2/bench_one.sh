#!/bin/bash
# P232 乙二 §3：跑一次 cubb_gpu_test_bench（原生指令，不經 measure.py；不下任何 MPS 指令、不改時脈）。
# GCFLAG= （空字串）時不用 Green Context，改用 --M 的 MPS 子情境 SM 上限（仍是 MPS client，不下 daemon 指令）
# 用法：bench_one.sh <yaml> <SM 數> <輸出 log>   旗標：-r 1（每 pattern 1 次）-w 10000 -u 3 -d 0 -m 1（graph）--g（PUSCH cell 合成一個物件）--U（只開 PUSCH 情境）-n（Green Context）--M <SM>
S=/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/stage2
Y=$1; G=$2; LOG=$3
ULIM=1 TMO=${TMO:-1200} $S/scripts/run_gpu2.sh p232b2_bench "/opt/nvidia/cuBB/build86/testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench -i $Y -r 1 -w ${DLY:-10000} -u 3 -d 0 -m ${MODE:-1} --g --U ${GCFLAG--n} --M $G ${EXTRA:-}" > $LOG 2>&1
echo "rc=$?"
