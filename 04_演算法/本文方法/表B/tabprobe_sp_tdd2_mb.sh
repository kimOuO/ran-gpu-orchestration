#!/bin/bash
# tabprobe_sp_tdd2_mb.sh（12-03 新增，[8a1fe1·c39cc8]；P199 表 B 在 m＝4 下抽格驗證）：tabprobe_sp_tdd2.sh 的複本（原檔未動）。只多：TP_WORKER 可為 w_v2_sp_mb.py；TP_MICRO=m（預設 1）時 beam 訓練容器加 --micro m（lstm64／qoe 不切）。
# tabprobe_sp_tdd2.sh（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」）：tabprobe_tdd2.sh（md5 f90fc4dda91766470becede13b3dd848）的複本，以 scratchpad/mk_tpsp.py 產生，原檔未動（卡 1 鏈在用）。差別只在優先權：
#   全部容器 MPS 0（原：訓練 1）；實體層 ldpc_slot_hp（−5，不變）；推論容器加 -e W_SP_INFPRIO=-2（推論 stream −2）；訓練預設 stream（0）。
#   AI 工作者改 w_v2_sp.py（TP_WORKER=w_v8.py／w_v8_sp.py → w_v8_sp.py）。prio.tsv 多 w_sp_infprio 欄。
#   PRIO 判定：MPS 全 0、推論各 stream 實際 −2、有走步的訓練目前 stream 0、實體層 .prio got＝greatest＝−5，全部成立才印 PRIO OK；行尾多 SP 欄（JSON，不影響 TB.parse_probe 解析的前段欄位）。
#   輸出名請用 SP2_ 前綴（tabbuild_sp_tdd2.py／corunbuild_sp_tdd2.py 會自動加），不要和 TD2_ 舊設定的證據混用。
# 以下為 tabprobe_tdd2.sh 原註解：
# tabprobe_tdd2.sh（11-30 新增，[8a1fe1·c39cc8]，P150；由 tabprobe_v2.sh 複製，原檔未動）：只差（1）iso／none 的固定負載改讀 DDDSUUDDDD 版 traffic/sched_tabfix_f<cb>_l<L>_tdd2.txt（scen_tab_v3.py）；
#   （2）hold 的實體層檔改讀 mkplanz_v3.py 的輸出 hz/<TRACE 所在目錄名>/<TRACE 名>_h<H>.txt；（3）TRACE 必須是 DDDSUUDDDD 時間軸（前 2000 列都落在每 5 ms 的 2000／2500 µs）；
#   （4）AI 工作者可由 TP_WORKER 選 w_v2.py（預設）或 w_v8.py（tabbuild_v8 那種只准卡 2 的探測，static:N 路徑兩者逐字相同）。其餘逐字相同。
# tabprobe_v2.sh（11-28 新增，[8a1fe1·c39cc8]；不改 run_v2.sh／w_v2.py）：建表（階段 3 剖析）的「一次探測」——實體層＋一個推論容器＋若干不限步數的訓練容器，跑 DUR 秒。
# 為什麼不用 run_v2.sh：run_v2.sh 要求作業檔正好 3c 個且由控制器放行；建表要的是「指定的訓練組合同時跑」，舊表也是另一支（chainW2.py／chainCorunTab.py＋rundynW.sh）。
# 容器設定逐項照 run_v2.sh（11-28 10:4x 讀到的版本）：同一組 docker 參數（--ipc=host、MPS 管道、--user 1000、SYNCMODE／WAITMODE、掛載）、同一個映像、
#   實體層 --mode trace --rate 0.67 --maxcw 640、推論 --serve conc --pick $INFPICK --period 80 --qperiod 1000、訓練 --batch 64；
#   MPS 優先序照階段 1k（P115）：兩個方向都是 實體層 0（＋最高 stream 優先序，v2/hp/bin/ldpc_slot_hp）、推論 0、訓練 1（1d 時 none 為推論 1／訓練 1；舊版見 .pre1k）。
# 用法：GPU_UUID=<卡，必填> tabprobe_v2.sh <輸出名> <iso|none|hold> <L 或 H> <碼塊 cb> <c> <總筆數 sumn> <模型或組合> <k> [DUR，預設 60]
#   iso／none：實體層讀 traffic/sched_tabfix_f<cb>_l<L>.txt（scen_tab_v2.py 產生）；none 時第 3 欄不用（無保留區）。none 另可給 TRACE＝調整段排程檔，實體層改讀該流量（Corun none 欄、Mudi 用）。
#   hold（Corun 的「部署條件」欄，06 檔 1.4）：第一層＝holdz:H，TRACE＝<調整段排程檔完整路徑>（檔名必須含 _tune_），實體層讀 hz/<TRACE 名>_h<H>.txt（mkplanz_v2.py 產生），cb 不用。
#   模型或組合：beam｜lstm64｜qoe（配 k 個），或組合 "beam:2,lstm64:1,qoe:1"（此時 k 必須等於總數）。k＝0＝只有推論（單獨值）。
#   推論計畫一律 inf/tab_const_c<c>_s<sumn>.npz（固定總筆數）。
#   選用 MPS 百分比（Mudi 剖析，只限 none）：PCT_INF＝推論的 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE、PCT_TR＝每個訓練的。
#   DRY=1：只印 docker 指令（stderr）與檢查結果，不起容器。
# 輸出：v2/out/<名>_{infer.json,infer_lat.npz,ldpc.csv,<模型><i>.json,prio.tsv}；最後一行 TABPROBE（miss、平均延遲〔丟棄以 80 ms 計〕、p99、實體層、各模型每步 ms、JOBMISSING）。
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; V=$S/v2; W=/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119; CU=/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119
STG=/home/mitlab/stress_test/kubeflow/standalone/stage
N=$1; DIRN=$2; L=$3; CB=$4; C=$5; SUMN=$6; MSPEC=$7; K=$8; DUR=${9:-60}
ab(){ echo "TABPROBE $N ABORT $*（沒有啟動任何容器）"; exit 2; }
[ -n "$K" ] || ab "參數不足；見檔頭"
[ -n "$GPU_UUID" ] || ab "GPU_UUID 必填（建表不給預設卡，避免撞到正在量測的卡）"
[ -x $S/v2/hp/bin/ldpc_slot_hp ] || ab "缺實體層程式 v2/hp/bin/ldpc_slot_hp"
[ -n "$AIPRIO$INFPRIO$TRPRIO$W_SP_INFPRIO" ] && ab "優先權固定（P159 只用 stream），不接受 AIPRIO／INFPRIO／TRPRIO／W_SP_INFPRIO"; SPINF=-2
LIST=""   # 展開成「模型 模型 …」
if [[ "$MSPEC" == *:* ]]; then IFS=, read -ra PP <<< "$MSPEC"; for p in "${PP[@]}"; do m=${p%%:*}; n=${p#*:}; for i in $(seq 1 $n); do LIST="$LIST $m"; done; done
else for i in $(seq 1 $K); do LIST="$LIST $MSPEC"; done; fi
NT=$(echo $LIST | wc -w); [ "$NT" = "$K" ] || ab "組合總數 $NT 與 k=$K 不符"
for m in $LIST; do case $m in beam|lstm64|qoe) ;; *) ab "模型只能是 beam／lstm64／qoe（收到 $m）";; esac; done
case $DIRN in
  iso)  MA=static:$L; PX="--sm $L"; INFP=0; TRP=0; SCH=$V/traffic/sched_tabfix_f${CB}_l${L}_tdd2.txt; AIPLAN=/g/v2/traffic/$(basename $SCH);;
  none) MA=none; PX=""; INFP=0; TRP=0
        if [ -n "$TRACE" ]; then [ -s "$TRACE" ] || ab "缺 TRACE $TRACE"; case $(basename $TRACE) in *_tune_*) ;; *) ab "TRACE 必須是調整段檔（P88）：$(basename $TRACE)";; esac
          SCH=$TRACE; case $TRACE in $S/*) AIPLAN=/g/${TRACE#$S/};; *) ab "TRACE 必須在 $S 底下";; esac   # Corun none 欄、Mudi：照舊做法在調整段流量下剖析
        else SCH=$V/traffic/sched_tabfix_f${CB}_l${L}_tdd2.txt; AIPLAN=/g/v2/traffic/$(basename $SCH); fi;;
  hold) [ -n "$TRACE" ] && [ -s "$TRACE" ] || ab "hold 需要 TRACE＝調整段排程檔"; case $(basename $TRACE) in *_tune_*) ;; *) ab "hold 的 TRACE 必須是調整段檔（P88）：$(basename $TRACE)";; esac
        MA=hold:$L; PX="--smset 16,24,32,48,64"; INFP=0; TRP=0; SCH=$V/hz/$(basename $(dirname $TRACE))/$(basename $TRACE .txt)_h$L.txt; case $TRACE in $S/*) AIPLAN=/g/${TRACE#$S/};; *) ab "TRACE 必須在 $S 底下";; esac;;
  *) ab "方向只能是 iso、none 或 hold";; esac
[ -n "$PCT_INF$PCT_TR" ] && [ "$DIRN" != none ] && ab "MPS 百分比只用於不隔離方向（Green Context 下不成立，06 檔 1.0）"
INF=$V/inf/tab_const_c${C}_s${SUMN}.npz
[ -s $SCH ] || ab "缺 $SCH（iso／none：scen_tab_v3.py sched $CB $L；hold：mkplanz_v3.py make <TRACE> $L）"
head -2000 $SCH | awk '{m=$1%5000; if(m!=2000 && m!=2500) bad=1} END{exit bad}' || ab "$SCH 不是 DDDSUUDDDD 時間軸（每 5 ms 的 2000／2500 µs）"
TPW=${TP_WORKER:-w_v2_sp.py}; case $TPW in w_v2.py) TPW=w_v2_sp.py;; w_v8.py) TPW=w_v8_sp.py;; w_v2_sp.py|w_v8_sp.py|w_v2_sp_mb.py) ;; *) ab "TP_WORKER 只能是 w_v2(_sp).py、w_v8(_sp).py 或 w_v2_sp_mb.py";; esac
TPM=${TP_MICRO:-1}; case $TPM in 1|2|4|8) ;; *) ab "TP_MICRO 只能是 1、2、4、8";; esac; [ "$TPM" != 1 ] && [ "$TPW" != w_v2_sp_mb.py ] && ab "TP_MICRO≠1 需要 TP_WORKER=w_v2_sp_mb.py"   # P159：一律換成 _sp 工作者; [ -s $INF ] || ab "缺 $INF（先跑 scen_tab_v2.py inf $C $SUMN）"
U=$GPU_UUID; SYNCMODE=${SYNCMODE:-block}; WAITMODE=${WAITMODE:-poll}; INFPICK=${INFPICK:-batch}; PHYP=0
NC=$((K + 1)); T0=$(python3 -c "import time;print(time.time()+${LEAD0:-40}+${LEADJ:-4}*$NC)")
G=(--ipc=host --gpus "device=$U" -v /run/nvidia-mps/$U:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps)
AIC=(--user 1000 -e HOME=/tmp -e SYNCMODE=$SYNCMODE -e WAITMODE=$WAITMODE "${G[@]}" -v $STG:/stage:ro -v $S:/g -v $W:/w)
PI=(); PT=(); [ -n "$PCT_INF" ] && PI=(-e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$PCT_INF); [ -n "$PCT_TR" ] && PT=(-e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$PCT_TR)
IMG=pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
WK="--mode $MA --t0 $T0 --plan $AIPLAN --look 80 --dur $DUR"
CUT=$V/cut/${N}_sched.txt
D(){ if [ "$DRY" = 1 ]; then echo "DRYCMD docker $*" | cut -c1-700 >&2; echo dry-$RANDOM; else docker "$@"; fi; }
echo "TABPROBE_START $N | $DIRN L/H=$L cb=$CB c=$C sumn=$SUMN 組合[$(echo $LIST)] k=$K DUR=$DUR | 優先權＝只用 stream（P159）：MPS 全 0（實體層 $PHYP 推論 $INFP 訓練 $TRP）；stream 實體層 −5（ldpc_slot_hp） 推論 $SPINF 訓練 0 | 工作者 $TPW | MPS% 推論 ${PCT_INF:-—} 訓練 ${PCT_TR:-—} | SYNCMODE=$SYNCMODE INFPICK=$INFPICK | GPU $U"
mkdir -p $V/out $V/ctl/$N $V/cut; [ "$DRY" = 1 ] || { rm -f $V/out/${N}_* $V/ctl/$N/*; chmod 777 $V/ctl/$N; }
awk -v c=$DUR '$1+0 < c*1e6' "$SCH" > $CUT
ids="$(D run -d --rm "${G[@]}" -e CUDA_MPS_CLIENT_PRIORITY=$PHYP -v $CU/src/a_25.3.2:/opt/nvidia/cuBB -v $W:/w -v $S:/s -w /opt/nvidia/cuBB/build.x86_64 --entrypoint /bin/bash nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb \
  -c "/s/v2/hp/bin/ldpc_slot_hp --mode trace --rate 0.67 --maxcw 640 --sched /s/v2/cut/${N}_sched.txt $PX --t0 $T0 --out /s/v2/out/${N}_ldpc.csv" | tail -1)"
PF=$V/out/${N}_prio.tsv; [ "$DRY" = 1 ] || printf "role\tjid\tmodel\tmps_client_priority\tw_sp_infprio\nphy\t-\t-\t$PHYP\t未設\ninfer\t-\t-\t$INFP\t$SPINF\n" > $PF
cid=$(D run -d --rm "${AIC[@]}" -e CUDA_MPS_CLIENT_PRIORITY=$INFP -e W_SP_INFPRIO=$SPINF "${PI[@]}" $IMG bash -c 'exec python "$@" > "$0" 2>&1' /g/v2/out/${N}_wlog_infer.txt /g/v2/$TPW $WK --role infer --serve conc --pick $INFPICK \
  --infplan /g/v2/inf/$(basename $INF) --period 80 --qperiod 1000 --ctl /g/v2/ctl/$N --out /g/v2/out/${N}_infer.json | tail -1); ids="$ids $cid"
i=0; JL=""
for m in $LIST; do
  i=$((i + 1)); jid=$m$i; JL="$JL $jid:$m"
  cid=$(D run -d --rm "${AIC[@]}" -e CUDA_MPS_CLIENT_PRIORITY=$TRP "${PT[@]}" $IMG bash -c 'exec python "$@" > "$0" 2>&1' /g/v2/out/${N}_wlog_$jid.txt /g/v2/$TPW $WK --role train --batch 64 --model $m $( [ "$m" = beam ] && [ "$TPM" != 1 ] && echo --micro $TPM ) \
    --jid $jid --ctl /g/v2/ctl/$N --out /g/v2/out/${N}_$jid.json | tail -1); ids="$ids $cid"
  [ "$DRY" = 1 ] || printf "train\t$jid\t$m\t$TRP\t未設\n" >> $PF
done
if [ "$DRY" = 1 ]; then echo "TABPROBE $N DRY containers $((K + 2)) prio phy $PHYP infer $INFP train $TRP sp_infer $SPINF worker $TPW jobs$JL"; exit 0; fi
TMO=$(python3 -c "print(int($DUR+180+${LEADJ:-4}*$NC))"); timeout $TMO docker wait $ids >/dev/null 2>&1; [ $? = 124 ] && { docker rm -f $ids >/dev/null 2>&1; echo "$N TIMEOUT"; }
python3 -B - "$N" "$JL" "$INFP" "$TRP" "$SPINF" <<'PY'
import json, sys, csv, collections, numpy as np
n, jl, infp, trp, spi = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4], sys.argv[5]; I = {}; TS = []; O = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2/out/"
try:
    I = json.load(open(O + n + "_infer.json")); miss = float(I["miss_ratio"]); p99 = I.get("p99"); pr_i = str(I.get("mps_client_priority"))
    B = np.load(O + n + "_infer_lat.npz")["beam"]; lat = B[:, 3]; mean = float(np.mean(np.where((lat < 0) | (lat > 80), 80.0, lat))) if len(lat) else None   # 丟棄的以期限 80 ms 計（06 檔 2.2）
except Exception as e: miss, p99, mean, pr_i = None, None, None, f"ERR"
ms = collections.defaultdict(list); missing = []; pr_t = set()
for e in jl:
    jid, m = e.split(":")
    try:
        x = json.load(open(O + f"{n}_{jid}.json")); pr_t.add(str(x.get("mps_client_priority"))); TS.append(x) if x.get("steps") else None
        if not x.get("steps"): missing.append(jid)
        elif x.get("ms_per_step"): ms[m].append(float(x["ms_per_step"]))
    except Exception: missing.append(jid)
try:
    r = [x for x in csv.DictReader(open(O + n + "_ldpc.csv")) if x.get("lat_us") not in (None, "")][200:]; l = np.array([float(x["lat_us"]) for x in r]); phy = float(np.mean(l > 1000)) if len(l) else None
except Exception: phy = None
prio_ok = pr_i == infp and (not pr_t or pr_t == {trp})
try:   # 階段 1k：實體層 hp stream 實際取得的優先序
    P_ = [l.split() for l in open(O + n + "_ldpc.csv.prio") if l.strip()]; prio_ok = prio_ok and len(P_) > 0 and all(x[x.index("got") + 1] == x[x.index("greatest") + 1] == "-5" for x in P_)
except Exception: prio_ok = False
isp = I.get("sp_inf_stream_prio") or {}; tsp = dict(collections.Counter(str(x.get("sp_cur_stream_prio")) for x in TS)); tse = sorted({str(x.get("sp_env_infprio")) for x in TS})   # P159：stream 實際優先權
spe = [x.get("sp_err") for x in TS + [I] if x.get("sp_err")]; prio_ok = prio_ok and not spe and (not TS or (set(tsp) == {"0"} and tse == ["None"])) and bool(isp) and all(set(v) == {spi} for v in isp.values()) and str(I.get("sp_env_infprio")) == spi
print(f"TABPROBE {n} miss {miss} mean {mean} p99 {p99} phy_gt1ms {phy} ms_per_step {json.dumps({m: float(np.mean(v)) for m, v in ms.items()}, separators=(',', ':'))} JOBMISSING {json.dumps(missing, separators=(',', ':'))} PRIO {'OK' if prio_ok else 'MISMATCH'} infer {pr_i} train {sorted(pr_t)} SP inf_stream {json.dumps(isp, separators=(',', ':'))} train_stream {json.dumps(tsp, separators=(',', ':'))} sp_err {len(spe)}")
PY
