#!/bin/bash
# run_v3ec.sh（12-03 新增，[8a1fe1·c39cc8]；P198 chain A）：run_v3ev.sh（md5 597adf4a4fe1826ec14dbde77101aec6）的複本，原檔未動。只多 CHAINW（預設 0＝與原檔相同）：CHAINW=1 時訓練工作者換成 chain A 版（w_v2_sp→w_v2_sp_c、w_v2_sp_mb→w_v2_sp_mbc、w_v8_sp→w_v8_sp_c）並帶 --chainw 1；需 CHAIN=1；不支援 WVFAST。TRW／MICRO 開關照舊。
# run_v3ev.sh（12-03 新增，[8a1fe1·c39cc8]；P188）：run_v3eu.sh 的複本（原檔未動）。多兩個開關，只限第一層 traj:st1_*、TRX=0：
#   TRW=<軌跡名>：訓練工作者另帶 --mode traj:$TRW（argparse 取最後一個 → 訓練 context 改跟這條軌跡；推論、控制器、實體層照舊跟 $MA）。研究 1：TRW＝st1 t1 的過去 100 ms 滑動最大值。
#   MICRO=m（預設 1）：訓練工作者改用 w_v2_sp_mb.py，beam 作業加 --micro m（步內每 1/m 步一個讓出點）；lstm64／qoe 不加。研究 2c。
# run_v3eu.sh（12-03 0x:xx 新增，[8a1fe1·c39cc8]；P184）：run_v3et.sh 的複本（run_v3et.sh 未動）。只把 TRX=1 的固定階由 64 改成參數 TRXL（預設 64，可 32／48／64）：訓練工作者 --mode static:$TRXL（訓練用切掉前 TRXL 個 SM 後剩下的 84−TRXL 個）、控制器 --mode static:$TRXL（查表 TRXL 欄）。TRXL=64 時與 run_v3et.sh 相同。
# run_v3et.sh（12-02 23:1x 新增，[8a1fe1·c39cc8]；P176 E4）：run_v3es.sh 的複本（run_v3es.sh 未動，卡 2 P175 鏈正在用）。只多 TRX=1：訓練固定在實體層最高階之外——訓練工作者多帶 --mode static:64（jobhost 把 -- 之後的參數放在最後，argparse 取最後一個 → 訓練 context 固定為「切掉前 64 個 SM 後剩下的 20 個」，不再跟階）；推論照舊跟軌跡；控制器 --mode 改 static:64（ours3e 查表的保留階固定 64，訓練權重用 64 那欄）。TRX=1 只限第一層 traj:st1_*。工作者程式不改。
# run_v3es.sh（12-02 新增，[8a1fe1·c39cc8]；P174）：run_v3e.sh 的複本（run_v3e.sh、run_v3ew.sh 未動）。只加新方法原型「時槽感知的分層保留」的第一層 traj:st1_*（slottier_v1.py 產生：traj/st1_*.npy＋.json、st/sched_st1_*.txt）：KIND=slottier，實體層讀整形後排程檔（第 3 欄＝R），AI／控制器讀同一軌跡；事後核對實體層 sm 欄＝軌跡階。其餘逐字相同。
# run_v3e.sh（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」）：run_v3d.sh（md5 0f37ab86989d087fcdbcbe8987e25c2b）的複本，以 scratchpad/mk_v3e.py 產生，run_v3d.sh 未動。差別只在優先權：
#   現行 run_v3d（兩者並用，P115）：實體層 MPS 0＋ldpc_slot_hp（最高 stream −5）、推論 MPS 0（預設 stream）、訓練 MPS 1（預設 stream）。
#   本檔（只用 stream，三級；P134 的 SPCFG=B 推廣到隔離與不隔離兩個方向）：全部容器 CUDA_MPS_CLIENT_PRIORITY=0；
#     實體層 ldpc_slot_hp（−5，裝置範圍最高）；推論 stream −2（-e W_SP_INFPRIO=-2，工作者 w_v2_sp.py／Weaver 甲 w_v8_sp.py）；訓練預設 stream（0）。
#   (1) PEXP／RESV 判定改成新的預期值：容器參數與工作者行程內讀到的 MPS 優先權都是 0；W_SP_INFPRIO 只出現在推論容器且＝−2；
#       摘要另核對推論各 stream 實際優先權（cuStreamGetPriority）全為 −2、訓練（有走步的實例）目前 stream 為 0、範圍 [0, −5]、實體層 .prio got＝greatest＝−5。
#       結果印 RESV3E（取代 RESV3D）、起跑行 V3ERUN（取代 V3DRUN）；PRIO 欄多 SP …（stream 部分），sum.json 多 sp_priority。
#   (2) INFSERVE=seq 拒跑（seq 的推論在預設 stream，不會是 −2）。INFPRIO／TRPRIO 只接受 0。
#   (3) Eunoia：實體層仍是 ldpc_slot_eu（沒有 hp 版）→ 只用 stream 後實體層與訓練同為 MPS 0、stream 0（只靠 SM 遮罩隔開），V3ERUN／RESV3E 明列「EU 實體層無優先權」；
#       EUHP=1 改用 v2/euhp/bin/ldpc_slot_euhp（ldpc_slot_eu＋最高優先權 stream；原始碼與建置腳本已備，尚未編譯，缺檔即拒跑）。
#   (4) 查表（--tab／--mtab）的 _meta.prio_scheme 不是 stream_only_P159 時印 SPTAB 警告（舊表是兩者並用量的，P159 要重量）；STRICT_SP_TAB=1 時拒跑。
# 以下為 run_v3d.sh 原註解：
# run_v3d.sh（12-01 新增，[8a1fe1·c39cc8]；P156）：run_v3c.sh 的複本（run_v3c.sh 未動，相容性煙霧 smoke_v3c_card2.sh 仍用它）。差別：
#   (1) 情境改由 scen_v3.py resolve／mkinf（INTEGRATION_1201.md §1；舊情境名結果與 scen_v2 相同）；DUR 預設＝V2_DUR−10，DUR 超過 V2_DUR 拒跑。
#   (2) holdz 改呼叫 mkplanz_v3.py（輸出 hz/<來源目錄名>/…；madrid_1201b 與 madrid_1127b 檔名相同，用 v2 會讀錯檔）。
#   (3) 控制器換 v3d 修正版：ours3e＝純 EDF（不回填）／ours3eb＝舊回填版（ctl_v3d.py）；gpucoloF→ctl_fix_v3d.py、gpucolo2F→ctlG2_fix_v3d.py（無訓練時不累積 s）；
#       mudi→ctlM_v3d.py（原文 §6 Monitor：實測有風險→加 margin 重解，不暫停；正式用 --pwin 10 --psettle 3.5，由呼叫端 CTLARGS 給）。
#   (4) Weaver 甲：traj:wv8_*_o（提前公布 3 ms，本文設定）與 traj:wv8_*_oL0（0 ms，時槽邊界生效＝原文）都可跑，V3DRUN 行印出軌跡的 lead_ms。
# 以下為 run_v3c.sh 原註解：
# run_v3c.sh（11-30 新增，[8a1fe1·c39cc8]；P154 後續）：run_v3b.sh 的複本（run_v3b.sh 未動）。目的：所有做法看到同一條「定期重訓＋同 (cell, 模型) 依序」的作業流。差別：
#   (1) chain 移出控制器：每個第二層控制器（ctl_v3b／ctl_fix_v2／ctlG2_fix_v2／ctlM_v2／ctlG2_v2／ctl_v8）都經 ctlwrap_v3c.py 啟動，控制器程式不改；
#       包裝讓作業的有效到達＝max(原 arr, 上一個實例完成)，上一個沒做完就看不見（CHAIN=1，預設）；期限仍＝原 arr＋T。ctl_v3b 自己的 chain 一律關（--chain 0）。
#       jobhost_v3c.py 另有保險（同組上一個子行程還在跑就不起下一個，記 held_by_pred）。CHAIN=0 → 包裝與保險都關。
#   (2) 併入 run_fix_v2.sh 的 GPUColo 補正：策略 gpucoloF（ctl_fix_v2.py）、gpucolo2F（ctlG2_fix_v2.py）、QSMAP 覆寫 iteration 步數（鑑別用的 INFPLAN_FIX／PHYSCHED_FIX 不收）。
#   (3) 併入 run_v8.sh 的 Weaver 甲：第一層 traj:wv8_* → 實體層 --smset 8,…,84、工作者 w_v8.py（推論與訓練）、控制器 ctl_v8.py、實體層 stdout 存 out/<名>_phy.log、摘要 V8 核對；只限卡 2。
#   (4) Eunoia：每個容器的遮罩寫入器改 euagent_v3c.py（每 50 ms 重掃 /proc，掛上陸續出現的工作者子行程）。
#   (5) 摘要：chain 被擋（有效到達−原到達）由結果檔算（上一個實例的 end），另列 jobhost 保險觸發次數；印 V3CRUN／PERIODIC／PERIODIC2／RESV3C。
# 以下為 run_v3b.sh 原註解：
# run_v3b.sh（11-30 23:3x 新增，[8a1fe1·c39cc8]；P154）：run_v3.sh 的複本（run_v3.sh 未動）。差別：控制器 ctl_v3b.py（ours3e＝EDF、ours3r＝P152 所需速度版、ours2 等照舊；沒有 ours3）；
#   CHAIN 預設 1（同 (cell, 模型) 依序，P154；CHAIN=0 才獨立），一律明確傳 --chain；Mudi／GPUColo 外層控制器不支援 chain，用它們時必須 CHAIN=0。
#   摘要多：每個作業的暫停次數（平均／最大）、所有已完成實例中準時的比例（含期限超出 DUR 的）、chain 被擋（次數、被擋秒數 平均／最大、到結束都沒看見的個數）。
# run_v3.sh（11-30 新增，[8a1fe1·c39cc8]；P147 定期到達、P152 ours3）：run_v2.sh 的複本（run_v2.sh 未動，跑中的鏈仍用它）。與 run_v2.sh 只差：
#   (1) 作業檔：不再要求「正好 3c 個、全部 arr＝0」；改核對每個作業有 cell（0..c−1）、model∈{beam,lstm64,qoe}、arr∈[0,DUR)、deadline>arr、jid 不重複（mkjobs_v3.py 產生；
#       舊的 jobs_c16*.json 也可用：每個 (cell, 模型) 一個實例）。JOBS 必須給。
#   (2) 起訓練容器：每個 (cell, 模型) 一個容器（不是每個作業一個），容器內跑 jobhost_v3.py，在每個實例被放行（go 檔）時起一個 w_v2.py 子行程，
#       參數與 run_v2.sh 給每個作業容器的逐字相同；到達前看不見、未放行前不起行程、放行才載入 GPU、做完即釋放（同 v2 的 --lazy 1）。容器數＝2＋(cell, 模型) 組數（c16＝50，與 v2 相同）。
#   (3) 第二層控制器：ctl_v3.py（多 ours3 與 --chain；ours2 等其他策略與 ctl_v2.py 相同）；Mudi／GPUColo 外層仍用 ctlM_v2／ctlG2_v2（只認 arr，不認 chain）。CHAIN=1 → 控制器 --chain 1。
#   (4) 情境覆寫（給 1 小時窗用，不改 scen_v2.py）：SCHED3＝實體層／AI 讀的排程檔、INF3＝推論計畫 npz（兩個一起給；給了就不跑 scen_v2 mkinf）；
#       檔名含 eval 而 STAGE=tune（或反之）拒跑。另核對排程檔與推論計畫都涵蓋 DUR（不夠長就拒跑）。DUR 可到 3600。
#   (5) 摘要：多算每個實例的完成時間、遲到（end>deadline）、各模型準時率、正規化產出、從未放行的實例數，寫 out/<名>_inst.tsv 與 sum.json 的 periodic 欄；印 RESV3 行。
# 以下為 run_v2.sh 原註解：
# run_v2.sh（11-27 階段 1 新增；由 runWzb.sh／runWz.sh／runWv.sh／runWvMix.sh／runY.sh／runEu2.sh／runC.sh／runG.sh／runG2.sh／runM.sh 合併，原檔都未動）
# v2 新情境的「唯一」執行程式：本方法與所有對照（隔離、不隔離）都由這一支起容器，所以實體層指令、AI 容器設定、推論負載、作業清單、同步方式對每個做法逐字相同；
# 各做法只差在自己的第一層（實體層讀哪個排程檔、AI 讀哪條軌跡）、第二層控制器與策略、以及自己原本就有的機制開關（列在下面）。
#
# 用法：SCEN=<情境> STAGE=<tune|eval> [C=<cell 數>] run_v2.sh <輸出名> <第一層> <第二層策略>
#   情境與段別：v2/scen_v2.py（list 可列出）。STAGE=tune（階段 2、3）不准用評估段檔，STAGE=eval（階段 4）不准用調整段檔（P88；檔名檢查）。
#   第一層：holdz:H[:L]（本方法，實體層在整個保留區解碼，P65；mkplanz_v2 產生 v2/hz/ 檔）｜static:N｜none（不隔離；推論與訓練 MPS 優先序都 1）｜
#           traj:wv_<名稱>（Weaver，weaver_shape_v2.py）｜traj:yyr_<名稱>（YinYangRAN，yyr.py plan --trajdir v2/traj）｜eu:<名稱>（Eunoia，eunoia_pred_v2.py gen；遮罩）。
#           hold:H（實體層只用最小階的舊做法）只在 ALLOW_HOLD=1 時當消融，不是本方法。
#   第二層：ours2（--tab）、capN、corunK／corunW（--tab tab_Corun）、corun2、gpucoloG（內層；隔離或不隔離）、gpucolo2／thrp:s:p（GPUColo 內＋外層，只限 none）、
#           mudi／mpsfix:Δ（Mudi，ctlM_v2，--mtab；預設 MPS 百分比致動，只限 none）、all、gpucolo、aocl…（ctl_v2.py 其餘策略）。
# 共通環境變數：DUR（預設 890 s）、GPU_UUID（預設第二張卡 GPU-e9fe16dd…；選卡）、SYNCMODE（預設 block，P78）、WAITMODE（預設 poll）、
#   CTLARGS（給控制器，例 --tab …）、GUARD=1（ours2 加 --guard 1）、JOBS（預設 v2/jobs/jobs_c<C>.json；必須正好 3c 個）、SNAP、PHYCPUS／AICPUS（runWz.sh 的釘核，預設關）、
#   LEAD0／LEADJ（T0＝現在＋LEAD0＋LEADJ×作業數，預設 40／4，與舊 runner 相同；乾跑才改小）。
# 做法專用開關：RCFG／RCFG_INFER（YinYangRAN 重設停頓，預設 0）；THRMODE（GPUColo 休息方式，預設 iter）；WVFAST=1、LVMAP（Weaver 快速讓路訓練工作者 w_WvL_v2.py，
#   預設 "beam:2:1.0 lstm64:1:0.4 qoe:1:0.4"＝runWvMix.sh 的預設；推論仍用 w_v2.py）；MUDIACT（mps｜duty，預設 mps）；LIBV（Eunoia 包裝庫版本，預設 log）。
# MPS 用戶端優先序（階段 1d，P98；取代 AIPRIO，設 AIPRIO 一律拒跑）：隔離方向（holdz／static／traj／eu／hold 消融）訓練容器 1、推論容器（波束＋QoE）0；
#   階段 1k（P115）起兩個方向相同：實體層 MPS 0＋最高 stream 優先序（v2/hp/bin/ldpc_slot_hp；Eunoia 仍用 ldpc_slot_eu，沒有 hp 版）、推論 0、訓練 1
#   （1d 時 none 為推論 1／訓練 1）；實體層一律明確設 0；實體層 stream 實際取得的優先序寫 out/<名>_ldpc.csv.prio，RESV2 印 PHYSTREAM … OK／MISMATCH。INFPRIO／TRPRIO 可由環境變數給，但與上列不符就拒跑（起任何容器之前），
#   並核對實際組好的 docker 參數；每個容器的優先序寫進 out/<名>_prio.tsv、V2RUN／RESV2 行與 sum.json，工作者另把行程內讀到的值寫進自己的 JSON。
#   MPS 重啟（--mps 1）的子行程繼承容器環境，優先序不變。INFSERVE（預設 conc＝每 cell 一條 stream 同時送出；seq＝依序，只作消融）。
# 實體層：一律 --mode trace --rate 0.67 --maxcw 640（第 2 欄＝等效基準碼塊）；排程檔一律截到前 DUR 秒（v2/cut/<名>_sched.txt；runEu2.sh 的 PHYCUT 修正，
#   對所有做法都做，所以實體層與 AI 同時結束、超時比例不會被 DUR 之後的空轉時槽稀釋）。
# 輸出：v2/out/<名>_*（ldpc.csv、infer.json、infer_lat.npz、job_*.json、ctl.json、sum.json）、v2/ctl/<名>/；最後印一行 RESV2。
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; V=$S/v2; W=/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119; CU=/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119
E=/home/mitlab/stress_test/kubeflow/standalone/external_1127; STG=/home/mitlab/stress_test/kubeflow/standalone/stage
N=$1; L1=$2; POL=$3
ab(){ echo "RESV2 $N ABORT $*（沒有啟動任何容器）"; exit 2; }
[ -n "$N" ] && [ -n "$L1" ] && [ -n "$POL" ] || ab "用法：SCEN=… STAGE=tune|eval [C=…] run_v2.sh <名> <第一層> <策略>"
[ -n "$BSCHED" ] && ab "v2 不用 BSCHED（推論負載由 n(t) 決定）"
[ -n "$PLAN$PLANS$PLANFILE" ] && ab "v2 不用 PLAN／PLANS／PLANFILE；流量只由 SCEN 決定"
RV=$(python3 -B $V/scen_v3.py resolve "$SCEN" "$STAGE" "$C" 2>&1) || ab "$RV"; eval "$RV"   # v3d：scen_v3（多 V2_DUR、V2_TDD）
if [ -n "$SCHED3$INF3" ]; then [ -s "$SCHED3" ] && [ -s "$INF3" ] || ab "SCHED3 與 INF3 要一起給且存在"
  case "$STAGE:$(basename $SCHED3) $(basename $INF3)" in tune:*eval*|eval:*tune*) ab "STAGE=$STAGE 不可用 $SCHED3／$INF3（P88）";; esac
  V2_SCHED=$SCHED3; V2_INF=$INF3; V2_NSRC="override:$(basename $INF3)"; fi
[ "$STAGE" = eval ] && export V2_STRICT_TAB=1   # 評估段：舊表（批次鍵）一律拒跑，必須用階段 3 以新負載重量的表
DUR=${DUR:-$((V2_DUR - 10))}; [ "${DUR%.*}" -le "$V2_DUR" ] || ab "DUR $DUR 超過情境長度 V2_DUR=$V2_DUR"; U=${GPU_UUID:-GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84}; SYNCMODE=${SYNCMODE:-block}; WAITMODE=${WAITMODE:-poll}
JF=$JOBS; [ -s "$JF" ] || ab "run_v3 要給 JOBS（mkjobs_v3.py 產生的作業檔）"
python3 -B - "$JF" "$V2_C" "$DUR" <<'PY' || ab "作業檔檢查未過"
import json, sys, collections
J = json.load(open(sys.argv[1])); c = int(sys.argv[2]); dur = float(sys.argv[3]); n = collections.Counter(j["model"] for j in J); bad = []
if len({j["jid"] for j in J}) != len(J): bad.append("jid 重複")
for j in J:
    if j.get("model") not in ("beam", "lstm64", "qoe") or not isinstance(j.get("cell"), int) or not 0 <= j["cell"] < c: bad.append(f"{j['jid']} model/cell"); continue
    if not (0 <= j["arr"] < dur) or not j["deadline"] > j["arr"] or j.get("steps", 0) <= 0 or j.get("est", 0) <= 0: bad.append(f"{j['jid']} arr/deadline/steps/est")
g = collections.Counter((j["cell"], j["model"]) for j in J)
print(f"V3JOBS {len(J)} 個實例 {dict(n)} (cell, 模型) 組 {len(g)} 每組實例數 {min(g.values()) if g else 0}–{max(g.values()) if g else 0} arr 範圍 {min(j['arr'] for j in J):.1f}–{max(j['arr'] for j in J):.1f} s 期限在 DUR 內 {sum(j['deadline'] <= dur for j in J)}" + (f" ✗ {bad[:5]}" if bad else ""))
sys.exit(1 if bad or not J else 0)
PY
if [ -z "$INF3" ]; then MK=$(python3 -B $V/scen_v3.py mkinf "$SCEN" "$V2_C" 2>&1) || ab "推論計畫 $V2_INF：$MK"; fi
COV=$(python3 -B -c "
import numpy as np, sys
d = float(sys.argv[1]); t = np.loadtxt(sys.argv[2], usecols=0, ndmin=1)[-1] / 1e6; z = np.load(sys.argv[3]); ti = z['n80'].shape[0] * float(z['per_ms']) / 1e3
print(f'{t:.1f} {ti:.1f}'); sys.exit(0 if t + 1 >= d and ti + 1e-6 >= d else 1)" "$DUR" "$V2_SCHED" "$V2_INF" 2>&1) || ab "DUR $DUR 超過情境長度（排程檔／推論計畫 秒數：$COV）；長窗請以 SCHED3／INF3 給 3600 s 的檔"   # 階段 1c：每輪都核對（內容相同就不動、不同就拒跑）
cpath(){ case "$1" in $S/*) echo "$2${1#$S/}";; $W/*) echo "/w/${1#$W/}";; *) echo "__BAD__$1";; esac; }   # 主機路徑 → 容器路徑（$2＝/s/ 給實體層、/g/ 給 AI）
same(){ [ "$(readlink -f "$1")" = "$(readlink -f "$2")" ]; }
side(){ python3 -B -c "import json,sys,os;d=json.load(open(sys.argv[1]));p=d['$2'];print(p if os.path.isabs(p) else os.path.join('$S',p))" "$1"; }
# ---------- 第一層 ----------
MA=$L1; PHYSCH=$V2_SCHED; PX=""; KIND=""; PHYBIN=/s/v2/hp/bin/ldpc_slot_hp; TG=""
case $L1 in
  holdz:*) KIND=ours; MA="hold:${L1#holdz:}"; IFS=: read -r HH LL <<< "${L1#holdz:}"
           ZF=$(python3 -B $V/mkplanz_v3.py check "$V2_SCHED" $HH $LL 2>/dev/null | awk '/^MKPLANZ_OK/{print $2}')
           [ -n "$ZF" ] && [ -s "$ZF" ] || ab "缺保留區全用排程檔或檢查未過：先跑 python3 $V/mkplanz_v3.py make $V2_SCHED $HH $LL"
           PHYSCH=$ZF; PX="--smset 16,24,32,48,64";;
  hold:*)  [ "$ALLOW_HOLD" = 1 ] || ab "v2 的本方法一律用 holdz:H（P65）；hold:H 只在 ALLOW_HOLD=1 時當消融"; KIND=hold_ablation; PX="--smset 16,24,32,48,64";;
  static:*) KIND=static; PX="--sm ${L1#static:}";;
  none)    KIND=none;;
  traj:wv8_*) [ "${GPU_UUID:-GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84}" = GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84 ] || ab "Weaver 甲（traj:wv8_*）只用卡 2（同 run_v8.sh）"
           TN=${L1#traj:}; KIND=weaver; W8=1; SJ=$V/traj/$TN.json
           [ -s $V/traj/$TN.npy ] && [ -s $SJ ] || ab "缺軌跡 v2/traj/$TN.npy 或 .json（weaver_shape_v8.py）"
           SRC=$(side $SJ src); PHYSCH=$(side $SJ plan); same "$SRC" "$V2_SCHED" || ab "軌跡 $TN 是由 $SRC 產生的，不是本輪的流量檔 $V2_SCHED"
           [ -s "$PHYSCH" ] || ab "缺整形後排程檔 $PHYSCH"; PX="--smset 8,16,24,32,40,48,56,64,72,80,84";;
  traj:st1_*) TN=${L1#traj:}; KIND=slottier; SJ=$V/traj/$TN.json
           [ -s $V/traj/$TN.npy ] && [ -s $SJ ] || ab "缺軌跡 v2/traj/$TN.npy 或 .json（先跑 slottier_v1.py make）"
           SRC=$(side $SJ src); PHYSCH=$(side $SJ plan); same "$SRC" "$V2_SCHED" || ab "軌跡 $TN 是由 $SRC 產生的，不是本輪的流量檔 $V2_SCHED"
           [ -s "$PHYSCH" ] || ab "缺整形後排程檔 $PHYSCH"; PX="--smset 16,24,32,48,64";;
  traj:wv_*|traj:yyr_*) TN=${L1#traj:}; KIND=$([ "${TN#wv_}" != "$TN" ] && echo weaver || echo yyr); SJ=$V/traj/$TN.json
           [ -s $V/traj/$TN.npy ] && [ -s $SJ ] || ab "缺軌跡 v2/traj/$TN.npy 或 .json（先跑 weaver_shape_v2.py／yyr.py plan --trajdir v2/traj）"
           SRC=$(side $SJ src); PHYSCH=$(side $SJ plan); same "$SRC" "$V2_SCHED" || ab "軌跡 $TN 是由 $SRC 產生的，不是本輪的流量檔 $V2_SCHED"
           [ -s "$PHYSCH" ] || ab "缺整形後排程檔 $PHYSCH"; PX="--smset 16,24,32,48,64";;
  eu:*)    TG=${L1#eu:}; KIND=eunoia; SJ=$V/trajEu/$TG.json; LIBV=${LIBV:-log}
           for f in $SJ $V/trajEu/${TG}_ai.npy $V/trajEu/${TG}_lv.npy $V/eu/sched_eu_$TG.txt $S/eu/bin/ldpc_slot_eu $E/smc_build/$LIBV/libcuda.so.1; do [ -s $f ] || ab "缺 $f"; done
           SRC=$(side $SJ src); same "$SRC" "$V2_SCHED" || ab "Eunoia 軌跡 $TG 是由 $SRC 產生的，不是本輪的流量檔 $V2_SCHED"
           PHYSCH=$V/eu/sched_eu_$TG.txt; PHYBIN=/s/eu/bin/ldpc_slot_eu; PX="--tpcdyn"
           if [ "${EUHP:-0}" = 1 ]; then [ -x $V/euhp/bin/ldpc_slot_euhp ] || ab "EUHP=1 但缺 v2/euhp/bin/ldpc_slot_euhp（v2/euhp/build_ldpc_euhp.sh，尚未建置）"; PHYBIN=/s/v2/euhp/bin/ldpc_slot_euhp; fi;;
  *) ab "不認得的第一層 $L1";;
esac
TRX=${TRX:-0}; case $TRX in 0|1) ;; *) ab "TRX 只能是 0 或 1";; esac; CMA=$MA
TRW=${TRW:-}; MICRO=${MICRO:-1}; case $MICRO in 1|2|4|8) ;; *) ab "MICRO 只能是 1、2、4、8";; esac
if [ -n "$TRW" ] || [ "$MICRO" != 1 ]; then [ "$KIND" = slottier ] || ab "TRW／MICRO 只用於 traj:st1_*"; [ "${TRX:-0}" = 0 ] || ab "TRW／MICRO 不與 TRX 併用"; fi
[ -n "$TRW" ] && { [ -s $V/traj/$TRW.npy ] || ab "缺訓練軌跡 traj/$TRW.npy"; }
TRXL=${TRXL:-64}; case $TRXL in 32|48|64) ;; *) ab "TRXL 只能是 32、48 或 64";; esac
if [ "$TRX" = 1 ]; then [ "$KIND" = slottier ] || ab "TRX=1 只用於 traj:st1_*"; CMA=static:$TRXL; fi   # P176 E4：控制器查表階固定 64
# ---------- 第二層 ----------
CTL=ctl_v3d.py; JX=(); IX=(); CX=(--mem $V/mem_v2.json); WJ=/g/v2/w_v2_sp.py; WI=/g/v2/w_v2_sp.py   # 階段 1b：記憶體准入參數（P92）一律帶給控制器，所有策略都經過
[ "$MICRO" != 1 ] && WJ=/g/v2/w_v2_sp_mb.py   # P188 研究 2c（必須在上一行設 WJ 預設值之後）
case $POL in
  gpucolo2|thrp:*) [ "$L1" = none ] || ab "GPUColo 外層（MPS 百分比）只用於不隔離方向（第一層 none）"; CTL=ctlG2_v2.py; JX=(--thrmode ${THRMODE:-iter} --mps 1);;
  gpucoloG)        JX=(--thrmode ${THRMODE:-iter});;
  gpucoloF)        CTL=ctl_fix_v3d.py; JX=(--thrmode ${THRMODE:-iter});;   # run_fix_v2.sh：GPUColo 內層＋原文 first-fit
  gpucolo2F)       [ "$L1" = none ] || ab "GPUColo 外層（MPS 百分比）只用於不隔離方向（第一層 none）"; CTL=ctlG2_fix_v3d.py; JX=(--thrmode ${THRMODE:-iter} --mps 1);;
  mudi|mpsfix:*)   CTL=ctlM_v3d.py; MUDIACT=${MUDIACT:-mps}; CX+=(--act $MUDIACT)
                   if [ "$MUDIACT" = mps ]; then [ "$L1" = none ] || ab "Mudi 的 MPS 百分比致動只用於不隔離方向（第一層 none）"; JX=(--mps 1); IX=(--mps 1); fi;;
esac
[ "$GUARD" = 1 ] && CX+=(--guard 1)
CHAIN=${CHAIN:-1}; case $CHAIN in 0|1) ;; *) ab "CHAIN 只能是 0 或 1";; esac
if [ "$W8" = 1 ]; then case $POL in gpucolo2|gpucolo2F|thrp:*|mudi|mpsfix:*|gpucoloF) ab "Weaver 甲（run_v8 路徑）不支援 $POL";; esac; [ "$WVFAST" = 1 ] && ab "Weaver 甲不支援 WVFAST"
  [ "$CTL" = ctl_v3d.py ] || ab "Weaver 甲只能配 ctl_v2 系策略"; case $POL in ours3e|ours3eb|ours3r) ab "ctl_v8.py 沒有 $POL";; esac; CTL=ctl_v8.py; WJ=/g/v2/w_v8_sp.py; WI=/g/v2/w_v8_sp.py; fi
[ "$CTL" = ctl_v3d.py ] && CX+=(--chain 0)   # v3c：chain 由 ctlwrap_v3c.py 對所有控制器一致處理
if [ "$KIND" = yyr ]; then JX+=(--rcfg ${RCFG:-0} --rcfg-infer ${RCFG_INFER:-0}); IX+=(--rcfg ${RCFG:-0} --rcfg-infer ${RCFG_INFER:-0}); fi
if [ "$WVFAST" = 1 ]; then [ "$KIND" = weaver ] || ab "WVFAST=1 只用於 Weaver（traj:wv_*）"; WJ=/g/v2/w_WvL_v2.py; LVMAP=${LVMAP:-"beam:2:1.0 lstm64:1:0.4 qoe:1:0.4"}; fi
CHAINW=${CHAINW:-0}; case $CHAINW in 0|1) ;; *) ab "CHAINW 只能是 0 或 1";; esac   # P198 chain A
if [ "$CHAINW" = 1 ]; then [ "$WVFAST" = 1 ] && ab "CHAINW=1 不支援 WVFAST（w_WvL_v2.py 沒有 chain A 版）"; [ "$CHAIN" = 1 ] || ab "CHAINW=1 需要 CHAIN=1（前一次做完下一次才看得見）"
  case $WJ in /g/v2/w_v2_sp.py) WJ=/g/v2/w_v2_sp_c.py;; /g/v2/w_v2_sp_mb.py) WJ=/g/v2/w_v2_sp_mbc.py;; /g/v2/w_v8_sp.py) WJ=/g/v2/w_v8_sp_c.py;; *) ab "CHAINW=1：工作者 $WJ 沒有 chain A 版";; esac
  [ -s $V/$(basename $WJ) ] || ab "缺 $WJ"; JX+=(--chainw 1); fi
lv(){ for e in $LVMAP; do IFS=: read mm ll tt <<< "$e"; [ "$mm" = "$1" ] && { echo "--level $ll --tilems $tt --qdepth ${QDEPTH:-0} --tile_bn ${TILEBN:-1}"; return; }; done; echo "WVFAST：LVMAP 沒有模型 $1" >&2; echo "--level 0"; }
qs(){ local e; for e in $QSMAP; do [ "${e%%:*}" = "$1" ] && { echo ${e#*:}; return; }; done   # run_fix_v2.sh：QSMAP="beam:5 lstm64:60 qoe:60" 覆寫
  case $1 in beam) echo 1;; lstm64) echo 29;; qoe) echo 15;; *) echo 1;; esac; }   # runG.sh：一個 iteration 的步數（GPUColo 用）
[ -n "$AIPRIO" ] && ab "AIPRIO 已停用；v3e（P159）MPS 優先權一律 0，推論靠 stream −2"
[ "$KIND" = eunoia ] || [ -x $S/v2/hp/bin/ldpc_slot_hp ] || ab "缺實體層程式 v2/hp/bin/ldpc_slot_hp（v2/hp/build_ldpc_hp.sh）"
case "${EUHP:-0}" in 0|1) ;; *) ab "EUHP 只能是 0 或 1";; esac; [ "${EUHP:-0}" = 1 ] && [ "$KIND" != eunoia ] && ab "EUHP=1 只用於 Eunoia（eu:*）"
case "$KIND:$PHYBIN" in eunoia:/s/eu/bin/ldpc_slot_eu|eunoia:/s/v2/euhp/bin/ldpc_slot_euhp|*:/s/v2/hp/bin/ldpc_slot_hp) ;; *) ab "實體層程式不符（$KIND 用了 $PHYBIN）";; esac
PHYPRIO=0; INFPRIO=${INFPRIO:-0}; TRPRIO=${TRPRIO:-0}; PEXP="0 0"; SPINF=-2; [ "$KIND" = none ] && DIRN=不隔離 || DIRN=隔離   # v3e（P159）：兩個方向相同，全 MPS 0；推論 stream −2
[ -n "$W_SP_INFPRIO" ] && ab "W_SP_INFPRIO 由 run_v3e 決定（推論 −2），不接受外部設定"
PHYSP="−5（ldpc_slot_hp 最高 stream）"; [ "$KIND" = eunoia ] && { [ "${EUHP:-0}" = 1 ] && PHYSP="−5（ldpc_slot_euhp 最高 stream）" || PHYSP="無（EU 實體層無優先權：ldpc_slot_eu 預設 stream，與訓練同為 MPS 0／stream 0，只靠 SM 遮罩隔開）"; }
[ "$INFPRIO $TRPRIO" = "$PEXP" ] || ab "MPS 優先序不符（$DIRN 方向 第一層 $L1）：推論 $INFPRIO 訓練 $TRPRIO，應為 推論 ${PEXP% *} 訓練 ${PEXP#* }"
INFSERVE=${INFSERVE:-conc}; case $INFSERVE in conc) ;; seq) ab "v3e 不支援 INFSERVE=seq（seq 的推論在預設 stream，拿不到 −2）";; *) ab "INFSERVE 只能是 conc";; esac
INFPICK=${INFPICK:-batch}; case $INFPICK in batch|period|layer) ;; *) ab "INFPICK 只能是 batch、period 或 layer";; esac   # 階段 1f：每批發射當下選階（batch）｜週期開頭選一次（period，消融）；1h：layer＝波束逐層發射、每層前選階（測試中，預設不變）
NJ=$(python3 -c "import json;print(len({(j['cell'],j['model']) for j in json.load(open('$JF'))}))")   # v3：容器數（(cell, 模型) 組數），用於 T0 前置與逾時
NI=$(python3 -c "import json;print(len(json.load(open('$JF'))))")
CK=(--t0 0 --ctl /tmp --policy "$POL" --jobs "$JF" --dur 1 --out /dev/null --mode "$CMA" --infplan "$V2_INF" "${CX[@]}" $CTLARGS)
for tb in $(echo " $CTLARGS " | grep -oE -- "--(tab|mtab) [^ ]+" | awk '{print $2}'); do   # 查表：舊表（批次鍵）印 TAB_LEGACY；STAGE=eval（V2_STRICT_TAB=1）拒跑
  python3 -B $V/load_v2.py checktab "$tb" "$V2_INF" >/dev/null 2>$V/out/.${N}_tab.err || ab "$(tail -1 $V/out/.${N}_tab.err)"; done
SPTAB=""; for tb in $(echo " $CTLARGS " | grep -oE -- "--(tab|mtab) [^ ]+" | awk '{print $2}'); do   # v3e：查表是否以只用 stream 的設定量的
  sc=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));m=d.get('_meta') or d.get('meta') or {};print(m.get('prio_scheme','舊（兩者並用）'))" "$tb" 2>/dev/null); [ "$sc" = stream_only_P159 ] || SPTAB="$SPTAB $(basename $tb)=$sc"; done
if [ -n "$SPTAB" ]; then [ "$STRICT_SP_TAB" = 1 ] && ab "STRICT_SP_TAB=1：查表不是只用 stream 量的：$SPTAB"; echo "SPTAB 警告 $N：查表不是只用 stream（P159）量的：$SPTAB（相容性測試可用；正式數據須用重量的表）"; fi
if [ "$CTL" = ctlM_v3d.py ]; then MTF=$(echo " $CTLARGS " | grep -oE -- "--mtab [^ ]+" | awk '{print $2}'); [ -s "$MTF" ] || ab "Mudi 需要 --mtab"   # 階段 1b：每種作業模型都要有自己的曲線
  python3 -B -c "import sys,json;sys.path.insert(0,'$V');import mudi_fit_v2 as m;m.check_models(json.load(open('$MTF')),[j['model'] for j in json.load(open('$JF'))])" 2>$V/out/.${N}_mt.err || ab "$(tail -1 $V/out/.${N}_mt.err)"; fi
case $CTL in ctl_v3d.py|ctlG2_v2.py|ctl_fix_v3d.py|ctlG2_fix_v3d.py|ctl_v8.py) python3 -B $V/$CTL --check 1 "${CK[@]}" >/dev/null 2>$V/out/.${N}_chk.err || ab "控制器參數檢查失敗：$(tail -1 $V/out/.${N}_chk.err)";; esac
LEADMS=""; [ "$W8" = 1 ] && LEADMS=" Weaver 甲提前公布 $(python3 -c "import json;print(json.load(open('$SJ')).get('lead_ms'))") ms"
echo "V3ERUN $N | CHAINW=$CHAINW | 優先權＝只用 stream（P159）：MPS 全 0；stream 實體層 $PHYSP、推論 $SPINF、訓練 0 | V2_TDD $V2_TDD V2_DUR $V2_DUR$LEADMS | CHAIN=$CHAIN（ctlwrap_v3c） QSMAP「$QSMAP」 W8=${W8:-0} TRX=$TRX TRXL=$TRXL（控制器 mode $CMA） TRW=${TRW:-無} MICRO=$MICRO（訓練工作者 $WJ） | SCEN $SCEN STAGE $STAGE 段=$V2_SEG | 流量 $V2_SCHED | 實體層排程 $PHYSCH | c=$V2_C 作業實例 $NI 個、容器 $NJ 個 ($JF) | 推論計畫 $V2_INF（n 來源 $V2_NSRC） | 第一層 $L1（AI/控制器 $MA，$KIND） 第二層 $POL 控制器 $CTL | SYNCMODE=$SYNCMODE WAITMODE=$WAITMODE 實體層程式 $PHYBIN MPS 優先序 實體層 $PHYPRIO 推論 $INFPRIO 訓練 $TRPRIO（$DIRN） 推論服務 $INFSERVE 選階 $INFPICK QoE 週期 ${QPER:-1000} ms | GPU $U | DUR $DUR"
# ---------- 起容器 ----------
mkdir -p $V/out $V/ctl/$N $V/cut; rm -f $V/out/${N}_* $V/ctl/$N/*; chmod 777 $V/ctl/$N
CUT=$V/cut/${N}_sched.txt; awk -v c=$DUR '$1+0 < c*1e6' "$PHYSCH" > $CUT; [ -s $CUT ] || ab "截斷後的實體層排程為空"
PC=(); AC=(); [ -n "$PHYCPUS" ] && PC=(--cpuset-cpus=$PHYCPUS); [ -n "$AICPUS" ] && AC=(--cpuset-cpus=$AICPUS)
T0=$(python3 -c "import time;print(time.time()+${LEAD0:-40}+${LEADJ:-4}*$NJ)")
G=(--ipc=host --gpus "device=$U" -v /run/nvidia-mps/$U:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps)
AIC=("${AC[@]}" --user 1000 -e HOME=/tmp -e SYNCMODE=$SYNCMODE -e WAITMODE=$WAITMODE "${G[@]}" -v $STG:/stage:ro -v $S:/g -v $W:/w)
[ "$KIND" = eunoia ] && AIC+=(-v $E/smc_build/$LIBV:/smclib:ro -e LD_LIBRARY_PATH=/smclib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 -e LIBSMCTRL_MASK=ff -e CUDA_DEVICE_MAX_CONNECTIONS=2)   # P131：libsmctrl 預設 8 會耗盡 MPS 共用佇列，設回 MPS 預設 2
PHYE=(-e CUDA_MPS_CLIENT_PRIORITY=$PHYPRIO); AICI=("${AIC[@]}" -e CUDA_MPS_CLIENT_PRIORITY=$INFPRIO -e W_SP_INFPRIO=$SPINF); AICJ=("${AIC[@]}" -e CUDA_MPS_CLIENT_PRIORITY=$TRPRIO)   # v3e：只有推論容器帶 W_SP_INFPRIO
pr(){ local v=""; for x in "$@"; do case $x in CUDA_MPS_CLIENT_PRIORITY=*) v=${x#*=};; esac; done; echo "${v:-未設}"; }
sp(){ local v=""; for x in "$@"; do case $x in W_SP_INFPRIO=*) v=${x#*=};; esac; done; echo "${v:-未設}"; }   # v3e：組好的參數裡的推論 stream 優先權   # 組好的參數裡最後一個（docker 以後者為準）
[ "$(pr "${PHYE[@]}") $(pr "${AICI[@]}") $(pr "${AICJ[@]}")" = "$PHYPRIO $PEXP" ] || ab "組好的 docker 參數優先序不符：實體層 $(pr "${PHYE[@]}") 推論 $(pr "${AICI[@]}") 訓練 $(pr "${AICJ[@]}")"
[ "$(sp "${PHYE[@]}") $(sp "${AICI[@]}") $(sp "${AICJ[@]}")" = "未設 $SPINF 未設" ] || ab "組好的 docker 參數 stream 優先權不符：實體層 $(sp "${PHYE[@]}") 推論 $(sp "${AICI[@]}") 訓練 $(sp "${AICJ[@]}")（應為 未設 $SPINF 未設）"
PF=$V/out/${N}_prio.tsv; printf "role\tjid\tmps_client_priority\tcontainer\tw_sp_infprio\n" > $PF
ids="$(docker run -d --rm "${PC[@]}" "${G[@]}" "${PHYE[@]}" -v $CU/src/a_25.3.2:/opt/nvidia/cuBB -v $W:/w -v $S:/s -w /opt/nvidia/cuBB/build.x86_64 --entrypoint /bin/bash nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb \
  -c "$PHYBIN --mode trace --rate 0.67 --maxcw 640 --sched $(cpath $CUT /s/) $PX --t0 $T0 --out /s/v2/out/${N}_ldpc.csv$([ "$W8" = 1 ] && echo " > /s/v2/out/${N}_phy.log 2>&1")")"
printf "phy\t-\t$(pr "${PHYE[@]}")\t$ids\t$(sp "${PHYE[@]}")\n" >> $PF
WK="--mode $MA --t0 $T0 --plan $(cpath $([ $KIND = weaver ] || [ $KIND = yyr ] || [ $KIND = slottier ] || [ $KIND = eunoia ] && echo $PHYSCH || echo $V2_SCHED) /g/) --look 80 --dur $DUR"
ai(){ local tag=$1 wk=$2; shift 2; local AIC=("${AICJ[@]}"); [ "$tag" = infer ] && AIC=("${AICI[@]}")   # 推論容器 AICI、訓練容器 AICJ（只差 W_SP_INFPRIO）
  if [ "$KIND" = eunoia ]; then docker run -d --rm "${AIC[@]}" pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime bash -c \
      "python /g/euagent_v3c.py --traj /g/v2/trajEu/${TG}_ai.npy --t0 $T0 --dur $DUR --out /g/v2/out/${N}_agent_$tag.json > /g/v2/out/${N}_agent_$tag.log 2>&1 & exec python $wk $WK $* > /g/v2/out/${N}_wlog_$tag.txt 2>&1"   # P130：Eunoia 分支也存工作者輸出
  else docker run -d --rm "${AIC[@]}" pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime bash -c 'exec python "$@" > "$0" 2>&1' /g/v2/out/${N}_wlog_$tag.txt $wk $WK "$@"; fi; }   # 階段 1g：工作者輸出存檔（11-28 lstm643 無故結束、--rm 沒留 log）
cid=$(ai infer $WI --role infer --serve $INFSERVE --pick $INFPICK --infplan $(cpath $V2_INF /g/) --period 80 --qperiod ${QPER:-1000} "${IX[@]}" --ctl /g/v2/ctl/$N --out /g/v2/out/${N}_infer.json); ids="$ids $cid"
printf "infer\t-\t$(pr "${AICI[@]}")\t$cid\t$(sp "${AICI[@]}")\n" >> $PF
while read cell model; do   # v3：每個 (cell, 模型) 一個容器，容器內 jobhost_v3.py 承載該組的每個實例（工作者參數與 run_v2.sh 逐字相同，--model/--steps/--jid/--out 由 jobhost 依實例填）
  X=("${JX[@]}"); [ "$TRX" = 1 ] && X+=(--mode static:$TRXL); [ -n "$TRW" ] && X+=(--mode traj:$TRW); [ "$MICRO" != 1 ] && [ "$model" = beam ] && X+=(--micro $MICRO); [ "$WVFAST" = 1 ] || X+=(--lazy 1); case "$POL:$CTL" in gpucoloG:*|gpucoloF:*|*:ctlG2_v2.py|*:ctlG2_fix_v2.py|*:ctlG2_fix_v3d.py) X+=(--qsteps $(qs $model));; esac; [ "$WVFAST" = 1 ] && X+=($(lv $model))
  grp=$model$cell
  cid=$(ai grp_$grp /g/v2/jobhost_v3c.py --serial $CHAIN --jobs $(cpath $JF /g/) --cell $cell --model $model --ctl /g/v2/ctl/$N --outp /g/v2/out/$N --worker $WJ -- --role job --batch 64 "${X[@]}" --ctl /g/v2/ctl/$N); ids="$ids $cid"
  printf "job\t$grp\t$(pr "${AICJ[@]}")\t$cid\t$(sp "${AICJ[@]}")\n" >> $PF
done < <(python3 -c "
import json
seen = []
for j in sorted(json.load(open('$JF')), key=lambda j: (j['cell'], ['beam', 'lstm64', 'qoe'].index(j['model']))):
    k = (j['cell'], j['model'])
    if k not in seen: seen.append(k); print(*k)")
python3 -B $V/ctlwrap_v3c.py $V/$CTL --wrap-chain $CHAIN --t0 $T0 --ctl $V/ctl/$N --policy $POL --jobs $JF --dur $DUR --out $V/out/${N}_ctl.json --mode $CMA --plan $([ $KIND = weaver ] || [ $KIND = yyr ] || [ $KIND = slottier ] || [ $KIND = eunoia ] && echo $PHYSCH || echo $V2_SCHED) --look 80 --infplan $V2_INF "${CX[@]}" $CTLARGS > $V/out/${N}_ctl.log 2>&1 &
LEADS=$(python3 -c "print(int(${LEAD0:-40}+${LEADJ:-4}*$NJ))"); TMO=$(python3 -c "print(int($DUR+240+${LEADJ:-4}*$NJ))")
[ -n "$SNAP" ] && ( sleep $((LEADS+10)); nvidia-smi > $SNAP ) &
timeout $TMO docker wait $ids >/dev/null 2>&1; rc=$?; [ $rc = 124 ] && { docker rm -f $ids >/dev/null 2>&1; echo "$N TIMEOUT"; }; wait
# ---------- 摘要（所有做法同一段程式） ----------
python3 -B - "$N" "$JF" "$POL" "$L1" "$KIND" "$V2_SCHED" "$V2_INF" "$TG" "$DUR" "$PEXP" "${W8:-0}" "$CHAIN" "${EUHP:-0}" "$SPINF" <<'PY'
import csv, json, sys, glob, os, collections, numpy as np
n, jf, pol, l1, kind, sched, inf, tg, dur = sys.argv[1:10]; V = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2/"; O = V + "out/"; out = dict(name=n, policy=pol, l1=l1, kind=kind, sched=sched, infplan=inf)
try:
    J = {j["jid"]: j for j in json.load(open(jf))}; r = [x for x in csv.DictReader(open(O + n + "_ldpc.csv")) if x.get("lat_us") not in (None, "")]; out["phy_rows"] = len(r); r2 = r[200:]
    l = np.array([float(x["lat_us"]) for x in r2]); out.update(phy_gt1ms=float(np.mean(l > 1000)), phy_p99_us=float(np.percentile(l, 99)) if len(l) else None)
    i = json.load(open(O + n + "_infer.json")); R = [json.load(open(f)) for f in glob.glob(O + n + "_job_*.json")]
    ct = collections.defaultdict(list); ms = collections.defaultdict(list); unf = 0; late = 0
    for x in R:
        j = J[x["jid"]]
        if x.get("ms_per_step"): ms[j["model"]].append(x["ms_per_step"])
        if not x["finished"]: unf += 1; continue
        c = x["end"] - j["arr"]; ct[j["model"]].append(c); late += x["end"] > j["deadline"]
    allc = [c for v in ct.values() for c in v]; ex = ""
    miss = sorted(set(J) - {x["jid"] for x in R}); unf += len(miss); out["jobs_missing"] = miss   # 階段 1g：沒留結果的作業算未完成，並標出來
    if miss: print(f"JOBMISSING {n} {miss}（見 out/{n}_wlog_<jid>.txt）")
    out.update(jobs=len(R), jobs_expected=len(J), unfinished=unf, completion_mean=float(np.mean(allc)) if allc else None, completion_max=float(np.max(allc)) if allc else None,
               infer=dict((k, i.get(k)) for k in ("cells", "n", "n_expected", "p50", "p99", "miss_ratio", "dropped", "req_total", "req_expected", "batches_per_period_mean", "qoe", "gpu_mem_alloc_mb", "gpu_mem_reserved_mb")))
    if kind in ("ours", "hold_ablation"):   # 事後核對：實體層每時槽實際切到的階（sm 欄）＝保留階
        sys.path.insert(0, V); import resv_v2; sm = np.array([int(x["sm"]) for x in r]); k = (np.array([float(x["sched_us"]) for x in r]) // 500).astype(int)
        Rv = resv_v2.traj("hold:" + l1.split(":", 1)[1], sched); out["phy_eq_resv"] = float(np.mean(sm == Rv[k])); ex += f" | HZ phy==resv {out['phy_eq_resv'] * 100:.2f}% phy mean {sm.mean():.1f} SM"
    if kind == "weaver":
        w = json.load(open(V + "wv/" + l1[5:] + "_stat.json")); d = w["defer_ms_deferred_only"]; ex += f" | WV deferred {w['cb_deferred_frac'] * 100:.2f}% p99 {d['p99']:.1f} ms resv mean {w['mean_sm']:.1f} SM lut==col3 {w.get('lut_eq_col3', float('nan')) * 100:.1f}%"
        Y = [x["yield_raise_ms"] for x in R if x.get("yield_raise_ms")]
        if Y: ex += f" | YLD p50 中位 {np.median([y['p50'] for y in Y]):.2f} p99 最差 {max(y['p99'] for y in Y):.2f} ms"
    if kind == "weaver" and sys.argv[11] == "1":   # run_v8.sh 的 V8 核對（逐字搬入）
        import re
        try: PL = open(O + n + "_phy.log").read()
        except FileNotFoundError: PL = ""; ex += " | V8 phy.log 缺（乾跑的假實體層不寫）"
        gm = {int(a): int(b) for a, b in re.findall(r"green context (\d+) -> (\d+) SMs", PL)}
        sm = np.array([int(x["sm"]) for x in r]); su = sorted(set(sm.tolist())); okc = all(gm.get(v) == v for v in su)
        sys.path.insert(0, V); import resv_v8; Ft = resv_v8.traj(l1, sched); k = (np.array([float(x["sched_us"]) for x in r]) // 500).astype(int); kk = k < len(Ft)
        cut = np.loadtxt(V + "cut/" + n + "_sched.txt"); col3 = cut[:, 2].astype(int); eq3 = float(np.mean(sm == col3[:len(sm)])) if len(sm) <= len(col3) else float("nan")
        ge = float(np.mean(Ft[k[kk]] >= sm[kk])); w84 = sum(x.get("wait84", 0) for x in R + [i])
        u, c_ = np.unique(sm, return_counts=True); out["v8"] = dict(phy_ctx=gm, phy_tiers_used=su, phy_ctx_ok=okc, phy_eq_col3=eq3, ai_ge_phy=ge, wait84=w84, phy_tier_share={int(a): float(b / c_.sum()) for a, b in zip(u, c_)})
        ex += f" | V8 phyctx {'OK' if okc else 'BAD'} {gm} used {su} | phy==col3 {eq3 * 100:.2f}% ai>=phy {ge * 100:.2f}% wait84 {w84}"
    if kind == "slottier":   # P174：實體層每時槽實際切到的階＝軌跡階
        y = json.load(open(V + "traj/" + l1[5:] + ".json")); sm = np.array([int(x["sm"]) for x in r]); k = (np.array([float(x["sched_us"]) for x in r]) // 500).astype(int)
        Ft = np.load(V + "traj/" + l1[5:] + ".npy"); kk = k < len(Ft); out["phy_eq_traj"] = float(np.mean(sm[kk] == Ft[k[kk]]))
        out["job_modes"] = dict(collections.Counter(str(x.get("mode")) for x in R)); out["infer_mode"] = i.get("mode"); ex += f" | TRXCHK job {out['job_modes']} infer {out['infer_mode']}"
        ex += f" | ST tail {y['tail_slots']} lead {y['lead_ms']} ms mean {y['mean_sm']:.1f} SM reconf/s {y['reconfig_per_s']:.1f} phy==traj {out['phy_eq_traj'] * 100:.2f}% phy mean {sm.mean():.1f} SM"
    if kind == "yyr":
        y = json.load(open(V + "traj/" + l1[5:] + ".json")); ex += f" | YYR mean {y['mean_sm']:.1f} SM reconfigs {y['reconfigs']} under_need {y['under_need_ratio'] * 100:.2f}%"
    if kind == "eunoia":
        w = json.load(open(V + "eu/" + tg + "_stat.json")); AL = [i] + R; nl = sum(bool(x.get("smc_wrapper_loaded")) and bool(x.get("smc_memfd")) for x in AL); AG = []
        for f in glob.glob(O + n + "_agent_*.json"):
            try: AG.append(json.load(open(f)))
            except Exception: pass
        ex += f" | EU phy mean {w['mean_phy_sm']:.1f} SM AI yield mean {w['mean_ai_yield_sm']:.1f} under {w['under_active'] * 100:.2f}% | SMC loaded {nl}/{len(AL)} agents {sum(bool(a.get('found')) for a in AG)}/{len(AG)}"
    import csv as _c; PR = list(_c.DictReader(open(O + n + "_prio.tsv"), delimiter="\t")); pe = sys.argv[10].split()   # 階段 1d：每個容器的 MPS 優先序（啟動時）＋工作者行程內讀到的值
    cnt = lambda role: dict(collections.Counter(x["mps_client_priority"] for x in PR if x["role"] == role)); seen_i = i.get("mps_client_priority"); seen_j = dict(collections.Counter(str(x.get("mps_client_priority")) for x in R if x.get("worker", "w_v2.py").startswith(("w_v2", "w_v8"))))   # w_WvL_v2.py 不記，只看容器參數
    ok_p = all(x["mps_client_priority"] == ("0" if x["role"] == "phy" else pe[0] if x["role"] == "infer" else pe[1]) for x in PR) and str(seen_i) == pe[0] and set(seen_j) == {pe[1]} and len(PR) == 2 + len({(j["cell"], j["model"]) for j in J.values()})   # v3：每個 (cell, 模型) 一個容器
    out["mps_priority"] = dict(phy=cnt("phy"), infer=cnt("infer"), job=cnt("job"), infer_seen=seen_i, job_seen=seen_j, expected=dict(infer=pe[0], job=pe[1]), ok=ok_p, serve=i.get("serve"), streams=i.get("streams"), stream_ctx_match=i.get("stream_ctx_match"))
    pv = f"PRIO phy {cnt('phy')} infer {cnt('infer')} job {cnt('job')} seen inf {seen_i} job {seen_j} {'OK' if ok_p else 'MISMATCH'} SERVE {i.get('serve')} |"; ex += f" | streams {i.get('streams')} ctxok {i.get('stream_ctx_match')}"
    euhp = sys.argv[13] == "1"; spi = sys.argv[14]; okh = None   # v3e（P159）：stream 優先權核對
    if kind != "eunoia" or euhp:   # 實體層 hp stream 實際取得的優先序（應＝裝置範圍的 greatest＝−5）
        try:
            P_ = [l.split() for l in open(O + n + "_ldpc.csv.prio") if l.strip()]; okh = len(P_) > 0 and all(x[x.index("got") + 1] == x[x.index("greatest") + 1] == "-5" for x in P_)
            pv += f" PHYSTREAM {'OK' if okh else 'MISMATCH'}"; ex += " | PHYSTREAM " + " ; ".join(" ".join(x) for x in P_); out["phy_stream"] = [" ".join(x) for x in P_]
        except Exception as e: okh = False; pv += " PHYSTREAM MISMATCH"; ex += f" | PHYSTREAM 無紀錄 {e!r}"
    else: pv += " PHYSTREAM 無（EU 實體層無優先權）"
    W_ = [x for x in R if x.get("worker", "").startswith(("w_v2", "w_v8")) and not x.get("worker", "").startswith("w_WvL")]
    Wst = [x for x in W_ if x.get("steps")]   # 有走步的實例（沒放行的不建 CUDA context，沒有 stream 紀錄）
    spc_env = {x["role"]: x.get("w_sp_infprio") for x in PR}; env_ok = all((x.get("w_sp_infprio") == spi) == (x["role"] == "infer") for x in PR)
    isp = i.get("sp_inf_stream_prio") or {}; inf_ok = bool(isp) and all(set(v) == {spi} for v in isp.values()) and str(i.get("sp_env_infprio")) == spi and i.get("sp_prio_range") == [0, -5]
    jc = collections.Counter(str(x.get("sp_cur_stream_prio")) for x in Wst); je = collections.Counter(str(x.get("sp_env_infprio")) for x in Wst); jr = collections.Counter(str(x.get("sp_prio_range")) for x in Wst)
    job_ok = (not Wst or (set(jc) == {"0"} and set(je) == {"None"} and set(jr) == {"[0, -5]"}))
    sp_err = [x.get("sp_err") for x in W_ + [i] if x.get("sp_err")]
    ok_sp = env_ok and inf_ok and job_ok and not sp_err and (okh is not False)
    out["sp_priority"] = dict(scheme="stream_only_P159", phy_stream_ok=okh, phy_note=None if okh is not None else "Eunoia ldpc_slot_eu：實體層無優先權", infer_stream=isp, infer_env=i.get("sp_env_infprio"), infer_range=i.get("sp_prio_range"),
                              job_cur_stream=dict(jc), job_env=dict(je), job_range=dict(jr), jobs_with_steps=len(Wst), container_env_ok=env_ok, sp_err=sp_err, ok=ok_sp)
    pv += f" SP inf {isp} job {dict(jc)}（{len(Wst)} 個有走步）env {'OK' if env_ok else 'BAD'} {'SPOK' if ok_sp else 'SPMISMATCH'} |"
    ly = i.get("layer") or {}
    if ly: ex += f" | LAYER n {ly.get('n_layers')} launches {ly.get('launches')} rise {ly.get('rise')} ({(ly.get('rise_frac') or 0) * 100:.2f}%) lv {ly.get('level_counts')} issue {ly.get('issue_ms_per_layer_mean') or float('nan'):.3f} ms/層 {ly.get('issue_ms_per_period_mean') or float('nan'):.2f} ms/週期 wall {ly.get('wall_ms_per_layer_mean') or float('nan'):.2f} ms/層"
    ra = i.get("rise_after_launch") or {}; rf = i.get("rise_after_launch_frac") or {}; ex += f" | PICK {i.get('pick')} rise beam {ra.get('beam')} ({(rf.get('beam') or 0) * 100:.2f}%) qoe {ra.get('qoe')} lv {i.get('launch_level_counts')}"
    mp = i.get("mempool") or {}; ex += f" | INFMEM alloc {mp.get('alloc_conf')} internal_deps {mp.get('internal_deps')} warm {mp.get('after_warm_reserved_mb', float('nan')):.0f} high {mp.get('reserved_high_mb', float('nan')):.0f} used_high {mp.get('used_high_mb', float('nan')):.0f} MiB"
    rs = [x.get("restarts", 0) for x in R]
    if any(rs): ex += f" | MPS restarts {sum(rs)}"
    try:
        d = np.loadtxt(V + "ctl/" + n + "/inflat.log", ndmin=2); te = max(x["end"] for x in R if x["finished"]); d = d[d[:, 0] <= te]; jm = float(np.mean((d[:, 1] < 0) | (d[:, 1] > 80)) * 100)
    except Exception: jm = float("nan")
    try: c = json.load(open(O + n + "_ctl.json")); npz = sum(1 for e in c["log"] if e[1] == "pause")
    except Exception: npz = -1
    Q = [x.get("syncmode", {}) for x in R + [i]]; sf = sorted({hex(v["flags"]) for q in Q for k, v in q.get("sync_ctx", {}).items() if k != "err"}); prc = sorted({str(q.get("primary_setflags_rc")) for q in Q})
    q = i.get("qoe") or {}
    out.update(infer_miss_during_jobs_pct=jm, pauses=npz, sync_flags=sf, primary_rc=prc)
    try: mg = c.get("memgate") or {}
    except Exception: mg = {}
    ld = [x["load_s"] for x in R if x.get("load_s") is not None]; out.update(memgate={k: mg.get(k) for k in ("cap_mb", "peak_mb", "waits", "wait_total_s", "wait_max_s", "still_waiting_at_end")}, memgate_log=mg.get("log"),
        load_s=dict(n=len(ld), mean=float(np.mean(ld)) if ld else None, max=float(np.max(ld)) if ld else None, by_model={m: float(np.mean([x["load_s"] for x in R if x.get("load_s") is not None and J[x["jid"]]["model"] == m])) for m in sorted({J[x["jid"]]["model"] for x in R if x.get("load_s") is not None})}))
    ex += f" | MEM cap {mg.get('cap_mb')} peak {mg.get('peak_mb')} MiB waits {mg.get('waits')} (total {mg.get('wait_total_s')} s max {mg.get('wait_max_s')} s, still waiting {mg.get('still_waiting_at_end')}) | LOAD n {len(ld)} mean {np.mean(ld) if ld else float('nan'):.2f} max {np.max(ld) if ld else float('nan'):.2f} s（已含在完成時間內）"
    # ---- v3（P147）：定期到達的逐實例統計 ----
    D_ = float(dur); RJ = {x["jid"]: x for x in R}; rows = []; PM = {}
    for jid, j in sorted(J.items(), key=lambda t: (t[1]["arr"], t[1]["ord"])):
        x = RJ.get(jid, {}); fin = bool(x.get("finished")); e_ = x.get("end"); due = j["deadline"] <= D_ + 1e-9; ns = bool(x.get("never_started"))   # 沒有結果檔的（行程當掉）不算從未放行，另列 jobs_missing
        frac = min((x.get("steps") or 0) / j["steps"], 1.0); lt = (fin and e_ > j["deadline"]) or (not fin and due)
        rows.append((jid, j["model"], j.get("cell"), j.get("k", 0), j["arr"], j["deadline"], x.get("go_t"), x.get("start"), e_, int(fin), int(lt), int(due), int(ns), x.get("steps") or 0, j["steps"], x.get("load_s"), (e_ - j["arr"]) if fin else None, (e_ - j["deadline"]) if fin and e_ > j["deadline"] else None, frac * j["est"], j["est"]))
    with open(O + n + "_inst.tsv", "w") as f_:
        f_.write("jid\tmodel\tcell\tk\tarr\tdeadline\tgo_t\tstart\tend\tfinished\tlate\tdue_in_dur\tnever_started\tsteps\tsteps_target\tload_s\tresponse_s\ttardiness_s\twork_done_s\test_s\n")
        for r_ in rows: f_.write("\t".join("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r_) + "\n")
    for m_ in sorted({r_[1] for r_ in rows}) + ["all"]:
        S_ = [r_ for r_ in rows if m_ == "all" or r_[1] == m_]; Du = [r_ for r_ in S_ if r_[11]]; rs_ = [r_[16] for r_ in S_ if r_[16] is not None]; td_ = [r_[17] for r_ in S_ if r_[17] is not None]
        PM[m_] = dict(instances=len(S_), due_in_dur=len(Du), finished=sum(r_[9] for r_ in S_), on_time=sum(r_[9] and not r_[10] for r_ in S_), on_time_due=sum(r_[9] and not r_[10] for r_ in Du),
                      on_time_rate_due=(sum(r_[9] and not r_[10] for r_ in Du) / len(Du)) if Du else None, late_finished=sum(r_[9] and r_[10] for r_ in S_), due_unfinished=sum((not r_[9]) for r_ in Du),
                      never_started=sum(r_[12] for r_ in S_), started_unfinished=sum((not r_[9]) and not r_[12] for r_ in S_),
                      norm_throughput=(sum(r_[18] for r_ in Du) / sum(r_[19] for r_ in Du)) if Du else None, work_done_per_s=sum(r_[18] for r_ in S_) / D_,
                      response_mean=float(np.mean(rs_)) if rs_ else None, response_p95=float(np.percentile(rs_, 95)) if rs_ else None, response_max=float(max(rs_)) if rs_ else None,
                      tardiness_mean=float(np.mean(td_)) if td_ else None, tardiness_max=float(max(td_)) if td_ else None)
    GR = []
    for f_ in glob.glob(O + n + "_grp_*.json"):
        try: GR.append(json.load(open(f_)))
        except Exception: pass
    mlx = (c.get("maxload") if isinstance(c, dict) else None) or {}
    GR_ = []
    for f_ in glob.glob(O + n + "_grp_*.json"):
        try: GR_.append(json.load(open(f_)))
        except Exception: pass
    LG_ = [e_ for e_ in ((c.get("log") if isinstance(c, dict) else None) or []) if isinstance(e_, (list, tuple)) and len(e_) >= 3 and isinstance(e_[2], str) and e_[2] in J]
    pz = collections.Counter(e_[2] for e_ in LG_ if e_[1] == "pause"); stt = sorted({e_[2] for e_ in LG_ if e_[1] == "start"} | set(pz))
    pzs = dict(jobs_started=len(stt), pauses_total=sum(pz.values()), per_started_mean=(sum(pz.values()) / len(stt)) if stt else None, per_job_max=max(pz.values()) if pz else 0,
               by_model={m_: sum(v for k_, v in pz.items() if J[k_]["model"] == m_) for m_ in sorted({j["model"] for j in J.values()})})
    # v3c：chain 被擋由結果檔算——同 chain 依 (arr, ord) 排，有效到達＝max(arr, 上一個的 end)；上一個沒做完且本實例 arr<DUR → 到結束都沒看見
    byc = {}
    for jid_, j_ in sorted(J.items(), key=lambda t: (t[1]["arr"], t[1]["ord"])): byc.setdefault(j_.get("chain", jid_), []).append(jid_)
    CH = []
    if sys.argv[12] == "1":
        for l_ in byc.values():
            for a_, b_ in zip(l_, l_[1:]):
                xa = RJ.get(a_, {}); ea = xa.get("end") if xa.get("finished") else None; ab_ = J[b_]["arr"]
                CH.append((b_, ab_, None if ea is None else max(ab_, ea), None if ea is None else max(0.0, ea - ab_)))
    hb = [h_[3] for h_ in CH if h_[3] is not None and h_[3] > 0]; nv = sum(1 for h_ in CH if h_[3] is None)
    hp_ = sum(len(g_.get("held_by_pred") or {}) for g_ in GR_)
    chs = dict(chain=int(sys.argv[12]), with_pred=len(CH), held=len(hb), held_mean_s=float(np.mean(hb)) if hb else 0.0, held_max_s=float(max(hb)) if hb else 0.0, never_visible=nv, jobhost_guard_triggered=hp_,
               eff_arr={h_[0]: h_[2] for h_ in CH})
    fa = [r_ for r_ in rows if r_[9]]; otf = (sum(1 for r_ in fa if not r_[10]) / len(fa)) if fa else None
    out["periodic"] = dict(pauses=pzs, chain_hold=chs, on_time_among_finished=otf, maxload=mlx, per_model=PM, groups=len(GR), startcrash_retries=sum(sum(g_.get("startcrash_retries", {}).values()) for g_ in GR), dur=D_,
                           defs=dict(norm_throughput="期限落在 DUR 內的實例：Σ 已做的單獨跑秒數（est×完成步比例）÷ Σ est（0–1）；work_done_per_s＝所有實例已做的單獨跑秒數 ÷ DUR", on_time_rate_due="期限落在 DUR 內的實例中，完成且 end≤deadline 的比例", late="完成但 end>deadline，或期限在 DUR 內仍未完成"))
    json.dump(out, open(O + n + "_sum.json", "w"), ensure_ascii=False)
    fm = lambda v, k=".1f": "nan" if v is None else format(v, k)
    print(f"PERIODIC2 {n} | 暫停 共 {pzs['pauses_total']} 次、起過的作業 {pzs['jobs_started']} 個、平均每個 {fm(pzs['per_started_mean'], '.2f')} 次、單一最多 {pzs['per_job_max']} 次 {pzs['by_model']} | chain={chs['chain']} 有前置 {chs['with_pred']} 被擋 {chs['held']} 個（平均 {chs['held_mean_s']:.1f} s 最大 {chs['held_max_s']:.1f} s）到結束都沒看見 {chs['never_visible']} jobhost 保險觸發 {chs['jobhost_guard_triggered']} | 已完成者準時 {fm(None if otf is None else otf * 100)}%")
    print(f"PERIODIC {n} | " + " | ".join(f"{m_} 實例 {d_['instances']} 期限在內 {d_['due_in_dur']} 準時 {d_['on_time_due']}（{fm(None if d_['on_time_rate_due'] is None else d_['on_time_rate_due'] * 100)}%） 遲完成 {d_['late_finished']} 期限內未完成 {d_['due_unfinished']} 從未放行 {d_['never_started']} 正規化產出 {fm(d_['norm_throughput'], '.3f')} 回應 均 {fm(d_['response_mean'])} p95 {fm(d_['response_p95'])} s 遲到 均 {fm(d_['tardiness_mean'])} 最大 {fm(d_['tardiness_max'])} s" for m_, d_ in PM.items()) + f" | 容器 {len(GR)} 啟動當掉重起 {out['periodic']['startcrash_retries']} | 已載入作業 峰值 {mlx.get('peak')} 上限 {mlx.get('cap')} 被擋 {mlx.get('blocks')} 次")
    print(f"RESV3E {n:24s} {pol:8s} {l1:22s} {pv} jobs {len(R)}/{len(J)} unfinished {unf} late {late} | completion mean {np.mean(allc) if allc else float('nan'):6.1f} max {np.max(allc) if allc else float('nan'):6.1f} s | "
          + " ".join(f"{k} {np.mean(v):5.1f}s({np.mean(ms[k]):.1f}ms/step)" for k, v in sorted(ct.items()))
          + f" | PHY rows {len(r)} >1ms {np.mean(l > 1000) * 100 if len(l) else float('nan'):5.2f}% | beam cells {i.get('cells')} batches {i.get('n')}/{i.get('n_expected')} req {i.get('req_total')}/{i.get('req_expected')} p99 {i.get('p99') or float('nan'):6.1f} miss {i.get('miss_ratio', float('nan')) * 100:5.2f}% "
          + f"| QoE {q.get('n')}/{q.get('n_expected')} p99 {q.get('p99') or float('nan'):6.1f} miss {q.get('miss_ratio', float('nan')) * 100:5.2f}% | miss during jobs {jm:5.2f}% pauses {npz} | SYNC {sorted({str(x.get('syncmode')) for x in Q})} rc {prc} at_sync {sf}" + ex)
except Exception as e: import traceback; traceback.print_exc(); print("RESV3E", n, "ERROR", repr(e))
PY
