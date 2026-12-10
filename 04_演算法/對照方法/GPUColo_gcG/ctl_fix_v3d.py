# ctl_fix_v3d.py（12-01 新增，[8a1fe1·c39cc8]；P156 其他）：ctl_fix_v2.py 的複本（原檔未動）。唯一改動：GPUColo 原文 Sec. IV "The GPUColo controller on a GPU is dynamically created whenever the GPU becomes a co-located GPU"——
#   卡上沒有訓練時內層不更新 s（不累積）；卡上由「沒有訓練」變成「有訓練」時把 s 歸 0、內層從這一刻起算一整個 gper。
# 以下為 ctl_fix_v2.py 原註解：
# ctl_fix_v2.py（11-30 新增，[8a1fe1·c39cc8] 對照補正；由 ctl_v2.py（md5 05281af79f042b0620443e9485f97989）以 fix/mkcopies.py 產生，原檔未動）：只多策略 gpucoloF（gpucoloG 內層＋原文 first-fit 派工，--ffu）。
# ctl_v2.py（11-27 階段 1；patch_ctl_v2.py 由 ctlC.py 產生，原檔未動）：v2 共用的第二層控制器＝ctlC.py（ctlW.py 全部策略＋corunK／corunW）＋ctlG.py 的 gpucoloG（GPUColo 內層，逐行搬入）。
# v2 的改動只有：(1) 第一層軌跡改由 resv_v2（hold／traj／eu／static／none）；(2) 推論負載不再是 --batch／--bsched，而是 --infplan（與工作者同一檔，load_v2.InfLoad），
#   查表的推論鍵＝每 80 ms 總推論筆數的慢包絡（--nwin 毫秒，預設 1000，與 --rwin 同）；(3) 表拆出 _meta（舊表印 TAB_LEGACY）；(4) corun2 的剖析負載鍵改用 --cbatch。
# 以下為 ctlC.py 原註解：
# ctlC.py＝ctlW.py 的複本，11-26 新增 Corun（改用於訓練）兩個策略；其餘策略原封不動。差異表見 paper/11實驗重新調整/方法計畫討論/10_對照重現_Corun_GPUColo.md。
#  corunK：原文字面——查表得「單一個」並行上限 K（表的 _K 欄；Alg. 1 以原文判準量出，取最差組合），佇列前 K 個同跑；先到先做、隊頭不過就擋住後面、不暫停、不看回饋。
#  corunW：本文延伸——每種訓練模型各有上限 C（同一張原文判準表），不同種混跑以 Σ(1/C) ≤ 1 合併（原文沒有這條規則）；其餘同 corunK。
#  兩者的表都來自 --tab（chainCorunTab.py 產生的 tab_Corun.json），欄位＝--ckey（預設＝--mode 字串，即建表時的第一層條件）× --cbatch（預設 80，建表時的推論批次）；找不到欄位就直接結束，不會退回別的欄。
#  先到先做的順序＝(arr, ord)；ord 取作業檔的 ord 欄，沒有就用檔內位置。--check＝只檢查表與作業檔對得上就結束（runC.sh 啟動容器前先跑）。
# 訓練作業控制器（主機端）。作業以 go／pause／done／prog 檔與控制器溝通；推論延遲由 inflat.log 即時回饋；節流值寫在 thr 檔（每累積 48 ms 運算後休息的毫秒數，所有作業共用）。
# 策略：
#  all｜capN（先到先做，最多 N 個）｜capNs（最多 N 個，估計時間短者先）｜thr:<ms>（全放行＋固定節流，系統鑑別用）｜ptest（暫停測試）
#  corunO／corunS：Corun 查表，Σ(1/C)≤1，嚴格先到先做、非搶占；O＝原文判準的表（欄位 wo），S＝期限判準的表（欄位 ws）
#  gpucolo：全放行；每 4 秒以比例控制把推論平均延遲拉向 Lref：s ← s + (Lref − l)/m
#  aocl：全放行；每 0.4 秒看 ΔUAM 的正負號調整休息時間，p99 超過期限即退到安全值
#  ours：Σ ws ≤ 1；寬裕不足者先、其餘剩餘時間短者先；可暫停（步與步之間）
import sys, os, time, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--t0", type=float); ap.add_argument("--ctl"); ap.add_argument("--policy"); ap.add_argument("--jobs"); ap.add_argument("--dur", type=float); ap.add_argument("--out")
ap.add_argument("--slack", type=float, default=30.0); ap.add_argument("--lref", type=float, default=80.0); ap.add_argument("--m", type=float, default=-0.2); ap.add_argument("--eta", type=float, default=0.2); ap.add_argument("--tsafe", type=float, default=500.0); ap.add_argument("--ddl", type=float, default=80.0); ap.add_argument("--lbud", type=float, default=14.3)
ap.add_argument("--mode", default="static:32"); ap.add_argument("--plan", default=""); ap.add_argument("--look", type=float, default=80.0); ap.add_argument("--tab", default=""); ap.add_argument("--infplan", default=""); ap.add_argument("--nwin", type=float, default=1000.0); ap.add_argument("--mem", default=""); ap.add_argument("--rwin", type=float, default=1000.0); ap.add_argument("--guard", type=int, default=0); ap.add_argument("--ckey", default=""); ap.add_argument("--cbatch", default="80"); ap.add_argument("--check", type=int, default=0)
ap.add_argument("--tick", type=float, default=0.2); ap.add_argument("--twin", type=float, default=1.0); ap.add_argument("--gper", type=float, default=4.0); ap.add_argument("--smax", type=float, default=1000.0); ap.add_argument("--drop", default="ddl", choices=["ddl", "skip", "x1.5"]); ap.add_argument("--gcap", type=int, default=0); ap.add_argument("--ffu", default=""); A = ap.parse_args()   # 後六個＝ctlG.py 的參數
J = json.load(open(A.jobs)); st = {j["jid"]: "wait" for j in J}; log = []; pol = A.policy; C = A.ctl; thr_log = []; glog = []
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load_v2
if A.infplan and not os.path.exists(A.infplan): sys.exit(f"v2 控制器：找不到 --infplan {A.infplan}")
GATE = load_v2.MemGate(A.mem, J)
if pol in ("gpucoloG", "gpucoloF") and not (A.m < 0): sys.exit(f"ctl_v2: gpucoloG 的 --m 必須是負數（延遲對休息時間的斜率），目前 {A.m}")
if pol in ("ours2", "corun2") and not A.infplan: sys.exit(f"ctl_v2: 策略 {pol} 需要 --infplan（v2/inf/*.npz）")
for _i, _j in enumerate(J): _j.setdefault("ord", _i)
CINFO = {}
if pol in ("corunK", "corunW"):
    if not A.tab or not os.path.exists(A.tab): sys.exit(f"ctl_v2: 策略 {pol} 需要 --tab <tab_Corun.json>，目前是「{A.tab}」")
    CT = json.load(open(A.tab)); ck = A.ckey or A.mode; load_v2.split_tab(CT, "v2 " + pol)   # 舊 Corun 表印 TAB_LEGACY（評估段拒跑）
    try:
        CK = int(CT["_K"][ck][A.cbatch]); CC = {m: int(CT[m][ck][A.cbatch]) for m in sorted(set(j["model"] for j in J))}
    except KeyError as e: sys.exit(f"ctl_v2: 表 {A.tab} 沒有欄位 {e}（需要 模型／_K → {ck} → {A.cbatch}）；請先用同樣的第一層條件建表（chainCorunTab.py 的 CMODE）")
    if CK < 1 or min(CC.values()) < 1: sys.exit(f"ctl_v2: 表值小於 1：K={CK} C={CC}")
    CINFO = dict(K=CK, C=CC, ckey=ck, cbatch=A.cbatch); print("ctl_v2 table", pol, CINFO, flush=True)
if pol in ("ours2", "corun2") and (not A.tab or not os.path.exists(A.tab)): sys.exit(f"ctl_v2: 策略 {pol} 需要 --tab，目前是「{A.tab}」")
if A.check: sys.exit(0)
def setthr(v):
    open(f"{C}/thr.tmp", "w").write(f"{v:.2f}"); os.replace(f"{C}/thr.tmp", f"{C}/thr"); thr_log.append((round(time.time() - A.t0, 2), round(v, 2)))
class Lat:
    def __init__(s): s.off = 0; s.t = []; s.l = []
    def poll(s):
        try:
            with open(f"{C}/inflat.log") as f:
                f.seek(s.off); d = f.read(); k = d.rfind("\n")
                if k < 0: return
                s.off += k + 1
                for ln in d[:k].split("\n"):
                    a, b = ln.split(); s.t.append(float(a)); s.l.append(float(b))
        except FileNotFoundError: pass
    def win(s, now, w):   # 最近 w 秒的延遲；被丟棄的請求（-1）以 1.5 倍期限計
        i = len(s.t) - 1; out = []
        while i >= 0 and s.t[i] >= now - w: out.append(s.l[i] if s.l[i] >= 0 else 1.5 * A.ddl); i -= 1
        return np.array(out)
    def winG(s, now, w):   # ctlG.py gpucoloG 用（逐字搬入）：回傳（納入平均的延遲陣列, 視窗內被丟棄的筆數）
        i = len(s.t) - 1; out = []; nd = 0
        while i >= 0 and s.t[i] >= now - w:
            if s.l[i] >= 0: out.append(s.l[i])
            else:
                nd += 1
                if A.drop == "ddl": out.append(A.ddl)
                elif A.drop == "x1.5": out.append(1.5 * A.ddl)
            i -= 1
        return np.array(out), nd
def prog(j):
    try: return int(open(f"{C}/prog_{j['jid']}").read() or 0)
    except Exception: return 0
GEMPTY = True; L = Lat(); idle = 0.0; tk = 0.0; uam_prev = None; work_prev = None
# ours2：第二層跟隨第一層——依當下的實體層保留階（過去 rwin 毫秒內的最大值）與推論批次查表得各模型可並行的個數 C，權重＝1/C；guard＝1 時另以推論延遲回饋縮放預算
if pol in ("ours2", "corun2"):
    import resv_v2 as resv
    INF = load_v2.InfLoad(A.infplan, A.nwin); TAB, TABMETA = load_v2.split_tab(json.load(open(A.tab)), "v2 " + pol, INF); TB = sorted(int(b) for b in next(iter(next(iter(TAB.values())).values())).keys())
    F = resv.traj(A.mode, A.plan, A.look); FA = resv.trailmax(F, A.rwin) if F is not None else None; fixedlv = int(A.mode.split(":")[1]) if A.mode.startswith("static") else 16
    def level(now):
        if FA is None: return fixedlv
        i = int(now * 2000.0); return int(FA[i]) if 0 <= i < len(FA) else 64
    def curb(now): return INF.key(now, TB)   # v2：推論鍵＝每 80 ms 總推論筆數的慢包絡（load_v2.InfLoad），進位到表的鍵（取代 --batch／--bsched）
    scale = 1.0; tg = 0.0; tok = 0.0; lvlog = []
if pol.startswith("thr:"): setthr(float(pol[4:]))
if pol in ("gpucolo", "gpucoloG", "gpucoloF", "aocl"): setthr(0.0)
# fix（first-fit，GPUColo Sec. IV："packs each new job based on its demanded GPU and memory utilization and the available resources of the GPUs"）：
#   單卡＝需求使用率加總（推論＋已放行訓練＋新作業）≤100% 且記憶體准入（MemGate）過才放；卡上沒有任何訓練時一律放（單卡無法「另開一張卡」，本文設定）。
#   需求使用率 --ffu "beam:u,lstm64:u,qoe:u,infer:u"（百分比；utilprobe_fix_v2.sh 單獨在卡上量 nvidia-smi utilization.gpu）。佇列依到達順序逐一試（first-fit 不因前一個放不下而擋後面；記憶體擋下仍照 P94 隊頭擋住）。
FFU = {k: float(v) for k, v in (x.split(":") for x in A.ffu.split(",") if x)} if A.ffu else {}
if pol == "gpucoloF" and not (set(j["model"] for j in J) | {"infer"}) <= set(FFU): sys.exit(f"ctl_fix_v2: gpucoloF 需要 --ffu 含每種模型與 infer 的需求使用率，目前 {FFU}")
fflog = []
def ff_fits(j, run): return (not run) or (FFU["infer"] + sum(FFU[x["model"]] for x in run) + FFU[j["model"]] <= 100.0 + 1e-9)
while time.time() < A.t0: time.sleep(0.001)
while time.time() - A.t0 < A.dur:
    now = time.time() - A.t0
    for j in J:
        if st[j["jid"]] in ("run", "paused") and os.path.exists(f"{C}/done_{j['jid']}"): st[j["jid"]] = "done"; log.append((now, "done", j["jid"])); GATE.release(j["jid"], now)
    run = [j for j in J if st[j["jid"]] == "run"]; q = sorted([j for j in J if st[j["jid"]] == "wait" and j["arr"] <= now], key=lambda j: (j["arr"], j["ord"]))   # 階段 1c：明確以 (arr, ord) 排序（全部放行型的放行順序）
    hol = [False]   # 階段 1c（P94）：本輪一旦有作業因記憶體被擋，本輪之後的新放行全部擋住（隊頭擋住，不插隊）；放行順序＝各策略自己的迭代順序
    def start(j):   # v2（P92）：所有策略的放行都先過記憶體准入；不准就留在等待（回傳 False）
        if hol[0]: GATE.block(j, now); return False
        if not GATE.admit(j, now): hol[0] = True; return False
        open(f"{C}/go_{j['jid']}", "w").close(); st[j["jid"]] = "run"; run.append(j); log.append((now, "start", j["jid"])); return True
    if pol == "ptest":
        for j in q: start(j)
        half = [j["jid"] for j in J][len(J) // 2:]
        if now >= 20 and not any(e[1] == "pause" for e in log):
            for h in half: open(f"{C}/pause_{h}", "w").close(); log.append((time.time() - A.t0, "pause", h))
        if now >= 40 and not any(e[1] == "resume" for e in log):
            for h in half: os.remove(f"{C}/pause_{h}"); log.append((time.time() - A.t0, "resume", h))
    elif pol == "all" or pol.startswith("thr:"):
        for j in q: start(j)
    elif pol.startswith("cap"):
        srt = pol.endswith("s"); N = int(pol[3:].rstrip("s")); q.sort(key=(lambda j: (j["est"], j["arr"])) if srt else (lambda j: j["arr"]))
        for j in q:
            if len(run) < N: start(j)
    elif pol in ("corunO", "corunS"):
        wk = "wo" if pol == "corunO" else "ws"; q.sort(key=lambda j: j["arr"])
        for j in q:
            if sum(x[wk] for x in run) + j[wk] <= 1 + 1e-9 or not run: start(j)
            else: break
    elif pol in ("gpucoloG", "gpucoloF"):   # ctlG.py 逐字搬入：GPUColo 內層 s(k+1)＝s(k)＋(Lref−l(k))/m，每 gper 秒；可選 gcap 上限；gpucoloF＝first-fit 派工
        q.sort(key=lambda j: (j["arr"], j["ord"]))
        for j in q:
            if pol == "gpucoloF":
                if ff_fits(j, run):
                    if start(j): fflog.append((round(now, 2), j["jid"], len(run)))
            elif A.gcap <= 0 or len(run) < A.gcap: start(j)
        if not run: GEMPTY = True   # v3d：卡上沒有訓練 → 控制器不存在，s 不更新
        elif GEMPTY: GEMPTY = False; idle = 0.0; setthr(idle); tk = now; glog.append((round(now, 2), None, 0, 0.0, len(run)))   # 新形成共置：s 歸 0，從現在起算
        if now - tk >= A.gper and run:
            tk = now; L.poll(); w, nd = L.winG(now, A.gper)
            if len(w):
                l = float(w.mean()); idle = float(np.clip(idle + (A.lref - l) / A.m, 0.0, A.smax)); setthr(idle); glog.append((round(now, 2), round(l, 2), nd, round(idle, 2), len(run)))
    elif pol == "gpucolo":
        for j in q: start(j)
        if now - tk >= 4.0:
            tk = now; L.poll(); w = L.win(now, 4.0)
            if len(w): idle = float(np.clip(idle + (A.lref - w.mean()) / A.m, 0.0, 1000.0)); setthr(idle)
    elif pol == "aocl":
        for j in q: start(j)
        if now - tk >= 0.4:
            dt = now - tk; tk = now; L.poll(); w = L.win(now, 0.4); w2 = L.win(now, 2.0)
            work = sum(prog(j) * j["est"] / j["steps"] for j in J); rate = 0.0 if work_prev is None else (work - work_prev) / dt; work_prev = work
            if len(w):
                uam = 0.5 * rate - 0.5 * w.mean() / A.lbud
                if len(w2) and np.percentile(w2, 99) > A.ddl: idle = A.tsafe
                elif uam_prev is not None and uam > uam_prev: idle = idle / (1 + A.eta); idle = 0.0 if idle < 1.0 else idle
                else: idle = min(max(idle, 5.0) * (1 + A.eta), 1000.0)
                uam_prev = uam; setthr(idle)
    elif pol == "ours":
        if now - tk >= 0.05:
            tk = now; alive = [j for j in J if st[j["jid"]] != "done" and j["arr"] <= now]
            for j in alive: j["_rem"] = j["est"] * (1 - min(prog(j) / j["steps"], 1.0))
            alive.sort(key=lambda j: (0 if j["deadline"] - now - j["_rem"] < A.slack else 1, j["_rem"], j["arr"])); chosen = set(); load = 0.0; mhol = False; pend = 0.0
            for j in alive:
                if load + j["ws"] <= 1 + 1e-9 or not chosen:
                    if st[j["jid"]] == "wait" and (mhol or not GATE.fits(j, pend)): mhol = True; GATE.block(j, now); continue   # 階段 1c：同 ours2
                    chosen.add(j["jid"]); load += j["ws"]; pend += GATE.need(j) if st[j["jid"]] == "wait" else 0.0
            for j in alive:
                s_ = st[j["jid"]]; pf = f"{C}/pause_{j['jid']}"
                if j["jid"] in chosen:
                    if s_ == "wait": start(j)
                    elif s_ == "paused": os.remove(pf); st[j["jid"]] = "run"; log.append((now, "resume", j["jid"]))
                elif s_ == "run": open(pf, "w").close(); st[j["jid"]] = "paused"; log.append((now, "pause", j["jid"]))
    elif pol == "corunK":   # 原文字面：單一 K，佇列前 K 個同跑
        q.sort(key=lambda j: (j["arr"], j["ord"]))
        for j in q:
            if len(run) < CK: start(j)
            else: break
    elif pol == "corunW":   # 本文延伸：各模型上限 C，Σ(1/C) ≤ 1；隊頭放不進去就擋住後面
        q.sort(key=lambda j: (j["arr"], j["ord"]))
        for j in q:
            if sum(1.0 / CC[x["model"]] for x in run) + 1.0 / CC[j["model"]] <= 1 + 1e-9 or not run: start(j)
            else: break
    elif pol == "corun2":   # Corun 原樣：固定的表（剖析時的保留階與推論批次）、嚴格先到先做、不暫停
        q.sort(key=lambda j: j["arr"]); wf = lambda j: 1.0 / TAB[j["model"]][str(fixedlv)][str(next((t for t in TB if t >= int(A.cbatch)), TB[-1]))]   # v2：剖析時的推論鍵＝--cbatch
        for j in q:
            if sum(wf(x) for x in run) + wf(j) <= 1 + 1e-9 or not run: start(j)
            else: break
    elif pol == "ours2":
        if now - tk >= 0.05:
            tk = now; lv = level(now); bb = curb(now)
            if A.guard and now - tg >= 1.0:
                tg = now; L.poll(); w2 = L.win(now, 2.0)
                if len(w2) and np.percentile(w2, 99) > 0.9 * A.ddl: scale = max(scale * 0.8, 0.25); tok = now
                elif now - tok >= 5.0 and scale < 1.0: scale = min(1.0, scale + 0.1); tok = now
            if not lvlog or lvlog[-1][1:] != (lv, bb, round(scale, 2)): lvlog.append((round(now, 2), lv, bb, round(scale, 2)))
            alive = [j for j in J if st[j["jid"]] != "done" and j["arr"] <= now]
            for j in alive: j["_rem"] = j["est"] * (1 - min(prog(j) / j["steps"], 1.0)); j["_w"] = 1.0 / TAB[j["model"]][str(lv)][str(bb)]
            alive.sort(key=lambda j: (0 if j["deadline"] - now - j["_rem"] < A.slack else 1, j["_rem"], j["arr"])); chosen = set(); load = 0.0; mhol = False; pend = 0.0
            for j in alive:
                if load + j["_w"] <= scale + 1e-9 or not chosen:
                    if st[j["jid"]] == "wait" and (mhol or not GATE.fits(j, pend)): mhol = True; GATE.block(j, now); continue   # 階段 1c：記憶體擋下的新作業不占預算、其後的新作業也不放（隊頭擋住）；已載入／暫停中的照常參與
                    chosen.add(j["jid"]); load += j["_w"]; pend += GATE.need(j) if st[j["jid"]] == "wait" else 0.0
            for j in alive:
                s_ = st[j["jid"]]; pf = f"{C}/pause_{j['jid']}"
                if j["jid"] in chosen:
                    if s_ == "wait": start(j)
                    elif s_ == "paused": os.remove(pf); st[j["jid"]] = "run"; log.append((now, "resume", j["jid"]))
                elif s_ == "run": open(pf, "w").close(); st[j["jid"]] = "paused"; log.append((now, "pause", j["jid"]))
    if all(v == "done" for v in st.values()): break
    time.sleep(0.005)
json.dump(dict(policy=pol, log=log, state=st, thr=thr_log, lv=(lvlog if pol == "ours2" else []), glog=glog, memgate=GATE.summary(), corun=CINFO, ffu=FFU, fflog=fflog, ctl="ctl_fix_v3d.py", infplan=A.infplan, order=[j["jid"] for j in sorted(J, key=lambda j: (j["arr"], j["ord"]))], args=vars(A)), open(A.out, "w"))
