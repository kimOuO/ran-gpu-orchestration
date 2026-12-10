# ctlM_v3d.py（12-01 新增，[8a1fe1·c39cc8]；P156 (1)）：ctlM_v2.py 的複本（原檔未動）。唯一改動：原文 §6 Monitor——
#   "In cases where the Monitor detects that the SLO is at risk of being violated, it triggers adaptive batching or resource scaling accordingly."
#   實測有風險（套用滿 psettle＋pwin 秒後，最近 pwin 秒超過期限的比例 > ptol 且至少 pmin 筆）時，改為資源調整：加大比例 extra += margin 後重解式 (4)（新的推論份額），
#   不再暫停訓練（adaptive batching 不可行：推論批次由使用者數決定）。重解後 tset 更新，下一次判斷再等 psettle＋pwin 秒。份額到上限 dhi 仍不夠時照舊由模型判定暫停。
#   正式設定（P156）：--pwin 10（程式預設；10 s＝每 cell 125 個波束批次）、--psettle 3.5（略過 MPS 份額換手〔影子推論接手〕那幾秒；值取自 12-01 核對建議），ptol／pmin 照預設 1%／2 筆（原文沒有給，本文參數）。
# 以下為 ctlM_v2.py 原註解：
# ctlM_v2.py（11-27 階段 1；patch_ctl_v2.py 由 ctlM.py 產生，原檔未動）：resvY→resv_v2；Mudi 監看的推論負載（原文的 QPS）改為 --infplan 的
#   每 80 ms 總推論筆數慢包絡（load_v2.InfLoad.req_trail，--nwin 毫秒），取代 --batch／--bsched；ours2／corun2 與 ctl_v2.py 同樣改法。--mtab 由階段 3 依新負載重量。
# 以下為 ctlM.py 原註解：
# ctlM.py（11-26 由 ctlB.py 複製，原檔未動）：新增策略 mudi（Mudi, EuroSys '25 裝置層的重現草稿），並改用 resvY（多支援第一層模式 traj:<名稱>）。其餘策略與 ctlB.py 相同。
#  mudi：先到先做、最多 nmax 個訓練同跑（原文 Sec. 5.5 上限三個）、不搶占；以離線剖析的分段線性「推論 p99—推論份額」曲線（--mtab，由 mudi_fit.py 產生）
#        求守得住期限的最小推論份額 Δ（原文式 4），再加大 margin（原文 10%）；剩下的 1−Δ 由同跑的 n 個訓練平分（原文 Sec. 5.5）。
#        份額的致動 --act（11-26 18 時起兩種；各自要配各自剖析出來的 --mtab）：
#          duty（預設，本文設定）：每個訓練的運算佔空比 d＝(1−Δ)/n，換成共用節流值 thr＝48·(1−d)/d 毫秒；
#          mps （原文的致動器）：寫 pct_infer＝Δ、pct_<jid>＝(1−Δ)/n（整數百分比）到 ctl 目錄，由工作者 w_dynM.py 以 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 重啟行程套用
#               （訓練：存檔→結束→重啟續跑；推論：影子行程就緒後接手，對應原文的 shadow instance）。--pdead 為百分比死區（變動小於它就不重啟，預設 0）。
#        重新求解的時機：有訓練開始或結束、推論批次（負載）相對上次求解的變化率「超過」qthr（原文 "surpassing 50%"；--qge 1 改成「大於等於」）。
#        守不住時暫停全部訓練（原文 Sec. 5.3.2 末）：模型判定連最大份額也守不住（model），或（本文設定）實測守不住（obs）。
#          obs 的判定（11-26 18 時修訂；原草稿用 2 秒窗的 p99，25 筆的 p99 等於最大值，實際是「一筆超時就停」）：
#          套用滿 pwin 秒（預設 10 秒＝125 筆）後，最近 pwin 秒內超過期限的比例 > ptol（預設 1%，對應「p99 超過期限」）且至少 pmin 筆（預設 2）才暫停。
#          --psettle（11-27 新增，預設 0＝行為不變）：每次求解後先等 psettle 秒再開始累計 pwin 秒的觀察窗，用來略過「份額切換尚未生效」那幾秒的超時
#          （MPS 致動下推論換手約 3.5 秒；11-26 的突發校準中，實測暫停全是被這幾秒的超時觸發的）。只影響暫停的判定，這幾秒的超時照樣計入結果。
#        恢復（原文只寫「until suitable resources become available」，以下為本文設定）：
#          model 暫停：之後推論批次「只要有變」就重解（不必超過 qthr），可行即恢復——11-26 18 時補上；原草稿在 160→80（剛好 50%）時沒有恢復路徑。
#          obs 暫停：pcool 秒後恢復，並把加大比例再加 margin（--presume strict 則只等負載變化）。負載變化觸發的重解會把加大比例歸零。
#        多訓練的曲線：見 mudi_fit.curve_key（有剖析過的組合→最重成員的同質組合→表中最重的同質組合→才退回單獨曲線最大值）；每次求解用了哪一種都記在輸出的 mudi 欄。
#  mpsfix:<Δ%>：剖析用——全部作業放行，推論固定 MPS 百分比 Δ、每個訓練 (100−Δ)/n（要配 w_dynM.py）。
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
ap.add_argument("--mode", default="static:32"); ap.add_argument("--plan", default=""); ap.add_argument("--look", type=float, default=80.0); ap.add_argument("--tab", default=""); ap.add_argument("--infplan", default=""); ap.add_argument("--nwin", type=float, default=1000.0); ap.add_argument("--cbatch", default="80"); ap.add_argument("--mem", default=""); ap.add_argument("--rwin", type=float, default=1000.0); ap.add_argument("--guard", type=int, default=0); ap.add_argument("--tick", type=float, default=0.2); ap.add_argument("--twin", type=float, default=1.0)
ap.add_argument("--mtab", default=""); ap.add_argument("--nmax", type=int, default=3); ap.add_argument("--margin", type=float, default=0.10); ap.add_argument("--qthr", type=float, default=0.5); ap.add_argument("--pwin", type=float, default=10.0); ap.add_argument("--ptol", type=float, default=0.01); ap.add_argument("--pmin", type=int, default=2); ap.add_argument("--pcool", type=float, default=5.0); ap.add_argument("--presume", default="bump")
ap.add_argument("--psettle", type=float, default=0.0); ap.add_argument("--act", default="duty"); ap.add_argument("--pdead", type=int, default=0); ap.add_argument("--qge", type=int, default=0); A = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load_v2
if A.infplan and not os.path.exists(A.infplan): sys.exit(f"v2 控制器：找不到 --infplan {A.infplan}")
if A.policy in ("mudi", "ours2", "corun2") and not A.infplan: sys.exit(f"ctlM_v2: 策略 {A.policy} 需要 --infplan")
J = json.load(open(A.jobs)); [_j.setdefault("ord", _i) for _i, _j in enumerate(J)]; GATE = load_v2.MemGate(A.mem, J, shadow=(A.policy == "mudi" and A.act == "mps")); st = {j["jid"]: "wait" for j in J}; log = []; pol = A.policy; C = A.ctl; thr_log = []; pct_log = []; pct_cur = {}
def setpct(name, v):   # MPS 百分比（整數 1–100）；與上次寫入值相差不到 pdead（且不是第一次）就不寫，避免無謂的重啟
    v = int(min(100, max(1, round(v))))
    if name in pct_cur and (pct_cur[name] == v or abs(pct_cur[name] - v) < A.pdead): return
    open(f"{C}/pct_{name}.tmp", "w").write(str(v)); os.replace(f"{C}/pct_{name}.tmp", f"{C}/pct_{name}"); pct_cur[name] = v; pct_log.append((round(time.time() - A.t0, 2), name, v))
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
def prog(j):
    try: return int(open(f"{C}/prog_{j['jid']}").read() or 0)
    except Exception: return 0
L = Lat(); idle = 0.0; tk = 0.0; uam_prev = None; work_prev = None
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
if pol == "mudi":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mudi_fit_v2 as mudi_fit   # 階段 1b：三種模型混跑，每種模型各自的曲線（patch_mudi_v2.py）
    MT = json.load(open(A.mtab)); MINF = load_v2.InfLoad(A.infplan, A.nwin); load_v2.split_tab({"_meta": MT.get("meta")}, "v2 mudi --mtab", MINF)   # 舊 Mudi 表（批次鍵）印 TAB_LEGACY
    mudi_fit.check_models(MT, [j["model"] for j in J])   # 階段 1b：每種作業模型都要有自己的曲線，缺就拒跑
    def mbatch(now):   # v2：當下的推論負載＝每 80 ms 總推論筆數的慢包絡（對應原文 Monitor 監看的 QPS；只看當下以前）
        return MINF.req_trail(now)
    M = dict(paused=False, why="", b=None, key=None, extra=0.0, tset=-1e9, tpause=-1e9, log=[], delta=None)
    def msolve(now, why):   # 原文式 4：最小推論份額；回傳是否可行。可行→寫節流值並解除暫停；不可行→暫停全部訓練
        act = [j for j in J if st[j["jid"]] in ("run", "paused")]; b = mbatch(now); M["b"] = b; M["key"] = tuple(sorted(j["jid"] for j in act))
        if not act: M["delta"] = None; return True
        mods = [j["model"] for j in act]; d = mudi_fit.min_share(MT, mods, b, A.ddl); ck = "/".join(mudi_fit.curve_key(MT, mods, b, A.ddl)[0]) + ":" + mudi_fit.curve_key(MT, mods, b, A.ddl)[1]
        if d is None:
            M["log"].append((round(now, 2), why, b, len(act), None, None, "pause_model", ck)); mpause(now, "model"); return False
        d = min(d * (1 + A.margin + M["extra"]), MT["meta"]["dhi"]); n = len(act); duty = (1 - d) / n; thr = float(np.clip(48.0 * (1 - duty) / duty, 0.0, 2000.0))
        M["delta"] = d; M["tset"] = now
        if A.act == "mps":
            setpct("infer", d * 100)
            for j in act: setpct(j["jid"], max(1.0, np.floor((100 - pct_cur["infer"]) / n)))
            thr = 0.0
        else: setthr(thr)
        M["log"].append((round(now, 2), why, b, n, round(d, 3), round(thr, 1), "set", ck)); mresume(now); return True
    def mpause(now, why):
        M["paused"] = True; M["why"] = why; M["tpause"] = now
        for j in J:
            if st[j["jid"]] == "run": open(f"{C}/pause_{j['jid']}", "w").close(); st[j["jid"]] = "paused"; log.append((now, "pause", j["jid"]))
    def mresume(now):
        M["paused"] = False
        for j in J:
            if st[j["jid"]] == "paused": os.remove(f"{C}/pause_{j['jid']}"); st[j["jid"]] = "run"; log.append((now, "resume", j["jid"]))
    setthr(0.0)
    if A.act == "mps": setpct("infer", 100)
    assert MT["meta"].get("act", "duty") == A.act, f"--mtab 是以 {MT['meta'].get('act', 'duty')} 致動剖析的，與 --act {A.act} 不符（兩種致動器的表不可混用）"
if pol.startswith("mpsfix:"):
    setthr(0.0); setpct("infer", float(pol[7:]))
    for j in J: setpct(j["jid"], max(1.0, np.floor((100 - pct_cur["infer"]) / len(J))))
if pol.startswith("thr:"): setthr(float(pol[4:]))
if pol in ("gpucolo", "aocl", "aocl2"): setthr(0.0)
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
    elif pol == "all" or pol.startswith("thr:") or pol.startswith("mpsfix:"):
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
    elif pol == "aocl2":   # 11-24 重做：方向照原文式 (5)(6)——ΔUAM>0 則間隔乘 (1+η)，否則除以 (1+η)；只有尾延遲超過期限才退到安全值（一拍）；間隔夾在 [0, T_safe]
        for j in q: start(j)
        if now - tk >= A.tick:
            dt = now - tk; tk = now; L.poll(); w = L.win(now, A.tick * 2); w2 = L.win(now, A.twin)
            work = sum(prog(j) * j["est"] / j["steps"] for j in J); rate = 0.0 if work_prev is None else (work - work_prev) / dt; work_prev = work
            if len(w):
                uam = 0.5 * rate - 0.5 * w.mean() / A.lbud
                if len(w2) and w2.max() > A.ddl: idle = A.tsafe
                elif uam_prev is not None and uam > uam_prev: idle = min(max(idle, 5.0) * (1 + A.eta), A.tsafe)
                else: idle = idle / (1 + A.eta); idle = 0.0 if idle < 5.0 else idle
                uam_prev = uam; setthr(idle)
    elif pol == "mudi":
        if now - tk >= 0.05:
            tk = now; why = ""; act = [j for j in J if st[j["jid"]] in ("run", "paused")]
            if M["paused"] and not act: M["paused"] = False
            if not M["paused"]:   # 先到先做；有空位（上一個訓練結束）才做新的共置決定；暫停期間不放新作業
                q.sort(key=lambda j: j["arr"])
                for j in q:
                    if len(act) < A.nmax:
                        if start(j): act.append(j); why = "arrive"
                        else: break   # 階段 1c（P94）：記憶體准入不過就擋住其後（隊頭擋住）
                    else: break
            if tuple(sorted(j["jid"] for j in act)) != M["key"] and not why: why = "depart"
            b = mbatch(now)
            if M["b"]:
                chg = abs(b - M["b"]) / M["b"]
                if chg > A.qthr or (A.qge and chg >= A.qthr - 1e-12): why = "load"; M["extra"] = 0.0
                elif chg > 0 and M["paused"] and M["why"] == "model": why = "load-any"; M["extra"] = 0.0   # 模型判定暫停後，負載只要有變就重新檢查（本文設定）
            if why: msolve(now, why)
            elif act and not M["paused"] and now - M["tset"] >= A.pwin + A.psettle:   # 套用滿 pwin 秒後，實測仍守不住→暫停（本文設定的判定方式）
                L.poll(); w2 = L.win(now, A.pwin); nmiss = int(np.sum(w2 > A.ddl)) if len(w2) else 0
                if nmiss >= A.pmin and nmiss / len(w2) > A.ptol: M["log"].append((round(now, 2), "obs", b, len(act), M["delta"], None, "risk_scale", f"{nmiss}/{len(w2)}")); M["extra"] += A.margin; msolve(now, "risk")   # v3d（P156）：原文 §6 資源調整，不暫停
            elif act and M["paused"] and M["why"] == "obs" and A.presume == "bump" and now - M["tpause"] >= A.pcool:
                M["extra"] += A.margin; msolve(now, "retry")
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
json.dump(dict(ctl="ctlM_v3d.py", memgate=GATE.summary(), infplan=A.infplan, policy=pol, log=log, state=st, thr=thr_log, lv=(lvlog if pol == "ours2" else []), mudi=(M["log"] if pol == "mudi" else []), pct=pct_log, args=vars(A)), open(A.out, "w"))
