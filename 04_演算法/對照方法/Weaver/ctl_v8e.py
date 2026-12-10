# ctl_v8e.py（12-02 新增，[8a1fe1·c39cc8]；P173）：ctl_v3d.py 的複本（ctl_v3d.py、ctl_v8.py 均未動），讓 Weaver 甲（traj:wv8_*）也能用 ours3e，
#   與其他方法同一套第二層（P168「大家同一套訓練編排」）。差別只有 ctl_v8.py 對 ctl_v2.py 的三處：(1) 軌跡改由 resv_v8（8,16,…,80,84 階）；
#   (2) ours 系查表把保留階向上對到表上量過的階（--lvmap ceil 預設／ceil1），表上沒有更高階就停；(3) 輸出 ctl 欄＝ctl_v8e.py。其餘與 ctl_v3d.py 逐字相同。
# ctl_v3d.py（12-01 新增，[8a1fe1·c39cc8]；P156）：ctl_v3b.py 的複本（ctl_v3b.py 未動）。差別：
#  (a) ours3e＝純 EDF（P156 (3)）：依 EDF 序逐一試；排在前面的作業放不進剩餘預算時，停止放行其後所有作業（不回填）；其後已在跑的作業在步邊界暫停，
#      等它放得進去為止（最多約一步）。「或還沒選任何作業」照舊（第一個一律可放）。記憶體准入擋下的新作業仍照 ours2 的隊頭擋住規則（不占預算、其後新作業不放、已載入者照常）。
#  (b) ours3eb＝ctl_v3b.py 的 ours3e 原樣（EDF＋回填，跳過放不下的、後面較輕的仍可放），留作紀錄。
#  (c) --loadest：只給一個數字時套到作業檔裡出現的所有模型；逐模型寫法時，作業檔裡有模型沒列到就拒跑（不再靜默當 0）。
# 以下為 ctl_v3b.py 原註解：
# ctl_v3b.py（11-30 23:3x 新增，[8a1fe1·c39cc8]；P154）：ctl_v3.py 的複本（ctl_v3.py 未動）。差別：
#  (a) ours3e＝EDF（P154）：依絕對期限由早到晚（到達時就固定，不會交叉）；全速也趕不上者（剩餘工作＋〔還沒起過的實例〕預估載入時間 > 期限−現在）
#      排在所有趕得上的之後（預算有剩仍放行）；已過期限的排最後；同期限剩餘少的先。其餘（查表、權重、預算、guard、記憶體准入、已載入上限、暫停）與 ours2 相同。
#      載入時間預估 --loadest（預設 2.6 s，三模型同值；由 F149／V3SMK 未被暫停的作業 load_s 中位數 2.5–2.7 s 而來），可寫 beam=2.6,lstm64=2.7,qoe=2.5。
#  (b) ours3r＝ctl_v3.py 的 ours3（所需速度排序，P152 版）原樣保留備查；本檔不收 ours3 這個名稱（避免混淆），用了就拒跑。
#  (c) --chain 預設改 1（P154）：同 (cell, 模型) 上一次做完才看得見下一次；輸出 chain_hold：每個有前置的實例「到達 → 看得見」被擋多久（看不見到結束記 None）。
# 以下為 ctl_v3.py 原註解：
# ctl_v3.py（11-30 新增，[8a1fe1·c39cc8]；P152、P147）：ctl_v2.py 的複本（ctl_v2.py 未動，跑中的工作仍用它），只多兩件事：
#  (1) 策略 ours3＝ours2 只改排序（P152）：所需速度 r＝剩餘工作（單獨跑的秒數＝est×剩餘步比例）÷（期限−現在），由大到小；
#      r>1（全速也趕不上）者排在所有趕得上的之後（仍可在預算有剩時放行）；已過期限者排最後（照跑、記為遲到），過期者之間剩餘少的先；
#      同 r 時剩餘工作少的先。沒有 slack 門檻、欠款帳、等候升級。查表、權重 1/C、預算、guard、記憶體准入、暫停方式與 ours2 逐字相同。
#  (2) 定期到達（P147）：作業 arr>0 時，到達前對所有策略都看不見（ctl_v2 本來就以 arr≤now 過濾，不變）；--chain 1 時同一 (cell, 模型) 的下一次重訓
#      要等上一次做完才看得見（作業檔的 chain 欄；預設 0＝各次獨立）。ours2／ours3 另記排序快照（放行集合改變時，前 12 名的 jid、tier、r、剩餘秒）。
#  (3) 已載入作業數上限 --maxload（預設 40；0＝不限）：已放行未做完（執行中＋暫停中，各持有一個 CUDA 環境＝一個 MPS client）的作業數達上限時，新作業不放行
#      （同記憶體准入：隊頭擋住）。原因：定期到達時同時存活的作業可超過 48，暫停中的作業仍佔 MPS client；對所有策略相同。被擋次數記在輸出 maxload 欄。
#  (4) --hyst h（預設 0＝關，P152 原樣）：ours3 排序時執行中作業的 r 乘 (1+h)（等待者要超過它 h 比例才換），只為抑制 r 交叉造成的來回暫停；開了要明寫。
#  其餘策略與 ctl_v2.py 逐行相同。
# 以下為 ctl_v2.py 原註解：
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
ap.add_argument("--lvmap", default="ceil", choices=["ceil", "ceil1"]); ap.add_argument("--mode", default="static:32"); ap.add_argument("--plan", default=""); ap.add_argument("--look", type=float, default=80.0); ap.add_argument("--tab", default=""); ap.add_argument("--infplan", default=""); ap.add_argument("--nwin", type=float, default=1000.0); ap.add_argument("--mem", default=""); ap.add_argument("--rwin", type=float, default=1000.0); ap.add_argument("--guard", type=int, default=0); ap.add_argument("--ckey", default=""); ap.add_argument("--cbatch", default="80"); ap.add_argument("--check", type=int, default=0)
ap.add_argument("--tick", type=float, default=0.2); ap.add_argument("--twin", type=float, default=1.0); ap.add_argument("--gper", type=float, default=4.0); ap.add_argument("--smax", type=float, default=1000.0); ap.add_argument("--drop", default="ddl", choices=["ddl", "skip", "x1.5"]); ap.add_argument("--gcap", type=int, default=0); ap.add_argument("--chain", type=int, default=1); ap.add_argument("--loadest", default="2.6"); ap.add_argument("--maxload", type=int, default=40); ap.add_argument("--hyst", type=float, default=0.0); A = ap.parse_args()   # 後六個＝ctlG.py 的參數
if A.policy == "ours3": sys.exit("ctl_v3b：沒有 ours3，請用 ours3e（EDF，P154）或 ours3r（所需速度，P152 舊版）")
J = json.load(open(A.jobs)); st = {j["jid"]: "wait" for j in J}; log = []; pol = A.policy; C = A.ctl; thr_log = []; glog = []
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load_v2
if A.infplan and not os.path.exists(A.infplan): sys.exit(f"v2 控制器：找不到 --infplan {A.infplan}")
GATE = load_v2.MemGate(A.mem, J)
if pol == "gpucoloG" and not (A.m < 0): sys.exit(f"ctl_v2: gpucoloG 的 --m 必須是負數（延遲對休息時間的斜率），目前 {A.m}")
if pol in ("ours2", "ours3e", "ours3eb", "ours3r", "corun2") and not A.infplan: sys.exit(f"ctl_v3: 策略 {pol} 需要 --infplan（v2/inf/*.npz）")
for _i, _j in enumerate(J): _j.setdefault("ord", _i)
PRED = {}   # v3：--chain 1 時，同一 chain（作業檔 chain 欄；沒有就用 jid）依 arr 排，前一個是後一個的前置
if A.chain:
    _bych = {}
    for _j in sorted(J, key=lambda j: (j["arr"], j["ord"])): _bych.setdefault(_j.get("chain", _j["jid"]), []).append(_j["jid"])
    for _l in _bych.values():
        for _a, _b in zip(_l, _l[1:]): PRED[_b] = _a
JBY = {j["jid"]: j for j in J}; olog = []
CINFO = {}
if pol in ("corunK", "corunW"):
    if not A.tab or not os.path.exists(A.tab): sys.exit(f"ctl_v2: 策略 {pol} 需要 --tab <tab_Corun.json>，目前是「{A.tab}」")
    CT = json.load(open(A.tab)); ck = A.ckey or A.mode; load_v2.split_tab(CT, "v2 " + pol)   # 舊 Corun 表印 TAB_LEGACY（評估段拒跑）
    try:
        CK = int(CT["_K"][ck][A.cbatch]); CC = {m: int(CT[m][ck][A.cbatch]) for m in sorted(set(j["model"] for j in J))}
    except KeyError as e: sys.exit(f"ctl_v2: 表 {A.tab} 沒有欄位 {e}（需要 模型／_K → {ck} → {A.cbatch}）；請先用同樣的第一層條件建表（chainCorunTab.py 的 CMODE）")
    if CK < 1 or min(CC.values()) < 1: sys.exit(f"ctl_v2: 表值小於 1：K={CK} C={CC}")
    CINFO = dict(K=CK, C=CC, ckey=ck, cbatch=A.cbatch); print("ctl_v2 table", pol, CINFO, flush=True)
if pol in ("ours2", "ours3e", "ours3eb", "ours3r", "corun2") and (not A.tab or not os.path.exists(A.tab)): sys.exit(f"ctl_v3: 策略 {pol} 需要 --tab，目前是「{A.tab}」")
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
def vis(j, now):   # v3：看得見＝已到達（且 --chain 1 時前一次已做完）
    if j["arr"] > now: return False
    p = PRED.get(j["jid"]); return p is None or st[p] == "done"
ML = dict(cap=A.maxload, blocks=0, peak=0)
def nloaded(): return sum(1 for v in st.values() if v in ("run", "paused"))
def prog(j):
    try: return int(open(f"{C}/prog_{j['jid']}").read() or 0)
    except Exception: return 0
L = Lat(); idle = 0.0; tk = 0.0; uam_prev = None; work_prev = None
# ours2：第二層跟隨第一層——依當下的實體層保留階（過去 rwin 毫秒內的最大值）與推論批次查表得各模型可並行的個數 C，權重＝1/C；guard＝1 時另以推論延遲回饋縮放預算
if pol in ("ours2", "ours3e", "ours3eb", "ours3r", "corun2"):
    import resv_v8 as resv   # v8e：Weaver 甲的階
    INF = load_v2.InfLoad(A.infplan, A.nwin); TAB, TABMETA = load_v2.split_tab(json.load(open(A.tab)), "v2 " + pol, INF); TB = sorted(int(b) for b in next(iter(next(iter(TAB.values())).values())).keys())
    F = resv.traj(A.mode, A.plan, A.look); FA = resv.trailmax(F, A.rwin) if F is not None else None; fixedlv = int(A.mode.split(":")[1]) if A.mode.startswith("static") else 16
    def level(now):
        if FA is None: return fixedlv
        i = int(now * 2000.0); return int(FA[i]) if 0 <= i < len(FA) else 64
    def curb(now): return INF.key(now, TB)   # v2：推論鍵＝每 80 ms 總推論筆數的慢包絡（load_v2.InfLoad），進位到表的鍵（取代 --batch／--bsched）
    scale = 1.0; tg = 0.0; tok = 0.0; lvlog = []
    TL = sorted(int(x) for x in next(iter(TAB.values())).keys())
    def tabc(m, lv, bb):   # v8e（同 ctl_v8.py）：保留階 → 表上的階
        up = [t for t in TL if t >= lv]
        if up: return TAB[m][str(up[0])][str(bb)]
        if A.lvmap == "ceil1": return 1
        sys.exit(f"ctl_v8e：保留階 {lv} 高於表上最高階 {TL[-1]}；請用 tab_W2v8_sp_tdd2_c16.json")
def rkey(j, now):   # v3（P152）：(tier, r, 剩餘秒)；tier 0＝r≤1 趕得上、1＝r>1 全速也趕不上、2＝已過期限
    rem = j["_rem"]; left = j["deadline"] - now
    if left <= 0: return (2, None, round(rem, 3))
    r = rem / left; return (0 if r <= 1.0 else 1, round(r, 4), round(rem, 3))
def okey3(now):
    def k(j):
        t, r, rem = rkey(j, now)
        if t == 2: return (t, 0.0, rem, j["arr"], j["ord"])
        rr = r * (1.0 + A.hyst) if (A.hyst and st[j["jid"]] == "run") else r
        return (t, -rr, rem, j["arr"], j["ord"])   # 過期者之間剩餘少的先；同 r 剩餘少的先
    return k
LOADEST = {}; NB = dict(stops=0, head=None)
_MODELS = sorted({j["model"] for j in J})
for _kv in str(A.loadest).split(","):
    if "=" in _kv: _k, _v = _kv.split("="); LOADEST[_k.strip()] = float(_v)
    else: LOADEST.update({m: float(_kv) for m in _MODELS})   # v3d：單一數字套到作業檔裡所有模型
if pol in ("ours3e", "ours3eb") and set(_MODELS) - set(LOADEST): sys.exit(f"ctl_v3d：--loadest 沒有模型 {sorted(set(_MODELS) - set(LOADEST))} 的載入時間（不再靜默當 0）")
def okeyE(now):   # v3b（P154）：EDF；tier 0 趕得上、1 全速也趕不上（含未起過實例的載入時間）、2 已過期限；同期限剩餘少的先
    def k(j):
        left = j["deadline"] - now; need = j["_rem"] + (LOADEST[j["model"]] if st[j["jid"]] == "wait" else 0.0)
        t = 2 if left <= 0 else (1 if need > left else 0)
        return (t, j["deadline"], j["_rem"], j["arr"], j["ord"])
    return k
def chain_hold():   # 每個有前置的實例：看得見時刻＝max(arr, 前置 done 時刻)；held＝看得見−arr（前置沒做完、且 arr<dur 時記 None＝到結束都看不見）
    dn = {e[2]: e[0] for e in log if e[1] == "done"}; out = []
    for b, a in PRED.items():
        jb = JBY[b]
        if jb["arr"] >= A.dur: continue
        v = max(jb["arr"], dn[a]) if a in dn else None
        out.append((b, jb["arr"], None if v is None else round(v, 3), None if v is None else round(v - jb["arr"], 3)))
    return out
if pol.startswith("thr:"): setthr(float(pol[4:]))
if pol in ("gpucolo", "gpucoloG", "aocl"): setthr(0.0)
while time.time() < A.t0: time.sleep(0.001)
while time.time() - A.t0 < A.dur:
    now = time.time() - A.t0
    for j in J:
        if st[j["jid"]] in ("run", "paused") and os.path.exists(f"{C}/done_{j['jid']}"): st[j["jid"]] = "done"; log.append((now, "done", j["jid"])); GATE.release(j["jid"], now)
    run = [j for j in J if st[j["jid"]] == "run"]; q = sorted([j for j in J if st[j["jid"]] == "wait" and vis(j, now)], key=lambda j: (j["arr"], j["ord"]))   # 階段 1c：明確以 (arr, ord) 排序（全部放行型的放行順序）
    hol = [False]   # 階段 1c（P94）：本輪一旦有作業因記憶體被擋，本輪之後的新放行全部擋住（隊頭擋住，不插隊）；放行順序＝各策略自己的迭代順序
    def start(j):   # v2（P92）：所有策略的放行都先過記憶體准入；不准就留在等待（回傳 False）
        if hol[0]: GATE.block(j, now); return False
        if A.maxload and nloaded() >= A.maxload: hol[0] = True; GATE.block(j, now); ML["blocks"] += 1; return False   # v3：已載入作業數上限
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
    elif pol == "gpucoloG":   # ctlG.py 逐字搬入：GPUColo 內層 s(k+1)＝s(k)＋(Lref−l(k))/m，每 gper 秒；可選 gcap 上限
        q.sort(key=lambda j: (j["arr"], j["ord"]))
        for j in q:
            if A.gcap <= 0 or len(run) < A.gcap: start(j)
        if now - tk >= A.gper:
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
            tk = now; alive = [j for j in J if st[j["jid"]] != "done" and vis(j, now)]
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
    elif pol in ("ours2", "ours3e", "ours3eb", "ours3r"):   # v3d：ours3e 另多「不回填」一條，其餘與 ours2 逐字相同
        if now - tk >= 0.05:
            tk = now; lv = level(now); bb = curb(now)
            if A.guard and now - tg >= 1.0:
                tg = now; L.poll(); w2 = L.win(now, 2.0)
                if len(w2) and np.percentile(w2, 99) > 0.9 * A.ddl: scale = max(scale * 0.8, 0.25); tok = now
                elif now - tok >= 5.0 and scale < 1.0: scale = min(1.0, scale + 0.1); tok = now
            if not lvlog or lvlog[-1][1:] != (lv, bb, round(scale, 2)): lvlog.append((round(now, 2), lv, bb, round(scale, 2)))
            alive = [j for j in J if st[j["jid"]] != "done" and vis(j, now)]
            for j in alive: j["_rem"] = j["est"] * (1 - min(prog(j) / j["steps"], 1.0)); j["_w"] = 1.0 / tabc(j["model"], lv, bb)
            if pol == "ours2": alive.sort(key=lambda j: (0 if j["deadline"] - now - j["_rem"] < A.slack else 1, j["_rem"], j["arr"]))
            elif pol == "ours3r": alive.sort(key=okey3(now))
            else: alive.sort(key=okeyE(now))
            chosen = set(); load = 0.0; mhol = False; pend = 0.0; nl0 = nloaded(); nnew = 0; NB["head"] = None
            for j in alive:
                if pol == "ours3e" and chosen and load + j["_w"] > scale + 1e-9:   # v3d（P156）：純 EDF——放不進去就停，其後一律不放（不回填）
                    NB["head"] = j["jid"]; NB["stops"] += 1; break
                if load + j["_w"] <= scale + 1e-9 or not chosen:
                    if st[j["jid"]] == "wait" and (mhol or not GATE.fits(j, pend) or (A.maxload and nl0 + nnew >= A.maxload)):
                        ML["blocks"] += (not mhol) and GATE.fits(j, pend); mhol = True; GATE.block(j, now); continue   # 只計因已載入上限而起的隊頭擋住
                    nnew += st[j["jid"]] == "wait"   # 階段 1c：記憶體擋下的新作業不占預算、其後的新作業也不放（隊頭擋住）；已載入／暫停中的照常參與
                    chosen.add(j["jid"]); load += j["_w"]; pend += GATE.need(j) if st[j["jid"]] == "wait" else 0.0
            for j in alive:
                s_ = st[j["jid"]]; pf = f"{C}/pause_{j['jid']}"
                if j["jid"] in chosen:
                    if s_ == "wait": start(j)
                    elif s_ == "paused": os.remove(pf); st[j["jid"]] = "run"; log.append((now, "resume", j["jid"]))
                elif s_ == "run": open(pf, "w").close(); st[j["jid"]] = "paused"; log.append((now, "pause", j["jid"]))
            cs = tuple(sorted(chosen))
            if not olog or olog[-1][1] != cs: olog.append((round(now, 3), cs, [(j["jid"], round(j["deadline"], 3), okeyE(now)(j)[0]) + rkey(j, now) for j in alive[:12]]))   # v3b：(jid, 期限, EDF tier, r tier, r, 剩餘秒)
    ML["peak"] = max(ML["peak"], nloaded())
    if all(v == "done" for v in st.values()): break
    time.sleep(0.005)
json.dump(dict(policy=pol, log=log, state=st, thr=thr_log, lv=(lvlog if pol in ("ours2", "ours3e", "ours3eb", "ours3r") else []), nobackfill=NB, chain_hold=chain_hold(), loadest=LOADEST, olog=olog, chain=A.chain, maxload=ML, hyst=A.hyst, glog=glog, memgate=GATE.summary(), corun=CINFO, ctl="ctl_v8e.py", infplan=A.infplan, order=[j["jid"] for j in sorted(J, key=lambda j: (j["arr"], j["ord"]))], args=vars(A)), open(A.out, "w"))
