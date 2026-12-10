# eunoia_pred_v2.py（11-27 階段 1；patch_eu_v2.py 由 eunoia_pred.py 產生，原檔未動）：輸出到 v2/、--mul 必填、train 可用新流量（--trainsched）、預設模型 eu/model_tpc_b600.npz。
# 以下為 eunoia_pred.py 原註解：
# eunoia_pred.py（11-27 新增；不改任何既有檔）：Eunoia 對照的第一層——「下一時槽實體層要幾個 SM」的預測器與逐時槽遮罩軌跡。
# 原文（arXiv 2610.15404 §3.2–3.3）：4 個多層感知器（各 3 層隱藏層、每層 128 個 ReLU）取平均，預測下一時槽 SM 用量的第 99.8 百分位；
#   輸入＝跨基地台加總的負載量測（短視窗＋20 時槽移動平均＋TDD 時槽位置＋基地台組態）；分配器把預測換成 TPC 遮罩（1 TPC＝2 SM），實體層與 AI 各一個遮罩，每時槽更新。
# 本檔（純 numpy，只用 CPU）：
#   label  標籤＝「該時槽碼塊數在預算內（單獨解碼 p99 ≤ BUD µs）所需的最少 SM 數」，以 2 SM 為單位、限制在 [FLOOR, CAP]。
#          來源二選一：(1) 既有 Green Context 量測 smocc_1121/e1 擬合的「波數模型」p99 ≈ a·ceil(n/s)+b(+殘差上限)；(2) 上機後以 TPC 遮罩實測的 eu/e1tpc.csv（chainEuCal.sh 第 2 步產生）。
#   train  在調整段（m4_1119 sched_fixed_tune 的原始碼塊數 trace_split/dom_tune_raw.txt）上訓練；多種「聚合基地台數」倍數＝原文的 number of active cells。
#   gen    對任一排程檔產生：實體層排程檔（第三欄＝該時槽實體層 SM 數）、AI 讓出軌跡（0.5 ms 格點）、第二層查表用的階軌跡、統計。
#   check  CPU 自我檢查（遮罩位元、標籤與 mkplan 查表一致性、特徵因果性、軌跡對齊）。
# 執行規矩：nice -n 19、ulimit -v 8000000；BLAS 執行緒限 2（主機上有實體層延遲量測）。
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "2")
import sys, csv, json, time, argparse
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); D = os.path.dirname(V); R = os.path.dirname(D)   # v2：D＝slotgc_1121（讀既有檔），輸出改用 V
E1 = os.path.join(R, "smocc_1121", "e1"); TUNE_RAW = os.path.join(D, "trace_split", "dom_tune_raw.txt")
SMS = [16, 24, 32, 48, 64]; FLOOR, CAP = 16, 64; NTPC = 42; SLOT_US = 500
MULS_TRAIN = [8, 11, 16, 22, 32, 44]   # 本文設定：訓練用的聚合倍數（涵蓋評估流量的 ×11／×22／×44）
WIN = 5; RUN = 20; TDD = 20             # 視窗＝目標時槽與前 4 個；20 時槽移動平均；TDD 位置取 0.5 ms 格點對 20 取餘數（10 ms 訊框）

# ---------- 遮罩（「前 N 個 SM」＝TPC 0..N/2−1，11-27 libsmctrl 實測 N=48 成立） ----------
def phy_disable_mask(sm):   # 實體層：只開 TPC 0..sm/2−1，其餘（含不存在的 42–63）停用
    t = sm // 2; assert sm % 2 == 0 and 2 <= sm <= 2 * NTPC
    return (~((1 << t) - 1)) & ((1 << 64) - 1)
def ai_disable_mask(sm):    # AI：停用實體層那 sm/2 個 TPC，其餘全開
    t = sm // 2; assert sm % 2 == 0 and 0 <= sm < 2 * NTPC
    return (1 << t) - 1

# ---------- 標籤 ----------
def wave_fit(e1=E1, levels=(4, 8, 16, 24, 32, 48, 64, 76), nmax=640):
    X, Y = [], []
    for s in levels:
        for r in csv.DictReader(open(f"{e1}/sm{s}.csv")):
            n = int(r["ncb"]); X.append((-(-n // s), n)); Y.append(float(r["p99_us"]))
    X = np.array(X); Y = np.array(Y); A = np.c_[X[:, 0], np.ones(len(X))]; co, *_ = np.linalg.lstsq(A, Y, rcond=None); res = Y - A @ co
    m = float(res[X[:, 1] <= nmax].max())   # 只取 n ≤ 640 範圍內的最大正殘差當安全邊際（n=1024 不會出現在排程裡）
    return dict(a=float(co[0]), b=float(co[1]), margin=max(0.0, m), rmse=float(np.sqrt(np.mean(res ** 2))))
class Label:
    """need(n)：碼塊數 n 在預算 bud 內需要的最少 SM（偶數，FLOOR..CAP）。src='wave'（擬合 e1）或 CSV 路徑（eu/e1tpc.csv：欄位 sm,ncb,...,p99_us）。"""
    def __init__(s, bud=600.0, src="wave"):
        s.bud = bud; s.src = src; cand = list(range(FLOOR, CAP + 1, 2))
        if src == "wave":
            s.fit = wave_fit(); f = s.fit
            p99 = lambda n, sm: f["a"] * (-(-n // sm)) + f["b"] + f["margin"]
        else:
            T = {}
            for r in csv.DictReader(open(src)): T.setdefault(int(r["sm"]), []).append((int(r["ncb"]), float(r["p99_us"])))
            T = {k: (np.array([a for a, _ in sorted(v)]), np.array([b for _, b in sorted(v)])) for k, v in T.items()}; s.fit = dict(levels=sorted(T))
            cand = [c for c in cand if c in T]
            p99 = lambda n, sm: float(np.interp(n, *T[sm]))
        s.tab = np.full(CAP * 11 + 1, CAP, dtype=np.int16)   # n → SM 查表（n 至多 640；多留空間）
        for n in range(len(s.tab)):
            s.tab[n] = FLOOR if n == 0 else next((c for c in cand if p99(n, c) <= bud), CAP)
        s.p99 = p99
    def __call__(s, n): return s.tab[np.minimum(np.asarray(n, dtype=np.int64), len(s.tab) - 1)]

# ---------- 資料：0.5 ms 格點上的每時槽碼塊數與倍數 ----------
def grid_from_sched(path):   # 三欄或兩欄排程檔 → 格點碼塊數（沒有列的時槽＝0）
    P = np.loadtxt(path); g = np.zeros(int(P[-1, 0] // SLOT_US) + 2, dtype=np.int32); g[(P[:, 0] // SLOT_US).astype(int)] = P[:, 1].astype(int); return P, g
def mul_grid(n, mul=None, mulseq=None, segsec=100.0):
    if mulseq:
        seq = [float(x) for x in mulseq.split(",")]; k = (np.arange(n) * SLOT_US / 1e6 // segsec).astype(int) % len(seq); return np.array(seq)[k]
    return np.full(n, float(mul))
def tune_grids(muls, raw=TUNE_RAW):   # 調整段原始碼塊數（單一 cell）× 倍數，換算規則與 mkplan.py 相同（先乘、以 16 取整、上限 640）
    r = np.loadtxt(raw); idx = (r[:, 0] // SLOT_US).astype(int); n = idx[-1] + 2; out = []
    for m in muls:
        g = np.zeros(n, dtype=np.int32); g[idx] = np.minimum(np.round(r[:, 1] * m / 16) * 16, 640).astype(int); out.append((g, np.full(n, float(m))))
    return out

# ---------- 特徵（只用目標時槽與之前的時槽：因果） ----------
def features(g, mul):
    n = len(g); c = g.astype(np.float32) / 640.0; F = []
    pad = np.concatenate([np.zeros(WIN - 1, np.float32), c])
    for j in range(WIN): F.append(pad[j:j + n])                       # c[k−4] … c[k]
    cs = np.concatenate([[0.0], np.cumsum(c, dtype=np.float64)]); lo = np.maximum(np.arange(n) - RUN + 1, 0)
    F.append(((cs[np.arange(n) + 1] - cs[lo]) / RUN).astype(np.float32))   # 20 時槽移動平均（含 k）
    F.append((g / np.maximum(mul, 1) / 32.0).astype(np.float32))       # 單一 cell 的負載（所有虛擬 cell 相同，即「最大單站負載」）
    F.append((mul / 44.0).astype(np.float32))                          # 聚合的基地台數（number of active cells）
    F.append((g > 0).astype(np.float32))
    oh = np.zeros((n, TDD), np.float32); oh[np.arange(n), np.arange(n) % TDD] = 1.0
    return np.concatenate([np.stack(F, 1), oh], 1)

# ---------- 多層感知器集成（numpy，Adam，分位數損失） ----------
def init(nin, seed, h=128):
    rs = np.random.default_rng(seed); L = []
    for a, b in ((nin, h), (h, h), (h, h), (h, 1)): L.append([rs.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)])
    return L
def fwd(L, X):
    acts = [X]; h = X
    for i, (W, b) in enumerate(L):
        h = h @ W + b
        if i < len(L) - 1: h = np.maximum(h, 0)
        acts.append(h)
    return h[:, 0], acts
def train_one(X, y, seed, tau, epochs, bs=1024, lr=1e-3):
    L = init(X.shape[1], seed); M = [[np.zeros_like(W), np.zeros_like(b)] for W, b in L]; V = [[np.zeros_like(W), np.zeros_like(b)] for W, b in L]
    rs = np.random.default_rng(seed + 100); t = 0; b1, b2 = 0.9, 0.999
    for ep in range(epochs):
        perm = rs.permutation(len(X)); tot = 0.0; lr_e = lr * (1.0 - 0.95 * ep / max(1, epochs - 1))   # 學習率線性降到 5%（本文設定）
        for s in range(0, len(X), bs):
            ii = perm[s:s + bs]; p, acts = fwd(L, X[ii]); d = y[ii] - p
            tot += float(np.sum(np.maximum(tau * d, (tau - 1) * d)))
            gp = np.where(d > 0, -tau, 1 - tau).astype(np.float32)[:, None] / len(ii); g = gp; t += 1
            for i in range(len(L) - 1, -1, -1):
                W, b = L[i]; gW = acts[i].T @ g; gb = g.sum(0)
                if i > 0: g = (g @ W.T) * (acts[i] > 0)
                for P_, G_, m_, v_ in ((L[i], (gW, gb), M[i], V[i]),):
                    for k in (0, 1):
                        m_[k] = b1 * m_[k] + (1 - b1) * G_[k]; v_[k] = b2 * v_[k] + (1 - b2) * G_[k] ** 2
                        P_[k] -= lr_e * (m_[k] / (1 - b1 ** t)) / (np.sqrt(v_[k] / (1 - b2 ** t)) + 1e-8)
        print(f"  seed {seed} epoch {ep + 1}/{epochs} pinball {tot / len(X):.6f}", flush=True)
    return L
def predict(models, X, chunk=200000):
    out = np.empty(len(X), np.float32)
    for s in range(0, len(X), chunk): out[s:s + chunk] = np.mean([fwd(L, X[s:s + chunk])[0] for L in models], 0)   # 4 個取平均（原文）
    return out
TOL = 0.5   # 本文設定：預測值只比某個偶數多不到 0.5 個 SM 時不再往上進一個 TPC（原文沒寫怎麼取整；確定性標籤下，分位數損失讓輸出略高於標籤，全部無條件進位會讓每個時槽平白多拿 2 個 SM）
def to_sm(p, tol=None):   # 預測（以 64 正規化）→ 偶數 SM（向上取到 TPC）、限制 [FLOOR, CAP]
    tol = TOL if tol is None else tol
    return np.clip(np.ceil((p * 64.0 - tol) / 2.0 - 1e-6) * 2, FLOOR, CAP).astype(np.int16)

def build_set(lab, grids, idle_frac, seed, tsel=None):
    rs = np.random.default_rng(seed); Xs, ys = [], []
    for g, m in grids:
        X = features(g, m); y = lab(g).astype(np.float32) / 64.0; k = np.arange(len(g))
        keep = (g > 0) | (rs.random(len(g)) < idle_frac)
        if tsel is not None: keep &= tsel(k)
        Xs.append(X[keep]); ys.append(y[keep])
    return np.concatenate(Xs), np.concatenate(ys)
def evaluate(models, lab, grids, tsel=None):
    rows = []
    for g, m in grids:
        k = np.arange(len(g)); sel = tsel(k) if tsel is not None else np.ones(len(g), bool)
        pr = to_sm(predict(models, features(g, m)[sel])); y = lab(g[sel]); act = g[sel] > 0
        rows.append(dict(mul=float(m[0]), slots=int(sel.sum()), active=int(act.sum()), under_active=float(np.mean(pr[act] < y[act])) if act.any() else None,
                         under_by_ge8=float(np.mean(pr[act] <= y[act] - 8)) if act.any() else None, over_mean_active=float(np.mean(pr[act] - y[act])) if act.any() else None,
                         idle_above_floor=float(np.mean(pr[~act] > FLOOR)) if (~act).any() else None, mean_pred=float(pr.mean()), mean_label=float(y.mean())))
    return rows

def sched_grids(spec):   # v2：--trainsched 檔:聚合數[,…]（只准調整段或與段無關的檔，P88）
    sys.path.insert(0, V); import scen_v2; out = []
    for it in spec.split(","):
        f, m = it.rsplit(":", 1)
        if scen_v2.segment(f) == "eval": sys.exit(f"eunoia_pred_v2 train：{f} 是評估段，不能拿來訓練（P88）")
        _, g = grid_from_sched(f); out.append((g, np.full(len(g), float(m))))
    return out
def cmd_train(A):
    lab = Label(A.bud, A.label); grids = sched_grids(A.trainsched) if A.trainsched else tune_grids(MULS_TRAIN); t0 = time.time()
    print("標籤來源", A.label, lab.fit, "預算", A.bud, "µs；n→SM 檢查點", {n: int(lab(n)) for n in (16, 64, 128, 176, 192, 256, 320, 384, 512, 640)}, flush=True)
    nslot = len(grids[0][0]); cut = int(250e6 / SLOT_US)
    if A.val:   # 時間切分驗證：前 250 秒訓練、後 80 秒驗證（皆在調整段內）
        X, y = build_set(lab, grids, A.idle, 1, lambda k: k < cut); print("驗證用訓練集", X.shape, flush=True)
        mv = [train_one(X, y, s, A.tau, A.epochs) for s in range(4)]
        for r in evaluate(mv, lab, grids, lambda k: k >= cut): print("VAL", json.dumps(r, ensure_ascii=False), flush=True)
    X, y = build_set(lab, grids, A.idle, 2); print("正式訓練集（調整段全段）", X.shape, "訓練時槽數", nslot, flush=True)
    ms = [train_one(X, y, s + 10, A.tau, A.epochs) for s in range(4)]
    for r in evaluate(ms, lab, grids): print("TRAINFIT", json.dumps(r, ensure_ascii=False), flush=True)
    flat = {f"m{i}_{j}_{k}": a for i, L in enumerate(ms) for j, Wb in enumerate(L) for k, a in enumerate(Wb)}
    np.savez(A.out, **flat, meta=json.dumps(dict(bud=A.bud, label=A.label, fit=lab.fit, tau=A.tau, epochs=A.epochs, idle=A.idle, muls=MULS_TRAIN, win=WIN, run=RUN, tdd=TDD, created=time.strftime("%Y-%m-%d %H:%M:%S"), train_s=round(time.time() - t0, 1))))
    print("寫出", A.out, "耗時 %.1f s" % (time.time() - t0))
def load_models(path):
    z = np.load(path); meta = json.loads(str(z["meta"])); ms = []
    for i in range(4): ms.append([[z[f"m{i}_{j}_0"], z[f"m{i}_{j}_1"]] for j in range(4)])
    return ms, meta

def cmd_gen(A):
    if A.mul is None and not A.mulseq: sys.exit("eunoia_pred_v2 gen：--mul（＝本輪的 cell 數 c）必填")
    P, g = grid_from_sched(A.plan); m = mul_grid(len(g), A.mul, A.mulseq, A.segsec)
    if A.pred == "mlp":
        ms, meta = load_models(A.model); lab = Label(meta["bud"], meta["label"]); phy = to_sm(predict(ms, features(g, m)))
    else:   # table：直接用標籤（等於「預測完全正確」的上限版本，消融用；最接近我們既有的查表）
        lab = Label(A.bud, A.label); phy = lab(g).astype(np.int16); meta = dict(bud=A.bud, label=A.label)
    y = lab(g); act = g > 0; lead = int(round(A.lead / 0.5))
    pad = np.concatenate([phy, np.full(lead, FLOOR, np.int16)]); ai = np.lib.stride_tricks.sliding_window_view(pad, lead + 1).max(axis=1).astype(np.int16)   # AI 端：提前 lead 毫秒讓出（取未來 lead 內的最大值）
    lv = np.array(SMS, np.int32)[np.searchsorted(SMS, phy)]   # 第二層查表用：向上取到五階
    name = A.tag; os.makedirs(os.path.join(V, "eu"), exist_ok=True); os.makedirs(os.path.join(V, "trajEu"), exist_ok=True)
    if os.path.exists(os.path.join(V, "eu", f"sched_eu_{name}.txt")) and not A.force: sys.exit(f"EUGEN_ERROR 已存在 v2/eu/sched_eu_{name}.txt（--force 才覆寫）")
    rows = (P[:, 0] // SLOT_US).astype(int)
    with open(os.path.join(V, "eu", f"sched_eu_{name}.txt"), "w") as f:
        f.write("".join(f"{int(t)} {int(c)} {int(phy[i])}\n" for t, c, i in zip(P[:, 0], P[:, 1], rows)))
    np.save(os.path.join(V, "trajEu", f"{name}_phy.npy"), phy.astype(np.int16)); np.save(os.path.join(V, "trajEu", f"{name}_ai.npy"), (ai // 2).astype(np.int8)); np.save(os.path.join(V, "trajEu", f"{name}_lv.npy"), lv.astype(np.int32))
    json.dump(dict(method="eunoia", plan=os.path.join(V, "eu", f"sched_eu_{name}.txt"), src=os.path.abspath(A.plan), mul=A.mul, lead_ms=A.lead, model=A.model if A.pred == "mlp" else None), open(os.path.join(V, "trajEu", f"{name}.json"), "w"), ensure_ascii=False)
    chg_ai = int(np.count_nonzero(np.diff(ai))); dur = len(g) * SLOT_US / 1e6
    st = dict(tag=name, plan=A.plan, pred=A.pred, model=A.model if A.pred == "mlp" else None, meta=meta, lead_ms=A.lead, mul=A.mul, mulseq=A.mulseq, slots=len(g), active=int(act.sum()),
              under_active=float(np.mean(phy[act] < y[act])), under_by_ge8=float(np.mean(phy[act] <= y[act] - 8)), over_active_mean=float(np.mean(phy[act] - y[act])),
              mean_phy_sm=float(phy.mean()), mean_ai_yield_sm=float(ai.mean()), mean_label_sm=float(y.mean()), mean_lv=float(lv.mean()),
              ai_changes_per_s=chg_ai / dur, phy_changes_per_s_active=int(np.count_nonzero(np.diff(phy[rows]))) / dur,
              frac_ai_yield_gt16=float(np.mean(ai > FLOOR)), dist_phy_active={int(k): round(float(v), 4) for k, v in zip(*np.unique(phy[act], return_counts=True)) if v} ,
              created=time.strftime("%Y-%m-%d %H:%M:%S"))
    st["dist_phy_active"] = {k: round(v / act.sum(), 4) for k, v in st["dist_phy_active"].items()}
    json.dump(st, open(os.path.join(V, "eu", f"{name}_stat.json"), "w"), ensure_ascii=False, indent=1)
    print("EUGEN", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items() if k not in ("meta", "dist_phy_active")}, ensure_ascii=False))

def cmd_check(A):
    ok = True
    def rep(name, cond, info=""):
        nonlocal ok; ok &= bool(cond); print(("✓" if cond else "✗"), name, info)
    # 1 遮罩：實體層與 AI 互補、不重疊、聯集＝全部 42 個 TPC；與 11-27 實測的遮罩值一致
    allt = (1 << NTPC) - 1; bad = []
    for sm in range(FLOOR, CAP + 1, 2):
        pe = (~phy_disable_mask(sm)) & allt; ae = (~ai_disable_mask(sm)) & allt
        if pe & ae or (pe | ae) != allt or bin(pe).count("1") != sm // 2 or pe != (1 << (sm // 2)) - 1: bad.append(sm)
    rep("遮罩互補（16..64 每個偶數）", not bad, f"不合 {bad}")
    rep("AI 停用 48 SM 的遮罩＝0xffffff（11-27 實測值）", ai_disable_mask(48) == 0xffffff); rep("AI 停用 16 SM＝0xff", ai_disable_mask(16) == 0xff)
    rep("實體層 48 SM 的停用遮罩只開 TPC 0–23", phy_disable_mask(48) == ((1 << 64) - 1) ^ 0xffffff, hex(phy_disable_mask(48)))
    sys.path.insert(0, D); import euagent
    rep("euagent 的遮罩函式與本檔一致", all(euagent.ai_mask(sm // 2) == ai_disable_mask(sm) for sm in range(0, CAP + 1, 2)))
    # 2 標籤：向上取到五階後與 mkplan.py 的查表逐一相同（同一份 e1、同一預算）
    import mkplan
    lab = Label(600.0, "wave"); diff = [(n, int(lab(n)), mkplan.need(n)) for n in range(16, 641, 16) if SMS[int(np.searchsorted(SMS, lab(n)))] != mkplan.need(n)]
    print("  波數模型", lab.fit); rep("標籤（偶數 SM）向上取到五階＝mkplan 查表；不同處只允許標籤較保守", all(SMS[int(np.searchsorted(SMS, a))] > b for _, a, b in diff), f"不同處（n, 標籤, mkplan）{diff}（共 {len(diff)}／40 個 n）")
    print("  n→SM：", {n: int(lab(n)) for n in (16, 64, 128, 176, 192, 256, 320, 368, 384, 512, 528, 640)})
    # 3 因果：改動未來時槽的碼塊數，不影響目前時槽的特徵
    rs = np.random.default_rng(0); g = (rs.integers(0, 41, 400) * 16).astype(np.int32); m = np.full(400, 22.0); F0 = features(g, m)
    g2 = g.copy(); g2[201:] = rs.integers(0, 41, 199) * 16; F1 = features(g2, m); rep("特徵只用目標時槽與之前（改 201 之後，0–200 不變）", np.array_equal(F0[:201], F1[:201]))
    g3 = g.copy(); g3[200] += 16; rep("目標時槽本身的負載有進特徵", not np.array_equal(features(g3, m)[200], F0[200]))
    # 4 調整段原始資料 ×22 的換算＝sched_fixed_tune.txt 第二欄
    P, gt = grid_from_sched(os.path.join(R, "m4_1119", "sched_fixed_tune.txt")); g22 = tune_grids([22])[0][0]
    rep("dom_tune_raw ×22 → 與 sched_fixed_tune 完全相同", np.array_equal(g22[:len(gt)], gt[:len(g22)]))
    # 5 shiftL 的倍數順序（每 100 秒 ×22／×44／×11）與資料相符：各段碼塊 p50 的比例
    P, gs = grid_from_sched(os.path.join(R, "m4_1119", "sched_fixed_shiftL.txt")); ms_ = mul_grid(len(gs), mulseq="22,44,11"); rat = []
    for s in range(9):
        sel = (np.arange(len(gs)) * SLOT_US // 100_000_000 == s) & (gs > 0); rat.append(float(np.median(gs[sel]) / ms_[sel][0]))
    rep("shiftL 各段 碼塊中位數／倍數 大致相同（倍數序列正確）", max(rat) / min(rat) < 2.5, [round(x, 2) for x in rat])
    # 6 gen 產物（若已產生）：排程檔第三欄＝實體層軌跡、AI 軌跡≥實體層軌跡、階軌跡∈五階且≥實體層
    for t in A.tags:
        try:
            phy = np.load(os.path.join(D, "trajEu", f"{t}_phy.npy")); ai = np.load(os.path.join(D, "trajEu", f"{t}_ai.npy")).astype(int) * 2; lv = np.load(os.path.join(D, "trajEu", f"{t}_lv.npy"))
            S3 = np.loadtxt(os.path.join(D, "eu", f"sched_eu_{t}.txt")); i = (S3[:, 0] // SLOT_US).astype(int)
            rep(f"[{t}] 排程檔第三欄＝實體層軌跡", np.array_equal(S3[:, 2].astype(int), phy[i]))
            rep(f"[{t}] AI 讓出 ≥ 實體層用量（每格點都不重疊）", bool(np.all(ai >= phy)))
            rep(f"[{t}] 階軌跡 ∈ 五階且 ≥ 實體層", set(np.unique(lv).tolist()) <= set(SMS) and bool(np.all(lv >= phy)))
            rep(f"[{t}] AI 停用的 TPC 數 ≤ 32（AI 至少留 20 SM）", int(ai.max()) <= CAP)
        except FileNotFoundError as e: print("  略過", t, e)
    print("CHECK", "ALL_OK" if ok else "FAIL"); return 0 if ok else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("train"); a.add_argument("--bud", type=float, default=600.0); a.add_argument("--label", default="wave"); a.add_argument("--tau", type=float, default=0.998)
    a.add_argument("--epochs", type=int, default=15); a.add_argument("--idle", type=float, default=0.05); a.add_argument("--val", action="store_true"); a.add_argument("--out", required=True); a.add_argument("--trainsched", default="")
    a = sp.add_parser("gen"); a.add_argument("plan"); a.add_argument("--tag", required=True); a.add_argument("--pred", choices=["mlp", "table"], default="mlp"); a.add_argument("--model", default=os.path.join(D, "eu", "model_tpc_b600.npz")); a.add_argument("--force", action="store_true")
    a.add_argument("--bud", type=float, default=600.0); a.add_argument("--label", default="wave"); a.add_argument("--lead", type=float, default=0.5); a.add_argument("--mul", type=float, default=None); a.add_argument("--mulseq", default=""); a.add_argument("--segsec", type=float, default=100.0)
    a = sp.add_parser("check"); a.add_argument("--tags", nargs="*", default=[])
    A = ap.parse_args()
if A.cmd == "check": sys.exit("eunoia_pred_v2：check 是舊流量（Domino ×22、mkplan.need 對照）的自我檢查，v2 不用；要跑請用原檔 eunoia_pred.py check")
sys.exit({"train": cmd_train, "gen": cmd_gen}[A.cmd](A) or 0)
