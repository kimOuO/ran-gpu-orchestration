# YinYangRAN（INFOCOM 2024）第一層對照的重寫版：流量直方圖、可靠度分位數估計器、YYR-Lite（式 8）、YYR-Full（式 6、7），以及把決策寫成排程檔＋AI 端軌跡。
# 依據：會議論文作者版（Zenodo 10686545）第 III-D、IV、V、VI 節。差異表與待確認事項在 方法計畫討論/09_對照重現_Mudi_Beaver_YinYangRAN.md 第三節。
# 11-26 18:14 依稽核報告（論文搜尋/核對_1126_對照重現程度稽核_第一層.md 第四節 C）修正；修正處以「【修】」標示。
# 原文：每個決策週期 t（δ＝1 秒或更長）選給 DU 的 SM 份額 a_t∈A，其餘給 ML；狀態 s_t＝(φ_t, a_{t−1})，φ_t＝上一週期 TB 的二維直方圖（SNR×大小，D＝5）。
#       成本 C＝a_t＋Δ，換組態時 Δ＝(r/δ)(1−a_t)（式 1、2）；限制：可靠度的 τ 分位數 > 1−ε。
#       估計器：兩層卷積（8、4 個 3×3 濾波器）＋兩層 256 單元全連接，卷積吃 φ、全連接吃卷積輸出加 a_t；輸出 N＝10 個分位數，quantile Huber loss；取最低分位 τ1＝0.005。
# 本文的搬法（標「本文設定」者原文沒有或無法照做）：
#   直方圖只有「每時槽碼塊數」一維（本文的實體層 SNR 固定），5 格，邊界 --edges（本文設定）；
#   【修】值＝各格的上行時槽數／(NREF×δ)，NREF＝400＝每秒上行時槽數的參考上限（各排程檔每秒列數的最大值為 269–393；本文設定）。
#        排程檔與 ldpc.csv 只有上行時槽（每秒約 160–200 列），所以列和＝「該秒有流量的上行時槽數／400」，一般約 0.4–0.5、最大約 1。
#        （草稿誤用 0.5 ms 格點數 2000 當分母，列和只有 0.08–0.10。）另在估計器輸入端逐格除以訓練資料的標準差（存在權重檔的 xs；本文設定）。
#   可靠度＝該週期內 1 ms 內解完的時槽比例（原文是 TB 比例；P5）；動作集合 A＝16,24,32,48,64 個 SM（正規化時除以 M＝84）；
#   致動不是 MPS 重設，而是 Green Context 切換（r≈0）；r 仍是決策參數，另可在工作者端以 --rcfg 模擬中斷（w_dynY.py）；
#   預期流量 φ̃（原文未說明來源）：
#       persist:H      以當下直方圖當未來 H 個週期的預期（本文設定、不用未來資訊）。【注意】此設定下 Full 與 Lite 逐週期相同，只留作對照。
#       ar:H:<json>    【修，新增】逐格一階自迴歸 φ̃_{t+k}＝μ＋ρ^k(φ_t−μ)，μ、ρ 由「訓練用流量」事先擬合（fitfc），評估時不看未來（本文設定）。Full 的主要設定。
#       oracle:<σ>     真實未來加雜訊；用了評估流量的未來，只能當「理想預知」的上限參考（P21）。
#       file:<npy>     外部給的預期序列。
#   分位數集合除 τ1＝0.005 外原文未列，取 0.005,0.1,…,0.9；κ、最佳化器、訓練回合數為本文設定（κ 由留出資料挑選，見 yyr_train.py）。
# 用法（都不碰 GPU；估計器的訓練需要 torch，主機沒有，由 yyr_train.sh 在 pytorch 容器內以 CPU 執行）：
#   yyr.py data  <輸出.npz> <SM數>:<ldpc.csv> [...] [--delta 1] [--edges 64,128,256,384] [--ddl 1000]     由固定保留的量測輪次建訓練資料
#   yyr.py fitfc <輸出.json> <排程檔> [...] [--delta 1]                                                   由訓練用流量擬合自迴歸預期
#   yyr.py plan  <來源排程檔> <輸出排程檔> <軌跡名稱> --est qnet:<權重.npz>|knn:<資料.npz> --alg lite|full [--eps 0.1] [--delta 1] [--r 0.5] [--fc ar:10:<json>]
#   yyr.py sweep <來源排程檔> --est ... [--eps 0.1] [--r 0.5] [--ar <json>]                               不上機的對照表：Lite／Full 各預期方式／預期誤差／δ＝60
#   yyr.py cmpest <來源排程檔> <估計器甲> <估計器乙> [--eps 0.1,0.01]                                      兩個估計器在同一段流量上選的份額差多少
#   yyr.py mktraffic rotate <來源> <輸出> <秒> ｜ cut <來源> <輸出> <起秒> <迄秒>                          由既有排程檔衍生訓練用流量
#   yyr.py selftest [--noreal]
import sys, os, json, csv, itertools, numpy as np
SMS = [16, 24, 32, 48, 64]; MSM = 84.0; TAUS = [0.005, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; EDGES = [64, 128, 256, 384]
GRID_PER_S = 2000      # AI 端軌跡的格點：0.5 ms 一格（與 resv.py、w_dynW.py 相同）
NREF = 400.0           # 直方圖的分母：每秒上行時槽數的參考上限（本文設定）
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- 流量直方圖 ----------
def hists(t_s, ncb, delta, edges=EDGES, nper=None):
    """每個週期一列：各大小格的上行時槽數／(NREF×δ)。碼塊數為 0 的列不計入任何一格。"""
    t_s = np.asarray(t_s, float); ncb = np.asarray(ncb); nper = nper or int(np.floor(t_s[-1] / delta)) + 1
    k = np.minimum((t_s / delta).astype(int), nper - 1); b = np.searchsorted(edges, ncb, side="left"); m = ncb > 0
    H = np.zeros((nper, len(edges) + 1)); np.add.at(H, (k[m], b[m]), 1.0); return H / (NREF * delta)

def load_plan(p):
    a = np.loadtxt(p); return a[:, 0] / 1e6, a[:, 1].astype(int), a[:, 2].astype(int)

def load_ldpc(f):
    r = list(csv.DictReader(open(f)))
    return (np.array([float(x["sched_us"]) for x in r]) / 1e6, np.array([int(x["ncb"]) for x in r]), np.array([float(x["lat_us"]) for x in r]),
            np.array([int(float(x["sm"])) for x in r]) if r and "sm" in r[0] else None)

def dataset(pairs, delta=1.0, edges=EDGES, ddl=1000.0, skip=200, minn=20):
    """pairs＝[(SM數, ldpc.csv)]。樣本＝(上一週期的直方圖 φ, a, 本週期的可靠度)，與原文 s_t＝(Φ(T_{t−1}), ·) 的時間關係相同。
    【修】直方圖用全部的列（草稿先丟掉前 skip 列才算直方圖，使第 0 週期偏低）；前 skip 列（暖機，與 runW.sh 的摘要相同）與碼塊數 0 的列只是不進可靠度標籤。
    回傳 X、A、Z，以及 G（來源輪次編號）、P（週期編號）、N（該週期進標籤的時槽數），供留出檢查分組。"""
    X, Aa, Z, G, P, N = [], [], [], [], [], []
    for g, (sm, f) in enumerate(pairs):
        t, n, lat, _ = load_ldpc(f); H = hists(t, n, delta, edges); k = np.minimum((t / delta).astype(int), len(H) - 1)
        lab = (np.arange(len(t)) >= skip) & (n > 0); cnt = np.bincount(k[lab], minlength=len(H)); good = np.bincount(k[lab], weights=(lat[lab] <= ddl).astype(float), minlength=len(H))
        for p in range(1, len(H)):
            if cnt[p] < minn: continue
            X.append(H[p - 1]); Aa.append(sm); Z.append(good[p] / cnt[p]); G.append(g); P.append(p); N.append(cnt[p])
    return np.array(X), np.array(Aa, float), np.array(Z), np.array(G), np.array(P), np.array(N)

# ---------- 估計器 ----------
class KnnEst:
    """非原文：以最近鄰的經驗分位數代替類神經網路，供交叉檢查與不需 torch 的測試。"""
    def __init__(s, X, A, Z, k=25, tau=TAUS[0]): s.X, s.A, s.Z, s.k, s.tau = X, A, Z, k, tau
    def q(s, phi, sm):
        m = s.A == sm
        if not m.any(): raise ValueError(f"訓練資料沒有 SM={sm}")
        d = np.abs(s.X[m] - phi).sum(axis=1); i = np.argsort(d)[:min(s.k, m.sum())]; return float(np.quantile(s.Z[m][i], s.tau))

class FnEst:
    def __init__(s, fn): s.fn = fn
    def q(s, phi, sm): return s.fn(phi, sm)

class QNetNp:
    """估計器的 numpy 前向（權重由 yyr_train.py 匯出）。輸入 φ 視為 1×1×D 的圖，3×3 卷積、補零 1（只有中間一列的權重起作用）；權重檔有 xs 時先逐格除以 xs。"""
    def __init__(s, w): s.w = {k: np.asarray(w[k]) for k in w.files} if hasattr(w, "files") else w
    def all(s, phi, sm):
        w = s.w; x = np.asarray(phi, float)
        if "xs" in w: x = x / w["xs"]
        x = x[None, :]
        for c in ("c1", "c2"):
            K = w[c + "w"][:, :, 1, :]; xp = np.pad(x, ((0, 0), (1, 1))); D = x.shape[1]
            x = np.maximum(0.0, np.stack([sum((K[o, :, j][:, None] * xp[:, j:j + D]).sum(axis=0) for j in range(3)) + w[c + "b"][o] for o in range(K.shape[0])]))
        h = np.concatenate([x.reshape(-1), [sm / MSM]])
        for f in ("f1", "f2"): h = np.maximum(0.0, w[f + "w"] @ h + w[f + "b"])
        return w["ow"] @ h + w["ob"]
    def q(s, phi, sm): return float(s.all(phi, sm)[0])

def load_est(spec):
    kind, path = spec.split(":", 1)
    if kind == "qnet": return QNetNp(np.load(path))
    if kind == "knn":
        d = np.load(path); return KnnEst(d["X"], d["A"], d["Z"])
    raise ValueError(spec)

# ---------- 留出資料檢查（只用 numpy；yyr_train.py 與主機端測試共用） ----------
def split_blocks(P, delta=1.0, block_s=60.0, k=5, pick=2):
    """依時間分塊留出：每 block_s 秒一塊，每 k 塊留第 pick 塊（約 1/k）。同一段流量在各保留階的輪次裡是同一段時間，所以留出的流量在任何保留階都沒被訓練看過。本文設定。"""
    return (np.floor(np.asarray(P) * delta / block_s).astype(int) % k) == pick

def pinball(z, q, tau):
    u = np.asarray(z) - np.asarray(q); return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))

def holdout_metrics(est, X, A, Z, base_q=None, eps_list=(0.1, 0.01), tau=TAUS[0]):
    """留出資料上的指標。base_q＝{SM數: 訓練資料在該階的 τ 分位數}，是「不看流量、每階一個常數」的基準；估計器的 pinball 應不大於它。
    錯放率＝估計器說達標（q̂≥1−ε）而實際該秒可靠度低於 1−ε 的比例；錯擋率＝估計器說不達標而實際達標的比例。"""
    Q = np.array([est.q(x, a) for x, a in zip(X, A)]); out = dict(n=int(len(Z)), tau=tau, cover=float(np.mean(Z < Q)), pinball=pinball(Z, Q, tau))
    if base_q is not None: out["pinball_base"] = pinball(Z, np.array([base_q[int(a)] for a in A]), tau)
    for e in eps_list:
        f = Q >= 1 - e; bad = Z < 1 - e
        out[f"eps{e}"] = dict(n_feasible=int(f.sum()), false_feasible=(float(bad[f].mean()) if f.any() else None), n_infeasible=int((~f).sum()), over_conservative=(float((~bad[~f]).mean()) if (~f).any() else None))
    out["by_sm"] = {int(s): dict(n=int((A == s).sum()), cover=float(np.mean(Z[A == s] < Q[A == s])), z_mean=float(Z[A == s].mean()), q_mean=float(Q[A == s].mean())) for s in sorted(set(A.tolist()))}
    return out

# ---------- 預期流量 ----------
def fit_ar(Phis):
    """逐格一階自迴歸：φ_{t+1}−μ＝ρ(φ_t−μ)。Phis＝數段訓練用流量的直方圖序列。ρ 截在 [0, 0.999]。"""
    allp = np.vstack(Phis); mu = allp.mean(axis=0); num = np.zeros(len(mu)); den = np.zeros(len(mu))
    for Ph in Phis:
        d = Ph - mu; num += (d[1:] * d[:-1]).sum(axis=0); den += (d[:-1] ** 2).sum(axis=0)
    rho = np.clip(np.where(den > 0, num / np.maximum(den, 1e-30), 0.0), 0.0, 0.999); return mu, rho

def fc_ar(phi, mu, rho, H): return [np.maximum(0.0, mu + rho ** k * (phi - mu)) for k in range(1, H + 1)]

# ---------- 決策 ----------
def feasible(est, phi, eps, A, strict=False):
    f = [i for i, s in enumerate(A) if (est.q(phi, s) > 1 - eps if strict else est.q(phi, s) >= 1 - eps)]
    return f if f else [len(A) - 1]   # 沒有任何份額達標時給最大份額（原文未述，本文設定）

def cost(ip, i, A, rd): return A[i] / MSM + (rd * (1 - A[i] / MSM) if i != ip else 0.0)   # 式 1、2；rd＝r/δ

def lite(Phi, est, eps, A=SMS):
    """式 8：每個週期貪心取達標的最小份額。Phi[t]＝決策 t 時看到的直方圖（上一週期的流量）；第 0 個週期沒有觀測，給最大份額（本文設定）。"""
    a = [len(A) - 1]
    for t in range(1, len(Phi)): a.append(feasible(est, Phi[t], eps, A)[0])
    return a

def dp(feas_seq, A, rd, i_term=None):
    """式 6：由後往前算 J̃[t][上一動作]。feas_seq[t]＝第 t 個週期（以預期流量算）的達標動作；終端成本＝換到終止動作的重設成本（i_term=None 則為 0）。"""
    T = len(feas_seq); n = len(A); J = np.zeros((T + 1, n))
    if i_term is not None: J[T] = [cost(ip, i_term, A, rd) - A[i_term] / MSM for ip in range(n)]
    for t in range(T - 1, -1, -1):
        for ip in range(n): J[t][ip] = min(cost(ip, i, A, rd) + J[t + 1][i] for i in feas_seq[t])
    return J

def full(Phi, est, eps, rd, A=SMS, fc="ar:10", i_term=None, rng=None, ar=None):
    """式 7：線上一步前瞻 min C(s_t,a)＋J̃_{t+1}(φ̃_{t+1},a)，限制用實際觀測的 φ_t。
    file／oracle：照原文，離線先以整段預期序列算好 J̃。persist／ar：預期由當下的觀測產生，所以每個週期以未來 H 個週期的預期重算 J̃（滾動視窗，本文設定）。"""
    T = len(Phi); p = fc.split(":"); kind = p[0]; a = [len(A) - 1]; J = None
    if kind in ("file", "oracle"):
        if kind == "file": Pt = np.load(p[1])[:T]
        else:
            sg = float(p[1]); rng = rng or np.random.default_rng(0); Pt = np.maximum(0.0, Phi + rng.normal(0.0, sg * max(Phi.sum(axis=1).mean(), 1e-12) / Phi.shape[1], Phi.shape)) if sg > 0 else Phi
        J = dp([feasible(est, Pt[t], eps, A, strict=True) for t in range(T)], A, rd, i_term)   # 離線階段
    elif kind == "ar":
        if ar is None: ar = json.load(open(p[2]))
        mu, rho = np.array(ar["mu"]), np.array(ar["rho"])
    elif kind != "persist": raise ValueError(fc)
    for t in range(1, T):
        fa = feasible(est, Phi[t], eps, A)
        if J is not None: nxt = J[t + 1]
        elif kind == "persist": nxt = dp([feasible(est, Phi[t], eps, A, strict=True)] * int(p[1]), A, rd)[0]   # 預期未來 H 個週期與當下相同
        else: nxt = dp([feasible(est, f, eps, A, strict=True) for f in fc_ar(Phi[t], mu, rho, int(p[1]))], A, rd)[0]
        a.append(min(fa, key=lambda i: (cost(a[-1], i, A, rd) + nxt[i], i)))
    return a

def summary(a, A, rd):
    sm = np.array([A[i] for i in a]); nre = int(np.sum(np.diff(a) != 0)); c = sum(cost(a[t - 1] if t else a[0], a[t], A, rd) for t in range(len(a)))
    return dict(periods=len(a), mean_sm=float(sm.mean()), reconfigs=nre, reconfig_ratio=nre / max(len(a) - 1, 1), cost_mean=c / len(a), dist={int(s): float((sm == s).mean()) for s in A})

def plan_phi(src, delta, edges=EDGES):
    """由排程檔算「決策 t 時看到的直方圖」：Phi[t]＝第 t−1 個週期的流量；Phi[0]＝全零（沒有觀測）。"""
    t, n, need = load_plan(src); H = hists(t, n, delta, edges); return np.vstack([np.zeros((1, H.shape[1])), H[:-1]]), H

def write_plan(src, out_plan, traj_file, a, A, delta):
    """排程檔第三欄改成該週期的份額（實體層就跑在這個份額裡）；AI 端軌跡＝同一序列放到 0.5 ms 格點。"""
    P = np.loadtxt(src); k = np.minimum((P[:, 0] / 1e6 / delta).astype(int), len(a) - 1); sm = np.array([A[i] for i in a])[k]
    os.makedirs(os.path.dirname(os.path.abspath(out_plan)), exist_ok=True); open(out_plan, "w").write("".join(f"{int(t)} {int(c)} {s}\n" for t, c, s in zip(P[:, 0], P[:, 1], sm)))
    F = np.repeat(np.array([A[i] for i in a], dtype=np.int32), int(round(GRID_PER_S * delta))); os.makedirs(os.path.dirname(os.path.abspath(traj_file)), exist_ok=True); np.save(traj_file, F)
    return float(np.mean(sm < P[:, 2])), sm

class Memo:
    """同一個（直方圖, 份額）只算一次估計器。"""
    def __init__(s, est): s.est = est; s.c = {}
    def q(s, phi, sm):
        k = (np.asarray(phi, float).tobytes(), sm)
        if k not in s.c: s.c[k] = s.est.q(phi, sm)
        return s.c[k]

# ---------- 衍生訓練用流量 ----------
def mktraffic(kind, src, out, *args):
    P = np.loadtxt(src); T = P[:, 0]
    if kind == "rotate":   # 把後段搬到前面：新時間＝(原時間−shift) mod 總長；總長取到整秒
        sh = float(args[0]) * 1e6; L = np.ceil(T[-1] / 1e6) * 1e6; t2 = np.mod(T - sh, L); o = np.argsort(t2, kind="stable"); P = P[o]; P[:, 0] = t2[o]
    elif kind == "cut":
        a, b = float(args[0]) * 1e6, float(args[1]) * 1e6; m = (T >= a) & (T < b); P = P[m]; P[:, 0] -= a
    else: raise ValueError(kind)
    assert np.all(np.diff(P[:, 0]) >= 500), "時槽間隔小於 0.5 ms"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); open(out, "w").write("".join(f"{int(t)} {int(c)} {int(s)}\n" for t, c, s in P))
    return len(P), P[-1, 0] / 1e6

# ---------- 自我檢查 ----------
def selftest(real=True):
    rng = np.random.default_rng(1); A = [16, 32, 64]; T = 7
    load = np.array([0.1, 0.5, 0.1, 0.5, 0.1, 0.9, 0.1]); Phi = np.zeros((T, 5)); Phi[:, 0] = load
    est = FnEst(lambda phi, sm: 1.0 if sm / 64.0 >= phi[0] else 0.5)
    L = lite(Phi, est, 0.1, A); assert [A[i] for i in L] == [64, 32, 16, 32, 16, 64, 16], L
    F0 = full(Phi, est, 0.1, 0.0, A, "oracle:0"); assert F0 == L, (F0, L)   # r＝0 時 Full 與 Lite 相同
    rd = 0.5; F = full(Phi, est, 0.1, rd, A, "oracle:0"); cst = lambda a: sum(cost(a[t - 1], a[t], A, rd) for t in range(1, T))
    best = min((cst([L[0]] + list(c)), [L[0]] + list(c)) for c in itertools.product(range(3), repeat=T - 1) if all(est.q(Phi[t], A[c[t - 1]]) >= 0.9 for t in range(1, T)))
    print("lite", [A[i] for i in L], "cost %.3f" % cst(L), "| full(oracle:0)", [A[i] for i in F], "cost %.3f" % cst(F), "| 窮舉最佳 %.3f" % best[0]); assert abs(cst(F) - best[0]) < 1e-9 and cst(F) <= cst(L) and summary(F, A, rd)["reconfigs"] <= summary(L, A, rd)["reconfigs"]
    Fp = full(Phi, est, 0.1, rd, A, "persist:3"); assert all(est.q(Phi[t], A[Fp[t]]) >= 0.9 for t in range(1, T)); print("full persist:3", [A[i] for i in Fp], "cost %.3f" % cst(Fp))
    # 自迴歸預期：平均負載高（μ=0.5）、ρ=0.5 時，低負載週期預期會回升，Full 不應每次都降到最低；且每個週期都必須達標
    ar = dict(mu=[0.5, 0, 0, 0, 0], rho=[0.5, 0, 0, 0, 0]); Fa = full(Phi, est, 0.1, rd, A, "ar:5", ar=ar); assert all(est.q(Phi[t], A[Fa[t]]) >= 0.9 for t in range(1, T))
    print("full ar:5", [A[i] for i in Fa], "cost %.3f" % cst(Fa), "重設", summary(Fa, A, rd)["reconfigs"], "（lite 重設", summary(L, A, rd)["reconfigs"], "）"); assert summary(Fa, A, rd)["reconfigs"] <= summary(L, A, rd)["reconfigs"]
    mu, rho = fit_ar([np.array([[0.0], [1.0], [0.5], [0.25], [0.125]])]); assert 0 <= rho[0] <= 0.999
    x = np.zeros((400, 1));
    for i in range(1, 400): x[i] = 0.3 + 0.8 * (x[i - 1] - 0.3) + 0.01 * rng.normal()
    mu, rho = fit_ar([x]); assert abs(rho[0] - 0.8) < 0.1 and abs(mu[0] - 0.3) < 0.05, (mu, rho); f = fc_ar(np.array([1.0]), np.array([0.3]), np.array([0.5]), 2); assert abs(f[0][0] - 0.65) < 1e-12 and abs(f[1][0] - 0.475) < 1e-12
    # 估計器 numpy 前向：形狀，以及 xs 縮放等價於先除再算
    w = dict(c1w=rng.normal(size=(8, 1, 3, 3)), c1b=rng.normal(size=8), c2w=rng.normal(size=(4, 8, 3, 3)), c2b=rng.normal(size=4), f1w=rng.normal(size=(256, 21)), f1b=rng.normal(size=256), f2w=rng.normal(size=(256, 256)), f2b=rng.normal(size=256), ow=rng.normal(size=(10, 256)), ob=rng.normal(size=10))
    y0 = QNetNp(w).all(Phi[1] / 2.0, 32); assert y0.shape == (10,); w2 = dict(w, xs=np.full(5, 2.0)); assert np.allclose(QNetNp(w2).all(Phi[1], 32), y0)
    # 直方圖：分母是 NREF×δ；邊界落點
    t = np.array([0.0005, 0.4, 0.9995, 1.0, 1.5]); H = hists(t, np.array([64, 65, 0, 400, 16]), 1.0); assert H.shape == (2, 5) and H[0, 0] * NREF == 1 and H[0, 1] * NREF == 1 and H[1, 4] * NREF == 1 and H[1, 0] * NREF == 1 and H[0].sum() * NREF == 2
    # 資料集：第 0 週期的直方圖是完整的（不因暖機列而偏低）；暖機列與 0 碼塊列不進標籤
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = d + "/x.csv"; rows = ["slot,sched_us,ncb,start_late_us,exec_us,lat_us,sm"]
        for i in range(600): tt = i * 5000.0; rows.append(f"{i},{tt},{16 if i % 2 else 0},0,0,{2000.0 if (i < 250 or i == 451) else 100.0},16")   # 每 5 ms 一列，共 3 秒；前 250 列與第 451 列超時
        open(f, "w").write("\n".join(rows) + "\n"); X, Aa, Z, G, P, N = dataset([(16, f)], skip=200, minn=5)
        assert list(P) == [1, 2] and abs(X[0, 0] * NREF - 100) < 1e-9 and X[0, 1:].sum() == 0, (P, X)   # 第 0 週期 200 列裡有流量的 100 列全在第一格
        assert N[0] == 100 and abs(Z[0] - 0.75) < 1e-9 and abs(Z[1] - 0.99) < 1e-9, (N, Z)            # 週期 1：第 200–399 列的奇數列 100 個，其中 201–249 的 25 個超時
        p2 = d + "/p.txt"; open(p2, "w").write("".join(f"{i * 100000} {16 + i} 16\n" for i in range(50)))   # 5 秒
        n1, T1 = mktraffic("rotate", p2, d + "/r.txt", 2); R = np.loadtxt(d + "/r.txt"); assert n1 == 50 and R[0, 1] == 36 and R[-1, 1] == 35 and R[0, 0] == 0 and R[30, 0] == 3e6 and R[30, 1] == 16
        n2, T2 = mktraffic("cut", p2, d + "/c.txt", 1, 3); Cc = np.loadtxt(d + "/c.txt"); assert n2 == 20 and Cc[0, 0] == 0 and Cc[0, 1] == 26
        Ph, Hh = plan_phi(p2, 1.0); assert Ph.shape == (5, 5) and Ph[0].sum() == 0 and np.allclose(Ph[1], Hh[0])
        u, smw = write_plan(p2, d + "/o.txt", d + "/t.npy", [2, 0, 1, 1, 0], [16, 32, 64], 1.0); O = np.loadtxt(d + "/o.txt"); Ft = np.load(d + "/t.npy")
        assert len(Ft) == 5 * GRID_PER_S and Ft[0] == 64 and Ft[GRID_PER_S] == 16 and Ft[2 * GRID_PER_S] == 32 and O[0, 2] == 64 and O[10, 2] == 16 and O[20, 2] == 32
    # 留出檢查的指標
    Xh = rng.random((200, 5)); Ah = np.repeat([16.0, 64.0], 100); Zh = np.where(Ah == 64, 1.0, 0.8); eh = FnEst(lambda phi, sm: 1.0 if sm == 64 else 0.95)
    mh = holdout_metrics(eh, Xh, Ah, Zh, {16: 0.8, 64: 1.0}); assert mh["eps0.1"]["false_feasible"] == 0.5 and mh["eps0.01"]["n_feasible"] == 100 and mh["eps0.01"]["over_conservative"] == 0.0 and mh["pinball_base"] == 0.0 and mh["pinball"] > 0
    assert split_blocks(np.arange(600)).sum() == 120 and split_blocks(np.array([119, 120, 179, 180]))[1:3].all()
    print("selftest（合成）OK")
    if not real: return
    prs = [(s, f"{HERE}/out/W5_s{s}_ldpc.csv") for s in (32, 48, 64)]
    if not all(os.path.exists(f) for _, f in prs): print("沒有 W5_s32/48/64 的量測檔，略過真實資料檢查"); return
    X, Aa, Z, G, P, N = dataset(prs); print("真實資料（W5 固定 32／48／64，shift 流量，6 個波束訓練排隊）：樣本", len(Z), "直方圖列和 平均 %.3f 最大 %.3f" % (X.sum(axis=1).mean(), X.sum(axis=1).max()), {int(s): (round(float(Z[Aa == s].mean()), 4), round(float(np.quantile(Z[Aa == s], 0.005)), 4), round(float((Z[Aa == s] < 1).mean()), 3)) for s in (32, 48, 64)}, "（平均可靠度, 0.5% 分位, 有超時的週期比例）")
    te = split_blocks(P, 1.0, 20.0, 3, 1); ek = KnnEst(X[~te], Aa[~te], Z[~te]); bq = {s: float(np.quantile(Z[~te][Aa[~te] == s], TAUS[0])) for s in (32, 48, 64)}; mh = holdout_metrics(ek, X[te], Aa[te], Z[te], bq)
    print("留出檢查的流程（最近鄰估計器、每 20 秒一塊留 1/3）：n", mh["n"], "涵蓋率 %.3f pinball %.5f 基準 %.5f" % (mh["cover"], mh["pinball"], mh["pinball_base"]), {k: v for k, v in mh.items() if k.startswith("eps")})
    est = Memo(KnnEst(X, Aa, Z)); src = "/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119/sched_fixed_shift.txt"; Phi, Hh = plan_phi(src, 1.0); Ar = [32, 48, 64]; mu, rho = fit_ar([Hh]); ar = dict(mu=mu.tolist(), rho=rho.tolist())
    print("自迴歸擬合（就地以 shift 擬合，只為走通流程）：μ", np.round(mu, 3).tolist(), "ρ", np.round(rho, 3).tolist())
    for eps in (0.1, 0.01):
        rows = [("lite", lite(Phi, est, eps, Ar))] + [(fc, full(Phi, est, eps, 0.5, Ar, fc, ar=ar)) for fc in ("persist:10", "ar:10", "oracle:0")]
        print(f"eps={eps} r/δ=0.5 | " + " | ".join(f"{n} 平均SM {summary(a, Ar, 0.5)['mean_sm']:.1f} 重設 {summary(a, Ar, 0.5)['reconfigs']} 成本 {summary(a, Ar, 0.5)['cost_mean']:.3f}" for n, a in rows))
    print("（以上只檢查資料流程跑得通：訓練與決策用同一段流量、只有三個份額、不是原文的估計器，不是結果）")

def _opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

def _row(n, a, A, rd): s = summary(a, A, rd); return f"  {n:22s} 平均SM {s['mean_sm']:5.1f} 重設 {s['reconfigs']:4d} 平均成本 {s['cost_mean']:.4f} 分布 " + " ".join(f"{k}:{v:.2f}" for k, v in s["dist"].items())

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""; delta = _opt("--delta", 1.0); edges = [int(x) for x in _opt("--edges", ",".join(map(str, EDGES))).split(",")]
    A = [int(x) for x in _opt("--A", ",".join(map(str, SMS))).split(",")]
    if cmd == "selftest": selftest("--noreal" not in sys.argv)
    elif cmd == "data":
        prs = [(int(p.split(":", 1)[0]), p.split(":", 1)[1]) for p in sys.argv[3:] if ":" in p and not p.startswith("--") and p.split(":", 1)[0].isdigit()]
        miss = [f for _, f in prs if not os.path.exists(f)]
        if miss: print("缺量測檔：", miss); sys.exit(2)
        X, Aa, Z, G, P, N = dataset(prs, delta, edges, _opt("--ddl", 1000.0)); np.savez(sys.argv[2], X=X, A=Aa, Z=Z, G=G, P=P, N=N, edges=edges, delta=delta, nref=NREF, files=np.array([f for _, f in prs]))
        print(f"資料 {sys.argv[2]}：樣本 {len(Z)}；直方圖列和 平均 {X.sum(axis=1).mean():.3f} 最大 {X.sum(axis=1).max():.3f}；每週期進標籤的時槽數 中位 {int(np.median(N))}")
        for s in sorted(set(Aa)): m = Aa == s; print(f"  SM {int(s)}: 樣本 {int(m.sum())} 平均可靠度 {Z[m].mean():.4f} 0.5% 分位 {np.quantile(Z[m], 0.005):.4f} 有超時的週期 {np.mean(Z[m] < 1) * 100:.1f}% 低於 0.99 的週期 {np.mean(Z[m] < 0.99) * 100:.1f}% 低於 0.9 的週期 {np.mean(Z[m] < 0.9) * 100:.1f}%")
        zm = [Z[Aa == s].mean() for s in sorted(set(Aa))]; print("  份額愈大平均可靠度愈高：", "是" if all(b >= a - 1e-4 for a, b in zip(zm, zm[1:])) else "否（請看上表，可能是雜訊或干擾）")
    elif cmd == "fitfc":
        srcs = [p for p in sys.argv[3:] if not p.startswith("--") and os.path.exists(p)]; mu, rho = fit_ar([plan_phi(s, delta, edges)[1] for s in srcs])
        json.dump(dict(mu=mu.tolist(), rho=rho.tolist(), delta=delta, edges=edges, src=srcs), open(sys.argv[2], "w")); print("自迴歸預期", sys.argv[2], "μ", np.round(mu, 4).tolist(), "ρ", np.round(rho, 3).tolist(), "來源", [os.path.basename(s) for s in srcs])
    elif cmd == "plan":
        src, outp, name = sys.argv[2:5]; est = Memo(load_est(_opt("--est", ""))); eps = _opt("--eps", 0.1); r = _opt("--r", 0.5); alg = _opt("--alg", "lite"); fc = _opt("--fc", "persist:10")
        Phi, _ = plan_phi(src, delta, edges)
        a = lite(Phi, est, eps, A) if alg == "lite" else full(Phi, est, eps, r / delta, A, fc)
        tf = os.path.join(_opt("--trajdir", os.path.join(HERE, "traj")), name + ".npy")
        under, sm = write_plan(src, outp, tf, a, A, delta); info = dict(summary(a, A, r / delta), alg=alg, eps=eps, delta=delta, r=r, fc=(fc if alg == "full" else ""), est=_opt("--est", ""), under_need_ratio=under, src=src, plan=outp, a=[A[i] for i in a])
        json.dump(info, open(tf[:-4] + ".json", "w")); print("YYRPLAN", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k not in ("a", "src", "plan")}); print("  排程檔", outp, "｜軌跡", tf)
    elif cmd == "sweep":
        src = sys.argv[2]; est = Memo(load_est(_opt("--est", ""))); r = _opt("--r", 0.5); arf = _opt("--ar", ""); ar = json.load(open(arf)) if arf else None
        Phi, Hh = plan_phi(src, delta, edges); rd = r / delta
        for eps in [float(x) for x in _opt("--eps", "0.25,0.1,0.01").split(",")]:
            print(f"[{os.path.basename(src)} ε={eps} δ={delta} r={r}（成本以式 1、2 計，r/δ={rd}）]"); L = lite(Phi, est, eps, A); cl = summary(L, A, rd)["cost_mean"]; print(_row("lite", L, A, rd))
            for fc in ["persist:10"] + (["ar:10"] if ar else []) + ["oracle:0", "oracle:0.25", "oracle:0.5", "oracle:1.0"]:
                F = full(Phi, est, eps, rd, A, fc, ar=ar); print(_row("full " + fc, F, A, rd), "｜成本／lite %.3f" % (summary(F, A, rd)["cost_mean"] / cl), "｜與 lite 逐週期相同" if F == L else "")
            d2 = 60.0; Phi2, _ = plan_phi(src, d2, edges)   # 原文圖 12：δ 拉長後 Full 與 Lite 相同（估計器是以 δ＝1 秒訓練的，這裡只看決策結構）
            if len(Phi2) >= 3: L2 = lite(Phi2, est, eps, A); F2 = full(Phi2, est, eps, r / d2, A, "oracle:0"); print(f"  δ=60 秒：lite 重設 {summary(L2, A, r / d2)['reconfigs']}、full(oracle:0) 重設 {summary(F2, A, r / d2)['reconfigs']}、逐週期相同＝{F2 == L2}")
    elif cmd == "cmpest":
        src = sys.argv[2]; e1, e2 = Memo(load_est(sys.argv[3])), Memo(load_est(sys.argv[4])); Phi, _ = plan_phi(src, delta, edges)
        for eps in [float(x) for x in _opt("--eps", "0.1,0.01").split(",")]:
            a1, a2 = np.array(lite(Phi, e1, eps, A)), np.array(lite(Phi, e2, eps, A)); s1, s2 = np.array(A)[a1], np.array(A)[a2]
            print(f"CMPEST {os.path.basename(src)} ε={eps}: 甲 平均SM {s1.mean():.1f}｜乙 平均SM {s2.mean():.1f}｜逐週期相同 {np.mean(a1 == a2) * 100:.1f}%｜甲較高 {np.mean(a1 > a2) * 100:.1f}%｜乙較高 {np.mean(a2 > a1) * 100:.1f}%")
    elif cmd == "mktraffic":
        n, T = mktraffic(sys.argv[2], sys.argv[3], sys.argv[4], *sys.argv[5:]); print("已寫", sys.argv[4], "列數", n, "長度 %.1f 秒" % T)
    else: print("見檔頭說明")
