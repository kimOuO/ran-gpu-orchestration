# mudi_fit_v2.py（11-27 階段 1b；patch_mudi_v2.py 由 mudi_fit.py 產生，原檔未動）：curve_key 改成「每種模型各自的曲線」（見 patch_mudi_v2.py 檔頭），多 check_models、selftest_v2。
# 以下為 mudi_fit.py 原註解（多訓練曲線的 (2)–(4) 已由 v2 規則取代）：
# Mudi（EuroSys '25）裝置層對照的離線部分：把剖析結果擬合成分段線性的「推論 p99 延遲—推論份額 Δ」曲線（原文式 1），並提供式 4 的求解。
# 原文（Sec. 4.1.1）：GPU% 取 10%–90% 每 10% 一點、固定推論批次與共置訓練；以「連續三點的曲率」定出轉折點 (Δ0, l0)，再以最小平方法求兩段斜率 k1、k2。
# 本文的搬法（詳見 方法計畫討論/09_對照重現_Mudi_Beaver_YinYangRAN.md 第一節）：
#   份額 Δ 的致動有兩種，各自要用各自剖析出來的表（不可混用）：
#     duty＝訓練的運算佔空比：n 個訓練各佔 d＝(1−Δ)/n，節流值 thr＝48·(1−d)/d 毫秒（thr_of）；
#     mps ＝真的 MPS 百分比（CUDA_MPS_ACTIVE_THREAD_PERCENTAGE）：推論 Δ、每個訓練 (1−Δ)/n，由 w_dynM.py 重啟行程套用。
#   轉折點（11-26 18 時修訂）：原文寫「lowest curvature [59]」，而 [59] 是 Kneedle（Satopaa 等 2011），該法把轉折點定義為曲率最大處；
#           三點曲率最低的是最直的一段。因此預設 --cut knee（曲率最大）；另提供 --cut lowest（照字面）與 --cut best（逐一試每個中間點、取兩段擬合殘差最小者）。
#           fit 會把三種取法的結果都存進表（欄位 alt）並印出，讓「取法造成的差」有數字可查。
#   式 4：Δ 只有一維，直接在 1% 格點上由小到大掃描（原文用 CVXPY＋ECOS；MPS 的百分比本來就是整數，結果相同）。
#   多個訓練同跑（11-26 18 時修訂，原草稿取各成員單獨曲線的逐點最大值，方向偏樂觀，已改）：依序找
#     (1) exact：該組合有剖析過（鍵＝模型名排序後以 + 相連）；
#     (2) homog：同跑數相同、全部換成「組合中最重的那個模型」的同質組合曲線（例：beam+lstm64+qoe → beam+beam+beam）；
#     (3) heavy：同跑數相同、表中最重模型的同質組合曲線；
#     (4) solo-max：以上都沒有才退回各成員單獨曲線的逐點最大值，並在紀錄標「optimistic」。
#     (2)(3) 是本文設定，方向偏保守（把輕的當重的算）；原文是用累計層數的預測器。「最重」＝單獨曲線求出的最小份額最大者（同值時比最小 Δ 處的預測延遲）。
# 用法：
#   mudi_fit.py thr <Δ百分比> [n]                              印出對應的節流毫秒數（剖析鏈用）
#   mudi_fit.py fit <out目錄> <前綴> <輸出表.json> [--cut knee|lowest|best] [--x duty|mps]
#                                                              讀 <前綴>_<鍵>_b<批次>_d<Δ百分比>_infer.json 的 p99；鍵可寫成 beamx3（＝beam+beam+beam）
#   mudi_fit.py show <表.json> [期限ms]                        印出各（鍵, 批次）在三種轉折點取法下的最小份額
#   mudi_fit.py selftest                                       不碰 GPU 的自我檢查（合成曲線）
import sys, os, re, json, glob, numpy as np
QREF_MS = 48.0
def thr_of(delta, n=1):
    d = (1.0 - delta) / n; return QREF_MS * (1.0 - d) / d
def _curv(x, y):   # 三點曲率（Menger）；呼叫前兩軸已各自正規化到 [0,1]
    a = np.hypot(x[1] - x[0], y[1] - y[0]); b = np.hypot(x[2] - x[1], y[2] - y[1]); c = np.hypot(x[2] - x[0], y[2] - y[0])
    area2 = abs((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])); return 0.0 if a * b * c == 0 else 2.0 * area2 / (a * b * c)
def _two_seg(x, y, i0):   # 以第 i0 點為轉折點，兩段各自過該點做最小平方
    d0, l0 = float(x[i0]), float(y[i0])
    def slope(m):
        dx = x[m] - d0; dy = y[m] - l0; s = float(np.sum(dx * dx)); return float(np.sum(dx * dy) / s) if s > 0 else 0.0
    k1 = slope(x <= d0); k2 = slope(x >= d0); pr = np.where(x <= d0, k1 * (x - d0) + l0, k2 * (x - d0) + l0)
    return dict(k1=k1, k2=k2, d0=d0, l0=l0, rmse=float(np.sqrt(np.mean((pr - y) ** 2))), n=int(len(x)))
def fit_curve(delta, lat, cut="knee"):
    """回傳 dict(k1,k2,d0,l0,rmse,n)。delta∈(0,1)、lat 為毫秒；至少要 4 點。"""
    o = np.argsort(delta); x = np.asarray(delta, float)[o]; y = np.asarray(lat, float)[o]; n = len(x)
    if n < 4: raise ValueError("至少要 4 個剖析點")
    if cut == "best": return min((_two_seg(x, y, i) for i in range(1, n - 1)), key=lambda c: c["rmse"])
    xn = (x - x[0]) / max(x[-1] - x[0], 1e-9); yn = (y - y.min()) / max(y.max() - y.min(), 1e-9)
    cv = np.array([_curv(xn[i - 1:i + 2], yn[i - 1:i + 2]) for i in range(1, n - 1)])
    return _two_seg(x, y, 1 + int(np.argmax(cv) if cut == "knee" else np.argmin(cv)))
def pred_curve(c, delta):
    return (c["k1"] if delta <= c["d0"] else c["k2"]) * (delta - c["d0"]) + c["l0"]
def _pick_batch(cur, b):   # 用「不小於當下批次的最小已剖析批次」（偏保守）；超出範圍用最大的
    bs = sorted(int(k) for k in cur); return cur[str(next((t for t in bs if t >= b), bs[-1]))]
def _solo_rank(MT, m, b, slo):   # 單獨曲線的「重量」：最小份額（守不住＝無限大）、再比最小 Δ 處的預測延遲
    c = _pick_batch(MT["curves"][m], b); lo, hi = MT["meta"]["dlo"], MT["meta"]["dhi"]
    ms = next((k / 100.0 for k in range(int(round(lo * 100)), int(round(hi * 100)) + 1) if pred_curve(c, k / 100.0) <= slo), 9.0)
    return (ms, pred_curve(c, lo))
def curve_key(MT, models, b, slo=80.0):
    """v2：回傳 (曲線鍵清單, 種類)。exact＝該組合剖析過；否則 per-model：每種模型 m 取 m×n 的同質曲線（有的話）或 m 的單獨曲線，預測取最大值。缺曲線→KeyError（訊息寫明缺哪個）。"""
    C = MT["curves"]; n = len(models); key = "+".join(sorted(models))
    if key in C: return [key], "exact"
    keys = []; kinds = []
    for m in sorted(set(models)):
        hk = "+".join([m] * n)
        if hk in C: keys.append(hk); kinds.append(f"{m}:homog{n}")
        elif m in C: keys.append(m); kinds.append(f"{m}:solo")
        else: raise KeyError(f"mudi 表沒有模型 {m} 的曲線（需要鍵 {m} 或 {hk}）；階段 3 剖析時每種模型都要量")
    return keys, "per-model(" + ",".join(kinds) + ")"
def check_models(MT, models):   # 啟動前檢查：每種作業模型至少有單獨曲線
    miss = sorted({m for m in models if m not in MT["curves"]})
    if miss: raise SystemExit(f"mudi 表 {sorted(MT['curves'])} 缺模型 {miss} 的單獨曲線（v2 混跑需要每種模型各自的曲線）")
def pred(MT, models, b, delta, slo=80.0):
    keys, _ = curve_key(MT, models, b, slo); return max(pred_curve(_pick_batch(MT["curves"][k], b), delta) for k in keys)
def min_share(MT, models, b, slo):
    """原文式 4：守得住 slo 的最小推論份額（1% 格點）；守不住回傳 None。"""
    lo, hi = MT["meta"]["dlo"], MT["meta"]["dhi"]; keys, _ = curve_key(MT, models, b, slo); cs = [_pick_batch(MT["curves"][k], b) for k in keys]
    for k in range(int(round(lo * 100)), int(round(hi * 100)) + 1):
        if max(pred_curve(c, k / 100.0) for c in cs) <= slo: return k / 100.0
    return None
def _key_of(name):   # 檔名裡的鍵：beamx3 → beam+beam+beam；其餘原樣
    m = re.match(r"^(.+)x(\d)$", name); return "+".join([m.group(1)] * int(m.group(2))) if m else name
def collect(outdir, prefix):
    S = {}
    for f in glob.glob(os.path.join(outdir, prefix + "_*_infer.json")):
        m = re.match(re.escape(prefix) + r"_(.+)_b(\d+)_d(\d+)_infer\.json$", os.path.basename(f))
        if not m: continue
        r = json.load(open(f)); S.setdefault(_key_of(m.group(1)), {}).setdefault(m.group(2), []).append((int(m.group(3)) / 100.0, float(r["p99"]), float(r["miss_ratio"])))
    return S
def fit_all(S, cut="knee", x="duty"):
    cur = {}; dl = []; skipped = []
    for key, bb in S.items():
        for b, pts in bb.items():
            d = [p[0] for p in pts]; y = [p[1] for p in pts]
            if len(pts) < 4: skipped.append((key, b, len(pts))); continue
            cur.setdefault(key, {})[b] = dict(fit_curve(d, y, cut), pts=sorted(pts), alt={c: fit_curve(d, y, c) for c in ("knee", "lowest", "best")}); dl += d
    xl = "推論份額 Δ（訓練佔空比＝(1−Δ)/n）" if x == "duty" else "推論的 MPS 百分比 Δ（每個訓練 (1−Δ)/n）"
    return dict(meta=dict(dlo=min(dl), dhi=max(dl), cut=cut, act=x, x=xl, y="推論 p99 (ms)", skipped=skipped), curves=cur)
def with_cut(MT, cut):   # 回傳把每條曲線換成另一種轉折點取法的表（show 用）
    return dict(meta=MT["meta"], curves={k: {b: dict(v["alt"][cut]) if "alt" in v else v for b, v in bb.items()} for k, bb in MT["curves"].items()})
def selftest():
    rng = np.random.default_rng(0); x = np.arange(0.1, 0.91, 0.1)
    true = dict(k1=-150.0, k2=-8.0, d0=0.4, l0=40.0); y = np.array([pred_curve(true, v) for v in x]) + rng.normal(0, 0.5, len(x))
    c = fit_curve(x, y); print("knee  ", {k: round(v, 3) for k, v in c.items()}); assert abs(c["d0"] - 0.4) < 1e-9 and abs(c["k1"] + 150) < 15 and abs(c["k2"] + 8) < 3
    c2 = fit_curve(x, y, "lowest"); print("lowest", {k: round(v, 3) for k, v in c2.items()}, "← 照字面取最低曲率，轉折點落在直線段上")
    c3 = fit_curve(x, y, "best"); print("best  ", {k: round(v, 3) for k, v in c3.items()}); assert c3["rmse"] <= c["rmse"] + 1e-9 and c3["rmse"] <= c2["rmse"] + 1e-9 and abs(c3["d0"] - 0.4) < 1e-9
    qc = {"80": dict(k1=-5.0, k2=-1.0, d0=0.3, l0=20.0), "160": dict(k1=-5.0, k2=-1.0, d0=0.3, l0=25.0)}
    MT = dict(meta=dict(dlo=0.1, dhi=0.9), curves=dict(beam={"80": c, "160": dict(c, l0=c["l0"] + 30)}, qoe=qc))
    a = min_share(MT, ["beam"], 80, 80.0); b = min_share(MT, ["beam"], 160, 80.0); q = min_share(MT, ["qoe"], 80, 80.0); mix = min_share(MT, ["qoe", "beam"], 80, 80.0); inf = min_share(MT, ["beam"], 160, 30.0)
    print("min share beam b80", a, "b160", b, "qoe", q, "mix(solo-max)", mix, "infeasible", inf)
    assert 0.1 <= a < b and q == 0.1 and mix == a and inf is None and min_share(MT, ["beam"], 100, 80.0) == b and curve_key(MT, ["qoe", "beam"], 80)[1].startswith("solo-max")
    # 多訓練：有同質組合曲線時，混合組合改用「最重成員的同質曲線」（偏保守），不再用單獨曲線的最大值
    MT["curves"]["beam+beam"] = {"80": dict(c, l0=c["l0"] + 12), "160": dict(c, l0=c["l0"] + 45)}; MT["curves"]["beam+beam+beam"] = {"80": dict(c, l0=c["l0"] + 25), "160": dict(c, l0=c["l0"] + 60)}
    k2, kind2 = curve_key(MT, ["qoe", "beam"], 80); k3, kind3 = curve_key(MT, ["lstm64", "qoe", "beam"], 80); k4, kind4 = curve_key(MT, ["qoe", "qoe"], 80); k5, kind5 = curve_key(MT, ["beam"] * 3, 80)
    print("curve_key:", (k2, kind2), (k3, kind3), (k4, kind4), (k5, kind5))
    assert (k2, kind2) == (["beam+beam"], "homog") and (k3, kind3) == (["beam+beam+beam"], "homog") and (k4, kind4) == (["beam+beam"], "heavy") and kind5 == "exact"
    m2 = min_share(MT, ["qoe", "beam"], 80, 80.0); m3 = min_share(MT, ["beam"] * 3, 80, 80.0); assert m2 >= mix and m3 >= m2; print("min share 2 個（qoe+beam→beam×2）", m2, "3 個 beam", m3, "（原草稿的單獨最大值給", mix, "）")
    assert abs(thr_of(0.5, 1) - 48.0) < 1e-9 and abs(thr_of(0.4, 3) - 48.0 * 0.8 / 0.2) < 1e-9 and _key_of("beamx3") == "beam+beam+beam" and _key_of("lstm64") == "lstm64"
    print("thr(Δ,n=1) ms:", {int(v * 100): round(thr_of(v), 1) for v in x}); print("selftest OK")
def selftest_v2():
    c = dict(k1=-150.0, k2=-8.0, d0=0.4, l0=40.0); q = dict(k1=-5.0, k2=-1.0, d0=0.3, l0=20.0); l = dict(k1=-20.0, k2=-2.0, d0=0.3, l0=30.0)
    MT = dict(meta=dict(dlo=0.1, dhi=0.9), curves=dict(beam={"80": c}, qoe={"80": q}, lstm64={"80": l}))
    k, kind = curve_key(MT, ["qoe", "beam", "lstm64"], 80); print("混跑三種、只有單獨曲線：", k, kind); assert k == ["beam", "lstm64", "qoe"] and kind.startswith("per-model")
    ms = min_share(MT, ["qoe", "beam", "lstm64"], 80, 80.0); mb = min_share(MT, ["beam"], 80, 80.0); print("最小份額 三種", ms, "只有 beam", mb); assert ms == mb   # beam 最重，三條取最大值＝beam 那條
    MT["curves"]["lstm64+lstm64+lstm64"] = {"80": dict(l, l0=90.0, k2=-30.0)}   # lstm64 三個同跑比 beam 單獨還重
    k, kind = curve_key(MT, ["lstm64", "beam", "lstm64"], 80); print("有 lstm64×3 同質曲線：", k, kind); assert k == ["beam", "lstm64+lstm64+lstm64"]
    assert min_share(MT, ["lstm64", "beam", "lstm64"], 80, 80.0) > mb
    MT["curves"]["beam+lstm64+qoe"] = {"80": dict(c, l0=55.0)}; assert curve_key(MT, ["qoe", "lstm64", "beam"], 80) == (["beam+lstm64+qoe"], "exact")
    try: curve_key(dict(meta=MT["meta"], curves=dict(beam={"80": c})), ["beam", "qoe"], 80); assert False
    except KeyError as e: print("缺曲線會明確報錯：", e)
    try: check_models(dict(curves=dict(beam={})), ["beam", "lstm64"]); assert False
    except SystemExit as e: print("check_models：", e)
    print("selftest_v2 OK")
if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if c == "thr": print(f"{thr_of(int(sys.argv[2]) / 100.0, int(sys.argv[3]) if len(sys.argv) > 3 else 1):.1f}")
    elif c == "fit":
        MT = fit_all(collect(sys.argv[2], sys.argv[3]), opt("--cut", "knee"), opt("--x", "duty")); json.dump(MT, open(sys.argv[4], "w"), indent=1, ensure_ascii=False)
        for k, bb in sorted(MT["curves"].items()):
            for b, v in sorted(bb.items(), key=lambda t: int(t[0])): print(f"{k:16s} b{b:>4s} n={v['n']} 轉折 Δ0={v['d0']:.2f} l0={v['l0']:.1f} ms k1={v['k1']:.1f} k2={v['k2']:.1f} rmse={v['rmse']:.2f} ms ｜三種取法的 rmse：" + " ".join(f"{a}={v['alt'][a]['rmse']:.2f}(Δ0={v['alt'][a]['d0']:.2f})" for a in ("knee", "lowest", "best")) + " ｜p99：" + " ".join(f"{int(round(p[0] * 100))}%:{p[1]:.0f}" for p in v["pts"]))
        if MT["meta"]["skipped"]: print("點數不足 4、未擬合：", MT["meta"]["skipped"])
    elif c == "show":
        MT = json.load(open(sys.argv[2])); slo = float(sys.argv[3]) if len(sys.argv) > 3 else 80.0
        for k, bb in sorted(MT["curves"].items()):
            print(k, " ".join(f"b{b}: " + "/".join(f"{a}={min_share(with_cut(MT, a), k.split('+'), int(b), slo)}" for a in ("knee", "lowest", "best")) for b in sorted(bb, key=int)))
    elif c == "selftest": selftest_v2()
    elif c == "selftest_orig": selftest()
    else: print("見檔頭說明")
