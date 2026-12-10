# Beaver（arXiv 2610.02522）「只切運算單元」簡化版的決策端：SM sizer。不含原文的 HBM 頻寬守衛（PTX 改寫）。
# 原文：L_p50(C, θ, s) = τ0(θ) + C·τ1(θ) + (M/s)·C·τ2(θ)；C＝cell 數、θ＝cell 組態、s＝給 vRAN 的 SM 數、M＝整張卡的 SM 數；
#       1,008 種組態各 3,000 個時槽，最小平方擬合；異質時槽取 τ0 最大值、τ1 與 τ2 加總，加安全餘量 R_p99.9，解出滿足期限的最小 s，向上取到支援的切分。
# 本文的搬法（詳見 方法計畫討論/09_對照重現_Mudi_Beaver_YinYangRAN.md）：
#   C＝該時槽的 LDPC 碼塊數（本文的實體層只有 LDPC 解碼，沒有 cell 組態 θ 這一維，所以只有一組 τ）；
#   擬合資料＝smocc_1121/e1 的單獨解碼量測（每個 SM 數 × 6 種碼塊數，各 300 次的 p50），與評估流量無關；
#   餘量 R（本文設定）＝擬合點上「實測 p99 − 模型 p50」的最大值（e1 沒有 p99.9），可用 --margin 覆寫；
#   期限預算 BUD 預設 600 µs（與 mkplan.py 相同，P29：應在調整段決定）；支援的切分＝16,24,32,48,64（與其他方法相同；原文是 8 個一階）。
# 用法：
#   beaver_sizer.py fit                                   擬合並印出係數、誤差、與 mkplan 查表的比較
#   beaver_sizer.py resize <來源排程檔> <輸出排程檔>      保留前兩欄（時間、碼塊數），第三欄改成 sizer 算的 SM 數
#   選項：--bud <µs> --margin <µs> --M <整卡 SM 數> --e1 <目錄>
# 跑法：第三欄是實體層每個時槽自己用的 SM 數；AI 端用 hold:0.5（逐時槽跟隨、不維持），即 PLAN=<新檔名> ./runW.sh <名稱> hold:0.5 <策略> <作業檔>
import sys, csv, os, numpy as np
E1 = "/home/mitlab/stress_test/kubeflow/standalone/results/smocc_1121/e1"; SMS = [16, 24, 32, 48, 64]; FIT_S = [8, 16, 24, 32, 48, 64, 76]
def load(e1=E1, ss=FIT_S):
    R = []
    for s in ss:
        f = f"{e1}/sm{s}.csv"
        if not os.path.exists(f): continue
        for x in csv.DictReader(open(f)): R.append((float(x["ncb"]), float(s), float(x["p50_us"]), float(x["p99_us"])))
    return np.array(R)
def fit(R, M=84.0):
    """最小平方：p50 ≈ τ0 + C·τ1 + (M/s)·C·τ2。回傳 (τ0, τ1, τ2), 殘差資訊, 餘量 R。"""
    C, s, p50, p99 = R.T; X = np.stack([np.ones_like(C), C, (M / s) * C], axis=1); tau, *_ = np.linalg.lstsq(X, p50, rcond=None); pr = X @ tau
    rel = np.abs(pr - p50) / p50; margin = float(np.max(p99 - pr))
    return tau, dict(rmse=float(np.sqrt(np.mean((pr - p50) ** 2))), rel_med=float(np.median(rel)), rel_p95=float(np.percentile(rel, 95)), under_max=float(np.max(p50 - pr))), margin
def predict(tau, C, s, M=84.0): return tau[0] + C * tau[1] + (M / s) * C * tau[2]
def need(tau, C, bud, margin, M=84.0, sms=SMS):
    if C <= 0: return sms[0]
    for s in sms:
        if predict(tau, C, s, M) + margin <= bud: return s
    return sms[-1]
def _opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""; M = _opt("--M", 84.0); bud = _opt("--bud", 600.0); e1 = _opt("--e1", E1)
    if cmd not in ("fit", "resize"): print("見檔頭說明"); sys.exit(0)
    R = load(e1); tau, info, mg = fit(R, M); margin = _opt("--margin", mg)
    print(f"擬合點 {len(R)}（SM {sorted(set(R[:, 1].astype(int)))} × 碼塊 {sorted(set(R[:, 0].astype(int)))}）  τ0={tau[0]:.1f} µs  τ1={tau[1]:.4f} µs/碼塊  τ2={tau[2]:.4f} µs/碼塊（M={M:g}）")
    print(f"p50 擬合誤差：rmse {info['rmse']:.1f} µs、相對誤差中位 {info['rel_med'] * 100:.1f}%、95 百分位 {info['rel_p95'] * 100:.1f}%、最大低估 {info['under_max']:.1f} µs；餘量 R={margin:.1f} µs；預算 {bud:g} µs")
    if cmd == "fit":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            import mkplan; ref = {n: mkplan.need(n) for n in (16, 64, 128, 192, 256, 320, 384, 512, 640)}
        except Exception as e: ref = repr(e)
        print("sizer （碼塊→SM）：", {n: need(tau, n, bud, margin, M) for n in (16, 64, 128, 192, 256, 320, 384, 512, 640)}); print("mkplan（碼塊→SM）：", ref)
        lo = [(int(c), int(s)) for c, s, p50, p99 in R if s in SMS and need(tau, c, bud, margin, M) == s and p99 > bud]
        print("sizer 選的階在擬合點上實測 p99 超過預算的（低配）：", lo if lo else "無")
    else:
        a = np.loadtxt(sys.argv[2]); sm = np.array([need(tau, c, bud, margin, M) for c in a[:, 1]]); old = a[:, 2].astype(int)
        open(sys.argv[3], "w").write("".join(f"{int(t)} {int(c)} {s}\n" for t, c, s in zip(a[:, 0], a[:, 1], sm)))
        print(sys.argv[3], "SM 分布", {s: round(float((sm == s).mean()), 3) for s in SMS}, "平均 %.1f" % sm.mean(), "｜原檔平均 %.1f" % old.mean(), "；較原檔高／同／低的時槽比例 %.3f／%.3f／%.3f" % ((sm > old).mean(), (sm == old).mean(), (sm < old).mean()))
