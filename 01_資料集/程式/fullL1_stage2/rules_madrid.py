#!/usr/bin/env python3
# P232 乙二 §4：Madrid（madrid_1210）每 cell 每時槽位元 B（×1）→ Beaver 28 個上行向量（MCS 0–27）的兩種換算規則。只用 CPU、只讀。
# B＝ue_<窗>.npz 的 bits_lte（×1，每 UE 每 U 時槽合併後的 LTE 位元）依「到達時槽 slot」加總；16 cell 同步複製，所以單 cell 一條序列。
# TBS(MCS)＝4 層、273 PRB、14 符元、1 個 DMRS 符元（2 CDM 群不放資料 → 每 PRB 156 RE）的 NR TBS（38.214 §5.1.3.2，phy_load.tbs n_dmrs_re=12），
#   和產生出的 TV（TV_bv_ul_mcsXX）tb_pars 逐一核對（見報告）。
import sys, json, numpy as np
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119")
import phy_load as pl
D = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/madrid_1210/"
OUT = sys.argv[1]
WINS = ["tune_median", "tune_busy", "eval_median", "eval_busy"]; NS = 1_440_000
TBS = np.array([pl.tbs(273, m, layers=4, n_dmrs_re=12)[0] for m in range(28)], np.int64)
TBS144 = np.array([pl.tbs(273, m, layers=4, n_dmrs_re=24)[0] for m in range(28)], np.int64)
assert np.all(np.diff(TBS) > 0)

B = {}
for w in WINS:
    z = np.load(D + f"ue_{w}.npz"); s = z["slot"].astype(np.int64); b = z["bits_lte"].astype(np.int64)
    B[w] = np.bincount(s, weights=b, minlength=NS).astype(np.int64)[:NS]
    assert len(B[w]) == NS

def rule1(b, k):
    """TBS ≥ k·B 的最小 MCS；空時槽 −1；超過 MCS 27 → 28（報告為溢出，送 MCS 27）"""
    m = np.full(len(b), -1, np.int64); ne = b > 0
    m[ne] = np.searchsorted(TBS, k * b[ne], side="left")   # 0..28
    return m

def dist(m):
    n = len(m); ne = m >= 0; out = {"empty": float((~ne).mean())}
    c = np.bincount(m[ne], minlength=29)
    out["frac_all"] = (c / n).tolist(); out["frac_nonempty"] = (c / ne.sum()).tolist()
    out["over27_all"] = float(c[28] / n); out["over27_nonempty"] = float(c[28] / ne.sum())
    mm = np.minimum(m[ne], 27); out["mean_mcs_nonempty"] = float(mm.mean()); out["median_mcs_nonempty"] = float(np.median(mm))
    return out

res = {"TBS_156RE": TBS.tolist(), "TBS_144RE": TBS144.tolist(), "windows": {}}
for w in WINS:
    b = B[w]; ne = b[b > 0]
    res["windows"][w] = {"nonempty_frac": float((b > 0).mean()), "B_mean_all": float(b.mean()),
        "B_nonempty_pct": {p: float(np.percentile(ne, q)) for p, q in [("p50", 50), ("p90", 90), ("p99", 99), ("p99.9", 99.9), ("p99.99", 99.99)]}, "B_max": int(b.max())}
tune = np.concatenate([B["tune_median"], B["tune_busy"]]); tne = tune[tune > 0]
p999 = float(np.percentile(tne, 99.9)); bmax = float(tne.max())
k_p = TBS[27] / p999; k_m = TBS[27] / bmax
res["tune_pool"] = {"p99.9_nonempty": p999, "max": bmax, "k_p999": k_p, "k_max": k_m,
    "p99.9_all_incl_empty": float(np.percentile(tune, 99.9)), "k_p999_all_incl_empty": float(TBS[27] / np.percentile(tune, 99.9))}
# 規則二：調整段（兩窗合併、非空時槽）的分位數切 28 階
qs = np.percentile(tne, np.arange(1, 28) * 100 / 28)
res["rule2_thresholds_bits"] = qs.tolist()
def rule2(b):
    m = np.full(len(b), -1, np.int64); ne = b > 0
    m[ne] = np.searchsorted(qs, b[ne], side="right")   # 0..27
    return m
for w in WINS:
    b = B[w]
    res["windows"][w]["rule1_kp999"] = dist(rule1(b, k_p))
    res["windows"][w]["rule1_kmax"] = dist(rule1(b, k_m))
    res["windows"][w]["rule1_k8"] = dist(rule1(b, 8.0))
    res["windows"][w]["rule1_k1"] = dist(rule1(b, 1.0))
    res["windows"][w]["rule2"] = dist(rule2(b))
    res["windows"][w]["rule2_k8"] = dist(rule2(8 * b))  # 以 ×1 的門檻套 8B（示範：排名規則若沿用 ×1 門檻）
json.dump(res, open(OUT, "w"), indent=1)
print("k_p999 %.3f k_max %.3f p999 %.0f max %.0f" % (k_p, k_m, p999, bmax))
