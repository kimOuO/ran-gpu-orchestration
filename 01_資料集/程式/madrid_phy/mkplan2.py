#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkplan2（11-27 新增，不改 mkplan.py）：依碼塊大小／基圖／碼率換算的「時槽工作量 → 實體層 SM 數」查表。

量測：results/smocc_1127/a/g_sm{16,24,32,48,64,0}.csv（bin/ldpc_cfg，ldpc_slot 的副本，只多 --cfgs；同一 Green Context 做法）。
換算（等效碼塊）：
  每種組態 c 在 SM 數 s 下的「飽和斜率」slope_{c,s}＝p99 對碼字數 n 在 n∈{336,672,1344} 的最小平方斜率（µs/碼塊）。
  權重 w_{c,s}＝slope_{c,s} ÷ slope_{ref,s}，ref＝BG1／B8448／R0.67／10 次（現行查表與 runner 的碼字）。
  任意 (BG, Z, R) 的權重：在該 BG 的量測格點（Z × R）上做雙線性內插，超出範圍取邊界；BG1 R<0.34、BG2 R<0.2 取邊界（parity 列已達上限，再低是重複）。
  一個時槽的等效碼塊 n_eq(s)＝Σ 每塊權重 w(BG, Z, R; s)。
  SM 決策：從 16 往上，第一個讓 mkplan.need 用的 e1 表 interp(n_eq(s)) ≤ 600 µs 的 s。ref 碼字 w≡1，所以舊流量的決策和 mkplan.need 完全相同。
  排程檔第 2 欄＝round(n_eq(s*))（runner 的 ldpc_slot 會解這麼多個 ref 碼字，重現該時槽的量測解碼時間）；第 3 欄＝s*。
"""
import sys, os, csv, glob, numpy as np
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121"); import mkplan
A = "/home/mitlab/stress_test/kubeflow/standalone/results/smocc_1127/a/"
SMS = mkplan.SMS; BUD = mkplan.BUD; SAT = (336, 672, 1344)
ZS = np.array(sorted({a * 2 ** j for a in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8) if a * 2 ** j <= 384}))


def load(sm):
    R = {}
    for r in csv.DictReader(open(f"{A}g_sm{sm}.csv")):
        k = (int(r["bg"]), int(r["B"]), round(float(r["R"]), 3), int(r["iters"]))
        R.setdefault(k, dict(Z=int(r["Z"]), mb=int(r["mb"]), n=[], p99=[], p50=[]))
        R[k]["n"].append(int(r["ncb"])); R[k]["p99"].append(float(r["p99_us"])); R[k]["p50"].append(float(r["p50_us"]))
    for v in R.values():
        for x in ("n", "p99", "p50"): v[x] = np.array(v[x], float)
        m = np.isin(v["n"], SAT); v["slope"] = float(np.polyfit(v["n"][m], v["p99"][m], 1)[0])
    return R


MEAS = {s: load(s) for s in SMS + [0]}
REF = (1, 8448, 0.67, 10)


def weight_table(s):
    """回傳 {(bg, iters): (Z 格點, R 格點, 權重矩陣)}"""
    M = MEAS[s]; ref = M[REF]["slope"]; T = {}
    for bg in (1, 2):
        ks = [k for k in M if k[0] == bg and k[3] == 10 and k[1] in ((1408, 2816, 5280, 8448) if bg == 1 else (320, 960, 1600, 3840))]
        ks = [k for k in ks if k[2] in ((0.34, 0.5, 0.67, 0.85) if bg == 1 else (0.201, 0.3, 0.5, 0.6))]
        Zg = sorted({M[k]["Z"] for k in ks}); Rg = sorted({k[2] for k in ks}); W = np.zeros((len(Zg), len(Rg)))
        for k in ks: W[Zg.index(M[k]["Z"]), Rg.index(k[2])] = M[k]["slope"] / ref
        T[bg] = (np.array(Zg, float), np.array(Rg, float), W)
    return T


WT = {s: weight_table(s) for s in SMS + [0]}


def _interp2(zg, rg, W, z, r):
    z = np.clip(z, zg[0], zg[-1]); r = np.clip(r, rg[0], rg[-1])
    i = np.clip(np.searchsorted(zg, z, side="right") - 1, 0, len(zg) - 2); j = np.clip(np.searchsorted(rg, r, side="right") - 1, 0, len(rg) - 2)
    tz = (z - zg[i]) / (zg[i + 1] - zg[i]); tr = (r - rg[j]) / (rg[j + 1] - rg[j])
    return (W[i, j] * (1 - tz) * (1 - tr) + W[i + 1, j] * tz * (1 - tr) + W[i, j + 1] * (1 - tz) * tr + W[i + 1, j + 1] * tz * tr)


def w_block(bg, Z, R, s):
    """每塊權重（向量化）：bg∈{1,2}、Z＝提升大小、R＝碼率；10 次迭代"""
    bg = np.asarray(bg); out = np.zeros(np.shape(bg), float)
    for b in (1, 2):
        m = bg == b
        if m.any(): zg, rg, W = WT[s][b]; out[m] = _interp2(zg, rg, W, np.asarray(Z, float)[m], np.asarray(R, float)[m])
    return out


def w_cfg(key, s):
    """量測組態的權重（直接量測值，不內插），key＝(bg, B, R, iters)"""
    return MEAS[s][key]["slope"] / MEAS[s][REF]["slope"]


def t_ref(n, s): return np.interp(n, *mkplan.tab[s])


def need_eq(neq_by_s):
    """neq_by_s：{s: 等效碼塊數（陣列）} → (SM 陣列, 對應 s 的等效碼塊陣列)"""
    first = np.asarray(neq_by_s[SMS[0]], float); sm = np.full(first.shape, SMS[-1]); neq = np.asarray(neq_by_s[SMS[-1]], float).copy(); done = np.zeros(first.shape, bool)
    for s in SMS:
        x = np.asarray(neq_by_s[s], float); ok = (~done) & (t_ref(x, s) <= BUD); sm[ok] = s; neq[ok] = x[ok]; done |= ok
    sm[first <= 0] = SMS[0]; return sm, neq


def tb_blocks(A, R, bg2, C):
    """每個 TB 的每塊 Z（TS 38.212 §5.2.2：K'＝B'/C，Kb 依 B，Zc＝最小的 Kb·Zc ≥ K'）"""
    B = A + np.where(A > 3824, 24, 16); Bp = np.where(C > 1, B + 24 * C, B); Kp = Bp / np.maximum(C, 1)
    Kb = np.where(~bg2, 22, np.where(B > 640, 10, np.where(B > 560, 9, np.where(B > 192, 8, 6))))
    return ZS[np.minimum(np.searchsorted(ZS, np.ceil(Kp / Kb)), len(ZS) - 1)], Kp


if __name__ == "__main__":
    print("ref 斜率 µs/碼塊：", {s: round(MEAS[s][REF]["slope"], 3) for s in SMS + [0]})
    for s in SMS:
        zg, rg, W = WT[s][1]; print(f"SM {s} BG1 Z={zg.astype(int).tolist()} R={rg.tolist()}\n", W.round(3))
        zg, rg, W = WT[s][2]; print(f"SM {s} BG2 Z={zg.astype(int).tolist()} R={rg.tolist()}\n", W.round(3))
    # 自檢：ref 流量 → 與 mkplan.need 完全相同
    n = np.arange(0, 1025); sm, _ = need_eq({s: n * 1.0 for s in SMS}); old = np.array([mkplan.need(x) if x > 0 else SMS[0] for x in n])
    print("自檢（ref 流量 0–1024 碼塊）與 mkplan.need 相同：", bool((sm == old).all()))
