# -*- coding: utf-8 -*-
"""Madrid LTE 毫秒級上行排程紀錄 → 5G NR（100 MHz、273 PRB）每毫秒的 LDPC 碼塊數。
換算（都是我們的假設，寫明以便做敏感度分析）：
  1. 只取上行（direction==0；判斷依據：該方向 TBS 最大值不超過單碼字上限、樣本 MCS 5×5 PRB＝424 位元符合 LTE 上行 TBS 表）。
  2. PRB：每筆授權的 PRB 佔比（nof_prb ÷ 該站 PRB 總數）× 273。
  3. MCS：以 LTE 該筆的頻譜效率 tbs ÷ (nof_prb×144 RE) 找 NR MCS 表 2 中 Qm×R 最接近者。
  4. 層數：參數 layers（1 或 4）。
  5. 一個 LTE 子訊框（1 ms）對應一個 NR 上行時槽。
  6. 清理：原始檔同一毫秒同一 RNTI 有重複列（解碼器重複輸出），只留一筆；清理後某毫秒 PRB 總和仍超過該站 PRB 總數時，把該毫秒的碼塊數按比例縮到滿頻。
輸出每秒彙總（碼塊總數、該秒內單毫秒最大碼塊數、PRB 佔比總和、有排程的毫秒數）與每毫秒碼塊數直方圖。
用法：madrid_cb.py <parquet...> --out x.npz"""
import sys, os, argparse, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phy_load as pl
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out"); A = ap.parse_args()
SE = np.array([q * r / 1024 for q, r in pl.MCS2])
TAB = {L: np.array([[pl.code_blocks(*pl.tbs(p, m, layers=L)[:2])[0] if p else 0 for m in range(28)] for p in range(274)]) for L in (1, 4)}
fs = [pq.ParquetFile(f) for f in A.files]
npr = max(int(np.nanmax(f.read_row_group(g, columns=["nof_prb"])["nof_prb"].to_numpy(zero_copy_only=False).astype(np.float64))) for f in fs for g in range(0, f.metadata.num_row_groups, max(1, f.metadata.num_row_groups // 20)))
NP = min(x for x in (6, 15, 25, 50, 75, 100) if x >= npr); print("cell PRB", npr, "->", NP, flush=True)
sec = {}; hist = {L: np.zeros(4096, np.int64) for L in (1, 4)}; nrow = 0; ndup = 0; ncap = 0; mcs_h = np.zeros(28, np.int64); dirh = np.zeros(2, np.int64)
def acc(s, cols):
    for k, v in zip(s.tolist(), zip(*[c.tolist() for c in cols])):
        o = sec.get(k)
        if o is None: sec[k] = list(v)
        else: o[0] += v[0]; o[1] = max(o[1], v[1]); o[2] += v[2]; o[3] = max(o[3], v[3]); o[4] += v[4]; o[5] += v[5]
for f in fs:
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["timestamp", "direction", "nof_prb", "tbs_sum", "rnti"])
        I = lambda n: np.nan_to_num(t[n].to_numpy(zero_copy_only=False).astype(np.float64), nan=-1).astype(np.int64)   # 部分列組有空值
        d = I("direction"); P_, T_, R_ = I("nof_prb"), I("tbs_sum"), I("rnti"); tsa = t["timestamp"].to_numpy(zero_copy_only=False); dirh += np.bincount(d[(d >= 0) & (d <= 1)], minlength=2)[:2]
        m = (d == 0) & (P_ > 0) & (T_ > 0) & (R_ >= 0) & np.isfinite(tsa)
        ts = tsa[m]; prb = P_[m]; tb = T_[m]; rn = R_[m]; nrow += len(ts)
        if not len(ts): continue
        _, keep = np.unique(np.floor(ts * 1000).astype(np.int64) * 65536 + rn, return_index=True); keep.sort(); ndup += len(ts) - len(keep); ts, prb, tb = ts[keep], prb[keep], tb[keep]
        nm = np.abs(tb[:, None] / (prb[:, None] * 144.0) - SE[None, :]).argmin(1); mcs_h += np.bincount(nm, minlength=28)
        nprb = np.clip(np.rint(prb / NP * 273).astype(int), 1, 273)
        tick = np.floor(ts * 1000).astype(np.int64); u, inv = np.unique(tick, return_inverse=True)
        c1 = np.bincount(inv, TAB[1][nprb, nm]).astype(np.int64); c4 = np.bincount(inv, TAB[4][nprb, nm]).astype(np.int64); pf = np.bincount(inv, prb / NP)
        ov = pf > 1; ncap += int(ov.sum()); c1[ov] = (c1[ov] / pf[ov]).astype(np.int64); c4[ov] = (c4[ov] / pf[ov]).astype(np.int64); pf[ov] = 1.0
        hist[1] += np.bincount(np.minimum(c1, 4095), minlength=4096); hist[4] += np.bincount(np.minimum(c4, 4095), minlength=4096)
        s = u // 1000; us, si = np.unique(s, return_inverse=True)
        mx = lambda c: np.array([c[si == i].max() for i in range(len(us))]) if len(us) < 50 else np.maximum.reduceat(c, np.r_[0, np.flatnonzero(np.diff(s)) + 1])
        acc(us, [np.bincount(si, c1).astype(np.int64), mx(c1), np.bincount(si, c4).astype(np.int64), mx(c4), np.bincount(si, pf), np.bincount(si).astype(np.int64)])
        if g % 100 == 0: print(os.path.basename(f.metadata.created_by or ""), g, f.metadata.num_row_groups, nrow, flush=True)
k = np.array(sorted(sec)); v = np.array([sec[i] for i in k])
np.savez_compressed(A.out, sec=k, sum_cb1=v[:, 0], max_cb1=v[:, 1], sum_cb4=v[:, 2], max_cb4=v[:, 3], sum_prbfrac=v[:, 4], active_ms=v[:, 5], hist1=hist[1], hist4=hist[4], mcs_hist=mcs_h, cell_prb=NP, dir_counts=dirh, n_ul=nrow, n_dup=ndup, n_capped_ms=ncap)
print("done", A.out, "UL grants", nrow, "seconds", len(k), "dir", dirh, "dup rows", ndup, "capped ms", ncap)
