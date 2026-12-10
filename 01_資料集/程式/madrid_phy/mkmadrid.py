#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""11-27 Madrid LTE 上行 → 5G NR 每上行時槽 LDPC 碼塊數（映射 A，位元保留），依 Beaver／Weaver 組成 c 個 cell 的情境。

映射 A（`paper/11實驗重新調整/論文搜尋/查證_1127_4G轉5G的對應方式.md` §2、§4.1）：
  1. 只取上行（direction==0）。每筆 LTE 授權的 tbs_sum（位元；已核對與 TS 36.213 Table 7.1.7.2.1-1 逐筆一致 >99.9%）原量保留。
  2. TTI 以 sfn×10+subframe 為準（本機六站的 sfn 都是已展開的計數）；時間戳只用來定位窗起點（側錄失步時計數不前進，時間戳與計數最多差數秒）。
  3. 同一 TTI、同一 RNTI 的重複列只留 TBS 最大的一筆。
  4. I_MCS 29–31（36.213 Table 8.6.1-1 的適應性重傳，TBS 欄為 0）沿用同 RNTI 前 40 ms 內最後一次新傳的 TBS／PRB／MCS；找不到的丟掉。
     I_MCS ≤28 而 TBS 為 0 的列丟掉。非適應性重傳（無 DCI）看不到。
  5. 時間：NR 100 MHz、30 kHz、TDD DDDSU，每 2.5 ms 1 個 U 時槽（每秒 400 個）。時槽 j 收 LTE TTI ∈ [T0+2.5j, T0+2.5j+2.5)，
     同一 RNTI 在同一時槽的授權合成一個 NR TB。排程檔時間＝2500·j µs。
  6. 分段：TS 38.212 §6.2.2 選基圖（碼率取 LTE 頻譜效率 TBS/(PRB×144) 在 38.214 表 5.1.3.1-1 最接近者，依位元加權）、
     §6.2.1 TB CRC、§5.2.2 分段（Kcb 8448／3840）。與 results/phyload_1119/phy_load.code_blocks 相同（向量化，啟動時逐筆核對）。
  7. 不乘任何位元或碼塊倍數（主輸出）。上限 640 碼塊（與 ldpc_slot --maxcw 640 相同）；SM 數由 slotgc_1121/mkplan.need 查表（不修改，直接 import）。
     不做 mkplan 主程式的「四捨五入到 16 的倍數」：Madrid 單 cell 每時槽只有 0–20 個碼塊，取 16 的倍數會把大多數時槽變成 0。

情境（每個 900 秒＝360,000 個 U 時槽）：
  Beaver 式：單一站（選站規則見 select）的一個窗複製到 c∈{1,2,4,8,16} 個 cell。
     bvSync＝c 份完全相同（Beaver 原文的複製）；bvShift＝c 份取自同一站、同一小時內、起點錯開 0,+120,−120,+240,…,+960 秒的不同 900 秒窗。
  Weaver 式：c∈{1..6} 個不同站相加（wv），各站取同一個當地鐘點、各自的日期。
選窗規則（事先寫定，見 select）：工作日（週一至週五、排除馬德里公眾假日）依日期先後，前一半為調整段（tune）、後一半為評估段（eval）；
  忙時／中位時只用調整段日期的每小時平均上行 PRB 使用率決定；窗＝該小時的 :22:30–:37:30（當地時間）；日期＝該段中覆蓋率合格、窗內負載為中位（偏低）的那一天。

用法：nice -n 19 bash -c 'ulimit -v 8000000; python3 mkmadrid.py select|build|sens|all'
輸出：results/slotgc_1121/madrid_1127/（不覆寫：任何輸出檔已存在就中止）
"""
import sys, os, json, math, time, datetime
from zoneinfo import ZoneInfo
import numpy as np
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119/pylib"); import pyarrow.parquet as pq
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119"); import phy_load as pl
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121"); import mkplan

D = "/home/mitlab/stress_test/kubeflow/standalone/paper/dataseet/madrid_lte/ms_raw/dataset/"
NPZ = "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119/madrid/"
OUT = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/madrid_1127/"
SHIFTLE = "/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119/sched_fixed_shiftLE.txt"
ST = {  # 站名: (parquet 檔（依時間先後）, LTE PRB 數, 每秒彙總檔)
    "I-796": (["I-796-raw-df-ms.parquet"], 50, "I796.npz"),
    "I-1815": (["I-1815-raw-df-ms.parquet"], 100, "I1815.npz"),
    "I-2650": (["I-2650-raw-df-ms.parquet"], 100, "I2650.npz"),
    "II-816": (["II-816-raw-df-ms-part1.parquet", "II-816-raw-df-ms-part2.parquet"], 50, "II816.npz"),
    "II-1835": (["II-1835-raw-df-ms-part1.parquet", "II-1835-raw-df-ms-part2.parquet"], 100, "II1835.npz"),
    "II-2650": (["II-2650-raw-df-ms.parquet"], 100, "II2650.npz"),
}
# 馬德里（全國＋馬德里自治區＋馬德里市）在資料期間的公眾假日（◐ 依官方行事曆記憶整理）
HOL = {"2020-04-09", "2020-04-10", "2020-05-01", "2020-05-15", "2021-03-19", "2021-04-01", "2021-04-02"}
TZ = ZoneInfo("Europe/Madrid")
LO, HI = 1.546e9, 1.672e9          # 合理時間戳範圍（2019-01～2022-12），之外視為壞時間戳
SPS = 400; DUR = 900; NSL = SPS * DUR; CAP = 640
WOFF = 1350                         # 窗起點＝整點後 22 分 30 秒
OFFS = [0, 120, -120, 240, -240, 360, -360, 480, -480, 600, -600, 720, -720, 840, -840, 960]   # bvShift 各 cell 的起點錯開（秒）
SPAN_PRE, SPAN_POST = 960, 960      # Beaver 站的抽取範圍＝窗前 960 秒到窗後 960 秒
CS_BV = [1, 2, 4, 8, 16]; CS_WV = [1, 2, 3, 4, 5, 6]
# TS 38.214 Table 5.1.3.1-1（MCS 0–28 的 Qm、R×1024；由 3GPP 38.214 j50 原檔抽出，見查證檔 §2）
NR1 = [(2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602), (2, 679), (4, 340), (4, 378), (4, 434), (4, 490),
       (4, 553), (4, 616), (4, 658), (6, 438), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (6, 910), (6, 948)]
SE1 = np.array([q * r / 1024 for q, r in NR1]); Q1 = np.array([q for q, _ in NR1], float)
UE_CAP_BITS = int(156 * 273 * 6 * 948 / 1024)   # 敏感度 ×k 時每 UE-時槽的上限（273 PRB、1 層、表 1 MCS 28；同 ascale.py）
NEED = np.array([mkplan.need(n) if n > 0 else mkplan.SMS[0] for n in range(CAP + 1)])
TH = {s: int(np.argmax(NEED >= s)) for s in (24, 32, 48, 64)}


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def wnew(path, text=None, npz=None):
    if os.path.exists(path): sys.exit(f"拒絕覆寫：{path} 已存在")
    if npz is not None: np.savez_compressed(path, **npz)
    else: open(path, "w").write(text)


def code_blocks_vec(A, R):
    A = np.asarray(A, np.int64); R = np.asarray(R, float)
    bg2 = (A <= 292) | ((A <= 3824) & (R <= 0.67)) | (R <= 0.25)
    B = A + np.where(A > 3824, 24, 16); kcb = np.where(bg2, 3840, 8448)
    C = np.where(B <= kcb, 1, np.ceil(B / (kcb - 24))).astype(np.int64)
    return np.where(A > 0, C, 0), bg2


def _selftest():
    rng = np.random.default_rng(0); A = np.r_[rng.integers(1, 200000, 20000), [1, 292, 293, 3824, 3825, 8424, 8425, 3816, 3817]]
    R = np.r_[rng.uniform(0.05, 0.95, 20000), [0.2, 0.67, 0.68, 0.25, 0.26, 0.9, 0.9, 0.5, 0.5]]
    C, _ = code_blocks_vec(A, R); ref = np.array([pl.code_blocks(int(a), float(r))[0] for a, r in zip(A, R)])
    assert np.array_equal(C, ref), "向量化分段與 phy_load.code_blocks 不一致"


# ---------------------------------------------------------------- 選窗
def local_epoch(sec):
    """UTC 秒 → 馬德里當地「牆上時鐘」秒（逐小時查 zoneinfo，夏令時正確）"""
    hrs = np.unique(sec // 3600); off = {int(h): int(datetime.datetime.fromtimestamp(int(h) * 3600, TZ).utcoffset().total_seconds()) for h in hrs}
    return sec + np.vectorize(off.get)(sec // 3600)


def utc_of(date_str, sec_of_day):
    y, m, d = map(int, date_str.split("-")); h, r = divmod(int(sec_of_day), 3600); mi, s = divmod(r, 60)
    return datetime.datetime(y, m, d, h, mi, s, tzinfo=TZ).timestamp()


def select():
    W = {"rule": "工作日依日期前半＝tune、後半＝eval；忙時＝tune 日期每小時平均上行 PRB 使用率最高的鐘點；中位時＝08–20 時中最接近這 13 個鐘點中位數者；"
                 "窗＝該鐘點 :22:30 起 900 秒（當地時間）；日期＝該段中窗內覆蓋率 ≥99.5%（Beaver 站另要求前後 16 分鐘的抽取範圍 ≥99%）、窗內負載為中位（偏低）的那一天；"
                 "Beaver 站＝tune 忙時使用率最高的站；Weaver 共同鐘點＝各站 tune 鐘點曲線除以各自最大值後相加，取最大（忙）與 08–20 時最接近中位（中位）；"
                 "Weaver 站序＝共同忙時的 tune 使用率由高到低", "stations": {}}
    P = {}
    for s, (_, NP, f) in ST.items():
        d = np.load(NPZ + f); sec = d["sec"]; ok = (sec > LO) & (sec < HI); sec = sec[ok]; use = d["sum_prbfrac"][ok] / 1000.0
        sec, iu = np.unique(sec, return_index=True); use = use[iu]
        loc = local_epoch(sec); day = loc // 86400; sod = loc % 86400; hr = sod // 3600
        days = np.unique(day); info = []
        for dd in days:
            ds = datetime.date(1970, 1, 1) + datetime.timedelta(days=int(dd)); wd = ds.weekday()
            m = (day == dd) & (hr >= 8) & (hr < 22); cov = m.sum() / (14 * 3600)
            info.append((ds.isoformat(), wd, float(cov)))
        elig = [x[0] for x in info if x[1] < 5 and x[0] not in HOL and x[2] >= 0.9]
        nt = len(elig) // 2; tune, ev = elig[:nt], elig[nt:]
        dstr = np.array([(datetime.date(1970, 1, 1) + datetime.timedelta(days=int(x))).isoformat() for x in day])
        mt = np.isin(dstr, tune)
        prof = np.array([use[mt & (hr == h)].mean() if (mt & (hr == h)).any() else np.nan for h in range(24)])
        P[s] = dict(sec=sec, use=use, dstr=dstr, sod=sod, prof=prof, tune=tune, eval=ev)
        W["stations"][s] = {"weekday_dates_all": [x for x in info if x[1] < 5], "excluded_weekdays": [x for x in info if x[1] < 5 and x[0] not in elig],
                            "tune_dates": tune, "eval_dates": ev, "tune_hourly_ul_prb_use_pct": [None if np.isnan(v) else round(v * 100, 3) for v in prof]}
        log(s, "工作日合格", len(elig), "tune", tune[0] if tune else None, "…", tune[-1] if tune else None, "eval", ev[0] if ev else None, "…", ev[-1] if ev else None)

    def hours(prof):
        hb = int(np.nanargmax(prof)); day = prof[8:21]; med = np.nanmedian(day); hm = 8 + int(np.nanargmin(np.abs(day - med))); return hb, hm

    def pick(s, H, split, span):
        p = P[s]; c = []
        for ds in p[split]:
            md = p["dstr"] == ds; w0 = H * 3600 + WOFF
            mw = md & (p["sod"] >= w0) & (p["sod"] < w0 + DUR); covw = mw.sum() / DUR
            ms = md & (p["sod"] >= w0 - SPAN_PRE) & (p["sod"] < w0 + DUR + SPAN_POST); covs = ms.sum() / (DUR + SPAN_PRE + SPAN_POST)
            if covw >= 0.995 and (not span or covs >= 0.99): c.append((float(p["use"][mw].sum() / DUR), ds, covw, covs))
        if not c: return None
        c.sort(); u, ds, covw, covs = c[(len(c) - 1) // 2]
        return {"station": s, "date": ds, "hour": H, "t0_utc": utc_of(ds, H * 3600 + WOFF), "local": f"{ds} {H:02d}:22:30", "ul_prb_use_pct": round(u * 100, 3),
                "cov_window": round(covw, 4), "cov_span": round(covs, 4), "n_candidate_dates": len(c), "candidates": [(x[1], round(x[0] * 100, 3)) for x in c]}

    for s in ST: W["stations"][s]["busy_hour"], W["stations"][s]["median_hour"] = hours(P[s]["prof"])
    bvst = max(ST, key=lambda s: np.nanmax(P[s]["prof"])); W["beaver_station"] = bvst
    norm = sum(np.nan_to_num(P[s]["prof"] / np.nanmax(P[s]["prof"])) for s in ST); W["weaver_norm_profile"] = [round(float(v), 3) for v in norm]
    hb, hm = hours(norm); W["weaver_hours"] = {"busy": hb, "median": hm}
    W["weaver_order"] = sorted(ST, key=lambda s: -P[s]["prof"][hb])
    W["windows"] = {}
    for split in ("tune", "eval"):
        for kind in ("busy", "median"):
            H = W["stations"][bvst]["busy_hour" if kind == "busy" else "median_hour"]
            W["windows"][f"bv_{split}_{kind}"] = pick(bvst, H, split, True)
            Hw = W["weaver_hours"][kind]
            W["windows"][f"wv_{split}_{kind}"] = {s: pick(s, Hw, split, False) for s in W["weaver_order"]}
    os.makedirs(OUT, exist_ok=True); wnew(OUT + "windows.json", json.dumps(W, ensure_ascii=False, indent=1))
    log("Beaver 站", bvst, "忙時/中位時", W["stations"][bvst]["busy_hour"], W["stations"][bvst]["median_hour"], "Weaver 鐘點", W["weaver_hours"], "站序", W["weaver_order"])
    for k, v in W["windows"].items():
        if k.startswith("bv"): log(k, v and (v["local"], v["ul_prb_use_pct"]))
        else: log(k, {s: (x and (x["local"], x["ul_prb_use_pct"])) for s, x in v.items()})


# ---------------------------------------------------------------- 抽取與映射
_TS = {}; _PF = {}
def _grp_ts(pf, key, g):
    k = (key, g)
    if k not in _TS:
        t = pf.read_row_group(g, columns=["timestamp"])["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64)
        t = t[np.isfinite(t) & (t > LO) & (t < HI)]; _TS[k] = (float(t.min()), float(t.max())) if len(t) else (np.nan, np.nan)
    return _TS[k]


def locate(station, a, b):
    """回傳涵蓋 [a, b) 的 (檔, 列組) 清單。列組大致依時間排序：二分搜尋起點，再往後掃到最小時間戳 ≥ b。"""
    G = []
    for f in ST[station][0]:
        if f not in _PF: _PF[f] = pq.ParquetFile(D + f)
        G += [(f, _PF[f], g) for g in range(_PF[f].metadata.num_row_groups)]
    lo, hi = 0, len(G) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2; mn, _ = _grp_ts(G[m][1], G[m][0], G[m][2])
        if np.isnan(mn) or mn <= a: lo = m
        else: hi = m
    out = []; i = max(0, lo - 2)
    while i < len(G):
        mn, mx = _grp_ts(G[i][1], G[i][0], G[i][2])
        if not np.isnan(mn):
            if mn >= b and i > lo + 1: break
            if mx >= a and mn < b: out.append(G[i])
        i += 1
    return out


def extract(station, t0, dur, tag):
    """抽 [t0, t0+dur) 的上行授權 → 每 (時槽, RNTI) 的 NR TB（位元、碼率）。存 cache/<tag>.npz。"""
    path = OUT + f"cache/{tag}.npz"
    if os.path.exists(path): log("沿用", path); return dict(np.load(path, allow_pickle=True))
    C = ["timestamp", "sfn", "subframe", "rnti", "direction", "mcs_idx", "nof_prb", "tbs_sum"]
    a0, b0 = t0 - 3.0, t0 + dur * 1.02 + 10.0; gs = locate(station, a0, b0); st = {"station": station, "t0_utc": t0, "dur": dur, "row_groups": [(f, g) for f, _, g in gs]}
    cols = {c: [] for c in C}; nread = 0
    for f, pf, g in gs:
        t = pf.read_row_group(g, columns=C); ts = t["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64); nread += len(ts)
        dd = t["direction"].to_numpy(zero_copy_only=False).astype(np.float64)
        m = np.isfinite(ts) & (ts >= a0) & (ts < b0) & (dd == 0)
        for c in C: cols[c].append(t[c].to_numpy(zero_copy_only=False).astype(np.float64)[m])
        del t
    a = {c: np.concatenate(cols[c]) for c in C}; st["rows_read"] = nread; st["ul_rows_in_range"] = int(len(a["timestamp"]))
    ok = np.ones(len(a["timestamp"]), bool)
    for c in C: ok &= np.isfinite(a[c])
    st["ul_rows_null_dropped"] = int((~ok).sum()); a = {c: v[ok] for c, v in a.items()}
    # 本機六站的 sfn 欄都是「已展開的訊框計數」（遠大於 1023），sfn×10+subframe 即為單調的 TTI 計數（ms）。
    # 側錄失步時計數不前進（I-1815 在 900 s 內比時間戳慢約 6.6 s），所以時間一律以計數為準：窗＝計數上的 dur×1000 個 TTI，
    # 起點 T0＝窗起點時間戳前後 5 秒內「計數 − 經過毫秒」的中位數。時間戳只用來定位起點。
    ms = a["timestamp"] * 1000.0; tti = a["sfn"].astype(np.int64) * 10 + a["subframe"].astype(np.int64)
    st["sfn_is_unwrapped_counter"] = bool(a["sfn"].max() > 1023)
    if not st["sfn_is_unwrapped_counter"]: sys.exit(f"{tag}: sfn 在 0–1023 內，需改回 10.24 s 展開")
    e = ms - t0 * 1000; nearby = np.abs(e) < 5000; T0 = int(round(np.median(tti[nearby] - e[nearby])))
    lag = e - (tti - T0); st["ts_minus_counter_ms_p0_p50_p100"] = [float(lag.min()), float(np.median(lag)), float(lag.max())]
    o_ = np.argsort(ms, kind="stable"); dt = np.diff(tti[o_]); st["counter_back_jumps_gt1s"] = int((dt < -1000).sum()); st["counter_fwd_jumps_gt2s"] = int((dt > 2000).sum())
    tr = tti - T0      # 以窗起點為 0 的 TTI（ms）
    m = (tr >= -1000) & (tr < dur * 1000); a = {c: v[m] for c, v in a.items()}; tr = tr[m]
    rn = a["rnti"].astype(np.int64); mcs = a["mcs_idx"].astype(np.int64); prb = a["nof_prb"].astype(np.int64); tbs = a["tbs_sum"].astype(np.int64)
    key = (tr + 1000) * 70000 + rn; o = np.lexsort((-tbs, key)); ks = key[o]; first = np.r_[True, ks[1:] != ks[:-1]]; sel = np.sort(o[first])
    st["dup_rows_removed"] = int(len(key) - len(sel)); rn, mcs, prb, tbs, tr = rn[sel], mcs[sel], prb[sel], tbs[sel], tr[sel]
    # 適應性重傳補 TBS
    o = np.lexsort((tr, rn)); rs, ts_, ms_, tb_, pr_ = rn[o], tr[o], mcs[o], tbs[o], prb[o]
    isnew = (ms_ <= 28) & (tb_ > 0); idx = np.where(isnew, np.arange(len(o)), -1); last = np.maximum.accumulate(idx) if len(o) else idx
    isre = ms_ >= 29; j = np.where(last >= 0, last, 0)
    okre = isre & (last >= 0) & (rs[j] == rs) & (ts_ - ts_[j] <= 40)
    tb2 = np.where(isnew, tb_, 0); pr2 = pr_.copy(); tb2[okre] = tb_[j[okre]]; pr2[okre] = pr_[j[okre]]
    inw = ts_ >= 0
    st.update(grants_new=int((isnew & inw).sum()), retx_rows=int((isre & inw).sum()), retx_filled=int((okre & inw).sum()),
              retx_unmatched=int((isre & ~okre & inw).sum()), tbs0_rows_dropped=int(((ms_ <= 28) & (tb_ <= 0) & inw).sum()))
    st["lte_mcs_newtx_p50_p90"] = [float(np.percentile(ms_[isnew & inw], q)) for q in (50, 90)] if (isnew & inw).any() else None
    v = (tb2 > 0) & inw; rs, ts_, tb2, pr2 = rs[v], ts_[v], tb2[v], pr2[v]
    st["lte_ul_Mbps_new"] = float(tb_[isnew & inw].sum() / dur / 1e6); st["lte_ul_Mbps_with_retx"] = float(tb2.sum() / dur / 1e6)
    st["lte_ul_prb_use"] = float(pr2.sum() / (dur * 1000 * ST[station][1]))
    secs = np.unique(ts_ // 1000); st["seconds_without_ul_grant"] = int(dur - len(secs))
    se = tb2 / (np.maximum(pr2, 1) * 144.0); nm = np.abs(se[:, None] - SE1[None, :]).argmin(1); R = SE1[nm] / Q1[nm]
    slot = (ts_ * 2) // 5; k2 = slot * 70000 + rs; u, inv = np.unique(k2, return_inverse=True)
    A = np.bincount(inv, tb2).astype(np.int64); Rg = np.bincount(inv, R * tb2) / np.maximum(A, 1)
    res = dict(slot=(u // 70000).astype(np.int32), rnti=(u % 70000).astype(np.int32), A=A, R=Rg.astype(np.float32), stats=json.dumps(st))
    os.makedirs(OUT + "cache", exist_ok=True); wnew(path, npz=res); log("抽取", tag, json.dumps(st, ensure_ascii=False)[:400])
    return res


def per_slot(c, s0, k=1):
    """快取 c 的 [s0, s0+NSL) 時槽 → (每時槽碼塊數, 每時槽活躍 UE 數, 位元和, 碼塊和, BG2 碼塊數, 單塊 TB 數, TB 數, 碼塊大小樣本)"""
    m = (c["slot"] >= s0) & (c["slot"] < s0 + NSL); s = c["slot"][m] - s0; A = c["A"][m] * k
    if k != 1: A = np.minimum(A, UE_CAP_BITS)
    cb, bg2 = code_blocks_vec(A, c["R"][m])
    B = A + np.where(A > 3824, 24, 16); blk = (B + np.where(cb > 1, 24 * cb, 0)) / np.maximum(cb, 1)   # 每塊長度（含 CRC）
    agg = dict(bits=int(A.sum()), cbs=int(cb.sum()), bg2_cbs=int(cb[bg2].sum()), tb=int(len(A)), tb1=int((cb == 1).sum()))
    return np.bincount(s, cb, minlength=NSL).astype(np.int64), np.bincount(s, minlength=NSL).astype(np.int64), agg, (blk, cb)


def stats(cbm, uem, aggs, blks):
    tot = cbm.sum(1); capd = np.minimum(tot, CAP); sm = NEED[capd]
    sec = tot.reshape(DUR, SPS).sum(1); s10 = sec.reshape(-1, 10).mean(1); s60 = sec.reshape(-1, 60).mean(1)
    ue = uem.ravel(); uea = ue[ue > 0]
    bits = sum(a["bits"] for a in aggs); cbs = sum(a["cbs"] for a in aggs)
    bl = np.concatenate([b[0] for b in blks]) if blks else np.zeros(0); w = np.concatenate([b[1] for b in blks]) if blks else np.zeros(0)
    o = np.argsort(bl); cw = np.cumsum(w[o]); q = lambda p: float(bl[o][np.searchsorted(cw, p * cw[-1])]) if len(bl) else None
    r = lambda x: round(float(x), 4)
    return {"cells": int(cbm.shape[1]),
            "slot_cb_p50_p99_p999_max": [r(np.percentile(tot, 50)), r(np.percentile(tot, 99)), r(np.percentile(tot, 99.9)), int(tot.max())],
            "slot_cb_mean": r(tot.mean()), "zero_slot_frac": r((tot == 0).mean()), "slot_over_cap_frac": r((tot > CAP).mean()),
            "frac_need_ge24_ge32_ge48": [r((sm >= 24).mean()), r((sm >= 32).mean()), r((sm >= 48).mean())], "mean_SM": r(sm.mean()),
            "sec_cb_mean_p5_p50_p95_max": [r(sec.mean()), r(np.percentile(sec, 5)), r(np.percentile(sec, 50)), r(np.percentile(sec, 95)), int(sec.max())],
            "10s_cov_p95/p5_max/min": [r(s10.std() / s10.mean()), r(np.percentile(s10, 95) / max(np.percentile(s10, 5), 1e-9)), r(s10.max() / max(s10.min(), 1e-9))],
            "60s_cov_max/min_maxstep/mean": [r(s60.std() / s60.mean()), r(s60.max() / max(s60.min(), 1e-9)), r(np.abs(np.diff(s60)).max() / s60.mean())],
            "ue_per_cell_slot_p50_p90_max_mean": [r(np.percentile(ue, 50)), r(np.percentile(ue, 90)), int(ue.max()), r(ue.mean())],
            "ue_per_cell_active_slot_p50_p90": [r(np.percentile(uea, 50)), r(np.percentile(uea, 90))] if len(uea) else None,
            "cell_slot_zero_ue_frac": r((ue == 0).mean()),
            "bits_per_cb_mean": r(bits / max(cbs, 1)), "cb_len_incl_crc_p10_p50_p90_blockweighted": [q(.1), q(.5), q(.9)],
            "bg2_cb_frac": r(sum(a["bg2_cbs"] for a in aggs) / max(cbs, 1)), "single_cb_tb_frac": r(sum(a["tb1"] for a in aggs) / max(sum(a["tb"] for a in aggs), 1)),
            "nr_ul_Mbps_equiv": r(bits / DUR / 1e6)}


def compose(srcs, k=1):
    """srcs＝[(快取, 起始時槽)]，一個 cell 一個"""
    cbs, ues, aggs, blks = [], [], [], []
    for c, s0 in srcs:
        x, u, a, b = per_slot(c, s0, k); cbs.append(x); ues.append(u); aggs.append(a); blks.append(b)
    return np.stack(cbs, 1), np.stack(ues, 1), aggs, blks


def write_scn(name, cbm, uem):
    tot = cbm.sum(1); capd = np.minimum(tot, CAP); j = np.flatnonzero(capd > 0)
    wnew(OUT + f"sched_{name}.txt", "".join(f"{2500 * i} {c} {NEED[c]}\n" for i, c in zip(j, capd[j])))
    wnew(OUT + f"ue_{name}.npz", npz=dict(time_us=(np.arange(NSL) * 2500).astype(np.int64), ue=uem.astype(np.uint16), cb=cbm.astype(np.uint16)))


def scenarios(W):
    """回傳 {名稱: [(快取, 起始時槽)…]}；名稱＝<split>_<kind>_<bvSync|bvShift|wv>_c<c>"""
    S = {}; bv = W["beaver_station"]
    for split in ("tune", "eval"):
        for kind in ("busy", "median"):
            w = W["windows"][f"bv_{split}_{kind}"]
            if w:
                c = extract(bv, w["t0_utc"] - SPAN_PRE, DUR + SPAN_PRE + SPAN_POST, f"bv_{split}_{kind}_{bv}")
                for n in CS_BV:
                    S[f"{split}_{kind}_bvSync_c{n}"] = [(c, SPAN_PRE * SPS)] * n
                    if n > 1: S[f"{split}_{kind}_bvShift_c{n}"] = [(c, (SPAN_PRE + d) * SPS) for d in OFFS[:n]]
            ws = [(s, x) for s, x in W["windows"][f"wv_{split}_{kind}"].items() if x]
            cs = [(extract(s, x["t0_utc"], DUR, f"wv_{split}_{kind}_{s}"), 0) for s, x in ws]
            for n in CS_WV:
                if n <= len(cs): S[f"{split}_{kind}_wv_c{n}"] = cs[:n]
    return S


def shiftle_ref():
    a = np.loadtxt(SHIFTLE, dtype=np.int64); t, c, sm = a[:, 0], a[:, 1], a[:, 2]; n = int(t[-1] // 500) + 1
    g = np.zeros(n, np.int64); g[t // 500] = c; sec = np.bincount(t // 1_000_000, c)
    return {"rows": int(len(a)), "rows_per_s": round(len(a) / 900, 1), "listed_slot_cb_p50_p99_p999_max": [float(np.percentile(c, q)) for q in (50, 99, 99.9)] + [int(c.max())],
            "grid0.5ms_cb_p50_p99_p999": [float(np.percentile(g, q)) for q in (50, 99, 99.9)],
            "listed_frac_need_ge24_ge32_ge48": [round(float((sm >= s).mean()), 4) for s in (24, 32, 48)],
            "slots_per_s_need_ge32": round(float((sm >= 32).sum() / 900), 1), "sec_cb_mean_p50_p95": [round(float(sec.mean()), 1), float(np.percentile(sec, 50)), float(np.percentile(sec, 95))]}


def build():
    W = json.load(open(OUT + "windows.json")); S = scenarios(W); R = {"thresholds_cb_for_SM": TH, "shiftLE": shiftle_ref(), "tv28_per_cell_slot": 152, "scenarios": {}, "extract": {}}
    for f in sorted(os.listdir(OUT + "cache")): R["extract"][f[:-4]] = json.loads(str(np.load(OUT + "cache/" + f, allow_pickle=True)["stats"]))
    for name, srcs in S.items():
        cbm, uem, aggs, blks = compose(srcs); write_scn(name, cbm, uem); R["scenarios"][name] = stats(cbm, uem, aggs, blks)
        log(name, R["scenarios"][name]["slot_cb_p50_p99_p999_max"], R["scenarios"][name]["frac_need_ge24_ge32_ge48"])
    wnew(OUT + "stats.json", json.dumps(R, ensure_ascii=False, indent=1))


def sens():
    """敏感度（不寫排程檔）：每 UE-時槽位元 ×k（CloudRIC ×4／×8），每 UE-時槽上限 UE_CAP_BITS"""
    W = json.load(open(OUT + "windows.json")); S = scenarios(W); R = {"note": "敏感度：每 UE-時槽位元 ×k，非主輸出", "k": {}}
    pick = [n for n in S if n.startswith("eval_") and (n.endswith("_c1") or n.endswith("_c4") or n.endswith("_c8") or n.endswith("_c16") or n.endswith("wv_c6"))]
    for k in (4, 8):
        R["k"][k] = {}
        for name in pick:
            cbm, uem, aggs, blks = compose(S[name], k); s = stats(cbm, uem, aggs, blks)
            R["k"][k][name] = {x: s[x] for x in ("slot_cb_p50_p99_p999_max", "slot_cb_mean", "frac_need_ge24_ge32_ge48", "slot_over_cap_frac", "sec_cb_mean_p5_p50_p95_max", "bits_per_cb_mean")}
            log("k", k, name, s["slot_cb_p50_p99_p999_max"], s["frac_need_ge24_ge32_ge48"])
    wnew(OUT + "sens_bitk.json", json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    _selftest(); cmd = sys.argv[1] if len(sys.argv) > 1 else "all"; log("開始", cmd, "SM 門檻（碼塊數）", TH)
    if cmd in ("select", "all"): select()
    if cmd in ("build", "all"): build()
    if cmd in ("sens", "all"): sens()
    log("結束", cmd)
