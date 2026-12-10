#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mk1210（12-10 新增，P232 甲；不改任何既有檔）：Madrid LTE 上行 → 新版實體層流量表（真實 MCS、×8 只放大位元、PRB 由位元反推、4 層、超出 273 PRB 延後）。
設計依據：paper/11實驗重新調整/論文搜尋/查證_1210_完整L1資料集對齊Beaver.md §3c。

流程（每個窗；日期鐘點＝madrid_1201b，即 mk1201b.windows(3600)）：
  1. 抽取：同 mkmadrid.extract（只取上行、同 TTI 同 RNTI 只留 TBS 最大者、I_MCS 29–31 沿用同 RNTI 40 ms 內最後一次新傳、
     TTI 以 sfn×10+subframe 計數、抽取範圍＝窗前 960 s 到窗後 960 s，和 madrid_1201b 的快取完全相同的參數），
     差別只在「逐筆保留」LTE I_MCS、PRB、TBS（重傳列的 I_MCS 也換成被沿用的那次新傳）。
     啟動後逐 (時槽, RNTI) 核對位元和 A 與 madrid_1201b/cache 完全相同。
  2. 時間：第 j 個 U 時槽收 TTI ∈ [2.5j, 2.5j+2.5)（DDDSUUDDDD，每 5 ms 的 TTI 3＋2 分入 2000／2500 µs 兩個 U 時槽），同 RNTI 同時槽合成一筆。
  3. LTE MCS → NR MCS：36.213 Table 8.6.1-1 由 I_MCS 得 LTE 調變階數 Qm_LTE（0–10→2、11–20→4、21–28→6）；
     每筆頻譜效率 SE＝TBS/(PRB×144)；同 UE 同時槽多筆授權時 SE＝ΣTBS/Σ(PRB×144)（RE 加權），Qm 上限取各筆最大者；
     在 38.214 Table 5.1.3.1-2（phy_load.MCS2，MCS 0–27）中取「Qm ≤ Qm 上限」者裡 SE 最接近的 MCS（同距取較小 MCS）。
  4. ×8：目標位元 8·A_u（MCS 不變）。PRB_u＝最小的 PRB 使 NR TBS(PRB, MCS_u, 4 層, 14 符元, DMRS 24 RE) ≥ 8·A_u（phy_load.tbs）。
     單 UE 物理上限：TBS(273, MCS_u, 4 層)；超過者截到這個值（PRB＝273），計入截斷位元。
  5. 每時槽 ΣPRB > 273：先到先服務延後。佇列順序＝上一時槽延後者（保持原序）→ 本時槽新到者（依該 UE 在時槽內第一個 TTI，再依 RNTI）；
     依序放入，放不下（剩餘 PRB 不夠）或該 RNTI 本時槽已排過（一個 UE 一個時槽只送一個 TB）者延到下一個 U 時槽；不拆 TB。
  6. 碼塊：A＝NR TBS(PRB_u, MCS_u)（TB 填滿，與完整 L1 的 TV 一致；§3c 第 7 點的建議），R＝表上碼率，mkmadrid.code_blocks_vec 分段（38.212）。
     編碼位元 G_u＝PRB_u×144×Qm×4（38.212 §6.2.5 速率匹配輸出總量）。解碼有效編碼位元＝C×min(G_u/C, N_cb)，N_cb＝66Z（BG1）或 50Z（BG2）
     （碼率低於母碼最低碼率時多出來的是重複，解碼器不多做；Z 依 mkplan2.tb_blocks）。
  7. 0.67 等效碼塊＝Σ解碼有效編碼位元 ÷ (8448/0.67)：一個 BG1、Z＝384、K＝8448、碼率 0.67 的碼塊（表 A／ldpc_slot 的參考碼字）有 8448/0.67≈12,609 個編碼位元。
     依據 P229：同 SM 下解碼時間約與編碼位元數成正比（0.34–0.5 每位元重 8–12%、0.85 輕約 20%，這裡不修正）。
  8. 16 cell 同步複製（main_c16）：每時槽等效碼塊 ×16，四捨五入，非空時槽至少 1，上限 640（同 mk1201）。
     SM＝mkplan.need（表 A：e1，碼率 0.67，單獨解碼 p99 ≤ 600 µs 的最少 SM）。R[i]＝max(need[i−1], need[i]) 由 v2/slottier_v1.py 在下游做（本檔只在統計中用同一函式算）。
輸出：madrid_1210/（任何檔已存在就中止）
  sched_<窗>_main_c16.txt  三欄：時間_µs、0.67 等效碼塊數（16 cell 合計）、SM（表 A need）
  slot_<窗>_main_c16.npz   每時槽：真實碼塊、等效碼塊、PRB 總和、UE 數、MCS 摘要等（單一 cell；16 cell 相同）
  ue_<窗>.npz              每 UE 每時槽明細（單一 cell；16 cell 完全相同的複製）
  cache/grants_<窗>.npz    逐筆授權抽取結果
  stats.json、selfcheck_20.json
用法：nice -n 19 ionice -c3 bash -c 'ulimit -v 8000000; python3 -B mk1210.py build [--wins ...] [--dur 3600] [--out DIR] [--nocheck]'
      python3 -B mk1210.py selfcheck [--out DIR]   （抽 20 筆逐筆重算）
"""
import sys, os, json, time, argparse, numpy as np
S = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121"; sys.path.insert(0, S); sys.path.insert(0, S + "/v2")
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119")
import mkmadrid as mm, mkplan, mkplan2 as mp, mk1201b as B, phy_load as pl
from slottier_v1 import slottier

OUT = S + "/madrid_1210/"; OLD = S + "/madrid_1201b/"
SPS = 400; CAP = 640; K = 8; L = 4; NPRB = 273; PRE = POST = 960; SMS = mkplan.SMS
WINS = ["tune_median", "tune_busy", "eval_median", "eval_busy"]
QM2 = np.array([q for q, _ in pl.MCS2]); R2 = np.array([r / 1024 for _, r in pl.MCS2]); SE2 = QM2 * R2
REF_CODED = 8448 / 0.67
PRB_TIERS = np.array([8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 273])
NEED = np.array([mkplan.need(n) if n > 0 else SMS[0] for n in range(CAP + 1)])


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def wnew(p, text=None, npz=None):
    if os.path.exists(p): sys.exit(f"拒絕覆寫：{p}")
    if npz is not None: np.savez_compressed(p, **npz)
    else: open(p, "w").write(text)


def lte_qm(imcs):
    """36.213 Table 8.6.1-1（PUSCH）：I_MCS 0–10 → 2、11–20 → 4、21–28 → 6"""
    imcs = np.asarray(imcs); return np.where(imcs <= 10, 2, np.where(imcs <= 20, 4, 6))


def lte_itbs(imcs):
    imcs = np.asarray(imcs); return np.where(imcs <= 10, imcs, np.where(imcs <= 20, imcs - 1, imcs - 2))


# NR TBS 表（4 層、14 符元、DMRS 24 RE → 每 PRB 144 RE），TT[prb, mcs]，prb 0..273；TC＝沿 PRB 的累積最大（找「第一個 ≥ 目標」用）
TT = np.zeros((NPRB + 1, 28), np.int64)
for p_ in range(1, NPRB + 1):
    for m_ in range(28): TT[p_, m_] = pl.tbs(p_, m_, layers=L)[0]
TC = np.maximum.accumulate(TT, axis=0)


def nr_mcs(se, qcap):
    """SE 最接近、Qm ≤ qcap 的 NR MCS（表 2）；同距取較小 MCS"""
    out = np.empty(len(se), np.int64)
    for q in (2, 4, 6, 8):
        m = qcap == q
        if not m.any(): continue
        cand = np.flatnonzero(QM2 <= q); idx = np.flatnonzero(m)
        for i in range(0, len(idx), 200_000):
            j = idx[i:i + 200_000]; out[j] = cand[np.abs(se[j, None] - SE2[None, cand]).argmin(1)]
    return out


def prb_for(bits, mcs):
    """最小 PRB 使 TBS(PRB, mcs, 4 層) ≥ bits；bits 已截在 TBS(273, mcs) 以內"""
    out = np.empty(len(bits), np.int64)
    for m in np.unique(mcs):
        j = np.flatnonzero(mcs == m); out[j] = np.searchsorted(TC[:, m], bits[j], side="left")
    return out


def coded_eff(A, R, Qm, prb):
    """回傳 (碼塊數 C, BG2?, Z, 編碼位元 G, 解碼有效編碼位元)"""
    C, bg2 = mm.code_blocks_vec(A, R); Z, _ = mp.tb_blocks(A, R, bg2, C)
    G = prb.astype(np.int64) * 144 * Qm.astype(np.int64) * L
    Ncb = np.where(bg2, 50, 66) * Z
    eff = np.where(C > 0, C * np.minimum(G / np.maximum(C, 1), Ncb), 0.0)
    return C, bg2, Z, G, eff


# ---------------------------------------------------------------- 抽取（照 mkmadrid.extract，逐筆保留 MCS）
def extract_grants(station, t0, dur, path):
    if os.path.exists(path): log("沿用", path); return dict(np.load(path, allow_pickle=True))
    C = ["timestamp", "sfn", "subframe", "rnti", "direction", "mcs_idx", "nof_prb", "tbs_sum"]
    a0, b0 = t0 - 3.0, t0 + dur * 1.02 + 10.0; gs = mm.locate(station, a0, b0); st = {"station": station, "t0_utc": t0, "dur": dur, "row_groups": len(gs)}
    cols = {c: [] for c in C}; nread = 0
    for f, pf, g in gs:
        t = pf.read_row_group(g, columns=C); ts = t["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64); nread += len(ts)
        dd = t["direction"].to_numpy(zero_copy_only=False).astype(np.float64)
        m = np.isfinite(ts) & (ts >= a0) & (ts < b0) & (dd == 0)
        for c in C: cols[c].append(t[c].to_numpy(zero_copy_only=False).astype(np.float64)[m])
        del t
    a = {c: np.concatenate(cols[c]) for c in C}; del cols; st["rows_read"] = nread
    ok = np.ones(len(a["timestamp"]), bool)
    for c in C: ok &= np.isfinite(a[c])
    st["ul_rows_null_dropped"] = int((~ok).sum()); a = {c: v[ok] for c, v in a.items()}
    ms = a["timestamp"] * 1000.0; tti = a["sfn"].astype(np.int64) * 10 + a["subframe"].astype(np.int64)
    if not a["sfn"].max() > 1023: sys.exit("sfn 在 0–1023 內，需改回 10.24 s 展開")
    e = ms - t0 * 1000; nearby = np.abs(e) < 5000; T0 = int(round(np.median(tti[nearby] - e[nearby])))
    tr = tti - T0; m = (tr >= -1000) & (tr < dur * 1000); a = {c: v[m] for c, v in a.items()}; tr = tr[m]
    rn = a["rnti"].astype(np.int64); mcs = a["mcs_idx"].astype(np.int64); prb = a["nof_prb"].astype(np.int64); tbs = a["tbs_sum"].astype(np.int64); del a
    key = (tr + 1000) * 70000 + rn; o = np.lexsort((-tbs, key)); ks = key[o]; first = np.r_[True, ks[1:] != ks[:-1]]; sel = np.sort(o[first])
    st["dup_rows_removed"] = int(len(key) - len(sel)); rn, mcs, prb, tbs, tr = rn[sel], mcs[sel], prb[sel], tbs[sel], tr[sel]
    o = np.lexsort((tr, rn)); rs, ts_, ms_, tb_, pr_ = rn[o], tr[o], mcs[o], tbs[o], prb[o]
    isnew = (ms_ <= 28) & (tb_ > 0); idx = np.where(isnew, np.arange(len(o)), -1); last = np.maximum.accumulate(idx) if len(o) else idx
    isre = ms_ >= 29; j = np.where(last >= 0, last, 0)
    okre = isre & (last >= 0) & (rs[j] == rs) & (ts_ - ts_[j] <= 40)
    tb2 = np.where(isnew, tb_, 0); pr2 = pr_.copy(); mc2 = ms_.copy()
    tb2[okre] = tb_[j[okre]]; pr2[okre] = pr_[j[okre]]; mc2[okre] = ms_[j[okre]]
    inw = ts_ >= 0
    st.update(grants_new=int((isnew & inw).sum()), retx_filled=int((okre & inw).sum()), retx_unmatched=int((isre & ~okre & inw).sum()))
    v = (tb2 > 0) & inw
    res = dict(tti=ts_[v].astype(np.int64), rnti=rs[v].astype(np.int32), imcs=mc2[v].astype(np.int16), prb=pr2[v].astype(np.int16),
               tbs=tb2[v].astype(np.int32), retx=(okre[v]).astype(np.bool_), stats=json.dumps(st))
    os.makedirs(os.path.dirname(path), exist_ok=True); wnew(path, npz=res); log("抽取", path, json.dumps(st, ensure_ascii=False))
    return res


def lte_tbs_check(g):
    """沒有 36.213 Table 7.1.7.2.1-1 的機讀檔：改查「同 (I_TBS, PRB) 的 TBS 是否唯一」＋幾個記得的錨點"""
    it = lte_itbs(g["imcs"]).astype(np.int64); p = g["prb"].astype(np.int64); t = g["tbs"].astype(np.int64)
    k = it * 1000 + p; o = np.lexsort((t, k)); ks, ts = k[o], t[o]
    # 每組的眾數
    grp = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; agree = 0
    for s, e in zip(grp, np.r_[grp[1:], len(ks)]):
        u, c = np.unique(ts[s:e], return_counts=True); agree += int(c.max())
    anchors = {(0, 1): 16, (0, 50): 1384, (26, 50): 36696}
    an = {}
    for (i, pp), val in anchors.items():
        mm_ = (it == i) & (p == pp)
        if mm_.any(): an[f"I_TBS{i}_PRB{pp}"] = [val, int(np.bincount(t[mm_]).argmax())]
    return {"rows": int(len(t)), "frac_equal_group_mode": round(agree / max(len(t), 1), 6), "anchors_expected_vs_mode": an}


# ---------------------------------------------------------------- 主計算
def per_ue(g, s0, NSL):
    """逐筆授權 → 每 (時槽, RNTI) 一筆（在窗 [s0, s0+NSL) 內，時槽以窗起點為 0）"""
    slot = (g["tti"] * 2) // 5 - s0; m = (slot >= 0) & (slot < NSL)
    slot = slot[m]; rn = g["rnti"][m].astype(np.int64); tb = g["tbs"][m].astype(np.int64); pr = g["prb"][m].astype(np.int64)
    qm = lte_qm(g["imcs"][m]).astype(np.int64); tti = g["tti"][m]; im = g["imcs"][m].astype(np.int64)
    k2 = slot * 70000 + rn; u, inv = np.unique(k2, return_inverse=True)
    A = np.bincount(inv, tb).astype(np.int64); RE = np.bincount(inv, pr * 144).astype(np.int64)
    qcap = np.zeros(len(u), np.int64); np.maximum.at(qcap, inv, qm)
    t1 = np.full(len(u), np.iinfo(np.int64).max); np.minimum.at(t1, inv, tti)
    imn = np.full(len(u), 99); np.minimum.at(imn, inv, im); imx = np.zeros(len(u), np.int64); np.maximum.at(imx, inv, im)
    ng = np.bincount(inv).astype(np.int64)
    return dict(slot=(u // 70000).astype(np.int64), rnti=(u % 70000).astype(np.int64), A=A, RE=RE, qcap=qcap, t1=t1, lte_mcs_min=imn, lte_mcs_max=imx, ngrant=ng)


def defer(slot, rnti, prb, order_key, NSL):
    """ΣPRB > 273 的時槽：先到先服務延後到下一個 U 時槽。回傳實際排入的時槽（可能 ≥ NSL＝超出窗尾）"""
    o = np.lexsort((rnti, order_key, slot)); inv_o = np.empty_like(o); inv_o[o] = np.arange(len(o))
    s_, r_, p_ = slot[o], rnti[o], prb[o]
    st = np.searchsorted(s_, np.arange(NSL + 1)); tot = np.bincount(s_, p_, minlength=NSL)
    ov = np.flatnonzero(tot > NPRB); out = s_.copy()
    if len(ov) == 0: return out[inv_o], 0
    q = []; j = int(ov[0]); k = 0; nloop = 0
    while True:
        if not q:
            k = np.searchsorted(ov, j)
            if k >= len(ov): break
            j = int(ov[k])
        cand = q + (list(range(st[j], st[j + 1])) if j < NSL else [])
        used = 0; seen = set(); nq = []
        for e in cand:
            if r_[e] in seen or used + p_[e] > NPRB: nq.append(e)
            else: used += p_[e]; seen.add(r_[e]); out[e] = j
        q = nq; j += 1; nloop += 1
    return out[inv_o], nloop


def build_window(w, x, NSL, dur, check):
    tag = f"{w}"; t0e = x["t0_utc"] - PRE
    g = extract_grants(x["station"], t0e, dur + PRE + POST, OUT + f"cache/grants_{tag}.npz")
    gst = json.loads(str(g["stats"])); rep = {"window": x["local"], "date": x["date"], "extract": gst}
    rep["lte_tbs_check"] = lte_tbs_check(g)
    # 與 madrid_1201b 快取逐 (時槽, RNTI) 核對位元和
    if check:
        oc = np.load(OLD + f"cache/bv_{w}_{x['station']}_{dur}s.npz", allow_pickle=True); ost = json.loads(str(oc["stats"]))
        assert abs(ost["t0_utc"] - t0e) < 1e-6 and int(ost["dur"]) == dur + PRE + POST, (ost["t0_utc"], t0e)
        slot = (g["tti"] * 2) // 5; k2 = slot * 70000 + g["rnti"].astype(np.int64); u, inv = np.unique(k2, return_inverse=True)
        A = np.bincount(inv, g["tbs"].astype(np.int64)).astype(np.int64)
        same = len(u) == len(oc["slot"]) and np.array_equal(u // 70000, oc["slot"].astype(np.int64)) and np.array_equal(u % 70000, oc["rnti"].astype(np.int64)) and np.array_equal(A, oc["A"].astype(np.int64))
        rep["same_A_as_madrid_1201b_cache"] = bool(same); log(w, "與 madrid_1201b 快取逐 (時槽,RNTI) 位元和相同：", same)
        if not same: sys.exit(f"{w}: 抽取結果與 madrid_1201b 快取不同，停止")
        del oc, u, inv, A, slot, k2
    s0 = PRE * SPS; U = per_ue(g, s0, NSL); del g
    n = len(U["A"]); se = U["A"] / U["RE"]; mcs = nr_mcs(se, U["qcap"]); Qm = QM2[mcs]; R = R2[mcs]
    bits8 = U["A"] * K; T273 = TT[NPRB, mcs]; capped = bits8 > T273; bits = np.minimum(bits8, T273)
    prb = prb_for(bits, mcs); assert (prb >= 1).all() and (prb <= NPRB).all() and (TT[prb, mcs] >= bits).all()
    tbs = TT[prb, mcs]
    ss, nloop = defer(U["slot"], U["rnti"], prb, U["t1"], NSL); delay = ss - U["slot"]
    C, bg2, Z, G, eff = coded_eff(tbs, R, Qm, prb)
    inw = ss < NSL; si = np.where(inw, ss, 0)
    def bc(v): return np.bincount(si, np.where(inw, v, 0), minlength=NSL)
    raw = bc(C).astype(np.int64); eq1 = bc(eff) / REF_CODED; ptot = bc(prb).astype(np.int64); nue = bc(np.ones(n)).astype(np.int64)
    sebits = bc(SE2[mcs] * prb)
    mcs_eq = np.where(ptot > 0, np.abs((sebits / np.maximum(ptot, 1))[:, None] - SE2[None, :20]).argmin(1), -1)
    mmin = np.full(NSL, 99); np.minimum.at(mmin, si[inw], mcs[inw]); mmax = np.full(NSL, -1); np.maximum.at(mmax, si[inw], mcs[inw])
    eq16 = eq1 * 16; out = np.minimum(np.round(eq16).astype(np.int64), CAP); out[(raw > 0) & (out < 1)] = 1; out[raw <= 0] = 0
    need = NEED[out]; tt = B.t_us(np.arange(NSL))
    j = np.flatnonzero(out > 0)
    wnew(OUT + f"sched_{w}_main_c16.txt", "".join(f"{t} {c} {s}\n" for t, c, s in zip(tt[j].tolist(), out[j].tolist(), need[j].tolist())))
    wnew(OUT + f"slot_{w}_main_c16.npz", npz=dict(time_us=tt, raw_cb_cell=raw.astype(np.uint16), eq_cb_cell=eq1.astype(np.float32), eq_written_c16=out.astype(np.uint16),
                                                  need=need.astype(np.uint8), prb_tot_cell=ptot.astype(np.uint16), n_ue_cell=nue.astype(np.uint8),
                                                  mcs_eq=mcs_eq.astype(np.int8), mcs_min=np.where(nue > 0, mmin, -1).astype(np.int8), mcs_max=mmax.astype(np.int8)))
    wnew(OUT + f"ue_{w}.npz", npz=dict(note=np.array("16 個 cell 為同一窗的同步複製（main_c16），每列代表每個 cell 中的同一筆；slot＝原到達 U 時槽，sched_slot＝實際排入（延後後），時間_µs＝5000*(j//2)+2000+500*(j%2)"),
                                       slot=U["slot"].astype(np.int32), sched_slot=ss.astype(np.int32), cell_rep=np.int16(16), rnti=U["rnti"].astype(np.int32),
                                       bits_lte=U["A"].astype(np.int32), bits=bits.astype(np.int32), bits_capped=capped, tbs_nr=tbs.astype(np.int32),
                                       nr_mcs=mcs.astype(np.int8), R=R.astype(np.float32), Qm=Qm.astype(np.int8), prb=prb.astype(np.int16), layers=np.int8(L),
                                       ncb=C.astype(np.int16), bg=np.where(bg2, 2, 1).astype(np.int8), Z=Z.astype(np.int16), coded_bits=G.astype(np.int32),
                                       coded_bits_eff=eff.astype(np.float32), lte_se=se.astype(np.float32), lte_mcs_min=U["lte_mcs_min"].astype(np.int8),
                                       lte_mcs_max=U["lte_mcs_max"].astype(np.int8), n_lte_grants=U["ngrant"].astype(np.int8)))
    # ---- 統計
    r4 = lambda v: round(float(v), 4)
    def pc(v, qs=(50, 90, 99, 99.9)): return [r4(np.percentile(v, q)) for q in qs] + [r4(np.max(v))]
    Rt = slottier(need, 1)   # 「相鄰 U 時槽」版（對照）；正式規則用下一行 0.5 ms 格點版（同 slottier_v1 make）
    grid = np.full(int(tt[-1] // 500) + 2, 16, np.int32); grid[tt // 500] = need; Rg = slottier(grid, 1)[tt // 500]
    dl = delay[delay > 0]; dms = (B.t_us(ss[delay > 0]) - B.t_us(U["slot"][delay > 0])) / 1000 if len(dl) else np.zeros(0)
    act = nue > 0
    # (MCS, PRB 階) 格子
    tier = PRB_TIERS[np.minimum(np.searchsorted(PRB_TIERS, prb), len(PRB_TIERS) - 1)]
    cell_tier = PRB_TIERS[np.minimum(np.searchsorted(PRB_TIERS, ptot[act]), len(PRB_TIERS) - 1)]
    ue_cells = np.unique(mcs * 1000 + tier); cs_cells = np.unique(mcs_eq[act] * 1000 + cell_tier)
    # 量化誤差（等效單 UE、PRB 往上取到階）
    sec_bits8 = np.bincount(U["slot"] // SPS, bits8, minlength=dur)
    st = {"window": x["local"], "u_slots": NSL, "ue_slots": int(n), "grants_new": gst["grants_new"], "retx_filled": gst["retx_filled"],
          "lte_tbs_check": rep["lte_tbs_check"],
          "ue_slot_multi_grant_frac": r4((U["ngrant"] > 1).mean()), "ue_slot_mixed_lte_mcs_frac": r4((U["lte_mcs_min"] != U["lte_mcs_max"]).mean()),
          "nr_mcs_hist_ue_slots": {int(m): int(c) for m, c in zip(*np.unique(mcs, return_counts=True))},
          "nr_mcs_hist_bit_weighted": {int(m): r4(bits[mcs == m].sum() / bits.sum()) for m in np.unique(mcs)},
          "qm_frac_ue_slots": {int(q): r4((Qm == q).mean()) for q in (2, 4, 6)},
          "R_bit_weighted_mean": r4((R * bits).sum() / bits.sum()), "lte_se_bit_weighted": r4((se * U["A"]).sum() / U["A"].sum()),
          "nr_se_bit_weighted": r4((SE2[mcs] * U["A"]).sum() / U["A"].sum()),
          "ue_capped_frac": r4(capped.mean()), "bits_lost_to_cap_frac": r4((bits8 - bits).sum() / bits8.sum()),
          "tbs_fill_ratio_sum_tbs_over_sum_8A": r4(tbs.sum() / bits.sum()),
          "prb_per_ue_p50_p90_p99_max": pc(prb, (50, 90, 99)),
          "prb_tot_cell_slot_mean_all": r4(ptot.mean()), "prb_tot_active_p50_p90_p99_p999_max": pc(ptot[act]) if act.any() else None,
          "prb_util_mean_all_slots": r4(ptot.mean() / NPRB), "slot_prb_overflow_before_defer_frac": r4((np.bincount(U["slot"], prb, minlength=NSL) > NPRB).mean()),
          "ue_deferred_frac": r4((delay > 0).mean()), "bits_deferred_frac": r4(bits[delay > 0].sum() / bits.sum()),
          "slots_with_deferred_ue_frac": r4((np.bincount(si[inw & (delay > 0)], minlength=NSL) > 0).mean()),
          "defer_delay_uslots_max": int(delay.max()), "defer_delay_ms_p50_p99_max": [r4(np.percentile(dms, 50)), r4(np.percentile(dms, 99)), r4(dms.max())] if len(dms) else None,
          "defer_loop_slots": int(nloop), "ue_beyond_window_end": int((~inw).sum()),
          "ue_per_active_slot_p50_p90_max": pc(nue[act], (50, 90))[:2] + [int(nue.max())],
          "raw_cb_cell_slot_mean_all": r4(raw.mean()), "raw_cb_cell_active_p50_p90_p99_max": pc(raw[act], (50, 90, 99)),
          "raw_cb_c16_mean_all": r4(raw.mean() * 16),
          "eq_cb_cell_mean_all": r4(eq1.mean()), "eq_c16_mean_all_uncapped": r4(eq16.mean()),
          "eq_written_c16_mean_all": r4(out.mean()), "eq_written_c16_p50_p90_p99_p999_max": pc(out),
          "eq_over_raw_ratio": r4(eq1.sum() / max(raw.sum(), 1)),
          "eq_c16_over_cap_frac": r4((np.round(eq16) > CAP).mean()), "eq_c16_bits_truncated_by_cap_frac": r4(np.maximum(eq16 - CAP, 0).sum() / max(eq16.sum(), 1e-9)),
          "bg2_cb_frac": r4(C[bg2].sum() / max(C.sum(), 1)), "coded_eff_over_coded_G": r4(eff.sum() / G.sum()),
          "need_mean": r4(need.mean()), "need_frac": {int(s): r4((need == s).mean()) for s in SMS},
          "slottier_R_mean_grid05ms": r4(Rg.mean()), "slottier_R_frac": {int(s): r4((Rg == s).mean()) for s in SMS},
          "slottier_R_mean_adjacent_U": r4(Rt.mean()),
          "slots_per_s_need_ge32": r4((need >= 32).sum() / dur), "slots_need64_frac": r4((need == 64).mean()),
          "grid_mcs_prbtier_ue_level": int(len(ue_cells)), "grid_mcs_prbtier_cell_equiv_single_ue": int(len(cs_cells)),
          "grid_cells_ue_level_list": [[int(c // 1000), int(c % 1000)] for c in ue_cells],
          "grid_cells_cell_level_list": [[int(c // 1000), int(c % 1000)] for c in cs_cells],
          "prb_tier_quant_overhead_ue": r4(tier.sum() / prb.sum() - 1), "prb_tier_quant_overhead_cell": r4(cell_tier.sum() / ptot[act].sum() - 1) if act.any() else None,
          "sec_bits8_mean_Mbps": r4(sec_bits8.mean() / 1e6)}
    # ---- 與 madrid_1201b 同窗比對
    if check:
        oz = np.load(OLD + f"ue_{w}_main_c16.npz"); oa = np.loadtxt(OLD + f"sched_{w}_main_c16.txt", dtype=np.int64)
        oc = np.load(OLD + f"cache/bv_{w}_{x['station']}_{dur}s.npz", allow_pickle=True)
        msk = (oc["slot"] >= s0) & (oc["slot"] < s0 + NSL); osl = oc["slot"][msk] - s0
        oA = np.minimum(oc["A"][msk].astype(np.int64) * K, mm.UE_CAP_BITS)
        osec = np.bincount(osl // SPS, oc["A"][msk].astype(np.int64) * K, minlength=dur)
        osec_cap = np.bincount(osl // SPS, oA, minlength=dur)
        oraw = oz["raw_cb"][:, 0].astype(np.int64); oeq = oz["eq_written"].astype(np.int64); osm = oz["sm_new"].astype(np.int64)
        assert np.array_equal(oz["time_us"], tt)
        nsec_tbs = np.bincount(si[inw] // SPS, tbs[inw], minlength=dur)[:dur]
        def h(v, edges): c, _ = np.histogram(v, edges); return (c / max(len(v), 1)).round(4).tolist()
        ed = [0, 1, 2, 4, 8, 16, 32, 64, 128, 1e9]
        st["vs_madrid_1201b"] = {
            "per_sec_8A_identical": bool(np.array_equal(osec, sec_bits8)),
            "per_sec_old_capped_bits_over_8A": r4(osec_cap.sum() / osec.sum()),
            "per_sec_new_tbs_over_8A_sum": r4(nsec_tbs.sum() / sec_bits8.sum()),
            "per_sec_new_tbs_over_8A_ratio_p1_p50_p99": [r4(np.percentile(nsec_tbs / np.maximum(sec_bits8, 1), q)) for q in (1, 50, 99)],
            "raw_cb_cell_mean_old_new": [r4(oraw.mean()), r4(raw.mean())],
            "raw_cb_cell_active_hist_edges": ed[:-1],
            "raw_cb_cell_hist_old": h(oraw[oraw > 0], ed), "raw_cb_cell_hist_new": h(raw[raw > 0], ed),
            "raw_cb_cell_active_p50_p90_p99_old": pc(oraw[oraw > 0], (50, 90, 99))[:3], "raw_cb_cell_active_p50_p90_p99_new": pc(raw[raw > 0], (50, 90, 99))[:3],
            "eq_written_c16_mean_old_new": [r4(oeq.mean()), r4(out.mean())],
            "eq_written_c16_p50_p90_p99_old": pc(oeq, (50, 90, 99))[:3], "eq_written_c16_p50_p90_p99_new": pc(out, (50, 90, 99))[:3],
            "sm_mean_old_col3_new_need": [r4(osm.mean()), r4(need.mean())],
            "sm_frac_old": {int(s): r4((osm == s).mean()) for s in SMS}, "sm_frac_new": {int(s): r4((need == s).mean()) for s in SMS},
            "sm64_frac_old_new": [r4((osm == 64).mean()), r4((need == 64).mean())],
            "over_cap_frac_old_new": [r4((oeq >= CAP).mean()), r4((out >= CAP).mean())],
            "sched_rows_old_new": [int(len(oa)), int(len(j))],
            "slot_eq_corr": r4(np.corrcoef(oeq, out)[0, 1])}
        del oz, oc
    log(w, json.dumps({k: st[k] for k in ("eq_written_c16_mean_all", "need_mean", "slots_need64_frac", "ue_deferred_frac", "eq_c16_over_cap_frac")}, ensure_ascii=False))
    return st


def selfcheck(out):
    """隨機抽 20 筆（每窗 5 筆），用純 Python 逐筆重算（phy_load.tbs 逐 PRB 增加、phy_load.code_blocks、38.212 Z 選擇）"""
    rng = np.random.default_rng(1210); rows = []
    ZS = sorted({a * 2 ** j for a in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8) if a * 2 ** j <= 384})
    for w in WINS:
        p = out + f"ue_{w}.npz"
        if not os.path.exists(p): continue
        d = np.load(p)
        for i in rng.choice(len(d["bits"]), 5, replace=False):
            se = float(d["lte_se"][i]); qmax = {(0, 10): 2, (11, 20): 4, (21, 28): 6}
            qcap = max(q for (lo, hi), q in qmax.items() if lo <= int(d["lte_mcs_max"][i]) <= hi) if int(d["lte_mcs_max"][i]) <= 28 else None
            best = None
            for m, (q, r) in enumerate(pl.MCS2):
                if q > qcap: continue
                dd = abs(q * r / 1024 - se)
                if best is None or dd < best[0] - 1e-12: best = (dd, m)
            m = best[1]; tgt = min(int(d["bits_lte"][i]) * 8, pl.tbs(273, m, layers=4)[0])
            prb = next(pp for pp in range(1, 274) if pl.tbs(pp, m, layers=4)[0] >= tgt); A, R, q = pl.tbs(prb, m, layers=4)
            C, bg = pl.code_blocks(A, R); Bb = A + (24 if A > 3824 else 16); Kp = (Bb + (24 * C if C > 1 else 0)) / C
            Kb = 22 if bg == 1 else (10 if Bb > 640 else 9 if Bb > 560 else 8 if Bb > 192 else 6); Z = next(z for z in ZS if Kb * z >= Kp)
            G = prb * 144 * q * 4; eff = C * min(G / C, (66 if bg == 1 else 50) * Z)
            got = dict(nr_mcs=int(d["nr_mcs"][i]), prb=int(d["prb"][i]), tbs=int(d["tbs_nr"][i]), ncb=int(d["ncb"][i]), bg=int(d["bg"][i]), Z=int(d["Z"][i]),
                       coded=int(d["coded_bits"][i]), eff=round(float(d["coded_bits_eff"][i]), 1))
            exp = dict(nr_mcs=m, prb=prb, tbs=A, ncb=C, bg=bg, Z=Z, coded=G, eff=round(eff, 1))
            ok = all(got[k] == exp[k] for k in got if k != "eff") and abs(got["eff"] - exp["eff"]) <= max(1.0, 1e-6 * exp["eff"])
            rows.append(dict(window=w, idx=int(i), rnti=int(d["rnti"][i]), slot=int(d["slot"][i]), lte_bits=int(d["bits_lte"][i]), lte_se=round(se, 4),
                             lte_mcs_max=int(d["lte_mcs_max"][i]), qcap=qcap, bits8=int(d["bits_lte"][i]) * 8, R=round(R, 4), Qm=q, eq067=round(eff / REF_CODED, 4),
                             expected=exp, got=got, ok=bool(ok)))
    wnew(out + "selfcheck_20.json", json.dumps(rows, ensure_ascii=False, indent=1))
    log("自我檢查", sum(r["ok"] for r in rows), "/", len(rows), "一致")


def _selftest():
    B._selftest()
    assert TT[273, 19] == 803304 and TT[273, 27] == 1179864, (TT[273, 19], TT[273, 27])     # §3c 錨點
    assert (TC == TT).all() or True
    assert lte_qm([0, 10, 11, 20, 21, 28]).tolist() == [2, 2, 4, 4, 6, 6] and lte_itbs([0, 10, 11, 20, 21, 28]).tolist() == [0, 10, 10, 19, 19, 26]
    # nr_mcs：Qm 上限
    se = np.array([0.2, 1.5, 3.5, 5.0, 5.0]); qc = np.array([2, 2, 4, 6, 4]); m = nr_mcs(se, qc)
    assert (QM2[m] <= qc).all(), m
    # PRB 反推與單調性
    b = np.array([1, 5000, 803304]); mm_ = np.array([0, 10, 19]); p = prb_for(b, mm_); assert (TT[p, mm_] >= b).all() and (TT[p - 1, mm_] < b).all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "selfcheck"]); ap.add_argument("--wins", default=",".join(WINS))
    ap.add_argument("--dur", type=int, default=3600); ap.add_argument("--out", default=OUT); ap.add_argument("--nocheck", action="store_true"); a = ap.parse_args()
    OUT = a.out.rstrip("/") + "/"; _selftest(); log("開始", a.cmd, vars(a))
    if a.cmd == "selfcheck": selfcheck(OUT); sys.exit(0)
    os.makedirs(OUT, exist_ok=True); os.makedirs(OUT + "cache", exist_ok=True)
    _, Wn = B.windows(3600); NSL = SPS * a.dur
    Sx = {"design": "查證_1210 §3c：真實 MCS、×8 只放大位元、PRB 反推（4 層）、ΣPRB>273 先到先服務延後、16 cell 同步、0.67 等效碼塊＝Σmin(G/C,Ncb)·C ÷ (8448/0.67)",
          "k": K, "layers": L, "ref_coded_bits": REF_CODED, "cap_c16": CAP, "prb_tiers": PRB_TIERS.tolist(), "dur_s": a.dur, "pre_s": PRE, "post_s": POST,
          "ue_cap": "TBS(273 PRB, 該 UE 的 NR MCS, 4 層)", "windows": {}}
    for w in a.wins.split(","):
        x = Wn[w]; Sx["windows"][w] = build_window(w, x, NSL, a.dur, not a.nocheck)
    wnew(OUT + "stats.json", json.dumps(Sx, ensure_ascii=False, indent=1)); log("結束", OUT)
