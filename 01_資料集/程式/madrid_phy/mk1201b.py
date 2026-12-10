#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mk1201b（11-30 P151：與 mk1201 唯一差別＝windows() 改用 1 小時窗下重新套用選日規則的日期；輸出 madrid_1201b/）
mk1201（11-30 新增，P150＋P148；不改 mk1127b.py／mkmadrid.py／madrid_1127*／v2 任何檔）：
TDD 改 DDDSUUDDDD、每個窗 3600 s 的正式排程檔（三欄：時間_µs 等效碼塊數 SM 數）＋推論用 ue_*.npz（鍵與 mk1127b 相同）。

和 mk1127b 唯一的差別：
  (1) 時間軸：DDDSUUDDDD（週期 5 ms＝10 個 0.5 ms 時槽，第 4、5 個時槽為 U，索引從 0 起）。
      第 j 個 U 時槽的時間＝5000·(j//2) + 2000 + 500·(j%2) µs，即每 5 ms 的 2000 與 2500 µs；仍是每秒 400 個 U 時槽。
  (2) 窗長 3600 s（1,440,000 個 U 時槽），日期、鐘點、:22:30 起點與 mk1127b 相同（madrid_1127/windows.json 的 bv_* 窗）。
內容對應（LTE 1 ms TTI → U 時槽）完全沿用 mkmadrid.extract：第 j 個 U 時槽收 LTE TTI ∈ [2.5j, 2.5j+2.5) ms（slot＝floor(2·tti/5)），
  同一 RNTI 在同一 U 時槽的授權合成一個 NR TB。換到 DDDSUUDDDD 時「第 j 個舊 U 時槽的內容 → 第 j 個新 U 時槽」：
  每 5 ms 第 k 個 TDD 週期，TTI 5k、5k+1、5k+2 → 2000 µs 那個 U 時槽；TTI 5k+3、5k+4 → 2500 µs 那個 U 時槽。
  所以每個 5 ms 週期的兩個 U 時槽合起來剛好收這 5 ms 的 5 個 TTI（3＋2，與舊版 DDDSU 的兩個時槽 3＋2 相同），
  只有時間改變；每時槽碼塊、SM 決策、ue/ue80/ue1s 與舊版逐時槽相同（同一窗的前 900 s 與 madrid_1127b 逐列內容一致）。
  ue80＝32 個 U 時槽＝16 個 TDD 週期＝80 ms，ue1s＝400 個 U 時槽＝1 s，兩種樣式下都對齊。
情境（每段 tune／eval × 每窗 busy／median）：
  main_c16（主情境）：II-816 同一窗複製到 16 個同步 cell，每 UE-時槽位元 ×8（上限 mkmadrid.UE_CAP_BITS）
  real_c16（原量）：16 個錯開的 cell（同站、起點錯開 mkmadrid.OFFS 秒），不放大
  main_c4/c8、real_c4/c8：同做法，只取前 c 個 cell（v2/scen_v2.py 也列了這些）
  tv28x{2,3,4,8,10}_const：tv-28 × N 固定滿載（與日期無關，只改時間軸）
未做（mk1127b 有、主實驗不用）：tv28 開關版、Weaver 各站 ue80 統計。Domino 檔本來就是真實時槽位置，不在此重產。

用法：
  nice -n 19 bash -c 'ulimit -v 8000000; python3 mk1201.py coverage'      只讀每秒彙總檔（輕），寫 madrid_1201/windows_1201.json
  nice -n 19 ionice -c3 bash -c 'ulimit -v 8000000; python3 mk1201.py build'  正式產生（讀 parquet，重；兩張卡都沒在量實體層時才跑）
  選項：--dur 秒（預設 3600）--out 目錄 --wins tune_median,… --scen main_c16,… --pre/--post 抽取範圍（預設 960）--cache 舊快取目錄（只供煙霧測試）
輸出：results/slotgc_1121/madrid_1201/（任何檔已存在就中止）
"""
import sys, os, json, time, argparse, numpy as np
S = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121"; sys.path.insert(0, S)
import mkmadrid as mm, mkplan, mkplan2 as mp

OUT = S + "/madrid_1201b/"
OLDW = mm.OUT + "windows.json"            # madrid_1127/windows.json（日期與鐘點沿用）
SPS = 400; W80 = 32; W1S = 400; CAP = 640; SMS = mp.SMS; TV = (1, 8448, 0.926, 7)
TDD = "DDDSUUDDDD"; PERIOD_US = 5000; U_OFF_US = (2000, 2500)
NEED_OLD = np.array([mkplan.need(n) if n > 0 else SMS[0] for n in range(CAP + 1)])
WINS = ["tune_busy", "tune_median", "eval_busy", "eval_median"]
SCEN = ["main_c16", "real_c16", "main_c8", "real_c8", "main_c4", "real_c4"]
TVN = (2, 3, 4, 8, 10)


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def wnew(p, text=None, npz=None):
    if os.path.exists(p): sys.exit(f"拒絕覆寫：{p}")
    if npz is not None: np.savez_compressed(p, **npz)
    else: open(p, "w").write(text)


def t_us(j):
    """第 j 個 U 時槽（DDDSUUDDDD）的時間 µs"""
    j = np.asarray(j, np.int64); return PERIOD_US * (j // 2) + np.array(U_OFF_US, np.int64)[j % 2]


def _selftest():
    mm._selftest()
    t = t_us(np.arange(8)); assert t.tolist() == [2000, 2500, 7000, 7500, 12000, 12500, 17000, 17500], t
    pat = set(((t_us(np.arange(4000)) % PERIOD_US) // 500).tolist()); assert pat == {4, 5} and TDD[4] == TDD[5] == "U", pat
    assert int((t_us(np.arange(4000)) < 1_000_000).sum()) == SPS     # 每秒 400 個
    # TTI → 時槽（mkmadrid.extract 的 slot＝(tti*2)//5）：每 5 ms 收 3＋2 個 TTI，落在同一 TDD 週期
    tti = np.arange(10000); sl = (tti * 2) // 5; assert np.array_equal(np.bincount(sl)[:4], [3, 2, 3, 2]) and np.all(sl // 2 == tti // 5)


# ---------------------------------------------------------------- 窗與覆蓋
def windows(dur):
    # mk1201b（11-30，P151 研究者「照A」）：日期改用同一條選日規則在 1 小時窗下重新選的結果（madrid_1201/windows_1201.json 的 rule_1h_pick），鐘點與 :22:30 起點不變
    W = json.load(open(OLDW)); bv = W["beaver_station"]; R = {}; P = json.load(open(S + "/madrid_1201/windows_1201.json"))["windows"]
    for w in WINS:
        x = W["windows"]["bv_" + w]; ds = P[w]["rule_1h_pick"]; assert P[w]["dur"] == dur, "rule_1h_pick 是以 %d s 窗算的" % P[w]["dur"]
        R[w] = dict(station=bv, date=ds, hour=x["hour"], t0_utc=mm.utc_of(ds, x["hour"] * 3600 + 22 * 60 + 30), local=f"{ds} {x['hour']:02d}:22:30", dur=dur, rule="1h 規則重選（P151）")
    return bv, R


def coverage(dur, pre, post, write=True):
    """每秒彙總檔（phyload_1119/madrid/II816.npz 的 sec）看窗內與抽取範圍的缺秒；並看 1 小時窗套原選日規則會不會選到別天"""
    bv, R = windows(dur); d = np.load(mm.NPZ + mm.ST[bv][2]); sec = d["sec"]; ok = (sec > mm.LO) & (sec < mm.HI)
    sec, iu = np.unique(sec[ok], return_index=True); use = d["sum_prbfrac"][ok][iu] / 1000.0; have = set(sec.tolist())

    def gaps(a, b):
        miss = [s for s in range(int(a), int(b)) if s not in have]; runs = []
        for s in miss:
            if runs and s == runs[-1][1] + 1: runs[-1][1] = s
            else: runs.append([s, s])
        return len(miss), [(r[0] - int(a), r[1] - r[0] + 1) for r in runs][:20]

    old = json.load(open(OLDW))
    for w, x in R.items():
        t0 = int(x["t0_utc"]); nmw, gw = gaps(t0, t0 + dur); nms, gs = gaps(t0 - pre, t0 + dur + post)
        x.update(cov_window=round(1 - nmw / dur, 5), missing_s_window=nmw, gaps_window_offset_len=gw,
                 cov_span=round(1 - nms / (dur + pre + post), 5), missing_s_span=nms, gaps_span_offset_len=gs)
        m = (sec >= t0) & (sec < t0 + dur); x["ul_prb_use_pct"] = round(float(use[m].sum() / dur * 100), 3)
        # 同一規則（窗內覆蓋 ≥99.5%、抽取範圍 ≥99%、負載中位偏低）用 1 小時窗重選，看是否仍是同一天（只報告，不改日期）
        split = w.split("_")[0]; c = []
        for ds in old["stations"][bv][f"{split}_dates"]:
            a = int(mm.utc_of(ds, x["hour"] * 3600 + mm.WOFF)); n1, _ = gaps(a, a + dur); n2, _ = gaps(a - pre, a + dur + post)
            if 1 - n1 / dur >= 0.995 and 1 - n2 / (dur + pre + post) >= 0.99:
                mm_ = (sec >= a) & (sec < a + dur); c.append((float(use[mm_].sum() / dur * 100), ds))
        c.sort(); x["rule_1h_candidates"] = [(ds, round(u, 3)) for u, ds in c]; x["rule_1h_pick"] = c[(len(c) - 1) // 2][1] if c else None
        x["rule_1h_same_date"] = x["rule_1h_pick"] == x["date"]
        log(w, x["local"], "窗缺秒", nmw, "抽取範圍缺秒", nms, "1h 規則選", x["rule_1h_pick"], "同日" if x["rule_1h_same_date"] else "不同日", x["rule_1h_candidates"])
    # 15–18 時連續性（P148 的說法）
    for w, x in R.items():
        a = int(mm.utc_of(x["date"], 15 * 3600)); n, g = gaps(a, a + 3 * 3600); x["missing_s_15_18h"] = n; x["gaps_15_18h_offset_len"] = g
    if write:
        os.makedirs(OUT, exist_ok=True)
        wnew(OUT + "windows_1201.json", json.dumps({"rule": "日期、鐘點、:22:30 起點沿用 madrid_1127/windows.json 的 bv_* 窗；窗長改 %d s；TDD %s" % (dur, TDD),
                                                    "station": bv, "pre_s": pre, "post_s": post, "windows": R}, ensure_ascii=False, indent=1))
    return R


# ---------------------------------------------------------------- 每 cell 計算（與 mk1127b.cell 相同，只把 NSL 改成參數）
def cell(c, s0, k, NSL):
    m = (c["slot"] >= s0) & (c["slot"] < s0 + NSL); s = (c["slot"][m] - s0).astype(np.int64); rn = c["rnti"][m].astype(np.int64)
    A = c["A"][m].astype(np.int64) * k
    if k != 1: A = np.minimum(A, mm.UE_CAP_BITS)
    R = c["R"][m].astype(float); C, bg2 = mm.code_blocks_vec(A, R); Z, Kp = mp.tb_blocks(A, R, bg2, C); bg = np.where(bg2, 2, 1)
    raw = np.bincount(s, C, minlength=NSL).astype(np.int64)
    eq = {sm: np.bincount(s, C * mp.w_block(bg, Z, R, sm), minlength=NSL) for sm in SMS}
    ue = np.bincount(s, minlength=NSL).astype(np.int64)
    def distinct(win, nw): u = np.unique((s // win) * 70000 + rn); return np.bincount(u // 70000, minlength=nw).astype(np.int64)
    w16 = mp.w_block(bg, Z, R, 16)
    return dict(raw=raw, eq=eq, ue=ue, ue80=distinct(W80, NSL // W80), ue1s=distinct(W1S, NSL // W1S),
                attr=dict(Cw=float(C.sum()), w16C=float((w16 * C).sum()), bg2C=float(C[bg == 2].sum())))


def pct(x, qs=(50, 90, 99, 99.9)): return [round(float(np.percentile(x, q)), 2) for q in qs] + [round(float(np.max(x)), 2)]


def finish(name, raw_tot, neq_by_s, extra, NSL, dur):
    sm_new, neq = mp.need_eq(neq_by_s); out = np.minimum(np.round(neq).astype(np.int64), CAP); out[(raw_tot > 0) & (out < 1)] = 1; out[raw_tot <= 0] = 0
    sm_old = NEED_OLD[np.minimum(raw_tot, CAP)]; j = np.flatnonzero(out > 0); tt = t_us(j)
    wnew(OUT + f"sched_{name}.txt", "".join(f"{t} {c} {s}\n" for t, c, s in zip(tt.tolist(), out[j].tolist(), sm_new[j].tolist())))
    st = {"tdd": TDD, "dur_s": dur, "u_slots": int(NSL), "rows": int(len(j)), "raw_cb_slot_p50_p90_p99_p999_max": pct(raw_tot), "eq_cb_written_p50_p90_p99_p999_max": pct(out),
          "raw_over_cap_frac": round(float((raw_tot > CAP).mean()), 5), "eq_over_cap_frac": round(float((np.round(neq) > CAP).mean()), 5),
          "eq_over_raw_ratio_sum": round(float(neq_by_s[16].sum() / max(raw_tot.sum(), 1)), 4),
          "sm_new_frac": {s: round(float((sm_new == s).mean()), 5) for s in SMS}, "sm_old_frac": {s: round(float((sm_old == s).mean()), 5) for s in SMS},
          "sm_new_mean": round(float(sm_new.mean()), 3), "sm_old_mean": round(float(sm_old.mean()), 3),
          "slots_per_s_new_ge32": round(float((sm_new >= 32).sum() / dur), 2), "slots_per_s_old_ge32": round(float((sm_old >= 32).sum() / dur), 2),
          "pred_ref_p99_us_at_chosen_sm_max": round(float(max(mp.t_ref(out[sm_new == s], s).max() if (sm_new == s).any() else 0 for s in SMS)), 1)}
    st.update(extra); return sm_new, sm_old, out, st


def scenario(name, cells_src, k, NSL, dur):
    """cells_src＝[(快取, 起始時槽)]。相同來源只算一次；合計照 mk1127b 的順序逐 cell 相加（浮點結果與舊版逐位相同）。"""
    memo = {}; raw_l, ue_l, u80_l, u1_l = [], [], [], []; neqs = {s: 0 for s in SMS}; Cw = w16C = bg2C = 0.0
    for c, s0 in cells_src:
        key = (id(c), s0)
        if key not in memo: memo = {key: cell(c, s0, k, NSL)}   # 只留最後一個（相同來源在 main 是連續的），省記憶體
        x = memo[key]; raw_l.append(x["raw"]); ue_l.append(x["ue"]); u80_l.append(x["ue80"]); u1_l.append(x["ue1s"])
        for s in SMS: neqs[s] = neqs[s] + x["eq"][s]
        Cw += x["attr"]["Cw"]; w16C += x["attr"]["w16C"]; bg2C += x["attr"]["bg2C"]
    del memo
    raw = np.stack(raw_l, 1); tot = raw.sum(1); ue = np.stack(ue_l, 1); ue80 = np.stack(u80_l, 1); ue1s = np.stack(u1_l, 1)
    extra = {"cells": len(cells_src), "bit_mult": k, "cb_weighted_mean_w_sm16": round(w16C / max(Cw, 1), 4), "bg2_cb_frac": round(bg2C / max(Cw, 1), 4),
             "ue_per_cell_slot_p50_p90_max": pct(ue.ravel(), (50, 90))[:2] + [int(ue.max())],
             "ue80_per_cell_p50_p90_max": pct(ue80.ravel(), (50, 90))[:2] + [int(ue80.max())], "ue80_per_cell_mean": round(float(ue80.mean()), 3),
             "ue80_frac_ge10": round(float((ue80 >= 10).mean()), 5), "ue1s_per_cell_p50_p90_max": pct(ue1s.ravel(), (50, 90))[:2] + [int(ue1s.max())]}
    sm_new, sm_old, out, st = finish(name, tot, neqs, extra, NSL, dur)
    wnew(OUT + f"ue_{name}.npz", npz=dict(time_us=t_us(np.arange(NSL)), raw_cb=raw.astype(np.uint16), ue=ue.astype(np.uint16), ue80=ue80.astype(np.uint16),
                                          ue1s=ue1s.astype(np.uint16), neq16=neqs[16].astype(np.float32), eq_written=out.astype(np.uint16), sm_new=sm_new.astype(np.uint8), sm_old=sm_old.astype(np.uint8)))
    log(name, st["raw_cb_slot_p50_p90_p99_p999_max"], st["eq_cb_written_p50_p90_p99_p999_max"], "new", st["sm_new_frac"])
    return st


def tv28(name, on, NSL, dur):
    raw = (152 * on).astype(np.int64); neqs = {s: raw * mp.w_cfg(TV, s) for s in SMS}
    _, _, _, st = finish(name, raw, neqs, {"w_tv28_by_sm": {s: round(mp.w_cfg(TV, s), 4) for s in SMS}, "on_cells_mean": round(float(on.mean()), 3)}, NSL, dur)
    log(name, st["eq_cb_written_p50_p90_p99_p999_max"], st["sm_new_frac"]); return st


def build(a):
    global OUT
    OUT = a.out.rstrip("/") + "/"; os.makedirs(OUT, exist_ok=True); dur = a.dur; NSL = SPS * dur
    mm.OUT = OUT    # mm.extract 的快取寫到新目錄（不碰 madrid_1127/cache）
    bv, R = windows(dur); Sx = {"tdd": TDD, "u_time_us": "5000*(j//2)+2000+500*(j%2)", "dur_s": dur, "pre_s": a.pre, "post_s": a.post, "scenarios": {}, "extract": {}}
    for w in a.wins.split(","):
        x = R[w]
        if a.cache:   # 煙霧測試：直接用舊快取（mk1127b 的 t0−960 起、2820 s），不讀 parquet
            c = dict(np.load(os.path.join(a.cache, f"bv_{w}_{bv}.npz"), allow_pickle=True)); pre = mm.SPAN_PRE
        else:
            c = mm.extract(bv, x["t0_utc"] - a.pre, dur + a.pre + a.post, f"bv_{w}_{bv}_{dur}s"); pre = a.pre
        Sx["extract"][w] = json.loads(str(c["stats"])); b = pre * SPS
        for sc in a.scen.split(","):
            kind, n = sc.split("_c"); n = int(n)
            if kind == "main": src, k = [(c, b)] * n, 8
            else:
                if min(mm.OFFS[:n]) + pre < 0: log("略過", sc, "（抽取範圍不夠錯開）"); continue
                src, k = [(c, b + d * SPS) for d in mm.OFFS[:n]], 1
            nm = f"{w}_{sc}"; Sx["scenarios"][nm] = scenario(nm, src, k, NSL, dur); Sx["scenarios"][nm]["window"] = x["local"]
        del c
    if a.tv:
        for N in TVN: Sx["scenarios"][f"tv28x{N}_const"] = tv28(f"tv28x{N}_const", np.full(NSL, N), NSL, dur)
    wnew(OUT + "stats.json", json.dumps(Sx, ensure_ascii=False, indent=1)); log("結束", OUT)


if __name__ == "__main__":
    _selftest(); ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["coverage", "build"])
    ap.add_argument("--dur", type=int, default=3600); ap.add_argument("--out", default=OUT); ap.add_argument("--wins", default=",".join(WINS))
    ap.add_argument("--scen", default=",".join(SCEN)); ap.add_argument("--pre", type=int, default=mm.SPAN_PRE); ap.add_argument("--post", type=int, default=mm.SPAN_POST)
    ap.add_argument("--cache", default=""); ap.add_argument("--no-tv", dest="tv", action="store_false"); a = ap.parse_args()
    log("開始", a.cmd, vars(a))
    if a.cmd == "coverage": OUT = a.out.rstrip("/") + "/"; coverage(a.dur, a.pre, a.post)
    else: build(a)
