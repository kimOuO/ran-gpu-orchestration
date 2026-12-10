# weaver_shape_v8.py（11-30 Weaver 甲；由 weaver_shape_v2.py 複製，原檔未動）：演算法 1 的流程逐行不變（升階、快速降階、降階遲滯、MAX_ITER），只換四項參數／查表（P132）：
#   11-30 增補：--lutsrc e8＝改用 smocc_1121/e8 的密集量測（研究者核准；每一階都量，不需 SM 維度替代）；預設 e1（舊輸出可重現）。
#   1. SM 階：SM_MIN 8、STEP 8、SM_MAX＝全部 SM（原文表 9 "Maximum SM count (all SMs)"）。A40 有 84 個 SM → 階 8,16,…,80,84；
#      最後一步 80→84 只有 4 個 SM（84 不是 8 的倍數）：照「升到 SM_MAX 為止」截在 84（min(tgt+STEP, SM_MAX)），不另造 88。
#      84 階＝實體層拿全部 SM、AI 側 0 個 SM（建不出 Green Context；AI 端在該階不發射，見 w_v8.py）。
#   2. 預算 800 µs（原文 "checked against a conservative 800 µs RAN-slot decoding budget"）。
#   3. 查表：碼塊數維度用向上取整（原文 "ceiling interpolation in both dimensions"；碼塊數＝原文 PRB 維度的對應，取下一個量過的碼塊數點的 p99）；
#      SM 維度：smocc_1121/e1 只量過 4,8,16,24,32,48,64,76 與 0（＝不限＝84）。沒量過的階（40、56、72、80）用「不超過它的最大量過 SM 數」的那條曲線
#      （40←32、56←48、72←64、80←76）＝少算 SM → 延遲估高、容量估低 → 保守。原文每一階都在目標 GPU 上量過，這是我們缺量測的替代（◐）。
#   4. --lead 3 ms 照舊。
#   另：LUT_SM(需求) 的需求先截到每時槽上限 640 碼塊（原文 est_prbs 不會超過載波 PRB 總數）；v2 的 5 階版本因 64 階恰好 =640，行為相同。
# 輸出名稱一律 wv8_<排程名>_<tag>（wv/sched_wv8_*.txt、traj/wv8_*.npy|json、wv/wv8_*_stat.json），不與 v2 的 wv_* 重名；已存在就拒寫。
# 以下為 weaver_shape_v2.py 原註解（流程對應原文行號的部分仍適用；參數段落以上面為準）：
# weaver_shape_v2.py（11-27 階段 1；patch_wv_v2.py 由 weaver_shape.py 產生，原檔未動）：輸出改到 v2/、--ulpat 依檔案自動判定、多記 lut_eq_col3、拒絕覆寫；規則與參數逐字不變。
# 以下為 weaver_shape.py 原註解：
# weaver_shape.py（11-26 新增）：Weaver（arXiv 2609.35276v1）compute-aware scheduling 的「離線整形」版。只用 CPU；不改任何既有排程檔。
# 原文的控制器在 MAC 排程器裡：每個時槽依目前的 SM 保留量限制可配的 PRB，把超出的需求留在 UE 緩衝區，積壓超過門檻才升階。
# 我們沒有 MAC 排程器，所以把同一套規則離線套在排程檔上：輸入 (時間 µs, 碼塊數, 所需 SM 階)，逐時槽模擬一個碼塊佇列，輸出整形後的排程檔與 AI 端的保留軌跡。
#
# 規則與原文演算法 1（附錄 B.2）的對應（行號為原文演算法 1 的行號；LUT_PRB/LUT_SM 以「碼塊數↔SM 階」的查表代替）：
#   第 6–8 行  "prbs_avail ← LUT_PRB(mcs_est, tgt_sm)"；"Run standard PF scheduling capped by prbs_avail"
#              → 本時槽可解的碼塊數上限 cap[目前階]；實際處理 alloc＝min(佇列, cap)，其餘留在佇列（延後）。
#   第 13–15 行 "if ∃ u with Bu > BACKLOG_THR and the PRB budget is exhausted or residual backlog exceeds threshold then
#              est_prbs ← max(prbs_alloc + min_rb, est_prbs_from_backlog(sum_backlog)); tgt_sm ← LUT_SM(mcs_est, est_prbs)"
#              → 佇列（含本時槽新到的）> BACKLOG_THR 且（alloc 已達上限 或 剩餘積壓 > 門檻）→ 直接跳到「一個時槽清得完整個佇列」所需的階。
#   第 18–21 行 快速降階："if not high_demand_seen and prbs_alloc = 0 and tgt_sm > HIGH_TIER_CAP … tgt_sm ← max(tgt_sm − STEP, max(exit_sm, SM_MIN))"
#              → 上行時槽沒有任何碼塊可處理、且目前階高於 HIGH_TIER_CAP → 降一階。
#   第 25–38 行 降階遲滯："if sm_prev > SM_MIN and LUT_PRB(mcs_curr, sm_prev − STEP) ≥ prbs_alloc then slots_since_under += 1 … else ← 0"；
#              "if slots_since_under ≥ DECR_THR then desired_sm ← max(LUT_SM(…sum_backlog…), SM_MIN); tgt_sm ← max(sm_prev − STEP, desired_sm)"
#              → 連續 DECR_THR 個時槽「少一階也夠」才降一階，且不低於清掉積壓所需的階；本時槽階有變動就把計數歸零。
#   第 40–49 行 迭代控制（PRB_TOL、MAX_ITER、SAFEGUARD）→ 階改變後在同一時槽重新配一次（最多 MAX_ITER 次）；沒有 MCS 估計誤差，所以一兩次就收斂。
# 參數（原文表 9 有給值的照用；其餘標「本文設定」）：
#   SM_MIN／SM_MAX／STEP：原文 8／48／8（48-SM 的 DGX Spark）。本文設定：沿用本平台既有的五階 16／24／32／48／64（A40；實體層與 AI 端的 Green Context 都只建了這五種），「一階」＝相鄰兩階，階距不等。
#   BACKLOG_THR：原文 64 KB（每個 UE），並說明 "approximately half of a full-bandwidth transport block at moderate MCS"。
#                本文設定：我們只有一條合併的碼塊佇列（沒有 UE 之分），門檻以碼塊數表示，預設 320＝一個時槽上限 640 碼塊的一半（照原文那句說明換算，不是由 64 KB 換算）。
#   DECR_THR：原文 30 個時槽（約 15 ms）。照用為預設；計數方式（本文設定）預設每個 0.5 ms 時槽都算（--count all，與「30 slots ≈ 15 ms」一致），--count ul 則只算上行時槽。
#   HIGH_TIER_CAP：原文演算法 1 用到但表 9 沒給值。本文設定：32（即 48、64 兩階算「高階」）。
#   PRB_TOL 10 PRB、MAX_ITER 5：原文值；PRB_TOL 在這裡用不到（沒有 MCS 估計誤差），MAX_ITER 照用。min_rb（原文未給值）：本文設定 16 碼塊（排程檔的碼塊數粒度）。
# 稽核（核對_1126_對照重現程度稽核_第一層.md）指出的四項差別在這裡的處理：
#   訊號：改成佇列積壓對門檻（上面第 13–15 行），不再是「這個時槽的碼塊數查表高於目前階就升」。
#   階距：仍是五階不等距（見上）；差異寫在差異表。
#   決策提前量：原文的上行授權在時槽之前就決定，保留量在解碼前已知。輸出的 AI 端軌跡把每個時槽的決定提前 --lead 毫秒公布（預設 3 ms，本文設定；原文未給 K2 的值）。
#               整形本身仍只用當下以前的資訊（佇列、計數器）；--lead 0 即完全不提前。
#   實體層是否跑在整個保留區：整形後排程檔的第三欄寫的是「該時槽的保留階」（不是該時槽碼塊數的最小階），實體層就在整個保留區裡解碼。
# 上行時槽：排程檔只列有碼塊的時槽。延後的碼塊只能放在上行時槽，所以要知道哪些時槽是上行：--ulpat 給「週期 µs:偏移,偏移…」，
#   預設 5000:0,500（排程檔 91% 的列落在每 5 ms 的第 0 與 500 µs，對應 DDDDDDDSUU 的兩個上行時槽）；原檔有列的其他時槽也視為上行。
# 查表：與 mkplan.py 同一份單獨解碼量測（smocc_1121/e1）、同一個預算 600 µs、同樣的線性內插（--lut linear，預設；可還原既有排程檔的第三欄），
#   --lut ceil 是原文的向上取整內插（"ceiling interpolation … so every query remains conservative"）。--bud 可改預算（原文 800 µs，另一張 GPU）。
# 輸出（--tag 決定名稱 X＝<排程名>_<tag>；全部寫在本目錄的 wv/ 與 trajWv/，不碰 m4_1119）：
#   wv/sched_wv_X.txt   整形後的排程檔（時間 µs、碼塊數、保留階）；只列處理量 > 0 的時槽
#   trajWv/X.npy        AI 端要讓出的 SM 軌跡（0.5 ms 格點、int32），供 resvWv 的模式 traj:X
#   wv/X_stat.json      統計：被延後的碼塊數與比例、延後時間分布、最大積壓、階的變動次數、平均保留量、各階時間比例、每時槽碼塊數的尖峰（整形前後）
# 用法：weaver_shape.py shape <排程檔> --tag T [--thr 320] [--decr 30] [--hcap 32] [--lead 3] [--count all|ul] [--lut linear|ceil] [--bud 600] [--noshape] [--dry]
#       weaver_shape.py selftest
#   --noshape＝不整形的對照（門檻 0：有需求就立刻升到清得完的階，等於原文的 NoCtrl 加降階遲滯；實體層同樣跑在保留區裡）。--dry 只印統計不寫檔。
import sys, os, csv, json, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SG = os.path.dirname(HERE); E1 = os.path.join(SG, "..", "smocc_1121", "e1")
SM_MIN, STEP, SM_ALL = 8, 8, 84; SMS = list(range(SM_MIN, SM_ALL, STEP)) + [SM_ALL]; UNIT = 16; MAXCB = 640; MAX_ITER = 5
MEAS = [4, 8, 16, 24, 32, 48, 64, 76]   # e1 量過的 SM 數；sm0.csv＝不限＝84
E8 = os.path.join(SG, "..", "smocc_1121", "e8")   # 11-30 研究者核准：卡 2 密集量測（16..640 每 16、11 階都量；84＝Green Context 84）
LUTSRC = os.environ.get("WV8_LUTSRC", "e1")
def src_sm(s):   # 該階用哪一條量測曲線。e1：s 量過就用它；沒量過用不超過 s 的最大量過值（保守）；84＝sm0（不限）。e8：每一階都量過，直接用
    if LUTSRC == "e8": return s
    return 0 if s >= SM_ALL else max(m for m in MEAS if m <= s)
def load_lut(bud=800.0, mode="ceil", e1=None, unit=UNIT):
    e1 = e1 or (E8 if LUTSRC == "e8" else E1)
    """回傳 cap[階索引]＝該階在預算內一個時槽最多可解的碼塊數（unit 的倍數，上限 640）。"""
    cap = []
    for s in SMS:
        r = list(csv.DictReader(open(os.path.join(e1, f"sm{src_sm(s)}.csv")))); n = np.array([float(x["ncb"]) for x in r]); p = np.array([float(x["p99_us"]) for x in r]); best = 0
        for c in range(unit, MAXCB + 1, unit):
            lat = float(np.interp(c, n, p)) if mode == "linear" else float(p[min(int(np.searchsorted(n, c)), len(p) - 1)])
            if lat <= bud: best = c
        cap.append(best)
    return cap
def lut_sm(cap, ncb):   # 一個時槽解得完 ncb 個碼塊的最小階索引；需求先截到每時槽上限 MAXCB；仍超過最高階的上限就回最高階
    ncb = min(ncb, MAXCB)
    for i, c in enumerate(cap):
        if ncb <= c: return i
    return len(cap) - 1
def shape(P, cap, thr=320, decr=30, hcap=32, count="all", ulpat=(5000, (0, 500)), min_rb=UNIT):
    """P：N×3（時間 µs、碼塊數、原第三欄）。回傳 dict(R=每 0.5 ms 格點的保留階(SM 數), out=[(格點, 處理碼塊數, 階)], 統計…)。"""
    g = (P[:, 0] // 500).astype(np.int64); ng = int(g[-1]) + 1; arr = np.zeros(ng + 4000, dtype=np.int64); np.add.at(arr, g, P[:, 1].astype(np.int64))
    NG = len(arr); isul = np.zeros(NG, dtype=bool); per = ulpat[0] // 500
    for o in ulpat[1]: isul[(o // 500)::per] = True
    isul[g] = True
    hc = max([i for i, s in enumerate(SMS) if s <= hcap] or [0]); R = np.empty(NG, dtype=np.int32); out = []
    q = collections.deque(); Q = 0; prev = 0; under = 0; ev = collections.Counter(); dly = collections.Counter(); maxres = 0; maxq = 0; ncb_def = 0; last = ng
    arrl = arr.tolist(); isull = isul.tolist()
    for t in range(NG):
        a = arrl[t]
        if a: q.append([t, a]); Q += a
        if not isull[t]:   # 非上行時槽：不配置；--count all 時仍計入「少一階也夠」的連續時槽數
            if count == "all" and prev > 0 and cap[prev - 1] >= Q:   # 有積壓且少一階清不完時不計
                under += 1
                if under >= decr: prev = prev - 1; under = 0; ev["down"] += 1
            R[t] = SMS[prev]; continue
        tgt = prev; high = False; maxq = max(maxq, Q)
        for it in range(MAX_ITER):
            alloc = min(Q, cap[tgt]); new = tgt
            if Q > thr and (alloc >= cap[tgt] or Q - alloc > thr) and tgt < len(SMS) - 1:   # 升階（第 13–15 行）
                new = max(tgt, lut_sm(cap, max(alloc + min_rb, Q)))
                if new != tgt: high = True
            if new == tgt: break
            tgt = new
        alloc = min(Q, cap[tgt])
        if high: ev["up"] += 1
        if not high and alloc == 0 and tgt > hc and lut_sm(cap, Q) <= hc: tgt = max(tgt - 1, lut_sm(cap, Q)); ev["fast"] += 1   # 快速降階（第 18–21 行）
        if tgt != prev: under = 0
        else:
            under = under + 1 if (prev > 0 and cap[prev - 1] >= alloc) else 0
            if under >= decr:   # 降階遲滯（第 35–38 行）
                tgt = min(prev, max(prev - 1, lut_sm(cap, Q))); under = 0
                if tgt != prev: ev["down"] += 1
                if alloc > cap[tgt]: tgt = lut_sm(cap, alloc); ev["safeguard"] += 1   # 第 45–46 行：不讓已配的量超過新階的上限
        if alloc:
            out.append((t, alloc, SMS[tgt])); left = alloc; last = max(last, t)
            while left:
                h = q[0]; k = min(left, h[1]); d = t - h[0]; dly[d] += k; h[1] -= k; left -= k
                if d: ncb_def += k
                if h[1] == 0: q.popleft()
            Q -= alloc
        maxres = max(maxres, Q); R[t] = SMS[tgt]; prev = tgt
        if t >= ng and Q == 0: R[t:] = SMS[prev]; break
    assert Q == 0, f"排程檔結束後 2 秒內佇列仍未清空（剩 {Q}）"
    tot = int(arr.sum()); ds = np.array(sorted(dly)); dw = np.array([dly[d] for d in ds]); cum = np.cumsum(dw)
    pct = lambda p, sel: float(ds[sel][np.searchsorted(np.cumsum(dw[sel]), p / 100.0 * dw[sel].sum())] * 0.5) if dw[sel].sum() else 0.0
    R = R[:max(ng, last + 1)]; dur = len(R) * 0.0005; o = np.array(out); ch = int(np.count_nonzero(np.diff(R)))
    st = dict(slots_in=int(len(P)), slots_out=int(len(o)), cb_total=tot, cb_deferred=int(ncb_def), cb_deferred_frac=ncb_def / max(tot, 1),
              defer_ms_all=dict(p50=pct(50, ds >= 0), p99=pct(99, ds >= 0), p999=pct(99.9, ds >= 0), max=float(ds.max() * 0.5)),
              defer_ms_deferred_only=dict(p50=pct(50, ds > 0), p90=pct(90, ds > 0), p99=pct(99, ds > 0), max=float(ds.max() * 0.5)),
              slots_with_deferred_out=int(sum(1 for _ in [0])), max_backlog_before=int(maxq), max_backlog_residual=int(maxres),
              transitions=ch, transitions_per_s=ch / dur, mean_sm=float(R.mean()), sm_time_share={s: float((R == s).mean()) for s in SMS}, events=dict(ev),
              ncb_per_slot_in=dict(p50=float(np.percentile(P[:, 1], 50)), p99=float(np.percentile(P[:, 1], 99)), max=float(P[:, 1].max())),
              ncb_per_slot_out=dict(p50=float(np.percentile(o[:, 1], 50)), p99=float(np.percentile(o[:, 1], 99)), max=float(o[:, 1].max())),
              frac_slots_ge48_in=float(np.mean(P[:, 1] > cap[SMS.index(40)])), frac_slots_ge48_out=float(np.mean(o[:, 1] > cap[SMS.index(40)])))
    st.pop("slots_with_deferred_out")
    return dict(R=R, out=o, stat=st)
def lead_traj(R, lead_ms):   # AI 端軌跡：把每個時槽的保留階提前 lead 毫秒公布（往後 lead 內的最大值）
    w = int(round(lead_ms / 0.5))
    if w <= 0: return R.copy()
    pad = np.concatenate([R, np.full(w, R[-1], dtype=np.int32)]); return np.lib.stride_tricks.sliding_window_view(pad, w + 1).max(axis=1).astype(np.int32)
def fmt(name, st):
    d = st["defer_ms_deferred_only"]; e = st["events"]
    return (f"WVSHAPE {name:24s} 延後碼塊 {st['cb_deferred_frac'] * 100:5.2f}%（延後者 p50 {d['p50']:.1f} p99 {d['p99']:.1f} 最久 {d['max']:.1f} ms）最大積壓 {st['max_backlog_residual']:4d} 碼塊 | "
            f"階變動 {st['transitions_per_s']:6.2f} 次/秒 平均保留 {st['mean_sm']:5.2f} SM 各階時間 " + "/".join(f"{st['sm_time_share'][s] * 100:.1f}" for s in SMS) + f"% | "
            f"每時槽碼塊 p99 {st['ncb_per_slot_in']['p99']:.0f}→{st['ncb_per_slot_out']['p99']:.0f} 最大 {st['ncb_per_slot_in']['max']:.0f}→{st['ncb_per_slot_out']['max']:.0f} 需 48 以上的時槽 {st['frac_slots_ge48_in'] * 100:.2f}→{st['frac_slots_ge48_out'] * 100:.2f}% | "
            f"升 {e.get('up', 0)} 降 {e.get('down', 0)} 快降 {e.get('fast', 0)} 保護 {e.get('safeguard', 0)}")
def selftest():
    cap = load_lut(); print("cap（碼塊/時槽，各階）", dict(zip(SMS, cap)), "曲線", {s: src_sm(s) for s in SMS})
    assert SMS == [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84] and cap == sorted(cap) and cap[-1] == MAXCB
    assert lut_sm(cap, 10 ** 6) == lut_sm(cap, MAXCB) and SMS[lut_sm(cap, MAXCB)] < SM_ALL, "需求超過 640 應回到清得完 640 的最小階"
    rows = [(k * 2500, 48, 0) for k in range(800)]; rows[100] = (rows[100][0], 640, 0); S = np.array(rows, float)
    r = shape(S, cap, thr=320, decr=30); o = r["out"]; R = r["R"]; assert o[:, 1].sum() == S[:, 1].sum(), "碼塊數不守恆"
    t2 = rows[100][0] // 500; top = SMS[lut_sm(cap, 640)]; assert R[t2 - 1] == 8 and R[t2] == top, ("升階應直接跳到清得完的階", R[t2 - 1:t2 + 2])
    seq = [int(x) for x in R[t2:t2 + 400]]; dn = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1) if seq[i + 1] < seq[i]]
    assert all(a - b == 8 for a, b in dn) and dn, ("降階每次一個 STEP（8 SM）", dn[:5])
    S2 = S.copy(); S2[400:, 1] = 320; ra = shape(S2, cap); k = int(S[400, 0] // 500); assert np.array_equal(ra["R"][:k], R[:k]), "輸出用到了未來的輸入"
    L = lead_traj(R, 3.0); assert np.all(L >= R) and L[t2 - 6] == top
    print(fmt("selftest", r["stat"])); print("selftest OK")
if __name__ == "__main__":
    if "--lutsrc" in sys.argv: LUTSRC = sys.argv[sys.argv.index("--lutsrc") + 1]; assert LUTSRC in ("e1", "e8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    if c == "selftest": selftest()
    elif c == "shape":
        src = sys.argv[2]; base = os.path.basename(src).replace("sched_fixed_", "").replace("sched_", "").replace(".txt", ""); noshape = "--noshape" in sys.argv
        thr = 0 if noshape else opt("--thr", 320); decr = opt("--decr", 30); hcap = opt("--hcap", 32); lead = opt("--lead", 3.0); count = opt("--count", "all"); lutm = opt("--lut", "ceil"); bud = opt("--bud", 800.0); name = f"wv8_{base}_{opt('--tag', 'wv')}"
        P = np.loadtxt(src); _of = sorted(set((P[:, 0] % 10000).astype(int).tolist())); ulp_auto = "2500:0" if bool(np.all(P[:, 0] % 2500 == 0)) else ("10000:" + ",".join(map(str, _of)) if len(_of) <= 8 else "5000:0,500")
        pp = opt("--ulpat", ulp_auto).split(":"); ulpat = (int(pp[0]), tuple(int(v) for v in pp[1].split(",")))
        capunit = opt("--capunit", 1); cap = load_lut(bud, lutm, unit=capunit); r = shape(P, cap, thr, decr, hcap, count, ulpat); st = r["stat"]; st["capunit"] = capunit
        st["lut_eq_col3_src"] = float(np.mean(np.array([SMS[lut_sm(cap, n)] for n in P[:, 1]]) == P[:, 2].astype(int)))   # 與原排程檔第三欄（舊 5 階、線性、600 µs）的一致率：只供參考，新查表下本來就不會一致
        st["lut_eq_col3"] = float(np.mean(r["out"][:, 2] >= np.array([SMS[lut_sm(cap, n)] for n in r["out"][:, 1]])))   # 整形後每列：保留階 ≥ 該列碼塊數查表所需的階（應＝100%）; st["ulpat_auto"] = ulp_auto
        st.update(params=dict(src=os.path.abspath(src), BACKLOG_THR_cb=thr, DECR_THR_slots=decr, HIGH_TIER_CAP=hcap, lead_ms=lead, count=count, lut=lutm, bud_us=bud, ulpat=ulpat, cap=dict(zip(SMS, cap)), cap_src_sm={s: src_sm(s) for s in SMS}, lutsrc=LUTSRC, lutdir=os.path.abspath(E8 if LUTSRC == 'e8' else E1), SMS=SMS, noshape=noshape))
        T = lead_traj(r["R"], lead); st["ai_traj"] = dict(mean_sm=float(T.mean()), transitions_per_s=float(np.count_nonzero(np.diff(T)) / (len(T) * 0.0005)), sm_time_share={s: float((T == s).mean()) for s in SMS})
        print(fmt(name, st))
        if "--dry" not in sys.argv:
            os.makedirs(os.path.join(HERE, "wv"), exist_ok=True); os.makedirs(os.path.join(HERE, "traj"), exist_ok=True); f = os.path.join(HERE, "wv", f"sched_{name}.txt")
            if os.path.exists(f) and "--force" not in sys.argv: sys.exit(f"WVSHAPE_ERROR 已存在 {f}（--force 才覆寫）")
            assert os.path.abspath(f) != os.path.abspath(src) and "m4_1119" not in os.path.abspath(f)
            open(f, "w").write("".join(f"{int(t) * 500} {int(n)} {int(s)}\n" for t, n, s in r["out"])); np.save(os.path.join(HERE, "traj", name + ".npy"), T); json.dump(dict(method="weaver8", SMS=SMS, plan=f, src=os.path.abspath(src), lead_ms=lead, thr=thr, decr=decr, hcap=hcap, ulpat=ulpat), open(os.path.join(HERE, "traj", name + ".json"), "w"), ensure_ascii=False)
            json.dump(st, open(os.path.join(HERE, "wv", name + "_stat.json"), "w"), indent=1, ensure_ascii=False); print("寫出", f, "與 v2/traj/" + name + ".npy"); print("WVSHAPE_OK", name)
    else: print("見檔頭說明")
