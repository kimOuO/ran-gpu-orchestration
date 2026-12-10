#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scen_v3.py（11-30 新增，[8a1fe1·c39cc8]，P150／P151／P153；不改 scen_v2.py 與任何既有檔）：情境的「單一來源」新版。
與 scen_v2.py 的差別只有兩點：
  (1) 多一批 P150 新情境（TDD DDDSUUDDDD、每窗 3600 s、P151 1 小時窗重選日期；mk1201b.py 產生，放在 madrid_1201b/），名字一律加尾碼 _1201b：
        {tune,eval}_{busy,median}_{main,real}_c{16,8,4}_1201b   Madrid II-816；n＝同名 ue_*.npz 的 ue80（每 cell 每 80 ms 不同 UE 數）
            調整段＝2021-04-06（busy 19:22:30、median 16:22:30）；評估段＝eval_busy 2021-04-07 19:22:30、eval_median 2021-04-09 16:22:30
        tv28x{2,3,4,8,10}_const_1201b                         tv-28 × N 固定滿載（新時間軸；與日期無關，段別 any）；n＝10
        {tune,eval}_domino_n10_c16_3600s                        Domino 一個使用者×10×16 cell、3600 s（mkuserload_v3.py；時間軸本來就是 DDDSUUDDDD 的 U 位置）
  (2) 固定 n 的推論計畫長度＝該情境的長度（3600 s 情境 45,000 個 80 ms 視窗；舊情境仍 11,250 個＝900 s）；npz 來源的長度由檔案決定（1201b＝45,000）。
      resolve 多印 V2_DUR（情境長度，秒）與 V2_TDD（DDDSU／DDDSUUDDDD）；執行程式應檢查 DUR ≤ V2_DUR。
舊情境名（scen_v2.py 的全部）原樣保留、指向原檔、結果逐字相同（check 子命令驗證）。

用法（與 scen_v2.py 相同，多一個 check）：
  scen_v3.py resolve <SCEN> <STAGE> [C]   印出 shell 可 eval 的變數（V2_SCHED、V2_SCHED_REL、V2_SCHED_W、V2_SEG、V2_C、V2_INF、V2_JOBS、V2_NSRC、V2_DUR、V2_TDD）
  scen_v3.py mkinf <SCEN> [C]             產生 v2/inf/<SCEN>_c<C>.npz（格式與 scen_v2 相同）；已存在且內容相同則不動，不同就拒絕覆寫
  scen_v3.py list
  scen_v3.py check                        CPU 自我檢查：舊名與 scen_v2 結果相同；新檔時間格點、長度、ue80 長度、推論計畫長度
"""
import os, sys, json, hashlib, numpy as np
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import scen_v2 as S2
S = S2.S; W = S2.W; MB2 = os.path.join(S, "madrid_1201b")
PER_MS = S2.PER_MS; QPER_MS = S2.QPER_MS; N_BASE = S2.N_BASE
SFX = "_1201b"; DUR_NEW = 3600; DUR_OLD = 900


def nwin(dur): return int(round(dur * 1000.0 / PER_MS))   # 900 s → 11250、3600 s → 45000


def scenarios():
    R = {}
    for k, d in S2.scenarios().items(): R[k] = dict(d, dur=DUR_OLD, tdd="DDDSU" if "domino" not in k else "DDDSUUDDDD")
    for seg in ("tune", "eval"):
        for kind in ("busy", "median"):
            for sc in ("main", "real"):
                for cc in (16, 8, 4):
                    b = f"{seg}_{kind}_{sc}_c{cc}"
                    R[b + SFX] = dict(sched=os.path.join(MB2, f"sched_{b}.txt"), c_fixed=cc, nsrc=("npz", os.path.join(MB2, f"ue_{b}.npz")), dur=DUR_NEW, tdd="DDDSUUDDDD")
        b = f"{seg}_domino_n10_c16_3600s"
        R[b] = dict(sched=os.path.join(V, "traffic", f"sched_{b}.txt"), c_fixed=16, nsrc=("const", N_BASE), dur=DUR_NEW, tdd="DDDSUUDDDD")
    for N in (2, 3, 4, 8, 10):
        R[f"tv28x{N}_const{SFX}"] = dict(sched=os.path.join(MB2, f"sched_tv28x{N}_const.txt"), c_fixed=N, nsrc=("const", N_BASE), dur=DUR_NEW, tdd="DDDSUUDDDD")
    return R


segment = S2.segment; check_stage = S2.check_stage


def resolve(scen, stage, c=None):
    R = scenarios()
    if scen not in R: raise SystemExit(f"V2SCEN_ERROR 不認得的情境 {scen}；可用：{', '.join(sorted(R))}")
    d = R[scen]; p = d["sched"]
    if not os.path.isfile(p): raise SystemExit(f"V2SCEN_ERROR 流量檔不存在 {p}（1201b：先跑 mk1201b.py build；domino 3600s：mkuserload_v3.py）")
    seg = check_stage(stage, p)
    if c and int(c) != d["c_fixed"]: raise SystemExit(f"V2SCEN_ERROR {scen} 的流量是 {d['c_fixed']} 個 cell，C={c} 不一致（P73：實體層、推論、訓練同一個 c）")
    c = d["c_fixed"]
    return dict(scen=scen, sched=p, sched_rel=os.path.relpath(p, S) if p.startswith(S + os.sep) else None, sched_w=os.path.relpath(p, W) if p.startswith(W + os.sep) else None,
                seg=seg, c=c, inf=os.path.join(V, "inf", f"{scen}_c{c}.npz"), jobs=os.path.join(V, "jobs", f"jobs_c{c}.json"), nsrc=d["nsrc"], dur=d["dur"], tdd=d["tdd"])


def n80(d):
    kind, src = d["nsrc"]
    if kind == "npz":
        z = np.load(src); u = z["ue80"].astype(np.int32)
        if u.shape[1] < d["c"]: raise SystemExit(f"V2SCEN_ERROR {src} 只有 {u.shape[1]} 個 cell")
        if u.shape[0] < nwin(d["dur"]): raise SystemExit(f"V2SCEN_ERROR {src} 只有 {u.shape[0]} 個 80 ms 視窗，情境長 {d['dur']} s 需要 {nwin(d['dur'])}")
        return u[:, :d["c"]], f"{os.path.relpath(src, S)}:ue80[:, :{d['c']}]"
    return np.full((nwin(d["dur"]), d["c"]), int(src), np.int32), f"const n={src}"


def mkinf(scen, c=None):
    sg = segment(scenarios().get(scen, {}).get("sched", "")); d = resolve(scen, "eval" if sg == "eval" else "tune", c); N, how = n80(d)
    out = d["inf"]; os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = dict(scen=scen, c=d["c"], per_ms=PER_MS, qper_ms=QPER_MS, nsrc=how, sched=os.path.basename(d["sched"]), seg=d["seg"])
    if d["dur"] != DUR_OLD: meta.update(dur_s=d["dur"], tdd=d["tdd"])   # 舊情境的 meta 與 scen_v2 逐字相同（sha 相同 → 既有 inf 檔仍通過）
    h = hashlib.sha256(N.tobytes() + json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    if os.path.exists(out):
        z = np.load(out, allow_pickle=False)
        if str(z["sha"]) == h: print("MKINF_OK", out, "（已存在且相同）"); return out
        raise SystemExit(f"MKINF_ERROR 拒絕覆寫內容不同的 {out}")
    np.savez(out, n80=N, c=d["c"], per_ms=PER_MS, qper_ms=QPER_MS, meta=json.dumps(meta, ensure_ascii=False), sha=h)
    print("MKINF_OK", out, f"c={d['c']} 視窗 {N.shape[0]}（{N.shape[0] * PER_MS / 1000:.0f} s） n p50/p90/max {np.percentile(N,50):.0f}/{np.percentile(N,90):.0f}/{N.max()} 每 80 ms 總筆數 平均 {N.sum(1).mean():.1f} 最大 {N.sum(1).max()} 來源 {how}")
    return out


def u_times_ok(t):
    """DDDSUUDDDD：每 5 ms 的 2000、2500 µs；回傳（全在格點上, 每秒列數上限 400）"""
    t = np.asarray(t, np.int64); return bool(np.all(np.isin(t % 5000, (2000, 2500)))), int(np.bincount(t // 1_000_000).max()) <= 400


def check():
    bad = 0
    def rep(name, ok, info=""):
        nonlocal bad; bad += not ok; print("✓" if ok else "✗", name, info)
    R2 = S2.scenarios(); R3 = scenarios()
    rep("舊情境名全部保留", set(R2) <= set(R3), f"{len(R2)} 個")
    for k in sorted(R2):
        if not os.path.isfile(R2[k]["sched"]): continue
        seg = segment(R2[k]["sched"]); st = "eval" if seg == "eval" else "tune"; a = S2.resolve(k, st); b = resolve(k, st)
        same = all(a[x] == b[x] for x in a); Na, ha = S2.n80(a); Nb, hb = n80(b)
        rep(f"[舊] {k} resolve 與推論計畫與 scen_v2 相同", same and ha == hb and np.array_equal(Na, Nb), f"視窗 {Nb.shape[0]}")
    for k in sorted(set(R3) - set(R2)):
        d = R3[k]
        if not os.path.isfile(d["sched"]): print("  略過（檔案未產生）", k, d["sched"]); continue
        st = "eval" if segment(d["sched"]) == "eval" else "tune"; r = resolve(k, st); N, how = n80(r)
        P = np.loadtxt(d["sched"], dtype=np.int64, usecols=(0,)); g, rate = u_times_ok(P)
        rep(f"[新] {k} U 時槽只在每 5 ms 的 2000／2500 µs、每秒 ≤400", g and rate, f"列數 {len(P)} 最後 {P[-1] / 1e6:.3f} s")
        rep(f"[新] {k} 檔長 ≤ {d['dur']} s 且 > {d['dur'] - 1} s", d["dur"] - 1 < P[-1] / 1e6 < d["dur"], f"{P[-1] / 1e6:.4f}")
        rep(f"[新] {k} 推論計畫長度＝{nwin(d['dur'])} 視窗（{d['dur']} s）", N.shape == (nwin(d["dur"]), r["c"]), f"{N.shape} 來源 {how}")
        if d["nsrc"][0] == "npz":
            z = np.load(d["nsrc"][1]); t = z["time_us"]
            rep(f"[新] {k} npz time_us＝5000·(j//2)+2000+500·(j%2)、長 {400 * d['dur']}", len(t) == 400 * d["dur"] and np.array_equal(t, 5000 * (np.arange(len(t)) // 2) + 2000 + 500 * (np.arange(len(t)) % 2)))
        try: resolve(k, "eval" if st == "tune" else "tune"); rep(f"[新] {k} P88 段別守門", segment(d["sched"]) == "any")
        except SystemExit: rep(f"[新] {k} P88 段別守門（{st} 段檔不准給另一段）", True)
    print("SCEN3_CHECK", "ALL_OK" if bad == 0 else f"FAIL {bad}"); return bad == 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    if a[0] == "list":
        for k, v in sorted(scenarios().items()): print(k, segment(v["sched"]), v["c_fixed"], v["nsrc"][0], v["dur"], v["tdd"], v["sched"], "存在" if os.path.isfile(v["sched"]) else "缺")
    elif a[0] == "resolve":
        d = resolve(a[1], a[2], a[3] if len(a) > 3 and a[3] else None)
        for k, v in (("V2_SCHED", d["sched"]), ("V2_SCHED_REL", d["sched_rel"] or ""), ("V2_SCHED_W", d["sched_w"] or ""), ("V2_SEG", d["seg"]), ("V2_C", d["c"]),
                     ("V2_INF", d["inf"]), ("V2_JOBS", d["jobs"]), ("V2_NSRC", f"{d['nsrc'][0]}:{os.path.basename(str(d['nsrc'][1]))}"), ("V2_DUR", d["dur"]), ("V2_TDD", d["tdd"])): print(f"{k}='{v}'")
    elif a[0] == "mkinf": mkinf(a[1], a[2] if len(a) > 2 else None)
    elif a[0] == "check": sys.exit(0 if check() else 1)
    else: print(__doc__); sys.exit(2)
