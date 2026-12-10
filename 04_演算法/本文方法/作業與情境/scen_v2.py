#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scen_v2.py（11-27 階段 1 新增，不改任何既有檔）：v2 新情境的「單一來源」——所有 v2 執行程式（run_v2.sh、各控制器、工作者）
都從這裡取得：流量檔、段別（tune／eval／any）、cell 數 c、每 cell 每 80 ms 的推論筆數 n(t)。決策 P73／P75／P77／P80／P81／P82／P86／P87／P88／P89。

情境（SCEN）：
  {tune,eval}_{busy,median}_main_c16  Madrid Beaver 站 II-816 同一窗複製 16 個同步 cell、位元 ×8（主情境）      c=16，n＝同名 ue_*.npz 的 ue80（每 cell 每 80 ms 不同 UE 數）
  {tune,eval}_{busy,median}_real_c16  Madrid 16 個錯開的 cell、不放大（原量情境）                              c=16，n＝同名 ue_*.npz 的 ue80
  tv28x10_const                       Aerial tv-28 × 10 cell 每 U 時槽固定（壓力情境，P89）；v2/traffic/       c=10，n＝10（3GPP 基準，P87）
  tv28x8_const                        同上 × 8（選用變體）                                                    c=8， n＝10
  tv28x{2,3,4}_const                  madrid_1127b/ 既有的 tv-28 × N（中等滿載）                              c=N， n＝10
  {tune,eval}_{busy,median}_{main,real}_c{4,8}  階段 1b：Madrid c＝4、8（v2/traffic/，mk1127c_v2.py）            c=4／8，n＝同名 ue_*.npz 的 ue80
  {tune,eval}_domino_n10_c16          階段 1b：Domino 補充＝一個使用者×10×16 cell（mkuserload_v2.py；調整池 0419、評估池 0423／0505／0506）  c=16，n＝10
  （domino_shiftL／shiftLE 已於階段 1c 移除）：m4_1119/sched_fixed_shiftL(E).txt；shiftL＝調整段、shiftLE＝評估段   c 必須由 C 指定（無預設），n＝10
段別：檔名含 _tune_ 或為 shiftL → tune；含 _eval_ 或為 shiftLE → eval；其餘（tv28 固定滿載，與日期無關）→ any。
P88 守門（check_stage）：STAGE=tune 不准用 eval 檔、STAGE=eval 不准用 tune 檔；any 兩者都可。只看檔名（決策要求「簡單的檔名檢查」）。
第 2 欄＝等效基準碼塊數（BG1／8448／R0.67；runner 以 --rate 0.67 --maxcw 640 解），第 3 欄＝mkplan2 的 SM 決策（Domino 檔第 3 欄＝mkplan.need，
  即 mkplan2 在 w≡1 下的決策；Domino 的逐時槽碼塊組成無法還原，見 實測_1127_碼塊大小與正式流量.md §4 第 4 點）。

用法：
  scen_v2.py resolve <SCEN> <STAGE> [C]   印出 shell 可 eval 的變數（V2_SCHED 主機路徑、V2_SCHED_REL 相對 slotgc_1121、V2_SEG、V2_C、V2_INF、V2_JOBS、V2_NSRC）
  scen_v2.py mkinf <SCEN> [C]             產生 v2/inf/<SCEN>_c<C>.npz（n80[W,c]、qper_ms、來源說明）；已存在且內容相同則不動，不同就拒絕覆寫
  scen_v2.py list
"""
import os, sys, json, hashlib, numpy as np
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(V); W = os.path.join(os.path.dirname(S), "m4_1119"); MB = os.path.join(S, "madrid_1127b")
PER_MS = 80.0; QPER_MS = 1000.0; N_BASE = 10; NWIN_900S = 11250   # 900 s ÷ 80 ms


def scenarios():
    R = {}
    for seg in ("tune", "eval"):
        for kind in ("busy", "median"):
            for sc in ("main", "real"):
                nm = f"{seg}_{kind}_{sc}_c16"
                R[nm] = dict(sched=os.path.join(MB, f"sched_{nm}.txt"), c_fixed=16, nsrc=("npz", os.path.join(MB, f"ue_{nm}.npz")))
    for seg in ("tune", "eval"):   # 階段 1b：Madrid c＝4、8（mk1127c_v2.py，與 c16 同做法）
        for kind in ("busy", "median"):
            for sc in ("main", "real"):
                for cc in (4, 8):
                    nm = f"{seg}_{kind}_{sc}_c{cc}"
                    R[nm] = dict(sched=os.path.join(V, "traffic", f"sched_{nm}.txt"), c_fixed=cc, nsrc=("npz", os.path.join(V, "traffic", f"ue_{nm}.npz")))
        R[f"{seg}_domino_n10_c16"] = dict(sched=os.path.join(V, "traffic", f"sched_{seg}_domino_n10_c16.txt"), c_fixed=16, nsrc=("const", N_BASE))   # 階段 1b：Domino 一個使用者×n×c（mkuserload_v2.py）
    R["tv28x10_const"] = dict(sched=os.path.join(V, "traffic", "sched_tv28x10_const.txt"), c_fixed=10, nsrc=("const", N_BASE))
    R["tv28x8_const"] = dict(sched=os.path.join(V, "traffic", "sched_tv28x8_const.txt"), c_fixed=8, nsrc=("const", N_BASE))
    for N in (2, 3, 4): R[f"tv28x{N}_const"] = dict(sched=os.path.join(MB, f"sched_tv28x{N}_const.txt"), c_fixed=N, nsrc=("const", N_BASE))
    # 階段 1c（複核第 8 項）：舊的 domino_shiftL／shiftLE（第 3 欄＝舊的 mkplan.need）已移除；Domino 補充只用 {tune,eval}_domino_n10_c16
    return R


def segment(path):
    b = os.path.basename(path)
    if "_eval_" in b or b == "sched_fixed_shiftLE.txt" or b.startswith("sched_eval"): return "eval"
    if "_tune_" in b or b == "sched_fixed_shiftL.txt" or b.startswith("sched_tune"): return "tune"
    return "any"


def check_stage(stage, path):
    seg = segment(path)
    if stage not in ("tune", "eval"): raise SystemExit(f"V2STAGE_ERROR STAGE 必須是 tune 或 eval，目前「{stage}」")
    if seg != "any" and seg != stage: raise SystemExit(f"V2STAGE_ERROR 階段 {stage} 不准用 {seg} 段的流量檔 {os.path.basename(path)}（P88：調整與評估嚴格分開）")
    return seg


def resolve(scen, stage, c=None):
    R = scenarios()
    if scen not in R: raise SystemExit(f"V2SCEN_ERROR 不認得的情境 {scen}；可用：{', '.join(sorted(R))}")
    d = R[scen]; p = d["sched"]
    if not os.path.isfile(p): raise SystemExit(f"V2SCEN_ERROR 流量檔不存在 {p}（tv28x10／x8 先跑 v2/mk1127b_v2.py）")
    seg = check_stage(stage, p)
    if d["c_fixed"] is None:
        if not c: raise SystemExit(f"V2SCEN_ERROR {scen} 的 c 沒有預設，必須以 C 指定（待決定，見檢查清單）")
        c = int(c)
    else:
        if c and int(c) != d["c_fixed"]: raise SystemExit(f"V2SCEN_ERROR {scen} 的流量是 {d['c_fixed']} 個 cell，C={c} 不一致（P73：實體層、推論、訓練同一個 c）")
        c = d["c_fixed"]
    jobs = os.path.join(V, "jobs", f"jobs_c{c}.json")
    return dict(scen=scen, sched=p, sched_rel=os.path.relpath(p, S) if p.startswith(S + os.sep) else None, sched_w=os.path.relpath(p, W) if p.startswith(W + os.sep) else None,
                seg=seg, c=c, inf=os.path.join(V, "inf", f"{scen}_c{c}.npz"), jobs=jobs, nsrc=d["nsrc"])


def n80(d):
    kind, src = d["nsrc"]
    if kind == "npz":
        z = np.load(src); u = z["ue80"].astype(np.int32)
        if u.shape[1] < d["c"]: raise SystemExit(f"V2SCEN_ERROR {src} 只有 {u.shape[1]} 個 cell")
        return u[:, :d["c"]], f"{os.path.relpath(src, S)}:ue80[:, :{d['c']}]"
    return np.full((NWIN_900S, d["c"]), int(src), np.int32), f"const n={src}"


def mkinf(scen, c=None):
    sg = segment(scenarios().get(scen, {}).get("sched", "")); d = resolve(scen, "eval" if sg == "eval" else "tune", c); N, how = n80(d)
    out = d["inf"]; os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = dict(scen=scen, c=d["c"], per_ms=PER_MS, qper_ms=QPER_MS, nsrc=how, sched=os.path.basename(d["sched"]), seg=d["seg"])
    h = hashlib.sha256(N.tobytes() + json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    if os.path.exists(out):
        z = np.load(out, allow_pickle=False)
        if str(z["sha"]) == h: print("MKINF_OK", out, "（已存在且相同）"); return out
        raise SystemExit(f"MKINF_ERROR 拒絕覆寫內容不同的 {out}")
    np.savez(out, n80=N, c=d["c"], per_ms=PER_MS, qper_ms=QPER_MS, meta=json.dumps(meta, ensure_ascii=False), sha=h)
    print("MKINF_OK", out, f"c={d['c']} 視窗 {N.shape[0]} n p50/p90/max {np.percentile(N,50):.0f}/{np.percentile(N,90):.0f}/{N.max()} 每 80 ms 總筆數 平均 {N.sum(1).mean():.1f} 最大 {N.sum(1).max()} 來源 {how}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    if a[0] == "list":
        for k, v in sorted(scenarios().items()): print(k, segment(v["sched"]), v["c_fixed"], v["nsrc"][0], v["sched"], "存在" if os.path.isfile(v["sched"]) else "缺")
    elif a[0] == "resolve":
        d = resolve(a[1], a[2], a[3] if len(a) > 3 and a[3] else None)
        for k, v in (("V2_SCHED", d["sched"]), ("V2_SCHED_REL", d["sched_rel"] or ""), ("V2_SCHED_W", d["sched_w"] or ""), ("V2_SEG", d["seg"]), ("V2_C", d["c"]),
                     ("V2_INF", d["inf"]), ("V2_JOBS", d["jobs"]), ("V2_NSRC", f"{d['nsrc'][0]}:{os.path.basename(str(d['nsrc'][1]))}")): print(f"{k}='{v}'")
    elif a[0] == "mkinf": mkinf(a[1], a[2] if len(a) > 2 else None)
    else: print(__doc__); sys.exit(2)
