#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkjobs_v3d（12-01，mkjobs_v3b.py 的複本，原檔未動）：多 --est 覆寫（例 beam=23.1,lstm64=0.74,qoe=0.49：c4 條件下實測每步時間×步數，V3BSMK 輪），
覆寫記在 est_src 欄、檔名多 _e<模型字首><秒>；--est 在 --steps 之後套用。其餘同 mkjobs_v3b：
mkjobs_v3b（11-30 23:3x，P154；mkjobs_v3.py 的複本，原檔未動）：多 --steps 覆寫（例 qoe=60：QoE 依單一 cell 資料量，dataset.npz 每 cell 118–119 視窗 ×5% → 1 步／回合 ×60），
est 依步數等比例換算（est×新步數÷base 步數），覆寫記在 steps_src 欄；檔名多 _<模型字首><步數>（例 _qs60）。其餘同 mkjobs_v3：
mkjobs_v3（11-30 新增，[8a1fe1·c39cc8]；P147 定期重訓、P149 步數規則）：定期到達的訓練作業檔。不改 mkjobs_v2.py 與任何既有作業檔。
每個 (cell c, 模型 m) 每隔 T_m 重訓一次：第一次到達＝U(0, T_m)（--seed 決定，每個 (c, m) 各抽一次，各 cell 錯開）；之後每 T_m 一次；
期限＝到達＋T_m（隱含期限＝下一次重訓前，Liu & Layland／LOS）；只產生到達 < DUR 的實例（期限可超過 DUR，摘要會分開算）。
--sync：所有起點＝0（同步釋放，壓力情境；Davis & Burns 仿照）。
每次重訓的步數、est、ws、wo、w 照抄 --base（預設 jobs/jobs_c16_f05.json，P149 f＝5%：beam 540、lstm64 240、qoe 180）同模型的值；--f 只用來核對 base 的 f149.f。
jid＝<模型><cell>_k<第幾次>（例 beam3_k2）；chain＝<模型><cell>（ctl_v3 --chain 1 時同 chain 依序）；k、T、cell 另成欄位；ord＝依 (arr, cell, 模型) 排序後的位置。
用法：python3 mkjobs_v3.py --T beam=150,lstm64=60,qoe=60 [--c 16] [--dur 3600] [--seed 1 | --sync] [--base …] [--models beam,lstm64,qoe] [--name …]
輸出 jobs/jobs_c<c>_f<ff>_per_<T 字串>_D<dur>_<s<seed>|sync>.json；已存在且相同就不動，不同就拒絕覆寫。印出每模型的實例數與 ρ（單獨跑秒數需求／秒）。"""
import os, sys, json, argparse, math, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--T", required=True, help="各模型週期（秒），例 beam=150,lstm64=60,qoe=60")
ap.add_argument("--c", type=int, default=16); ap.add_argument("--dur", type=float, default=3600.0)
ap.add_argument("--seed", type=int, default=None); ap.add_argument("--sync", action="store_true")
ap.add_argument("--base", default=os.path.join(H, "jobs", "jobs_c16_f05.json")); ap.add_argument("--f", type=float, default=0.05)
ap.add_argument("--steps", default=""); ap.add_argument("--est", default=""); ap.add_argument("--estsrc", default=""); ap.add_argument("--models", default="beam,lstm64,qoe"); ap.add_argument("--name", default="")
A = ap.parse_args()
if A.sync == (A.seed is not None): sys.exit("MKJOBS3_ERROR 必須二選一：--seed N（錯開）或 --sync（同步釋放）")
T = {}
for kv in A.T.split(","):
    k, v = kv.split("="); T[k.strip()] = float(v)
MODELS = [m for m in A.models.split(",") if m]
if set(MODELS) - set(T): sys.exit(f"MKJOBS3_ERROR --T 缺模型 {sorted(set(MODELS) - set(T))}")
if any(T[m] <= 0 for m in MODELS): sys.exit("MKJOBS3_ERROR 週期必須 > 0")
B = json.load(open(A.base)); proto = {}
KEEP = ("model", "steps", "est", "ws", "wo", "w")
for j in B:
    if j["model"] not in MODELS: continue
    v = {k: j[k] for k in KEEP}
    if j["model"] in proto and proto[j["model"]] != v: sys.exit(f"MKJOBS3_ERROR base 內 {j['model']} 的欄位不一致")
    proto[j["model"]] = v
    fb = (j.get("f149") or {}).get("f")
    if fb is not None and abs(fb - A.f) > 1e-9: sys.exit(f"MKJOBS3_ERROR base 的 f149.f＝{fb} 與 --f {A.f} 不符")
if set(MODELS) - set(proto): sys.exit(f"MKJOBS3_ERROR base 沒有模型 {sorted(set(MODELS) - set(proto))}")
SO = {}
for kv in [x for x in A.steps.split(",") if x]:
    k, v = kv.split("="); k = k.strip(); v = int(v)
    if k not in proto: sys.exit(f"MKJOBS3_ERROR --steps 的模型 {k} 不在 --models")
    b = proto[k]; proto[k] = dict(b, steps=v, est=round(b["est"] * v / b["steps"], 4)); SO[k] = dict(base_steps=b["steps"], base_est=b["est"], steps=v, rule="est=base_est*steps/base_steps")
EO = {}
for kv in [x for x in A.est.split(",") if x]:
    k, v = kv.split("="); k = k.strip()
    if k not in proto: sys.exit(f"MKJOBS3_ERROR --est 的模型 {k} 不在 --models")
    EO[k] = dict(base_est=proto[k]["est"], est=float(v), src=A.estsrc); proto[k] = dict(proto[k], est=float(v))
rng = np.random.default_rng(A.seed if A.seed is not None else 0)
out = []
for cell in range(A.c):   # 抽樣順序固定：cell 由小到大、模型依 --models 順序，各抽一次起點
    for m in MODELS:
        off = 0.0 if A.sync else float(rng.uniform(0.0, T[m]))
        k = 0
        while off + k * T[m] < A.dur:
            arr = round(off + k * T[m], 3)
            d = dict(jid=f"{m}{cell}_k{k}", **proto[m], **({"steps_src": SO[m]} if m in SO else {}), **({"est_src": EO[m]} if m in EO else {}), arr=arr, deadline=round(arr + T[m], 3), cell=cell, k=k, chain=f"{m}{cell}", T=T[m], offset=round(off, 3))
            out.append(d); k += 1
out.sort(key=lambda j: (j["arr"], j["cell"], MODELS.index(j["model"])))
for i, j in enumerate(out): j["ord"] = i
src = dict(gen="mkjobs_v3d.py", steps_override=SO, est_override=EO, base=os.path.relpath(A.base, H), f=A.f, T=T, c=A.c, dur=A.dur, seed=A.seed, sync=A.sync, models=MODELS)
for j in out: j["src"] = src
ts = "_".join(f"{m[0] if m != 'lstm64' else 'l'}{T[m]:g}" for m in MODELS)
name = A.name or f"jobs_c{A.c}_f{int(round(A.f * 100)):02d}_per_{ts}_D{A.dur:g}" + "".join(f"_{m[0] if m != 'lstm64' else 'l'}s{SO[m]['steps']}" for m in MODELS if m in SO) + ("_e" + "_".join(f"{m[0] if m != 'lstm64' else 'l'}{EO[m]['est']:g}" for m in MODELS if m in EO) if EO else "") + f"_{'sync' if A.sync else 's' + str(A.seed)}.json"
f = os.path.join(H, "jobs", name); txt = json.dumps(out, ensure_ascii=False, indent=0)
n = collections.Counter(j["model"] for j in out); due = collections.Counter(j["model"] for j in out if j["deadline"] <= A.dur)
rho = {m: A.c * proto[m]["est"] / T[m] for m in MODELS}
info = f"{len(out)} 個 實例 {dict(n)} 期限落在 DUR 內 {dict(due)} 步數 { {m: proto[m]['steps'] for m in MODELS} } est { {m: proto[m]['est'] for m in MODELS} } ρ(單獨跑秒/秒) { {m: round(v, 3) for m, v in rho.items()} } 合計 {sum(rho.values()):.3f}"
if os.path.exists(f):
    if open(f).read() == txt: print("MKJOBS3_OK", f, "（已存在且相同）", info); sys.exit(0)
    sys.exit(f"MKJOBS3_ERROR 拒絕覆寫內容不同的 {f}")
open(f, "w").write(txt); print("MKJOBS3_OK", f, info)
