#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tabbuild_sp_tdd2.py（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」）：tabbuild_tdd2.py（md5 32d452d71e87215aa802d466ffc4428b）的複本，以 scratchpad/mk_tbsp.py 產生，原檔未動（卡 1 鏈在用）。差別：
  (a) 探測改呼叫 tabprobe_sp_tdd2.sh（全 MPS 0；實體層 −5、推論 stream −2、訓練 0；工作者 w_v2_sp.py／w_v8_sp.py），探測名前綴 SP2_（不蓋 TD2_ 舊設定的證據）；
  (b) 表的 _meta 記 mps_priority＝全 0、stream_priority＝{phy −5, infer −2, train 0}、prio_scheme＝stream_only_P159（run_v3e.sh 據此判斷是不是新設定量的表）；
  (c) build8：TP_WORKER 預設 w_v8_sp.py；基底表（--base）必須是 prio_scheme＝stream_only_P159；
  (d) wrap mudibuild_v2.py：跑完後把輸出表 meta 的 mps_priority（mudibuild 寫死 0/0/1）改成新設定並加 stream_priority／prio_scheme（只改本次新產生的檔）。
以下為 tabbuild_tdd2.py 原說明：
tabbuild_tdd2.py（11-30 新增，[8a1fe1·c39cc8]，P150；不改 tabbuild_v2.py／tabbuild_v8.py／capbuild_v2.py 等任何既有檔）：建表與其他剖析程式的 DDDSUUDDDD 版入口。
做法：import tabbuild_v2（搜尋、P119 邊界重量、P116 啟動當掉重量的邏輯全部照用），只換兩樣：
  (1) TB.ST＝scen_tab_v3（同一組 LOADS／KEYS；固定負載檔改為 traffic/sched_tabfix_f<cb>_l<L>_tdd2.txt，每 5 ms 的 2000／2500 µs 兩個 U 時槽）；
  (2) TB._run_probe1 改呼叫 tabprobe_tdd2.sh（tabprobe_v2.sh 的複本，只差讀 _tdd2 檔、hold 讀 mkplanz_v3 的 hz/<目錄>/ 檔、可選 w_v8.py）。
子命令：
  plan|build|sim|check …          與 tabbuild_v2.py 相同的參數（--dir --c --models --gpu --out --dur --cache）；表的 _meta 多記 tdd、builder＝本檔
  build8 --gpu <卡 2> --base <新 TDD 下量的 tab_W2_c16.json> --out <表.json> [--dur 60]
                                   tabbuild_v8.py 的 40／72／80 階補量（搜尋與上下界規則逐字相同），差別：固定負載用 _tdd2 檔、探測用 tabprobe_tdd2.sh＋TP_WORKER=w_v8.py、
                                   基底表必須以 --base 指定（舊 tab_W2_c16 是 2.5 ms 間隔量的，不能當新 TDD 的上一階；拒絕用 tab/tab_W2_c16.json）
  wrap <剖析程式.py> [參數…]        以同樣的替換執行其他只經 TB.run_probe 探測的程式（capbuild_v2.py、estbuild_v2.py、mudibuild_v2.py）；
                                   corunbuild_v2.py／estbuild_v2b.py 另外自己組 hz 路徑或寫死舊 TRACE，不在此列（拒跑）。
"""
import os, sys, json, time, copy, argparse, runpy, subprocess
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import scen_tab_v3 as ST3
import tabbuild_v2 as TB
VERSION = "tabbuild_sp_tdd2 1.0 (12-01 P159 只用 stream；由 tabbuild_tdd2 1.0；邏輯＝" + TB.VERSION + ")"; CARD2 = "GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84"
PROBE = os.path.join(V, "tabprobe_sp_tdd2.sh"); WRAP_OK = ("capbuild_v2.py", "estbuild_v2.py", "mudibuild_v2.py")


def _run_probe1_tdd2(name, direction, L, cb, c, s, mspec, k, gpu, dur, extra_env=None):
    name = name if name.startswith("SP2_") else "SP2_" + name   # 輸出檔名加前綴 SP2_（P159），不覆蓋舊表／TD2_ 探測的 v2/out/<名>_* 證據
    env = dict(os.environ, GPU_UUID=gpu, **(extra_env or {})); cmd = [PROBE, name, direction, str(L), str(cb), str(c), str(s), mspec, str(k), str(int(dur))]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout.strip().splitlines()
    to = any("TIMEOUT" in l for l in out); last = next((l for l in reversed(out) if l.startswith("TABPROBE ")), "TABPROBE ? ABORT 沒有輸出")
    if to: last += " TIMEOUT"
    return TB.parse_probe(last)


def install():
    TB.ST = ST3; TB._run_probe1 = _run_probe1_tdd2; TB.VERSION = VERSION
    sys.modules["scen_tab_v2"] = ST3   # 之後被 wrap 執行的程式 `import scen_tab_v2 as ST` 拿到的是 v3


def main_v2(argv):   # 與 tabbuild_v2.py 的 __main__ 逐行相同（只多 tdd 標記）
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("args", nargs="*"); ap.add_argument("--dir", default="iso", choices=["iso", "none"]); ap.add_argument("--c", type=int, default=16)
    ap.add_argument("--models", default="beam,lstm64,qoe"); ap.add_argument("--gpu", default=""); ap.add_argument("--out", default=""); ap.add_argument("--dur", type=float, default=60.0)
    ap.add_argument("--cache", default=""); A = ap.parse_args(argv); models = A.models.split(",")
    if A.cmd == "plan":
        cs = TB.cells(A.dir, A.c, models); print(f"TABPLAN(tdd2) dir={A.dir} c={A.c} 格數 {len(cs)}"); [print(" ", x, os.path.basename(ST3.fname(x[2], x[1] if A.dir == "iso" else 64))) for x in cs[:8]]
    elif A.cmd in ("build", "sim"):
        if not A.out: sys.exit("TABBUILD_ERROR 要 --out")
        if A.cmd == "build" and not A.gpu: sys.exit("TABBUILD_ERROR build 要 --gpu（必填）")
        if os.path.exists(A.out): sys.exit(f"TABBUILD_ERROR 拒絕覆寫 {A.out}")
        if A.cache and A.cmd == "build": sys.exit("TABBUILD_ERROR tdd2 不准拿舊探測紀錄當快取（舊紀錄是 2.5 ms 間隔量的）")
        raw = A.out[:-5] + "_raw.json"; lgp = A.out[:-5] + "_probes.jsonl"
        if A.cmd == "build": TB.load_cache([lgp])
        lg = open(lgp, "a")
        T, RAW, n = TB.search(A.dir, A.c, models, TB.probe_sim if A.cmd == "sim" else TB.probe_real, A.gpu, A.dur, lg)
        M = TB.meta(A.dir, A.c, models, A.gpu or "(sim)", A.dur, raw, n, A.cmd == "sim"); M.update(mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159", tdd=ST3.TDD, loads_files=[os.path.basename(ST3.fname(cb, L)) for cb, L in ST3.LOADS])
        TB.write(T, RAW, M, A.out)
    elif A.cmd == "check": sys.exit(0 if TB.check(*A.args[:2]) else 1)
    else: print(__doc__)


def main_v8(argv):   # tabbuild_v8.py 的 __main__，搜尋規則逐字相同
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--gpu", default=""); ap.add_argument("--base", default=""); ap.add_argument("--out", default=""); ap.add_argument("--dur", type=float, default=60.0)
    ap.add_argument("--sim", action="store_true"); A = ap.parse_args(argv)
    NEW = [(416, 40), (640, 72), (640, 80)]; UPPER = {40: 32, 72: 64, 80: 72}; LOWER = {40: 48}
    if not A.sim and A.gpu != CARD2: sys.exit("TABBUILD8_ERROR 只准卡 2")
    if not A.out or os.path.exists(A.out): sys.exit(f"TABBUILD8_ERROR 要 --out 且不准覆寫（{A.out}）")
    if not A.base or os.path.abspath(A.base) == os.path.join(V, "tab", "tab_W2_c16.json"): sys.exit("TABBUILD8_ERROR 要 --base＝新 TDD 下量的 tab_W2_c16 表（舊表是 2.5 ms 間隔量的）")
    BT = json.load(open(A.base))
    if BT.get("_meta", {}).get("tdd") != ST3.TDD and not A.sim: sys.exit(f"TABBUILD8_ERROR 基底表 _meta.tdd 不是 {ST3.TDD}（不是 tabbuild_tdd2 量的）")
    if BT.get("_meta", {}).get("prio_scheme") != "stream_only_P159" and not A.sim: sys.exit("TABBUILD8_ERROR 基底表不是只用 stream（P159）量的（_meta.prio_scheme≠stream_only_P159）")
    BR = json.load(open(BT["_meta"]["raw"] if "raw" in BT.get("_meta", {}) else A.base[:-5] + "_raw.json")); RAW = {}
    for kk, v in BR.items(): m, L, s = kk.split("|"); RAW[(m, int(L), int(s))] = int(v)
    c = 16; models = ["beam", "lstm64", "qoe"]; keys = ST3.KEYS[c]
    for cb, L in NEW: ST3.sched(cb, L)   # 新 TDD 的固定負載檔（已存在且相同就不動）
    os.environ.setdefault("TP_WORKER", "w_v8_sp.py")
    lgp = A.out[:-5] + "_probes.jsonl"; TB.load_cache([lgp]); lg = open(lgp, "a"); T = {m: {} for m in models}; n_probe = 0
    for m in models:
        for cb, L in NEW:
            T[m][str(L)] = {}; prevL = UPPER[L]
            for s in keys:
                ub = min(c, RAW[(m, prevL, s)]); sp = [x for x in keys if x < s]
                if sp: ub = min(ub, RAW[(m, L, sp[-1])])
                def run(k):
                    nonlocal n_probe
                    nm = f"TBT8_iso_c{c}_{m}_L{L}_s{s}_k{k}"
                    r = TB.probe_sim(nm, "iso", L, cb, c, s, m, k, A.gpu, A.dur) if A.sim else TB.run_probe(nm, "iso", L, cb, c, s, m, k, A.gpu, A.dur); n_probe += 1
                    ok = r["miss"] is not None and r["miss"] <= TB.THR and not r["jobmissing"]
                    lg.write(json.dumps(dict(t=time.strftime("%F %T"), name=nm, model=m, L=L, s=s, k=k, ok=ok, **r), ensure_ascii=False) + "\n"); lg.flush(); return ok
                lo0 = min(RAW[(m, LOWER[L], s)], ub) if L in LOWER else 0
                lo, hi = lo0, ub
                if ub > lo0 and run(ub): lo = ub
                elif ub == lo0: pass
                else: hi = ub - 1
                while lo < hi:
                    k = (lo + hi + 1) // 2
                    if run(k): lo = k
                    else: hi = k - 1
                RAW[(m, L, s)] = lo; T[m][str(L)][str(s)] = max(lo, 1)
        T[m]["84"] = {str(s): 1 for s in keys}
        for s in keys: RAW[(m, 84, s)] = 0
    OUT = copy.deepcopy(BT)
    for m in models: OUT[m].update(T[m])
    M = OUT["_meta"]; M.update(kind="tab_W2v8", base=A.base, built_v8=time.strftime("%F %T"), builder_v8=VERSION, gpu_v8=A.gpu or "(sim)", n_probe_v8=n_probe, p119_stats_v8=dict(TB.STATS), tdd=ST3.TDD,
        loads=M["loads"] + [dict(cb=cb, L=L) for cb, L in NEW] + [dict(cb=None, L=84, note="AI 側 0 SM，無法探測；原始值 0、表值 1")], raw=A.out[:-5] + "_raw.json", simulated_v8=A.sim, mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159")
    json.dump(OUT, open(A.out, "w"), indent=1, ensure_ascii=False)
    json.dump({f"{m}|{L}|{s}": v for (m, L, s), v in RAW.items()}, open(M["raw"], "w"), indent=1)
    print("TABBUILD8_SP_TDD2_OK", A.out, "探測", n_probe, "輪")


if __name__ == "__main__":
    install(); a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    if a[0] == "build8": main_v8(a)
    elif a[0] == "wrap":
        if len(a) < 2 or os.path.basename(a[1]) not in WRAP_OK: sys.exit(f"TABBUILD_SP_TDD2_ERROR wrap 只接受 {WRAP_OK}")
        sys.argv = [os.path.join(V, os.path.basename(a[1]))] + a[2:]; t_w = time.time(); wo = a[a.index("--out") + 1] if "--out" in a else None
        try: runpy.run_path(sys.argv[0], run_name="__main__")
        finally:   # (d) mudibuild 的 meta 寫死舊優先權 → 只改本次新產生的輸出
            if os.path.basename(a[1]) == "mudibuild_v2.py" and wo and os.path.exists(wo) and os.path.getmtime(wo) >= t_w:
                MT = json.load(open(wo)); MT.setdefault("meta", {}).update(mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159", builder_sp=VERSION, probe_script=os.path.basename(PROBE))
                json.dump(MT, open(wo, "w"), indent=1, ensure_ascii=False); print("TABBUILD_SP_TDD2 mudibuild meta 已改為只用 stream（P159）", wo)
    else: main_v2(a)
