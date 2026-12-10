# probe_p199_v1.py（12-03 新增，[8a1fe1·c39cc8]；P195 第 3、4 項 → P199）：
#   A：Q2 混合作業 Σ1/C 驗證——與建表相同的探測（tabprobe_sp_tdd2.sh，iso 固定負載、60 s、P119 邊界 180 s 重量、P116 啟動當掉重試），只把同跑組合換成混合模型。
#   B：表 B 在 MICRO=4 下抽格重量——探測改 tabprobe_sp_tdd2_mb.sh（TP_WORKER=w_v2_sp_mb.py、TP_MICRO=4，只 beam 切），每格照 tabbuild_v2._search 的搜尋（先試上界 16，再二分）。
#   判準與建表相同：推論 miss ≤ 1% 且無 JOBMISSING。輸出 jsonl（每次探測一行）＋摘要 json。不改任何既有檔。
import sys, os, json, time
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.dont_write_bytecode = True
import tabbuild_sp_tdd2 as TS
TS.install(); TB = TS.TB; ST3 = TS.ST3
CB = {L: cb for cb, L in ST3.LOADS}; RAW = json.load(open(os.path.join(V, "tab/tab_W2_sp_tdd2_c16_raw.json")))
mode, gpu, outp = sys.argv[1], sys.argv[2], sys.argv[3]
PROBE = os.path.join(V, "tabprobe_sp_tdd2.sh" if mode == "A" else "tabprobe_sp_tdd2_mb.sh")
XENV = {} if mode == "A" else dict(TP_WORKER="w_v2_sp_mb.py", TP_MICRO="4")
def r1(name, direction, L, cb, c, s, mspec, k, gpu, dur, extra_env=None):
    env = dict(os.environ, GPU_UUID=gpu, **XENV, **(extra_env or {})); cmd = [PROBE, name, direction, str(L), str(cb), str(c), str(s), mspec, str(k), str(int(dur))]
    import subprocess
    out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout.strip().splitlines()
    to = any("TIMEOUT" in l for l in out); last = next((l for l in reversed(out) if l.startswith("TABPROBE ")), "TABPROBE ? ABORT 沒有輸出")
    if to: last += " TIMEOUT"
    return TB.parse_probe(last)
TB._run_probe1 = r1
lg = open(outp[:-5] + "_probes.jsonl", "a"); SUM = dict(mode=mode, gpu=gpu, start=time.strftime("%F %T"), rows=[])
def probe(nm, L, s, mspec, k):
    r = TB.run_probe(nm, "iso", L, CB[L], 16, s, mspec, k, gpu, 60.0)
    ok = r["miss"] is not None and r["miss"] <= 0.01 and not r["jobmissing"]
    x = dict(t=time.strftime("%F %T"), name=nm, L=L, s=s, mspec=mspec, k=k, ok=ok, **{f: r.get(f) for f in ("miss", "mean", "p99", "phy", "ms", "jobmissing", "remeasured180", "retried")})
    lg.write(json.dumps(x, ensure_ascii=False) + "\n"); lg.flush(); print("P199", mode, nm, "miss", r["miss"], "ok", ok, flush=True); return ok, x
if mode == "A":
    COMBOS = [(16, 288, {"beam": 6, "qoe": 1}), (16, 288, {"beam": 8, "qoe": 1}), (16, 288, {"beam": 8, "qoe": 2}), (16, 288, {"beam": 8, "qoe": 3}),
              (16, 288, {"beam": 5, "lstm64": 4, "qoe": 1}),
              (32, 288, {"beam": 3, "qoe": 2}), (32, 288, {"beam": 5, "qoe": 2}), (32, 288, {"beam": 7, "qoe": 2}), (32, 288, {"beam": 7, "qoe": 3}),
              (16, 224, {"beam": 8, "qoe": 3}), (16, 224, {"beam": 12, "qoe": 3}), (16, 224, {"beam": 8, "qoe": 5})]
    for L, s, mix in COMBOS:
        sig = sum(n / max(RAW[f"{m}|{L}|{s}"], 1) for m, n in mix.items()); sat = [m for m in mix if RAW[f"{m}|{L}|{s}"] >= 16]
        spec = ",".join(f"{m}:{n}" for m, n in mix.items()); k = sum(mix.values())
        ok, x = probe(f"P199A_L{L}_s{s}_" + "_".join(f"{m}{n}" for m, n in mix.items()), L, s, spec, k)
        x.update(sigma=round(sig, 3), C={m: RAW[f"{m}|{L}|{s}"] for m in mix}, saturated=sat); SUM["rows"].append(x)
        json.dump(SUM, open(outp, "w"), ensure_ascii=False, indent=1)
else:
    CELLS = [(16, 288), (16, 368), (32, 288), (48, 224), (48, 288), (64, 160)]
    for L, s in CELLS:
        ub = 16; tried = []
        def run(k):
            ok, x = probe(f"P199B_beam_L{L}_s{s}_k{k}_m4", L, s, "beam", k) if k > 0 else (True, None); tried.append((k, ok, x and x["miss"])); return ok
        lo, hi = 0, ub
        if run(ub): lo = ub
        else: hi = ub - 1
        while lo < hi:
            k = (lo + hi + 1) // 2
            if run(k): lo = k
            else: hi = k - 1
        orig = RAW[f"beam|{L}|{s}"]; SUM["rows"].append(dict(L=L, s=s, C_orig=orig, C_m4=lo, tried=tried))
        json.dump(SUM, open(outp, "w"), ensure_ascii=False, indent=1)
SUM["end"] = time.strftime("%F %T"); json.dump(SUM, open(outp, "w"), ensure_ascii=False, indent=1); print("P199_DONE", mode, flush=True)
