#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""estbuild_v3_sp_tdd2.py（12-01 新增，[8a1fe1·c39cc8]；P167 調參前置）：作業 est（單獨每步時間）在「只用 stream＋DDDSUUDDDD＋1201b」下重量。
量法照 P120（estbuild_v2b.py，原檔未動）逐項，只換新設定：
  第一層 holdz:20（tabprobe hold L=20）；實體層＝調整段真實排程 madrid_1201b/sched_tune_median_main_c16.txt（hz/madrid_1201b/…_h20.txt）；
  推論 c16，Σn＝調整段「慢包絡（過去 1000 ms 最大值，08 檔 / P91）」的中位數——P120 舊資料是 288，1201b 重算為 256（inf/tune_median_main_c16_1201b_c16.npz）；
  單一訓練、90 秒；探測走 tabbuild_sp_tdd2.install()（tabprobe_sp_tdd2.sh：全 MPS 0；實體層 −5、推論 −2、訓練 0），名前綴 SP2_ESTB3_。
輸出：jobs/est_v3_sp_tdd2.json（每步毫秒＋三模型每次重訓 est 秒；步數 beam 540、lstm64 240、qoe 60——P149／P154）。不改任何作業檔。拒絕覆寫。
用法：estbuild_v3_sp_tdd2.py build --gpu <UUID> [--dur 90] [--sumn 256] ｜ sim [--out …]
"""
import os, sys, json, time, argparse
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import tabbuild_sp_tdd2 as TBS
TB = TBS.TB
VERSION = "estbuild_v3_sp_tdd2 1.0 (12-01 P167；量法＝estbuild_v2b P120)"; H = 20
TRACE = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/madrid_1201b/sched_tune_median_main_c16.txt"
MODELS = ["beam", "lstm64", "qoe"]; STEPS = {"beam": 540, "lstm64": 240, "qoe": 60}


def build(gpu, dur, sumn, sim, out):
    if not sim and os.environ.get("INFPICK") not in ("batch", "layer"): sys.exit("ESTB3_ERROR INFPICK 必須明給 batch 或 layer")
    if os.path.exists(out): sys.exit(f"ESTB3_ERROR 拒絕覆寫 {out}")
    TBS.install(); ms = {}; rec = {}
    for m in MODELS:
        if sim: ms[m] = {"beam": 180.0, "lstm64": 5.4, "qoe": 13.9}[m]; continue
        r = TB.run_probe(f"ESTB3_h{H}_{m}", "hold", H, 0, 16, sumn, m, 1, gpu, dur, dict(TRACE=TRACE), remeasure=False)
        if r["jobmissing"] or m not in r["ms"]: sys.exit(f"ESTB3_STOP {m} 沒有每步時間（JOBMISSING／OOM）")
        ms[m] = r["ms"][m]; rec[m] = {k: r[k] for k in ("miss", "mean", "p99", "phy", "ms")}
    est = {m: round(STEPS[m] * ms[m] / 1000.0, 4) for m in MODELS}
    meta = dict(builder=VERSION, built=time.strftime("%F %T"), cond=f"holdz:{H}、實體層 {os.path.relpath(TRACE, os.path.dirname(V))}（hz/madrid_1201b/…_h{H}.txt）、推論 c16 Σn {sumn}（1201b 調整段慢包絡中位）、單一訓練、{dur:.0f} 秒、只用 stream（P159）",
                trace=TRACE, sumn=sumn, probe_s=dur, ms_per_step=ms, steps=STEPS, est_s=est, probes=rec, simulated=sim, gpu=gpu or "(sim)", pick=os.environ.get("INFPICK", "(sim)"),
                prio=dict(mps=dict(phy=0, infer=0, train=0), stream=dict(phy=-5, infer=-2, train=0)))
    json.dump(meta, open(out, "w"), indent=1, ensure_ascii=False); print("ESTB3_OK", json.dumps(dict(ms=ms, est=est), ensure_ascii=False), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--gpu", default=""); ap.add_argument("--dur", type=float, default=90.0)
    ap.add_argument("--sumn", type=int, default=256); ap.add_argument("--out", default=os.path.join(V, "jobs", "est_v3_sp_tdd2.json")); A = ap.parse_args()
    if A.cmd == "build":
        if not A.gpu: sys.exit("ESTB3_ERROR build 要 --gpu")
        build(A.gpu, A.dur, A.sumn, False, A.out)
    elif A.cmd == "sim": build("", A.dur, A.sumn, True, A.out)
    else: print(__doc__)
