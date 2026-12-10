#!/usr/bin/env python3
"""mkfix_v1.py（12-09 新增，[8a1fe1·c39cc8]；P225）：產生「每時槽固定 R 個 SM」的 st1 型軌跡，讓 static:R 能走 traj:st1_* 路徑以便搭 MICRO=4（run_v3ec.sh 第 139 行限制）。
不改原檔。時間軸、碼塊欄、src 都取自基準軌跡 st1_tune_median_main_c16_t1；只把 R 全部換成固定值。用法：mkfix_v1.py <R> <name>"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R0, name = int(sys.argv[1]), sys.argv[2]
assert name.startswith("st1_") and not os.path.exists(f"{HERE}/traj/{name}.npy") and R0 in (16, 24, 32, 48, 64)
bj = json.load(open(f"{HERE}/traj/st1_tune_median_main_c16_t1.json")); B = np.load(f"{HERE}/traj/st1_tune_median_main_c16_t1.npy")
F = np.full_like(B, R0); P = np.loadtxt(bj["plan"]); plan = f"{HERE}/st/sched_{name}.txt"
open(plan, "w").write("".join(f"{int(t)} {int(c)} {R0}\n" for t, c in zip(P[:, 0], P[:, 1])))
np.save(f"{HERE}/traj/{name}.npy", F)
st = dict(method="mkfix_v1", rule=f"R[i]={R0}（固定）", tail_slots=1, slot_ms=0.5, lead_ms=0.0, src=bj["src"], base=f"{HERE}/traj/st1_tune_median_main_c16_t1.json", plan=plan,
          mean_sm=float(R0), mean_sm_slots=float(R0), reconfigs=0, reconfig_per_s=0.0, under_need_ratio=None, dist={str(R0): 1.0}, dist_slots={str(R0): 1.0},
          need_mean=bj["need_mean"], grid_len=bj["grid_len"], npy_len=len(F), phy_slots=len(P))
json.dump(st, open(f"{HERE}/traj/{name}.json", "w"), ensure_ascii=False, indent=1); print("MKFIX_OK", name, len(F), len(P))
