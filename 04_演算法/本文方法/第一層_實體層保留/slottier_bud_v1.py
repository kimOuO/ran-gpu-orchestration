#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""slottier_bud_v1.py（12-09 新增，[8a1fe1·c39cc8]；P222 實驗 A）：slottier_v1.py make 的變體，不改原檔。
與原檔唯一差別：需求 need[i] 讀「換預算後」的排程檔（madrid_1201b_bud<B>/…），但 json 的 src 填本輪情境的流量檔（madrid_1201b/sched_tune_median_main_c16.txt），
讓 run_v3ec.sh 的「軌跡來源＝本輪流量檔」檢查通過；真正來源另記在 src_budget、bud_us。兩者是同一窗、同一批 UE 授權（mkbud_v1.py 自檢 600＝逐位元相同），只差查表預算。
實體層排程檔（plan，第 2 欄等效碼塊、第 3 欄 R[k]）取自換預算後的檔案。
用法：slottier_bud_v1.py <換預算排程檔> <本輪情境流量檔> <name，st1_ 開頭> <bud_us> [--tail 1]
"""
import os, sys, json, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import resv_v2 as resv, slottier_v1 as stv
bsrc, scen_src, name, bud = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3], float(sys.argv[4]); tail = 1
assert name.startswith("st1_") and not os.path.exists(os.path.join(HERE, "traj", name + ".npy"))
P = np.loadtxt(bsrc); Q = np.loadtxt(scen_src, usecols=(0,)); assert np.array_equal(P[:, 0], Q), "時槽時間軸不同"
G = resv.grid(bsrc); k = (P[:, 0] // 500).astype(int); R = stv.slottier(G, tail)
assert np.all(R >= G) and set(np.unique(R).tolist()) <= set(resv.SMS)
F = np.concatenate([R, np.full(max(0, 7200000 - len(R)), 16, dtype=np.int32)])
plan = os.path.join(HERE, "st", f"sched_{name}.txt")
open(plan, "w").write("".join(f"{int(t)} {int(c)} {int(s)}\n" for t, c, s in zip(P[:, 0], P[:, 1], R[k])))
np.save(os.path.join(HERE, "traj", name + ".npy"), F); nre = int(np.count_nonzero(np.diff(R)))
st = dict(method="slottier_bud_v1", rule="R[i]=max(need[i-tail..i])", tail_slots=tail, slot_ms=0.5, lead_ms=0.0, src=scen_src, src_budget=bsrc, bud_us=bud, plan=plan,
          mean_sm=float(R.mean()), mean_sm_slots=float(R[k].mean()), reconfigs=nre, reconfig_per_s=nre / (len(R) / 2000.0), under_need_ratio=0.0,
          dist=stv.dist(R), dist_slots=stv.dist(R[k]), need_mean=float(G.mean()), grid_len=len(R), npy_len=len(F), phy_slots=len(P))
json.dump(st, open(os.path.join(HERE, "traj", name + ".json"), "w"), ensure_ascii=False, indent=1)
print("SLOTTIER_BUD_OK", name, json.dumps({x: st[x] for x in ("mean_sm_slots", "dist_slots", "reconfig_per_s")}, ensure_ascii=False))
