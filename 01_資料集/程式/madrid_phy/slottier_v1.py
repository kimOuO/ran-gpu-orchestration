#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""slottier_v1.py（12-02 新增，[8a1fe1·c39cc8]；P174）：新方法「時槽感知的分層保留」第一層的階段一原型軌跡產生器。不改任何既有檔。
規則：
  need[i]＝排程檔第 3 欄（mkplan2 的 SM 決策＝該時槽碼塊量在 1 ms 內做完所需的最小階，16/24/32/48/64；與 holdz／mkplanz 同一來源，重用不自創）。
  R[i]＝max(need[i−tail], …, need[i])（0.5 ms 格點＝一個時槽；tail 預設 1 時槽，吸收本時槽解碼延伸到下一時槽的部分）。
  沒有 holdz 的 H 毫秒連續保留，也不逐階慢降：need 回落後 tail 個時槽內直接降到當下需求（地板 16）。
資訊限制（P146）：R[i] 只用第 i 個時槽與之前的需求（該時槽已排程的碼塊量）；lead_ms＝0（時槽邊界生效，與 holdz 相同的資訊時點），不讀更遠的未來。
輸出：v2/traj/<name>.npy（int32，0.5 ms 格點，長度至少 7,200,000＝3600 s，尾端補 16）、<name>.json（src、plan、統計）、
      v2/st/sched_<name>.txt（實體層排程檔：前兩欄照來源，第 3 欄＝R[k]，供 ldpc_slot_hp --smset 讀）。
用法：slottier_v1.py make <來源排程檔> <name> [--tail 1]
      slottier_v1.py stat <來源排程檔>   （只印 need、holdz:20、static48 的平均保留供比較，不寫檔）
"""
import os, sys, json, argparse, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import resv_v2 as resv

def slottier(G, tail):
    if tail <= 0: return G.astype(np.int32).copy()
    pad = np.concatenate([np.full(tail, 16, dtype=np.int32), G.astype(np.int32)])
    return np.lib.stride_tricks.sliding_window_view(pad, tail + 1).max(axis=1).astype(np.int32)

def dist(a): return {int(s): round(float(np.mean(a == s)), 4) for s in resv.SMS}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "stat"]); ap.add_argument("src"); ap.add_argument("name", nargs="?")
    ap.add_argument("--tail", type=int, default=1); ap.add_argument("--minlen", type=int, default=7200000); A = ap.parse_args()
    src = os.path.abspath(A.src); P = np.loadtxt(src); G = resv.grid(src); k = (P[:, 0] // 500).astype(int)
    if A.cmd == "stat":
        H20 = resv.hold(G, 20.0)
        print(json.dumps(dict(need_mean=float(G.mean()), holdz20_mean=float(H20.mean()), static48=48.0, need_dist=dist(G), holdz20_dist=dist(H20)), ensure_ascii=False)); return
    assert A.name and A.name.startswith("st1_"), "name 必須以 st1_ 開頭（run_v3es.sh 的 traj:st1_* 路徑）"
    R = slottier(G, A.tail)
    assert np.all(R >= G), "R 必須 ≥ 需求"; assert set(np.unique(R).tolist()) <= set(resv.SMS)
    F = np.concatenate([R, np.full(max(0, A.minlen - len(R)), 16, dtype=np.int32)])
    os.makedirs(os.path.join(HERE, "st"), exist_ok=True)
    plan = os.path.join(HERE, "st", f"sched_{A.name}.txt")
    open(plan, "w").write("".join(f"{int(t)} {int(c)} {int(s)}\n" for t, c, s in zip(P[:, 0], P[:, 1], R[k])))
    np.save(os.path.join(HERE, "traj", A.name + ".npy"), F)
    H20 = resv.hold(G, 20.0); nre = int(np.count_nonzero(np.diff(R)))
    st = dict(method="slottier_v1", rule="R[i]=max(need[i-tail..i])", tail_slots=A.tail, slot_ms=0.5, lead_ms=0.0, src=src, plan=plan,
              mean_sm=float(R.mean()), mean_sm_slots=float(R[k].mean()), reconfigs=nre, reconfig_per_s=nre / (len(R) / 2000.0),
              under_need_ratio=0.0, dist=dist(R), dist_slots=dist(R[k]), need_mean=float(G.mean()), holdz20_mean=float(H20.mean()), static48=48.0,
              holdz20_dist=dist(H20), grid_len=len(R), npy_len=len(F), phy_slots=len(P))
    json.dump(st, open(os.path.join(HERE, "traj", A.name + ".json"), "w"), ensure_ascii=False, indent=1)
    print("SLOTTIER_OK", json.dumps({k_: st[k_] for k_ in ("mean_sm", "mean_sm_slots", "reconfig_per_s", "dist", "need_mean", "holdz20_mean", "holdz20_dist", "plan")}, ensure_ascii=False))

if __name__ == "__main__": main()
