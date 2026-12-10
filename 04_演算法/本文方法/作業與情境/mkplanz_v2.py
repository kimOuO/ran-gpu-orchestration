# mkplanz_v2.py（11-27 階段 1；由 mkplanz.py 複製，原檔未動）：「保留區全用」版的實體層排程檔（P65），給 run_v2.sh 的 holdz:H[:L]。
# 與 mkplanz.py 的差別只有：(1) 來源可以是任何排程檔的完整路徑（v2 的流量在 madrid_1127b／v2/traffic／m4_1119），不再只限 m4_1119/sched_fixed_<PLAN>.txt；
#   (2) 輸出到 v2/hz/<來源檔名去掉 .txt>_h<H>[_l<L>].txt；(3) import 的是 resv_v2（hold／grid 與 resv.py 逐字相同）。
# 第三欄＝同一時刻的保留階 R[t//500]（AI 端與控制器拿的仍是 hold:H 與「原排程檔」，第三欄＝mkplan2 的 SM 決策）；自我檢查項目與 mkplanz.py 相同。
# 用法：mkplanz_v2.py make|check <排程檔完整路徑> <H> [L]   通過印 MKPLANZ_OK <檔>
import os, sys, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import resv_v2 as resv
def tag(H, L=None): return f"h{H:g}" + (f"_l{L:g}" if L not in (None, 0.0) else "")
def out(src, H, L=None): return os.path.join(HERE, "hz", os.path.basename(src)[:-4] + "_" + tag(H, L) + ".txt")
def mode(H, L=None): return f"hold:{H:g}" + (f":{L:g}" if L not in (None, 0.0) else "")
def make(src, H, L=None):
    P = np.loadtxt(src); R = resv.traj(mode(H, L), src); k = (P[:, 0] // 500).astype(int); lv = R[k]; os.makedirs(os.path.join(HERE, "hz"), exist_ok=True)
    o = out(src, H, L)
    if os.path.exists(o): print("已存在，只檢查", o); return check(src, H, L)
    open(o, "w").write("".join(f"{int(t)} {int(c)} {int(s)}\n" for t, c, s in zip(P[:, 0], P[:, 1], lv))); return check(src, H, L)
def check(src, H, L=None):
    P = np.loadtxt(src); Z = np.loadtxt(out(src, H, L)); R = resv.traj(mode(H, L), src); k = (Z[:, 0] // 500).astype(int)
    R_ai = resv.hold(resv.grid(src), H, L or 0.0); R_bad = resv.traj(mode(H, L), out(src, H, L))
    c = dict(src=src, mode=mode(H, L), file=out(src, H, L), n_slots_src=len(P), n_slots_new=len(Z), same_n_slots=len(P) == len(Z),
             same_times=bool(np.array_equal(P[:, 0], Z[:, 0])), same_cb=bool(np.array_equal(P[:, 1], Z[:, 1])), cb_sum=int(P[:, 1].sum()),
             grid_aligned=bool(np.all(Z[:, 0] % 500 == 0)), unique_cells=len(np.unique(k)) == len(k),
             phy_eq_resv=bool(np.array_equal(Z[:, 2].astype(int), R[k])), resv_ge_need=bool(np.all(R[k] >= P[:, 2].astype(int))),
             traj_unchanged=bool(np.array_equal(R_ai, R)), new_file_would_change_traj=not (len(R_bad) == len(R) and bool(np.array_equal(R_bad, R))),
             levels_ok=set(np.unique(Z[:, 2]).astype(int).tolist()) <= set(resv.SMS),
             old_phy_mean=float(P[:, 2].mean()), new_phy_mean=float(Z[:, 2].mean()), resv_mean_grid=float(R.mean()), frac_slots_phy_raised=float(np.mean(Z[:, 2] > P[:, 2])),
             dist_new={int(s): round(float(np.mean(Z[:, 2] == s)), 4) for s in resv.SMS}, dist_old={int(s): round(float(np.mean(P[:, 2] == s)), 4) for s in resv.SMS})
    c["ok"] = all(c[x] for x in ("same_n_slots", "same_times", "same_cb", "grid_aligned", "unique_cells", "phy_eq_resv", "resv_ge_need", "traj_unchanged", "levels_ok"))
    return c
if __name__ == "__main__":
    cmd, src, H = sys.argv[1], sys.argv[2], float(sys.argv[3]); L = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
    r = make(src, H, L) if cmd == "make" else check(src, H, L); print(r)
    if not r["ok"]: print("MKPLANZ_FAIL"); sys.exit(1)
    print("MKPLANZ_OK", r["file"])
