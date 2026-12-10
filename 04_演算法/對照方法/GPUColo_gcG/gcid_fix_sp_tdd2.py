#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gcid_fix_sp_tdd2.py（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」；不改 gcid_fix_tdd2.py／gcid_fix_v2.py／run_fix_v2.sh 等任何既有檔，卡 1 鏈在用）：
GPUColo 系統鑑別的「只用 stream」版入口。
做法：import gcid_fix_tdd2（它在 import 時把 gcid_fix_v2 換成 DDDSUUDDDD 固定負載；流程、點位、白雜訊、R² 閘門、啟動當掉重跑全部照用），只再換兩樣：
  (1) gcid_fix_v2 內 subprocess.Popen 呼叫的 run_fix_v2.sh 一律改成 run_fix_sp_v2.sh（全部容器 MPS 0；實體層 ldpc_slot_hp −5、推論 stream −2〔w_v2_sp.py〕、訓練 0）；
      其他子程式原樣（遇到沒預期的 .sh 就中止）。gcid_fix_v2.chk 仍看 ^RESV2；run_fix_sp_v2.sh 的 PRIO 欄 SPMISMATCH 會讓鑑別停下。
  (2) 預設前綴 GS2（拒用 GF＝舊 2.5 ms、GT2＝tdd2 兩者並用版，避免蓋掉卡 1 的證據）；fit 預設輸出 tab/gcid_sp_tdd2_<方向>.json，並在結果 JSON 補 prio_scheme 等欄。
用法：與 gcid_fix_tdd2.py 相同：run iso|none|gc2 --gpu <UUID> [--pfx GS2] …｜fit iso|none|gc2 [--pfx GS2] [--out …]｜sim｜paths
"""
import os, sys, json, argparse, subprocess as _sp
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import gcid_fix_tdd2 as GT   # import 時已設好 GF 的 _tdd2 固定負載
GF = GT.GF
OLD_SH = os.path.join(V, "run_fix_v2.sh"); NEW_SH = os.path.join(V, "run_fix_sp_v2.sh")
GF.VERSION = "gcid_fix_sp_tdd2 1.0 (12-01 P159 只用 stream；由 " + GF.VERSION + ")"
PRIOMETA = dict(mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159", runner=os.path.basename(NEW_SH))


class _SubprocSP:   # 只換 run_fix_v2.sh → run_fix_sp_v2.sh；其餘屬性照 subprocess
    def __getattr__(self, k): return getattr(_sp, k)
    def Popen(self, cmd, *a, **k):
        cmd = list(cmd); hit = [i for i, x in enumerate(cmd) if isinstance(x, str) and x.endswith(".sh")]
        if hit:
            i = hit[0]
            if os.path.abspath(cmd[i]) != OLD_SH: raise SystemExit(f"GCIDS_ERROR 未預期的子程式 {cmd[i]}")
            cmd[i] = NEW_SH
        return _sp.Popen(cmd, *a, **k)


GF.subprocess = _SubprocSP()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("dir", nargs="?"); ap.add_argument("--gpu", default=""); ap.add_argument("--h", default="20")
    ap.add_argument("--dur", type=float, default=120.0); ap.add_argument("--wndur", type=float, default=400.0); ap.add_argument("--sumn", default="288"); ap.add_argument("--pfx", default="GS2"); ap.add_argument("--out", default="")
    A = ap.parse_args()
    if A.pfx in ("GF", "GT2"): sys.exit(f"GCIDS_ERROR 前綴 {A.pfx} 是舊設定（GF＝2.5 ms、GT2＝tdd2 兩者並用）用的，請用別的前綴（預設 GS2）")
    if not os.access(NEW_SH, os.X_OK): sys.exit(f"GCIDS_ERROR 缺 {NEW_SH}")
    if A.cmd == "paths":
        for d in ("iso", "none"): p = GF.physched(d); print(d, p, "存在" if os.path.exists(p) else "缺")
        print(GF.PHY_NOTE); print("runner", NEW_SH, PRIOMETA)
    elif A.cmd == "run":
        if A.dir not in ("iso", "none", "gc2") or not A.gpu: sys.exit("GCIDS_ERROR 用法：run iso|none|gc2 --gpu <UUID>")
        GF.run(A.dir, A.gpu, A.h, A.dur, A.wndur, A.sumn, A.pfx); print("GCIDF_RUN_DONE", A.dir, "(sp_tdd2)", flush=True)
    elif A.cmd == "fit":
        outp = A.out or os.path.join(V, "tab", f"gcid_sp_tdd2_{A.dir}.json"); GF.fit(A.dir, A.pfx, outp)
        if os.path.exists(outp):
            R = json.load(open(outp)); R.update(PRIOMETA); json.dump(R, open(outp, "w"), indent=1, ensure_ascii=False); print("GCIDS fit 已補 prio_scheme", outp)
    elif A.cmd == "sim": GF.sim()
    else: print(__doc__)
