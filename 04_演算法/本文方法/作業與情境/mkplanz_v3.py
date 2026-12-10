#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkplanz_v3.py（11-30 新增，[8a1fe1·c39cc8]，P150；不改 mkplanz_v2.py 與任何既有檔）：「保留區全用」排程檔（holdz:H[:L]）的新版入口。
mkplanz_v2.py 的做法與自我檢查逐字照用（import 後只換輸出路徑函式 out）；500 µs 格點本來就與 TDD 無關，DDDSUUDDDD 的 U 時槽（每 5 ms 的 2000／2500 µs）各占一格。
唯一差別：輸出改到 v2/hz/<來源所在目錄名>/<來源檔名去 .txt>_h<H>[_l<L>].txt。
  原因：madrid_1201b/ 的檔名與 madrid_1127b/ 相同（例如 sched_tune_median_main_c16.txt），用 mkplanz_v2 會落在同一個 hz/ 檔名，make 會誤以為「已存在只檢查」。
另多一個 tdd 檢查：DDDSUUDDDD 來源的每個 U 時槽都落在 2000／2500 µs（報告用，不影響 ok）。
用法：mkplanz_v3.py make|check <排程檔完整路徑> <H> [L]   通過印 MKPLANZ_OK <檔>（與 v2 相同的輸出格式，run_v3.sh 可照 run_v2.sh 的 awk 取檔名）
"""
import os, sys, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mkplanz_v2 as Z


def out(src, H, L=None):
    d = os.path.join(HERE, "hz", os.path.basename(os.path.dirname(os.path.abspath(src)))); os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(src)[:-4] + "_" + Z.tag(H, L) + ".txt")


Z.out = out   # make／check 透過模組全域名 out 取路徑

if __name__ == "__main__":
    cmd, src, H = sys.argv[1], sys.argv[2], float(sys.argv[3]); L = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
    r = Z.make(src, H, L) if cmd == "make" else Z.check(src, H, L)
    t = np.loadtxt(src, usecols=(0,)).astype(np.int64); r["tdd_dddsuudddd"] = bool(np.all(np.isin(t % 5000, (2000, 2500)))); print(r)
    if not r["ok"]: print("MKPLANZ_FAIL"); sys.exit(1)
    print("MKPLANZ_OK", r["file"])
