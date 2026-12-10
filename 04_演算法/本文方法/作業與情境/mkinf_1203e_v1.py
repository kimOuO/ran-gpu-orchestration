#!/usr/bin/env python3
"""mkinf_1203e_v1.py（12-06 新增，[8a1fe1·c39cc8]；P217）：用 scen_v3.mkinf 原方法（ue80 取前 16 cell、每 80 ms、TDD DDDSUUDDDD、3600 s）
為 madrid_1203e 的評估窗產生推論計畫 inf/<窗>_main_c16_1203e_c16.npz。只在記憶體中把兩個 1203e 情境加進 scen_v3.scenarios()，不改 scen_v3.py。
用法：python3 mkinf_1203e_v1.py eval_busyB eval_median2"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scen_v3 as S3
MB3 = os.path.join(S3.S, "madrid_1203e"); _orig = S3.scenarios
def scen():
    R = _orig()
    for w in sys.argv[1:]:
        b = f"{w}_main_c16"; R[b + "_1203e"] = dict(sched=os.path.join(MB3, f"sched_{b}.txt"), c_fixed=16, nsrc=("npz", os.path.join(MB3, f"ue_{b}.npz")), dur=S3.DUR_NEW, tdd="DDDSUUDDDD")
    return R
S3.scenarios = scen
for w in sys.argv[1:]: S3.mkinf(f"{w}_main_c16_1203e", 16)
