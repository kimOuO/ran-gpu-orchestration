#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkbud_v1.py（12-09 新增，[8a1fe1·c39cc8]；P222 實驗 A）：以不同查表預算 BUD 重建 tune_median_main_c16 的實體層排程檔。不改任何既有檔。
做法：沿用 mk1201b.scenario()（同一個抽取快取 madrid_1201b/cache/bv_tune_median_II-816_3600s.npz，不讀 parquet），只把 mkplan2.BUD／mkplan.BUD 換成指定值。
輸出：madrid_1201b_bud<B>/sched_tune_median_main_c16.txt、ue_tune_median_main_c16.npz、stats_bud.json（目錄已存在就中止）。
用法：nice -n 19 bash -c 'ulimit -v 8000000; python3 -B mkbud_v1.py 600'   （600＝自檢：必須與 madrid_1201b/sched_tune_median_main_c16.txt 逐位元相同）
"""
import sys, os, json
S = "/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121"; sys.path.insert(0, S)
import mk1201b as M, mkplan2 as mp, mkplan, mkmadrid as mm
bud = float(sys.argv[1]); out = f"{S}/madrid_1201b_bud{int(bud)}/"
if os.path.exists(out): sys.exit(f"已存在 {out}")
os.makedirs(out); mp.BUD = bud; mkplan.BUD = bud
M.OUT = out; mm.OUT = S + "/madrid_1201b/"      # 抽取快取沿用 madrid_1201b/cache
dur = 3600; NSL = M.SPS * dur; pre = mm.SPAN_PRE
bv, R = M.windows(dur); x = R["tune_median"]
c = mm.extract(bv, x["t0_utc"] - pre, dur + pre + mm.SPAN_POST, f"bv_tune_median_{bv}_{dur}s")
st = M.scenario("tune_median_main_c16", [(c, pre * M.SPS)] * 16, 8, NSL, dur); st["bud_us"] = bud; st["window"] = x["local"]
json.dump(st, open(out + "stats_bud.json", "w"), ensure_ascii=False, indent=1)
print("BUD_OK", bud, json.dumps({k: st[k] for k in ("sm_new_frac", "sm_new_mean", "pred_ref_p99_us_at_chosen_sm_max", "rows")}, ensure_ascii=False))
