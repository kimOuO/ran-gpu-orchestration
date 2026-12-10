# 解析 cubb_gpu_test_bench 輸出：每個 Slot pattern 的「Average PUSCH run time: X us from Y」→ 延遲＝X−Y（同 perf/measure/TDD/DDDSU/parser/standard.py）；
# 另報 X（從 pattern 起點算）。丟掉前 WARM 個 pattern。
import sys, re, json, numpy as np
WARM = 5
def parse(fn):
    lat, endt = [], []
    for l in open(fn, errors="ignore"):
        m = re.search(r"Average PUSCH run time: ([\d.]+) us from ([\d.]+)", l)
        if m: x, y = float(m.group(1)), float(m.group(2)); lat.append(x - y); endt.append(x)
    return np.array(lat[WARM:]), np.array(endt[WARM:])
if __name__ == "__main__":
    for fn in sys.argv[1:]:
        a, e = parse(fn)
        if len(a) == 0: print(fn, "NO DATA"); continue
        print(fn.split("/")[-1], "n=%d p50 %.1f p99 %.1f p99.9 %.1f max %.1f | end p99.9 %.1f" % (len(a), *np.percentile(a, [50, 99, 99.9]), a.max(), np.percentile(e, 99.9)))
