# 產生報告用的表（讀 out/sm28/summary.json、out/mp/summary.json、out/bench/*.log）
import json, glob, re, sys, numpy as np
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/stage2/scripts")
from parse_bench import parse
S = "/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/stage2/out/"
mp = json.load(open(S + "mp/summary.json"))
B = {}
for fn in glob.glob(S + "bench/*.log"):
    a, e = parse(fn)
    if len(a): B[fn.split("/")[-1][:-4]] = (len(a), np.median(a), np.percentile(a, 99), a.max())
TV = [28, 21, 20, 1]; CL = [1, 2, 4, 7, 8, 10, 12, 13, 14, 15, 16]
print("### 84 SM（cell group，2000 次）p50／p99.9；bench（80 SM，36 個 pattern）p50／最大（μs）")
print("| C | " + " | ".join(f"tv-{t} cell group | tv-{t} bench" for t in TV) + " |"); print("|---|" + "---|---|" * len(TV))
for C in CL:
    cells = []
    for t in TV:
        m = mp.get(f"{t},{C},84"); b = B.get(f"tv{t}_c{C}_G84")
        cells.append(f"{m['p50']:.0f}／**{m['p999']:.0f}**" if m else "—"); cells.append(f"{b[1]:.0f}／{b[3]:.0f}" if b else "—")
    print(f"| {C} | " + " | ".join(cells) + " |")
print("\n### C＝16，SM 掃描（cell group p50／p99.9，μs）")
GL = sorted({v["G"] for v in mp.values() if v["C"] == 16 and v["tv"] in TV})
print("| tv | " + " | ".join(f"{g} SM" for g in GL) + " |"); print("|---|" + "---|" * len(GL))
for t in TV: print(f"| tv-{t} | " + " | ".join(f"{mp[k]['p50']:.0f}／{mp[k]['p999']:.0f}" if (k := f"{t},16,{g}") in mp else "—" for g in GL) + " |")
print("\n### 其他 bench"); [print(k, "n=%d p50 %.0f p99 %.0f max %.0f" % v) for k, v in sorted(B.items()) if not re.match(r"tv\d+_c\d+_G84$", k)]
print("\n### 其他 cell group"); [print(k, "p50 %.0f p99.9 %.0f 含setup p99.9 %.0f" % (v["p50"], v["p999"], v["tot_p999"])) for k, v in sorted(mp.items()) if v["tv"] not in TV]
