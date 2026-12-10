# P232 乙二 §3：寫 cubb_gpu_test_bench 的 yaml（只有 PUSCH，uplink only）。格式照 perf/measure/TDD/DDDSU/traffic/generate.py：
#   cells、<CH>_PRIO（priorities.json）、slots（每時槽 {PUSCH: [各 cell 的 TV]}）、parameters（perf/measure/analyze.extract 算的最大 TB/CB/PRB）。
# 時槽數故意不是 4 的倍數 → -u 3 下每個 pattern＝1 個時槽（cubb_gpu_test_bench.cpp「num_slots % 4 != 0」分支），每 pattern 一個樣本。
# 用法：mk_bench_yaml.py OUT NSLOTS hom <tvId> <C>        （同質：C 個 cell 都放 tv-<tvId>，tvId 1..28 = MCS tvId-1）
#       mk_bench_yaml.py OUT NSLOTS het <tvId,tvId,...> [cycle]  （異質：第 i 個 cell 放清單第 i 個；cycle＝每時槽把清單循環位移 1）
import sys, json, types, yaml
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/src/a_25.3.2/testBenches/perf/measure")
import analyze
TVD = "/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/stage2/tv/GPU_test_input/"
def tv(i): return TVD + f"TV_bv_ul_mcs{i-1:02d}_PUSCH_gNB_CUPHY_s0p0.h5"
out, ns, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert ns % 4 != 0
if mode == "hom":
    ids = [int(sys.argv[4])] * int(sys.argv[5]); cyc = False
else:
    ids = [int(x) for x in sys.argv[4].split(",")]; cyc = len(sys.argv) > 5 and sys.argv[5] == "cycle"
slots = []
for s in range(ns):
    k = s % len(ids) if cyc else 0
    slots.append({"PUSCH": [tv(i) for i in ids[k:] + ids[:k]]})
pri = json.load(open("/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/src/a_25.3.2/testBenches/perf/measure/TDD/priorities.json"))
payload = {"cells": len(ids)}
payload.update({k + "_PRIO": v for k, v in pri.items()})
payload["slots"] = slots
args = types.SimpleNamespace(pusch_subslot_proc=[0], pattern="dddsu")
payload["parameters"] = analyze.extract(args, slots)
yaml.dump(payload, open(out, "w"), sort_keys=False)
print(out, len(ids), ns, payload["parameters"]["PUSCH"])
