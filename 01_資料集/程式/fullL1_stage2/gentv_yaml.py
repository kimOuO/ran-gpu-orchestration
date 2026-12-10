# P232 乙二：逐一以 runSim(cfg.yaml, tvName) 產生 TV。用法：gentv_yaml.py <cfg 目錄> MCS [MCS ...]
import sys, time, os
import aerial_mcore as NRSimulator
d = sys.argv[1]; mcss = [int(x) for x in sys.argv[2:]]
eng = NRSimulator.initialize()
for m in mcss:
    t = time.time(); cfg = os.path.join(d, f"bv_ul_mcs{m:02d}.yaml"); tv = f"TV_bv_ul_mcs{m:02d}"
    r = eng.runSim(cfg, tv, nargout=4)
    print(f"MCS {m} errFlag {r[0]} elapsed {time.time()-t:.1f} s", flush=True)
