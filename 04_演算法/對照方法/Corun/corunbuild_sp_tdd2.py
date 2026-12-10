#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""corunbuild_sp_tdd2.py（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」）：corunbuild_tdd2.py（md5 b296a0893e912146474b305df16ffb41）的複本，以 scratchpad/mk_tbsp.py 產生，原檔未動（卡 1 鏈在用）。差別：
  有推論的探測經 tabbuild_sp_tdd2（tabprobe_sp_tdd2.sh）、無推論的探測改 tabprobe_noinf_sp_tdd2.sh；探測名前綴 TD2_→SP2_（快取也只收 SP2_）；
  無推論紀錄 tab/corun_orig_sp_tdd2_noinf_probes.jsonl；col 的 --out 檔名要含 sp_tdd2；part 與合併表記 prio_scheme＝stream_only_P159（merge 只收本檔 col 產生的 part）。
以下為 corunbuild_tdd2.py 原說明：
corunbuild_tdd2.py（12-01 新增，[8a1fe1·c39cc8]；不改 corunbuild_orig_v2.py／corunbuild_v2.py／tabbuild_v2.py／tabbuild_tdd2.py 等任何既有檔）：
Corun 剖析表「原文判準」版（corunbuild_orig_v2.py）的 DDDSUUDDDD 版入口。

做法＝包（import corunbuild_orig_v2 後只換時間軸相關的模組全域名），不複製演算法：
  build()／judge_orig()／Pr.run()／Pr.solo_noinf() 用的是 corunbuild_orig_v2 的同一份程式碼物件 → 量測點、判準、K 的搜尋與舊版逐字相同。
  （tabbuild_tdd2.py wrap 拒包 corunbuild_*：舊程式寫死舊 TRACE、自己呼叫 tabprobe_noinf_fix_v2.sh，wrap 只換得到 TB 的探測入口，換不到這兩樣。）
換掉的東西（全部在 install()）：
  (1) TRACE   ＝ ../madrid_1201b/sched_tune_median_main_c16.txt（新調整段；啟動時檢查前 2000 列的 U 時槽都在每 5 ms 的 2000／2500 µs）
  (2) 有推論的探測：tabbuild_tdd2.install() → TB._run_probe1＝tabprobe_tdd2.sh（hold 讀 hz/madrid_1201b/<名>_h<H>.txt，mkplanz_v3 產生）；TB.ST＝scen_tab_v3
  (3) 無推論的探測（訓練單獨值）：tabprobe_noinf_tdd2.sh（由 tabprobe_noinf_fix_v2.sh 套用與 tabprobe_v2→tabprobe_tdd2 逐行相同的替換產生）
  (4) 探測名前綴 TD2_CB（無推論 TD2_CBN）→ out/、cut/、ctl/ 的檔名不會蓋掉舊 CB_*／CBN_* 證據
  (5) 快取：不讀任何舊紀錄（OLD＝空；無推論紀錄改 tab/corun_orig_tdd2_noinf_probes.jsonl）；載入的每一筆名字必須以 TD2_ 開頭，否則中止
  固定負載檔 traffic/sched_tabfix_f<cb>_l<L>_tdd2.txt：Corun 不用（舊版本來就以 cb＝0、hold／none＋TRACE 探測），tabprobe_tdd2.sh 的 iso 分支才會讀。
表的值照舊：原文判準下 K 可能是 0；merge（corunbuild_v2.merge）以 max(K,1) 寫表（平台下限 1，corunK＝cap1），原始 K 在 _meta.columns 與 _meta.raw_K。
用法（參數與 corunbuild_orig_v2.py 相同，另多 sim／dry 兩個 CPU 模式）：
  corunbuild_tdd2.py plan --col hold:20|none --cbatch 288 [--c 16] [--no-w]                          CPU：只看新 TDD 的紀錄（第一次跑＝全部缺）
  corunbuild_tdd2.py col  --col … --cbatch … --gpu <UUID> --out tab/<x>.part.json [--dur 60] [--no-w]  上機；拒絕覆寫 --out；同名 _probes.jsonl 存在時當續跑快取（必須全是 TD2_ 名）
  corunbuild_tdd2.py sim  --col … --cbatch … --out <x.part.json> [--scen orig|pass|infK2|trK3|oomK2] [--no-w]   假結果（不起任何程式），走完整搜尋
  corunbuild_tdd2.py dry  --col … --cbatch … --out <x.part.json> [--scen …] [--no-w]                   同 sim，但每一點先以 DRY=1 真的呼叫 tabprobe_tdd2.sh／tabprobe_noinf_tdd2.sh
                                                                                                   （只檢查檔案與參數、印 docker 指令，不起容器；名字前綴 TD2_DRY_CB，會寫 cut/<名>_sched.txt、建 ctl/<名>/）
  corunbuild_tdd2.py merge <輸出 tab.json> <part…>                                                  同 corunbuild_orig_v2 merge，另記 tdd／builder_tdd2；拒絕合併不是本檔產生的 part
"""
import os, sys, json, types, argparse, subprocess as _sp
sys.dont_write_bytecode = True
V = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(V); sys.path.insert(0, V)
import corunbuild_orig_v2 as CO, corunbuild_v2 as CB, tabbuild_v2 as TB, tabbuild_sp_tdd2 as TT, scen_tab_v3 as ST3   # P159：TT＝只用 stream 版

VERSION = "corunbuild_sp_tdd2 1.0 (12-01 P159 只用 stream；由 corunbuild_tdd2 1.0；邏輯＝" + CO.VERSION + ")"; TDD = ST3.TDD
TRACE = os.path.join(S, "madrid_1201b", "sched_tune_median_main_c16.txt")
PFX = "SP2_CB"; NOINF_SH_OLD = os.path.join(V, "tabprobe_noinf_fix_v2.sh"); NOINF_SH = os.path.join(V, "tabprobe_noinf_sp_tdd2.sh")
NOINF_LOG = os.path.join(V, "tab", "corun_orig_sp_tdd2_noinf_probes.jsonl")
MODE = dict(m="col", scen="orig")


def trace_is_tdd2(p, n=2000):
    k = 0
    for l in open(p):
        t = int(l.split()[0])
        if t % 5000 not in (2000, 2500): return False
        k += 1
        if k >= n: break
    return k > 0


# ---------- 假結果（sim／dry 用；新舊比對測試也呼叫它）----------
SOLO_TR = {"beam": 60.0, "lstm64": 1.7, "qoe": 3.4}


def fake_line(name, models, noinf, scen):
    """models＝在場的訓練模型列表（k＝0 時為空）。回傳 tabprobe 最後一行（與真的探測同格式，給 TB.parse_probe 解析）。"""
    K = len(models); ms = {}; jm = []
    for i, m in enumerate(models):
        f = 1.0 if noinf else 1.15   # 有推論時每步慢 15%
        if scen == "trK3" and K >= 3 and m == "lstm64": f = 4.5   # 增加量 3.5×單獨 > 3×單獨 → 不過
        if scen == "oomK2" and K >= 2 and m == "qoe": jm.append(f"{m}{i + 1}"); continue
        ms.setdefault(m, []).append(SOLO_TR[m] * f)
    ms = {m: sum(v) / len(v) for m, v in ms.items()}
    if noinf: mean = None
    else:
        solo = 12.0; inc = {"orig": 1.3 * K, "pass": 0.5 * K, "infK2": (0.5 if K < 2 else 2.4) * K, "trK3": 0.5 * K, "oomK2": 0.5 * K}[scen]   # mean＝solo·(1＋inc)；inc > K 即不過
        mean = solo * (1 + inc)
    return f"TABPROBE {name} miss 0.0 mean {mean} p99 None phy_gt1ms 0.0 ms_per_step {json.dumps(ms, separators=(',', ':'))} JOBMISSING {json.dumps(jm, separators=(',', ':'))} PRIO OK"


def _models_of(mspec, k):
    if int(k) == 0: return []
    if ":" in mspec: return [m for p in mspec.split(",") for m in [p.split(":")[0]] * int(p.split(":")[1])]
    return [mspec] * int(k)


def _dry_call(cmd, env):
    o = _sp.run(cmd, env=dict(env, DRY="1"), capture_output=True, text=True); last = (o.stdout.strip().splitlines() or ["(空)"])[-1]
    if " DRY " not in last or " ABORT " in last: raise SystemExit(f"CORUNT_DRY_FAIL {' '.join(cmd[:3])} → {last}")
    d = [l for l in o.stderr.splitlines() if l.startswith("DRYCMD")]
    MODE.setdefault("dry_lines", []).append(dict(cmd=[os.path.basename(cmd[0])] + cmd[1:], last=last, docker=len(d), trace=env.get("TRACE")))


def _run_probe1_fake(name, direction, L, cb, c, s, mspec, k, gpu, dur, extra_env=None):
    name = name if name.startswith("SP2_") else "SP2_" + name
    if MODE["m"] == "dry":
        _dry_call([TT.PROBE, name, direction, str(L), str(cb), str(c), str(s), mspec, str(k), str(int(dur))], dict(os.environ, GPU_UUID=gpu or "GPU-DRY", **(extra_env or {})))
    return TB.parse_probe(fake_line(name, _models_of(mspec, k), False, MODE["scen"]))


class _SubprocShim:   # 只給 CO.solo_noinf 用：把 tabprobe_noinf_fix_v2.sh 換成 tabprobe_noinf_tdd2.sh（sim／dry 另回假結果）
    def run(self, cmd, env=None, **kw):
        if os.path.abspath(cmd[0]) != NOINF_SH_OLD: raise SystemExit(f"CORUNT_ERROR 未預期的子程式 {cmd[0]}")
        cmd = [NOINF_SH] + list(cmd[1:])
        if not cmd[1].startswith("SP2_"): raise SystemExit(f"CORUNT_ERROR 無推論探測名沒有 SP2_ 前綴：{cmd[1]}")
        if (env or {}).get("TRACE") != TRACE: raise SystemExit(f"CORUNT_ERROR 無推論探測的 TRACE 不是新調整段：{(env or {}).get('TRACE')}")
        if MODE["m"] == "col": return _sp.run(cmd, env=env, **kw)
        if MODE["m"] == "dry": _dry_call(cmd, dict(env, GPU_UUID=env.get("GPU_UUID") or "GPU-DRY"))
        return types.SimpleNamespace(stdout=fake_line(cmd[1], _models_of(cmd[7], cmd[8]), True, MODE["scen"]) + "\n", returncode=0)


_load_cache0 = TB.load_cache
def _load_cache_tdd2(paths):
    for p in [x for x in (paths or []) if x]:
        b = os.path.basename(p)
        if "sp_tdd2" not in b and not p.startswith(MODE.get("allow_dir", "\0")): raise SystemExit(f"CORUNT_ERROR 拒絕拿非新 TDD 的紀錄當快取：{p}")
    n = _load_cache0(paths); bad = [k for k in TB.CACHE if not k.startswith("SP2_")]
    if bad: raise SystemExit(f"CORUNT_ERROR 快取裡有不是 SP2_ 的探測名（舊設定紀錄？）：{bad[:5]}")
    return n


def install(mode, scen="orig", noinf_log=None, allow_dir=None):
    if not os.path.exists(TRACE) or not trace_is_tdd2(TRACE): raise SystemExit(f"CORUNT_ERROR TRACE 不存在或不是 {TDD}：{TRACE}")
    if not os.access(NOINF_SH, os.X_OK): raise SystemExit(f"CORUNT_ERROR 缺 {NOINF_SH}")
    MODE.update(m=mode, scen=scen); MODE["allow_dir"] = allow_dir or "\0"
    TT.install()                                           # TB.ST＝scen_tab_v3、TB._run_probe1＝tabprobe_tdd2.sh（名字加 TD2_）
    if mode in ("sim", "dry"): TB._run_probe1 = _run_probe1_fake
    TB.load_cache = _load_cache_tdd2
    CO.TRACE = TRACE; CO.PFX = "SP2_DRY_CB" if mode == "dry" else PFX; CO.OLD = lambda col, cb: ""; CO.NOINF_LOG = noinf_log or NOINF_LOG; CO.VERSION = VERSION; CO.subprocess = _SubprocShim()


def need_files(col, c, cb):
    fs = [TRACE, NOINF_SH, TT.PROBE, os.path.join(V, "inf", f"tab_const_c{c}_s{cb}.npz"), os.path.join(V, "w_v2_sp.py"), os.path.join(V, "hp", "bin", "ldpc_slot_hp")]
    if col.startswith("hold:"): fs.append(os.path.join(V, "hz", os.path.basename(os.path.dirname(TRACE)), os.path.basename(TRACE)[:-4] + f"_h{col.split(':')[1]}.txt"))
    miss = [f for f in fs if not os.path.exists(f)]
    if miss: raise SystemExit(f"CORUNT_ERROR 缺檔 {miss}")
    return fs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("args", nargs="*"); ap.add_argument("--col", default=""); ap.add_argument("--c", type=int, default=16); ap.add_argument("--cbatch", default="288")
    ap.add_argument("--gpu", default=""); ap.add_argument("--out", default=""); ap.add_argument("--dur", type=float, default=60.0); ap.add_argument("--no-w", dest="no_w", action="store_true")
    ap.add_argument("--scen", default="orig", choices=["orig", "pass", "infK2", "trK3", "oomK2"]); ap.add_argument("--cache", default=""); A = ap.parse_args()
    if A.cache: sys.exit("CORUNT_ERROR 不接受 --cache（舊探測紀錄是 2.5 ms／DDDSU 時間軸量的）")
    if A.cmd in ("plan", "col", "sim", "dry"):
        if not (A.col == "none" or A.col.startswith("hold:")): sys.exit("CORUNT_ERROR --col 只能是 none 或 hold:<H>")
        if A.cmd == "col" and (not A.gpu or not A.out): sys.exit("CORUNT_ERROR col 要 --gpu 與 --out")
        if A.cmd in ("sim", "dry") and not A.out: sys.exit("CORUNT_ERROR sim／dry 要 --out")
        if A.cmd == "col" and "sp_tdd2" not in os.path.basename(A.out): sys.exit(f"CORUNT_ERROR col 的 --out 檔名要含 sp_tdd2（與舊設定 part 區分；續跑快取也靠這個檢查）：{A.out}")
        if A.out and (os.path.exists(A.out) or not A.out.endswith(".json")): sys.exit(f"CORUNT_ERROR 不准覆寫（或不是 .json）{A.out}")
        files = need_files(A.col, A.c, A.cbatch)
        sd = os.path.dirname(os.path.abspath(A.out)) + os.sep if A.cmd in ("sim", "dry") else None
        install(A.cmd, A.scen, noinf_log=(A.out[:-5] + "_noinf_probes.jsonl") if A.cmd in ("sim", "dry") else None, allow_dir=sd)
        lg = open(A.out[:-5] + "_probes.jsonl", "a") if A.cmd != "plan" else None
        R = CO.build(A.col, A.c, A.cbatch, A.gpu, A.dur, "plan" if A.cmd == "plan" else "col", lg, A.no_w)
        R.update(mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159", mode=A.cmd, tdd=TDD, trace_tdd2_checked=True, probe_script=os.path.basename(TT.PROBE), noinf_script=os.path.basename(NOINF_SH), name_prefix=PFX, noinf_log=CO.NOINF_LOG,
                 files_checked=files, builder=VERSION, algorithm_from="corunbuild_orig_v2.py（build／judge_orig／Pr 同一份程式碼，本檔只換時間軸輸入）")
        if A.cmd in ("sim", "dry"): R.update(simulated=True, sim_scen=A.scen, gpu="(sim)" if A.cmd == "sim" else "(dry)", dry_calls=MODE.get("dry_lines", []))
        if A.out: json.dump(R, open(A.out, "w"), indent=1, ensure_ascii=False)
        print(f"CORUNT_{A.cmd.upper()}_OK col {A.col} cbatch {A.cbatch} K={R['K']}{'（到上界 M）' if R['K_at_bound'] else ''} C={R['C']} 單獨推論 {R['solo_infer_mean_ms']} ms 無推論單獨每步 {R['solo_ms_per_step_noinf']} "
              f"新量 {R['probes_new']} 缺 {len(R['missing'])}：{' '.join(R['missing'])}")
        for v in R["verify"]: print("   ", v[0], "過" if v[1] else "不過", v[2])
        if A.cmd == "dry": print("DRY 呼叫", len(MODE.get("dry_lines", [])), "次：", *[f"\n    {d['cmd'][0]} {d['cmd'][1]} {d['cmd'][2]} {d['cmd'][3]} → {d['last'][:80]}" for d in MODE.get("dry_lines", [])])
    elif A.cmd == "merge":
        Ps = [json.load(open(p)) for p in A.args[1:]]
        bad = [p for p, x in zip(A.args[1:], Ps) if x.get("tdd") != TDD or x.get("builder") != VERSION or x.get("mode") != "col"]
        if bad: sys.exit(f"CORUNT_ERROR 這些 part 不是本檔 col 模式（{TDD}）產生的：{bad}")
        CB.merge(A.args[0], A.args[1:]); T = json.load(open(A.args[0]))
        T["_meta"].update(kind="tab_Corun（原文判準，DDDSUUDDDD）", criterion="原文 Alg. 1 line 7（corunbuild_orig_v2.py 檔頭）；K ≤ M＝3", builder_orig=CO.VERSION, builder_tdd2=VERSION, tdd=TDD, trace=TRACE,
                          raw_K={f"{x['col']}/{x['cbatch']}": x["K"] for x in Ps}, zero_as_one_note="原文判準下 K＝0 時表值記 1（平台下限 1，corunK＝cap1），照舊表 tab_Corun_orig_c16.json 的做法",
                          mps_priority=dict(phy=0, infer=0, train=0), stream_priority=dict(phy=-5, infer=-2, train=0), prio_scheme="stream_only_P159", extension_table="tab_Corun_c16.json＝P118／P124 判準（本文延伸，舊時間軸）", old_table="tab/tab_Corun_orig_c16.json（DDDSU，未動）")
        json.dump(T, open(A.args[0], "w"), indent=1, ensure_ascii=False); print("CORUNT_MERGED", A.args[0])
    else: print(__doc__)
