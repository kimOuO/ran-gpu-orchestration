# ctlwrap_v3c.py（11-30 新增，[8a1fe1·c39cc8]；P154 後續：chain 對所有做法一致）：第二層控制器的包裝，與做法無關。
# 用法：python3 ctlwrap_v3c.py <控制器.py> <控制器原本的參數…>（必須含 --jobs、--ctl、--t0）
# 做法：以 runpy 執行原控制器（控制器程式一行不改）；只把控制器讀進來的作業清單換成「到達時刻會變」的版本：
#   每個作業的 j["arr"]（以及 j.get("arr")）＝有效到達＝max(原 arr, 同 chain 上一個實例的完成時刻)；上一個還沒做完 → +∞（控制器一律以 arr≤now 判斷看不看得見，所以看不見）。
#   上一個實例的完成時刻讀 ctl 目錄的 done_<jid>（工作者寫的 te−t0，與結果檔 end 同一個值）。chain＝作業檔 chain 欄（沒有就用 jid＝不鏈）；同 chain 依 (原 arr, ord) 排。
#   期限 deadline 不動（＝原 arr＋T），所以遲到一律對原期限算。CHAIN=0（--wrap-chain 0）時原樣傳回 arr。
# 只攔「從 --jobs 那個檔」的 json.load；其他檔（表、記憶體參數、推論計畫）不受影響。結束時把每個實例的有效到達寫到 <ctl>/chain_release.json。
import sys, os, json, time, runpy, atexit
if len(sys.argv) < 2: sys.exit("ctlwrap_v3c：用法 ctlwrap_v3c.py <控制器.py> <參數…>")
CTL_PY = sys.argv[1]; ARGS = sys.argv[2:]
CH_ON = True
if "--wrap-chain" in ARGS:
    k = ARGS.index("--wrap-chain"); CH_ON = ARGS[k + 1] == "1"; del ARGS[k:k + 2]
def opt(name):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else None
JOBS = os.path.abspath(opt("--jobs")); CDIR = opt("--ctl"); T0 = float(opt("--t0"))
INF = float("inf")
raw = json.load(open(JOBS))
for i, j in enumerate(raw): j.setdefault("ord", i)
PRED = {}
if CH_ON:
    by = {}
    for j in sorted(raw, key=lambda j: (j["arr"], j["ord"])): by.setdefault(j.get("chain", j["jid"]), []).append(j["jid"])
    for l in by.values():
        for a, b in zip(l, l[1:]): PRED[b] = a
REL = {}; LASTCHK = {}
def eff_arr(j):
    jid = dict.__getitem__(j, "jid"); a0 = dict.__getitem__(j, "arr"); p = PRED.get(jid)
    if p is None: return a0
    r = REL.get(jid)
    if r is not None: return r
    now = time.time()
    if now - LASTCHK.get(jid, 0.0) < 0.01: return INF
    LASTCHK[jid] = now; f = f"{CDIR}/done_{p}" if CDIR else None
    if f and os.path.exists(f):
        try: te = float(open(f).read().strip())
        except Exception: te = now - T0
        REL[jid] = max(a0, te); return REL[jid]
    return INF
class CJ(dict):
    def __getitem__(s, k): return eff_arr(s) if k == "arr" else dict.__getitem__(s, k)
    def get(s, k, d=None): return eff_arr(s) if k == "arr" else dict.get(s, k, d)
_orig_load = json.load
def _load(fp, *a, **kw):
    o = _orig_load(fp, *a, **kw)
    if os.path.abspath(getattr(fp, "name", "") or "") == JOBS and isinstance(o, list):
        return [CJ(x) for x in o]
    return o
json.load = _load
def _dump():
    if not CDIR or not os.path.isdir(CDIR): return
    try:
        out = dict(chain=CH_ON, wrapper="ctlwrap_v3c.py", controller=os.path.basename(CTL_PY),
                   release={jid: REL.get(jid) for jid in PRED}, pred=PRED)
        json.dump(out, open(f"{CDIR}/chain_release.json", "w"))
    except Exception: pass
atexit.register(_dump)
sys.argv = [CTL_PY] + ARGS
sys.path.insert(0, os.path.dirname(os.path.abspath(CTL_PY)))
runpy.run_path(CTL_PY, run_name="__main__")
