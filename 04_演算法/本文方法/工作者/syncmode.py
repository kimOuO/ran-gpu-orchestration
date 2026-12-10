# syncmode.py（11-27 新增，做法 C「AI 等待不空轉」；不改任何既有檔）。由 w_b.py 載入，AI 工作者專用；實體層不用。
# 環境變數 SYNCMODE（預設 spin＝與現行完全相同，本模組什麼都不做）：
#   spin   ：不設任何旗標、同步照舊呼叫 torch.cuda.synchronize()（現行行為；CUDA 預設 AUTO，行程內 context 數 < 邏輯處理器數時＝忙等）
#   block  ：在任何 context 建立前，以 cuDevicePrimaryCtxSetFlags_v2 把主要 context 設成 CU_CTX_SCHED_BLOCKING_SYNC（0x04）；
#            Green Context 建好後逐一以 cuCtxGetFlags 讀回旗標，若沒繼承到 0x04，就切過去以 cuCtxSetFlags 補設（SYNCMODE_GREENSET=0 可關）。
#            同步仍呼叫 torch.cuda.synchronize()（＝cudaDeviceSynchronize；官方文件：設了 BlockingSync 的裝置，主機執行緒會阻塞直到完成）。
#   yield  ：同 block，但旗標為 CU_CTX_SCHED_YIELD（0x02）；只作對照。
#   event  ：不動 context 旗標；同步改成「建一個 blocking=True 的 torch.cuda.Event → record → synchronize」
#            （＝cudaEventBlockingSync＋cudaEventSynchronize；官方文件：等這種事件的 CPU 執行緒會阻塞）。只同步目前的串流——本專案工作者只用預設串流。
#   both   ：block＋event。
# SYNCMODE_STRICT=1：block／yield 設旗標失敗就結束行程（代碼 3）；預設失敗時自動改用 event 並記錄。
# WAITMODE（Python 層等待，預設 poll＝與現行相同）：
#   poll   ：while time.time() < t: time.sleep(原步長)，逐字相同
#   coarse ：先一次睡到 t 前 COARSE_MARGIN_MS（預設 1.0 ms），剩下的照原步長輪詢——喚醒次數從每秒數千次降為每次等待數次，準時度不變（最後 1 ms 仍細輪詢）
# 所有實際結果（回傳碼、讀回的旗標、同步時真正生效的 context 旗標、行程 CPU 時間）記在 REPORT，由 w_b.py 寫進輸出 JSON 的 "syncmode" 欄。
import os, time, ctypes, resource
MODE = os.environ.get("SYNCMODE", "spin").strip().lower()
WAIT = os.environ.get("WAITMODE", "poll").strip().lower()
MARGIN = float(os.environ.get("COARSE_MARGIN_MS", "1.0")) / 1e3
STRICT = os.environ.get("SYNCMODE_STRICT", "0") == "1"
GREENSET = os.environ.get("SYNCMODE_GREENSET", "1") == "1"
assert MODE in ("spin", "block", "yield", "event", "both"), f"SYNCMODE={MODE} 不認得"
assert WAIT in ("poll", "coarse"), f"WAITMODE={WAIT} 不認得"
SCHED = {"block": 0x04, "both": 0x04, "yield": 0x02}.get(MODE, 0)   # CUctx_flags：AUTO 0x00、SPIN 0x01、YIELD 0x02、BLOCKING_SYNC 0x04、MASK 0x07
USE_EVENT = MODE in ("event", "both")
REPORT = dict(syncmode=MODE, waitmode=WAIT, sched_flag=SCHED, use_event=USE_EVENT, steps=[], green=[], sync_ctx={}, n_sync=0, n_wait=0, wait_sleeps=0)
_cu = None
def _lib():
    global _cu
    if _cu is None: _cu = ctypes.CDLL("libcuda.so.1")
    return _cu
def _log(*a): REPORT["steps"].append(" ".join(str(x) for x in a)); print("[syncmode]", *a, flush=True)
def pre_init():
    """必須在 gctx2.GC() 與任何 torch.cuda 呼叫之前執行（w_b.py 在執行工作者程式前呼叫）。"""
    global USE_EVENT
    REPORT["cpu_start"] = _cpu(); REPORT["wall_start"] = time.time()
    if not SCHED: _log("pre_init: 不改 context 旗標"); return
    cu = _lib(); r = cu.cuInit(0); dev = ctypes.c_int(); r2 = cu.cuDeviceGet(ctypes.byref(dev), 0)
    fl = ctypes.c_uint(); act = ctypes.c_int(); r3 = cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(fl), ctypes.byref(act))
    _log(f"cuInit {r} cuDeviceGet {r2} GetState {r3} flags_before 0x{fl.value:x} active {act.value}")
    new = (fl.value & ~0x07) | SCHED
    f = getattr(cu, "cuDevicePrimaryCtxSetFlags_v2", None) or cu.cuDevicePrimaryCtxSetFlags   # cuda.h 自 CUDA 11 起把無版本名 #define 成 _v2
    r4 = f(dev, ctypes.c_uint(new)); r5 = cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(fl), ctypes.byref(act))
    REPORT.update(primary_setflags_rc=r4, primary_flags_after=fl.value, primary_active_at_set=act.value)
    _log(f"PrimaryCtxSetFlags(0x{new:x}) -> {r4}; flags_after 0x{fl.value:x} active {act.value}")
    if r4 != 0 or (fl.value & 0x07) != SCHED:
        if STRICT: _log("STRICT：設旗標失敗，結束"); raise SystemExit(3)
        USE_EVENT = True; REPORT["use_event"] = True; REPORT["fallback_event"] = True; _log("設旗標失敗 → 改用 blocking event 同步")
def after_ctx(c, key):
    """Green Context 建好後呼叫：讀回它的旗標；沒有目標旗標就補設。最後切回原本的 current context。"""
    if not SCHED: return
    cu = _lib(); cur = ctypes.c_void_p(); cu.cuCtxGetCurrent(ctypes.byref(cur))
    rs = cu.cuCtxSetCurrent(c); fl = ctypes.c_uint(); rg = cu.cuCtxGetFlags(ctypes.byref(fl)); before = fl.value; rset = None
    if GREENSET and (before & 0x07) != SCHED:
        rset = cu.cuCtxSetFlags(ctypes.c_uint((before & ~0x07) | SCHED)); cu.cuCtxGetFlags(ctypes.byref(fl))
    cu.cuCtxSetCurrent(cur)
    e = dict(key=str(key), setcur_rc=rs, getflags_rc=rg, flags_inherited=before, setflags_rc=rset, flags_final=fl.value); REPORT["green"].append(e)
    _log(f"green {key}: 繼承旗標 0x{before:x}" + (f"，cuCtxSetFlags -> {rset}，最終 0x{fl.value:x}" if rset is not None else ""))
def patch_gc_class(mod):
    """包住 gctx2／gctx2r 的 GC：__init__ 與 add_range 建完後對每個新 context 呼叫 after_ctx。spin／event 模式不包。"""
    if not SCHED or getattr(mod.GC, "_syncmode_patched", False): return
    oi, oa = mod.GC.__init__, mod.GC.add_range
    def ni(s, ns):
        oi(s, ns)
        for k, c in s.ctx.items(): after_ctx(c, k)
    def na(s, key, a, b):
        r = oa(s, key, a, b); after_ctx(s.ctx[key], key); return r
    mod.GC.__init__, mod.GC.add_range, mod.GC._syncmode_patched = ni, na, True
def _note_ctx():
    """每個 context 第一次同步時記下：同步當下 current context 的旗標（證明旗標真的生效在 torch 用的那個 context 上）。"""
    try:
        cu = _lib(); cur = ctypes.c_void_p(); cu.cuCtxGetCurrent(ctypes.byref(cur)); k = str(cur.value)
        if k not in REPORT["sync_ctx"]:
            fl = ctypes.c_uint(); rc = cu.cuCtxGetFlags(ctypes.byref(fl)); REPORT["sync_ctx"][k] = dict(flags=fl.value, rc=rc)
    except Exception as e: REPORT["sync_ctx"]["err"] = repr(e)
_torch = None
def sync():
    """取代工作者裡的 torch.cuda.synchronize()。"""
    global _torch
    if _torch is None: import torch as _t; _torch = _t
    REPORT["n_sync"] += 1
    if REPORT["n_sync"] <= 64 or (REPORT["n_sync"] & 1023) == 0: _note_ctx()
    if USE_EVENT:
        e = _torch.cuda.Event(blocking=True); e.record(); e.synchronize()
    else: _torch.cuda.synchronize()
def wait_until(t, step):
    """取代 `while time.time() < t: time.sleep(step)`。poll＝逐字相同；coarse＝先一次睡到 t−MARGIN。"""
    REPORT["n_wait"] += 1
    if WAIT == "coarse":
        z = t - MARGIN - time.time()
        if z > 0: time.sleep(z); REPORT["wait_sleeps"] += 1
    while time.time() < t: time.sleep(step); REPORT["wait_sleeps"] += 1
def _cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return (r.ru_utime, r.ru_stime, r.ru_nvcsw, r.ru_nivcsw)
def mark(tag):
    """記一個時間點的行程 CPU 時間（w_b.py 在 T0 與結束時呼叫），事後算視窗內 CPU%。"""
    REPORT.setdefault("marks", []).append(dict(tag=tag, wall=time.time(), cpu=_cpu()))
def summary():
    m = REPORT.get("marks", [])
    if len(m) >= 2:
        g = [x for x in m if x["tag"] == "go"]; a, b = (g[0] if g else m[0]), m[-1]; w = b["wall"] - a["wall"]; REPORT["window_from"] = a["tag"]   # 作業：從放行（go）算起；其他角色：從 T0 算起
        if w > 0: REPORT.update(window_s=w, cpu_pct=100 * ((b["cpu"][0] - a["cpu"][0]) + (b["cpu"][1] - a["cpu"][1])) / w, user_pct=100 * (b["cpu"][0] - a["cpu"][0]) / w,
                                sys_pct=100 * (b["cpu"][1] - a["cpu"][1]) / w, vcs_per_s=(b["cpu"][2] - a["cpu"][2]) / w, ivcs_per_s=(b["cpu"][3] - a["cpu"][3]) / w)
    return REPORT
