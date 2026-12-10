# 在 import torch 之前呼叫 setup(ns)：為每個 n 建一個「切掉前 n 個 SM 後剩下的」green context，回傳可切換的物件。
import ctypes, time
class GC:
    def __init__(s, ns):
        cu = s.cu = ctypes.CDLL("libcuda.so.1")
        def ck(r, w):
            if r != 0: raise RuntimeError(f"{w} -> {r}")
        s.ck = ck; ck(cu.cuInit(0), "cuInit"); dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        pc = ctypes.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(pc), dev), "retain"); ck(cu.cuCtxSetCurrent(pc), "setcur"); s.primary = pc
        buf = lambda: (ctypes.c_ubyte * 256)(); allr = buf(); ck(cu.cuDeviceGetDevResource(dev, allr, 1), "getres"); s.ctx = {}
        for n in ns:
            g, rem = buf(), buf(); ng = ctypes.c_uint(1); ck(cu.cuDevSmResourceSplitByCount(g, ctypes.byref(ng), allr, rem, 0, n), "split")
            desc = ctypes.c_void_p(); ck(cu.cuDevResourceGenerateDesc(ctypes.byref(desc), rem, 1), "desc")
            gc = ctypes.c_void_p(); ck(cu.cuGreenCtxCreate(ctypes.byref(gc), desc, dev, 1), "greenctx")
            c = ctypes.c_void_p(); ck(cu.cuCtxFromGreenCtx(ctypes.byref(c), gc), "fromgreen"); s.ctx[n] = c
        s._dev, s._allr, s._buf = dev, allr, buf
    def add_range(s, key, a, b):
        """建一個只含第 a 到 a+b-1 個 SM 的 green context（a、b 須為 8 的倍數），存成 s.ctx[key]；回傳實際 SM 數。
        做法：一次把整張卡切成 10 組、每組 8 個 SM（結構大小 144 位元組、SM 數在偏移 96；11-23 以 t_split.py 實測），再把連續幾組合成一個描述。"""
        cu, ck = s.cu, s.ck; SZ = 144; assert a % 8 == 0 and b % 8 == 0 and b > 0 and a + b <= 80
        g = (ctypes.c_ubyte * (SZ * 12))(); rem = (ctypes.c_ubyte * 512)(); ng = ctypes.c_uint(10)
        ck(cu.cuDevSmResourceSplitByCount(g, ctypes.byref(ng), s._allr, rem, 0, 8), "split10x8"); nr = b // 8
        sub = (ctypes.c_ubyte * (SZ * nr)).from_buffer(g, (a // 8) * SZ); s._keep = (g, sub)
        desc = ctypes.c_void_p(); ck(cu.cuDevResourceGenerateDesc(ctypes.byref(desc), sub, nr), "desc")
        gc = ctypes.c_void_p(); ck(cu.cuGreenCtxCreate(ctypes.byref(gc), desc, s._dev, 1), "greenctx")
        c = ctypes.c_void_p(); ck(cu.cuCtxFromGreenCtx(ctypes.byref(c), gc), "fromgreen"); s.ctx[key] = c
        out = (ctypes.c_ubyte * 512)(); ck(cu.cuGreenCtxGetDevResource(gc, out, 1), "getres"); return int.from_bytes(bytes(out[96:100]), "little")
    def use(s, n):
        t = time.perf_counter(); s.ck(s.cu.cuCtxSetCurrent(s.ctx[n]), "switch"); return (time.perf_counter() - t) * 1e6
    def use_primary(s):
        t = time.perf_counter(); s.ck(s.cu.cuCtxSetCurrent(s.primary), "switch"); return (time.perf_counter() - t) * 1e6
