# resv_v8.py（11-30 Weaver 甲；由 resv_v2.py 複製，原檔未動）：只把支援的 SM 階換成 8,16,…,80,84（weaver_shape_v8.py 的階）；其餘逐字相同。
# resv_v2.py（11-27 階段 1；由 resv.py＋resvWv.py＋resvY.py＋resvEu.py 合併複製，原檔未動）：v2 所有工作者與控制器共用的「第一層軌跡」來源。
# grid／fwdmax／hold／trailmax 與 resv.py 逐字相同（hold 規則、0.5 ms 格點、因果性不變）。差別只在 traj() 認得的模式：
#   hold:H[:L]   本方法（與 holdz:H 同一條軌跡；holdz 只是實體層改讀 mkplanz_v2 的檔）——grid 讀排程檔第 3 欄＝mkplan2 的 SM 決策
#   traj:<名稱>  Weaver（weaver_shape_v2.py）與 YinYangRAN（yyr.py plan --trajdir v2/traj）離線算好的 AI 讓出軌跡：v2/traj/<名稱>.npy
#   eu:<名稱>    Eunoia 第二層查表用的階軌跡：v2/trajEu/<名稱>_lv.npy（eunoia_pred_v2.py gen）
#   static:N／none → None（與 resv.py 相同）。不支援 slow／fast（v2 不用；它們看未來 80 ms，見 08 檔 6.1）。
import os, numpy as np
SMS = list(range(8, 84, 8)) + [84]   # v8（Weaver 甲）：8,16,…,80,84
HERE = os.path.dirname(os.path.abspath(__file__))
def grid(plan):
    P = np.loadtxt(plan); G = np.full(int(P[-1, 0] // 500) + 2, 16, dtype=np.int32); G[(P[:, 0] // 500).astype(int)] = P[:, 2].astype(int); return G
def fwdmax(G, look_ms):   # 往後 look 毫秒內的最大需求（look=0 即當下）
    w = int(look_ms / 0.5)
    if w <= 0: return G.copy()
    pad = np.concatenate([G, np.full(w, 16, dtype=np.int32)]); return np.lib.stride_tricks.sliding_window_view(pad, w + 1).max(axis=1)
def hold(G, hold_ms, look_ms=0.0):
    """與 resv.py 逐字相同：需求高於目前階 → 立刻升；連續 hold_ms 都只需較低階 → 降一階。"""
    need = np.searchsorted(SMS, fwdmax(G, look_ms)).tolist(); h = max(1, int(hold_ms / 0.5)); R = np.empty(len(need), dtype=np.int32); cur = 0; below = 0
    for i, n in enumerate(need):
        if n > cur: cur = n; below = 0
        elif n < cur:
            below += 1
            if below >= h: cur -= 1; below = 0
        else: below = 0
        R[i] = SMS[cur]
    return R
def _load(path, what):
    F = np.load(path).astype(np.int32); bad = set(np.unique(F).tolist()) - set(SMS)
    if bad: raise ValueError(f"{what} {path} 內有不支援的 SM 階 {sorted(bad)}；支援 {SMS}")
    return F
def trajpath(name): return os.path.join(HERE, "traj", name + ".npy")
def eupath(name): return os.path.join(HERE, "trajEu", name + "_lv.npy")
def traj(mode, plan, look=80.0):
    if mode.startswith("hold:"):
        p = mode.split(":"); return hold(grid(plan), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
    if mode.startswith("traj:"): return _load(trajpath(mode.split(":", 1)[1]), "traj")
    if mode.startswith("eu:"): return _load(eupath(mode.split(":", 1)[1]), "eu 階軌跡")
    if mode.startswith("static:") or mode == "none": return None
    raise ValueError(f"resv_v2：不支援的第一層模式 {mode}（v2 只用 holdz／hold、static、none、traj、eu）")
def trailmax(F, win_ms):   # 過去 win 毫秒內的最大值（准入用的較慢包絡）
    w = int(win_ms / 0.5)
    if w <= 0: return F
    pad = np.concatenate([np.full(w, 16, dtype=np.int32), F]); return np.lib.stride_tricks.sliding_window_view(pad, w + 1).max(axis=1)
