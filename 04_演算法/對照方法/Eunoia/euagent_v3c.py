# euagent_v3c.py（11-30 新增，[8a1fe1·c39cc8]；P154 後續；euagent.py 的複本改寫，原檔未動）：Eunoia AI 端遮罩寫入器，支援「同一容器內行程陸續出現又結束」。
# 為什麼：run_v3c 每個容器承載同一 (cell, 模型) 的多個重訓實例，jobhost_v3c 在每個實例被放行時才起一個工作者子行程、做完就結束；
#   原 euagent.py 只在開頭找「一個」載入 libsmctrl 的行程、找到後就只寫它，之後的實例都不會被遮罩。
# 做法：與 euagent.py 相同的軌跡與寫入時刻（0.5 ms 格點、只在變動點寫、只用 sleep），另外每 --rescan 秒（預設 0.05）掃一次 /proc，
#   對新出現的 memfd:libsmctrl 行程 mmap 並「立刻寫入現在該有的值」；行程消失就關掉它的 mmap。每次寫入對所有已掛上的行程都寫。
#   摘要多：attached（每個掛上的行程：pid、掛上時刻〔相對 T0〕、掛上時離行程出現 memfd 的掃描延遲上界、結束時的 launch_seen_n）、found＝至少掛上一個。
#   找不到任何行程不算錯（實例可能都沒被放行）；--find-timeout 不再使用。
import os, sys, time, json, mmap, struct, argparse
def ai_mask(t): return (1 << int(t)) - 1
if __name__ == "__main__":
    import numpy as np
    ap = argparse.ArgumentParser(); ap.add_argument("--traj"); ap.add_argument("--t0", type=float); ap.add_argument("--dur", type=float); ap.add_argument("--out"); ap.add_argument("--floor", type=int, default=8)
    ap.add_argument("--find-timeout", type=float, default=600.0); ap.add_argument("--rescan", type=float, default=0.05); ap.add_argument("--dry", action="store_true"); A = ap.parse_args()
    AI = np.load(A.traj).astype(np.int64); chg = np.flatnonzero(np.diff(AI)) + 1; n = len(AI)
    res = dict(traj=A.traj, t0=A.t0, n_changes=int(len(chg)), writes=0, late_us=None, found=False, agent="euagent_v3c.py", attached=[])
    me = os.getpid(); MM = {}; INFO = {}; late = []; cur = ai_mask(A.floor)
    def scan():
        if A.dry: return
        alive = set()
        for p in os.listdir("/proc"):
            if not p.isdigit() or int(p) == me: continue
            pid = int(p); alive.add(pid)
            if pid in MM: continue
            try:
                for f in os.listdir(f"/proc/{p}/fd"):
                    try:
                        if "memfd:libsmctrl" in os.readlink(f"/proc/{p}/fd/{f}"):
                            fd = os.open(f"/proc/{p}/fd/{f}", os.O_RDWR); size = os.fstat(fd).st_size; m = mmap.mmap(fd, size); os.close(fd)
                            struct.pack_into("<Q", m, 0, cur); MM[pid] = m
                            INFO[pid] = dict(pid=pid, t_attach=round(time.time() - A.t0, 4), memfd_size=size, initial_mask=None); res["found"] = True; break
                    except OSError: pass
            except OSError: pass
        for pid in [x for x in MM if x not in alive]:
            m = MM.pop(pid)
            try:
                if m.size() > 16: INFO[pid]["launch_seen_n"] = int(struct.unpack_from("<Q", m, 16)[0])
                m.close()
            except Exception: pass
            INFO[pid]["t_gone"] = round(time.time() - A.t0, 4)
    def write(v):
        for m in MM.values():
            try: struct.pack_into("<Q", m, 0, v)
            except Exception: pass
    def dump(final=False):
        r = dict(res); L = np.array(late[-200000:]) if late else None
        if L is not None and len(L): r["late_us"] = dict(n=int(len(late)), p50=float(np.percentile(L, 50)), p99=float(np.percentile(L, 99)), max=float(L.max()))
        for pid, m in MM.items():
            try:
                if m.size() > 16: INFO[pid]["launch_seen_n"] = int(struct.unpack_from("<Q", m, 16)[0])
            except Exception: pass
        r["attached"] = list(INFO.values()); r["n_attached"] = len(INFO); r["launch_seen_n"] = sum(x.get("launch_seen_n", 0) for x in INFO.values())
        r["final"] = final; tmp = A.out + ".tmp"; json.dump(r, open(tmp, "w")); os.replace(tmp, A.out)
    scan(); write(cur); res["writes"] += 1; tdump = time.time(); tscan = time.time()
    t_stop = A.t0 + min(A.dur, n * 0.0005)
    while True:
        now = time.time()
        if now >= t_stop: break
        if now - tscan >= A.rescan: scan(); tscan = now
        i = int((now - A.t0) / 0.0005)
        if i >= 0:
            v = ai_mask(AI[min(i, n - 1)])
            if v != cur:
                cur = v; write(v); res["writes"] += 1
                k = int(np.searchsorted(chg, i, "right")) - 1
                if k >= 0: late.append((now - (A.t0 + chg[k] * 0.0005)) * 1e6)
            k = int(np.searchsorted(chg, i, "right")); due = A.t0 + (chg[k] * 0.0005 if k < len(chg) else n * 0.0005)
        else: due = A.t0
        if now - tdump > 2.0: dump(); tdump = now
        d = min(due, t_stop, tscan + A.rescan) - time.time()
        if d > 0: time.sleep(d)
    cur = ai_mask(A.floor); write(cur); res["writes"] += 1; dump(True)
