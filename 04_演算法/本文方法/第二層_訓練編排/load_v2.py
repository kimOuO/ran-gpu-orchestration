# load_v2.py（11-27 階段 1 新增）：v2 控制器共用的「推論負載」與「查表」工具。推論負載的唯一來源＝scen_v2.py mkinf 產生的 v2/inf/<SCEN>_c<C>.npz
# （與工作者 w_v2.py 讀的是同一個檔）；取代舊控制器的 --batch／--bsched 階梯。
#   InfLoad.req(now)       當下這個 80 ms 週期的總推論筆數 Σ_i n_i(k)（k＝floor(now/80 ms)，就是推論伺服器此刻手上那一批）
#   InfLoad.req_trail(now) 過去 nwin 毫秒（含當下）各週期總筆數的最大值——與保留階用 trailmax(rwin) 同一種「慢包絡」，避免每 80 ms 改一次查表鍵
#   InfLoad.key(now, keys) 查表鍵：第一個 ≥ req_trail 的鍵（超過最大鍵取最大鍵；與舊 curb() 的進位規則相同）
#   split_tab(TAB)         拆出表的 _meta；舊表（tab_W2.json 等，沒有 _meta）印 TAB_LEGACY 警告，V2_STRICT_TAB=1（評估段）時拒跑
# 新表（階段 3 重量）應帶 _meta：{"key": "req_per_period", "c": <cell 數>, "scen_seg": "tune", ...}；c 與推論計畫不符就拒跑。
import os, sys, json, numpy as np
class InfLoad:
    def __init__(s, path, nwin_ms=1000.0):
        z = np.load(path); s.path = path; s.N = z["n80"].astype(np.int64); s.per = float(z["per_ms"]) / 1e3; s.c = int(s.N.shape[1]); s.tot = s.N.sum(1); s.meta = json.loads(str(z["meta"]))
        w = max(0, int(round(nwin_ms / (s.per * 1e3))) - 1); s.nwin_ms = nwin_ms
        pad = np.concatenate([np.zeros(w, np.int64), s.tot]); s.trail = np.lib.stride_tricks.sliding_window_view(pad, w + 1).max(axis=1) if w > 0 else s.tot.copy()
    def _k(s, now): return int(min(max(now, 0.0) / s.per, len(s.tot) - 1))
    def req(s, now): return int(s.tot[s._k(now)])
    def req_trail(s, now): return int(s.trail[s._k(now)])
    def key(s, now, keys): v = s.req_trail(now); return next((t for t in keys if t >= v), keys[-1])
def split_tab(TAB, who, infl=None):
    meta = TAB.get("_meta"); data = {k: v for k, v in TAB.items() if not str(k).startswith("_")}
    if not (isinstance(meta, dict) and meta.get("key") == "req_per_period"):   # 舊表（沒有 _meta，或 _meta 不是 v2 的鍵定義，例如 tab_Corun.json 的 "static:48/80"）
        msg = f"TAB_LEGACY {who}: 表沒有 _meta（舊表；第三層鍵是舊的單一推論批次），v2 以「每 80 ms 總推論筆數」查表 → 階段 3 必須以新負載重量"
        print(msg, file=sys.stderr, flush=True)
        if os.environ.get("V2_STRICT_TAB") == "1": sys.exit(msg + "；V2_STRICT_TAB=1 拒跑")
    elif infl is not None and int(meta.get("c", -1)) != infl.c: sys.exit(f"{who}: 表的 c={meta.get('c')} 與推論計畫 c={infl.c} 不符")
    return data, meta
class MemGate:
    """P92 甲：所有 v2 第二層策略共同遵守的記憶體准入。作業在放行時才建 CUDA 環境、做完即結束行程釋放（w_v2.py --lazy 1），
    所以控制器只要記「已放行、還沒做完」的作業：估計和＋新作業估計 > cap_mb 就讓新作業等（暫停中的作業仍佔記憶體，照算）；沒有任何作業載入時一律放行。
    每次等待記 (jid, 開始等的時刻, 放行時刻, 等了幾秒)；整輪結束仍在等的記 (jid, 開始等的時刻, None, None)。參數檔＝mkmem_v2.py 產生的 mem_v2.json。"""
    def __init__(s, path, J, shadow=False):
        if not path or not os.path.exists(path): sys.exit(f"v2 控制器：缺記憶體准入參數 --mem（v2/mem_v2.json），目前「{path}」")
        M = json.load(open(path)); s.cap = float(M["cap_mb"]); s.est = {k: float(v) for k, v in M["est_mb"].items()}; s.path = path
        miss = sorted({j["model"] for j in J} - set(s.est))
        if miss: sys.exit(f"v2 控制器：mem_v2.json 沒有模型 {miss} 的記憶體估計")
        s.shadow = bool(shadow) and float(M.get("shadow_infer_mb", 0)) > 0
        if s.shadow: s.cap -= float(M["shadow_infer_mb"])   # 階段 1c：Mudi（MPS）換手時影子推論與舊推論同時常駐，上限再扣一份推論
        s.loaded = {}; s.wait0 = {}; s.log = []; s.peak = 0.0
    def used(s): return sum(s.loaded.values())
    def need(s, j): return s.est[j["model"]]
    def fits(s, j, pend=0.0):   # 不改狀態的試算：已載入＋本輪已選定的新作業（pend）＋j 是否在上限內；沒有任何作業載入且本輪還沒選時一律可
        if j["jid"] in s.loaded: return True
        if not s.loaded and pend <= 0: return True
        return s.used() + pend + s.need(j) <= s.cap + 1e-9
    def block(s, j, now): s.wait0.setdefault(j["jid"], now)   # 因記憶體（或排在被擋的作業之後）而等待
    def block_all(s, js, now):
        for j in js: s.block(j, now)
    def admit(s, j, now):
        jid = j["jid"]; need = s.est[j["model"]]
        if jid in s.loaded: return True
        if s.loaded and s.used() + need > s.cap + 1e-9:
            s.wait0.setdefault(jid, now); return False
        s.loaded[jid] = need; s.peak = max(s.peak, s.used())
        if jid in s.wait0: t = s.wait0.pop(jid); s.log.append((jid, round(t, 3), round(now, 3), round(now - t, 3)))
        return True
    def release(s, jid, now=None): s.loaded.pop(jid, None)
    def summary(s, now=None):
        w = [x[3] for x in s.log]; pend = [(k, round(t, 3), None, None) for k, t in s.wait0.items()]
        return dict(cap_mb=s.cap, shadow=s.shadow, est_mb=s.est, mem=s.path, peak_mb=s.peak, waits=len(s.log), wait_total_s=round(sum(w), 3), wait_max_s=round(max(w), 3) if w else 0.0,
                    still_waiting_at_end=len(pend), log=s.log + pend)
if __name__ == "__main__":   # run_v2.sh 起容器前的查表檢查：python3 load_v2.py checktab <表.json> <推論計畫.npz>（Mudi 的 --mtab 以其 meta 當 _meta）
    if len(sys.argv) >= 4 and sys.argv[1] == "checktab":
        T = json.load(open(sys.argv[2])); T = {"_meta": T.get("meta")} if "curves" in T and "meta" in T else T
        split_tab(T, f"run_v2 checktab {os.path.basename(sys.argv[2])}", InfLoad(sys.argv[3])); print("CHECKTAB_OK", sys.argv[2])
