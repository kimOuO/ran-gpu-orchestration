# fresh_v1.py（12-04，[8a1fe1·c39cc8]；P203-D）：模型新鮮度（Age of Information）＝現在−最近一次做完的重訓的觸發時刻（作業檔原到達；不論是否過期；開場＝0）。
# 用法：python3 fresh_v1.py <輪名> <作業檔> <DUR>。只讀 out/<輪名>_job_*.json。輸出 out/<輪名>_fresh.json。
import sys, json, os, collections
def calc(N, JF, DUR, V=os.path.dirname(os.path.abspath(__file__))):
    J = json.load(open(JF)); RR = {}; by = collections.defaultdict(list); wd = wp = pr = 0.0; a = b = c = 0.0; nfin = 0
    for j in J:
        r = json.load(open(f"{V}/out/{N}_job_{j['jid']}.json")) if os.path.exists(f"{V}/out/{N}_job_{j['jid']}.json") else {}
        RR[j["jid"]] = r; s = (r.get("steps") or 0) / j["steps"] * j["est"]; a += s
        if r.get("finished") and r.get("end") is not None:
            nfin += 1; b += s; c += s * (r["end"] <= j["deadline"] + 1e-9); by[(j.get("chain", j["jid"]), j["model"])].append((r["end"], j["arr"]))
        elif r.get("aborted"): wd += s      # 被放棄（進度丟掉）
        else: pr += s                       # 結束時仍在進行／未放棄
    out = {}
    for m in ("beam", "lstm64", "qoe"):
        ch = sorted({j.get("chain", j["jid"]) for j in J if j["model"] == m}); me = []; mx = []
        for x in ch:
            ev = sorted(by.get((x, m), [])); t = 0.0; g = 0.0; s = 0.0; M = 0.0
            for e, arr in ev:
                e = min(e, DUR); M = max(M, e - g); s += ((e - g) ** 2 - (t - g) ** 2) / 2.0; t = e; g = max(g, arr)
            s += ((DUR - g) ** 2 - (t - g) ** 2) / 2.0; M = max(M, DUR - g); me.append(s / DUR); mx.append(M)
        den = {}; okc = {}
        for j in J:
            if j["model"] != m or j["deadline"] > DUR + 1e-6: continue
            cc = j.get("chain", j["jid"]); den[cc] = den.get(cc, 0) + 1; r = RR[j["jid"]]
            okc[cc] = okc.get(cc, 0) + int(bool(r.get("finished")) and r.get("end") is not None and r["end"] <= j["deadline"] + 1e-9)
        rate = sum(okc.values()) / max(1, sum(den.values())); w = min(((okc[q_] / den[q_], q_) for q_ in den), default=(None, None))
        out[m] = dict(attain=round(100 * rate, 1), attain_n=f"{sum(okc.values())}/{sum(den.values())}", worst_cell=w[1], worst=round(100 * w[0], 1) if w[0] is not None else None, mean_min=round(sum(me) / len(me) / 60, 2), max_min=round(max(mx) / 60, 2), cell_max_min=[round(x / 60, 1) for x in mx])
    return dict(run=N, all=round(a / DUR, 4), done=round(b / DUR, 4), ontime=round(c / DUR, 4), dropped_solo_s=round(wd), inprog_solo_s=round(pr), finished=nfin, fresh=out)
if __name__ == "__main__":
    N, JF, D = sys.argv[1], sys.argv[2], float(sys.argv[3]); r = calc(N, JF, D); json.dump(r, open(f"{os.path.dirname(os.path.abspath(__file__))}/out/{N}_fresh.json", "w"))
    f = r["fresh"]; print(f"{N:24s} 全部/做完/準時做完 {r['all']:.3f}/{r['done']:.3f}/{r['ontime']:.3f} 浪費(丟掉) {r['dropped_solo_s']} 未完成中 {r['inprog_solo_s']} | 達成率 波束 {f['beam']['attain']}%（{f['beam']['attain_n']}，最差 cell {f['beam']['worst']}%） lstm64 {f['lstm64']['attain']}% qoe {f['qoe']['attain']}% | 波束 新鮮度 平均 {f['beam']['mean_min']} 最大 {f['beam']['max_min']} 分 | lstm64 {f['lstm64']['mean_min']}/{f['lstm64']['max_min']} qoe {f['qoe']['mean_min']}/{f['qoe']['max_min']}")
