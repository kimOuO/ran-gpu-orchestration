# yyr_post.py（11-26 新增）：YinYangRAN 對照的事後整理。只讀量測輸出，不碰 GPU。
#   yyr_post.py one <輪次名稱> [--eps 0.1] [--traj <軌跡名稱>] [--mode static:48|none]   印一行摘要（YYRPOST …），並寫 YYR/YYR_post_<輪次名稱>.json
#   yyr_post.py cal  <不保護的輪次> <lite 輪次,…（依 ε 由大到小）> <lite_rc 輪次> <full_rc 輪次> [<full 理想預知輪次>]   校準的四項趨勢判定
#   yyr_post.py smoke <輪次名稱>                                                         煙霧測試判定（runY.sh／w_dynY.py／ctlY.py 是否照預期動作）
#   yyr_post.py ds <資料.npz>                                                            各保留階的可靠度表（份額愈大可靠度愈高？）
# 兩種可靠度口徑（都報，不混用）：
#   (甲) YinYangRAN 自己的口徑：每秒可靠度（該秒 1 ms 內解完的時槽比例）的 0.5% 分位數是否 ≥ 1−ε。原文評估的 ε 是 0.01–0.25。
#        每秒只有約 160–200 個上行時槽，一個超時就是 0.5–0.6%，所以 ε＜約 0.006 在這個口徑下等於「該秒一個都不能超時」，解析度到此為止。
#   (乙) 本文關心的口徑：整輪的總超時比例是否 ≤ 0.1%（99.9%）。這不是 YinYangRAN 的設計目標，只做事後對照；
#        一輪 890 秒約 15 萬個時槽，0.1% 約 150 個；超時常成串出現、每個設定只跑一輪，所以不附信賴區間，差距在 0.0x 個百分點內不宜下結論。
# 整輪總比例沿用 runW.sh 的算法（丟掉前 200 列暖機、其餘全算），才能與其他對照的 RESJ 行直接比。
import sys, os, json, glob, csv, numpy as np
S = os.path.dirname(os.path.abspath(__file__)); O = S + "/out/"

def opt(name, default): return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

def one(n, eps=None, traj="", mode=""):
    r = list(csv.DictReader(open(O + n + "_ldpc.csv"))); t = np.array([float(x["sched_us"]) for x in r]) / 1e6; ncb = np.array([int(x["ncb"]) for x in r]); lat = np.array([float(x["lat_us"]) for x in r]); smc = np.array([int(float(x["sm"])) for x in r])
    idx = np.arange(len(r)); w = idx >= 200; miss = int(np.sum(lat[w] > 1000)); tot = int(w.sum()); res = dict(run=n, slots=tot, miss=miss, miss_pct=miss / tot * 100, meets_999=bool(miss / tot <= 0.001))
    lab = w & (ncb > 0); k = t.astype(int); cnt = np.bincount(k[lab]); good = np.bincount(k[lab], weights=(lat[lab] <= 1000).astype(float)); v = cnt >= 20; z = good[v] / cnt[v]
    res.update(seconds=int(v.sum()), rel_min=float(z.min()), rel_q005=float(np.quantile(z, 0.005)), sec_with_miss_pct=float(np.mean(z < 1) * 100), sec_ge_09_pct=float(np.mean(z >= 0.9) * 100), sec_ge_099_pct=float(np.mean(z >= 0.99) * 100))
    if eps is not None: res.update(eps=eps, yyr_ok=bool(res["rel_q005"] >= 1 - eps))
    if mode.startswith("static:"): res.update(mean_sm=float(mode.split(":")[1]), reconfigs=0)
    elif mode == "none": res.update(mean_sm=0.0, reconfigs=0)
    else: ps = smc[np.r_[True, np.diff(k) != 0]]; res.update(mean_sm=float(smc.mean()), reconfigs=int(np.sum(np.diff(ps) != 0)))   # 排程檔第三欄＝該時槽實體層用的 SM 數
    if traj and os.path.exists(f"{S}/traj/{traj}.json"): j = json.load(open(f"{S}/traj/{traj}.json")); res.update(mean_sm=j["mean_sm"], plan_mean_sm=j["mean_sm"], plan_reconfigs=j["reconfigs"], alg=j["alg"], fc=j.get("fc", ""), under_need_ratio=j["under_need_ratio"])
    J = [json.load(open(f)) for f in glob.glob(O + n + "_job_*.json")]; fin = [x for x in J if x.get("finished")]
    res.update(jobs=len(J), finished=len(fin), steps=int(sum(x.get("steps", 0) for x in J)), comp_mean=(float(np.mean([x["end"] for x in fin])) if fin else None), comp_max=(float(np.max([x["end"] for x in fin])) if fin else None),
               switches=int(sum(x.get("switches", 0) for x in J)), rcfg_ms=(J[0].get("rcfg_ms", 0) if J else 0), rcfg_slept_s=float(sum(x.get("rcfg_slept_s", 0) for x in J)), pauses=int(sum(len(x.get("pauses", [])) for x in J)))
    try: i = json.load(open(O + n + "_infer.json")); res.update(inf_miss_pct=i["miss_ratio"] * 100, inf_p99=i["p99"])
    except Exception: res.update(inf_miss_pct=None, inf_p99=None)
    os.makedirs(S + "/YYR", exist_ok=True); json.dump(res, open(f"{S}/YYR/YYR_post_{n}.json", "w"))
    f = lambda x, p="%.1f": "—" if x is None else p % x
    return (f"YYRPOST {n:26s} 實體層超時 {res['miss_pct']:.3f}%（{miss}/{tot}；99.9% {'達標' if res['meets_999'] else '未達'}）｜每秒可靠度 最低 {res['rel_min']:.3f} 0.5%分位 {res['rel_q005']:.4f}"
            + (f"（ε={eps}：{'達標' if res['yyr_ok'] else '未達'}）" if eps is not None else "") + f" 有超時的秒 {res['sec_with_miss_pct']:.1f}%｜平均SM {res['mean_sm']:.1f} 重設 {res['reconfigs']}"
            + f"｜訓練 完成 {len(fin)}/{len(J)} 平均 {f(res['comp_mean'])} 最慢 {f(res['comp_max'])} s 總步數 {res['steps']} 暫停 {res['pauses']} 重設停頓 {res['rcfg_slept_s']:.1f} s｜推論超時 {f(res['inf_miss_pct'], '%.2f')}% p99 {f(res['inf_p99'])} ms")

def load(n): return json.load(open(f"{S}/YYR/YYR_post_{n}.json"))

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if cmd == "one":
            e = opt("--eps", -1.0); print(one(sys.argv[2], e if e >= 0 else None, opt("--traj", ""), opt("--mode", "")))
        elif cmd == "smoke":
            n = sys.argv[2]; r = list(csv.DictReader(open(O + n + "_ldpc.csv"))); sms = sorted(set(int(float(x["sm"])) for x in r)); J = [json.load(open(f)) for f in glob.glob(O + n + "_job_*.json")]; c = json.load(open(O + n + "_ctl.json")); i = json.load(open(O + n + "_infer.json"))
            lv = sorted(set(e[1] for e in c["lv"])); ck = {"實體層有輸出且兩種份額都用到": len(r) > 1000 and len(sms) >= 2, "訓練工作者有切換": bool(J) and all(x.get("switches", 0) > 0 for x in J if x.get("steps", 0) > 0), "有工作者在重設視窗內停頓": any(x.get("rcfg_slept_s", 0) > 0 for x in J),
                  "訓練有進度": sum(x.get("steps", 0) for x in J) > 0, "推論不受重設停頓": not i.get("rcfg_on", True), "第二層跟到軌跡的保留階變化": len(lv) >= 2, "第二層有暫停與恢復": any(e[1] == "pause" for e in c["log"]) and any(e[1] == "resume" for e in c["log"])}
            ok = all(ck.values()); print(f"YYRSMOKE {n} {'PASS' if ok else 'FAIL'}｜" + "｜".join(f"{k}:{'是' if v else '否'}" for k, v in ck.items()) + f"｜實體層份額 {sms} 第二層保留階 {lv} 切換 {[x.get('switches') for x in J]} 停頓秒 {[round(x.get('rcfg_slept_s', 0), 2) for x in J]}"); sys.exit(0 if ok else 1)
        elif cmd == "ds":
            d = np.load(sys.argv[2]); A, Z = d["A"], d["Z"]; ss = sorted(set(A.tolist())); zm = [float(Z[A == s].mean()) for s in ss]
            print(f"YYRDS {os.path.basename(sys.argv[2])} 樣本 {len(Z)}｜" + "｜".join(f"SM {int(s)}: 平均 {Z[A == s].mean():.4f} 0.5%分位 {np.quantile(Z[A == s], 0.005):.3f} 低於0.99的秒 {np.mean(Z[A == s] < 0.99) * 100:.1f}%" for s in ss) + f"｜份額愈大平均可靠度愈高：{'是' if all(b >= a - 1e-4 for a, b in zip(zm, zm[1:])) else '否'}")
        elif cmd == "cal":
            none = load(sys.argv[2]); L = [load(x) for x in sys.argv[3].split(",")]; lrc, frc = load(sys.argv[4]), load(sys.argv[5]); orc = load(sys.argv[6]) if len(sys.argv) > 6 and not sys.argv[6].startswith("--") else None
            c1 = all(x["yyr_ok"] for x in L); c2 = all(b["mean_sm"] >= a["mean_sm"] - 1e-9 for a, b in zip(L, L[1:])); c3 = all(none["miss_pct"] > x["miss_pct"] for x in L); c4 = frc["reconfigs"] <= lrc["reconfigs"] and frc["steps"] >= lrc["steps"]
            print("YYRCAL 1 各 ε 的每秒可靠度 0.5% 分位達到 1−ε：", "是" if c1 else "否", [(x["eps"], round(x["rel_q005"], 4)) for x in L])
            print("YYRCAL 2 ε 愈小（愈嚴）平均份額愈大：", "是" if c2 else "否", [(x["eps"], round(x["mean_sm"], 1)) for x in L])
            print("YYRCAL 3 不保護的基準明顯較差（整輪超時 %）：", "是" if c3 else "否", "不保護", round(none["miss_pct"], 3), "Lite", [(x["eps"], round(x["miss_pct"], 3)) for x in L])
            print("YYRCAL 4 有重設代價（r＝0.5 秒）時 Full 的重設次數 ≤ Lite 且訓練步數 ≥ Lite：", "是" if c4 else "否", f"Lite 重設 {lrc['reconfigs']} 步數 {lrc['steps']}｜Full(ar) 重設 {frc['reconfigs']} 步數 {frc['steps']}" + (f"｜Full(理想預知，僅供上限參考) 重設 {orc['reconfigs']} 步數 {orc['steps']}" if orc else ""))
            print("YYRCAL 結論：", "四項趨勢都與原文一致" if c1 and c2 and c3 and c4 else "有項目不一致，正式比較前請先看上面各行（第 4 項不成立時，可能是 Full 在本平台上化為 Lite，見 sweep 表）")
        else: print("見檔頭說明")
    except Exception as e:
        print(f"YYRPOST {sys.argv[2] if len(sys.argv) > 2 else ''} ERROR {e!r}"); sys.exit(1)
