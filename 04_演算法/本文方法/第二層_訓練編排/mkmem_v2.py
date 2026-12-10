#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkmem_v2（11-27 階段 1b，P92 甲）：記憶體准入規則的參數 → v2/mem_v2.json（所有 v2 控制器共用；run_v2.sh 一律傳 --mem）。
每個模型的估計＝既有 nvidia-smi 快照（S/out/*_smi.txt）中同模型行程的最大值（MiB）；快照與行程→模型的對應方式：
  SB_n27_a1_b_{beam,lstm64,qoe}_smi.txt：單獨一個作業（block、w_b+w_dynW、無 Green Context），一個 python 行程＝該模型；
  SB_n27_a24_b_smi.txt、SB_n27_b2_A_smi.txt：24 個（beam:8,lstm64:8,qoe:8）；以大小分群（>1000 MiB＝beam）；lstm64／qoe 兩群（368–374 MiB）無法逐一區分，兩者都取該群最大值；
  WVF_T_o2_smi.txt、WVF_o_o2_smi.txt：24 作業（jobs_FA 順序；pid 遞增＝啟動順序：推論、beam0、lstm640、qoe0、…），可逐一對應。
上限＝A40 總量 − 驅動保留 570 − 實體層 − MPS server − 推論 − 安全餘量（階段 1c 加扣驅動保留）；Mudi 以 MPS 百分比致動時另扣 shadow_infer_mb（換手時影子推論與舊推論同時常駐）。推論（c 份 B11M＋c 份 Q150）沒有實測：以舊推論行程（1 份 B11M、批 80）772 MiB＋15×42 MiB（B11M 權重 fp32）
  ＋16×2 MiB（Q150）≈ 1.4 GB，取 2048 MiB；安全餘量 2048 MiB（行程結束到記憶體真正釋放的時間差、快取配置器成長、估計誤差）。上 GPU 後以推論 JSON 的 gpu_mem_reserved_mb 與快照核對。"""
import os, re, glob, json, collections
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(os.path.dirname(H), "out")
FA = [j["model"] for j in json.load(open(os.path.join(os.path.dirname(H), "jobs_FA.json")))]
def rows(f):
    R = collections.defaultdict(list)
    for l in open(f):
        m = re.match(r"\|\s+(\d)\s+N/A\s+N/A\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)MiB", l)
        if m: R[m.group(1)].append((int(m.group(2)), m.group(3), m.group(4), int(m.group(5))))
    return R
E = collections.defaultdict(list); src = []
for m in ("beam", "lstm64", "qoe"):
    for g, rs in rows(os.path.join(O, f"SB_n27_a1_b_{m}_smi.txt")).items():
        py = [r for r in rs if r[2] == "python"]; E[m] += [r[3] for r in py]; src.append(f"SB_n27_a1_b_{m}_smi.txt gpu{g}: {[r[3] for r in py]}")
for f in ("SB_n27_a24_b_smi.txt", "SB_n27_b2_A_smi.txt"):
    for g, rs in rows(os.path.join(O, f)).items():
        py = [r[3] for r in rs if r[2] == "python"]
        if len(py) < 24: continue
        big = [v for v in py if v > 1000]; small = [v for v in py if v <= 1000]; E["beam"] += big; E["lstm64"] += small; E["qoe"] += small; src.append(f"{f} gpu{g}: beam 群 {min(big)}–{max(big)}、小群 {min(small)}–{max(small)}")
for f in ("WVF_T_o2_smi.txt", "WVF_o_o2_smi.txt"):
    for g, rs in rows(os.path.join(O, f)).items():
        py = sorted(r for r in rs if r[2] == "python")
        if len(py) != 25: continue
        E["infer_old_b80"].append(py[0][3])
        for mm, r in zip(FA, py[1:]): E[mm].append(r[3])
        E["phy"] += [r[3] for r in rs if "ldpc" in r[2]]; E["mps_server"] += [r[3] for r in rs if "mps-server" in r[2]]; src.append(f"{f} gpu{g}: 逐一對應 jobs_FA")
# 階段 1e（P100）：推論改為實測值。V2S1e_ours（holdz:200，--serve conc＋cudaMallocAsync，5 階×16 條 stream，c=16）nvidia-smi 推論行程 5,240 MiB（記憶池 reserved 最高 4,864、used 最高 1,448）；
#   取 ×1.25 再進位到 256 的倍數 → 6,656 MiB（none／eu 只有 1 個 context，實際更小；同一值也當 Mudi 影子推論）。1d（快取配置器）實測 14,650 MiB、1c 以前（依序）862 MiB reserved。
INFER_MEAS = 5240; INFER = -(-int(INFER_MEAS * 1.25) // 256) * 256
TOTAL = 46068; RESERVED = 570; MARGIN = 2048; SHADOW = INFER; PHY = max(E["phy"]); MPS = max(E["mps_server"] or [28])   # 階段 1c：扣掉驅動保留（nvidia-smi memory.reserved＝570 MiB，複核 22:4x 兩張卡實查）
est = {m: max(E[m]) for m in ("beam", "lstm64", "qoe")}
cap = TOTAL - RESERVED - PHY - MPS - INFER - MARGIN
out = dict(cap_mb=cap, est_mb=est, total_mb=TOTAL, reserved_mb=RESERVED, shadow_infer_mb=SHADOW, phy_mb=PHY, mps_server_mb=MPS, infer_mb=INFER, infer_measured_mb=INFER_MEAS, infer_source="out/V2S1e_ours_snap_nvsmi.txt（推論行程 5240MiB）、out/V2S1e_ours_infer.json mempool", margin_mb=MARGIN, infer_old_b80_mb=max(E["infer_old_b80"]),
           obs={k: sorted(set(v)) for k, v in E.items()}, sources=src, rule="已載入作業的估計記憶體＋新作業估計 > cap_mb 時新作業等待；沒有任何作業載入時一律放行（避免死結）")
json.dump(out, open(os.path.join(H, "mem_v2.json"), "w"), ensure_ascii=False, indent=1)
print("MKMEM_OK cap", cap, "MiB est", est, "phy", PHY, "mps", MPS, "infer", INFER, "margin", MARGIN)
for c in (16, 10, 8, 4): print(f"  c={c}：全部作業同時載入需 {c * sum(est.values())} MiB {'> 上限，會等待' if c * sum(est.values()) > cap else '≤ 上限'}")
