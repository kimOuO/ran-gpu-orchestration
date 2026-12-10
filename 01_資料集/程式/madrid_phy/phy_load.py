# -*- coding: utf-8 -*-
"""依 3GPP 規範把「一個上行時槽的排程」換成 LDPC 碼塊數與碼率。
來源（11-19 下載原文核對條號；公式本體在 docx 中為方程物件，依條文結構實作）：
  TS 38.214 V18.11.0 §6.1.4.2（PUSCH 的 TBS 依 §5.1.3.2 步驟）、§6.1.4.1／Table 5.1.3.1-2（MCS 表 2：Qm、R×1024）、Table 5.1.3.2-1（Ninfo≤3824 的 TBS 表，tbs_table.txt）
  TS 38.212 V18.8.0 §6.2.2（UL-SCH 的 LDPC 基圖選擇）、§6.2.3→§5.2.2（碼塊分段：BG1 Kcb=8448、BG2 Kcb=3840、每塊 CRC 24 位元）
  最多迭代次數：NVIDIA cuPHY 25.3.2 pusch_rx.cpp 的 LUT 規則（頻譜效率 >7.2→7、<0.4→20、其餘 10）"""
import math, os
MCS2 = [(2,120),(2,193),(2,308),(2,449),(2,602),(4,378),(4,434),(4,490),(4,553),(4,616),(4,658),(6,466),(6,517),(6,567),(6,616),(6,666),(6,719),(6,772),(6,822),(6,873),(8,682.5),(8,711),(8,754),(8,797),(8,841),(8,885),(8,916.5),(8,948)]
TBS_TAB = [int(x) for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tbs_table.txt")).read().split(",")]
def tbs(n_prb, mcs, layers=4, n_symb=14, n_dmrs_re=24, n_oh=0):
    qm, r1024 = MCS2[mcs]; R = r1024 / 1024
    nre = min(156, 12 * n_symb - n_dmrs_re - n_oh) * n_prb      # §5.1.3.2 步驟 1
    ninfo = nre * R * qm * layers                                # 步驟 2
    if ninfo <= 0: return 0, R, qm
    if ninfo <= 3824:                                            # 步驟 3
        n = max(3, math.floor(math.log2(ninfo)) - 6)
        nq = max(24, 2 ** n * math.floor(ninfo / 2 ** n))
        return next(t for t in TBS_TAB if t >= nq), R, qm
    n = math.floor(math.log2(ninfo - 24)) - 5                    # 步驟 4
    nq = max(3840, 2 ** n * round((ninfo - 24) / 2 ** n))
    if R <= 0.25:
        C = math.ceil((nq + 24) / 3816); return 8 * C * math.ceil((nq + 24) / (8 * C)) - 24, R, qm
    if nq > 8424:
        C = math.ceil((nq + 24) / 8424); return 8 * C * math.ceil((nq + 24) / (8 * C)) - 24, R, qm
    return 8 * math.ceil((nq + 24) / 8) - 24, R, qm
def code_blocks(A, R):
    if A <= 0: return 0, 1
    bg = 2 if (A <= 292 or (A <= 3824 and R <= 0.67) or R <= 0.25) else 1   # 38.212 §6.2.2
    B = A + (24 if A > 3824 else 16)                                         # TB CRC（§6.2.1）
    kcb = 8448 if bg == 1 else 3840
    return (1 if B <= kcb else math.ceil(B / (kcb - 24))), bg                # §5.2.2
def max_iters(mcs):
    qm, r1024 = MCS2[mcs]; se = qm * r1024 / 1024
    return 7 if se > 7.2 else (20 if se < 0.4 else 10)
if __name__ == "__main__":
    print("MCS | Qm | R | TBS(273 PRB,4 層,14 符號,DMRS 24 RE) | 碼塊數 | 基圖 | 最多迭代")
    for m in range(28):
        A, R, qm = tbs(273, m); C, bg = code_blocks(A, R); print(f"{m:2d} | {qm} | {R:.3f} | {A:7d} | {C:4d} | BG{bg} | {max_iters(m)}")
