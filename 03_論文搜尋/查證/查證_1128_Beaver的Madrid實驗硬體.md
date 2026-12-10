# 查證 1128：Beaver 的 Madrid 實驗用了什麼硬體與負載

查證時間：2026-11-28 01:43–01:46（`date`）。來源：Beaver arXiv 2610.02522v1（Yao 等，Duke，2026-10-01）全文 PDF；Weaver arXiv 2609.35276v1 全文 PDF。兩份都下載後用 pdftotext 逐字搜尋，本次都有打開。
標記：✓ 原文逐字有寫；◐ 間接（圖的刻度、推論，或一般規格未在本次打開）；✗ 原文沒寫。

## 一、摘要表：Madrid 實驗（§6.2 "Beaver under dynamic vRAN workloads"、圖 11 上半）

| 項目 | Beaver 的做法 | 標記 | 依據 |
|---|---|---|---|
| GPU | NVIDIA H200 一張，132 SM、141 GB HBM3e（4.8 TB/s），srv1 | ◐ | §6.2 沒有逐句寫 GPU。§5 寫 "Most experiments are conducted on server #1 (srv1) with an H200"，跨 GPU 實驗另有一節。圖 11 的 vRAN SM 刻度到 120，和 132 SM 相符 |
| 切分 | **不用 MIG 也不用 MPS**。用 CUDA green context 預先建好的 SM 配對，每時槽在 s:(132−s) 之間切換，每 8 SM 一級 | ✓ | §4.2、§5 |
| 實驗中 vRAN 的 SM 數 | 圖 11 縱軸刻度 56／88／120，隨時槽變動 | ◐ | 圖上的刻度，原文沒寫範圍 |
| cell 數 | **16 個 cell**（同一站的序列複製 16 份） | ✓ | §6.2 |
| 實體層 | **完整 PUSCH 上行**，Aerial 八段（通道估計、等化、LLR、解速率匹配、LDPC 解碼、CRC 等）；**不是只跑 LDPC** | ✓ | §2、§5 |
| Aerial 版本 | NVIDIA Aerial CUDA-Accelerated RAN **release 25-3** | ✓ | §5 |
| 流量放大 | **原文沒寫任何倍率**。只寫「把流量強度對應到 vRAN 需求」再複製 16 份；怎麼對應（LTE→NR、對應到哪個測試向量）也沒寫 | ✗ | §6.2 |
| 同時跑的 AI | vLLM 服務 **Llama-3.3-70B**（線上推論，不是訓練） | ✓ | §6.2、圖 11 標題 |
| 期限 | 上行 **1.5 ms**（三個 0.5 ms 時槽），看 p99.9 | ✓ | §2、§5 |
| 長度與結果 | 30 秒回放；Beaver 零違反，只用 GC 的違反 37%–51% | ✓ | §6.2 |

## 二、原文逐字

**Madrid 實驗本身**（§6.2）✓
> "Next, we evaluate whether Beaver can preserve the vRAN deadline under time-varying workloads and reclaim unused GPU capacity for a live vLLM co-tenant serving Llama3.3-70B. We replay two public traces that capture complementary sources of variation. The Madrid dataset records millisecond-granularity traffic from a commercial base station [6]. We select the single base station trace and map its traffic intensity to vRAN demand, and replicate the resulting workload across 16 cells. The O-RAN TRACTOR dataset records the time-varying MCS observed by four user devices [9]. Assuming full PRB utilization, we replicate each device's MCS trace across four cells, yielding a 16-cell workload in which temporal variation is driven by the measured MCS changes."

> "Fig. 11(a) shows the rapidly varying vRAN workload based on the Madrid trace, where the SM allocation determined by Beaver adapts accordingly throughout the replay. ... Across both 30-second trace replays, Beaver incurs no deadline misses, whereas GC only misses the deadline for 37%–51% of the slots."

> 圖 11 標題："Beaver adapts the vRAN SM allocation under the time-varying Madrid (top) and O-RAN TRACTOR (bottom) traces while co-serving Llama3.3-70B using vLLM."

圖 11 裡的數字（◐，從圖上讀）：Madrid 段 "GC only: 36.5 % miss"、"Beaver: 0.0 % miss"；TRACTOR 段 "GC only: 50.7 % miss"。

**硬體與軟體**（§5）✓
> "We build Beaver on NVIDIA Aerial CUDA-accelerated RAN [23] (release 25-3) ... Most experiments are conducted on server #1 (srv1) with an H200 (Hopper) GPU, and our cross-GPU study considers server #2 (srv2) with an A100 (Ampere) GPU, a DGX Spark with a GB10 (Grace-Blackwell) Superchip, and a GH200 (Grace Hopper) Superchip. For a GPU with 𝑀 SMs, we use an 𝑠:(𝑀 − 𝑠) SM split to denote an allocation of 𝑠 SMs to vRAN and the remaining (𝑀 − 𝑠) SMs to the co-tenant."

表 2：H200 141 GB HBM3e（4.8 TB/s）；A100 40 GB HBM2（1.6 TB/s）；GB10 128 GB LPDDR5X（273 GB/s）；GH200 96 GB HBM3（4.0 TB/s）。

**切分方式**（§4.2）✓
> "reconfiguring the SM allocation takes on average 564 ms with MPS [21] and 1.06 s with MIG [20]"；"Using a pool of pre-created GC pairs, Beaver switches to a new SM partition in only 1.79 μs"（§6.3）；"PH200 = {(8𝑗 : 132 − 8𝑗); ∀𝑗 = 0, . . . , 16}"

**實體層**（§2）✓
> "the physical uplink shared channel (PUSCH) receive pipeline transforms incoming I/Q samples, estimates channel and noise, equalizes MIMO layers, produces log-likelihood ratios (LLRs), and performs de-rate matching, LDPC decoding, and CRC checking [1]. ... We therefore use PUSCH as the representative protected vRAN workload. Fig. 1 shows the eight stages of NVIDIA's Aerial L1 uplink processing ... Following 3GPP timing constraints [2], we target a 1.5 ms uplink deadline."

**測試向量**（附錄 A）✓
> "The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."

## 三、Beaver 其他實驗的 GPU／cell 數（對照）

| 實驗 | GPU | cell 數與測試向量 | SM 切分（vRAN:其他） | 同時跑的負載 | 標記 |
|---|---|---|---|---|---|
| 圖 3(a) 單獨跑上行 | H200（不切分，132 SM） | 橫軸 1–40 cell，tv-28；"reaches the 1.5 ms deadline at 32 cells" | 全卡 | 無 | ✓（橫軸實際取了哪幾點 ◐，附錄寫 "we sweep six cell counts"） |
| 圖 3(b) | H200 | 20 cell | 掃 SM；"72 SMs is the smallest deadline-safe allocation" | 無 | ✓ |
| 圖 8 單軸壓力 | H200 | 14 cell tv-21／14 cell tv-28 | 104:28／72:60 | FMA burner／HBM flooder | ✓ |
| 圖 9(a) 推論核心 | H200 | 16 cell tv-28 | 72:60 | CUTLASS GEMM、FlashAttention-3、fused MoE、FlashInfer | ✓ |
| 圖 9(b) 對比 Orion／TGS／Gandiva | H200 | 23 cell tv-28 | 104:28 | FP8 GEMM | ✓ |
| 表 3 對比 YinYangRAN | H200（◐ 依 §5 主機） | 原文此段未寫 cell 數 | MPS 分割 | RNN、HBM flooder、FP8 GEMM | ◐ |
| 圖 10 完整 LLM 服務 | H200 | 13 cell tv-28 | 56:76 | vLLM Llama-3.3-70B、Mistral-Small-24B | ✓ |
| **圖 11 Madrid** | H200 | **16 cell（單站複製）** | 動態，刻度 56–120 | vLLM Llama-3.3-70B | ✓／◐ |
| 圖 11 TRACTOR | H200 | 16 cell（4 個 UE 的 MCS × 4 cell，滿 PRB） | 動態 | vLLM Llama-3.3-70B | ✓ |
| 圖 13 跨 GPU | **A100（108 SM）** | **7 cell** | 36:72 | FMA、HBM flooder、GEMM、vLLM **Llama-3-8B-Instruct**（728→566 tok/s） | ✓ |
| 圖 13 跨 GPU | GB10（48 SM） | 7 cell | 24:24 | 同上（305→237 tok/s） | ✓ |
| 圖 13 跨 GPU | GH200（132 SM） | 16 cell | 64:68 | 同上（613→522 tok/s） | ✓ |
| 圖 14 下行 | H200 | 52 cell，PDSCH TVnr_3942 | 72:60 | FMA、flooder、GEMM、組合；期限 375 μs | ✓（附錄 B） |

原文：
> "The vRAN workload comprises seven cells on A100 and GB10 and 16 cells on GH200. We allocate 36 of the A100's 108 SMs, 24 of the GB10's 48 SMs, and 64 of the GH200's 132 SMs to the vRAN ... a vLLM serving Llama-3-8B-Instruct [14]."（§6.3）✓
> "The evaluation replicates this vector across 52 cells and assigns 72 of the H200's 132 SMs to the downlink and the remaining 60 SMs to the co-tenant."（附錄 B）✓

**修正我們的筆記**：
- 筆記寫「A100 7 cell 搭配 LLM」→ 對，但 A100 上的 LLM 是 **Llama-3-8B-Instruct**，不是 70B。70B 只在 H200 上跑。
- 筆記寫「H200 6–40 cell」→ 圖 3(a) 橫軸到 40、附錄寫掃六個 cell 數；最小是不是 6 原文沒寫數字 ◐。其他 H200 實驗用的是 13、14、16、20、23 cell（上行）與 52 cell（下行）。
- tv-28：§3.1 寫 "273 PRBs, four MIMO layers, and MCS-27" ✓，和我們筆記一致。

## 四、Madrid 資料的來源，以及 Weaver 是否也用

- **來源** ✓：Beaver 參考文獻 [6] "Pablo Fernández Pérez, Claudio Fiandrino, and Joerg Widmer. 2023. Characterizing and Modeling Mobile Networks User Traffic at Millisecond Level. In Proc. ACM WiNTECH'23." 作者屬 IMDEA Networks（馬德里）◐（機構本次未在 Beaver／Weaver 內查到，依一般所知）。
- **Weaver 也用** ✓：同一篇 WiNTECH'23，Weaver 編號 [52]："[52] P. F. Pérez, C. Fiandrino, and J. Widmer. Characterizing and modeling mobile networks user traffic at millisecond level. In ACM WiNTECH, pages 64–71. ACM, 2023."
  - §3.2："we replay a large-scale production traffic trace from six urban and suburban cell sites [52] using a modified version of the OpenAirInterface (OAI) phy-test tool [34]."
  - §3："our focus is on vRAN deployments with GPU-accelerated LDPC decoding, inline with prior work [54, 60, 61]"；量測平台 "NVIDIA DGX Spark (48 SMs)"。
  - 對照：**Weaver 只跑 LDPC 解碼、六個站各自回放、GB10 48 SM**；**Beaver 跑完整 PUSCH、單站複製 16 份、H200 132 SM**。

## 五、和我們的設定比（◐ 推算）

| 項目 | Beaver Madrid | 我們 |
|---|---|---|
| GPU | H200，132 SM，HBM3e 4.8 TB/s | A40，84 SM，GDDR6 約 696 GB/s（◐ NVIDIA 規格，本次未打開） |
| 實體層 | 完整 PUSCH 八段（Aerial 25-3） | 只有 LDPC 解碼 |
| cell 數 | 16（複製） | 16（複製） |
| 流量倍率 | 原文沒寫（✗） | 位元 ×8 |
| 同跑 AI | Llama-3.3-70B 推論 | 我們自己的 AI 負載 |
| 期限 | 1.5 ms 上行 | （依我們實驗設定） |

讀法：
- SM 數我們是 Beaver 的 84/132 ≈ 0.64；記憶體頻寬約 1/7。
- 但我們每個 cell 只算 LDPC，Beaver 每個 cell 算完整 PUSCH，所以「每個 cell 的工作量」我們比較輕。兩者效應方向相反，**不能說誰的負載比較重**，除非實測。
- Beaver 對 Madrid 的「強度→需求」對應沒公開，所以我們的 ×8 不能寫成「照 Beaver」；只能寫「cell 複製照 Beaver，位元倍率是我們另外加的（參考 CloudRIC）」。
- Beaver 原文的 cell 複製方式和我們的 bvSync（16 份相同序列）一致 ✓。
