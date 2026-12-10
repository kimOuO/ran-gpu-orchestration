# Beaver（2026 arXiv）

> 更正註記（11-26）：其他筆記曾寫「做不到本篇的記憶體頻寬守衛，是因為 A40 是 GDDR6、沒有 HBM」，這個理由是錯的——原文在 LPDDR5X 的 GB10 平台上也跑了守衛且有效（§6.3）；真正的障礙是 8.4K 行的改寫器與 shim 沒有公開，而且要改 Aerial 的 kernel。另：本篇是 arXiv v1 預印本，未經同儕審查。依據 `核對_1126_對照重現程度稽核_第一層.md` 第三節。本註記以下的筆記內文沒有改。

## 0. 基本資料
- 完整標題：Beaver: Elastic GPU Sharing between ML and Latency-Critical vRAN Workloads
- 作者／單位：Yuncheng Yao, Zhenzhou Qi, Junyao Zheng, Chung-Hsuan Tung, Danyang Zhuo, Tingjun Chen／Duke University（資訊系與電機系）
- 發表：arXiv 2610.02522v1 [cs.DC]，2026-10-01；https://arxiv.org/abs/2610.02522 （原文未標示會議）
- 程式碼是否公開：尚未（原文："We will open-source Beaver's codebase and benchmarking suite."）
- 核對程度：✓ 讀過全文（正文＋附錄 A–D）；讀取來源 https://arxiv.org/pdf/2610.02522 （HTML 版 404，改讀 PDF 轉文字；圖中曲線數值只讀得到標註在圖上的數字與正文描述；Table 1、Table 4 轉文字後欄位錯位，表內逐格對應未能完全還原）

## 1. 提出的問題
- AI-RAN 的 "AI-and-RAN" 要把 vRAN 與 AI 服務放在同一張 GPU。這種共用是不對稱的：vRAN 有硬期限、是高優先權；ML 是追求吞吐的盡力而為租戶。
- Aerial 上行管線為了低延遲，由一串小而循序的 kernel 組成，結構上吃不滿 GPU：H200 上 20 個 cell 只用到約 60% 的 SM 運算吞吐峰值、不到 10% 的 HBM 頻寬峰值，所以有空間可共用。
- 既有 vRAN 共卡設計（YinYangRAN 用 MPS、RAN-LLM／CAORA 用 MIG）有兩個缺口：(1) SM 切分只隔離運算，**不隔離共用的 L2 快取與 HBM 記憶體頻寬**，記憶體密集的共置負載（例如 LLM decode）仍會拖慢 vRAN；(2) 切分大多是靜態的，重設 MIG／MPS 要毫秒到秒，跟不上 500 μs 的 slot。
- 引文（Abstract）："This sharing is inherently asymmetric: vRAN workload is latency-critical, whereas the machine learning (ML) workload is a throughput-oriented, best-effort co-tenant."
- 引文（§1）："SM partitioning isolates compute resources but not the shared L2 cache and HBM fabric (Fig. 1)."

## 2. 方法
- 核心想法：三個機制各管一個時間尺度——每 slot 算出 vRAN 最少要幾個 SM；跨 slot 用預先建好的 Green Context 對切換 SM 切分；slot 內讓 ML 的 kernel 在 vRAN 需要記憶體頻寬的短時段主動退讓。
- 決策變數：(1) 每 slot vRAN 的 SM 數 s（H200 上以 8 SM 為一階，共 17 種切分 {0:132, 8:124, …, 128:4}）；(2) ML kernel 何時暫停發出新的 HBM 存取。
- 決策訊號：該 slot 已排定的工作量（cell 集合與各 cell 的組態＝test vector）＋離線剖析擬合的延遲模型。屬「離線剖析＋已知排程」，不是延遲回饋，也不是流量預測。
- GPU 共用的底層手段：
  - CUDA Green Context（CUDA Driver API）：同一行程內指定互斥的 SM 子集。建立一個要約 1.6 ms（H200），所以啟動時先把所有切分的「vRAN／ML 成對 context」建好，執行時只做發射路徑的重新綁定，約 1.8 μs（實測 1.79 μs，500 次）。對照：MPS 重設平均 564 ms、MIG 1.06 s。
  - HBM 頻寬守衛：在 PTX 層改寫已編譯的 ML kernel（不需原始碼），插入輪詢共享 bitmap 的閘；載入時用 runtime shim 把目標 kernel 換成改寫版，並把 bitmap 映射到兩邊位址空間。
- 演算法要點：
  1. **SM sizer**：對同質 cell 擬合 L_p50(C, θ, s) = τ0(θ) + C·τ1(θ) + (M/s)·C·τ2(θ)（τ0 每 slot 啟動開銷、τ1 與 SM 數無關的每 cell 工作、τ2 可隨 SM 平行化的每 cell 工作）。28 個 test vector × 6 種 cell 數 × 6 種 SM 預算＝1,008 種組態，各跑 3,000 slot，最小平方擬合。
  2. 異質 slot：取各 cell 的 τ0 最大值、τ1 與 τ2 加總，再加安全餘量 R_p99.9（85–215 μs），解出滿足 L < 1.5 ms 的最小 s，向上取到支援的切分。
  3. **Slot 邊界切換**：只改之後發射的 kernel 用哪個 context，不搬移已在跑的 block。
  4. **HBM 守衛**：vRAN 每個 thread block 進入 HBM 關鍵區段前設自己的 bit、離開清除；ML 端在每個 HBM 密集區段前檢查 bitmap，有 bit 就短暫退避再查。依離線剖析，vRAN kernel 分三類：低 HBM（不保護）、整段保護（soft demap、de-rate match）、波次感知保護（LDPC：讀 LLR 與寫回時保護，belief propagation 期間放行）。
  5. PTX 改寫五步：歸因 HBM 流量到 PTX 行 → 選涵蓋設定比例流量的最小 basic block 集合 → 插入安全輪詢閘 → 重組成同介面的 GPU binary → 載入時轉向並綁定 bitmap。
- 實作量：建在 Aerial CUDA-accelerated RAN release 25-3 上，三個模組共 8.4K 行。

## 3. 實驗環境
- 硬體（Table 2）：srv1＝EPYC 9355＋H200（132 SM，141 GB HBM3e，4.8 TB/s），主要實驗；srv2＝Xeon Gold 6348＋A100（40 GB，1.6 TB/s）；DGX Spark（GB10，128 GB LPDDR5X）；GH200。**沒有 O-RU、沒有 UE、沒有 L2 以上堆疊**——見下一項。
- 軟體：NVIDIA Aerial CUDA-accelerated RAN 25-3；延遲用 Nsight Systems 的裝置端 trace 量。編排層原文未述。
- vRAN 工作負載：**Aerial 的 test vector 重播**。附錄 A："An Aerial test vector is a reproducible input for one execution of the radio pipeline... The benchmark replays this slot and replicates it across cells." 上行用 4 天線 4 層家族，28 個 MCS 組態，100 MHz、273 PRB、numerology 1（slot 0.5 ms）。壓力代表：tv-21（運算最重，113.5 μs/cell）與 tv-28（記憶體最重，每 cell 每 slot 17.2 MB、持續 217 GB/s、峰值 660 GB/s）。下行用 TVnr_3942，52 cell。期限：上行 1.5 ms（3 slot）、下行 375 μs。
- 共置（AI 側）工作負載：(1) 單軸壓力源：FMA Burn（運算）、HBM Flooder（記憶體頻寬）；(2) 生產級推論 kernel：CUTLASS GEMM（FP8／BF16，K=8192 與 28672）、FlashAttention-3、Triton fused MoE、FlashInfer；(3) 完整服務：vLLM 跑 Llama-3.3-70B、Mistral-Small-24B（跨 GPU 實驗用 Llama-3-8B-Instruct）。
- 訓練工作負載：**無**。AI 側全部是推論或合成壓力源。
- 負載如何隨時間變化：重播兩個公開 trace 各 30 秒——Madrid（商用基地台毫秒級流量，Fernández Pérez 等 WiNTECH'23；取單站 trace 映射成 vRAN 需求、複製到 16 cell）與 O-RAN TRACTOR（4 個裝置的時變 MCS；假設 PRB 全用，每個裝置的 MCS trace 複製到 4 cell，共 16 cell）。
- 對照基線：vRAN only；Unprotected；GC only（只切 SM、不開 HBM 守衛）；HBM guard only；既有系統 Orion、TGS、Gandiva；重現的 YinYangRAN（MPS 活躍執行緒切分）。
- 指標與主要結果（數字照原文）：
  - 無共置時：32 cell 才碰到 1.5 ms；20 cell 最少要 72 SM。
  - 單軸壓力：FMA burner 下 Unprotected p99.9＝2.912 ms、100% 違反；GC only 1.260 ms（vRAN only 1.248 ms）。HBM flooder 下 Unprotected 1.773 ms、GC only 1.608 ms、Beaver 1.380 ms（違反 <0.1%）。
  - 推論 kernel（16 個 tv-28 cell、72:60）：GC only 下七種裡六種把 vRAN 中位延遲推過期限，違反率 58%–99%；Beaver 全部守住，共置 kernel 保留 38%–86% 吞吐。
  - 與既有系統（23 cell、FP8 GEMM、104:28）：Unprotected 98% 違反、GC only 79%、Gandiva 50%、Orion 28%、TGS 1.7%（但保留吞吐 <10%）；Beaver 0 違反、保留 64.1%。
  - 與 YinYangRAN 的 MPS 切分（Table 3）：原文用的輕量 RNN（0.6 GB/s）不造成違反；HBM flooder 72.6% 違反、FP8 GEMM 99.98% 違反。
  - 端到端（13 個 tv-28 cell、56:76）：GC only 下 Llama-3.3-70B 93% 違反、Mistral-Small-24B 84%；Beaver p99.9＝1.467／1.426 ms、違反 <0.1%，保留 74%／73% 吞吐。
  - trace 重播：Beaver 0 違反；GC only 37%–51%。
  - 模型：4,000 個異質組態，p99.9 預測誤差中位 2.4%、95 百分位 9.2%；sizer 從不低配，最多多配兩階。
  - 跨 GPU：A100（7 cell、36/72 SM）、GB10（7 cell、24/24）、GH200（16 cell、64/68），Llama3-8B 吞吐降 22%／22%／15%，違反 <0.1%。
- 實測或模擬：實測（真的 Aerial L1 kernel 在真 GPU 上跑），但 RAN 輸入是 test vector 重播，不是端到端網路。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】（對 AI 側是改 runtime；本文沒有訓練）
- 程度說明：不動 ML 應用的原始碼與框架，但在 PTX 層改寫其已編譯的 GPU kernel 並在載入時置換；同時 vRAN 與 ML 必須跑在同一行程的 Green Context 對裡（"assigns disjoint SMs within one process"），且 vRAN kernel 也被插入設／清 bitmap 的碼（"instruments both tenants' kernels at the PTX level"）。總計 8.4K 行。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高
- 需要而我們有的：x86 主機、資料中心級 NVIDIA GPU（Beaver 在 Ampere 架構的 A100 上跑過，A40 同屬 Ampere，但 A40 本身未在文中出現，Green Context 與 Aerial 在 A40 上可否運作需另行驗證）；vLLM 與公開 LLM 可下載；Madrid、TRACTOR trace 為公開資料集。
- 需要而我們沒有的：
  - NVIDIA Aerial CUDA-accelerated RAN（release 25-3）與其 test vector。Weaver 的參考文獻列有公開倉庫 https://github.com/NVIDIA/aerial-cuda-accelerated-ran ，但 A40 是否在其支援硬體內、是否能只編譯 cuPHY 而不裝整套，未查證。
  - Beaver 程式碼未釋出（SM sizer 係數、PTX 改寫器、runtime shim 都要自己重寫）。
  - H200 等級的記憶體頻寬（A40 是 GDDR6，不是 HBM；Beaver 的核心發現是 HBM 頻寬爭用，換記憶體型態後現象的量級可能不同）。
- 可行的替代方式與會損失什麼：
  - **這篇本身就是純軟體路線的證明**：全部實驗不用 O-RU／UE／L2，只重播 test vector。若 Aerial cuPHY 能在 A40 上編譯執行，就能重現「GC only vs 不保護」這一層（Green Context 切 SM、量 p99.9）。可信度：對「實體層 kernel 的 GPU 延遲」是真量測；對「真實網路行為」（HARQ、排程、前傳時序）沒有涵蓋，Beaver 自己也沒有。
  - HBM 守衛（PTX 改寫）這一半，沒有原始碼幾乎無法重做。
  - 若只取概念：用「一個有期限的週期性小 kernel 負載」代替 vRAN，量 MPS／GC 切分下記憶體密集共置負載造成的尾延遲，可驗證「SM 切分不隔離記憶體頻寬」這個現象在 A40 上是否成立。損失：不是 RAN，審稿人會質疑代表性。
- 粗估工作量：只重現「GC only 現象」約 2–4 週（裝 Aerial＋確認 A40 相容＋Green Context 控制器＋Nsight 量測）；完整 Beaver 需數月且無原始碼，不建議。

## 6. 對我們有用的地方
1. **共存類型**：vRAN 實體層 vs LLM 推論／推論 kernel。受保護的是實體層 slot 期限。**沒有訓練**；「RAN 用的 AI 模型推論」也不在範圍內。
2. **可直接借的觀察：只切 SM（MPS 百分比、Green Context）不隔離記憶體頻寬**。我們在 A40 上用 MPS 百分比保護推論時，若共置的訓練是記憶體頻寬密集型，同樣的現象可能出現——這與我們「無上限份額比時間切片更傷」的量測結果可互相對照。Table 3 的寫法（同一 MPS 切分下，換共置負載，違反率從 0 到 99.98%）是很有力的呈現方式。
3. **可當基線的數字**：MPS 重設 564 ms、MIG 1.06 s、GC 切換 1.79 μs；Orion／TGS／Gandiva 在硬期限下的違反率。
4. **「純重播」方法論**：以 test vector 重播＋公開流量 trace 驅動負載變化，不需要無線電。若我們要補一個「RAN 實體層也在卡上」的對照情境，這是唯一不需硬體的作法。
5. **與我們的差異**：他們是 slot 級、改 runtime、同行程；我們是作業級、不改 runtime、Kubernetes pod 之間。Beaver 的未來工作列了 "coordinating multiple ML co-tenants"，多個 AI 負載之間的編排它沒有做。

## 7. 疑點與待確認
- Table 1（各系統比較）與 Table 4 轉文字後欄位錯位，表內細項（例如各系統的 reconfiguration 欄）引用前需看原 PDF。
- "Deadline miss 0%" 是在 50,000 slot（約 25 秒）或 30 秒 trace 上觀察到的 "no observed deadline misses"，不是 99.999% 等級的長時間驗證。
- vLLM 的請求負載（並行數、提示長度）原文未述；「保留 74% 吞吐」是相對於「不受保護共跑時自己的吞吐」。
- vRAN 與 ML 是否必須同一行程才能用 Green Context 對＋共享 bitmap，文中說 GC 是 "within one process"，但 vLLM 是獨立服務；實際行程結構（是否經 MPS）沒有講清楚。
- A100 上 108 SM、GB10 48 SM 的階距是否也是 8，原文未述。
- 下行 52 cell 的結果只測壓力源與 GEMM，沒有測 vLLM。
