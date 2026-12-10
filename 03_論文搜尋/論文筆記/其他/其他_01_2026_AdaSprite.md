# AdaSprite（2026 MobiSys）

## 0. 基本資料
- 完整標題：AdaSprite: Resource-efficient Online Co-Adaptation for V2I Systems Under Large-scale Data Drifts
- 作者／單位：Lehao Wang、Zhiwen Yu、Sicong Liu、Kefan Chen、Fengmin Wu、Bin Guo／Northwestern Polytechnical University（西北工業大學）、Harbin Engineering University
- 發表：MobiSys '26（2026-06-21–25，Cambridge, UK），13 頁；DOI 10.1145/3745756.3809211；arXiv 2608.16188v1（2026-08-17，cs.OS）；https://arxiv.org/abs/2608.16188
- 程式碼是否公開：系統本體未見；只有 CARLA 場景設定與取樣程式的匿名連結（原文 "https://anonymous.4open.science/r/CARLA_…"，連結在轉文字中截斷）
- 核對程度：✓ 讀過正文全文（§1–§8；以 PDF 轉文字閱讀，表 1–4 與圖內數值、部分公式〔DP 價值函數、token 重要度〕排版缺漏，只引用正文文字出現的數字；參考文獻未逐條看）；讀取來源：https://arxiv.org/pdf/2608.16188

## 1. 提出的問題
車路協同（V2I）感知中，車上、路側、路口的裝置各跑一個壓縮過的 Vision Mixture-of-Experts（V-MoE）當視覺主幹，把特徵送到邊緣伺服器融合，再由 VLM 的語言端作答。視覺模組會遇到分鐘到小時尺度的大規模資料漂移，而且一個視覺模組漂移會透過融合把偏差傳給整個系統（"second-hand drift"）。作者主張要在邊緣伺服器上同時調適（重訓）多個 V-MoE，但弱邊緣伺服器的 GPU 記憶體限制了能同時進行的調適任務數；既有方法在一張 RTX 3090 上通常只撐 6 個並行調適任務，負載稍增延遲就大幅上升。具體瓶頸三個：GPU 記憶體碎片與 expert 負載不均限制平行度、可重用的中間計算超過 GPU 記憶體而受 I/O 限制、非同步到達的調適請求造成任務切換時反覆重載 expert。

（注意：原文把 GPU 記憶體稱作 "DRAM"，例如 "10 GB DRAM of an RTX 3080"；本筆記照其用法理解為 GPU 記憶體。）

引文：
- §1："a single RTX 3090 edge server can typically handle only six concurrent adaptation tasks using existing methods (see Sec. 5.3), with latency rising sharply as load increases."
- §1："on a shared RTX 3090 edge server, only a 16% increase in task load can cause a 40% rise in average latency."

## 2. 方法
- 核心想法：**co-adaptation**——不把每個裝置的 V-MoE 當獨立重訓工作，而是用 MoE merging 把各模型的 expert 併成一個共用 expert 池（共用的 layer norm 等結構合併、模型專屬知識留在各自 expert 內），在同一個執行脈絡裡一起調適，從而跨模型共用 GPU 記憶體、算力與 I/O。再以三個機制把「動態稀疏」從負擔變成可利用的訊號。
- 決策變數：(1) 每層哪些 expert 編成同一個執行 slice（空間分組）；(2) slice 內每個 expert 分到多少 GPU 執行緒資源（時間對齊）；(3) 哪些輸出 token 留在 GPU 記憶體、哪些預取、哪些逐出；(4) 調適任務放哪個緩衝區、每個 GPU cycle 服務哪個任務、何時搶占。
- 決策訊號：每個 expert 的臨時記憶體估計（公式：M_tmp = m_c + m_f，m_c ≈ B_p(θ1·T·d_k + θ2·T²)）；離線剖析的每 token 延遲與飽和點；expert 啟動機率（可預測）；離線訓練的小 NN 預測 token 重用機率；每 epoch 精度增益 AGE（以 NNLS 線上擬合收斂曲線＋小資料子集的 early-stopping 探測）；py3nvml 輪詢的可用記憶體與利用率。
- GPU 共用的底層手段：**MPS＋CUDA streams＋Unified Memory**。原文 §4："We deploy AdaSprite under NVIDIA MPS, allowing multiple expert processes to share GPU hardware with minimal context-switch overhead. CUDA Streams overlap data loading, kernel execution, and data movement."；記憶體用 `cudaMallocManaged`，預取用 `cudaMemPrefetchAsync`，自訂 memory pool。任務之間是 GPU 分時（"GPU time-division multiplexing"），兩個緩衝區對應高／低優先權 stream，並有兩層跨任務搶占。
- 演算法要點：
  - (i) DRAM-efficient 稀疏 expert 平行（§3.2）：
    - 分組：把可同跑的 expert 選成 slice，要求記憶體不超過預算、利用率最高、跨 slice 總延遲（各 slice 最長 expert 之和）最小——雙準則背包＋makespan，NP-hard。用輕量 DP（0/1 背包遞迴 dp[i][j]=max(dp[i−1][j], dp[i−1][j−w_i]+v_i)），價值函數含「記憶體利用 − η×壽命」，偏向 Shortest-Job-First。
    - 對齊：fill–clamp–refill——先給每個 expert 最低執行緒數，剩餘依 work coefficient（由 token 數與飽和點算）按比例分，飽和者截頂、餘額再分，使同 slice 的 expert 幾乎同時完成、減少 barrier 等待。
    - 開銷約 1.7 ms／mini-batch。
  - (ii) I/O-efficient 計算重用（§3.3）：
    - I/O-hiding 預取：把輸入 token 重新排序，不可重用的先算，同時把可重用的 token 從磁碟預取進 GPU 記憶體，讓 I/O 與 GPU 計算重疊。
    - importance-aware 駐留／逐出：重要度＝（重用 token／計算 token 之比 R_overlap）×（預測重用機率 P_reuse）；高於門檻 λ（預設 0.55）者在反向傳播後留在記憶體；定期逐出久未使用者；駐留區為 runtime 管理的連續邏輯緩衝，依最後使用的 expert 順序擺放以避免碎片。
    - 開銷約 1.4 ms／mini-batch、最多 150 MB GPU 記憶體。
  - (iii) twin-buffer 排程（§3.4）：
    - 精度與預測精度增益低於門檻（α、Δ）的任務進 buffer_α，其餘進 buffer_β；精度超過 β 即完成、回傳模型。
    - buffer_α：目標是盡快把所有任務拉到 α；用 SJF、每任務以 1 個 epoch 為時間片輪轉，並設單任務最長 GPU 使用時間 τ 防阻塞。
    - buffer_β：每個 GPU cycle 給「精度提升最快」的任務（AGE 最大），直到延遲限制。
    - 兩者協作：buffer_β 走高優先權 stream、buffer_α 走低優先權；在 buffer_β 的 cycle 結束前，先把下一個 buffer_α 任務需要而目前未啟用的 expert 預載，切換時只需換剩餘 expert 的狀態；buffer_β 的下個任務就緒且 buffer_α 存好計算檔後，buffer_β 搶占。
    - AGE 預測失準時退回 round-robin＋近似 SJF。

## 3. 實驗環境
- 硬體：
  - 邊緣伺服器：原文 "Two edge servers are equipped with two RTX 3080 GPUs (10 GB DRAM each) and one"（句尾在轉文字中截斷；全文其他處多次提到單張 RTX 3090，推測另一台為一張 RTX 3090，需看 PDF 確認）。
  - 裝置：20 台行動／嵌入式 IoT 裝置，四種平台——Jetson Nano、Jetson Xavier NX、Jetson Orin Nano、Jetson AGX Xavier，跑 V-MoE 即時推論。
  - 真實資料蒐集：6 支 RGB 攝影機（路側＋AMOVLAB R300 車）。
- 軟體：Linux 微服務架構；gRPC、Flask（REST 管理介面）、RabbitMQ（非同步任務佇列）；NVIDIA MPS、CUDA streams、Unified Memory；py3nvml 監控。深度學習框架名稱原文未明述。無 Kubernetes。
- 推論工作負載：裝置端跑壓縮版 V-MoE（V-MoE-85M／65M／43M／22M，蒸餾得到）即時推論，把壓縮特徵傳到邊緣做多視角融合與下游推論（vision projector＋LLM decoder：OPT 1.3B–2.7B、BLOOM-1B1）。五種行車 VQA 任務：existence、counting、query-object、query-status、comparison。**原文沒有推論延遲 SLO 的量測；SLO 是針對調適任務定義的**。
- 訓練工作負載：線上調適各裝置的 V-MoE，只更新視覺模組與 projector（specification-based tuning）；監督來自邊緣上「full-capacity reference ViT」teacher 產生的特徵或標籤。並行調適任務數 1–12（最多到 17）。動機段例子：5 個 V-MoE、batch size 500，每 epoch 可重用啟動值 >20 GB。
- 負載如何隨時間變化：兩個自蒐資料集——CampReal（校園兩週實錄，1280×720@30FPS，早到晚）；TrafficSim（CARLA Town03 等 10+ 路型、150 台自動駕駛車、38 支攝影機〔20 車載＋18 固定〕、100+ 小時連續車流、四種天氣 D1 晴／D2 陰／D3 雨／D4 雪、5 Hz 取樣、調適請求非同步到達）。另測五種網路頻寬。
- 對照基線：No adaptation；裝置端調適 Tent、EATA；邊緣輔助獨立調適 AMS（round-robin GPU 共用）、RECL（時間片）、FoggyCache（跨模型計算重用）、FedAvg；MoE 共調適 MoE-SE（逐層循序）、AdaMV-MoE（輔助損失平衡負載）。
- 指標與主要結果：
  - 指標：精度＝與 teacher 的 exact match ratio；調適延遲；SLO attainment＝「精度增益 ≥10% 且延遲 ≤200 s」的任務比例（案例研究改為 <350 s）；throughput＝達標任務的速率。
  - 弱邊緣（RTX 3090）上最多 17 個並行調適任務，基線 ≤ 6。
  - 調適延遲最多降 57.9%；精度最多 2.4×；SLO attainment 1.6×、throughput 2.1×（案例研究對 RECL：3.1×、4.3×）。
  - 8 個任務以內延遲最低，最多降 56.5%；限制為 4 個並行任務＋部分資料可達「秒級」調適延遲（伴隨 15.04% 的……，句尾截斷）。
  - GPU 利用率多數時間 >45%（預設平行執行只有約 20%）；記憶體碎片平均最多降 61.9%（摘要另稱極端情況下 42.7%）。
  - 相對 FoggyCache 延遲最多降 40.9%，I/O 等待降 86.9%（從磁碟讀 >30 GB 可重用計算）。
  - twin-buffer：平均精度增益 27.7%、最小 18.2%；SLO attainment ≥2.5×、throughput ≥3.2×（對 AMS、RECL 的排程）。
  - 案例研究：整體精度比 No adaptation 高 30.0%（模擬）、36.1%（實錄）。
  - 動機數字：單一視覺模組漂移造成全系統精度損失 35.73%；co-adaptation 比獨立調適延遲低 42.9%。
- 實測或模擬：混合。調適在實體 GPU 上實跑；資料一部分為 CARLA 模擬（TrafficSim），一部分為真實校園錄影（CampReal）；裝置為實體 Jetson。原文註明評估假設「reliable communication and data alignment」。

## 4. 是否改模型／訓練（標記）
- 標記：【改模型結構或換模型】【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】【選訓練組態】
- 程度說明：這是本清單中改得最深的一篇。
  - 模型層：前提就是視覺主幹採用 V-MoE（ViT 的注意力／MLP 區塊換成 expert 並做稀疏路由），並把多個裝置的 V-MoE 以 MoE merging 併成共用 expert 池一起訓練。非 MoE 的模型無法直接套用。
  - 訓練 runtime 層：訓練的執行被拆到 expert 與 token 粒度——每層的 expert 被重新分組成 slice、各自以獨立行程在 MPS 下平行跑、token 被重新排序、反向傳播後的中間輸出被選擇性留存並跨 batch／跨任務重用、記憶體由自訂 pool 與 `cudaMallocManaged`／`cudaMemPrefetchAsync` 管理。這需要自寫訓練引擎，不是在使用者訓練腳本外面包一層排程器。
  - 排程層：任務以 epoch 為時間片被輪轉與搶占（需存檔、換入換出 expert 狀態）。
  - 只更新視覺模組與 projector（其餘凍結）。
  - 作者稱部署只需在邊緣跑 co-adaptation 微服務、裝置遵循統一的模型傳輸與資料上傳協定，「existing inference pipeline and V2I stack remain unchanged」。程式碼行數原文未述。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高
- 需要而我們有的：GPU＋MPS（A40 支援 MPS 與 Unified Memory；46 GB 遠大於 10 GB／24 GB，反而要人為限制記憶體才會出現他們的瓶頸）；CARLA 為開源、作者提供場景設定程式（匿名連結，可用性未確認）；OPT、BLOOM 為公開模型。
- 需要而我們沒有的：
  - 作者的系統程式碼（未公開）——expert 級排程、token 重用快取、自訂記憶體池都得自己做。
  - 蒸餾過的四個 V-MoE（85M／65M／43M／22M）權重與 MoE merging 流程（未公開）。
  - 20 台 Jetson 裝置（Nano、Xavier NX、Orin Nano、AGX Xavier）。
  - CampReal 資料集（自蒐、未公開）；TrafficSim 需自行用 CARLA 重錄 100+ 小時。
  - VQA 標註（由 teacher 產生，teacher 模型細節不足）。
- 可行的替代方式與會損失什麼：放棄 V-MoE 與 expert 級機制，只取 twin-buffer 排程的想法，套在我們自己的多個訓練任務上（任務級、epoch 時間片、AGE 預測）。損失：論文三個機制中的兩個（expert 平行、I/O-hiding 重用）完全無法驗證，17 vs. 6 的並行度結果也無從重現。
- 粗估工作量：原樣重現 2–3 個月以上且結果不保證；只移植 twin-buffer 排程＋AGE 預測到我們的訓練任務約 1 週。

## 6. 對我們有用的地方
- twin-buffer 排程是一個可借的多訓練任務策略：把「還沒達到最低可用精度的任務」（用 SJF 盡快拉到門檻）與「已達標、追求邊際增益的任務」（給增益最快者）分開，並設單任務最長佔用時間 τ。可作為我們多個重訓工作之間的排序基線。
- AGE（每 epoch 精度增益）以 NNLS 擬合收斂曲線、並利用「排程只改變牆鐘時間、不改變精度對 epoch 的軌跡」這個簡化——這一點對我們「把訓練切片後進度如何估」的問題直接有用。
- 提出並量測「弱邊緣上並行調適任務數的上限」這個指標（6→17），與我們報告的「容量上限＝幾個並行 trial」是同一類問題，可引用其問法。
- 這篇用 MPS 是為了讓同一個合併模型的多個 expert 行程平行，不是為了隔離訓練與推論；推論在 Jetson 裝置端、融合／LLM 在邊緣，**原文沒有量測調適對推論延遲的影響**。場景是 V2I／VLM，與我們 RAN 小模型差距大。

## 7. 疑點與待確認
- 邊緣伺服器的完整硬體（"two RTX 3080 … and one …"）句子截斷，需看 PDF。
- 邊緣上的下游推論（projector＋LLM decoder）與調適是否共用同一張 GPU、如何互不干擾，原文未述；SLO 只定義在調適任務上。
- 原文稱 GPU 記憶體為 DRAM、並說「memory fragmentation」「thread」等，對應到 CUDA 的實際機制（例如「分配執行緒」是指 MPS active thread percentage、還是 CPU 執行緒）不明確。
- 深度學習框架未明述；`cudaMallocManaged` 層級的管理意味著繞過框架預設配置器，實作難度高。
- 兩個資料集皆自蒐，CampReal 未公開；基線（RECL、AMS、FoggyCache 等）皆為作者移植到 V-MoE 上的版本。
- 「17 個並行任務」的判定條件（延遲或精度門檻）需看圖 12 原圖確認。
- DP 價值函數、token 重要度公式在轉文字中缺漏，本筆記依上下文敘述其組成，未能逐字核對。
