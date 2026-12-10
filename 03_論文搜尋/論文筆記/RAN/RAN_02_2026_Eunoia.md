# Eunoia（2026 arXiv）

## 0. 基本資料
- 完整標題：Eunoia: Toward Application-Transparent, Scalable GPU Sharing in AI-RAN
- 作者／單位：Zongshen Wu, Marko Milenković, Jiarong Xing, Rahman Doost-Mohammady／Rice University
- 發表：arXiv 2610.15404v1 [eess.SP]，2026-10-11；https://arxiv.org/abs/2610.15404 （原文未標示已投稿的會議；篇幅 4 頁正文，自稱 "early prototype"）
- 程式碼是否公開：未見（原文未提供連結）
- 核對程度：✓ 讀過全文（含參考文獻）；讀取來源 https://arxiv.org/pdf/2610.15404 （PDF 轉文字；圖 2–4 的曲線只能讀到圖說與正文描述，讀不到曲線上的數值）

## 1. 提出的問題
- GPU 上同時跑 5G 實體層（NVIDIA Aerial 的 O-DU-Low）與一般 AI 應用時，AI 會搶走 SM，使 RAN 上行處理超過 slot 期限、PHY 錯誤累積、最後基地台當掉。
- 既有手段都不合用：MIG 是靜態切片，必須照最壞情況配；MPS 只有每行程 SM 上限、沒有優先權；Green Context 要改每個應用的程式碼；YinYangRAN 重設 MPS 要 >100 ms 且期間要退回 CPU；Weaver 只處理 LDPC 解碼且用 Green Context。
- 資料中心的細粒度共用（Orion、LithOS）以 kernel 或請求為單位、目標延遲是數十毫秒、把租戶當對等；RAN 的需求是 slot（次毫秒）等級。
- 引文（Abstract）："While the GPU is a promising platform for AI-RAN realization, a generic concurrent AI application interferes with the latency-sensitive RAN on GPU compute resources."
- 引文（§1）："Both MIG and MPS solutions force the operator to choose between RAN reliability and AI throughput, and the choice must be re-made for every change in cell count, bandwidth, or AI model mix."

## 2. 方法
- 核心想法：RAN 每個 slot 需要多少 SM，是 RAN 狀態（活躍 cell 數、UE 數、PRB、MCS、MIMO 層數…）的函數，而這些量在 GPU kernel 發射之前就已經從 FAPI 等標準介面看得到。因此可以不改 RAN 程式碼，逐 slot 預測 SM 需求、把剩下的 SM 全給 AI。
- 決策變數：每個 slot 給 RAN 行程與 AI 行程各自的 TPC 遮罩（哪幾個 TPC 可用；1 TPC＝2 SM）。
- 決策訊號：RAN 的無線量測（cell 彙總後的 DL／UL 負載：PRB×層數、傳輸區塊位元組與個數、活躍 cell 數、UL 的 MCS 加權負載與最大單 cell 負載；目標 slot 前後短視窗＋20-slot 移動平均＋TDD slot 位置＋cell 組態）。屬於「負載預測」，不是延遲回饋。
- GPU 共用的底層手段：libsmctrl（Bakita & Anderson, RTAS 2023／ECRTS 2025）的 TPC 遮罩，在 kernel 發射時限制可用的 SM；兩個行程各自一個遮罩，硬體層隔離。粒度 2 SM（Table 1）。不需要改 RAN 或 AI 應用的原始碼，但 libsmctrl 是額外引入的函式庫（如何安裝、如何掛進 RAN 與 AI 行程，原文未述）。
- 演算法要點：
  1. RAN Monitor：以 dApp 形式掛在 O-DU 上，用共享記憶體介面（沿用 ETHOS）每 slot 取 RAN 量測；另外離線用 Nsight Systems 量每 slot 的 SM 用量當訓練標籤。
  2. SM Predictor：四個 MLP 的集成（各 3 層隱藏層、每層 128 個 ReLU），輸出平均；預測的是「下一個 slot SM 用量的 99.8 百分位」而非平均，偏保守。推論用 C 寫、跑在 CPU。模型訓練一次，權重套用到所有評估情境。
  3. SM Allocator：把預測值換成 TPC 遮罩索引，透過 libsmctrl 套到 RAN 與 AI 兩邊。
  4. 三個模組總延遲 < 27 μs（Table 2：Monitor 約 0.7 μs、Predictor 約 21–24 μs、Allocator 約 0.5 μs）。

## 3. 實驗環境
- 硬體：
  - 訓練資料蒐集與多 cell 評估：兩台 NVIDIA GH200 伺服器互連，跑 NVIDIA TestMAC 與 RU emulator（ARC-OTA 1.7 的一部分）。
  - 空中介面（OTA）評估：一台 GH200 跑 ARC-OTA 1.7；Foxconn 4×4 MIMO O-RU，100 MHz、O-RAN 7.2a split；Amarisoft SimBox UE 模擬器，連 4 個 UE。
- 軟體：NVIDIA Aerial（ARC-OTA 1.7）；編排層原文未述（未提 Kubernetes）。
- 推論工作負載（AI 側）：TimelyLLM（MobiSys 2026，給機器人控制用的低延遲 LLM 服務）。OTA 情境用 70B 參數 Llama；27-cell 情境用 Llama-3.1-8B（AWQ-INT4）。指標是 TTFA（Time-to-First-Action）p50。請求率、SLO 數值原文未述。
- 訓練工作負載：**無**。本文的 AI 側只有 LLM 推論；「訓練」只出現在 SM Predictor 自己的離線訓練。
- 負載如何隨時間變化：TestMAC 產生的動態情境（cell 數、UE 數、流量起伏）；27-cell 測試案例長 220 秒，最多 138 個 DL UE、61 個 UL UE。OTA 情境為 4 個 UE 雙向起伏流量。是否來自真實 trace 原文未述（稱為 "emulated, but fully realistic, workloads"）。
- 對照基線：(1) Unmanaged（無任何 SM 管理）；(2) MPS 靜態切分「RAN 優先」＝RAN 108 SM、AI 24 SM；(3) MPS 靜態切分「AI 優先」＝RAN 52 SM、AI 80 SM。
- 指標與主要結果（數字照原文）：
  - OTA：Unmanaged 下 RAN 在 120 秒時停擺（"the RAN simply stalls at 120 seconds"），上行處理延遲越過 3 ms 期限；Eunoia 下 RAN 穩定。
  - 27 cell：Eunoia 把上行 P99 延遲壓在 3 ms 內（Abstract）；上行 goodput 與「RAN 優先」靜態切分幾乎相同；TTFA 比「RAN 優先」靜態切分低（具體數值只在圖 4，文字未給）。
  - 開銷：總延遲 < 27 μs（8／16／24／27 cell 四種情形）。
- 實測或模擬：實測（OTA 單 cell＋模擬器多 cell，皆跑真的 Aerial 實體層）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：設計目標就是對 RAN 與 AI 應用都透明。RAN 側靠 dApp／共享記憶體介面讀量測，不改 RAN 程式碼；AI 側靠 libsmctrl 遮罩，不改應用。AI 側多模型之間如何排優先權、用什麼介面表達需求，原文列為未解問題（§1、§5）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（照原樣）；高（若只取「SM 遮罩隨時間變動下，共置 AI 負載的表現」這一半）
- 需要而我們有的：GPU（但型號不同）、可自由起行程、可載 LLM 或我們自己的模型當 AI 側負載。
- 需要而我們沒有的：
  - NVIDIA Aerial／ARC-OTA 1.7、TestMAC、RU emulator（原文用兩台 GH200 互連）；Foxconn O-RU、Amarisoft UE 模擬器。
  - GH200（132 SM 的 Hopper）；A40 是否受 libsmctrl 支援，本文未述，需另查 libsmctrl 文件。
  - Eunoia 程式碼與訓練好的預測器未公開。
- 可行的替代方式與會損失什麼：
  - 「RAN 側 SM 需求序列重播」：不跑 RAN，改用一條合成或由公開流量 trace 推出的「RAN 佔用 SM 數」時間序列，逐步改變給 AI 行程的 SM 上限，量 AI 側吞吐。Weaver 的 L40S 實驗就是這種作法（重播錄下的 SM reservation）。會損失：完全看不到 RAN 側的延遲與期限違反，也就無法驗證 Eunoia 的核心主張（保護 RAN）。
  - 在 A40 上，MPS 的 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 只能在行程啟動時設定，無法逐 slot 改；要做逐 slot 遮罩必須先確認 libsmctrl 或 Green Context 在 A40 上可用（未驗證）。
- 粗估工作量：照原樣無法做。替代路線約 1–2 週：確認 libsmctrl 在 A40 可用＋寫一個依時間序列改遮罩的控制器＋量 AI 側吞吐；結果只能當「機制可行性」，不能當 RAN 保護的證據。

## 6. 對我們有用的地方
1. **共存類型的定位**：Eunoia 共存的是「RAN 實體層（Aerial 全 PHY）vs LLM 推論」，受保護的是實體層 slot 期限，AI 側是盡力而為。**沒有訓練作業**。可用來說明既有 RAN GPU 共用工作保護的對象是什麼。
2. **明文把我們的方向列為未來工作**（§5）："In AI-for-RAN, AI models directly drive RAN decisions in real time, either within the PHY pipeline or through disaggregated interfaces such as the real-time RIC; the framework must therefore allocate resources to these models at the same priority as RAN processing, ensuring RAN stability and performance." ——即「RAN 用的 AI 模型推論」應與 RAN 處理同優先權，而他們尚未做。這是可直接引用的「問題被提出但未處理」的證據。
3. **預測式做法的先例**：用可觀測的負載量預測下一個時間單位的資源需求，並預測高百分位（99.8）而不是平均。與我們「預測推論負載、決定訓練能用多少」結構相同，只是時間尺度差三個量級（slot vs 作業）。
4. **可引的數字**：靜態 MPS 切分 108／24 與 52／80（132 SM）；unmanaged 下 120 秒 RAN 停擺；控制開銷 < 27 μs。
5. **Table 1 的比較框架**（Predictive／Transparent／硬體粒度／Real-time／Full-PHY & Multi-cell）可借來排我們自己的相關工作表。

## 7. 疑點與待確認
- 圖 4 的 TTFA 與 goodput 差距只有圖，文字沒有給數值；引用前需看原圖。
- 「P99 < 3 ms」的期限 3 ms 與 Beaver 用的 1.5 ms 不同，兩篇對上行期限的定義不一致，引用時不能混用。
- Table 1 把 Weaver 標為非預測式、YinYangRAN 標為半預測式，是作者的分類；Weaver 原文確實自述不做預測（見 Weaver 筆記）。
- libsmctrl 與 Aerial 的 MPS 是否同時使用、兩個行程的遮罩切換是否需要等舊 kernel 跑完，原文未述。
- 預測失準（低估）時的後備機制原文未述。
- 只有 4 頁，屬願景＋早期原型；多個 AI 應用並存時的行為未評估。
