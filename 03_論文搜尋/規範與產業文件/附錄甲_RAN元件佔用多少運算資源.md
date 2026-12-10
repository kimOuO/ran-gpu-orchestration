# H1　RAN 網路元件實際佔用多少運算資源、佔用如何隨時間變動

研讀日：2026-11-19。用途：「把 RAN 佔用納入實驗環境」時可引用的量測依據（主機：單台 32 核／125 GB／2×A40，無 MIG、可 MPS）。

## 讀法與可信度（先讀這段）

- 分六個小組讀：GPU 基頻分三組（甲：本組直接讀 Beaver、Weaver 正文、Eunoia、Kundu 兩篇；乙：GPU 基頻論文；丙：廠商／營運商原始頁面與官方文件），另有 CPU 基頻、控制器、規範與廠商各一組。乙、丙、CPU、控制器、規範五組由子組讀，其中 CPU 與控制器兩組又各再分給下層分讀員；主讀者讀的是分讀筆記與已比對的引文，沒有把每份原文再重讀一遍。各表的核對欄照實標示。
- 原文都以 curl 下載後轉文字再讀；搜尋摘要中的數字一律不採用。取不到的列在 (d)。
- 英文引文逐字。各組 quotes.json 合計 1,363 句（另加本檔末節 8 句）。各組用自己的比對程式回報全數通過（45＋98＋143＋450＋485＋142）；本組再用同一支較嚴格的程式（h1/verify.py）統一重跑，結果 1,357／1,363 通過，本檔末節 8／8 通過。未過的 6 句都不是用字不符，而是原文文字檔的斷行問題：vrAIn 會議版 2 句（該段抽字為逐字母斷行）、ORAN-HAutoscaling 2 句（網址被換行切開）、CLOUD-REF 1 句與 SKT＆DOCOMO 2026 1 句（跨頁／跨行）。這 6 句引用前請回原 PDF 核對。
- 標「讀圖」「僅圖」的數值是從圖上目視讀出，不在引文比對內。標「推定」的對應關係是依文字順序推得。
- 發表狀態只寫檔上所印字樣。
- 各組工作目錄（原文文字檔、quotes.json、分塊原稿）在 h1/ 下的 b1a、b1b、b1c、b2、b3、b4。


# 第一塊　GPU 上的基頻

## 甲　本組直接讀全文的五份

| 來源 | 發表狀態（檔上所印） | 硬體與組態 | 量到的佔用數字與條件（逐字原句） | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| Beaver（Yao 等，Duke）arXiv 2610.02522v1 | 檔上只印 arXiv:2610.02522v1 [cs.DC] 1 Oct 2026，無刊登處 | NVIDIA Aerial CUDA-Accelerated RAN release 25-3 上行（PUSCH）管線；主要在 H200（132 SM、141 GB HBM3e、4.8 TB/s）；另 A100、GB10（DGX Spark）、GH200。每 cell：100 MHz、273 PRB、4 天線、4 層、SCS 30 kHz、時槽 0.5 ms；測試向量重複到多個 cell | §1："find that a 20-cell load uses about 60% of peak streaming multiprocessor (SM) compute throughput and less than 10% of peak high bandwidth memory (HBM) bandwidth."；§3.1（Fig. 3a）："rises quickly but plateaus near 60% beyond 15 cells, while HBM bandwidth utilization remains below 10% even at 40 cells"；"uplink latency reaches the 1.5 ms deadline at 32 cells even though neither resource is saturated"；Fig. 3b："72 SMs is the smallest allocation that satisfies the p99.9 uplink deadline for 20 cells, leaving 60 SMs for a co-tenant"；App. A Table 4（20 cells、固定 72 SM）：每 cell 每時槽 GPU 執行時間 48.3–113.5 µs（"vector at 113.5 μs per cell" 為最重的 MCS-20），SM (% peak) 46–68%，HBM 流量 8.0–17.2 MB/cell（"moves 17.2 MB through HBM per cell, sustains 217 GB/s across the slot, and reaches 660 GB/s in its busiest kernel"）；跨 GPU（§6.3）："36 of the A100’s 108 SMs, 24 of the GB10’s 48 SMs, and 64 of the GH200’s 132 SMs to the vRAN"（A100、GB10 為 7 cells，GH200 為 16 cells）；下行（App. B）："cells and assigns 72 of the H200’s 132 SMs to the downlink"（52 cells） | "The required SM budget varies from slot to slot"；§3.3 C2："making a static partition either unsafe under peak load or wasteful under light load"。動態實驗（§6.2、Fig. 11）以兩條公開軌跡驅動 30 秒重播："map its traffic intensity to vRAN demand, and replicate the resulting workload across 16 cells"（Madrid）；TRACTOR 則是 MCS 軌跡、假設 PRB 全滿。圖 2(a)、11 顯示 vRAN SM 配額在 56–120 之間逐時槽變動 | (1) 完整 Aerial L1 上行在資料中心 GPU 上「結構性」用不滿：20 cells 也只有約六成 SM 運算吞吐、不到一成記憶體頻寬；(2) 佔用可以用「SM 數」表示且逐時槽變動；(3) 基頻佔用與 MCS 的關係有逐 MCS 的表（Table 4）；(4) 佔用序列由公開流量軌跡映射而來是文獻中已有的做法 | "for one cell in one slot; it is not a multi-slot traffic trace."——負載是單時槽測試向量重複，無空口、無 L2 以上、無 UE；時間變動是軌跡「映射」出來的，不是實網 GPU 佔用的錄製；未報 GPU 顯存（VRAM）佔用量；"All rows are measured uplink-solo at 20 cells on the same 72-SM partition."；SM 佔用是 Nsight 的 SM throughput 百分比，非 nvidia-smi 利用率；無 A40 | ✓全（正文＋附錄 A–D＋參考文獻） |
| Weaver（Xue 等，Edinburgh／NUS／Cisco）arXiv 2609.35276v1 | 檔上只印 arXiv:2609.35276v1 [cs.DC] 28 Sep 2026，無刊登處 | 只有 LDPC 解碼在 GPU（look-aside）：OAI＋Sionna RK；DGX Spark（48 SM）；微觀用 ulsim 掃 MCS 0–28 × PRB 0–273、LDPC 固定 10 次迭代；實機 "stack with GPU-accelerated LDPC decoding [8] on a 48-SM DGX Spark, using band n78 (3.5 GHz TDD, 40 MHz)"；訓練端另用 L40S（48 GB） | 摘要："Our analysis finds that 40–85% of GPU capacity is unused"；§3.1："completes LDPC decoding in ∼700µs"（最壞組態）；"SM utilization reaches only ∼35%, for a single DU, and remains below 20% across most operating points (MCS ≤ 20, PRB ≤ 200), leaving over 80% of the available SMs on the GPU idle"；"Arithmetic Compute Utilization (ACU) reaches only ∼12%"；記憶體頻寬利用率 "ranges from 10–60% depending on transport block (TB) size and redundancy"；§3.2（六站軌跡重播）："busiest site during peak demand, roughly 85% of SM capacity remains available"；Table 4（4 UE、600 s、TRACTOR 兩情境）：未整形的平均 RAN SM 數 14.2／8.4（共 48），SM 轉換 435 次（0.7/s）／744 次（1.2/s）；以每秒峰值定分割的 MPS 式做法 "reserves 2.4–2.7× more SMs because each partition must accommodate the peak demand within its interval"（34.1／22.5 SM）；Fig. 4a 範例片段平均 16.9 SM | §1："RAN compute usage varies with the traffic it carries while compute infrastructure is typically provisioned for the peak usage (worst case)."；微觀：逐時槽突發（Fig. 4a、Fig. 10）；宏觀：單站日夜型態（02:00–06:00 最低）、站間尖峰錯開（Fig. 3） | (1)「為最壞情況預留導致閒置」有 GPU 側的原句；(2) 佔用以 SM 數序列表示、可錄下後在另一張 GPU 重播（"RAN SM-reservation traces (rescaled to the L40S SM count)"）——這是「重播佔用序列」做法的直接先例；(3) 靜態／秒級分割要預留 2.4–2.7 倍 | 只把 LDPC 放 GPU，不是完整 L1；單一 DU、40 MHz；DGX Spark 是統一記憶體小 GPU；重播的 L40S 上沒有 RAN 在跑（本組依 §7.1.2／§7.2 文字的判讀，作者未把它列為限制）；40–85% 是摘要的總括數字，組成見 §3；註腳 1 的 "deploying a GH200 server (each with about 1 PFLOP capacity) for every 20 cells, as per the benchmarking in [42]" 是引 NVIDIA 的基準，非本文量測；顯存只報自身開銷 "consuming 320 MB of GPU memory" | ◐部→合併後✓：正文（§1–§9）由本組讀，附錄與參考文獻由子組 B1b 讀（見下表） |
| Eunoia（Wu 等，Rice）arXiv 2610.15404v1 | 檔上只印 arXiv:2610.15404v1 [eess.SP] 11 Oct 2026，無刊登處 | NVIDIA Aerial（ARC-OTA 1.7）完整 L1 在 GH200；空口：Foxconn 4×4 O-RU、100 MHz、7.2 split、Amarisoft UE 模擬器 4 UE；放大：TestMAC＋RU emulator（兩台 GH200）最多 27 cells | 靜態分割對照（§4.2，27 cells）："The RAN prioritized partition assigns 108 SMs to the RAN and 24 SMs to TimelyLLM."（另一組 52／80，RAN 受損）；負載 "There are up to 138 UEs with DL traffic and up to 61 UEs with UL traffic in this fluctuated scenario."；Table 2：8／16／24／27 cells 時 DL 吞吐 5266±887 至 11483±4910 Mbps；容量敘述（§1）："Aerial is capable of running the complete 5G physical layer, the O-DU-Low, for tens of 5G cells on a single Hopper or Blackwell GPU"。實際 SM 使用量只在 Fig. 3（縱軸 0–100 SM、220 s 與 30 ms 兩種時間尺度）以曲線呈現，正文無數值 | §1："changes at the slot-level (sub-millisecond) granularity"；"key insight is that the GPU demand of the RAN is a function of RAN state: the number of active cells and UEs, per-cell uplink and downlink throughput, modulation and coding scheme, physical resource block allocation, and MIMO layers."；MIG 靜態切分："Thus, each partition has to be provisioned for the worst case, which leads to underutilized resources in lower load scenarios."；預測器 "predict the 99.8th percentile of the next slot SM usage instead of the mean as a conservative measure for RAN safety" | (1) 完整 L1（含空口與 UE）的 GPU 佔用隨 RAN 狀態逐時槽變，可由 cell 數、PRB×層、TB、MCS 預測；(2) 不管理時 LLM 會把 RAN 擠掛（"the RAN simply stalls at 120 seconds"）；(3) 27 cells 的 RAN 優先靜態分割要 108／132 SM | 4–5 頁的早期原型稿；SM 用量無表列數字；GPU 型號的 SM 總數（132）是由 108＋24 推得，文中未明寫；無顯存數字；放大情境是模擬器（TestMAC），非 27 個真 cell | ✓全（含參考文獻） |
| Kundu 等（NVIDIA）"AI-RAN: Transforming RAN with AI-driven Computing Infrastructure" arXiv 2501.09007 | 檔上印 "This work has been submitted to the IEEE for possible publication."（Eunoia 的參考文獻 [12] 把它列為 IEEE Communications Magazine 64(1), 2026；本組未讀刊登版） | PoC：MGX GH200 伺服器、2 張 GPU；GPU 1 用 MIG 切兩份；RAN 為 "5G node B (gNB) equipped with 4 transmit antennas and 4 receive antennas (4T4R). The 5G signal has a 100 MHz carrier bandwidth with a 30 kHz subcarrier spacing."（cell 數未寫） | §V："the first GPU instance utilizes up to 40% of the total GPU 1’s resources to execute the 5G RAN workload"；"as opposed to a RAN-only workload that would peak at 40% GPU usage, leaving 60% underutilized"；§II（轉述 Aarna AMCOP 產品）："improving underlying hardware utilization from an average 30%-40% (running only RAN workload) to nearly 100% (running AI and RAN workloads in parallel)" | "This multi-tenancy can be either in time or in space: dividing the resources based on time of the day, or based on percentage of compute."；Fig. 5 為三條利用率曲線（AI、RAN、合併），無數值表、無時間軸說明 | 廠商自己說 RAN-only 在 GPU 上峰值約 40%、平均 30–40%，其餘閒置；MIG 40／60 切分是 NVIDIA 自家 PoC 的組態 | 40% 是 MIG 配額上限下的敘述，不是量測方法明確的利用率；30–40% 是第三方產品敘述、無引用；無 cell 數、無流量條件、無顯存；作者全為 NVIDIA，屬廠商自述 | ✓全 |
| Kundu 等（NVIDIA）"Hardware Acceleration for Open Radio Access Networks: A Contemporary Overview" arXiv 2305.09588 | 檔上印 "This work has been submitted to the IEEE for possible publication."（Kundu 2501.09007 的參考文獻 [1] 把它列為 IEEE Communications Magazine 62(9), Sep. 2024；本組未讀刊登版） | 綜述；無量測平台。用例為 GPU inline L1（§V）的資料流設計 | §III：gNB-DU 的處理量 "scales with number of connections, transmission time interval (TTI), bandwidth, and antenna branches"；100 MHz、30 kHz、64T64R 時 "about 85% of the processing demand of the RAN protocol layers comes from the PHY layer (including beamforming) [4]"（引他人）；§II（D-RAN）："use dedicated and overprovisioned hardware to provide capacity for peak demand, resulting in underutilized resources most of the time." | §VI 未來方向：把加速器放進雲原生資源池 "allows for dynamically orchestrating resources between the RAN processing and off-peak workloads" | 「為尖峰超配、大多數時間閒置」的綜述級原句；PHY 佔 RAN 協定處理量的大宗（85%，64T64R 條件） | 無任何 GPU 利用率、顯存或每時槽時間的量測；85% 是引用 [4]，非本文數據；綜述、廠商作者 | ✓全（參考文獻清單末段未逐條讀） |


## 乙　GPU 基頻論文（子組 B1b）

| 來源 | 發表狀態（照檔上所印） | 硬體與組態 | 量到的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| Weaver arXiv 2609.35276（僅附錄與參考文獻；正文由上層讀） | arXiv（正文首頁由上層核對） | DGX Spark（GB10，48 SM）；OAI＋SionnaRK GPU LDPC（只有 LDPC 上 GPU）；n78、106 PRB、30 kHz、40 MHz、TDD DDDDDDDSUU（上行約 20%）；4 UE（Q6、Q7） | 附錄 A.2／圖 12：MCS 15、162 PRB、48 SM 不限 SM 時，LDPC 佔滿 48 SM 約 550 µs（SMU 約 100%、GBU 約 65%、ACU 約 40%），其餘約 450 µs 閒置（Q1、Q3）；限 16 SM 時 SMU 約 33%、持續約 820 µs（Q2、Q4）。B.1：查表以 P99 對 800 µs 預算（Q5）。E：每個 Green Context 約 20 MB、最多 16 個共 320 MB（Q11） | 時槽內：先爆發後閒置；跨時槽：SM 需求以 8 SM 為級距、30 時槽（約 15 ms）才降一級（Q15、Q16）；6 分鐘重播中剩餘算力在 2–8 s 尺度變動 80 次（Q14） | 「只把 LDPC 放 GPU」時，單一上行時槽內 GPU 有約一半時間閒置；佔用可用 (MCS, PRB)→SM 數查表表示；重播序列可由 TRACTOR 軌跡導出 | 只有 LDPC，全 L1 未做（Q12）；通道與流量是 RFSIM 重播 TRACTOR（Q8、Q9），非空中；多站用模擬器、各站獨立隨機抽軌跡（Q10）；Green Context 為 NVIDIA 專屬（Q18）；圖 12 的 162 PRB 與 D.1.1 的 106 PRB 不一致，附錄內未說明 | ◐部（第 1100 行至檔尾：參考文獻、附錄 A–F、演算法 1） |
| Villa 等 arXiv 2512.06493（dApps／Aerial Testbed） | “submitted to IEEE for possible publication”（Q20）；arXiv v3 | GH200（72 核 Grace＋H100，132 SM）與 DGX Spark；Aerial L1＋OAI L2；1 cell 100 MHz 4T4R，1 UE 上行 100 Mbps；另以 RU 模擬器接到 10 cell 滿載測試向量（Q24、Q27） | **沒有報 L1 本身的 GPU 利用率或顯存**。給的是共用方式的副作用：時間切片下 dApp 每個上行時槽處理時間 703／502／323 µs（MPS 下 36 µs），原因是等 L1 用完 GPU（Q25、Q26）；MIG 切法 4g.48gb 給 L1、3g.48gb 給 dApp（Q21）；L1 自己已在用 MPS（Q22）；CPU：L1、L2、OS 各用隔離核（Q23） | 上行三連時槽內 GPU 被 L1 佔用的程度逐槽下降（最後一槽才空） | L1 與其他 GPU 工作共用時：MPS 與 MIG 可行、時間切片多約 0.5 ms；可間接看出上行時槽期間 L1 佔住 GPU | 作者含 NVIDIA 員工；MPS 無隔離保證（Q29）；10 cell 為模擬器；無利用率／顯存時間序列 | ✓全（正文；參考文獻未逐條讀） |
| InterfO-RAN arXiv 2507.23177 | “accepted for publication on the Proc. of ACM MobiHoc 2025”（Q31） | X5G：Gigabyte E251-U70，24 核 Xeon Gold、96 GB、A100（Q33）；Aerial cuBB＋OAI；1 cell、1 UE、iPerf 上行 | 文字：cuBB 的 PHY 最多用 50% GPU（Q32）；暖機期 3.3%／61.79 W（無 dApp，Q34）；高流量 63.83 W（無 dApp）對 66.13 W（Q35）。圖 12(a) 讀圖：gNB 關約 0–3%、無 UE 約 7%、有 UE 無流量約 25%、高流量約 47–48%；功耗約 60–66 W | 以分鐘為尺度的階梯：無 UE→無流量→高流量各一階；功耗幾乎不動 | A100 上單 cell Aerial 的 nvidia-smi 利用率隨連線／流量狀態分三階；功耗對流量不敏感 | 單 cell 單 UE；「最多 50%」出自同一張圖；利用率量測工具未明寫；無顯存數字 | ✓全（正文） |
| YinYangRAN（Lo Schiavo 等） | 檔上未印刊登處（Zenodo 作者版）；Weaver 參考文獻 [60] 記 IEEE INFOCOM 2024 | HP 伺服器、Xeon Gold 6240R 16 核、A100 40 GB；商用 GPU **LDPC（FEC）**經 BBDev，CPU 側 FlexRAN 作後備（Q47）；100 MHz；RU／UE 為模擬（Q43） | 圖 4：為守住 1 ms，DU 所需 SM 佔比依情境（TB 數、SNR、MCS、RB）從 1% 到 80%（Q39）；專用 A100 時延遲分佈遠低於 1 ms（Q38）；重配置 MIG 6.9 s、MPS 0.266 s，其間 GPU 不能跑任何工作（Q41、Q46） | 需求隨負載變：以 4G／5G 實網 cell 每 5 分鐘負載序列驅動（Q42）；控制週期 1 s 以上（Q44） | 在 A100 上以 MPS 的 SM 百分比切給 LDPC 是可行做法，所需比例隨流量情境大幅變動——與我們「無 MIG、可 MPS」最接近 | 量的是 FEC 延遲（Q48），不是整個 L1；空口為模擬；未報顯存與 nvidia-smi 利用率；MIG 最小片 1/7 SM＋5 GB（Q45）為背景敘述 | ✓全 |
| Basaran 等 “Next-Gen AI-on-RAN: AI-native, Interoperable, and GPU-Accelerated Testbed Towards 6G Open-RAN” | 檔上未印刊登處（TU Berlin TKN 作者典藏檔）；搜尋結果列為 IEEE ICC 2025；未找到 arXiv 編號 | Gigabyte E251-U70、A100、24 核 Xeon Gold 6240R、96 GB；Aerial＋OAI；Foxconn 4T4R | **沒有 L1 的 GPU 利用率／顯存／每時槽時間**。只有 LSTM 訓練時間：GPU 5286 s 對 CPU 6980 s（Q50），CPU 是另一台 10 核 2.7 GHz（Q51）；式 (7) 的利用率 U 是公式，沒有代入量測值 | 無 | 同一張 A100 同時跑 L1/L2 與訓練是做過的（Q49） | 「32%」是 GPU 對另一顆 CPU 的訓練時間差（我核算 (6980−5286)/5286≈32%），不是共置下對 RAN 的影響；RAN 側指標在共置時未報 | ✓全（正文） |
| Basaran、Dressler “XAI-on-RAN” arXiv 2511.17514（自行加入，同一測試床） | NeurIPS 2025 Workshop AI4NextG（檔上所印） | 同上 A100（Q53） | 表 2：推論窗內 GPU 利用率基準約 63%（Q52），加可解釋模組約 70–73%，SHAP 為離線估計 86%（Q54、Q55） | 無時間序列 | 給出「L1/L2＋推論」同卡時的總利用率量級 | 未拆出 L1 佔多少；量測工具與流量條件未寫；一列為推估 | ✓全（正文） |
| DecodeX arXiv 2511.02952 | 檔上只印 arXiv v1（4 Nov 2025）；Weaver 參考文獻 [54] 記 HotMobile ’26 | Aerial v25.2 pyAerial LDPC 單元測試：雙路 EPYC 9355＋4 張 H200（Q56），另 RTX 3090、RTX 6000 Ada；CPU FlexRAN（Xeon 6348）；ACC100；Jetson Orin（Sionna-RK） | 圖 4（讀圖）：GPU 利用率軸 0–17.5%；循序解碼約 2% 以下且不隨 UE 數變，平行解碼隨 UE 數升到約 17%（Q57、Q58 為文字敘述）；LDPC 核心時間循序到約 1.5 ms（50 UE）、平行約 0.05–0.1 ms；含搬運總延遲 50 UE 時約 4.0／2.9 ms | 隨 UE 數（平行度）線性上升；對 SNR 幾乎不敏感 | 單獨 LDPC 核心在資料中心級 GPU 上只佔很小的利用率；主機與裝置間搬運主導總延遲 | 離線單元測試、非即時 gNB；Jetson 結果不列入比較（Q60）；功耗未量（Q61 為展望） | ✓全 |
| Yet 等 “SLA-Aware Distributed LLM Inference Across Device-RAN-Cloud” arXiv 2602.23722 | “Accepted to IEEE INFOCOM Workshops 2026 (6G AI-RAN 2026)”（Q62） | 3 台 GH200（96 GB，MIG）；Aerial low O-DU＋OAI；1 個 3g.48GB 片保留給 Aerial（Q63、Q64）；下行灌滿約 200 Mb/s（Q66）；0–20 個並行推論 | **沒有報 Aerial 的 GPU 利用率／顯存用量**（設定表說有記錄 GPU/MIG 利用率，但未列數字）。給的是配給量：3g.48GB；以及 0–20 並行下時槽指示率、上行準時率不變（表 V） | 無 | Aerial 被分到固定 48 GB、3/7 運算片的 MIG 是實際部署做法；不開 MIG 時 Aerial 佔整張卡（Q65） | 只做 MIG，沒有 MPS／時間切片對照；單 cell；結論限於其組態（Q67） | ✓全（正文） |
| Cammerer 等 Sionna Research Kit arXiv 2505.15848 | 檔上只印 arXiv v1（19 May 2025） | Jetson AGX Orin＋USRP B210＋商用數據機（Q68） | **全文 2 頁示範稿，沒有任何每時槽時間、GPU 利用率或顯存數字**；只敘述有 CUDA LDPC 並靠統一記憶體降低搬運（Q69、Q70） | 無 | GPU LDPC 已整進 OAI 是事實 | 無量測 | ✓全 |
| Sionna RK 線上教學頁 tutorials/ldpc_cuda（自行加入） | 網頁（nvlabs.github.io） | DGX Spark／Jetson | 讀到的兩頁未見時間或利用率數字；解碼跑到最大迭代數才停（Q71） | 無 | 實作細節 | 非量測文件 | ◐部（index 與 ldpc_cuda 兩頁以關鍵詞掃過＋讀尾段；LDPC_background 頁未讀） |
| CAORA（Shah 等）arXiv 2507.09124 | 檔上未印刊登處與 arXiv 戳記；Weaver 參考文獻 [63] 記 IEEE OJ-COMS 6:7939–7954, 2025 | **純 Python 模擬**（Q75）；資源單位＝A100-SXM4-40GB 的 1g.5gb MIG，共 21 片（Q72、Q76） | RAN 的 GPU 需求**不是量的**：把巴塞隆納軌跡的 RNTI 數做最小最大正規化到 [0,1]，直接當成「佔最大資源的比例」（Q73、Q74）；尖峰時配約 80% MIG 給 RAN 是演算法輸出（Q77） | 隨 RNTI 數（2018–2019 軌跡）變 | 只能當「有人用使用者數比例代表 RAN 的 GPU 需求」的建模先例 | 無任何實機 GPU 量測；RNTI→GPU 的線性對應無驗證 | ✓全（正文） |
| X5G（Villa 等，作者含 NVIDIA）arXiv 2406.15935（自行加入） | “accepted for publication on IEEE Transactions on Mobile Computing”（Q78） | GH200（72 核 Grace＋H100）；Aerial＋OAI；1 cell 100 MHz 4×4、DDDDDDSUUU；1 UE 循環三種操作，各間隔 10 分鐘：斷線、下行 iPerf 1 分鐘（目標 50 Mbps，Q82）、上行 iPerf 1 分鐘（圖 19 圖說） | 圖 19（一小時窗）：無 UE 接近 10%，下行流量約 50%，閒置與上行 35–40%；功耗 129–132 W（Q79、Q80；圖說寫的是「Grace Hopper server node」的功耗，是否僅 GPU 原文未明） | 分鐘尺度階梯；有 UE 但無流量時仍 35–40% | 目前讀到最直接的「Aerial 單 cell 的 GPU 利用率時間序列」；利用率不與流量成正比，底載很高 | 單 cell；多 cell 不線性、「每台最多 20 cell」是引用廠商文件（Q81）；無顯存 | ◐部（讀了 §4 硬體段與 §5.6 全段；其餘章節只用關鍵詞掃過） |
| Villa 博士論文 arXiv 2601.19027（自行加入） | 博士論文（Northeastern，Dec 2025）；arXiv v1 | 同 X5G、InterfO-RAN | 圖 4.19、圖 5.19 與上兩篇相同內容，無新數字 | 同上 | 重複佐證 | 同上 | ◐部（只讀 §4.5 尾段與 §5.3.4、§5.3.6 對應段） |
| Elango 等 “Exploratory Study of CPU–GPU Frequency Interactions…”（自行加入） | 檔上未印刊登處（作者網頁檔名 ngopera26） | X5G 單節點：A100、Aerial cuPHY＋OAI、40 MHz、1 UE、下行 50 Mbps 120 s（Q84、Q87） | CPU：上下行各至少 2 顆專用核才穩（Q83）；表 I 共列 7 顆核（PHY 上下行 4,5／6,7；H2D 複製 11；L2 計時 9；DPDK 輪詢與低優先工作同在 10）。能耗（CPU 封裝＋GPU）13.5–20.7 J/MB（Q85）；GPU 功耗以 nvidia-smi 1 Hz 取樣 | 改變的是時脈頻率而非流量 | GPU 基頻仍需固定數量的即時 CPU 核；能耗量級 | 單一硬體、單 UE、靜態頻率（Q86）；未報 GPU 利用率 | ✓全（正文） |
| Barker 等 “Six Times to Spare” arXiv 2602.04652（自行加入） | arXiv v3（24 Jun 2026） | DGX Spark（Grace 20 核＋GB10）與 i9-14900K＋RTX 4090；Sionna LDPC5G (512,1024)、16-QAM、批次 1–20480 | GB10 稠密批次下每碼字攤提 0.026／0.064／0.126 ms（4／10／20 次迭代）＝0.5 ms 時槽的 5%／13%／25%（Q88、Q89）；GB10 解碼時約 30 W，低載基準 11–12 W（Q90） | 隨批次與迭代數變 | LDPC 單核心在整合式 GPU 上的時間與功耗增量量級 | 離線微基準、TensorFlow 高階運算子（Q91）；攤提時間非單碼字延遲；作者含 NVIDIA 員工 | ✓全（正文） |
| Pennybacker 等（DeepSig）arXiv 2608.04338，OCUDU CUDA 後端（自行加入） | arXiv v1（5 Aug 2026） | DGX Spark（GB10＋ARM）；OCUDU 全 gNB＋假 RU；100 MHz、30 kHz；1T1R 1–12 sector、4T4R 1–6 sector，每 cell 1 UE 滿緩衝 | 表 I：GPU 利用率平均／最大，1T1R 1 sector 10.4／12.0%、4 sector 39.8／52%、9 sector 51／69%（Q94）；4T4R 1 sector 5.0／6.0%、6 sector 20.9／30%（Q92、Q93）；主機 CPU 平均 21.3–49.6%；行程 RSS 5.6–13.2 GB；PUSCH 100 MHz 4 層 GPU 平均約 587 µs（Q95） | 隨 sector 數大致上升但非單調（1T1R 5 sector 33.5% 低於 4 sector 39.8%；12 sector 58.0／83.0%）；每 500 ms 取樣（Q97） | 目前讀到唯一「GPU 利用率對 cell 數」的表；瓶頸在主機端排程而非 GPU | 廠商自述；假 RU、不含 RF／低層 PHY／前傳（Q96）；失敗點會重試到通過（Q98）；非 Aerial | ✓全 |
| ETHOS（Wu、Doost-Mohammady、Sabharwal，ACM WiNTECH ’25） | — | — | — | — | — | — | ✗取不到 |


## 丙　廠商／營運商原始頁面與官方文件（子組 B1c；原句見附錄 Qn）

| 來源 | 發表狀態／版本與日期（照頁面所印） | 硬體與組態 | 量到或宣稱的佔用數字與條件（原句見 Qn） | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| NVIDIA 新聞稿 "NVIDIA and SoftBank Corp. Accelerate Japan's Journey to Global AI Powerhouse"　https://nvidianews.nvidia.com/news/nvidia-and-softbank-accelerate-japans-journey-to-global-ai-powerhouse | 〔自述〕Press Release，頁面印 November 12, 2024 | 未寫伺服器型號、cell 數、頻寬；只說神奈川戶外試驗 | 傳統電信網路平均只用到峰值容量的三分之一、其餘三分之二可賣給 AI 推論（Q1）；每 1 美元 capex 約回收 5 美元、ROI 最高 219%（Q2，附註 Q3 聲明不保證）；戶外試驗同時跑 AI 推論（Q4） | 只有定性一句：運算須隨供需動態增減（Q5） | 「三分之一」這個說法的原始出處之一，可當「RAN 佔用遠低於峰值」的業界自述 | 沒有量測方法、沒有說是哪種資源（CPU／GPU／PRB）、哪個網路、多長時間的平均；屬估計與願景數字 | ✓全 |
| NVIDIA 技術部落格 "AI-RAN Goes Live and Unlocks a New AI Opportunity for Telcos"（Kanika Atri）　https://developer.nvidia.com/blog/ai-ran-goes-live-and-unlocks-a-new-ai-opportunity-for-telcos/ | 〔自述〕頁面印 Nov 12, 2024 | GH200 伺服器（多台同機櫃）＋BlueField-3＋Spectrum-X；20 個 RU、100 支 UE；SoftBank L1（Aerial 函式庫）＋Fujitsu L2＋OpenShift | 每台 GH200 在 RAN-only 模式處理 20 個 100 MHz cell，每 cell 峰值下行 1.3 Gbps、戶外 816 Mbps（Q6、Q10）；並行用靜態配置（Q7），例 60% RAN／40% AI（Q8）；RAN-only 容量利用率 33%、AI-RAN 近 100%（Q9）；圖 1 的 alt 文字寫儀表板顯示叢集 GPU 利用率最高 100%、傳統 RAN-only 平均 30%（Q14）；經濟試算以三分之一 RAN＋三分之二 AI 為情境（Q12） | 定性：多租戶可按一天中的時段或按運算百分比切分（Q11） | 「20 cells／GH200」為 RAN-only 模式的容量說法；「33%／30%」為行銷數字；RAN 與 AI 並行在試驗中是靜態切分而非動態 | 33% 與 30% 兩個數字在同一頁並存、未給量測方法；圖 1 是圖片，本次只讀到 alt 文字，未讀到曲線數值；20 cells 是 RAN-only，不是與 AI 並行時的數字 | ✓全（圖片內容除外） |
| NVIDIA 技術部落格 "Enhanced DU Performance and Workload Consolidation for 5G/6G with NVIDIA Aerial CUDA-Accelerated RAN"（完整題名見 Q15）　https://developer.nvidia.com/blog/enhanced-du-performance-and-workload-consolidation-for-5g-6g-with-aerial-cuda-accelerated-ran/ | 〔自述〕頁面印 Apr 22, 2024 | MGX GH200＋BlueField-3；cuPHY 與 cuMAC 同一個 GPU instance、L2+ 在 CPU（Q19） | 內文沒有印出「每台 GH200 20 個 cell」這句：圖 3 講 100 MHz 4T4R 峰值 cell 密度隨軟體版本提升（Q18），圖 3 alt 文字寫兩年提升到 20 倍（Q22）；20 cells 出現在 cuMAC 多 cell 排程的模擬條件（Q20）；RAN 基礎設施顯著低度使用（Q16）；TCO 試算假設平台約 30% 時間可給 AI（Q17）；6-cell 64T64R 若用 CPU 約需 240 核（Q21） | 無時間序列 | 可引為「同一 GPU 上 L1＋L2 排程器共置」與「廠商自述低利用」的來源 | 被引用為「每台 GH200 約 20 cells」基準時要注意：內文文字沒有這個數字，數字在圖 3（圖片，本次未能讀到柱高）；~30% 是「可給 AI 的時間」假設，不是量到的 RAN 利用率 | ✓全（圖片內容除外） |
| NVIDIA 技術部落格 "Bringing AI-RAN to a Telco Near You"（Soma Velayutham）　https://developer.nvidia.com/blog/bringing-ai-ran-to-a-telco-near-you | 〔自述〕頁面印 Oct 08, 2024 | Aerial RAN Computer-1＝GB200 NVL2（2 Blackwell GPU＋2 Grace CPU） | 單一用途基地台通常只有 30% 利用率、AI-RAN 可提高 2–3 倍（Q23）；100% 給 RAN 約 36 個 100 MHz 64T64R、50:50 時約 18 個（Q27、Q28）；單站可用 MIG 把半台給 RAN、半台給 AI（Q26） | RAN 工作負載資源利用率隨一天中的時間變動（Q24），可搶占的 AI 工作填滿低用量時段（Q25）；圖 3 alt 文字：AI 與 RAN 隨時段與站點活動變化（Q29） | 「30%」說法的另一個原始出處；廠商自己把 RAN 佔用描述為日週期變動 | 36／18 cells 是平台規劃數字（當時 GB200 NVL2 尚未量產，表內 Sample: Q4 2024），無量測；日變化只有示意圖 | ✓全（圖片內容除外） |
| NVIDIA "AI-RAN: Artificial Intelligence – Radio Access Networks Frequently Asked Questions"　https://docs.nvidia.com/aerial-resources/2025_AI-RAN_FAQ.pdf | 〔自述／白皮書〕March 2025；Document History 版本 01，March 18, 2025 | 參考架構：MGX GH200＋BF3＋Spectrum-X；D-RAN 建議 GH200 或 Grace C1＋L4／L40S（Q97） | 平均基礎設施利用率低（Q94，無數字）；最多 20 個 4T4R cell 的典型部署用一個 200G 埠跑前傳（Q95）；RAN 低度使用時可跑 AI 推論（Q96） | 無 | 可引為 GPU 型號選項（L4／L40S 用於 D-RAN）與 20×4T4R 的部署尺度 | 沒有利用率數字、沒有量測 | ✓全（1.1–4.2 與參考文獻） |
| SoftBank 新聞稿 "SoftBank Corp. Develops 5G L1 Software, Achieving Carrier-grade High Performance and Quality vRAN on NVIDIA Grace Hopper Platform"　https://www.softbank.jp/en/corp/news/press/sbkk/2024/20241113_03/ | 〔自述〕November 13, 2024 | 單台 GH200 伺服器；4.9 GHz；100 MHz；最多 4 層 MIMO；20 cells；藤澤市戶外；100 多支終端 | 單台處理 20 個 100 MHz 5G cell 的基頻、每 cell 最大約 1.3 Gbps（Q30）；用 100 多支終端測穩定度（Q31）；「世界首次」依 NVIDIA 確認（Q32） | 無 | 營運商自述的「20 cells／GH200」原始頁面 | 只有容量與吞吐，沒有 GPU／CPU 利用率、沒有顯存、沒有各 cell 流量；未說 20 cell 是否同時滿載 | ✓全 |
| SoftBank 新聞稿 AITRAS 發表　https://www.softbank.jp/en/corp/news/press/sbkk/2024/20241113_06/ | 〔自述〕November 13, 2024 | GH200；L1 基於 NVIDIA AI Aerial | orchestrator 依 AI 與 RAN 特性動態配置運算資源（Q33） | 定性 | AITRAS 的產品定位 | 全頁沒有利用率或容量數字 | ✓全 |
| SoftBank 新聞稿 orchestrator　https://www.softbank.jp/en/corp/news/press/sbkk/2024/20241113_05/ | 〔自述〕November 13, 2024 | Red Hat OpenShift；GH200 | 依即時資源可用量最佳化（Q35）；NVIDIA 引言稱 RAN 基礎設施低度使用（Q34） | 定性 | AI 與 vRAN 同一虛擬化平台的營運商自述 | 無數字 | ✓全 |
| SoftBank 新聞稿（與 Nokia）　https://www.softbank.jp/en/corp/news/press/sbkk/2025/20250303_02/ | 〔自述〕March 3, 2025 | 單台 GPU 伺服器；Nokia vRAN（部分 vDU 處理卸載到 SmartNIC）＋AI 應用 | orchestrator 監看可用 CPU／GPU 資源（Q36）；用 vRAN PM 計數器（如連線用戶數）預測未來 vRAN 流量需求（Q37） | 以 PM 計數器預測流量（定性） | 「以 RAN 流量預測驅動資源配置」已有營運商展示 | 無數字；此處 vRAN 的 L1 在 SmartNIC 而非 GPU | ✓全 |
| SoftBank 技術頁 "From Proof-of-Concept to Commercial Deployment of AI-RAN"　https://www.softbank.jp/en/corp/technology/research/topics/224/ | 〔自述〕Jul 16, 2026 | 慶應 SFC 驗證環境；GH200；單台 AITRAS 伺服器 | 單台處理 20 個 100 MHz 4T4R cell，同時 100 台裝置影音串流（Q38）；評估 RTX PRO 4500／6000（Q39） | 無 | 2026 年的更新仍沿用 20 cells、100 MHz、4T4R 這組數字 | 無利用率 | ✓全 |
| SoftBank 研究新聞（七篇新聞稿導覽）https://www.softbank.jp/en/corp/technology/research/news/052/ 與白皮書公告 topics/198 | 〔自述〕Nov 13, 2024（news/052 頁首所印） | — | 無數字（未引句） | — | 僅作索引 | topics/198 只是白皮書公告頁，白皮書本體未取得 | ✓全（兩頁皆短） |
| AI-RAN Alliance "Vision and Mission White Paper"　ai-ran.org/wp-content/uploads/2024/12/AI-RAN_Alliance_Whitepaper.pdf（原站已改版回傳首頁；經 web.archive.org 2025-03-14 快照取得） | 〔自述／聯盟白皮書〕檔內未印日期與版本（網址路徑為 2024/12） | — | 使命為最大化 RAN 資產利用率（Q141）；AI-and-RAN 目標為提高平台整體利用率（Q142）；WG2 要驗證多租戶下維持 RAN SLA（Q143） | 無 | 可引為「提高利用率」是聯盟層級的既定目標 | 全文 13 頁沒有任何利用率數字，也沒有量測；AI-on-RAN 等後續白皮書本次未取得 | ✓全 |
| SK Telecom & NTT DOCOMO 白皮書 "Key Enabling Features for the Evolution of vRAN and the Path to AI-RAN"　https://www.docomo.ne.jp/english/binary/pdf/corporate/technology/rd/docomo6g/vRAN_AIRANWhitePaper_30March2026.pdf | 〔營運商白皮書〕March 2026 | 資源池分析：1 個 LTE DU hub（1,539 cells）＋1 個 5G DU hub（709 cells），SKT 商用網一週、5 分鐘粒度的下行 PRB 用量與活躍 UE 數；GPU 重配試驗在 GH200、MIG | 尖峰外大部分基地台運算資產閒置（Q98）；舉例平均 PRB 利用率僅 15%（Q99）；分析假設 L1 運算量隨 PRB 利用率線性、L2 隨活躍 UE 數（Q100）；滿載時各層佔比假設 L1 50%／L2 30%／其他 20%（Q101）；MIG 重配時 GPU 使用通常會中斷（Q102） | 流量白天高、夜間明顯下降（Q103，圖 6）；資料為一週 5 分鐘粒度 | 獨立於 NVIDIA 的營運商資料來源：給了「L1 ∝ PRB 利用率」「L1:L2:其他＝50:30:20」這組可直接拿來合成負載的假設，以及 MIG 重配會中斷的實測觀察 | 15% 是「舉例」；線性與 50/30/20 是分析假設不是量測；伺服器數降幅是理想化估算；試驗自述為概念性驗證（Q104）；圖 6–8 為圖片 | ◐部（讀了 §3.2.1、§3.2 效益分析假設與結果段、§3.3.4 末–§3.3.5 全段；其餘只做關鍵字掃描） |
| Aarna Networks 新聞稿（經 EIN Presswire 發布）https://www.einpresswire.com/article/726761373/ | 〔自述〕July 16, 2024 | AMCOP 編排 | 監看 RAN 利用率、把未用的 GPU 週期配給 ML（Q113） | 定性 | — | 此頁沒有「30–40%」這個數字；該說法的原始出處本次未找到 | ◐部（正文段落） |
| NVIDIA Aerial CUDA-Accelerated RAN 24-1 "Multicell Capacity"　https://docs.nvidia.com/aerial/archive/cuda-accelerated-ran/24-1/aerial_cubb/aerial_cuphy/release_notes/multicell_capacity.html | 〔技術文件〕24-1；Last updated on Jul 15, 2024 | 100 MHz、4T4R、TDD、80-slot 流量模型（7-beam）；peak：270 PRB、DL 1469.14 Mbps；average：132 PRB、DL 523.10 Mbps（Q49、Q50）；每 slot 每 cell 6 UE（Q51） | 各平台 cell 數：Grace Hopper 20 個 avg cell（Q40）；獨立 A100＋CX6 4 peak／8 avg（Q41）；A100X 5 peak／10 avg（Q42）；AX800 8 peak／16 avg（Q43）。L1 CPU 核：Grace 上 1 核給 PTP＋10 顆隔離核（Q44）；x86 上 1＋6 顆隔離實體核＋一部分共用核（Q45、Q46） | 「peak」與「average」是兩種固定流量樣式（PRB 270 對 132），average cell 數約為 peak 的 2 倍；量測在穩態流量下（Q48） | 本批最硬的容量依據：按 GPU 型號給每卡 cell 數與 L1 所需隔離核數；A100（與 A40 同屬 Ampere 世代，但不是同一張卡）4 peak／8 avg | 只給「能撐幾個 cell」，沒有利用率、顯存；只含 L1（Q47）；不含 cell 重配等暫態（Q48）；用 TestMAC＋RU 模擬器，非實網流量 | ✓全 |
| 同上 24-2.1、25-3、26-1 "Multicell Capacity" | 〔技術文件〕24-2.1（Last updated on Mar 25, 2025）；25-3（Apr 03, 2026）；26-1（Sep 16, 2026） | Grace Hopper；4T4R 同上；64T64R：273 PRB、16DL/8UL 層、BFP9／ModComp | Grace Hopper 20 peak／20 avg 4T4R cell（Q52、Q53，L2 處理預算 500 µs，Q57）；64T64R 6 個 peak cell（Q54）；L1 CPU 核：4T4R 10、64T64R 16，全部要隔離、不含 PTP（Q55、Q56） | 同上（穩態） | 4T4R 與 64T64R 的每 GPU cell 數與 L1 核數 | 24-2.1 起頁面只剩 Grace Hopper | ✓全（26-1）；◐部（24-2.1 與 24-1 逐行 diff；25-3 只核對容量與核數行） |
| Aerial 26-2 "Latest Release"／"Previous Releases"　https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/ | 〔技術文件〕26-2；Last updated on Sep 16, 2026 | MGX ARC Pro（Grace 72 核＋RTX PRO 4500 Blackwell）；DGX Spark；GH200 | 26-2：MGX ARC Pro 11 個 peak 4T4R cell（Q66）、DGX Spark 4 個（Q67），每 cell 1.46 Gbps DL／210 Mbps UL（Q68）；26-1：GH200 20 peak cell 以 K8s 編排（Q58）；25-2：cuMAC-CP 獨立測試 8→12 cell（Q59）；25-1：cuMAC 40×100 MHz avg cell（Q60）、64T64R 1 peak／3 avg（Q61）、開 MIG 時驗證 8 個 peak cell（Q62）；24-2：20 peak-loaded 4T4R（Q63），另以更嚴的流量模型驗證（Q64），OTA 8 UE 超過 8 小時（Q65） | 無 | 各版本、各平台的 cell 容量演進；開 MIG 與 AI 共存時 cell 數明顯低於整卡（8、11 對 20） | 條列式 release note，沒有測法細節 | ✓全 |
| Aerial 26-2 "Limitations" | 〔技術文件〕26-2；Sep 16, 2026 | GH200，MIG 4g.48gb 跑 cuBB、3g.48gb 跑 LLM | 該切法下 peak cell 測試驗證到 11 個 cell（Q69）；cell 重配約 40 ms（Q70） | — | RAN 與 LLM 以 MIG 共存時的實測上限（11 cell 對整卡 20） | 一句話，無 LLM 負載描述 | ✓全 |
| Aerial 26-2 "Overview"、"Installation Guide"（BOM）、"Software Manifest" | 〔技術文件〕26-2；Sep 16, 2026 | Supermicro GH MGX：72 核 Grace、H100、480 GB、96 GB HBM3（Q79、Q80）；MGX ARC Pro：RTX PRO 4500（Q81） | GPU 內嵌處理 L1 與 L2 的運算密集部分、CPU 做編排與主機側控制（Q72）；MIG 用於隔離與利用率最佳化，但跑 RAN＋dApp 不一定要 MIG（Q71）；A100、A100X、AX800 等已 EOL（Q82） | — | 目前官方支援的 gNB 硬體清單；A100 系列已不再支援 | BOM 只列型號，無每元件佔用 | ✓全 |
| Aerial 26-2 "E2E gNodeB on MIG"、"Installing Tools on Grace Hopper MGX System" | 〔技術文件〕26-2；Sep 16, 2026 | GH200 480GB；MIG 4g.48gb（64 SM、47616 MiB）＋3g.48gb | L1 在 MIG 實例內仍啟動 MPS（Q76），各通道以 mps_sm_* 設 SM 上限、不得超過該 MIG 的 SM 數（Q73），例 PUSCH 60、PDSCH 62（Q74、Q75）；核心參數把 4–64 號核隔離（Q77）；hugepage 512M×48（Q78） | — | 回答「MPS 是否需要」：官方流程是 L1 內部各通道各一個 MPS context；主機 72 核中 61 核被隔離給即時工作 | isolcpus 範圍是整機設定，不等於 L1 實際用核數（L1 用核見 Multicell Capacity） | ✓全（MIG 頁）；◐部（GH 安裝頁只讀核心參數段） |
| Aerial 26-2 "RANPerf Testbench" | 〔技術文件〕26-2；Sep 16, 2026 | 範例：TDD DDDSUUDDDD、30 kHz、100 MHz（273 PRB）、4T4R、24 cells；SM 調校範例用 82 SM 的 GB203 | 量測項：cell 容量、延遲、GPU 功耗、GPU 記憶體、溫度（Q83）；cell 容量定義＝所有通道 100% 準時的最大 cell 數（Q85）；通道間以 MPS 或 Green Context 軟性切 SM（Q84），MPS 為預設（Q91），MPS 上限式切分以提高整體利用率（Q90）；SM 起始建議 PUSCH 約 80%、PDSCH 約 60%（Q87）；LDPC 固定 10 次迭代（Q93）；延遲預算只用於判定通過與否（Q89）；功耗模式下 GPU 持續滿載並以 nvidia-smi 取樣（Q88、Q92） | 無（峰值流量樣式反覆重播） | 官方提供了「只跑基頻運算核心、不接 RU」的基準工具與量法，可作為「只跑 L1 核心代表 RAN 佔用」的方法依據；也給了各通道延遲預算表 | 文件明說附錄的量測結果不可當該平台的 KPI（Q86）；頁內沒有公布任何平台的 GPU 記憶體或功耗數值 | ◐部（摘要、流程、MPS／Green Context、容量掃描、附錄 B 延遲預算、附錄 C、附錄 D 逐行讀；其餘表格只讀長句） |
| ARC-OTA（現名 Aerial Testbed）文件 "Part 1. Procure the Hardware"　https://docs.nvidia.com/aerial/aerial-ran-colab-ota/current/text/installation_guide/procure_the_hardware.html | 〔技術文件〕Last updated on Sep 14, 2026 | gNB 二選一：Supermicro GH（72 核 Grace、GH200、480 GB、BF3×2）或 DGX Spark（20 核、GB10、128 GB）；O-RU WNC 1220 4T4R；UE Galaxy S22／S23 | BOM（Q105–Q108） | — | 研究用 OTA 測試床的最小硬體 | 「Configure」「Manual install」兩頁以關鍵字掃描未見 isolcpus／核配置／MPS 說明 | ◐部（BOM 表；其餘兩頁僅關鍵字掃描） |
| Aerial Omniverse Digital Twin 安裝頁　1.4.1：https://docs.nvidia.com/aerial/aerial-dt/archive/1.4.1/text/installation.html；v1.5.1：https://docs.nvidia.com/aerial/aodt/installation.md | 〔技術文件〕1.4.1（Last updated on Jun 12, 2026）；v1.5.1（頁首註明 default） | 1.4.1：前端 1 GPU 12GB+、後端 1 GPU 48GB+；v1.5.1：worker 需 GPU（RTX 6000 Blackwell／GB10／RTX 6000 Ada／L40／L40S） | 前後端依序用可單 GPU、同時用需 2 GPU（Q109、Q110）；v1.5.1 worker 需 GPU（Q111、Q112） | — | 若用 AODT 產生通道或場景，後端需一張 48 GB 級 GPU | 這是模擬器需求，不是基頻佔用；48GB+ 的列在表格中，未另引句 | ◐部（System Requirements 段）；✓全（v1.5.1 安裝頁） |
| Xie 等 "Building Massive MIMO Baseband Processing on a Single-Node Supercomputer"（MegaStation） | 〔論文〕檔上印：NSDI '25 論文集，April 28–30, 2025（Q119） | Dell R740（2×32 核 Xeon Gold 6248、192 GB）＋GigaIO FabreX 可組合 GPU 池，V100 與 A100（Q120）；Agora 流量產生器模擬 RU、Rayleigh 通道、2048 子載波（Q121）；MIMO 64×32 到 256×128；1 ms 訊框 | P9999 訊框處理延遲上行 1.2–3.6 ms、下行 1.2–3.5 ms（Q122）；一半 SM 被佔時效能最多掉 7.3%（Q124），GPU 可用 SM 低於 20% 時明顯下降（Q123）；128×64 下 6 張 GPU 支援 8 個 RU（Q126）；64×16 時 CPU 版用 60 核、GPU 版用 1 張 V100（Q128） | 以每 10 ms 取樣吞吐、每 300 ms 把 GPU 數 5→2→5 切換（Q129）；背景工作數 10–100 的干擾實驗 | 經審查的獨立量測：基頻與其他 GPU 工作共用 SM 時的效能敏感度（可容忍到約一半 SM 被佔、低於 20% 可用 SM 時崩落）；GPU 內部 FCFS 排程對細粒度工作不利（Q125） | 沒有報告 GPU 利用率百分比或顯存；作者說 GPU 不對外暴露即時資源用量（Q127），其「佔用」是用 SM 數的邏輯記帳；RU 為模擬、Agora 管線非 3GPP 完整 PHY、無真實流量 | ✓全（正文與附錄 A.1–A.4；參考文獻只掃過） |
| Villa 等 "X5G: An Open, Programmable, Multi-vendor, End-to-end, Private 5G O-RAN Testbed with NVIDIA ARC and OpenAirInterface" | 〔論文〕檔上印：已被 IEEE Transactions on Mobile Computing 接受（Q130）；arXiv:2406.15935v5，12 Sep 2025 | (i) 8 台 Gigabyte E251-U70（24 核 Xeon Gold 6240R、96 GB、A100）（Q138）；(ii) Grace Hopper（72 核 Grace＋H100、480 GB）（Q139）；3.75 GHz、100 MHz（Q140）；GPU 利用率實驗：GH、單 cell、4×4、DDDDDDSUUU、1 支 S23（Q137） | GPU 利用率：無 UE 約 10%、閒置與上行 35–40%、下行 50 Mbps 時約 50%（Q131）；功耗 129–132 W（Q132）；負載為 1 分鐘 50 Mbps 下行／10 Mbps 上行 UDP（Q135、Q136） | 有時間序列：一小時視窗的利用率與功耗曲線（Q134，圖 19），UE 每 10 分鐘在三種動作間切換 | 本批唯一「真實 OTA、隨流量變化的 GPU 利用率」獨立量測：單 cell、遠低於峰值流量就佔 GH200 的 35–50% | 單 cell、單 UE、流量遠低於峰值；作者明說多 cell 不線性、20 cells 是引用他處而非自測（Q133）；全文無顯存、無 CPU 利用率、無每 slot 時間；未說明利用率取樣工具與週期 | ✓全（由子代理逐段讀完全文並抽句，我核對了引句與比對結果） |
| Ling & Cautereels "Fast LDPC GPU Decoder for Cloud RAN" | 〔論文〕本次讀的是 arXiv 2009.05534 的 PDF，檔上未印刊登處 | GTX1660（TU116，24 SM，1995 MHz）（Q115）；5G NR LDPC BG1／BG2；與 FPGA 比較 | 表 1（每次迭代最大延遲）出現 35、40、27、30 µs 等值，表 2 出現整數版 1.8 Gcbps／晶片；但轉文字後欄列錯位，哪個值對應哪個碼率／版本需回 PDF 版面確認，本檔不逐格引用；10 次迭代達 500 µs 目標（Q114）；整數版用滿全部 SM、浮點版只能用一半（Q117）；基礎功耗約 40 W，以 nvidia-smi 量（Q116）；LDPC 約佔上行處理週期的一半（Q118，為引言敘述） | 無 | LDPC 解碼在小型 GPU 上的每碼字時間與「SM 用滿」的量級 | 消費級顯卡、單一核心函式、非整條 L1；表 1／表 2 在 pdftotext 後欄位錯位，表內數字未列入 quotes.json | ✓全 |
| Kelkar & Dick "Aerial: a GPU hyper-converged platform for 5G"（SIGCOMM'21 Poster and Demo） | 〔論文〕 | — | — | — | — | 未取得全文 | ✗取不到 |
| Tarver 等 "GPU-Based, LDPC Decoding for 5G and Beyond"（IEEE OJCAS） | 〔論文〕 | — | — | — | — | 未取得全文 | ✗取不到 |


# 第二塊　CPU 上的基頻與 vRAN 資源變動（子組 B2）


欄位：來源｜發表狀態（照檔上所印）｜硬體與組態｜量到的佔用數字與條件｜隨時間／流量如何變｜能證明什麼｜限制（不能證明什麼）｜核對

#### 1.1 商用級堆疊（Intel FlexRAN）上的系統論文

| 來源 | 發表狀態 | 硬體與組態 | 量到的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| **Concordia**（Foukas、Radunovic；Microsoft）concordia.read.txt | 檔印「ACM SIGCOMM 2021 Conference (SIGCOMM ’21), August 23–27, 2021」、© 2021 ACM、DOI 10.1145/3452296.3472894、17 頁；附錄註明未經同儕審查 | Intel FlexRAN v20.02；"we deploy our vRAN on the first NUMA node of a 48-core server (Intel Xeon Platinum 8168 @ 2.7GHz) running Ubuntu Linux 18.04, with hyper-threading disabled"；評估組態（Table 1）：100 MHz×2 cell（平均 DL 750 Mbps／UL 80 Mbps，期限 1.5 ms）、20 MHz×7 cell（平均 DL 270／UL 120 Mbps，期限 2 ms）；另固定專用 1 核（計時＋排程器）、3 核（MAC）、1 核（OS）。流量為模擬 trace | (a) §2.2 Fig. 4a：先求「處理尖峰流量所需的最少核數」再量其平均利用率——"As shown in Fig 4a, the average utilization of the required cores for any of the scenarios under study is at most 42%"；圖內表格讀值（依文字檔順序對應，屬推定）：UL only 3 cell＝4 核／42%、TDD 1 cell＝5 核／38%、TDD 2 cell＝12 核／33%。(b) Table 2（§6.1）最少核數：100 MHz×2 cell（尖峰 DL 1.5 Gbps）12 核、20 MHz×7 cell（尖峰 DL 380 Mbps）8 核（依順序對應，屬推定）。(c) §7 Table 3（100 MHz TDD、1.6 Gbps DL／150 Mbps UL 每 cell、FPGA 卸載 LDPC、Xeon W-2295）：1／2／3 cell 最少 1／3／4 核，平均利用率 58.2／46.6／58.7%；"utilization still remains below 60% in all cases. This underutilization of the cores even at peak capacity happens for two main reasons"。(d) 各工作佔比：LDPC 解碼 "can consume more than 60% of the total uplink processing time and more than 50% of the total processing time (both uplink and downlink)" | 真實 LTE cell 的 TTI 級 trace（Cambridge 車站周邊 3 個相鄰 LTE cell、尖峰時段 1 小時上行、Falcon sniffer）："We see that the changes in the traffic size happen at a millisecond time scale. Moreover, a single cell is completely idle 75% of the TTI slots. If a vRAN pool aggregates 3 cells, it is only idle 20% of the TTI slots"；"RAN pool with 3 cells and show that the median traffic volume per slot is 0.2KB. The 99th percentile traffic volume per slot is 2.5 KB, which is more than 10× larger than the median"。回收比例隨負載：§6.1 "Concordia can reclaim more than 70% of the CPU cores for low cell traffic loads both for 20MHz and 100MHz cell configurations. The percentage drops to 0% and 38% correspondingly for cells operating at the max allowed average load" | 本塊最直接的一手量測：商用參考堆疊上，即使只給「尖峰所需最少核數」，平均利用率仍 ≤42%（有 FPGA 時 <60%）；原因有二——流量在毫秒尺度突發、TDD 上下行運算量懸殊；現行作法是專用核／專用伺服器（"a standard practice is to isolate the RAN from other workloads as much as possible by dedicating cores (c.f. [21, 74]) and effectively waste idle CPU cycles"；"though most of today’s deployments run on completely isolated servers"） | (1) 5G 評估用的不是實網 5G 流量："we do not have access to realistic traffic patterns from real 5G cells and therefore we rely on emulated traces"（以 LTE trace 的起伏樣式放大 10 倍以上）；(2) 75%／20%／10× 是 LTE、3 個 cell、1 小時；(3) Fig. 4a、Table 2 的逐格對應是從抽出的文字順序推定；(4) 天線數檔上未寫；(5) 利用率是「vRAN pool worker 核」的，不含另外專用的 MAC／計時／OS 核 | ✓全（主讀，含附錄與參考文獻） |
| **RENC**（Kalia 等；Microsoft／MIT／Edinburgh／UIUC）renc.read.txt | 檔印「Proceedings of the 22nd USENIX Symposium on Networked Systems Design and Implementation. April 28–30, 2025 • Philadelphia, PA, USA」 | HPE DL110 Gen10 "telco" 伺服器，"Xeon 6338N CPU (32c), 8 ×32 GB DDR4 DIMMs"、ACC100；Realtime Linux v6.1；Intel FlexRAN PHY＋CapGemini DU/CU＋商用 5G core；FoxConn 4×4 RU、3.5 GHz、100 MHz、30 kHz SCS、TDD DDDSU；Lab #1 兩 cell 九個 Raspberry Pi UE（FlexRAN 22.11）、Lab #2 一 cell（FlexRAN 22.03） | 核數："Our DU uses 13 realtime CPU cores for the two-cell configuration, and 11 for the one-cell configuration"（"We did not design these configurations for RENC, but rather used the default stable configurations created over months with the vendors’ help"）；PHY 訊號處理執行緒佔 11 核中的 4 核（附錄 A）。閒置時功耗（兩 cell、UE 已附著但無流量，Fig. 8）："enabling C1 states reduces CPU power from 131 W to 119 W, and server power from 242 W to 225 W"；RENC 再降到 66 W／160 W。Table 5（一 cell、全核 1000 MHz）：不分時段量測的 slack 為 F1 worker 0%、RLC worker 0%、MAC-to-PHY 0%、MAC scheduler 8%、PHY BBU pool 20%；低負載區間內 slack 為 64–79%（PHY BBU pool 28%） | "The computation needed per TTI is highly variable, and can change from near-zero to maximum in consecutive TTIs"；"The central challenge for CPU energy saving in vRANs is the high variability in CPU load at sub-ms timescales. A sequence of TTIs that need few CPU cycles may be followed by a TTI with the maximum load"。兩個商用 LTE cell 的 TTI 級 trace（Falcon；cell #1 21:30–21:47、cell #2 22:11–00:11）："In cell #1, over 50% of the 50 ms intervals have less than 1% of the peak traffic; such periods reach 60–80% in cell #2"。控制面也會造成尖峰："the DU’s control plane processing (e.g., UE attachments) can also be a source of sudden bursts of compute load"（附著尖峰在 RACH 後 21 ms、釋放後 435 ms） | (1) 商用級 100 MHz 4×4 DU 的即時核數（1 cell 11 核、2 cell 13 核，Ice Lake 32 核機）；(2) 現行作法是不分流量一律滿頻（"today’s vRAN deployments disable these optimizations and instead maintain the CPU at a consistently high frequency regardless of the traffic"；"Today’s vRAN servers also run at a CPU capacity sufficient to handle the maximum traffic at all times, frequently wasting energy"）；(3) 閒置時仍有固定佔用（"a vRAN being a realtime system creates a non-negligible amount of CPU activity even when idle. Our vRAN’s realtime threads run every TTI"）；(4) 粗粒度工具會低估：top 顯示 <9%／<27% 的執行緒，TTI 期限利用率實為 100%／92%（§9.2）；(5) PHY 為 busy-polling，OS 看到的利用率不反映真實工作量 | (1) 量的是功耗與 deadline slack，不是 CPU 利用率時間序列或「幾核閒置」；(2) "The small size of our testbeds is a limitation of our work"（至多 9 個 UE、500 Mbps DL／30 Mbps UL）；(3) 流量 trace 是 LTE、兩個 cell、夜間各 17 分鐘與 2 小時；作者並指出 "Although large-scale traces of cell site traffic at sub-second granularity are not publicly available today, several studies provide evidence for this"；(4) 「現行部署不調頻」一句引 FlexRAN README 與廠商私下溝通 | ✓全（主讀，含附錄與參考文獻） |
| **CloudRIC**（Lo Schiavo 等；IMDEA／NEC／UC3M／i2CAT）cloudric.read.txt | 檔印 "ACM MobiCom ’24, September 30-October 4, 2024, Washington D.C., USA"；並印 "This is the author’s version of the work. It is posted here for your personal" | Intel Xeon Gold 6240R（FlexRAN LDPC 函式庫）＋NVIDIA V100 GPU；只量 FEC（LDPC 解碼）；100 MHz DU；RU／UE 為模擬，以馬德里（2021-04）、法蘭克福（2022-12）、波士頓（2023-05）實網 cell 的排程 trace 驅動 | "Moreover, Fig. 6 indicates that the median and 99th percentile of active UEs in one TTI is only 1 and 6, respectively."；UE buffer 中位數 2 Kb、P99 78 Kb；專屬加速器利用率 "For “x1”-generated workloads, the HA utilization is below 12% even with 10 concurrently active UEs." | "For instance, Fig. 7 shows a 10-second cell traffic snapshot that reveals wide fluctuations within milliseconds."；"but the traditional RAN centralization approaches only exploit long-term traffic variations, such as day-night ones [9, 46], which is insufficient for cost-efficient RAN virtualization." | 以三國實網 4G／5G cell trace 佐證「TTI 尺度負載低且突發」；每 DU 專屬加速器在實網負載下大幅閒置（"Dedicating HAs to individual DUs results in dramatic under-utilization of expensive resources with real-world workloads, which supports our strategy of HA pooling"） | 只量 LDPC 解碼，不是整個 DU；<12% 是 GPU 加速器不是 CPU；"Industry-std" 基線是模擬；x4–x128 為放大推估；Fig. 7 無峰均比數字 | ✓全（分讀） |
| **Atlas**（Xing 等）atlas.read.txt | 檔印 "ACM MobiCom '23, October 2–6, 2023, Madrid, Spain" | 3 台 HPE Telco DL110（Xeon 6338N）、ACC100、FoxConn RU 100 MHz 4×4；FlexRAN v22.03＋CapGemini | 本文未量測 DU 的 CPU 佔用。唯一 CPU 類數字："Our eBPF hooks in the PHY, MAC, and RRC layer add at most 2 µs per TTI." | 本文未量測 CPU 佔用隨流量變動 | 部署形態：DU 專用伺服器、N 台主 DU＋1 台專用熱備援（"For reactive failovers, we keep a backup DU always running as a hot standby."） | 無核數、無利用率；「一台 DU 伺服器約十個 cell」為無引註的背景敘述 | ✓全（分讀） |
| **Slingshot**（Lazarev 等）slingshot.read.txt | 檔印 "ACM SIGCOMM '23, September 10–14, 2023, New York, NY, USA" | 3 台 HPE Telco DL110（Xeon 6338N）、ACC100；FlexRAN v20.11／21.03／21.11；4 天線 RU、100 MHz、500 µs TTI | 備援 PHY："Also, naïvely maintaining the compute-intensive secondary PHY by duplicating the primary PHY's processing results in a 100% compute overhead for resilience."；改用 null FAPI 後 "FlexRAN reports no significant increase in its CPU or FEC accelerator usage."（未量化）；軟體 middlebox 約需 PHY 總核數 10% | 本文未量測 CPU 佔用隨流量變動 | PHY 是 vRAN 中 CPU 成本最高的層；現行為靜態配置（"Figure 1 shows a typical vRAN deployment that statically provisions vRAN servers to handle specific radios."）；無 UE 排程時 PHY 幾乎無運算量（定性） | 無 PHY 利用率、核數、每 slot 時間；「不顯著」未量化 | ✓全（分讀） |

#### 1.2 研究用軟體基頻（massive MIMO／mmWave 原型）

| 來源 | 發表狀態 | 硬體與組態 | 量到的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| **Agora**（Ding 等）agora.read.txt | 檔印 "In The 16th International Conference on emerging Networking EXperiments and Technologies (CoNEXT ’20), December 1–4, 2020, Barcelona, Spain." | 4× Xeon Gold 6130（各 16 核 2.1 GHz）；64×16 MU-MIMO、20 MHz、64-QAM、LDPC 1/3、1 ms frame；純 CPU；模擬 RRU | "Figure 6 shows that Agora keeps up with the IQ sample rate for 64 × 16 MIMO with 26 worker cores for the uplink, and 21 worker cores for the downlink."；另 2 核做 I/O；Table 3：26 ms 核時預算中有效運算 16.63 ms、LDPC 解碼 9.67 ms | 沒有量測；"Our experiments consider a constant peak load, i.e., all users are always active and all symbols in a frame are in use to carry either pilot or data." | 滿載下 massive MIMO 上行 PHY 的核數量級；LDPC 解碼為最大宗；worker 為 busy polling（OS 看到的利用率恆滿） | 只有固定尖峰負載；僅 PHY、無 MAC；研究原型 | ✓全（分讀） |
| **Hydra**（Gong、Kalia、Yu；Agora 的分散式後續，具「依負載增減核數」）par10436968.read.txt | 檔上未印刊登處（NSF PAR 典藏版）；僅致謝有 "We thank the NSDI reviewers for their helpful feedback." | 3 台 2× Xeon Silver 4216（每顆 16 核）；150×32、20 MHz、1 ms slot；模擬 RU | "For 150×32 MIMO, Hydra uses 71 cores for uplink processing, or 83 cores for downlink processing." | 四階段人工負載："Hydra first utilizes full CPU resource for the first stage, and reduces the CPU usage to 54% in the second stage."；"Hydra then dynamically changes the CPU usage to 80% and 70% in the third and the fourth stage."；動機句 "For example, recent measurements show that a 4G cell is fully idle in 75% of the slots [20]."（轉引 Concordia） | 執行緒數按最大負載配置（"For each MIMO dimension, we use the fewest number of threads for each thread type (currently determined manually) required to handle the maximum workload."）；若不伸縮即固定配滿；使用者減半、子載波剩 1/4 時 CPU 仍需 54%（非正比） | 無 MAC，每 slot 組態讀自設定檔；8–10 秒階梯非 slot 級突發；75% 為轉引 | ✓全（分讀） |
| **Savannah**（Qi 等；Duke／Microsoft；建在 Agora 程式碼上，mmWave FR2＋eASIC）savannah.read.txt | 檔印 "ACM MobiCom ’24, November 18–22, 2024, Washington D.C., DC, USA" | Dell R750、56 核 Xeon Gold 6348、ACC100；FR2、SCS 120 kHz、100–400 MHz、SISO～4×4；模擬 RU | "Specifically, Savannah-mc requires at least 4, 5, and 21 cores to meet the 3-slot processing deadline for SISO, 2×2 MIMO, and 4×4 MIMO with 100 MHz bandwidth, under full traffic load."；有 ACC100 時 2×2 100 MHz 只需 1 核 | 負載＝調上行 symbol 數（合成）；加速器閒置："For example, a 2×2 100 MHz link with MCS10 and full uplink traffic load requires a decoding throughput of 0.38 Gbps, which is only 5% of the peak decoding throughput of 8 Gbps [9]." | PHY 核數隨 MIMO 維度陡增；單 cell 滿載只用到 FEC 加速器峰值的約 5% | 5% 是需求量除以廠商規格，不是量到的利用率；僅 PHY；多 cell 共享為理論推估 | ✓全（分讀） |

說明（任務所指「Savannah（Agora 後續，省能／核數彈性的 vRAN）」的出處釐清）：名為 Savannah 的論文是 Qi、Tung、Kalia、Chen 的 "Savannah: Efficient mmWave Baseband Processing with Minimal and Heterogeneous Resources"（檔印 ACM MobiCom ’24），主題是 mmWave 與異質加速器，不是核數彈性；Agora 後續中「依負載動態增減 CPU 核數以省能」的是 Hydra（Gong、Kalia、Yu）；「vRAN 伺服器省能」的是 RENC（NSDI 2025）。三份都已讀並分列。

#### 1.3 srsRAN／OAI 上的 CPU 量測與資源編排（學術）

| 來源 | 發表狀態 | 硬體與組態 | 量到的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| **vrAIn 會議版**（Ayala-Romero 等）vrain_mobicom19.read.txt | 檔印 "This is a postprint version of the following published document:"；"In The 25th Annual International Conference on Mobile Computing and Networking (MobiCom '19), October 21-25, 2019, Los Cabos, Mexico. New York: ACM, 2019. Pp. 16." | srsLTE、USRP B210、i7-5600U／i7-8650U；"we configure the vRAPs with SISO and 10 MHz bandwidth"；單 UE 模擬聚合負載；1–2 個 vRAP | "each of our vRAP prototypes requires one full CPU core at most"；靜態 CPU 政策 "only match vrAIn's performance when the full pool of computing resources are allocated (with >20% more CPU usage over our approach)" | "the system behavior shown in Fig. 2 substantially varies with the context (SNR, load) and the platform pooling computing resources" | 所需 CPU 份額隨 MCS、SNR、負載、平台非線性變化；最常被引用的問題陳述句出處："computing resources are inefficiently pooled since most implementations over-dimension computational capacity to cope with peak demands in real-time workloads" | 該句句尾引 [1, 26]，是引用性陳述非本文量測；LTE SISO 10 MHz；合成情境；§5.1–5.3 前半抽字斷裂，只引兩句 | ✓全（分讀） |
| **vrAIn 期刊版** vrain_tmc.read.txt | 檔印 "IEEE Transactions on Mobile Computing, 21(7), July 2022, Pp. 2652-2670"（postprint） | 同上；新增離線訓練與 197 個 vRAP 的模擬 | 模擬：尖峰配置下 "vrAIn achieves between 10% and 20% of OPEX savings" | 評估情境為人工極端序列（"Note that these sequences are constructed to reflect extreme scenarios with high variability."） | 同會議版；另給「跟隨流量 vs 尖峰配置」的模擬差距 | §7 為模擬＋DNN 近似；流量為合成 | ◐部（全 19 頁讀過，但 p.12–14 即 §5.2 末、§6、§7.1 開頭抽字為亂序，僅轉述、未引逐字句） |
| **Bayesian online learning…**（Ayala-Romero 等）bayes_infocom21.read.txt | 檔印 postprint；"IEEE International Conference on Computer Communications IEEE INFOCOM 2021 IEEE Conference on Computer Communications, Vancouver, BC, Canada." | srseNB、USRP B210、"two small factor general-purpose PCs (Intel NUCs with CPU i7-8559U@2.70GHz)"、10 MHz、單 UE | "decoding time per subframe increases, e.g., by 52% between 20 and 15 dBs for MCS 23"（UL 滿緩衝，Fig. 2a） | "characterizing the vBS power consumption is intricate as it depends on traffic, SNR, MCS and airtime" | 每 subframe 解碼時間隨 SNR、MCS 非線性變化；UL 比 DL 重且更不穩定 | 主指標是功耗；無 CPU 利用率或核數；無 over-provisioning 論述；LTE 10 MHz | ✓全（分讀） |
| **Nuberu**（Garcia-Aviles 等）nuberu.read.txt | 檔印 "In The 27th Annual International Conference on Mobile Computing and Networking (ACM MobiCom '21), October 25-29, 2021, New Orleans, LA, USA." | srsRAN；"we use an off-the-shelf Intel(R) Xeon(R) CPU D-1528 server with six x86 cores @ 1.90GHz, and Linux containers to host vDU instances"；10 MHz；無加速 | "First, processing PDSCH and (especially) PUSCH are the two tasks that consume CPU time the most"；共享時 "UL performance collapses when it competes with more than 1 vDU, and DL throughput only reaches 27% with 2 competing vDUs and < 5% with a higher amount of competitors" | "the time required to process PDSCH and PUSCH highly depends on the context; that is, on the SNR—and so on the mobility patterns of the users, and on the load—and hence on the users behavior"；"which can induce very quick fluctuations in the demand for computing resources" | 處理時間隨負載與 SNR 變動；運算暫時不足會失步而非平滑降級；業界以專用加速與過度配置應對（作者論述＋引廠商白皮書） | 無利用率或閒置比例；Fig. 9 數值只在圖上；LTE 式 1 ms TTI | ✓全（分讀） |
| **AIRIC**（Salvat Lozano 等）airic.read.txt | 檔印 "As accepted in the IEEE Journal on Selected Areas in Communications 2023"；"arXiv:2311.04649v1 [cs.NI] 8 Nov 2023" | srsRAN（LTE Rel.10）vBS 1–5 個、10 MHz、"The server provides an Intel i7-7700K CPU, with 4 physical cores and 8 virtual cores." | 多 vBS 共享時 CPU 用量超過線性外推；"cache memory is the bottleneck in our vRAN system and, ultimately, the root cause of the anomalous CPU behavior shown in Fig. 1"；5 日合成流量下 "with no throughput loss and around 17% overall computing resource savings" | "the amount of CPU resources required by a single vBS instance depends on the network traffic demand on both DL and UL directions, the signal-to-noise ratio (SNR) of each wireless link and the associated Modulation Coding Scheme (MCS) used for communication, in a non-trivial manner" | 共享開銷（noisy neighbour）的一手量測；過度配置造成多餘開核的作者論述 | 是共享開銷不是閒置比例；流量樣式合成；LTE、桌機 CPU | ✓全（分讀） |
| **O-RAN Experimentation Platform: Design and Datasets**（Salvat 等）salvat_commag.read.txt | 檔上未印任何刊登處（作者頁 PDF；刊登處無法由檔內文字證實） | srsRAN、USRP B210、i7-7700K、最多 5 vBS＋5 UE | 內文無 CPU 數值；公開資料集（IEEE DataPort）："The resulting per-core CPU utilization is the average of the samples collected every 200 ms." | "the computing resources needed by a virtualized BS (vBS) vary with the context, including network load, the modulation and coding scheme (MCS) used, channel quality, etc." | 有一份可重播的公開資料集（每核利用率、20 s 平均） | 文內無數字；LTE；非逐 TTI | ✓全（分讀） |
| **Characterizing the Computational and Memory Requirements of Virtual RANs**（Pramanik 等）srsran_char.read.txt | 檔上僅印 "arXiv:2201.00673v1 [cs.NI] 3 Jan 2022" | srsRAN LTE、10 MHz（50 RB）、i7-7700HQ、1–4 UE、USRP B210 | "for MCS= 27, a single user consumes around 51% of a single CPU of the edge node"；"the average CPU consumption with four UEs is 62% of a single CPU, i.e., about 30% more than with one UE" | 200 秒平均，無時間序列；CPU 對 MCS、RB、UE 數皆近線性 | 軟體 eNB 的 CPU 對 MCS／RB／UE 數的關係與高截距（零負載外插仍約 37–45% 的一個核，轉述） | LTE 10 MHz、最多 4 UE；過度配置句為引用他人 | ✓全（分讀） |
| **Tran、Younis、Pompili**（OAI 處理時間／CPU 量測）tran1706.read.txt | 檔印 "arXiv:1706.06251v1 [cs.NI] 20 Jun 2017"；頁首 "IN PROCEEDINGS OF THE IEEE INTERNATIONAL CONFERENCE ON AUTONOMIC COMPUTING (ICAC), JULY 2017" | OAI LTE、VMware VM 4 vCPU、5／10／20 MHz、單 UE | "By setting the CPU frequency of the OAI eNB to 3.5 GHz, we have seen that the highest CPU consumption occurred at MCS 27, corresponding to 72%, 80%, and 88% when PRBs are 25, 50, and 100, respectively." | "It is shown that the processing time and CPU utilization of the BBU increase with the Modulation and Coding Scheme (MCS) index and with the number of allocated Physical Resource Blocks (PRBs)." | CPU 與每 subframe 處理時間隨 PRB、MCS 上升（早期經典量測） | 2017、LTE、VM 內；CPU% 基準未定義；硬體描述前後不一致；Fig. 9 吞吐為計算值 | ✓全（分讀） |
| **Wang、Hu**（OAI 5G NR 效能分析短文）par10252985.read.txt | 檔印 "2020 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)" | OAI 5G NR、Xeon w-2194、USRP X310、1 gNB＋1 UE；頻寬／MCS 未寫 | "The gNB's CPU utilization is around 160%" | "we observe that for OpenAirInterface5g-nr gNB, the CPU utilization does not make a large difference during the two stages" | 反向證據：早期 OAI NR gNB 閒置時仍佔約 1.6 核，與流量幾乎無關（I/O 執行緒忙等） | 三頁短文；條件不詳；只有兩點 | ✓全（分讀） |
| **An intensive vRAN deployment with OpenAirInterface**（Beurdouche、Knopp）oai_intensive.read.txt | 檔上僅印 "arXiv:2605.22638v1 [cs.NI] 21 May 2026" | OAI（2026.w06）、100 MHz 4T4R、n77、TDD DDDSU；EPYC 9575F／EPYC 8534P＋T2 加速卡／Xeon Gold 6433N；1–7 個 gNB 實例 | "For the interest of optimizing the processor resource usage by our deployment, we reduced the number of required processors to 8 on the three target systems."（官方素材為 13 核）；"The maximum of the DL High-PHY processing time increased from 1175µs for 1 instance to 1921µs for 7 instances (+63%) while the median increased from 545µs to 612µs (+12%)." | 負載固定滿載；規格推算 "Depending on the employed modulation and coding and on the number of UEs scheduled on one slot, the number of CBs — or code segments — processed in one slot can vary from 1 to 132 for a 100MHz 4T4R RAN." | 2026 年開源堆疊每個 100 MHz 4T4R DU 需 8 個專用隔離核、頻率拉滿、關 idle——「為最壞情況靜態預留」的具體組態；作者自承違背共享原則 | 無 CPU% 與流量掃描；處理時間分布只取一秒；預印本 | ✓全（分讀） |
| **ALARM**（Srour 等）alarm.read.txt | 檔上僅印 "arXiv:2609.24765v1 [cs.NI] 21 Sep 2026" | srsRAN 5G、Odroid H4／Raspberry Pi 5、USRP B210、20 MHz、單 UE、固定 MCS 27 | "physical layer threads collectively consume approximately 82% of total CPU resources, while upper layer processing accounts for only 18%" | 10–50 Mbps 五個靜態點；"At 40 Mbps without adaptation, the system crosses into capacity shortage." | PHY 佔 gNB CPU 約 82%；平均利用率不是可靠飽和指標（"moderate CPU utilization (60%) can still cause TTI violations if workload parallelization is insufficient"） | 單板電腦、20 MHz、單 UE；29–33% 是功耗；預印本 | ✓全（分讀） |
| **JARS**（Malde 等；IIT Hyderabad）jars.read.txt | 檔印 "2023 IEEE/IFIP Network Operations and Management Symposium (NOMS 2023)" | srsLTE、"Intel Xeon CPU E5-2630 @ 2.30 GHz"（20 核）、SISO、單 UE | "It shows that the required number of CPU cores increases with the number of PRBs, however, up to 25 PRBs, a single core is sufficient to achieve the maximum throughput."；100 PRB 需 6 核 | "Using static, only 70% of cores were allocated to other workloads, whereas JARS scheme allocated 80% of cores." | 所需核數隨 PRB 階梯上升；按尖峰靜態配置比跟隨流量多佔約三分之一的核 | 判準是吞吐不是期限；LTE 單 UE；文中「尖峰仍有 50% 以上核未充分利用」是轉引 Concordia | ✓全（分讀） |
| **CloudIQ**（Bhaumik 等；Bell Labs 等）cloudiq.read.txt | 檔印 "MobiCom’12, August 22–26, 2012, Istanbul, Turkey." | OpenAirInterface 5 MHz LTE；"We implement our solution on an Intel Xeon W3690, with 6 physical cores and each core running at 3.47 GHz"；真實資料為 WCDMA 175 個基地台 15 分鐘彙總 | "The uplink dominates the downlink processing load and is about 2.5 times the downlink processing load for a given MCS"；"The processing load is well approximated as a linear function of the MCS and channel resources (PRBs)"；"We show that the centralized architecture can potentially result in savings of at least 22% in compute resources by exploiting the variations in the processing load across base stations." | "The variations in the load happen at small time scales (order of ms), but it is not possible to change the assignment of base stations to compute resources at such time scales." | 經典出處：尖峰配置（"In traditional cellular systems, the compute resources are provisioned to handle the peak load at a base station, while meeting the real-time deadlines."）；負載＝固定基載＋隨 MCS、PRB 線性；真實網路典型負載遠低於尖峰 | 22% 是由彙總紀錄推估（作者自陳分布無法驗證）；2012、3G 下行、5 MHz；只算 08–22 時 | ✓全（分讀） |

#### 1.4 廠商文件（自述）

| 來源 | 發表狀態 | 硬體與組態 | 量到的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|---|---|
| **Dell InfoHub：5G Disaggregated RAN Performance Benchmarking Insights** dell.read.txt | Dell 網頁白皮書；頁面日期 Oct 19, 2026（頁面所示，未必為首發日） | PowerEdge XR8620t、"CPU 32C/64T with embedded L1 Acceleration"；Radisys CU/DU；1–6 個 n78 100 MHz 4T4R cell；模擬 RU／UE | Look-aside（1→6 cell）："CPU Cores Count 9 9 13 13 16 16 CPU Utilization 12% 12% 25% 25% 35% 36%"；Inline："CPU Cores Count 6 6 6 6 6 6 CPU Utilization 10% 11% 12% 12% 13% 14%" | 只有滿載一點（"The KPIs are collected by hosting 1-6 Cells with 100% UEs Load (RBs Utilization) and 16 UEs per Cell."）；離峰僅敘述 "there is a possibility that the hosting server is being underutilized during off-peak hours and some CPU cores are running in the idle states" | 滿載下 100 MHz 4T4R cell 數對核數的廠商數據（每 cell 約 2.7–9 核，視 cell 數與 L1 架構） | 利用率分母未定義；非正式商用堆疊（作者自述）；無變動負載 | ✓全（分讀；圖內數字未進文字檔） |
| **SUSE 部落格：Deploying Intel FlexRan on SUSE ATIP** suse.read.txt | 檔印 "Last Updated On: July 22, 2025 | By: Alberto Morgante" | Dell XR11、"Intel XEON Gold 6338N 2.2G"、ACC100、FlexRAN 22.07；TestMAC／O-RU 模擬，無真實 UE | "The test case is a setup for one peak cell and two average cells. 8 cores with HT enabled are pinned for `L1APP`, the average core utilization is between 45-65%." | 無 | FlexRAN 參考測試案例以「1 peak＋2 average cell」定義負載；部署時隔離 60/64 核並關省電狀態 | 量測方法未交代；與另一案例（6 cell 用 2 核）不成比例；只宜當旁證 | ✓全（分讀；截圖未進文字檔） |
| **Intel 白皮書：Determining the Right Hardware for Open RAN Deployment**（Aspire Technology 執行）intel_openran_hw.read.txt | Intel 白皮書，文件編號 351928-001 US；檔上未印明確日期 | Xeon Platinum 8260M vs 8360Y；"each server was running FlexRAN v20.11, Radisys 5G Core Network v2.3.3"；n78 100 MHz | 只給兩代 CPU 的相對降幅，無絕對利用率或核數 | "it is noticeable that the rate of increase in CPU utilization for DU-allocated cores becomes greater when increasing the data rate"；"For CU-allocated cores the utilization is more linear" | DU 核利用率隨資料率超線性上升、CU 較線性（定性） | 無絕對值；PAL 情境不含真實 L1；OTA 僅 1 UE | ✓全（分讀） |
| **Samsung 白皮書：vRAN Value Proposition and Cost Modeling** samsung_vran.read.txt | 檔印 "Release Date September 2020"、Version 1.0 | TCO 模型假設（300 cell／hub），無實測平台 | "there are baseband pooling gain by about 30%"（模型輸出） | "avoid over-provisioning of RAN capacity dimensioned for peak traffic demand"；"under-utilized workload at certain time (e.g., at night) can be re-assigned and aggregated into another vDU server to reduce the total number of active servers" | 設備商公開把「按尖峰配置、離峰低利用」當作 vRAN 要解的問題 | 全為模型推估，無任何 CPU 量測；30% 來自通道卡裝箱效應 | ✓全（分讀） |


# 第三塊　近即時控制器、xApp／dApp、E2、O-CU（子組 B3；原句見附錄）


#### A. near-RT RIC 平台本身（CPU／記憶體／功耗）

| 來源 | 發表狀態（照檔上所印） | 硬體與組態 | 量到的佔用數字與條件（節／表圖） | 隨時間／流量如何變 | 能證明什麼 | 限制（不能證明什麼） | 核對 |
|---|---|---|---|---|---|---|---|
| FlexRIC（Schmidt、Irazabal、Nikaein） | 檔上印 CoNEXT ’21, December 7–10, 2021（ACM） | 控制器：Intel Core-i7 12 核 3.2 GHz。E2 agent 多為「dummy test agent」（不接基地台），每個模擬 32 UE。基地台側：LTE 5 MHz／i7 8 核、NR 20 MHz／Xeon Gold 6208U 16 核，各 3 UE。所有機器關閉 CPU sleep state | §5.4、Fig. 9b：10 個 agent、每個 32 UE、MAC 統計每 1 ms 一筆，docker stats 量。FlexRIC 的 CPU 比 O-RAN RIC（Cherry）少 83%；O-RAN 的 xApp 一個就用掉與整個 FlexRIC 相當的 CPU，其餘是 E2 termination。圖上標籤（僅圖，對應為本組依「83%」推定）：CPU 4.4% 對 25.9%，記憶體 1.8 MB 對 1,024 MB。§5.3、Fig. 8b：E2AP 用 FlatBuffers 的 CPU 約為 ASN.1 的四分之一；18 個 agent（1 ms）時信令近 700 Mbps；週期放寬到 10 ms 可撐約 100 個 agent。§5.1、Fig. 6：agent 對基地台的 CPU 開銷「小」（圖上 4G 約 0.5–0.7、OAI 本體 6.55；NR 本體 8.66，單位為正規化 CPU%）。Table 2：映像檔 FlexRIC 76–94 MB 對 O-RAN 平台 2,469 MB。O-RAN 預設部署 15 個平台容器；建議 160 GB 儲存（轉引 OSC 安裝指南） | CPU 隨 agent 數上升（Fig. 8b，僅圖）；隨訊息週期 1 ms→10 ms 可服務的 agent 數由約 18 增到約 100。無時間序列 | RIC 的 CPU 主要跟「E2 indication 訊息率 × 編碼方式」走；同負載下 OSC RIC 比單行程 RIC 重數倍，重在 E2 termination 與 xApp 各解碼一次 | 系統作者自評；agent 是合成的；1 ms 週期遠高於一般 KPM；OSC 用 Cherry＋E2 termination 5.4.8，作者自稱該映像效率差；「Normalized CPU %」的分母未明講；記憶體數字只在圖上 | ✓全 |
| Lima、Katsaros、Nikitopoulos（RIC 功耗） | 檔上只印 arXiv:2501.09509v2，21 Jan 2025 | RIC 伺服器 Intel Xeon E5-2640，跑改過的 OAI FlexRIC＋KPI Monitoring xApp；RAN 伺服器 Xeon Gold 6154 跑 E2 node 實例；10 Gbps 連線；Turbostat／RAPL 每秒取樣；C-state 開啟 | §IV、Fig. 2：伺服器靜態 CPU 功耗 28 W；RIC 啟動但無 E2 流量約 34.5 W。1 個 xApp、7 個 KPI、週期 10 ms：26 個 E2 節點時 E2 流量超過 15 MBps；外推 60 個節點約 55 W（+60%）、流量超過 35 MBps。4 個節點、10 ms：每節點超過 80 個 KPI 時外推超過 50 W。§V-C：300 節點×100 KPI 的估算超過 1.4 kW | 功耗對 E2 節點數、對每節點 KPI 數都呈線性（作者結論） | 少數把「E2 節點數／KPI 數 → RIC 功耗」量出來的來源；給出 RIC 的靜態底與線性增量 | 只量 CPU 封裝功耗，沒有 CPU% 或記憶體；26 節點以上、80 KPI 以上都是外推；E2 節點是模擬實例；未經審查（檔上只有 arXiv） | ✓全 |
| Sthamer（TH Köln 學士論文） | 檔上印 Bachelorarbeit，Köln, 03. Juni 2024 | 一台 VM：8 CPU threads、16 GB。1 個 srsRAN gNB、1 支模擬 UE、KPM 週期 1 s。OSC RIC 為 I release 的 Docker 精簡版（7 個容器，rtmgr 為模擬品），非 Kubernetes 版 | Table 10（表值，docker stats 快照）：FlexRIC 0.00%／2.195 MiB、其 xApp 0.01%／1.516 MiB。OSC：dbaas 0.13%／2.445、appmgr 0.00%／8.262、xapp runner 0.00%／1.668、e2term 0.03%／2.23、submgr 0.04%／10.87、e2mgr 0.02%／7.188、rtmgr_sim 0.00%／2.082 MiB。合計約 3.7 MiB 對約 34.7 MiB（合計為子組自行加總） | 無（單一快照） | 近乎閒置時（1 gNB、1 UE、1 s 週期）RIC 平台的 CPU 接近 0、記憶體數十 MiB | 學士論文；非完整 K8s 版 OSC；單次快照；作者自承無法評估數百個 E2 節點的情形 | ✓全 |
| OSC it/dep 安裝指南 | 官方文件網頁，頁尾印 © Copyright 2026, O-RAN Project | 開發測試用單節點叢集 | RIC 叢集 VM 至少 6G RAM、20G 磁碟、2 vCPU；AUX 叢集 4 vCPU、16G RAM、40G 磁碟 | 無 | OSC 官方印出的最低主機規格 | 是建議規格，不是量測；Amber–Cherry 時代 | ✓全 |
| OSC ric-plt/ric-dep 安裝指南 | 官方文件網頁，頁尾印 © Copyright 2026, O-RAN Project | — | 整頁沒有任何 vCPU／RAM 數字；只有 11 個平台元件清單 | 無 | 平台預設約 11 個元件 | 無資源數字 | ✓全 |
| RIC-O（Almeida 等） | 檔上印 submitted to the IEEE（arXiv:2301.02760v1） | 5 台 4 vCPU／8 GB 的 worker VM＋1 台 master；4 個模擬 E2 節點；OSC Bouncer xApp＋E2Sim | Table I（表值）：RIC Man 4 核／8 GB、E2T 2／4、SDL 2／4、NIBs 1／2、每個 xApp 1／2。這是放置模型的輸入參數，來源未交代 | 觸發重新放置的是控制迴路延遲超過 10 ms，不是 CPU 門檻 | 有人把 RIC 拆成五組元件並各給一組資源需求 | 不是量測值；CPU 只在圖上 | ✓全 |
| ONF SD-RAN 概覽投影片 | 檔上未印刊登處（投影片印 Embargo Until Aug 25th） | µONOS RIC 兩個實例；K8s 兩台伺服器，X5650 2.67 GHz、24 實體核、48G | 單叢集平均延遲 0.8／1.3／1.5 ms（1 萬／2.5 萬／10 萬 UE）；每秒 200–300 次換手 | 延遲隨 UE 數緩升 | µONOS RIC 的自報規模與延遲 | 廠商（ONF）自述投影片；沒有 CPU／記憶體絕對值；UE 為模擬 | ✓全 |
| Castillo Lema（SD-RAN-in-a-Box 部落格） | 部落格文章，印 Posted Mar 24, 2022 | AWS t2.xlarge（4 vCPU／16 GB）；µONOS RIC＋OAI CU／DU／UE＋EPC 全在一台 | 整機快照：已用記憶體 3.0G；load average 4.27／5.60／5.49 | 無 | 整套含 RIC 的單機部署規模 | 分不出 RIC 自己佔多少；個人部落格 | ✓全 |
| Lima 等（CPQD，葡文） | 檔上未印刊登處 | µONOS-RIC：6 核 Broadwell／32 GB；FlexRIC＋OAI：Core i7／16 GB | 無資源量測（只有切片吞吐量） | 無 | 部署主機規模 | 無足跡數字 | ✓全 |
| Rodrigues 等（SBrT 2025） | 檔上印 SBrT 2025, September 29th to October 2nd, Natal | gNB：i7-12700／16 GB；另一台 i7-14700／16 GB 跑 UE、Open5GS、OSC RIC i-release 精簡版 | 無資源量測 | 無 | 部署主機規模 | 無足跡數字 | ✓全 |

#### B. xApp 的足跡、可承載數量、自動擴縮

| 來源 | 發表狀態（照檔上所印） | 硬體與組態 | 量到的佔用數字與條件（節／表圖） | 隨時間／流量如何變 | 能證明什麼 | 限制（不能證明什麼） | 核對 |
|---|---|---|---|---|---|---|---|
| ScalO-RAN（Maxenti 等） | 檔上印 accepted for publication on IEEE INFOCOM 2024（作者接受稿，arXiv:2312.05096v2） | OpenShift 叢集 8 台 Dell PowerEdge（3 control＋5 worker，2 台專供 xApp）；OSC near-RT RIC；xApp 為 CNN 231,875 參數、LSTM 49,987、DRL 5 萬以上；E2 流量為資料集重播產生器 | §V-B、Fig. 4：單一 worker 上 20 個 xApp 就把 CPU 用到 100%。§I、Fig. 1：xApp 超過 50 個時推論時間超過 1 s。§VIII、Fig. 11：兩台 R340 上 ScalO-RAN 放 82 個、OpenShift 放 123 個；CPU 除部署初期外幾乎 100%。§VII 模擬參數：伺服器閒置 360 J，每個 xApp 8.77／16／22 J（CNN／LSTM／DRL） | 推論時間對 xApp 數呈「手肘」形（兩段線性）；CPU 飽和後看不出差別，要看排隊時間 | AI xApp 是 RIC 側真正吃 CPU 的部分；xApp 數量是時間限制問題；作者假設 xApp 要放專用伺服器，不與 RAN 功能同機 | 系統作者自評；CPU 型號與核數未印；每個 xApp 的絕對核數／MB 沒有；CPU／RAM 曲線僅圖；能耗參數是組合他人數據的模擬輸入 | ✓全 |
| CORMO-RAN（Calagna 等） | 檔上印 accepted for publication in IEEE Transactions on Mobile Computing（作者接受稿，arXiv:2506.19760v2） | OpenShift，4 台 Dell R760（128 顆 Xeon 8462Y+ CPU、512 GB）；OSC near-RT RIC；DRL-xApp 與 KPM-xApp；E2 agent 模擬器；功耗用 Kepler 估 | Table III（表值）：每多一個 DRL xApp，1 s 週期 +3.43 W／+0.47 CPU／+0.52 GB；100 ms 週期 +16.48 W／+2.86 CPU／+0.52 GB（CPU 單位檔上未印）。Table IV（表值）：閒置 RIC 節點 120 W、CPU 0.1、記憶體 5.7 GB、磁碟 3.2 GB。Table II：50 個 D 類 xApp 時 etcd 延遲合計約 4.1 ms | CPU 與功耗對 xApp 數線性；跟推論頻率走，與訊息大小、狀態大小無關；記憶體由 AI 模型主導、不隨流量類別變。尖峰／夜間差異只是動機敘述 | 目前最完整的「每個 xApp 增量」數字；閒置節點功耗遠大於單一 xApp | 系統作者自評；功耗是模型估算；沒有 E2 termination 等元件的個別足跡；沒有每個 E2 節點的增量；逐點數值多在圖上 | ✓全 |
| ORAN-HAutoscaling（Kumar） | 檔上印 Information 2025, 16, 259；Published: 23 March 2025 | FlexRIC 容器跑在 Kubernetes，Dell PowerEdge T550；文中稱 K8s 設定為 2 核、6 GB、80 GB | Table 1：RIC pod requests 100 m／128 Mi，limits 600 m／1500 Mi；HPA 1–3 副本、目標 CPU 80%、閒置 180 s 縮回。§1、Fig. 3：CPU 密集 xApp 超過 35 個即崩潰，當時 CPU 只用 73%。§6.2：KPM xApp 80 個時 CPU 91%；較重的 xApp 45 個時 75% | 加 xApp→CPU 升→超過門檻加 pod→CPU 降到 46% | 一組公開印出的 RIC pod requests／limits 與 HPA 門檻；單一 RIC 實例在 35–80 個 xApp 量級失效且 CPU 未用滿 | 作者自評；百分比的分母、CPU 型號、E2 週期未交代；檔內門檻寫法不一致（80% 與 60%）；Table 2 是 MATLAB 模擬 | ✓全 |
| FlexScale（Kumar 等） | 檔上印 IEEE WCNC：WS05 Workshop on Open RAN | Kubernetes 上的 near-RT RIC pod（對照 FlexRIC）；南向部分是模擬器（pod 0.5–4 核、基準 1000 packets/s） | §IV-A：1 個 pod 起始 CPU 3%；xApp 增加到 96% 後 HPA 加 pod，降到 46%；關掉 4 個 xApp 降到 31%，再關 1 個降到 15%；閒置 3 分鐘由 2 個 pod 縮回 1 個。§V：資源密集 xApp 可承載數 17→35、輕量 38→89 | CPU% 隨 xApp 的增減階梯式升降（一段實驗敘述） | xApp 數是 RIC pod CPU 的直接驅動；一個資源密集 xApp 約佔一個 pod 的數個百分點 | 作者自評；CPU 型號、pod 的核數未印；南向結果為模擬；HPA 平均 CPU 在內文寫 7.9%、圖上摘要寫 27.9%，檔內不一致 | ✓全 |
| OREO（Mungari 等） | 檔上未印刊登處（Zenodo 作者稿；內文無會議頁首） | xApp 以 docker 容器跑在 O-Cloud；模擬基地台、資料集含 6 個使用者；每 100 s 一個服務請求 | §V-B、Fig. 7：對照組 OrchestRAN 的 CPU 比 OREO 高 60%、比最佳解高 100%；OREO 比現有做法省 37.5% CPU。數值模擬：CPU 省 25.6% | 服務每 100 s 進出，xApp 資源隨之調整 | 模型假設：只要記憶體與磁碟有最低量，xApp 延遲只受 CPU 配置影響 | 全部是相對百分比，沒有絕對核數／MB；主機規格未印；作者自評 | ✓全 |
| FlexApp（Chen 等） | 檔上未印刊登處 | 容器化：4.8 GHz×20、64 GiB；裸機：4.7 GHz×12、32 GiB；FlexRIC＋E2 emulator | §V-B、Fig. 6b：xApp 接收訊息的 CPU：E2* 101.5%，gRPC 260%，RMR/SI95 235%（1 對 1；週期 250 µs 與 10 ms 兩種）。§V-A：32 個 E2 emulator 或 32 個 xApp、10 ms 時平均延遲低於 1 ms；壓力測試每台最多 350 個 xApp、平均約 6 ms | 延遲隨 E2 節點數與 xApp 數上升（Fig. 5，僅圖） | xApp 端收訊息的 CPU 與北向傳輸機制強相關（OSC 的 RMR、ONF 的 gRPC 都約 2.3–2.6 核等級，對 1 核） | 作者自評；101.5%／260% 對應哪個訊息率文中未明講；無記憶體 | ✓全 |
| MANATEE（Montebugnoli 等） | 檔上印 submitted to the IEEE（arXiv:2601.14009v1） | OSC near-RT RIC 於 3 節點 K3s，各 8 核 32 GB | 無 CPU／記憶體數字。xApp 建立 6.9–7.6 s、更新 20.0–20.5 s、刪除 10.1–10.6 s；單一 KPI xApp 約 600 msg/s 飽和，1000 msg/s 時延遲約 100 ms | 延遲隨訊息率上升 | xApp 生命週期操作的秒數；單一 xApp 的訊息率上限 | 無資源數字；負載為模擬 E2 | ✓全 |
| Gonçalves 等（WPerformance 2026，葡文） | 檔上印 CSBC 2026／WPerformance 2026 | VM 4 vCPU／8 GB；Python xApp | 平均決策時間 0.316–0.927 ms（人工負載 200／800） | 隨人工負載上升 | 單次決策為亞毫秒 | 負載是人造的；無 CPU／記憶體；不是 xApp 間爭用 | ✓全 |
| PACIFISTA（Brach del Prever 等） | 檔上印 accepted for publication on IEEE TMC | Colosseum；1 個基地台、6 UE、10 MHz | 無 CPU／記憶體。衝突指「控制參數／KPM 衝突」：吞吐損失 16% 到約 30%；KPM 記錄 1.66 Mbps/gNB（6 UE、30 多項 KPM） | PRB 配置振盪（僅圖） | xApp 衝突文獻談的是控制決策衝突 | 不是運算資源爭用的量測 | ✓全 |
| xDevSM（Feraudo 等） | 檔上印 submitted on IEEE TNSM | OSC RIC 在 Proxmox VM 或 OpenShift；規格未印 | 無 CPU／記憶體。控制請求到確認：OAI 4.5 ms、srsRAN 7 ms（各兩次樣本） | 無 | 控制往返為個位數毫秒 | 樣本極少；無資源數字 | ✓全 |

#### C. 即時控制（dApp／codelet／µApp）與 E2／E3 訊息處理對 RAN 節點的開銷

| 來源 | 發表狀態（照檔上所印） | 硬體與組態 | 量到的佔用數字與條件（節／表圖） | 隨時間／流量如何變 | 能證明什麼 | 限制（不能證明什麼） | 核對 |
|---|---|---|---|---|---|---|---|
| OCUDU E3Controller（Feraudo 等） | 檔上印 accepted for publication at WiNTECH ’26（arXiv:2609.03162v1） | OCUDU gNB 為 OpenShift pod；100 MHz、4×4、Foxconn RU、1 支手機；主機 CPU 型號未印；Kepler 量功耗 | Table 1（表值）：DL 500 Mbps 時 gNB 基準 2.12±0.18 核，加 E3Controller＋dApp（ASN.1）4.09±0.15 核；UL 100 Mbps 時 1.97 對 3.72 核。常駐記憶體 3.5→4.4 GB。動態功耗 12.4→13.9 W。E3SM 編碼 ASN.1 1.2 µs、JSON 3.6 µs | 多出的約 2 核是綁核忙輪詢執行緒，不隨流量變；功耗差跟著 RAN 自身負載 | 本塊唯一同時給核數、W、GB 的來源；也給出一個 100 MHz gNB 容器（含 CU＋DU）的基準約 2 核／3.5 GB | 作者自評；單 UE、單 dApp；E3Controller 與 dApp 的 CPU 未分列；只有兩個負載點 | ✓全 |
| dApp 特性化（Boeira 等） | 檔上只印 arXiv:2605.05426v1 | Xeon Silver 4210R 10 核、64 GB、RTX 8000；OAI 20 MHz；RF simulator；CPU／GPU 每 1 s 取樣 | 約每個 dApp 配 1 顆核；6 個以內延遲低於 7 ms；10 個時約 10% 超過期限；16 個時 CPU 100% 而 GPU 低於 2%；CPU 前處理每 dApp 3–4 ms | 隨 dApp 數上升 | dApp 的瓶頸在 CPU（解析＋前處理） | 半獨立（共同作者含框架原作者）；dApp 與 DU 的 CPU 未分開；無射頻 | ✓全 |
| Janus（Foukas 等） | 檔上印 ACM MobiCom ’23, October 2–6, 2023 | Xeon Platinum 8168、48 實體核、196 GB；商用 vRAN、100 MHz 4×4 | Janus 自身配 1 顆核（配置值）；codelet 最壞低於 8 µs；空 hook 低於 1 ns；一個 device 重型遙測可撐 4 個 cell | 隨封包大小與 cell 數 | 行內遙測／控制的單次成本在 µs 級 | 作者自評（Microsoft）；無 CPU%、記憶體 | ✓全 |
| EdgeRIC（Ko 等） | 檔上印 arXiv:2304.11199v3；DRAFT, February 15, 2023 | Xeon Gold 5218R 20 核、i9 12 核；srsRAN 10 MHz 滿載 | 有無 EdgeRIC 的 CPU 差「約 20%」（單位未明，圖軸 CPU% 80–160）；約 100 UE 時 RTT 中位 100 µs | CPU 無描述；RTT 隨 UE 數（僅圖） | 每 TTI 回報＋控制的開銷量級 | 作者自評；單位不明；空中只有 4 UE | ✓全 |
| dApp CPU 編排（Crespo 等） | 檔上印 submitted to the IEEE（arXiv:2508.00629v1） | i9-14900K 用 8 核；srsRAN 50 MHz 1T1R；1–5 個 gNB 容器 | dApp 自身低於 0.3% CPU；單一 gNB 功耗 38 W→19.5 W | gNB 數 1→4 利用率近線性（僅圖） | 輕量規則式 dApp 的開銷 | 作者自評；不處理 I/Q | ✓全 |
| dApps（Lacava 等） | 檔上印 published in open access on Elsevier Computer Networks（作者接受稿） | Dell R730；OAI 40 MHz | 無 CPU／記憶體。E3 迴圈平均 400 µs；位元組開銷 TCP 20%、ASN.1 +0.05% | 無 | 延遲量級 | 無資源足跡 | ✓全 |
| Groen 等（E2 介面加密） | 檔上印 accepted for publication on IEEE TMC（arXiv:2404.15076v1） | Colosseum SRN：48 核 Xeon E5-2650；OSC Bronze 精簡 RIC；最多 10 UE | §3.1.1：E2 流量 3 UE×6 KPM 約 200 Kbps，10 UE×31 KPM 約 3.5 Mbps。§4.3：gNB 端 CPU 對傳輸率 T 的斜率，明文 0.00365×T、IPsec 密文 0.2×T；AES256 在 575 Mbps 以上 CPU 飽和 | CPU 對傳輸率線性到飽和；E2 流量隨 UE 數×KPM 數 | 少數寫出 E2 位元率的來源；E2 加密的 CPU 成本與流量成正比 | CPU 曲線用 iperf3，不是真實 E2AP；RIC 端沒量；斜率單位未寫 | ✓全 |
| Perera 等（ML-KEM IPsec on E2） | 檔上未印刊登處 | 雙 Xeon Gold 6248 上的 VirtualBox VM（2 vCPU）；srsRAN＋FlexRIC | 無 CPU／記憶體。IKE 啟動多 3／4.7 ms | 無 | 延遲 | 無資源數字 | ✓全 |

#### D. O-CU（CU-CP／CU-UP、PDCP／SDAP）

| 來源 | 發表狀態（照檔上所印） | 硬體與組態 | 量到的佔用數字與條件（節／表圖） | 隨時間／流量如何變 | 能證明什麼 | 限制（不能證明什麼） | 核對 |
|---|---|---|---|---|---|---|---|
| Tella 等（vRAN 資源剖析） | 檔上未印刊登處 | 單節點 K8s，Dell R750、Xeon Platinum 8362、128 邏輯核、503 Gi；OAI 5G SA、40 MHz；三種部署（單體／CU-DU／CU-CP＋CU-UP＋DU）；Kepler | Table III（表值）：給 RAN pod 1000／2000／3000／4000 millicore 時實耗約 954–968／1887–1955／2419–2644／3017–3033。最大吞吐 249／246／251 Mb/s。3 核以後吞吐不再增加。CUPS 部署同負載下功耗較高（僅圖） | 吞吐隨核數、cache way、記憶體頻寬上升 | 一個 40 MHz OAI gNB／DU pod 約用到 3 核；把 CU 拆出去不改變 DU 的核數需求 | 被量的 pod 是 gNB（單體）與 DU；**CU、CU-CP、CU-UP 的 pod 沒有單獨數字**；UE 為 OAI 軟體 UE | ✓全 |
| PRANAVAM（Dayalan 等） | 檔上印 2023 IEEE Future Networks World Forum (FNWF) | 6 CPU／8 GB 的 VM（主機 i3 4 核）；OAI 5G 核網、CU-CP、CU-UP、DU、UE 全在一台 | eBPF/XDP 的 CU-UP 下行吞吐提高 22–26%；單連線約 40 Mbps（受其他元件限制） | 吞吐隨平行連線數（僅圖） | CU-UP 的 PDCP 加密是 CPU 密集（定性） | 沒有 CU-UP 的 CPU%／每核吞吐；系統未隔離；作者自評 | ✓全 |
| PRAVEGA（Dayalan 等） | 檔上印 eBPF ’23, September 10, 2023（ACM workshop） | 設計短文＋SmartNIC 卸載原型 | 無絕對數字（加密流量比例升高時吞吐下降，僅圖） | — | 作者主張 CU-UP 可能是使用者面瓶頸 | 論點而非量測 | ✓全 |
| CUP4（Khooi 等，海報） | 檔上未印刊登處（一頁海報） | CPU slowpath 對 Tofino2 fastpath | CU 處理延遲：slowpath 中位 40.05 µs、99% 15,040.45 µs；fastpath 0.52／0.60 µs | — | 軟體 CU-UP 的尾端延遲在重載下很長 | 海報；負載、CPU 型號未印；無 CPU% | ✓全 |
| X5G（Villa 等） | 檔上印 accepted for publication on IEEE TMC | CU＋DU-high 同一容器，跑在 24 核 Xeon Gold 6240R／96 GB（或 Grace Hopper 72 核／480 GB）；RIC 在另一個 OpenShift 叢集 | CU 無單獨配置或量測。唯一佔用量測是 GPU（PHY）：無 UE 約 10%、閒置約 35%、上行約 40%、下行約 50%；129–132 W（單 cell、單 UE） | GPU 利用率隨 UE 狀態階梯變動 | CU 與 RIC 的硬體配置方式 | CU、RIC、xApp 無資源數字 | ✓全 |
| Pramanik 等（srsRAN eNB） | 檔上只印 IEEE Xplore 下載授權行 | i7-7700HQ 4 核、8 GB；srsRAN LTE eNB 10 MHz | 整個 eNB（含 PHY）：1 個 UE、MCS 27 約 51% 一顆核；每多一個 UE 約 +4.1 個百分點；4 UE 時記憶體 3.24 GB | CPU 對 MCS、RB 數、UE 數線性 | UE 數是獨立於流量的 CPU 驅動因子 | 不是 CU；LTE；最多 4 UE | ✓全 |
| Mekki 等（OAI AMF） | 檔上未印刊登處 | Xeon Silver 4216、64 核、128 GB；K8s | AMF 的 CPU limit 0.5→2 CPU 有改善，2 以上持平；用量／limit 0.8 為告警線 | — | 核網控制面的配置量級 | 不是 RAN 元件；無絕對用量 | ✓全 |
| Raffeck 等（CNSM 2024） | 檔上印 2024 20th International Conference on Network and Service Management (CNSM) | OAI 與 srsRAN gNB，20／40 MHz | 無資源量測（吞吐、延遲） | — | — | 無足跡數字 | ✓全 |
| Júnior 等（WPEIF 2026） | 檔上印 WPEIF 2026 | Open5GS＋商用 gNodeB | 無相關量測 | — | — | 無足跡數字 | ✓全 |


# 第四塊　規範與廠商的容量規劃（子組 B4）


| 來源 | 發表狀態／版本與日期（照檔上所印） | 硬體與組態 | 量到或宣稱的佔用數字與條件 | 隨時間／流量如何變 | 能證明什麼 | 限制（不能證明什麼） | 核對 |
|---|---|---|---|---|---|---|---|
| O-RAN.WG6.CLOUD-REF【規範】 | v02.00，Technical Specification；修訂紀錄最後一筆 2020.11.05 V02.00；版權頁 2021；封面註明為 re-published version | 情境 B、C（near-RT RIC 在區域雲；O-CU／O-DU 在邊緣雲）；容器平台；x86 | 規範性最低值（§4.1.1，Table 4-1）："Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4"；加速器 "Required for O-DU in the edge cloud in forms such as FPGA, ASIC, and GPU"。即時性（§4.1.2，Table 4-2）："Deterministic interrupt handling with a maximum latency of 20 µs as measured by cyclictest"。範例設計（第 5 章，資訊性）：Table 5-3 GPU 邊緣伺服器 "12C x86 CPU complex or better (e.g. Xeon)"、"64 GB, 2400 MHz; or higher"；Table 5-1 區域雲 "2x 20-core CPUs at 2.4 GHz, e.g., 2nd-generation Intel Xeon Scalable Processor"。其餘見二之 1 | 未述（只在 Table 4-4 列出資源使用率門檻屬管理功能） | 規範對「能跑 O-DU／O-CU 的邊緣伺服器」訂了 16 核／128 GB 的下限，並要求 O-DU 有硬體加速器、RT kernel、CPU／NUMA pinning、hugepage | Table 4-1 是整台伺服器的下限，不是 O-DU 或 O-CU 各自佔幾核；第 5 章自述未量化容量（見二之 1 的原句）；沒有每 cell 核數；文件年代為 2020–2021 | ◐部（第 1–5 章全讀；Annex ZZZ 授權條款未讀） |
| O-RAN.WG6.CADS【規範，Technical Report】 | v08.01，Technical Report；變更紀錄最後一筆 2024.11.20 V08.01；封面版權年 2025 | 不指定硬體；VM 與容器兩種 | 沒有核數或記憶體數字。定性條文：§5.4.3.3 "The vO-DU, vO-CU and even the near-RT RIC are performance sensitive and require the ability to consume a large amount of CPU cycles to work correctly."；§5.4.3.9（VM）要求平台保住 CPU 資源；§5.3 列出加速器型態與功能（見二之 2）；§5.1.3 註腳 2 說 7.2x 分割下 FEC 加速為必要（低頻可選） | 有定性描述：§5.1.3 "Micro sites tend to have much lower average utilization than macro sites, but each can experience considerable peaks."；§5.4.3.6 以 CPU 負載 80%／40% 為擴縮例子（見二之 2） | 規範承認 RAN 元件佔用隨流量變、尖峰總和小於各站尖峰之和，且把 O-CU 的擴縮與用戶數掛勾 | 是 TR 不是 TS；沒有任何一個「每 cell／每頻寬幾核」的數字；80%／40% 是舉例不是要求；Figure 14 的曲線讀不到 | ◐部（本次讀 §5.1.1–5.1.3、§5.2 開頭、§5.3 全、§5.4.2、§5.4.3.1–5.4.3.10、§5.4.4；§5.4.1、§5.5–5.8、第 6 章本次未重讀） |
| O-RAN.WG6.AAL-GAnP【規範】 | R004-v13.00，Technical Specification；變更紀錄 2025.07.18 Published as version 13.00；版權年 2025 | 加速器抽象層；ASIC／FPGA／DSP／GPU | 沒有容量數字。可引的是加速器如何被分割與共用：§6.1 "A HW Accelerator may support 1 to N AAL-LPU’s."；"An AAL-LPU can be assigned to a single POD or VM. Multiple LPU's can be assigned to a POD or VM."；§3.1 "NOTE: Examples of Hardware Accelerators include ASIC, FPGA, DSP and GPU." | 未述 | 規範允許一張加速器切成多個邏輯單元（共用或硬分割），每個邏輯單元只給一個 Pod；GPU 明列為加速器型態之一 | 不是容量文件；沒有每卡 cell 數；讀到的範圍內未見「同一加速器同時給 RAN 與 AI」的條文 | ◐部（§1、§3.1、§3.3、§4.1、§4.2.1–4.2.2、§5.1.5–5.1.9、§6.1、§6.2.1、變更紀錄；第 7 章 AAL Profiles 與 §4.2.3–4.3、§5.1.10–5.2、§6.2.2–6.2.7 未讀） |
| O-RAN WG7 OMC-HRD-Opt7-2（室外微型基地台硬體參考設計）【規範】 | 檔名 O-RAN.WG7.OMC-HRD-Opt7-2-R005-v06；封面印 ORAN-WG7.OMC-HRD-Op7-2-R005-v06，Technical Specification；版權年 2026 | O-DU 7-2 白盒；GPP SoC＋PCIe 加速卡（五種加速器方案） | Table 2.2.3-1 處理器："# of Cores 16 # of Threads 32 Base Frequency 2.20 GHz"；"Max Memory Size (dependent on memory type) 512 GB"。§2.1："The HW reference design of O-CU is the same as O-DU7-2 except for the need of HW accelerator"。加速器吞吐（Table 2.2.3-4、2.2.3-6）："5G Throughput: DL 14.8Gbps, UL 3.2Gbps"、"5G Throughput: DL 23Gbps, UL 8Gbps" | 只有一句定性：加速器用來在不同流量與負載下維持效能（見二之 4） | 另一份規範給出同一量級：一台 O-DU 白盒 16 核 32 緒；O-CU 用同一硬體但不需加速器 | 是硬體設計範例（"This example"），不是每 cell 的需求；沒寫這 16 核能帶幾個 cell；加速器吞吐是 FEC 位元率不是 cell 數 | ◐部（§2.1、§2.2 至 §2.2.3.2.5；§2.2.3.3 以後與 O-RU 章未讀） |
| O-RAN.WG7.TS.IPC-HRD-Opt7-2.0（室內 picocell 硬體參考設計）【規範】 | R005-v04.00，Technical Specification；版權年 2025 | 同上，室內 FR1 | Table 2-1 與 OMC 相同："# of Cores 16 # of Threads 32 Base Frequency 2.20 GHz"；§2.2.3.2.2 雙 FPGA 方案："Downlink and uplink throughputs of up to 40Gbps and 18Gbps, respectively, are shown feasible with this architecture."；"Power consumption not to exceed 75W" | 未述 | 室內 picocell 的 O-DU 參考硬體也是 16 核；加速卡功耗上限 75 W | 同上；"shown feasible" 沒有附量測條件 | ◐部（§2.1、§2.2 至 §2.2.3.2.3） |
| NVIDIA Aerial CUDA-Accelerated RAN，Multicell Capacity（發行說明）【廠商技術】 | 網址版本 26-1；頁面內文未印日期。另讀 25-1 同頁作對照 | Grace Hopper MGX（Supported Systems 頁："72-core NVIDIA Grace CPU"，H100 GPU，480GB LPDDR5X，BF3 NIC x2）；100 MHz、TDD、80-slot 流量模型、BFP9 | "On Grace Hopper: BFP9: 20 4T4R Peak cells / 20 4T4R average cells"（4T4R，4DL/2UL，Peak 為 270 PRB、每 cell DL 1544.14 Mbps）；"On Grace Hopper: BFP9: 6 64T64R Peak cells"（64T64R，16DL/8UL，273 PRB）。L1 的 CPU 核數見二之 6：4T4R 10 核、64T64R 16 核（25-1 版為 13 核，且 64T64R 只有 1 個 Peak cell／3 個 average cell） | 只分 Peak 與 Average 兩種固定流量模型；明言是穩態量測（見二之 6）。跨版本有變：25-1→26-1 的 64T64R 由 1 Peak cell 增到 6 | 廠商技術文件給出「一顆 GPU＋10 或 16 個 CPU 核」對應 20 個 4T4R 或 6 個 64T64R 100 MHz cell 的對照；GPU 基頻仍要十幾個隔離的 CPU 核 | 只算 L1；不含 PTP、L2、CU；RU 是模擬器（Supported Systems 把 Dell R750 列為 RU emulator only）；沒有 GPU 使用率數字；沒有流量隨時間變化 | ✓全（26-1 與 25-1 兩頁整頁；Supported Systems 26-1 整頁） |
| NVIDIA Aerial 24-2.1，Installing Tools on Grace Hopper MGX System（安裝指南）【廠商技術】 | 網址為 archive/24-2.1；頁尾 Last updated on Mar 25, 2025 | Supermicro ARS-111GL-NHR（Grace Hopper） | 核心隔離參數："isolcpus=managed_irq,domain,4-64 nohz_full=4-64 rcu_nocbs=4-64"；hugepage："default_hugepagesz=512M hugepagesz=512M hugepages=48"（即 24 GB）。前傳頻寬限制："The 100GbE direct attach copper cable should be able to support 10C 59c BFP9 but it is not going to work for 20C 60c BFP9." | 未述 | 72 核機器上有 61 個核（4–64）被隔離給 RAN 用途，只留 0–3 與 65–71 給作業系統；24 GB 記憶體預留成 hugepage | 隔離範圍是上限配置，不等於實際用掉的核數；頁面是 24-2.1，較新版同頁取不到 | ◐部（開頭的機器與接線段、Configure Linux Kernel Command-line 段逐字讀；其餘段落只關鍵字掃過） |
| NVIDIA ARC-OTA 1.5，Part 1. Procure the Hardware【廠商技術】 | 網址 archive/1.5；頁尾 Last updated on Aug 8, 2024 | gNB 伺服器三選：SMC-GH（"72-core NVIDIA Grace"、GH200、480GB）；Dell R750＋A100X；Gigabyte E251-U70（"Intel Xeon Gold 6240R, 2.4GHz, 24C48T"、GA100、96GB） | 沒有每 cell 核數；O-RU 為 Foxconn 4T4R。註 1："The same SMC-GH server can be used to host both gNB and ARC-OTA 5GC." | 未述 | 實驗室等級的 GPU 基頻 gNB，官方 BOM 是 24 核／96 GB 或 72 核／480 GB 的單機；同一台可兼跑核網 | 是採購清單，不是佔用量測；ARC-1、ARC-Compact 的 BOM 本次沒有取得原文 | ✓全（1.5 版與現行版兩頁整頁） |
| NVIDIA Technical Blog（2024-04-22，Boustany、Delfeld、Huang）【廠商自述】 | 頁面印 Apr 22, 2024 | MGX GH200＋BlueField-3；對照 Sapphire Rapids CPU | "For example, for a 6-cell 100MHz 64T64R system, achieving SE gains of >2x would need ~240 cores (~8 x 32 core CPUs), requiring additional CPU servers."；Table 2、Table 4 列單 cell 64T64R RKHS 通道估計約 20 核、6-cell 多 cell 排程約 124 核（表格值，未列入引文） | "Telco RAN infrastructure is significantly underused."；"A 5-year TCO analysis, where the platform is available ~30% of the time for AI" | 廠商自己說進階演算法在純 CPU 上要數百核；也是「同一台放 DU＋CU＋RIC＋UPF」說法的原始出處（見二之 8） | 行銷性質；~240 核是估算不是量測；~30% 是 TCO 假設不是實測閒置率；圖讀不到 | ◐部（正文與表格讀完；圖 3、8、12、13 的數值讀不到） |
| OAI 官方文件：Aerial_FAPI_Split_Tutorial.md【開源文件】 | develop 分支，下載日 2026-11-19；檔內無版本號 | Grace Hopper MGX ARS-111GL-NHR，72 核，隔離 4–64；Aerial L1＋OAI L2 | 逐執行緒的核配置表（見二之 9）：cuBB 上行 worker 2 核、下行 worker 3 核、計時與訊息 1 核、低優先序共用 1 核、H2D 複製 1 核；OAI nr-softmodem 4 核（13–16）。同機核網："If the Core Network is running on the same server, 3 cores should be allocated to it. 2 for the UPF and 1 core shared between the remaining services" | 未述 | 單一 4T4R cell 的 GPU 基頻 gNB，實際釘住的核約 12 個（L1 側 8、L2 以上 4），同機核網再加 3 個 | 是 CI 測試台的配置，單 cell；沒有使用率；沒有 GPU 佔用 | ◐部（硬體表、CPU allocation、核網註記讀完；建置與執行步驟只掃過） |
| OAI 官方文件：ORAN_FHI7.2_Tutorial.md【開源文件】 | develop 分支，下載日 2026-11-19 | 範例 32 核 Xeon Gold 6433N；7.2 前傳、DPDK | "For 4x4 100MHz 4L DL and 2L UL, it is important to have a clock speed higher than 4GHz or use accelerators as AMD T2, Intel V-RAN Boost or Nvidia Aerial L1."；"isolcpus=domain,4-31 nohz_full=4-31 irqaffinity=0,1,2,3 rcu_nocbs=4-31"；hugepage 預留 20 G，"as OAI gNB/DU by default initializes with 8G hugepages." | 未述 | 純軟體 4x4 100 MHz 在開源實作上已到 CPU 時脈或加速器的門檻；32 核機器隔離 28 核、留 4 核給核心 | 隔離範圍不等於用量；沒有每 cell 核數的明文 | ◐部（Prerequisites、Configure your server、Configure OAI gNB 的核配置段、Start and Operation 讀完；各 RU 設定與 M-plane 章只掃過） |
| OAI 官方文件：system_requirements.md【開源文件】 | develop 分支，下載日 2026-11-19 | x86_64／aarch64 | 模擬無線電最低：CPU 2、"Memory: 4Gi"；USRP N3XX/X3XX/X4XX 的 gNB 建議："CPU: 8-10"（另列 Boost Frequency > 4GHz、5 Gi）。文件自述 "The information provided in this document is based on experimentation" | 未述 | 開源 gNB 單 cell 的官方建議核數範圍 2–10 | 沒有寫對應的頻寬與天線數；O-RAN RU 的需求轉引 7.2 教學 | ✓全 |
| O-RAN SC O-DU High 安裝指南【開源文件】 | 頁面版本表最新一筆 2025-06-25；硬體需求表所在版次為 Cherry Release（2020-12-04）以來沿用 | 1 台伺服器 | "Following minimum hardware requirements must be met for installation of O-DU High"；表列 CPU 4、RAM 8G、Disk 500G、NIC 1（表格原文見二之 12） | 未述 | O-DU High（L2）參考實作的最低安裝門檻 | 是「能裝起來」的下限，不是帶流量時的佔用；沒有 cell 數 | ◐部（Hardware requirements 段與版本表；安裝步驟未讀） |
| O-RAN SC O-DU Low 文件（Setup Configuration、Assumptions）【開源文件】 | 頁面標題 o-du-phy master documentation；首頁列 O-DU Low User Guide, June 2022 與 oran_k_release_v1.0, Jan 2025 | Intel Xeon＋FlexRAN L1＋xRAN 前傳函式庫 | "Intel® Xeon® Skylake Gold 6148 FC-LGA3647 2.4 GHz 27.5 MB 150W 20 cores (two sockets) or higher"；"3 cells scenario with 64T64R Massive MIMO is targeted for Icelake system with Columbiavile NIC."；隔離範例 "isolcpus=1-19,21-39 rcu_nocbs=1-19,21-39 kthread_cpus=0,20 irqaffinity=0,20" | 未述 | FlexRAN 系的參考測試台是雙路 20 核（40 核）等級；64T64R 以 3 cell 為目標情境；FEC 加速卡只在高吞吐案例才需要（見二之 13） | 是測試台前提，不是每 cell 佔用；"targeted" 不是量測結果 | ◐部（Setup Configuration 的 A.1–A.2 與 Massive-MIMO 段、Assumptions 頁；其餘只掃過） |
| OKD 4.15 Telco RAN DU reference design specifications（Red Hat OpenShift 上游文件）【廠商技術】 | 頁面標題印 OKD 4.15；無日期 | 單節點叢集跑 vDU；Ice Lake 2.20 GHz 以上 | 平台自身佔用上限（Table 1）："Less than 4000 mc – 2 cores (4 hyperthreads)"、"Less than 16G"；保留核下限：至少 4 個超執行緒（原句見二之 14）；vDU 主機最低資源 "4 to 8 vCPU"、"32GB of RAM"；範例保留集 "pid 1's current affinity list: 0-1,52-53" | 有一句："Platform CPU is pinned to reserved cores, including both hyperthreads in each reserved core. The system is engineered to use 3 CPUs (3000mc) at steady-state to allow for periodic system tasks and spikes." | 容器平台本身在一台 vDU 主機上固定吃掉 2 個實體核與不到 16 GB，其餘核全部隔離給 RAN；這是「平台開銷」的可引數字 | 是平台開銷不是 DU 佔用；DU 應用用多少核文件沒寫；讀的是 OKD（上游）頁面，docs.redhat.com 同內容頁取不到 | ◐部（overview 頁的 workload／resource utilization 段；components 頁的 CPU partitioning、workload partitioning 段；vDU 設定頁的主機需求與 PerformanceProfile 段） |
| Intel-Dell Verified Reference Configuration for vRAN on Wind River Studio【廠商自述，解決方案簡介】 | 檔內標 Solution Brief／White Paper；無日期（下載網址路徑為 2023-08）；軟體版本 FlexRAN 23.03、Studio Cloud Platform 22.12 | Dell XR8620t、XR5610；4th Gen Xeon with vRAN Boost 20 或 32 核；256 GB；Wind River Studio | Table 4 CaaS 配置："Isolated CPUs (logical) 24"、"8 x 1G Huge pagesz"；"Note: Not all isolated CPUs are used nor required for the tests."；Table 7 通過的測試：6 cell massive MIMO（Test Case 6389）與 18 cell 20 MHz 窄頻（Test Case 18220），原表頭見二之 15；即時性門檻 "the threads to be below 10us for at least 12 hours." | 未述（timer mode 固定測試案） | 廠商聲稱單台 20／32 核、CPU 內建 FEC 加速的伺服器，以 24 個隔離邏輯 CPU 通過 6 cell massive MIMO 或 18 cell 20 MHz 的 L1 基準測試 | 只有 Pass，沒有使用率；FlexRAN 是 "proxy workload"，timer mode 沒有真實 RU；massive MIMO 的頻寬與天線數文件沒寫；只含 L1 | ✓全（8 頁） |
| Intel Xeon 6 SoC vRAN Solution Brief【廠商自述】 | 文件碼 0225/DK/MESH/PDF 356900-001US | Xeon 6 SoC，內建 vRAN Boost | "enabling a single server per cell site to support the majority of vRAN deployments."；"Expanded execution resources. Up to 72 cores built on"；容量倍數為 up to 2.4x（對前一代，註腳指向 intel.com/processorclaims） | 未述 | 廠商定位：一個站一台伺服器、最高 72 核 | 沒有每 cell 核數；倍數的量測條件不在本檔 | ✓全（4 頁） |
| Samsung Technical White Paper, Virtualized RAN – Vol.2【廠商自述】 | April 2021；ⓒ 2021 Samsung Electronics | x86 COTS；vDU 以 pod flavor 配核 | 沒有核數。以假設句說明容量可重新分配："assuming that a vDU can support a total capacity of 10MHz 4T4R 3600 UEs and 10Gbps, it is possible to configure the same vDU so that it can support a capacity of 10MHz 18 cells of 200 UEs per cell and 10Gbps" | 有定性描述：同一 vDU 內各 cell 的資源可隨流量動態重分（原句見二之 17） | 廠商把 vDU 容量表述為「UE 數×cell 數×頻寬」可互換的總量，並主張 cell 間資源池化 | 是假設例（assuming），不是量測；沒有核或加速器數量 | ◐部（16 頁中讀了 vDU 架構、硬體加速、彈性擴縮與池化各節；其餘掃過） |
| SK Telecom & NTT DOCOMO, Key Considerations for vRAN【營運商白皮書】 | February 2024；27 頁 | 三種 L1 加速器：PCIe look-aside、CPU 內建 look-aside、inline | 沒有絕對數字（Figure 4、5 的功耗只有相對長條）。分析條件："For this analysis, we assumed there are 4 MIMO layers in both downlink and uplink, a 100 MHz TDD bandwidth, and a 100% traffic load."；"we considered 1 to 3 inline L1 accelerator cards per COTS server." | 未述（固定 100% 負載） | 營運商觀點：cell 容量取決於每 cell 流量、MIMO 層數、CPU 規格與軟體實作（原句見二之 18）；一台伺服器通常一顆 CPU、可插 1–3 張 inline 卡 | 沒有每 cell 核數或每卡 cell 數；圖中數值讀不到 | ✓全（正文 27 頁；圖只讀到文字） |
| SK Telecom & NTT DOCOMO, Key Enabling Features for the Evolution of vRAN and the Path to AI-RAN【營運商白皮書】 | March 2026；25 頁 | C-RAN；商用網 LTE DU hub 1,539 cell、5G DU hub 709 cell | 分析假設（§3.2）："Max capacity is defined as PRB utilization at 100% with 600 active UEs per cell. At this capacity, vRAN compute demand per resource type is assumed to be: Layer 1: 50%, Layer 2: 30%, Others (Layer 3, OAM, etc.): 20%."；結果 "5G DU Hub: Gains are greater—server counts fall to 55% and 26% of baseline" | 有，而且是本塊最直接的一筆："Computing resources for Layer 1 scale linearly with PRB utilization, while Layer 2 resources scale with the number of active UEs."；資料為 "one week of 5-minute interval measurements includes downlink PRB usage and active UE counts."；"traffic stays relatively high during the daytime and drops significantly at night." | 營運商白皮書明寫 CU／DU 是照尖峰超量配置、平均 PRB 使用率可低到 15%，並用「L1 佔用與 PRB 使用率成正比、L2 與活躍 UE 數成正比、滿載時 L1：L2：其他＝50：30：20」做容量模型 | 線性與 50／30／20 是「假設」不是量測；結果是伺服器數的相對百分比，沒有絕對核數；池化是理想化模型；Figure 6 的日夜曲線讀不到數值 | ◐部（§3.2 資源池化全節、§3.3.4–3.3.5 讀完；其餘章節掃過） |
| srsRAN Project 官方文件（O-RAN 7.2 RU 教學、Performance Tuning、Kubernetes 教學、Installation、Troubleshooting）【開源文件】 | latest，下載日 2026-11-19；頁面無版本日期 | 7.2 教學用機："CPU: AMD Ryzen 7 5700G"、"MEM: 64GB" | 讀到的頁面沒有每 cell 核數或最低核數建議；只有教學用機型號（8 核桌機 CPU，20 MHz cell） | 未述 | 開源 CU/DU 的 7.2 教學是在 8 核桌機級 CPU 上做的 | 不是需求聲明；調校頁自述不含 RT kernel 與 BIOS（原句見二之 20） | ◐部（五個頁面整頁；官方是否另有硬體需求頁，本次沒有找到） |


# 末節

## (a)「RAN 元件佔用」可以引用的數字範圍總表

每個數字都只在所附條件下成立；細目與原句見各塊的表與附錄。

| 元件 | 可引用的範圍 | 條件 | 來源與性質 | 隨時間／流量 |
|---|---|---|---|---|
| GPU 基頻：完整 L1（Aerial）單 cell，nvidia-smi 利用率 | 約 10%（無 UE）／35–40%（有 UE 閒置、上行 10 Mbps）／約 50%（下行 50 Mbps）；功耗 129–132 W | GH200、100 MHz 4×4、單 UE；X5G 圖 19，一小時階梯 | 論文量測（作者含 NVIDIA 員工） | 不與流量成比例；有 UE 無流量就有很高的底載 |
| 同上，A100 | 約 7%／25%／47–48%（讀圖）；文字只寫最多 50% | A100、單 cell、單 UE；InterfO-RAN | 論文量測 | 同上 |
| GPU 基頻：完整 L1 上行，多 cell | 20 cells 用約 60% 的 SM 運算吞吐、不到 10% 的 HBM 頻寬；15 cells 以上停在約 60%；守 1.5 ms 至少 72／132 SM；每 cell 每時槽 48–114 µs | H200、Aerial 25-3、100 MHz 4 層、單時槽測試向量重複，無空口；Beaver | 學術量測（arXiv） | 所需 SM 數逐時槽變；動態部分是公開流量軌跡映射 |
| GPU 基頻：完整 L1，靜態分割下的配額 | 27 cells 時 RAN 優先分割 108／132 SM；MIG 配給 3g.48GB 或 4g.48gb | GH200；Eunoia、Aerial 文件 | 學術量測／廠商技術文件（配給量，不是用量） | 逐時槽變（Eunoia 圖 3，無數值表） |
| GPU 基頻：只有 LDPC 上 GPU | 最壞組態約 700 µs；SM 利用率最高約 35%、多數工作點低於 20%；算術利用率約 12%；記憶體頻寬 10–60%；平均 8.4–16.9／48 SM | DGX Spark 48 SM、OAI＋Sionna RK、單 DU、40 MHz；Weaver | 學術量測（arXiv） | 逐時槽突發（SM 轉換 0.7–1.2 次／秒）；日夜型態；以秒為單位定峰值的分割要多留 2.4–2.7 倍 |
| GPU 基頻：FEC 以 MPS 切 SM | 守 1 ms 所需 SM 比例 1%–80%；MPS 重配置 0.266 s、MIG 6.9 s | A100、BBDev 卸載 LDPC、RU／UE 為模擬；YinYangRAN | 學術量測（INFOCOM 2024 作者版） | 隨流量情境變 |
| GPU 基頻：每卡 cell 容量 | A100 4 peak／8 avg；GH200 20；64T64R 在 GH200 為 6 peak；開 MIG 與 LLM 共存時 8–11 | 100 MHz 4T4R、只算 L1、穩態流量樣式、RU 為模擬器；Aerial Multicell Capacity | 廠商技術文件 | 未述；無利用率、無顯存 |
| GPU 基頻：「RAN 只用約三分之一」 | one-third／33%／30%；RAN-only 峰值 40% | 無量測方法；NVIDIA 新聞稿、部落格、Kundu 2501.09007 | 廠商自述 | 未述 |
| GPU 基頻伴隨的 CPU 核 | L1 側 10 核帶 20 個 4T4R cell、16 核帶 6 個 64T64R cell；單 cell gNB 實際釘核 L1 約 8＋L2 以上 4＋核網 3 | Grace Hopper；Aerial 26-1、OAI Aerial 教學 | 廠商技術文件／開源文件 | 固定釘核，不隨流量 |
| CPU 基頻：商用參考堆疊平均利用率 | 只給尖峰所需最少核數時仍至多 42%；有 FPGA 卸載 LDPC 時 46.6–58.7% | FlexRAN v20.02、Xeon Platinum 8168；100 MHz TDD 1–3 cell；5G 流量為 LTE 軌跡放大；Concordia | 經審查論文（SIGCOMM 2021） | 逐 TTI 變 |
| CPU 基頻：每 cell 即時核數 | 100 MHz 4×4：1 cell 11 核、2 cell 13 核（其中 PHY 4 核）；純 CPU 100 MHz×2 cell 12 核、20 MHz×7 cell 8 核 | Xeon 6338N＋ACC100（RENC）；Xeon 8168（Concordia，逐格對應為推定） | 經審查論文 | 核數固定、不分流量一律滿頻；top 顯示低於 9%／27% 的執行緒其期限利用率實為 100%／92% |
| CPU 基頻：廠商滿載核數 | 1→6 個 100 MHz 4T4R cell：Look-aside 9→16 核（利用率 12→36%）；Inline 固定 6 核（10→14%）；24 個隔離邏輯 CPU 通過 6 cell massive MIMO 或 18 cell 20 MHz | 模擬 RU／UE、只測滿載；Dell、Intel-Dell VRC | 廠商自述 | 未述 |
| CPU 基頻：開源堆疊 | 每個 100 MHz 4T4R OAI gNB 8 個隔離核；srsRAN LTE 單 UE MCS 27、50 RB 約半個核；OAI LTE MCS 27 為 72／80／88%（25／50／100 PRB） | 各自平台 | 預印本／論文 | 隨 MCS、PRB、UE 數 |
| 流量本身（不是 CPU 佔用） | 單一 LTE cell 75% 的 TTI 全閒、3 cell 聚合 20%；每 slot 流量 P99 為中位數 10 倍以上；流量低於尖峰 1% 的 50 ms 區間佔 50% 以上；每 TTI 活躍 UE 中位數 1、P99 為 6 | 商用 LTE 空口軌跡；Concordia、RENC、CloudRIC | 經審查論文 | 毫秒級 |
| 近即時控制器平台 | 閒置：精簡 OSC RIC 7 容器合計約 35 MiB、各 CPU 不超過 0.13%；完整版節點 120 W／5.7 GB；官方最低 2 vCPU／6G。有負載：10 agent×32 UE×1 ms 時 FlexRIC 約 4.4% 對 OSC 約 25.9% CPU（僅圖，對應為推定） | 見第三塊 | 第三方量測／作者自評／官方建議值 | 跟 E2 訊息率、節點數、KPI 數走；未見時間序列 |
| xApp／dApp | 每個 DRL xApp：1 s 週期 +3.43 W／+0.52 GB，100 ms 週期 +16.48 W；一台 worker 20 個 AI xApp 即 CPU 100%；每個 dApp 約 1 核；gNB 容器加 dApp 後 2.12→4.09 核、3.5→4.4 GB | CORMO-RAN、ScalO-RAN、OCUDU E3Controller 等 | 作者自評 | 隨報告週期與 xApp 數；dApp 的忙輪詢核不隨流量 |
| O-CU | 沒有單獨數字；含 CU 的整個 gNB 容器約 2 核／3.5 GB（100 MHz 4×4）或約 3 核（OAI 40 MHz） | OCUDU、Tella 等 | 作者自評／第三方量測 | 未見 |
| 規範下限 | 整台邊緣伺服器 "Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4"；O-DU 白盒 16 核 32 緒；平台自身小於 2 實體核、小於 16 GB | CLOUD-REF v02.00 Table 4-1；WG7 HRD；OKD 4.15 RAN DU | 規範／廠商技術文件 | 未述；CLOUD-REF 第 5 章的容量自述 "have not been systemized or validated" |
| 營運商的分攤假設 | 滿載時 L1：L2：其他＝50：30：20；L1 運算量與 PRB 使用率成正比；平均 PRB 使用率舉例 15% | SKT＆DOCOMO 2026 白皮書 | 營運商白皮書的模型假設，不是量測 | 日高夜低（序列未公開） |

對環境設計最直接的幾句依據：

- 為尖峰預留導致閒置（GPU 側）："RAN compute usage varies with the traffic it carries while compute infrastructure is typically provisioned for the peak usage (worst case)."（Weaver §1）；"This under-utilization is structural."（Beaver §1）。
- 逐 TTI 劇烈變動（CPU 側）：每 TTI 運算量 "can change from near-zero to maximum in consecutive TTIs"（RENC §2.1）；只配尖峰所需核數時平均利用率 "is at most 42%"（Concordia §2.2）。
- 重播佔用序列的先例："RAN SM-reservation traces (rescaled to the L40S SM count)"（Weaver §7.1.2）；Beaver 把公開流量軌跡映射成 vRAN 需求後重播 30 秒。
- 廠商說法："Traditional telco networks are designed to handle peak loads and, on average, have used only one-third of that capacity."（NVIDIA 新聞稿 2024-11-12，無量測方法）。

## (b) 哪些是廠商自述、哪些是獨立量測

- **廠商／營運商自述，沒有量測方法**：三分之一／33%／30% 的利用率說法（NVIDIA 新聞稿與部落格）；Kundu 2501.09007 的 RAN-only 峰值 40% 與轉述 Aarna 的 30–40%（Aarna 原始出處未找到）；SoftBank 的 20 cells／GH200；Dell、SUSE、Intel／Aspire、Samsung 的核數與 pooling 數字（Samsung 為純 TCO 模型）；Intel-Dell VRC；DeepSig 的 cell 數掃描。
- **廠商技術文件（組態明確，但仍是廠商自己測）**：Aerial 各版 Multicell Capacity、安裝指南、MIG／MPS 設定；OKD RAN DU 參考設計；OAI、srsRAN、O-RAN SC 文件。
- **規範**：CLOUD-REF v02.00 第 4 章（規範性）與第 5 章（資訊性範例）；CADS v08.01；AAL-GAnP；WG7 HRD。
- **學術單位自行量測**：Beaver、Weaver、Eunoia、YinYangRAN、DecodeX、MegaStation（GPU 側）；Concordia、RENC、Atlas、Slingshot、CloudRIC、Nuberu、vrAIn、Agora、Hydra、Savannah 等（CPU 側；前四篇以 Microsoft 研究部門為主，用 Intel FlexRAN）；Sthamer、Lima 等、Tella 等（控制器側第三方量測）。
- **作者量自己的系統**：FlexRIC（含對 OSC RIC 的比較，屬競爭者量對手）、ScalO-RAN、CORMO-RAN、OREO、Janus、EdgeRIC、dApps 系列、OCUDU E3Controller。
- **作者含 NVIDIA 員工的論文**：X5G、Villa 等 2512.06493、Sionna RK、Kundu 兩篇。
- **模型或模擬，不是量測**：CAORA 的 RAN 需求；CloudIQ 22%；Samsung 30%；SKT＆DOCOMO 的 50／30／20 與線性假設；Weaver §7.2.3 的大規模結果。
- **論文內轉引，不可當該篇量測**：vrAIn／Pramanik 的「為尖峰過度配置」問題陳述句；Hydra 的 75%、JARS 的 50%（都引 Concordia）；vrAIn 的 22%（引 CloudIQ）；X5G 與 Weaver 的「每台 20 cells」（引 NVIDIA）。

## (c) 本次讀到的範圍內未見的量測

1. Aerial L1 實際使用的顯存用量：只見 MIG 配給量與 Weaver 自身的 320 MB context 開銷。
2. A40、L40S 或任何無 MIG 卡上的 GPU 基頻量測或 cell 容量。
3. 完整 Aerial L1 在真實或擬真流量下的多 cell GPU 利用率時間序列；利用率對 cell 數、頻寬、MCS、UE 數的系統掃描（最接近的是 Beaver 的 SM 吞吐對 cell 數、X5G 的單 cell 階梯）。
4. 以 MPS 共用時 Aerial L1 自身延遲受影響的量測。
5. 商用營運中 5G vDU 的 CPU 利用率時間序列；讀到的實網資料都是空口流量軌跡，CPU 佔用都在實驗床上以模擬或放大的流量量得。
6. 64T64R 商用 DU 的核數與利用率實測；多 cell pooling gain 在商用堆疊上的實測值。
7. O-CU（CU-CP、CU-UP）單獨的 CPU、記憶體或每核吞吐。
8. 完整 Kubernetes 版 OSC RIC 各 pod 在有負載下的逐 pod CPU／記憶體；RIC 或 xApp 佔用的日變化或長時間序列；xApp 之間運算資源互相干擾的直接量測（讀到的「xApp 衝突」都是控制決策衝突）。
9. 規範中每 cell／每頻寬／每天線組態的核數或加速卡數；near-RT RIC 與 O-CU 的規範性資源數字。
10. 「三分之一」說法背後的量測方法、資源種類與統計期間。

## (d) 更正與未完整讀清單

### 讀全文後對先前或常見說法的更正

1. YinYangRAN 量的是經 BBDev 卸載的 LDPC（FEC），RU 與 UE 為模擬，不是整個 Aerial L1；「1%–80% SM」是 FEC 的需求範圍。
2. Basaran ICC 2025 的「32%」是同一 LSTM 在 A100 與另一台 CPU 上的訓練時間差，全文沒有 L1 的 GPU 佔用數字。
3. CAORA 沒有 RAN 的 GPU 佔用量測：RAN 需求是正規化 RNTI 數的 Python 模擬。
4. Sionna Research Kit 論文是 2 頁示範稿，沒有每時槽時間或 GPU 佔用數字。
5. 「cuBB 最多用 50% GPU」的依據是單 cell、單 UE 的一張 nvidia-smi 圖，不是多組態結論。
6. GPU 利用率不隨流量等比例變（X5G）：用流量比例縮放利用率會低估底載。
7. Weaver 註腳的「每台 GH200 約 20 cells」引自 NVIDIA 的 Enhanced DU 部落格；該部落格內文沒有印出這個數字（可能只在圖 3，圖讀不到），內文的約 30% 是 TCO 試算中可給 AI 的時間假設。20 cells 的可靠出處是 Aerial Multicell Capacity 技術文件。
8. Weaver 附錄圖 12 用 162 PRB，評估組態寫 106 PRB（40 MHz），附錄內未說明；Weaver 的 40–85% 只涵蓋 LDPC，不是完整 L1。
9. Beaver 的 60% 是 Nsight 的 SM 運算吞吐百分比，不是 nvidia-smi 利用率，兩者不能直接比。
10. Kundu 2501.09007 的 40% 是 MIG 配額上限下的敘述；30–40% 是轉述 Aarna 產品，無引用。Kundu 2305.09588 的 85% 是引用他人。
11. Concordia 的 5G 評估流量是 LTE 軌跡放大的模擬；75% TTI 全閒是單一 LTE cell 一小時的空口資料，不是 CPU 閒置比例。
12. 名為 Savannah 的是 MobiCom '24 的 mmWave 基頻論文；「依負載增減核數」的 Agora 後續是 Hydra；vRAN 省能的是 RENC（NSDI '25）。AIRIC 為 JSAC 論文（arXiv 2311.04649）。
13. RENC：top 顯示的低利用率不代表可回收，執行緒忙輪詢、期限利用率接近 100%。拿 OS 層利用率當「閒置」會高估。
14. FlexRIC 對 OSC RIC 的 83% 是作者自評，且作者自己指出所用 E2 termination 映像效率差。
15. CLOUD-REF Table 5-3 的 GPU 伺服器是資訊性範例，該章容量未驗證；可當下限引用的是 Table 4-1。（與上一輪更正第 3、4 點一致。）
16. 發表狀態：Beaver、Weaver、Eunoia 檔上只印 arXiv；Kundu 兩篇檔上印 submitted to the IEEE（他人參考文獻把兩篇列為 IEEE Communications Magazine，本次未讀刊登版）；OREO、FlexApp、Tella 等、CUP4、Hydra（NSF PAR 版）檔上沒印刊登處。

### 未完整讀或取不到

| 來源 | 狀態 | 說明 |
|---|---|---|
| ETHOS（WiNTECH '25） | ✗ | dl.acm.org 403；無開放全文；後續下載被權限檢查擋下，未再試。內容未用 |
| Kelkar & Dick，SIGCOMM '21 demo | ✗ | ACM 403 |
| Tarver 等，OJCAS 2021 | ✗ | IEEE 502 |
| AI-on-RAN 白皮書、SoftBank orchestrator 白皮書本體 | ✗ | 只取得前端殼頁 |
| Aarna「30–40%」原始出處 | ✗ | 搜尋未找到 |
| Thieu 等 RIC benchmarking；OSC wiki RIC benchmarking；OREO 期刊版；"The Cost of Securing O-RAN"；OAI Helm chart 的 CU 資源值 | ✗ | 見附錄第三塊第五節 |
| "A framework for experimental dense vRAN deployments"；PRAN；RT-OPEX | ✗ | 見附錄第二塊第 5 節 |
| Intel vRAN Boost brief、builders.intel.com 六份、Qualcomm X100、Marvell OCTEON 10、ACG TCO、Red Hat 官方文件、ARC-OTA gNB 設定頁、srsRAN 硬體頁、Ericsson／Nokia／Mavenir sizing | ✗ | 403／404／逾時；封存站下載被權限管控拒絕後未再試。Red Hat 改讀 OKD 4.15 上游 |
| Fujitsu、Samsung、Ericsson、Supermicro／Dell、T-Mobile、Sionna 官方文件的 GPU RAN 數字 | 未搜尋 | 搜尋額度中斷；不代表這些來源沒有相關數字 |
| Weaver | ✓全（合併） | 正文由本組讀，附錄與參考文獻由乙組讀 |
| X5G、Villa 博士論文、SKT＆DOCOMO 2026、RANPerf、Aerial 26-2 多頁、ARC-OTA、AODT 1.4.1 | ◐ | 只讀相關段或關鍵字掃描，見附錄各塊清單 |
| CLOUD-REF v02.00、CADS v08.01、AAL-GAnP v13.00、WG7 HRD 兩份 | ◐ | CLOUD-REF 第 1–5 章；CADS §5.1、§5.3、§5.4.2–5.4.4；AAL-GAnP 第 7 章未讀；WG7 §2.1–2.2.3.2 |
| vrAIn 期刊版 p.12–14、會議版 §5.1–5.3 前半 | ◐ | 抽字亂序，只轉述 |
| 各部落格與白皮書的圖 | 圖讀不到 | 只讀到圖說、alt 文字與內文 |
| 控制器與 CPU 兩塊的多數來源 | ✓全（分讀） | 由下層分讀員整份讀；主讀者讀筆記並以程式比對引文，另抽查 5 張表 |



# 附錄　各塊的分塊小結、逐來源引文與分讀筆記（原樣收錄）


## 附錄 1乙　GPU 基頻論文

#### 逐來源引文（逐字；編號即 quotes.json 順序）


##### Weaver附錄（附錄 A.2／B.1／B.3／D.1／D.4／D.5／E／F、參考文獻 [42]；原文檔 2609.35276.txt）

- Q1：“Without an SM reservation (Fig. 12a), LDPC decoding bursts across all 48 SMs for ∼550 µs (SMU ∼100 %, GBU ∼65 %, ACU ∼40 %), after which the GPU sits idle for the remaining ∼450 µs.”
- Q2：“With a 16-SM reservation (Fig. 12b), the same work is spread over a longer interval: SMU stabilizes at ∼33 % for ∼820 µs”
- Q3：“Fig. 12 compares per-slot utilization on a 48-SM GPU (MCS 15, 162 PRBs) with and without SM reservation.”
- Q4：“Reducing the SM allocation by 3× (from 48 to 16 SMs) increases decoding latency by only 1.5× (∼550 µs to ∼820 µs)”
- Q5：“the P99 latency is checked against a conservative 800 µs RAN-slot decoding budget.”
- Q6：“The gNB runs 5G NR standalone (SA) on band n78 (3.5 GHz TDD) with 106 PRBs at 30 kHz subcarrier spacing (numerology 1), corresponding to a 40 MHz carrier.”
- Q7：“yielding a ∼20 % UL duty cycle. All experiments run on an NVIDIA DGX Spark with 48 SMs.”
- Q8：“We close this gap by replaying per-UE uplink channel measurements from the TRACTOR dataset [19] into OAI RFSIM’s channel model.”
- Q9：“traces are replayed with the original packet timing over a 600 s window; shorter UE traces are looped to ensure all four UEs remain active.”
- Q10：“Each site replays a TRACTOR-derived SM-reservation trace drawn independently at random from the trace pool”
- Q11：“consuming approximately 20 MB of GPU memory, for a total overhead of up to 320 MB.”
- Q12：“the key techniques remain applicable when the entire L1 stack is offloaded (that is supported by NVIDIA Aerial [39]); we will explore this once the corresponding hardware is available to us.”
- Q13：“Because RAN PHY processing is GPU-bound, the host CPU carries mostly lightweight control-plane signaling and has substantial idle capacity.”
- Q14：“Over the 6-minute window, spare compute fluctuates 80 times at the training-step timescale (2–8 s).”
- Q15：“Setting the minimum to 8 SMs ensures that even the lightest RAN workload can still be decoded within the RAN-slot deadline.”
- Q16：“ramp-down patience to 30 consecutive RAN slots (∼15 ms at 30 kHz SCS)”
- Q17：“Each UE runs a steady 800 kbps flow plus a 20 s burst at 3.6 Mbps”
- Q18：“Vendor specificity: SM-level partitioning relies on NVIDIA’s Green Context API”
- Q19：“NVIDIA. Enhanced DU Performance and Workload Consolidation for 5G/6G with NVIDIA Aerial CUDA-Accelerated RAN.”

##### Villa dApps（§3.1、§4.1、§4.2–4.5；原文檔 2512.06493.txt）

- Q20：“This work has been submitted to IEEE for possible publication.”
- Q21：“MIG, where the GPU is partitioned into a 4g.48gb instance dedicated to L1 and a 3g.48gb instance dedicated to the dApps”
- Q22：“MPS, where the dApps join the MPS server that L1 already uses for its own pipelines, so that their kernels run concurrently with L1 on the full GPU”
- Q23：“On both platforms, L1, L2, and the operating system run on separate sets of isolated cores”
- Q24：“All benchmarking experiments use a single connected UE generating 100 Mbps of UL User Datagram Protocol (UDP) target traffic.”
- Q25：“so that the three UL slots of each burst (slots 7, 8, and 9 of the DDDDDDSUUU pattern) take 703, 502, and 323 µs, respectively, and only the last one finds the GPU free of UL work.”
- Q26：“The dApp kernels themselves take the same time as with MIG or MPS, but they need to wait for the GPU.”
- Q27：“using an RU emulator with the Aerial test vectors of a fully loaded cell”
- Q28：“possibly because the GB10 has 48 streaming multiprocessors against the 132 of the H100”
- Q29：“MPS gives the lowest latency but no guaranteed isolation, as the dApp joins the MPS server of L1, although L1 reported no errors during subscriptions in our runs.”
- Q30：“The 15 µs added by MIG is consistent with the L1 instance having only 4 of the 8 copy engines of the GPU”

##### InterfO-RAN（首頁註記、§2、§4、§5.1–5.2、§6.3；原文檔 2507.23177.txt）

- Q31：“This paper has been accepted for publication on the Proc. of ACM MobiHoc 2025.”
- Q32：“the typical execution of the PHY layer in cuBB utilizes at most 50% of the GPU resources, leaving substantial computational capacity available for additional tasks”
- Q33：“Each Gigabyte server is equipped with a 24-core Intel Xeon Gold CPU, 96 GB of RAM”
- Q34：“GPU usage spikes to 21.2% (vs. 3.3% without InterfO-RAN), and the power rises to 82.73 W (vs. 61.79 W).”
- Q35：“In other phases, power remains similar, except in High Traffic conditions, where it increases from 63.83 W to 66.13 W and a higher standard deviation (1.77 vs. 0.67) when using InterfO-RAN.”
- Q36：“contributing approximately 85% of the overall computational complexity and processing demands in gNBs [14]”
- Q37：“In the No Traffic scenario, the UE remains connected to the gNB while exchanging minimal control information”

##### YinYangRAN（§I–III、§IV、§VI；原文檔 yinyangran.txt）

- Q38：“the GPU can keep the processing latency distribution well below 1 ms”
- Q39：“the minimum fraction of GPU SMs required to fulfil the target ranges all the way from 1% to 80% depending on the DU context.”
- Q40：“analyzing a commercial solution for GPU-accelerated 5G processing on a NVIDIA A100 GPU with 40 GB of RAM”
- Q41：“re-configuring a MIG partition in the target GPU takes 6.9 seconds, against the 0.266 seconds of re-allocating SM resources using MPS”
- Q42：“recorded at five-minute granularity in a few 4G and 5G RAN cells with Falcon [22] and 5GSniffer [23]”
- Q43：“RUs and UEs are simulated following real-world wireless load patterns like those presented in §III-C.”
- Q44：“with a time granularity δ = 1 second or higher”
- Q45：“the smallest partition in a 40GB NVIDIA A100 provides 1/7th of SMs and 5GB of memory”
- Q46：“It is worth noting that during the re-configuration process the GPU cannot run any task.”
- Q47：“We implemented two LPUs to execute (i) the GPU DU processor, and (ii) instances of Intel FlexRAN [30] on a CPU pool for fallback DU operation”
- Q48：“The plot depicts in blue the FEC processing latency of the DU under diverse GPU resource allocations”

##### Basaran ICC2025（摘要、§IV-B；原文檔 basaran_icc2025.txt）

- Q49：“wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction”
- Q50：“required only 5286 seconds to train on the GPU, compared to 6980 seconds on the CPU”
- Q51：“For this comparison, we used an Intel CPU with 10 cores running at 2.7 GHz and 64 GB of RAM, alongside an NVIDIA A100 GPU.”

##### Basaran XAI-on-RAN（§1、§4.2；原文檔 basaran_xai.txt）

- Q52：“GPU utilization during the inference window was around 63% (the rest is idle or waiting for next subframe).”
- Q53：“runs on the same NVIDIA A100 GPU that handles L1/L2 processing and AI tasks”
- Q54：“(we did not run it in the live loop, but timed it offline on similar inputs)”
- Q55：“GPU utilization was projected 86%”

##### DecodeX（§4；原文檔 2511.02952.txt）

- Q56：“equipped with four NVIDIA H200 NVL GPUs”
- Q57：“parallel decoding achieves up to 20× smaller latency than sequential decoding but with increased GPU utilization.”
- Q58：“Sequential processing maintains a nearly constant utilization regardless of UE count, while parallel execution scales utilization linearly with the number of active streams.”
- Q59：“with 10 UEs and 200 PRBs assigned, sequential processing assigns 20 PRBs per UE and decodes them sequentially”
- Q60：“We exclude Jetson AGX results from this comparison since its embedded-class CPU and GPU resources are not directly comparable to server-grade acceleration environments.”
- Q61：“GPUs exhibit highly dynamic power behavior that depends on kernel concurrency, memory access intensity, and streaming multiprocessor utilization”

##### RAN-LLM (Yet)（首頁註記、§II-D、§IV-C、§V-A；原文檔 2602.23722.txt）

- Q62：“Accepted to IEEE INFOCOM Workshops 2026 (6G AI-RAN 2026), Tokyo, Japan.”
- Q63：“each GH200 GPU (96GB) is partitioned into multiple hardware-isolated MIG instances.”
- Q64：“while the third node uses 2×3g.48GB, with one 3g.48GB slice reserved for Aerial low O-DU.”
- Q65：“thus NVIDIA Aerial low O-DU typically claims the full GPU and prevents co-scheduling an inference pod on the same device”
- Q66：“downlink throughput remains close to the 200 Mb/s target”
- Q67：“fixed MIG partitioning preserves both radio KPIs and timing-health proxies, supporting safe RAN+AI co-location in our configuration.”

##### Sionna RK（摘要、§II-B；原文檔 2505.15848.txt）

- Q68：“Powered by the NVIDIA Jetson AGX Orin, the platform leverages accelerated computing to deliver high throughput and real-time signal processing”
- Q69：“implementing a CUDA-accelerated LDPC decoder which seamlessly integrates into the OAI stack”
- Q70：“the unified memory architecture of the Jetson AGX Orin significantly reduces the overhead of copying data.”

##### Sionna RK 教學頁（ldpc_cuda 頁；原文檔 sionna_rk_ldpc_tutorial.txt）

- Q71：“The decoder stops when the maximum number of iterations is reached.”

##### CAORA（§VII-A、§VII-C；原文檔 2507.09124.txt）

- Q72：“we adopt the MIG 1g.5gb profile of the NVIDIA A100-SXM4-40GB GPU, which supports up to seven MIG instances”
- Q73：“RAN demand is derived from normalized RNTI counts, where temporal RNTI values are scaled linearly to the [0, 1] interval through min-max normalization.”
- Q74：“are then interpreted as the proportion of maximum available resources required by the demand”
- Q75：“was conducted using Python, leveraging the O-RAN 7.2x split [1]. We simulated realistic O-RAN infrastructure dynamics”
- Q76：“resources are modeled as Multi-Instance GPUs (MIGs) based on NVIDIA’s MIG technology [26]”
- Q77：“the SAC agent prioritizes RAN workloads by allocating around 80% of MIG instances”

##### X5G（首頁註記、§5.6；原文檔 2406.15935.txt）

- Q78：“This work has been accepted for publication on IEEE Transactions on Mobile Computing.”
- Q79：“the utilization (in blue) drops to nearly 10% when no UE is connected, and rises to approximately 50% during DL data traffic”
- Q80：“GPU utilization remains stable between 35% and 40%, respectively. The power draw (in orange) follows a similar trend, ranging from 129 to 132 W.”
- Q81：“these results apply to a single cell, but the resource requirements for multiple cells do not scale linearly. Each GH server can support up to 20 cells [17]”
- Q82：“a 1-minute UDP downlink iPerf data test targeting 50 Mbps”

##### Elango DVFS（§III、§IV-E、§V-C；原文檔 ngopera26_elango.txt）

- Q83：“stable UE connectivity requires a minimum of two dedicated cores each for uplink and downlink processing”
- Q84：“Each configuration is evaluated using a 120-second UDP downlink transfer at 50 Mbps target bitrate”
- Q85：“Energy efficiency ranges from 13.5 J/MB at GPU 765 MHz with CPU 2.4 GHz to 20.7 J/MB at GPU 1410 MHz with CPU 3.0 GHz.”
- Q86：“We studied only static frequencies with a single UE; dynamic transitions and multi-UE scenarios remain unexplored.”
- Q87：“(40 MHz, 30 kHz SCS)”

##### Six Times to Spare（§IV、§V；原文檔 2602.04652.txt）

- Q88：“0.064 ms, and 0.126 ms per codeword at I ∈ 4, 10, 20,”
- Q89：“corresponding to 5%, 13%, and 25% of the slot budget.”
- Q90：“near ∼ 30 W from an ∼ 11–12 W low-utilization baseline”
- Q91：“the measured speedups represent conservative lower bounds on accelerator performance”

##### DeepSig OCUDU CUDA（§VI-B、附錄 A；原文檔 2608.04338.txt）

- Q92：“with RU DL-late at or below 0.004% on every row and device utilization peaking at only 30%.”
- Q93：“The 50% host CPU average at six sectors—against a 21% GPU average—shows that this topology is bounded by host-side slot orchestration rather than by the accelerator.”
- Q94：“to roughly 49% and 69% respectively at nine sectors”
- Q95：“the 100 MHz 4L GPU mean remains ∼587 µs with LDPC still dominant”
- Q96：“This is an idealized resource-grid-boundary stress test”
- Q97：“Telemetry sampled scheduler, RU, CPU/RSS, and GPU metrics every 500 ms”
- Q98：“a fault this intermittent makes a clean row partly a selection over attempts rather than evidence of a steady state”

#### 可引用的數字範圍（都要連條件）

- **整個 Aerial L1、單 cell、nvidia-smi 利用率**：A100 上約 7%（無 UE）／25%（有 UE 無流量）／47–48%（上行高流量），為讀圖值，文字只說「最多 50%」；GH200 上接近 10%（無 UE）／35–40%（有 UE 閒置與上行測試）／約 50%（下行 50 Mbps）。功耗 A100 約 62–66 W、GH200 節點 129–132 W（是否僅 GPU 原文未明），幾乎不隨流量變。
- **只有 LDPC 上 GPU**：DGX Spark 48 SM、MCS 15、162 PRB，一個上行時槽內佔滿約 550 µs 後閒置約 450 µs；上行只佔 TDD 約 20%。A100 上守 1 ms 所需 SM 比例 1%–80%（依情境）。H200 上單獨 LDPC 核心利用率約 2%–17%（讀圖）。
- **隨 cell 數**：非 Aerial 的 OCUDU CUDA 後端在 GB10 上，1T1R 每加一個滿載 100 MHz sector 約多 10 個百分點（1→4 sector），4T4R 6 sector 平均 21%。
- **共用方式的代價**：時間切片使同卡另一工作每時槽多等約 0.3–0.7 ms；MPS 重配置 0.266 s、MIG 6.9 s。
- **配給量（非用量）**：Aerial 在 GH200 上被分到 3g.48GB 或 4g.48gb 的 MIG 片。
- **CPU**：Aerial＋OAI 在 A100 節點上固定綁 7 顆核（40 MHz、單 UE），上下行各至少 2 顆。

#### 廠商自述與獨立量測

- 作者含 NVIDIA 員工或以 NVIDIA 平台為主體：Villa 等 dApps（2512.06493）、X5G（首頁註明三位作者屬 NVIDIA）、Sionna RK、Six Times to Spare（Clemson＋NVIDIA）。DeepSig 論文為該公司自述。X5G 的「每台最多 20 cell」是引用 NVIDIA 文件。
- 學術單位自行量測：Weaver（愛丁堡大學、新加坡國立大學等；LDPC-only）、YinYangRAN（UC3M／IMDEA／NEC Labs Europe／i2CAT；NEC 為設備商但非 GPU 廠商）、DecodeX（Duke）、Yet 等（SUTD，平台為 Red Hat OpenShift）、Basaran 兩篇（TU Berlin／Fraunhofer HHI）、Elango 等與 InterfO-RAN（作者單位本次未逐一核對是否含 NVIDIA，引用前請看首頁）。
- 純建模：CAORA。

#### 本次讀到的範圍內未見的量測

- Aerial L1 實際使用的顯存（MiB／GB）：只見 MIG 配給量與 Weaver 的 context 開銷，未見用量。
- A40 或任何無 MIG 的 Ampere 工作站卡上的 GPU 基頻量測。
- 整個 Aerial L1 的 SM 佔用或時槽內利用率波形（Weaver 的時槽內波形只涵蓋 LDPC）。
- Aerial 的 GPU 利用率對 cell 數、頻寬、MCS、UE 數的掃描；秒級以下、以真實流量驅動的利用率時間序列（X5G 與 InterfO-RAN 是人為排定的分鐘級階梯）。
- 以 MPS 共用時 Aerial L1 自身延遲受影響的量測（Villa 等只報 dApp 側延遲與「L1 無錯誤」）。

#### 未完整讀清單

- **ETHOS**：未取得全文。試過 dl.acm.org/doi/pdf/10.1145/3737895.3768302（403，且此 DOI 後來查出不對）；OpenAlex 查到正確 DOI 10.1145/3737895.3768306，標示無機構典藏全文；ethos.rice.edu（無論文連結）；兩輪網頁搜尋未找到 arXiv／NSF PAR／作者頁 PDF。之後對 dl.acm.org 正確 DOI 與 web.archive.org 的下載指令被執行環境的權限檢查擋下，未再繞道。內容一句未用。
- Weaver：只讀附錄與參考文獻（依分工）。
- X5G（2406.15935）、Villa 博士論文（2601.19027）：只讀與 GPU 佔用相關的段落。
- Sionna RK 教學頁：LDPC_background 頁未讀，另兩頁未逐行讀。
- arXiv 2510.01533（NVIDIA AI Aerial）：只用關鍵詞掃過，未見利用率／功耗數字，未列入表。
- 各篇的參考文獻清單多數未逐條讀（Weaver 除外）。

#### 讀全文後發現與常見說法不符之處

1. **YinYangRAN 不是整個 Aerial L1 的佔用量測**：量的是經 BBDev 卸載的 LDPC（FEC）延遲，RU 與 UE 為模擬。「1%–80% SM」是 FEC 的需求範圍。
2. **Basaran ICC 2025 的「32%」不是共置效益也不是 RAN 佔用**：是同一個 LSTM 在 A100 與另一台 10 核 CPU 上的訓練時間差；全文沒有 L1 的 GPU 利用率。
3. **CAORA 沒有 RAN 的 GPU 佔用量測**：RAN 需求＝正規化 RNTI 數，整篇是 Python 模擬。
4. **Sionna Research Kit 論文沒有每時槽時間或 GPU 佔用數字**（2 頁示範稿）；線上教學頁讀到的部分也沒有。
5. **「cuBB 最多用 50% GPU」**的依據是單 cell、單 UE、A100 的一張 nvidia-smi 圖，不是多組態結論。
6. **GPU 利用率不隨流量等比例變**：X5G 中有 UE 但無流量仍 35–40%，下行 50 Mbps 才到約 50%；用流量比例縮放利用率會低估底載。
7. **Weaver 附錄內部不一致**：圖 12 用 162 PRB，評估組態寫 106 PRB（40 MHz）。
8. **RAN-LLM（Yet 等）與 Villa 等都沒有報 Aerial 的利用率或顯存用量**，只有 MIG 配給與時序健康指標。


## 附錄 1丙　GPU 基頻廠商頁面

#### 二、可引用的數字範圍（都要連條件一起寫）

1. **每 GPU 能撐的 cell 數（L1，100 MHz、4T4R、TDD、官方流量樣式）**〔技術文件〕：A100＋CX6 為 4 peak／8 avg；A100X 為 5／10；AX800 為 8／16；GH200（H100 級 GPU）24-1 為 20 avg、24-2 起 20 peak／20 avg；64T64R 在 GH200 為 6 peak；MGX ARC Pro（RTX PRO 4500）11 peak；DGX Spark 4 peak（Q40–Q43、Q52–Q54、Q66、Q67）。peak 與 average 的差別是 PRB 270 對 132、DL 1469 對 523 Mbps（Q49、Q50）。
2. **L1 所需 CPU 核**〔技術文件〕：Grace 上 4T4R 10 顆、64T64R 16 顆隔離核（另加 PTP）；x86 上 1＋6 顆隔離實體核＋部分共用核（Q44–Q46、Q55、Q56）。這是「L1 only」。
3. **與 AI 共存時的 cell 數**〔技術文件〕：GH200 開 MIG 時驗證 8 個 peak cell（25-1）；MIG 4g.48gb 跑 RAN＋3g.48gb 跑 LLM 時驗證到 11 個 cell（26-2）（Q62、Q69）。
4. **單 cell 的 GPU 利用率隨流量**〔論文，獨立量測〕：GH200、單 cell 4×4、單 UE：約 10%（無 UE）／35–40%（閒置、上行 10 Mbps）／約 50%（下行 50 Mbps）；功耗 129–132 W（Q131、Q132）。
5. **共用 GPU 時基頻的容忍度**〔論文，獨立量測〕：一半 SM 被佔時最多掉 7.3%；可用 SM 低於 20% 時明顯下降；128×32 MIMO、A100／V100（Q123、Q124）。
6. **「RAN 平均只用到約三分之一」**〔自述〕：one-third（NVIDIA 新聞稿 2024-11-12，Q1）、33%（部落格，Q9）、30%（部落格 2024-10-08 與圖 alt，Q23、Q14）、約 30% 時間可給 AI（部落格 2024-04-22 的 TCO 假設，Q17）。
7. **營運商側的負載形狀與分攤假設**〔營運商白皮書〕：舉例平均 PRB 利用率 15%；L1 運算量假設與 PRB 利用率線性；滿載時 L1:L2:其他＝50:30:20；流量日高夜低（Q99–Q101、Q103）。
8. **LDPC 核心函式**〔論文〕：GTX1660（24 SM）上 10 次迭代在 500 µs 目標內（Q114）。

#### 三、哪些是廠商自述、哪些是獨立量測

- **廠商／營運商自述（新聞稿、行銷部落格、聯盟白皮書）**：三分之一／33%／30% 的利用率說法、5 倍營收與 219% ROI、20 cells／GH200 的試驗敘述、36／18 個 64T64R cell 的平台規劃、AI-RAN Alliance 的使命文字。這些都沒有附量測方法。
- **廠商技術文件（有明確組態、可重現的測試條件，但仍是廠商自己測）**：Aerial 各版 Multicell Capacity、release notes、Limitations、MIG／MPS 設定、RANPerf 方法。
- **營運商白皮書（用了商用網資料，但關鍵係數是假設）**：SKT＋DOCOMO 的資源池分析與 MIG 重配試驗。
- **獨立量測（論文）**：X5G 的單 cell GPU 利用率時間序列；MegaStation 的 SM 佔用敏感度與尾端延遲；Ling & Cautereels 的 LDPC 延遲與功耗。

#### 四、本次讀到的範圍內未見的量測

- 多 cell（例如 20 cells／GH200）在真實或擬真流量下的 GPU 利用率、顯存用量時間序列：廠商頁面只給 cell 數與吞吐，本次讀到的範圍內未見利用率或顯存數值。
- 「三分之一／30%／33%」背後的量測方法、資源種類與統計期間：本次讀到的原始頁面內未見。
- A40 或 L40S 上的 Aerial L1 cell 容量：本次讀到的 Multicell Capacity 與 release notes 內未見（只有 A100、A100X、AX800、GH200、RTX PRO 4500、DGX Spark）；L40S 只在 FAQ 中作為 D-RAN 建議卡型出現，無 cell 數。
- cuPHY 每時槽實際處理時間的公布數值：RANPerf 頁給了延遲預算與量法，本次讀到的範圍內未見實測分佈數值。
- cuMAC 的 GPU 佔用：只見 cell 數（12、40）與 TFLOPS 複雜度估計，未見利用率。
- Sionna／Sionna RT 官方文件的 GPU 記憶體或時間量測：本次未及取得與閱讀。
- T-Mobile、Nokia anyRAN on NVIDIA、Fujitsu、Samsung、Ericsson、Supermicro／Dell 參考設計的 GPU RAN 利用率數字：本次只掃了 NVIDIA–Nokia 新聞稿（關鍵字掃描未見利用率數字），其餘未及搜尋。

#### 五、未完整讀清單

- Kelkar & Dick，SIGCOMM'21 demo：試過 https://dl.acm.org/doi/pdf/10.1145/3472716.3472864 （HTTP 403）；OpenAlex 查無開放全文連結。✗取不到。
- Tarver 等，IEEE OJCAS 2021：試過 https://ieeexplore.ieee.org/ielx7/8784029/9314963/09336349.pdf 與 https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9336349 （皆 HTTP 502）。✗取不到。
- AI-RAN Alliance 的 AI-on-RAN 等後續白皮書、SoftBank「AI-RAN Platform and Infrastructure Orchestrator」白皮書本體：https://ai-ran.org/publications/ 回傳的是前端殼頁（無內容），未取得。
- SK Telecom & NTT DOCOMO 白皮書：◐，未逐行讀的部分為 §1–§3.1、§3.2.2–§3.2.3 細節、§3.3.1–§3.3.3、§4。
- Aerial 26-2 文件：cuPHY Features、Running cuBB End-to-End、OAM Metrics、Troubleshooting、MGX ARC Pro／R750／Spark 安裝頁已下載但未讀或只做關鍵字掃描；RANPerf 與 GH 安裝頁為 ◐。
- ARC-OTA「Configure the Network Hardware」「Manual install」兩頁：只做關鍵字掃描。舊網址 .../developer_use_cases/oai.html 為 404。
- AODT 1.4.1 安裝頁：只讀 System Requirements 段。
- NVIDIA–Nokia 新聞稿（nvidianews.nvidia.com/news/nvidia-nokia-and-leading-telecom-operators-turn-networks-into-distributed-intelligence-platforms）：只做關鍵字掃描，未列入總表。
- Aarna「30–40%」說法的原始出處：搜尋一次未找到；EIN Presswire 該頁無此數字。
- 各部落格的圖（AI-RAN Goes Live 圖 1、Enhanced DU 圖 3、Bringing AI-RAN 圖 3）：是圖片，只讀到 HTML 的 alt 文字（另存為 *_figalt.txt）。
- 搜尋涵蓋度：中途搜尋工具額度中斷，Fujitsu、Samsung、Ericsson、Supermicro／Dell、T-Mobile、Sionna 等未及搜尋，本檔不代表這些來源沒有相關數字。

#### 六、逐來源引文（Qn；與 quotes.json 同序）



**NVIDIA 新聞稿 2024-11-12**（原文檔 nvidia_softbank_pr_20241113.txt）

- Q1: "Traditional telco networks are designed to handle peak loads and, on average, have used only one-third of that capacity. With the common computing capability provided by AI-RAN, it is expected that telcos now have the opportunity to monetize the remaining two-thirds capacity for AI inference services."
- Q2: "NVIDIA and SoftBank estimate that telco operators can earn roughly $5 in AI inference revenue from every $1 of capex it invests in new AI-RAN infrastructure.(1) Taking into account its opex and capex costs, SoftBank estimates it can achieve a return of up to 219% for every AI-RAN server it adds to its infrastructure.(2)"
- Q3: "(1) Results do not guarantee actual revenue at time of implementation."
- Q4: "Through an outdoor trial conducted in the Kanagawa prefecture, SoftBank demonstrated that its NVIDIA-accelerated AI-RAN solution has achieved carrier-grade 5G performance and was able to do so while using the network’s excess capacity to run AI inference workloads concurrently."
- Q5: "Because an AI-RAN solution needs to spin compute up or down dynamically based on demand and supply without compromising carrier-grade performance in real time"

**NVIDIA 部落格 AI-RAN Goes Live 2024-11-12**（原文檔 nvidia_blog_airan_goes_live.txt）

- Q6: "In this pilot, each GH200 server was able to process 20 5G cells using 100-MHz bandwidth, when used in RAN-only mode. For each cell, 1.3 Gbps of peak downlink performance was achieved in ideal conditions, and 816Mbps was demonstrated with carrier-grade availability in the outdoor deployment."
- Q7: "At the Fujisawa City trial, concurrent AI and RAN processing was successfully demonstrated over GH200 based on static allocation of resources between RAN and AI workloads (Figure 1)."
- Q8: "It is also possible to statically allocate a certain percentage of compute for RAN and AI, for example, 60% for RAN and 40% for AI instead of demand-based allocation."
- Q9: "The goal is to maximize capacity utilization. With AI-RAN, telcos can achieve almost 100% utilization compared to 33% capacity utilization for typical RAN-only networks. This is an increase of up to 3x while still catering to peak RAN loads, thanks to dynamic orchestration and prioritization policies."
- Q10: "It integrates with 20 radio units and a 5G core network and connects 100 mobile UEs."
- Q11: "This multi-tenancy can be either in time or space: dividing the resources based on time of day or based on percentage of compute."
- Q12: "In the AI-heavy scenario (Figure 4), we used a one-third RAN and two-third AI workload distribution:"
- Q13: "For an even comparison, this assumes the same number of 100-MHz 4T4R cells and 100% RAN-only workload across all platforms."

**NVIDIA 部落格 AI-RAN Goes Live 2024-11-12（圖 1 alt 文字）**（原文檔 nvidia_blog_airan_goes_live_figalt.txt）

- Q14: "A screenshot of SoftBank’s dashboard shows cluster GPU utilization at up to 100% with AI-RAN c compared to the 30% average utilization of traditional RAN-only."

**NVIDIA 部落格 Enhanced DU 2024-04-22**（原文檔 nvidia_blog_enhanced_du.txt）

- Q15: "Enhanced DU Performance and Workload Consolidation for 5G/6G with NVIDIA Aerial CUDA-Accelerated RAN"
- Q16: "Telco RAN infrastructure is significantly underused. With multi-tenant cloud infrastructure, telcos can drive the utilization higher with monetizable applications when there is spare capacity."
- Q17: "A 5-year TCO analysis, where the platform is available ~30% of the time for AI and considering typical GPU pricing per hour, delivers revenue that significantly offsets the platform cost."
- Q18: "Figure 3 shows the cell density gains for sMIMO configuration, 100 MHz 4T4R, with peak throughput performance with software optimizations over time on AX800 and then on the next-generation GH200."
- Q19: "Figure 2 shows that an MGX GH200 server platform hosts the accelerated L1 cuPHY and L2 MAC Scheduler cuMAC on the same GPU instance, with the CPU hosting the L2+ stack."
- Q20: "This improved spectral efficiency, measured across all UEs, is shown in Figure 8 for 20 cells of 100MHz 4T4R 4DL/2UL, each cell with 500 active UEs and 16 UE/TTI."
- Q21: "For example, for a 6-cell 100MHz 64T64R system, achieving SE gains of >2x would need ~240 cores (~8 x 32 core CPUs), requiring additional CPU servers."

**NVIDIA 部落格 Enhanced DU 2024-04-22（圖 3 alt 文字）**（原文檔 nvidia_blog_enhanced_du_figalt.txt）

- Q22: "Bar chart with trendline shows the cuPHY peak cell density improves to 20x performance in 2 years."

**NVIDIA 部落格 Bringing AI-RAN 2024-10-08**（原文檔 nvidia_blog_bringing_airan.txt）

- Q23: "Increase utilization of infrastructure by 2-3x compared to single-purpose base stations that are typically only 30% utilized today."
- Q24: "This is well-suited for the Aerial RAN Computer-1 platform as the RAN workload resource utilization varies over time of the day."
- Q25: "The AI workloads that are ephemeral and preemptable can usually fill up those under-used hours of the day, which maintains high utilization of the Aerial RAN Computer-1 platform."
- Q26: "For instance, half of a GB200 server could be allocated to RAN tasks and the other half to AI processing through Multi-instance GPU (MIG) technology at a single cell site."
- Q27: "RAN: ~36x 100 MHz 64T64R"
- Q28: "RAN: ~18x 100 MHz 64T64R"

**NVIDIA 部落格 Bringing AI-RAN 2024-10-08（圖 3 alt 文字）**（原文檔 nvidia_blog_bringing_airan_figalt.txt）

- Q29: "Image shows how the GB200NVL2 performs when supporting AI and RAN. AI and RAN vary with time of day and cell site activity."

**SoftBank 新聞稿 2024-11-13（L1／20 cells）**（原文檔 softbank_pr_20241113_03.txt）

- Q30: "SoftBank built the world's first outdoor testing environment that enables the baseband processing of 20 5G cells with a bandwidth of 100 MHz on a single server featuring the NVIDIA GH200 Grace Hopper Superchip in Fujisawa City, Kanagawa Prefecture. The 4.9 GHz frequency band was used for this outdoor test and a maximum communication capacity of approximately 1.3 Gbps per cell through a maximum of 4-layer MIMO (Multi-Input Multi-Output) was achieved."
- Q31: "In this test, SoftBank is conducting various trials using more than 100 terminals to confirm the RAN's stability and high connectivity, which are necessary for a carrier-grade service."
- Q32: "Based on confirmation by NVIDIA as of November 13, 2024."

**SoftBank 新聞稿 2024-11-13（AITRAS）**（原文檔 softbank_pr_20241113_aitras.txt）

- Q33: "SoftBank also developed an orchestrator that coordinates with the virtualization platform, which is expected to improve cost-effectiveness through operational efficiency and reduced power consumption by efficiently and dynamically allocating computing resources based on the unique application characteristics of AI and RAN."

**SoftBank 新聞稿 2024-11-13（orchestrator）**（原文檔 softbank_pr_20241113_05_orch.txt）

- Q34: "This bridges the gap between AI supply and demand and opens a multi-billion-dollar revenue opportunity for telcos worldwide for underutilized RAN infrastructure."
- Q35: "As a result, the platform can optimize performance based on real-time resource availability within the virtualized infrastructure."

**SoftBank 新聞稿 2025-03-03（Nokia）**（原文檔 softbank_pr_20250303_02.txt）

- Q36: "AITRAS Orchestrator monitors available CPU and GPU resources, optimizing the placement of RAN and AI workloads to maximize infrastructure efficiency."
- Q37: "Through the integration of AITRAS Orchestrator with Nokia's MantaRay NM, a new function has been added which utilizes vRAN's PM counters to predict future vRAN traffic demand."

**SoftBank 技術頁 2026-07-16**（原文檔 softbank_research_topics_224.txt）

- Q38: "In this environment, a single AITRAS server successfully processed 20 cells with a 100MHz 4T4R profile, demonstrating simultaneous video streaming across 100 devices, quadrupedal robots utilizing Large Language Models (LLMs), and AI applications for autonomous driving."
- Q39: "Additionally, as part of its efforts toward full AI-RAN commercial deployments, SoftBank is evaluating the NVIDIA Aerial RAN computer platforms, NVIDIA RTX PRO 4500 and NVIDIA RTX PRO 6000."

**Aerial 24-1 Multicell Capacity**（原文檔 aerial_24-1_multicell.txt）

- Q40: "BFP9: 20 4T4R avg cells"
- Q41: "BFP9: 4 4T4R peak / 8 4T4R avg cells"
- Q42: "BFP9: 5 4T4R peak cells / 10 4T4R avg cells"
- Q43: "BFP9: 8 4T4R peak cells / 16 4T4R avg cells"
- Q44: "10 additional isolated Grace cores for the other core-locked cuphycontroller threads"
- Q45: "6 aditional isolated physical x86 cores for the other core-locked cuphycontroller threads"
- Q46: "A fraction of a shared floating x86 core for non-core-locked cuphycontroller threads"
- Q47: "Stated performance achievement and CPU core count usage is for L1 workload only (additional non-L1 workloads in E2E setting may have an impact on the achieved performance and/or CPU core count usage)"
- Q48: "Performance achievement is measured by running L1 in steady-state traffic mode (e.g. impact of workloads such as cell reconfiguration on other cells is not captured)"
- Q49: "DL Throughput/cell | 1469.14 Mbps | 523.10 Mbps"
- Q50: "Max PxSCH PRB | 270 | 132"
- Q51: "UE/TTI/Cell | 6 per DL slot, 6 per UL slot"

**Aerial 24-2.1 Multicell Capacity**（原文檔 aerial_24-2.1_multicell.txt）

- Q52: "BFP9: 20 4T4R Peak cells / 20 4T4R average cells"

**Aerial 26-1 Multicell Capacity**（原文檔 aerial_26-1_multicell.txt）

- Q53: "BFP9: 20 4T4R Peak cells / 20 4T4R average cells"
- Q54: "BFP9: 6 64T64R Peak cells"
- Q55: "CPU core usage for multicell benchmark (core isolation needed on all cores):"
- Q56: "Above core count does not include allocation for PTP applications (phc2sys+ptp4l)"
- Q57: "Supports 500us L2 processing budget and 7 beam peak and average patterns as defined below using 100MHz:"

**Aerial Previous Releases（26-2 文件）**（原文檔 aerial_previous_releases.txt）

- Q58: "Achieved 20 Peak 4T4R cells orchestrated via K8s"
- Q59: "cuMAC-CP standalone test peak cell capacity increased from 8 cells to 12 cells of 100MHz 4T4R"
- Q60: "40x100MHz 4TR Ave Cells on GH200"
- Q61: "1x100MHz 64T64R Peak cell / 3x100MHz 64T64R average cells"
- Q62: "AI- RAN: Validated 8 peak cell performance with MIG enabled"
- Q63: "20 peak loaded 4T4R @ 100MHz"
- Q64: "Capacity also validated with more challenging traffic model"
- Q65: "8 UE OTA w/ 6 UE/TTI for > 8 hours"

**Aerial Latest Release (26-2)**（原文檔 aerial_latest_release.txt）

- Q66: "MGX ARC Pro - 11 Peak 4T4R cells"
- Q67: "4 Peak cells (in Daisy Chain configuration)"
- Q68: "1.46 Gbps DL and 210 Mbps UL TPUT per cell"

**Aerial 26-2 Limitations**（原文檔 aerial_latest_release_notes_limitations.txt）

- Q69: "When running cuBB 59c peak cell test on MIG 4g.48g and LLM on MIG 3g.48gb, the validation was done up to 11C."
- Q70: "If Aerial is configured for 4 cells and 3 cells are In-service with data running, reconfiguration of 1 cell (Out-of-Service) can take around 40ms to complete"

**Aerial 26-2 Overview**（原文檔 aerial_latest_overview.txt）

- Q71: "While MIG enables sandboxed operation and GPU utilization optimization, it is not necessary to run workloads such as (Aerial RAN + dApps)."
- Q72: "The CPU handles system orchestration and host-side control tasks, while the GPU accelerates compute-intensive L1 and L2 processing inline without the need for fixed function accelerators."

**Aerial 26-2 E2E gNodeB on MIG**（原文檔 aerial_latest_quickstart_guide_e2e_gnb_mig.txt）

- Q73: "The mps_sm_* values should not exceed the maximum SM for the MIG device used by cuBB container. In this example, the SM of the MIG4g.48gb device is 64, so the mps_sm_* values do not exceed this number."
- Q74: "mps_sm_pusch: 60"
- Q75: "mps_sm_pdsch: 62"
- Q76: "sudo -E nvidia-cuda-mps-control -d"

**Aerial 26-2 Installing Tools on Grace Hopper**（原文檔 aerial_latest_install_guide_installing_tools_gh.txt）

- Q77: "isolcpus=managed_irq,domain,4-64 nohz_full=4-64 rcu_nocbs=4-64"
- Q78: "default_hugepagesz=512M hugepagesz=512M hugepages=48"

**Aerial 26-2 Installation Guide（BOM）**（原文檔 aerial_latest_install_guide_index.txt）

- Q79: "Supports 96GB of HBM3"
- Q80: "72-core NVIDIA Grace CPU"
- Q81: "NVIDIA RTX PRO 4500 Blackwell GPU"

**Aerial 26-2 Software Manifest**（原文檔 aerial_latest_install_guide_software_manifest.txt）

- Q82: "Aerial support of Gigabyte E251-U70, NVIDIA AX800, A100X, A100, CX6-DX has reached End of Life (EOL)."

**Aerial 26-2 RANPerf Testbench**（原文檔 aerial_latest_ranperf_testbench_ranperf_testbench.txt）

- Q83: "RANPerf testbench supports seven channels and reference signals - PRACH, PDCCH, PUCCH, CSI-RS, PDSCH, PUSCH, SRS, and SSB - and benchmarks the cell capacity, latency, GPU power, GPU memory, and GPU temperature of the Aerial L1 GPU stack (cuPHY) under peak 5G NR traffic loading."
- Q84: "GPU SM (Streaming Multiprocessor) resources are soft partitioned across channels via NVIDIA MPS or CUDA Green Contexts with detailed per-channel controls."
- Q85: "a key benchmarking performance metric being the cell capacity which is defined as the maximum cell count where all enabled channels are 100% on-time"
- Q86: "The measurement results in this appendix should not be considered as RANPerf benchmarking KPIs of the particular platform."
- Q87: "Initiate your SM tuning process by setting the number of SMs for PUSCH and PDSCH, which are the most processing-intensive channels, to approximately equal to 80% and 60%, respectively, of the total number of available SMs"
- Q88: "In the power measurement mode, a single pattern is run --iterations times without interruption so that the GPU stays fully loaded while power is sampled."
- Q89: "The latency budget is used to determine whether a particular cell count passes or fails and is measured in µs; it does not impact how the workload runs on the GPU."
- Q90: "With the used MPS dynamic partitioning, an MPS context can use any number of SMs, up to a specified upper bound; there is no static assignment of SMs to an MPS context. In this way, higher overall GPU utilization is achieved."
- Q91: "As shown in the MPS vs. Green Context comparison table, MPS is the default GPU context mode used by RANPerf testbench."
- Q92: "This will also run nvidia-smi in a dedicated thread to measure the GPU status while the tests are running."
- Q93: "LDPC decoder: Uses a fixed number of 10 iterations"

**NVIDIA AI-RAN FAQ（March 2025）**（原文檔 nvidia_airan_faq_2025.txt）

- Q94: "1. Average infrastructure utilization is low leading to lower return on investment (ROI)."
- Q95: "A typical deployment of up to 20 cells of 4T4R would utilize one port (200G) for FH and one port (200G) for MH/BH and AI traffic."
- Q96: "Additionally, when the platform is underutilized for RAN, it can be used for running some AI, typically, AI inference functions."
- Q97: "For D-RAN, NVIDIA recommends MGX GH200 or MGX Grace C1 server with a PCIe attached GPU card such as L4 or L40S depending on 1) RAN capacity and coverage requirements and 2) AI and edge computing applications."

**SK Telecom & NTT DOCOMO 白皮書（March 2026）**（原文檔 docomo_vran_airan_wp_202603.txt）

- Q98: "A substantial portion of base station computing assets remain idle outside of peak periods, contributing to both capital and operational inefficiencies."
- Q99: "where the average PRB utilization is just 15%, and the probability of the majority of cells simultaneously reaching peak PRB utilization is low"
- Q100: "Computing resources for Layer 1 scale linearly with PRB utilization, while Layer 2 resources scale with the number of active UEs."
- Q101: "to be: Layer 1: 50%, Layer 2: 30%, Others (Layer 3, OAM, etc.): 20%."
- Q102: "When reconfiguring MIG instances, the existing MIG instances are removed and new MIG instances are created, and during this process, GPU usage is typically interrupted."
- Q103: "As expected, traffic stays relatively high during the daytime and drops significantly at night."
- Q104: "The test result conceptually validates the feasibility of supporting heterogeneous workloads on a single infrastructure using base station resources"

**ARC-OTA／Aerial Testbed 文件 Part 1**（原文檔 arcota_procure_hw.txt）

- Q105: "Procure all the hardware listed in the following BOM."
- Q106: "72-core NVIDIA Grace"
- Q107: "480GB LPDDR5X with ECC"
- Q108: "WNC 1220 (4T4R)"

**AODT 1.4.1 Installation**（原文檔 aodt_1.4.1_install.txt）

- Q109: "The frontend and backend can be deployed on a single GPU when used sequentially, or two GPUs when used concurrently."
- Q110: "1x frontend-capable GPU, 1x backend GPU"

**AODT v1.5.1 Installation**（原文檔 aodt_install_md.txt）

- Q111: "GPU-enabled Linux system required."
- Q112: "RTX 6000 Blackwell, NVIDIA GB10 Grace Blackwell Superchip, RTX 6000 Ada, L40, L40S"

**Aarna Networks 新聞稿 2024-07-16**（原文檔 aarna_einpresswire.txt）

- Q113: "Next, AMCOP monitors the utilization of RAN and dynamically allocates unused GPU cycles to machine learning applications."

**Ling & Cautereels（arXiv 2009.05534）**（原文檔 ling_ldpc_arxiv2009.05534.txt）

- Q114: "Nonetheless the low-latency decoders meet our eMBB decoding target of 500 μS at 10 iterations."
- Q115: "The layered GPU decoder was tested on a consumer grade mid-sized GTX1660 with TU116-400 chip with an observed a boost clock speed of 1995 MHz and a total of 24 SMs."
- Q116: "GPU power measurements were taken using the nvidia-smi utility. There is high base power of about 40 watts, and much smaller incremental power per SM."
- Q117: "On the GPU all SMs were engaged running the integer decoder whereas only half of the SMs could be engaged running the float decoder."
- Q118: "consumes nearly half of the total uplink processing cycles."

**MegaStation（NSDI 2025）**（原文檔 megastation_nsdi25.txt）

- Q119: "Proceedings of the 22nd USENIX Symposium on Networked Systems Design and Implementation."
- Q120: "192GB DRAM, and 1.92TB HDD. The load/store fabric uses routable PCIe [2], whose details are described in §2.4. We use NVIDIA V100 and A100 GPUs in the composable pool."
- Q121: "We use the Agora [65] traffic generator to emulate an RU (radio unit). It applies the Rayleigh fading channel and transmits time-domain IQ samples. Our experiments use 2048 subcarriers and consider different MIMO configurations."
- Q122: "the deadline requirements, with P9999 latency ranging from 1.2 to 3.6 ms for uplink frames, and 1.2 to 3.5 ms for downlink frames across different MIMO settings."
- Q123: "the baseband processing performance drops significantly if a GPU has less than 20.0% free SMs."
- Q124: "when half of the SMs are occupied, we observe up to 7.3% performance drop in all three cases."
- Q125: "The key reason is that GPUs employ a strict FCFS scheduling policy with a limited amount of hardware execution queues [55,105,106], providing little fairness guarantees."
- Q126: "8 RUs under the 128 × 64 MIMO setting on 6 GPUs with up to 4× higher throughput than other approaches."
- Q127: "Since a GPU does not expose any internal resource usage primitives at run-time, an executor is not a physical computing entity but a logical representation that describes its required resources."
- Q128: "The CPU one uses 60 cores, while we use a single V100 GPU in MegaStation."
- Q129: "We adjust the number of GPUs from 5 to 2 and back to 5 every 300 ms while measuring the throughput every 10 ms."

**X5G（arXiv 2406.15935v5）**（原文檔 x5g_arxiv.txt）

- Q130: "This work has been accepted for publication on IEEE Transactions on Mobile Computing."
- Q131: "We can see how the utilization (in blue) drops to nearly 10% when no UE is connected, and rises to approximately 50% during DL data traffic, reflecting the system’s computation demand. On the other hand, during idle periods and UL communication, GPU utilization remains stable between 35% and 40%, respectively."
- Q132: "The power draw (in orange) follows a similar trend, ranging from 129 to 132 W."
- Q133: "It is important to note that these results apply to a single cell, but the resource requirements for multiple cells do not scale linearly. Each GH server can support up to 20 cells [17] while maintaining a high-level of energy efficiency for RAN communications [44]."
- Q134: "Fig. 19: GPU utilization (blue) and power draw (orange) of the NVIDIA Grace Hopper server node during a one-hour window of the long-running stability experiment."
- Q135: "DL test, a 1-minute UDP downlink iPerf data test targeting 50 Mbps."
- Q136: "UL test, a 1-minute UDP uplink iPerf data test targeting 10 Mbps."
- Q137: "The cell configuration remains the same as in Section 5.5, utilizing the DDDDDDSUUU TDD pattern, a 4x4 MIMO setup with 4 DL layers and 1 UL layer."
- Q138: "The 8 ARC nodes that execute the containerized CU/DU workloads are deployed on Gigabyte E251-U70 servers with 24-core Intel Xeon Gold 6240R CPU and 96 GB of RAM."
- Q139: "Each GH combines a 72-core NVIDIA Grace CPU Superchip and an NVIDIA H100 Tensor Core GPU, linked through NVIDIA NVLink-C2C technology, which ensures seamless data sharing with up to 900 GB/s of bandwidth."
- Q140: "All experiments utilize a carrier frequency of 3.75 GHz with a bandwidth (β ) of 100 MHz."

**AI-RAN Alliance Vision and Mission White Paper**（原文檔 airan_alliance_wp_202412.txt）

- Q141: "Our mission is to maximize RAN asset utilization, generate new revenue streams, and drive the telecom industry's seamless and profitable transition toward 6G."
- Q142: "The goal is to increase the overall utilization of such platform infrastructure supporting the RAN workloads and open new monetization opportunities for running non-RAN AI applications on the same infrastructure."
- Q143: "Validating the multitenancy scenarios, where the non-RAN AI and RAN workloads can run side by side and maintain RAN service level agreements in all scenarios."


## 附錄 2　CPU 基頻

#### 0. 讀法與核對方式（先讀這段）

- 原文一律以 curl 下載 PDF／網頁後轉文字再讀；沒有用搜尋摘要或記憶補內容。
- 每份來源在本目錄有兩個文字檔：`<名>.txt`（pdftotext -layout，保留版面）與 `<名>.read.txt`（pdftotext 閱讀順序版）。雙欄論文在 -layout 版中左右欄會併在同一行，句子無法連續比對，所以**引文一律對 `.read.txt` 比對**，quotes.json 的 file 欄也指向 `.read.txt`。
- 分工：Concordia、RENC 兩份由本組主讀員從第 1 行讀到檔尾；其餘來源由四位分讀員各自從第 1 行讀到檔尾並寫成筆記（本檔附錄 A–D，原樣收錄），主讀員讀的是這些筆記與其中的逐字引文，沒有再把那些原文重讀一遍。核對欄以「✓全（主讀）」「✓全（分讀）」區分。
- 表中用英文雙引號括起的都是原文連續字串，全部列在 quotes.json，並用 verify.py 與 `.read.txt` 比對（結果見文末）。未加引號的數字是表格／圖軸讀值的轉述或自行換算，會註明。
- 發表狀態欄只寫檔案上印的字樣。


#### 2. 這一塊可引用的數字範圍（都要連條件一起引）

1. **尖峰所需核數的平均利用率（商用參考堆疊，獨立量測）**：≤42%（FlexRAN v20.02、Xeon Platinum 8168、純 CPU；UL only 3 cell／TDD 1 cell／TDD 2 cell 三種情境；Concordia §2.2 Fig. 4a）；有 FPGA 卸載 LDPC 時 46.6–58.7%（100 MHz TDD 1–3 cell、1.6 Gbps DL，Concordia Table 3）。
2. **TTI 級閒置比例（實網 LTE trace）**：單 cell 75% 的 TTI 完全閒置、3 cell 聚合後 20%；3 cell 聚合每 slot 流量 P99 為中位數的 10 倍以上（Concordia §1、§2.2）。另：兩個商用 LTE cell 中，流量低於尖峰 1% 的 50 ms 區間佔 50% 以上與 60–80%（RENC §3.1）；每 TTI 活躍 UE 中位數 1、P99 為 6（馬德里／法蘭克福／波士頓，CloudRIC §3）。
3. **商用級 100 MHz 4×4 DU 的即時核數**：1 cell 11 核、2 cell 13 核（Xeon 6338N 32 核、FlexRAN 22.03／22.11＋CapGemini、ACC100；RENC §8.1）；其中 PHY 訊號處理 4 核。Concordia（純 CPU、FlexRAN v20.02）：100 MHz×2 cell 12 核、20 MHz×7 cell 8 核（vRAN pool，另加 MAC 3 核等；逐格對應為推定）。
4. **廠商自述的滿載核數**：1→6 個 100 MHz 4T4R cell，Look-aside 9→16 核（利用率 12→36%）、Inline 固定 6 核（10→14%）（Dell）。開源 OAI：每個 100 MHz 4T4R gNB 8 個專用隔離核（OAI intensive，預印本）。
5. **各處理區塊佔比**：LDPC 解碼佔上行 60% 以上、佔上下行合計 50% 以上（Concordia §4.1，FlexRAN）；PHY 佔 gNB CPU 約 82%（ALARM，srsRAN 5G 單板電腦）；上行處理負載約為下行 2.5 倍（CloudIQ，OAI 5 MHz）；有 FPGA 時非卸載上行工作的核時是下行的 2.5 倍以上（Concordia §7）。
6. **佔用對 MCS／PRB／UE 數**：OAI LTE MCS 27 時 CPU 72／80／88%（25／50／100 PRB；Tran 2017）；srsRAN LTE 單 UE MCS 27、50 RB 約 51% 的一個核，4 UE 約 62%（Pramanik 2022）；srsLTE 所需核數 ≤25 PRB 為 1 核、100 PRB 為 6 核（JARS）；每 subframe 解碼時間在 SNR 20→15 dB、MCS 23 時 +52%（Bayesian INFOCOM 2021）。
7. **massive MIMO／mmWave 研究原型**：64×16、20 MHz 上行 26+2 核（Agora）；150×32、20 MHz 上行 71 核、下行 83 核（Hydra）；FR2 100 MHz 純軟體 SISO／2×2／4×4 需 4／5／21 核（Savannah）。
8. **跟隨流量與尖峰配置的差距**：可回收 70% 以上（低負載）到 0%／38%（最大平均負載，20 MHz／100 MHz；Concordia §6.1）；Hydra 四階段 100%→54%→80%→70%；JARS 30%→20% 的核；vrAIn 靜態需多 20% 以上 CPU；AIRIC 約 17%、最多 30%；CloudIQ 至少 22%（推估）。
9. **時間尺度**：毫秒／sub-ms（"The computation needed per TTI is highly variable, and can change from near-zero to maximum in consecutive TTIs"，RENC §2.1；Concordia §2.2；CloudRIC §3）；控制面尖峰在觸發後 21 ms 與 435 ms（RENC §7.2）；日夜尺度僅有論述與模型（Samsung、vrAIn §7、CloudIQ Fig. 4）。

#### 3. 廠商自述 vs 獨立量測

- **同儕審查、作者自量（非設備商產品自述）**：Concordia、RENC、Atlas、Slingshot（皆 Microsoft 研究部門為主，用 Intel FlexRAN；Microsoft 不是 FlexRAN 的供應者，但屬產業研究單位）；CloudRIC、Nuberu、vrAIn、Bayesian、AIRIC（NEC Labs Europe／UC3M／IMDEA／i2CAT 同一研究群）；Agora、Hydra、Savannah、JARS（Intel India 資助）、Tran 2017、Wang & Hu 2020、CloudIQ（Alcatel-Lucent Bell Labs 研究院）。
- **預印本（檔上只印 arXiv）**：OAI intensive（2605.22638）、ALARM（2609.24765）、Pramanik 等（2201.00673）。檔上未印刊登處：Hydra（NSF PAR 版）、O-RAN Experimentation Platform。
- **廠商自述**：Dell InfoHub（實驗室實測、模擬 RU／UE）、SUSE 部落格（方法未交代）、Intel／Aspire 白皮書（夥伴實驗室、只有相對降幅）、Samsung 白皮書（純 TCO 模型）。
- **論文內轉引、不可當該論文的量測引用**：vrAIn／Pramanik 的「為尖峰過度配置」問題陳述句（句尾引他人）；Hydra 的 75%（引 Concordia）；JARS 的 50%（引 Concordia）；Nuberu／AIRIC 的 40%、5x（一般 NFV 文獻）；vrAIn 的 22%（引 CloudIQ）；RENC 的「部署不調頻」（引 FlexRAN README 與廠商私下溝通）；Savannah 的 8 Gbps（引廠商規格）。
- **模型或模擬而非量測**：CloudIQ 22%、Samsung 30%、vrAIn 期刊版 §7（10–20%）、JARS §V-B（41%）、CloudRIC 的 x4–x128 與 Industry-std 基線、Savannah 的 20 instance。

#### 4. 本次讀到的範圍內未見的量測

- 商用營運中 5G vDU 伺服器的 CPU 利用率時間序列（逐 TTI 或逐秒，跨日）。讀到的 TTI 級實網資料都是「空口排程／流量」trace（Concordia、RENC、CloudRIC），不是 CPU 佔用；CPU 佔用都是在實驗床上以模擬或放大的流量量得。
- 5G NR 實網 cell 的 TTI 級流量對應到 FlexRAN 類堆疊 CPU 佔用的直接量測（Concordia 明言用 LTE trace 放大模擬；RENC 指出大規模 sub-second trace 未公開）。
- O-CU（CU-CP／CU-UP）與近即時 RIC 的 CPU 佔用隨流量變動的量測（本塊來源只有 Intel／Aspire 的相對降幅與「CU 較線性」的定性句、Dell 的 DU 數字）。
- 100 MHz、massive MIMO（如 64T64R）商用 DU 的核數與利用率實測（讀到的是研究原型 Agora／Hydra 與 Samsung 的模型假設）。
- 多 cell pooling gain 在商用堆疊上的實測值（Concordia 給 3 cell 聚合的閒置比例與 √n 論證；Samsung 30% 為模型；CloudIQ 22% 為推估）。
- 固定配置下「閒置核數／閒置比例」以日為尺度的實測（日夜差異只有論述、模型或合成流量）。

#### 5. 未完整讀清單

- **A framework for experimental dense vRAN deployments**（Beurdouche、Knopp）：✗取不到。試過 https://dl.acm.org/doi/pdf/10.1145/3831662.3844162 （含 ?download=true，皆回 HTML）、arXiv API 標題與作者查詢、HAL API、OpenAlex（無典藏全文）、EURECOM 出版品搜尋頁。只有 Crossref 書目，內容未讀、未引用。
- **vrAIn 期刊版** p.12–14（§5.2 末、§6、§7.1 開頭）：文字抽取為逐字元亂序，僅能轉述大意，未引逐字句（◐部）。
- **vrAIn 會議版** §5.1–5.3 前半：抽字逐字母斷行，可讀但只引了兩句已比對通過的句子。
- **Dell、SUSE 網頁**：圖與截圖內的數字未進文字檔，只讀了正文與表格文字。
- **Concordia** 的圖（Fig. 3、4、8 等）只讀得到正文敘述與圖內表格文字；Fig. 4a、Table 2 的逐格對應是依文字順序推定。
- 搜尋中見到但沒有取得原文、因此未列入的：一篇被搜尋結果稱為「Aquifer」的 vRAN CPU 回收系統（僅見於搜尋結果摘要，原文出處未找到，內容未採用；arXiv API 當時回 503）；PRAN（HotNets 2014）、RT-OPEX（CoNEXT 2016）、Rost 等的 complexity–rate tradeoff（只在他人參考文獻中見到，未下載）。arXiv 1503.03366（Suryaprakash、Rost、Fettweis 的成本模型）已下載但與 CPU 量測無關，未讀未列（檔已刪）。
- Concordia 的 Microsoft Research 官方 PDF 連結未用（先前紀錄為 403）；本次讀的是 https://cs538.github.io/readings/foukas21.pdf（檔上印 ACM 版權列與 DOI）。

#### 6. 各來源下載網址

- Concordia：https://cs538.github.io/readings/foukas21.pdf
- RENC：https://www.usenix.org/system/files/nsdi25-kalia.pdf
- CloudRIC：https://dspace.networks.imdea.org/bitstream/20.500.12761/1795/1/mobicom24-final428_authors_v.pdf （zenodo.org/records/10721108 回 403）
- Nuberu：https://www.recercat.cat/bitstream/handle/2072/531521/2022-garciaaviles-mobicom-nuberu.pdf?sequence=1
- vrAIn 會議版：https://e-archivo.uc3m.es/bitstreams/35ac7a4e-df9e-46c9-bfd9-92a726fbf968/download （core.ac.uk 回 HTML）
- vrAIn 期刊版：https://e-archivo.uc3m.es/bitstream/handle/10016/31831/vrain_IEEE_2020_ps.pdf?sequence=2
- Bayesian INFOCOM 2021：https://e-archivo.uc3m.es/bitstreams/14fe35c9-6b7b-479a-98c6-c174f2a13e02/download （zenodo.org/records/4966637 回 403）
- AIRIC：https://arxiv.org/pdf/2311.04649
- O-RAN Experimentation Platform：https://jaayala.github.io/papers/23_comm_mag.pdf
- Agora：https://par.nsf.gov/servlets/purl/10320275 （yecl.org 回 HTML）
- Hydra：https://par.nsf.gov/servlets/purl/10436968
- Savannah：https://par.nsf.gov/servlets/purl/10554446
- Atlas：https://par.nsf.gov/servlets/purl/10467036
- Slingshot：https://utns.cs.utexas.edu/assets/papers/slingshot-sigcomm23.pdf
- OAI intensive：https://arxiv.org/pdf/2605.22638 ；ALARM：https://arxiv.org/pdf/2609.24765 ；Pramanik 等：https://arxiv.org/pdf/2201.00673 ；Tran 等：https://arxiv.org/pdf/1706.06251
- Wang & Hu（ISPASS 2020）：https://par.nsf.gov/servlets/purl/10252985
- CloudIQ：https://web.archive.org/web/2020id_/https://amplab.cs.berkeley.edu/wp-content/uploads/2012/08/cloudIQ.pdf
- JARS：https://web.archive.org/web/2023id_/https://newslab.iith.ac.in/files/conference/JARS.pdf
- Dell：https://www.dell.com/en-us/infohub/articles/5g-disaggregated-ran-performance-benchmarking-insights-1
- SUSE：https://www.suse.com/c/deploying-intel-flexran-on-the-suse-adaptive-telco-infrastructure-platform/
- Intel／Aspire：https://builders.intel.com/docs/networkbuilders/determining-the-right-hardware-for-open-ran-deployment-1662751132.pdf
- Samsung：https://images.samsung.com/is/content/samsung/assets/global/business/networks/insights/white-papers/vran-value-proposition-and-cost-modeling/vRAN-Value-Proposition-and-Cost-Modeling-Whitepaper.pdf

#### 7. 逐來源引文（Concordia、RENC；主讀員）

以下每行一句逐字引文，其餘來源的逐來源引文見附錄 A–D。

- [Concordia] "more than 50% of the CPU cycles in typical vRAN settings still remain unused"
- [Concordia] "reclaims more than 70% of idle CPU cycles without affecting the RAN performance"
- [Concordia] "Virtualized BBUs running these algorithms can consume more than 60% of the overall required compute resources of the vRAN"
- [Concordia] "RAN pool with 3 cells and show that the median traffic volume per slot is 0.2KB. The 99th percentile traffic volume per slot is 2.5 KB, which is more than 10× larger than the median"
- [Concordia] "As one needs to provision the RAN pool compute capacity for the peak traffic, the pool will be substantially underutilized for most of the time"
- [Concordia] "more than 50% of the CPU cores assigned to the RAN pool being left unutilized even at the peak cell traffic, due to the difference in the"
- [Concordia] "a standard practice is to isolate the RAN from other workloads as much as possible by dedicating cores (c.f. [21, 74]) and effectively waste idle CPU cycles"
- [Concordia] "We see that the changes in the traffic size happen at a millisecond time scale. Moreover, a single cell is completely idle 75% of the TTI slots. If a vRAN pool aggregates 3 cells, it is only idle 20% of the TTI slots"
- [Concordia] "for a 10s snippet of an 1 hour uplink traffic trace captured during rush hour (around 12pm) from three neighboring LTE cells in the area around the central train station of Cambridge UK, using the Falcon sniffer"
- [Concordia] "If we provision the vRAN pool compute capacity for peak traffic, it will be substantially underused most of the time"
- [Concordia] "As shown in Fig 4a, the average utilization of the required cores for any of the scenarios under study is at most 42%"
- [Concordia] "For each case we measure the CPU utilization and the minimum number of CPU cores required to process the peak traffic"
- [Concordia] "though most of today’s deployments run on completely isolated servers"
- [Concordia] "If the queue is empty, a worker thread can choose to either busy wait to minimize the latency (leading to 100% core utilization) or to yield, allowing other workloads to run"
- [Concordia] "it is the most expensive task and can consume more than 60% of the total uplink processing time and more than 50% of the total processing time (both uplink and downlink)"
- [Concordia] "we do not have access to realistic traffic patterns from real 5G cells and therefore we rely on emulated traces"
- [Concordia] "we deploy our vRAN on the first NUMA node of a 48-core server (Intel Xeon Platinum 8168 @ 2.7GHz) running Ubuntu Linux 18.04, with hyper-threading disabled"
- [Concordia] "We use the Linux isolcpus boot kernel parameter to dedicate 1 CPU core for the thread that maintains the time of the vRAN and periodically runs the Concordia scheduler and 3 CPU cores for the tasks of the MAC layer. Finally, we use a single core for OS management tasks"
- [Concordia] "Concordia can reclaim more than 70% of the CPU cores for low cell traffic loads both for 20MHz and 100MHz cell configurations. The percentage drops to 0% and 38% correspondingly for cells operating at the max allowed average load"
- [Concordia] "Table 2: Cell configuration and minimum number of CPU cores required for evaluation of Section 6.1"
- [Concordia] "the vRAN traffic burstiness could not be captured by observing the past utilization of the vRAN pool cores"
- [Concordia] "utilization still remains below 60% in all cases. This underutilization of the cores even at peak capacity happens for two main reasons"
- [Concordia] "Table 3: vRAN pool CPU requirements for 100MHz TDD cell configuration (1.6Gbps DL, 150Mbps UL per cell) and FPGA LDPC acceleration"
- [Concordia] "the average total pool CPU core time spent on the non-offloaded uplink processing tasks is more than 2.5 times higher than the downlink, even though the downlink traffic volume is an order of magnitude higher"
- [Concordia] "The total overhead of the WCET predictions grows from 4 𝜇s for 1 cell to 24 𝜇s for 7 cells"
- [Concordia] "the runtime of a RAN task (and thus its WCET) can vary significantly depending on several tens of input parameters"
- [RENC] "today’s vRAN deployments disable these optimizations and instead maintain the CPU at a consistently high frequency regardless of the traffic"
- [RENC] "The central challenge for CPU energy saving in vRANs is the high variability in CPU load at sub-ms timescales. A sequence of TTIs that need few CPU cycles may be followed by a TTI with the maximum load"
- [RENC] "The computation needed per TTI is highly variable, and can change from near-zero to maximum in consecutive TTIs"
- [RENC] "Today’s vRAN servers also run at a CPU capacity sufficient to handle the maximum traffic at all times, frequently wasting energy"
- [RENC] "Although large-scale traces of cell site traffic at sub-second granularity are not publicly available today, several studies provide evidence for this"
- [RENC] "In cell #1, over 50% of the 50 ms intervals have less than 1% of the peak traffic; such periods reach 60–80% in cell #2"
- [RENC] "we collected TTI-level traces from two commercial LTE cells, using the Falcon LTE sniffer"
- [RENC] "Our DU uses 13 realtime CPU cores for the two-cell configuration, and 11 for the one-cell configuration"
- [RENC] "We did not design these configurations for RENC, but rather used the default stable configurations created over months with the vendors’ help"
- [RENC] "with two 5G 100 MHz 4x4 cells and nine commercial 5G UEs"
- [RENC] "a vRAN being a realtime system creates a non-negligible amount of CPU activity even when idle. Our vRAN’s realtime threads run every TTI"
- [RENC] "simply running coarse-grained tool like top always shows <9% and <27% or the MAC-to-PHY and MAC scheduler threads, respectively, but their actual TTI deadline utilization without RENC reaches 100% and 92%, respectively"
- [RENC] "In the DU that we use (Section 8), five out of the seven types of realtime DU threads follow this pattern"
- [RENC] "In our DU, the PHY layer threads fall in this category, likely because of the PHY’s high compute and efficiency requirements"
- [RENC] "the DU’s control plane processing (e.g., UE attachments) can also be a source of sudden bursts of compute load"
- [RENC] "attachment-related spike happens 21 ms after the random access control message. The detachment related dip happens 435 ms after the corresponding control message"
- [RENC] "Figure 8 shows that that enabling C1 states reduces CPU power from 131 W to 119 W, and server power from 242 W to 225 W"
- [RENC] "In our DU, these are only FlexRAN’s PHY signal processing threads (which run on four of 11 cores in our DU, Section 8), whose deadline is three TTIs"
- [RENC] "The small size of our testbeds is a limitation of our work"
- [RENC] "Xeon 6338N CPU (32c), 8 ×32 GB DDR4 DIMMs"
- [RENC] "This thread’s processing is largely independent of the traffic load"
- [RENC] "Our cells can achieve 30 Mbps uplink and 500 Mbps downlink TCP throughput"


---

### 附錄 A（分讀員筆記原樣收錄）：Nuberu／vrAIn 會議版／Bayesian／AIRIC／O-RAN 資料集

##### notes_A — RAN 基頻運算佔用與其隨流量／通道變動（五份來源）

閱讀範圍：五個 `.read.txt` 均以 Read 工具從第 1 行讀到檔尾（含參考文獻）。
引文格式：每行 `Q: "..."` 為英文逐字原句（皆已列入 quotes_A.json 並通過 verify.py）。括號內為節號／圖表編號。
共同注意：五份全部出自同一研究群（NEC Laboratories Europe／UC3M／i2CAT），軟體堆疊全部是 srsLTE／srsRAN（4G LTE），USRP B210 軟體無線電，10 MHz、單一 UE 模擬聚合負載。**沒有任何一份是商用 5G 基地台或營運網路的 CPU 量測。**

---

###### 1. Nuberu（nuberu.read.txt）

####### 1.1 發表狀態（照檔案所印）
- Q: "In The 27th Annual International Conference on Mobile Computing and Networking (ACM MobiCom '21), October 25-29, 2021, New Orleans, LA, USA."
- 檔上另印 ACM 版權聲明與 DOI https://doi.org/10.1145/3447993.3483266、「13 pages」。未印 postprint／arXiv 字樣。

####### 1.2 硬體與組態
- 評估平台（§5）：Q: "we use an off-the-shelf Intel(R) Xeon(R) CPU D-1528 server with six x86 cores @ 1.90GHz, and Linux containers to host vDU instances"；關閉 hyper-threading、5 核給 vDU、1 核留給 OS。
- 無硬體加速：Q: "To focus on harsh computing environments, we do not use any hardware acceleration."
- 動機實驗（§1.1，Fig. 3）：兩個 vanilla srsRAN vDU，Q: "each one associated with one user implemented with srsUE and virtualized over Linux containers sharing 5 Intel Xeon x86 cores @ 1.9GHz"
- 診斷實驗（§3，Fig. 9）：Q: "processing downlink and uplink traffic over one Intel i7 core in a 10-MHz band"（srsRAN 基準 vDU；i7 型號未寫）。
- Fig. 4 用的是 Intel FlexRAN 的公開 FEC 函式庫（非完整 FlexRAN 堆疊）：Q: "shows the time required by FlexRAN to successfully decode 4-Kbyte transport blocks modulated with 64QAM, encoded with LDPC and 1/3 code rate"（專用一顆 CPU 核、SNR 10–30 dB；圖軸 Decoding time 0–1.0 ms，內文未給數值）。
- 多 vDU 競爭（§5.5）：干擾 vDU 為合成工作，Q: "generate DU jobs with a duration that follows a normal distribution with average 1 ms and standard deviation 0.25 ms"
- 天線：內文未明示（srsRAN 預設；文中未出現 MIMO 組態）。cell 數：每 vDU 一個；UE：每 vDU 一個 srsUE。

####### 1.3 量到的佔用數字與條件
- 各 PHY 工作的 CPU 時間（§3，Fig. 9 下半；負載 25/50/75/100%、SNR 9/16/23/30 dB；中位數時間）：
  - Q: "First, processing PDSCH and (especially) PUSCH are the two tasks that consume CPU time the most"
  - Q: "the time required to process PDSCH and PUSCH highly depends on the context; that is, on the SNR—and so on the mobility patterns of the users, and on the load—and hence on the users behavior"
  - 注意：Fig. 9 的具體毫秒／微秒數值只在圖上，內文沒有寫出數字，不可引數值。
- 截止時間（§3 Timing constraints）：Q: "Violating this deadline prevents timely delivery of DL SFs and, as a result, loss of synchronization and connectivity between the DU and its users"
- 高 SNR 是運算最壞情況（§5.4）：Q: "We now characterize empirically the network capacity region of one vDU under high SNR regimes, which generate the highest computational load and are a worst case."
- 共享時基準管線崩潰（§5.5，Fig. 23；0–10 個競爭 vDU）：Q: "UL performance collapses when it competes with more than 1 vDU, and DL throughput only reaches 27% with 2 competing vDUs and < 5% with a higher amount of competitors"
- 本文**沒有**報告「CPU 利用率百分比」或「閒置比例」；量的是每工作 CPU 時間與運算不足時的吞吐量。

####### 1.4 隨時間／流量如何變
- Q: "the most compute-intensive tasks also depend on the context, that is, on the data load (rate of TBs to decode/encode) and on the mobility patterns of the users (signal quality)"
- Q: "which can induce very quick fluctuations in the demand for computing resources"
- Q: "vDU 1 occasionally suffers from CPU resource deficit when vDU 2 produces a peak in demand"（§1.1）
- Q: "due to the computing fluctuations inherent to wireless dynamics and resource contention in shared computing infrastructure, the price to migrate from dedicated to shared platforms may be too high"（Abstract）

####### 1.5 「為最壞情況預留」相關句
- Q: "namely, dedicated hardware acceleration and over-dimensioning, diminish the very reasons that make virtualization appealing for the RAN in the first place: flexibility and cost-efficiency"（§1.1；作者稱這是 Q: "The obvious solutions applied today in the market"，引 [7, 18, 33] 廠商白皮書）
- Q: "Obviously, when we have dedicated and over-dimensioned computing capacity"（§5.4，指 k=1 的專用核情境）
- Q: "research has shown that shared platforms require 5x more resources than dedicated platforms to attain similar performance guarantees in real mobile networks"（§1.1；**引用 [25] Marquez et al., TNSM 2019，講的是 network slicing 資源，不是本文量測**）
- Q: "research has shown that resource contention in shared computing infrastructure, even when placing virtual functions on separate cores, may lead to up to 40% of performance degradation compared to dedicated platforms"（§1；**引用 [24, 39]，一般 NFV，非 RAN 量測**）

####### 1.6 能證明／不能證明
- 能證明：(a) 軟體 vDU 的 PUSCH/PDSCH 處理時間隨負載與 SNR 明顯變動，其他工作近乎常數；(b) 運算暫時不足會造成失步而非平滑降級；(c) 業界以專用加速與過度配置應對（作者陳述＋引用）。
- 不能證明：沒有閒置比例或利用率時間序列；LTE 式 1 ms TTI、10 MHz、srsRAN、SDR、單 UE；競爭 vDU 為合成常態分佈工作；Fig. 9 數值未入內文；Fig. 4 僅 FEC 函式庫單一 TB 解碼。
- 另：作者自己指出 vrAIn 類控制器的時間尺度：Q: "propose machine-learning-based controllers to optimize the allocation of radio and computing resources at long timescales (seconds)"（§6）。

####### 1.7 自量 vs 引用
- 自量：Fig. 3、Fig. 4、Fig. 9、§5 全部結果（27%、<5% 等）。
- 引用：40%（[24, 39]）、5x（[25]）、「市場上用專用加速與 over-dimensioning」（[7, 18, 33]）。

---

###### 2. vrAIn（vrain_mobicom19.read.txt）

####### 2.1 發表狀態（照檔案所印）
- Q: "This is a postprint version of the following published document:"
- Q: "In The 25th Annual International Conference on Mobile Computing and Networking (MobiCom '19), October 21-25, 2019, Los Cabos, Mexico. New York: ACM, 2019. Pp. 16."
- DOI: https://doi.org/10.1145/3300061.3345431。
- 讀檔注意：§5.1–§5.3 前半（約第 1587–6050 行）抽字結果為逐字母斷行且缺 fi/ff 連字，可讀但引用風險高；下面只引了其中兩句已驗證通過的。

####### 2.2 硬體與組態
- Q: "a 2-core i7-5600U @ 2.60GHz compute node or (ii) a 4-core i7-8650U @ 1.90GHz compute node"（§4；Turbo Boost 與 hyper-threading 關閉）
- Q: "an open-source LTE stack, over an i7-5600U CPU core @ 2.60GHz as BBU and a software-defined radio (SDR) USRP as RRU radio front-end"（§1 動機實驗；srsLTE、USRP B210）
- Q: "we configure the vRAPs with SISO and 10 MHz bandwidth"（§4）
- Q: "We use a single UE transmitting aggregated load (from several users)"（§4 註腳 9）
- 負載產生：Q: "Poisson-generated UDP traffic with fixed mean and fixed power for 60 seconds"（§4.3 Scenario 1；負載 1–100%、平均 SNR 10–40 dB）
- 只評估上行（§4.2）；Docker + CFS quota 做 CPU 時間份額控制；cell 數 1–2 個 vRAP。

####### 2.3 量到的佔用數字與條件
- 單一 vRAP 上限：Q: "each of our vRAP prototypes requires one full CPU core at most"（§5.2；SISO 10 MHz LTE、srsLTE、i7 筆電級核心）
- Fig. 2（§1；SISO 10 MHz、上行滿載、高 SNR；x 軸 CPU time allocation 40–70%、y 軸 MCS 0–18）：Q: "higher modulation levels achieve higher performance, which in turn require larger allocations of computing resources"
- PHY 佔比（§2.1，**引用 [44]**）：Q: "PHY (de)modulation/(de)coding operations consume most of the CPU cycles of the stack"
- srsLTE 內部（§4，引 [9]）：Q: "Every 1-ms subframe is assigned to an idle PHY DSP worker, which executes a pipeline that consumes most of the CPU budget of the whole stack"；Q: "the HARQ process imposes a latency deadline of 3 ms (3 pipeline stages)"
- 靜態配置 vs 動態（§5.2，Fig. 16）：靜態 CPU 政策 Q: "only match vrAIn's performance when the full pool of computing resources are allocated (with >20% more CPU usage over our approach)"
- 摘要：Q: "it provides savings in computational capacity of up to 30% over CPU-unaware methods"
- 本文沒有逐 subframe 解碼時間數字，也沒有閒置比例；量的是「CPU 時間份額 × MCS → 吞吐／解碼錯誤」。

####### 2.4 隨時間／流量如何變
- Q: "the system behavior shown in Fig. 2 substantially varies with the context (SNR, load) and the platform pooling computing resources"（§1，Fig. 3–4）
- Q: "SNR and traffic load are the contextual features that have most impact on the performance of a vRAP"（§3.2）
- Q: "it is well known that scheduling users with higher MCS incur in higher instantaneous computational load"（§1；引 [1]）
- 控制時間尺度：Q: "the time between two stages takes 20 seconds"（§4.3；資源管理器每 20 s 決策一次，非逐 TTI）
- Q: "we note that vrAIn reduces the MCS upper bound allowed to the vRAPs in moments of particularly high aggregate demand to ensure no decoding errors due to CPU capacity deficit"（§5.3，Fig. 18）
- Q: "as it is blind to the computing capacity, it employs overly high MCSs under situations of CPU deficit, and thus sacrifices roughly 25% of throughput w.r.t. vrAIn"（§5.3）

####### 2.5 「為尖峰預留」最直接的句子
- Q: "computing resources are inefficiently pooled since most implementations over-dimension computational capacity to cope with peak demands in real-time workloads"（§1；**句尾引 [1, 26]，是引用性陳述，非本文量測**）
- Q: "substantial cost savings can be expected by dynamically adapting the allocation of resources to the temporal variations of the demand across vRAPs"（§1；引 [2, 8]）
- Q: "There is nonetheless limited hands-on understanding on the computational behavior of vRAPs and the relationship between radio and computing resource dynamics."（§1）
- Q: "leading to savings of 10-15% in capital expenditure per square kilometer and 22% in CPU usage"（§1；**引 [2, 32]，即 CloudIQ 等，非本文量測**）

####### 2.6 能證明／不能證明
- 能證明：所需 CPU 份額隨 MCS、SNR、負載與平台非線性變化；合成高變動情境下，靜態配置要多用 >20% CPU 才追平動態配置。
- 不能證明：4G LTE、SISO、10 MHz、srsLTE、筆電級 i7、單 UE、僅上行、最多 2 個 vRAP；情境為合成樣式（非營運流量）；「over-dimension to cope with peak」是引用他人而非實測閒置。

####### 2.7 自量 vs 引用
- 自量：Fig. 2–4、one full CPU core at most、>20%、30%、25%。
- 引用：over-dimension（[1, 26]）、10-15%／22%（[2, 32]）、PHY 佔多數 CPU（[44]）、higher MCS → higher load（[1]）。

---

###### 3. Bayesian online learning … vRAN（bayes_infocom21.read.txt）

####### 3.1 發表狀態（照檔案所印）
- Q: "This is a postprint version of the following published document:"
- Q: "IEEE International Conference on Computer Communications IEEE INFOCOM 2021 IEEE Conference on Computer Communications, Vancouver, BC, Canada."
- 檔上印日期「10-13 May 2021」、DOI: 10.1109/INFOCOM42981.2021.9488845、© 2021 IEEE。

####### 3.2 硬體與組態
- Q: "two small factor general-purpose PCs (Intel NUCs with CPU i7-8559U@2.70GHz)"（§VI-A；srseNB/srsUE、USRP B210、SMA 線＋20 dB 衰減器）
- Q: "we select a 10-MHz band that renders a maximum capacity of roughly 32 and 23 Mbps in DL and UL, respectively"（§VI-A）
- Q: "We use one UE emulating the load of multiple users"（§VI-A 註腳 5）
- Fig. 1b 另比較四個平台（NUC i7-8559U、NUC i7-8650U、Dell i7-6700、Dell i7-9700）與 3/5/10 MHz。
- 量測方法：Q: "we fix each configuration for approximately one minute while the system takes measurements that later are processed to obtain its statistics"；量到的項目包含 Q: "the subframe decoding time and the number of turbo decoder iterations per subframe"；CPU 功耗用 RAPL：Q: "We use the Intels Running Average Power Limit (RAPL) functionality integrated into the Linux kernel to measure the CPU consumed power."
- 流量產生器 mgen；天線組態未明示。

####### 3.3 量到的佔用數字與條件（本文主指標是功耗，不是 CPU 利用率）
- 每 subframe 解碼時間（§III，Fig. 2a；SF PC 1、UL 滿緩衝；圖軸 Decoding Time 約 150–500 us、SNR 5–25 dB）：Q: "decoding time per subframe increases, e.g., by 52% between 20 and 15 dBs for MCS 23"
- 原因：Q: "This is because the decoder needs more iterations when the received signal becomes noisier."
- Q: "the signal-to-noise ratio (SNR) of the wireless channel and the modulation and coding scheme (MCS) in UL affect the BBU computing load and hence its power consumption in a non-linear fashion"
- 功耗分解（§III，Fig. 1a；20 Mbps DL／UL）：Q: "the CPU power cost alone is, on average, 29% larger than that of the RU, while the overall BBU power exceeds it by 175%, on average (208% over full UL load)"
- 截止時間：Q: "excessive decoding delays can induce throughput loss since they lead to violations of vBS deadlines"
- UL vs DL：Q: "uplink (UL)-related computations consume more power and are more sensitive on MCS and SNR variations, than the respective downlink (DL) computations"；Q: "UL power costs are higher and more volatile than DL, since decoding is more computationally demanding"

####### 3.4 隨時間／流量如何變
- Q: "characterizing the vBS power consumption is intricate as it depends on traffic, SNR, MCS and airtime"（§III Conclusions）
- Q: "unlike legacy BSs, virtualized BSs have a complex, poly-parametric, and platform-dependent performance and power consumption profile"（§I）
- 流量與運算負載非線性：Q: "assuming a linear relation of traffic with computing load. This assumption is not always valid as our measurements and previous studies showed"（§II）
- 一日流量樣式（§VI-C，Fig. 10–11；流量取自 [55]，5 分鐘一個決策週期）：Q: "We observe that the power consumption evolves with the traffic demand and with the selected value of b."

####### 3.5 能證明／不能證明
- 能證明：解碼時間（進而 BBU 運算負載與功耗）隨 SNR、MCS、airtime、流量非線性變化；UL 比 DL 更重且更不穩定；平台相依。
- 不能證明：沒有 CPU 利用率或核數；沒有「為最壞情況預留導致閒置」的句子（全文未出現 over-provisioning 論述）；LTE、10 MHz、NUC、單 UE、SDR；功耗是代理指標；RU 功耗部分為事後線性模型補算（3 W 上限）。

####### 3.6 自量 vs 引用
- 自量：52%、29%／175%／208%、Fig. 1–4、資料集。
- 引用：Q: "estimated that 40% of a femtocell's power consumption is due to BBU"（引 [39] EARTH）；一日流量樣式引 [55]。

---

###### 4. AIRIC（airic.read.txt）

####### 4.1 發表狀態（照檔案所印）
- Q: "As accepted in the IEEE Journal on Selected Areas in Communications 2023"
- Q: "arXiv:2311.04649v1 [cs.NI] 8 Nov 2023"
- 頁首印「JOURNAL ON SELECTED AREAS IN COMMUNICATIONS」、©2023 IEEE；檔上未印卷期頁碼。

####### 4.2 硬體與組態
- Q: "we deployed a set of 10MHz vBS instances in a pool of CPU cores from an Intel core i7-7700K CPU @ 4.20GHz in a shared off-the-shelf server"（§I）
- Q: "The server provides an Intel i7-7700K CPU, with 4 physical cores and 8 virtual cores."（§III-A；L1/L2/L3 = 256 KiB／1 MiB／8 MiB；最多 10 片 USRP B210 → 5 個 vBS＋5 個 UE）
- Q: "a full-fledged 3GPP Rel.10 compliant vBS implemented with srsRAN"（§I；Docker 容器）
- Q: "the default bandwidth of each vBS is 10 MHz and we use N = 3 physical cores in the experiments shown in this section"（§III-A）
- 負載：Q: "bidirectional data flows, both uplink (UL) and downlink (DL), with maximum load and good wireless channel conditions between each vBS instance and a corresponding legacy user equipment (UE)"（§I；流量工具 mgen，§V）
- §V 評估平台縮為 N=2 實體核／4 虛擬核、最多 4 個 vBS；60k 筆樣本。天線組態未明示。

####### 4.3 量到的佔用數字與條件
- Fig. 1（§I；1–5 個 vBS、滿載、通道良好；y 軸 CPU usage (cores) 0–5）：理想隔離值的算法 Q: "We compute these by linearly scaling up the CPU usage of a single vBS instance."；實測高於線性外推（內文稱此開銷呈指數成長，該句跨頁被版權聲明切斷，故不列逐字引文）。內文未寫出 Fig. 1 各柱的核數數值。
- Fig. 2（§I）：Q: "Note that its throughput rapidly collapses upon deficit of computing resources."
- seccomp（§III-D，Fig. 7b）：Q: "we observe a rough 1.4% extra burden in CPU time for every vBS instance in the system, which adds up to 7% total with 5 vBS instances"
- context switch／pinning（§III-E，Fig. 8）：Q: "Though, as expected, the impact is considerable, it only accounts to 43% of the overhead observed in Fig. 1."
- 快取（§III-F，Fig. 10–11）：Q: "allowing only 0.6 instructions per cycle when 5 vBSs are instantiated"；cache miss Q: "a 500% increase with 5 vBSs with respect to 1"；結論 Q: "cache memory is the bottleneck in our vRAN system and, ultimately, the root cause of the anomalous CPU behavior shown in Fig. 1"
- 容量上限（§III-B，Fig. 6）：Q: "when deploying 5 vBSs in the system without hyper-threading, they cannot run with the maximum traffic demand as we have less computing capacity"
- PHY 佔比（§II-A，**引 [20]**）：Q: "It is well-known that the physical layer (PHY) of a vBS stack carries most of the computing heavy-lifting"
- Fig. 7、Fig. 8 的統計量（圖說）：Q: "95th percentile of aggregated per-core usage"

####### 4.4 隨時間／流量如何變
- Q: "the amount of CPU resources required by a single vBS instance depends on the network traffic demand on both DL and UL directions, the signal-to-noise ratio (SNR) of each wireless link and the associated Modulation Coding Scheme (MCS) used for communication, in a non-trivial manner"（§IV-A；句尾引 [4], [18], [19]）
- 擬真 5 日流量（§V-D，Fig. 21；作者自行產生的 context profile，改編自 [40]）：Q: "Slice 2 emulates a vBS serving an office building, with a peak load during office hours (9h - 17h)."
- 結果：Q: "with no throughput loss and around 17% overall computing resource savings"（§V-D，相對於預設 Linux 排程器管理全部核心）；Q: "attaining over 99.9% service availability and up to 30% resource savings"（§VII）
- 忽略鄰居干擾的代價：Q: "with 4 vBSs, SIRA barely saves 7% computing resources more than AIRIC in average but incurs 50% throughput loss in exchange"（§V-C）

####### 4.5 「過度配置造成閒置」最直接的句子
- Q: "over-dimensioning the allocation of computing resources incurs high infrastructure costs as many computing cores might not be needed when running a small number of vBS instances or when the aggregated load is low, and the electricity bill associated with unneeded active cores can be substantial"（§IV-A；**作者論述，非量測數字**）
- Q: "research has shown that resource contention caused by VNFs sharing common computing infrastructure may lead to up to 40% of performance degradation compared to dedicated platforms"（§I；**引 [10], [11]，一般 NFV**）

####### 4.6 能證明／不能證明
- 能證明：多個 vBS 共享 CPU 池時總 CPU 用量超過線性外推，且主因是快取競爭；低負載時關核可省約 17%（5 日合成樣式）到最多 30%。
- 不能證明：這是「共享開銷」的證據，不是「尖峰預留閒置比例」的直接量測；LTE Rel.10、srsRAN、10 MHz、桌機 i7-7700K（4 核）、最多 5 個 vBS、每 vBS 一個 UE；流量樣式為作者合成；省下的 17%／30% 是相對「全部核心開啟」而言。

####### 4.7 自量 vs 引用
- 自量：Fig. 1–2、1.4%／7%、43%、0.6 IPC、500%、7% vs 50%、17%、30%、99.9%。
- 引用：40%（[10], [11]）、PHY 佔多數（[20]）、快取存取延遲表 Table I（[22], [32], [33]）。

---

###### 5. O-RAN Experimentation Platform: Design and Datasets（salvat_commag.read.txt）

####### 5.1 發表狀態（照檔案所印）
- 檔上**沒有印任何刊登處、卷期、arXiv 編號或 accepted 字樣**；只印標題與作者：Q: "Open Radio Access Networks (O-RAN) Experimentation Platform: Design and Datasets"（J. Xavier Salvat, Jose A. Ayala-Romero, Lanfranco Zanzi, Andres Garcia-Saavedra, Xavier Costa-Perez）。檔名的 commag（IEEE Communications Magazine）無法由檔內文字證實；參考文獻 [6] 資料集註 Q: "Accessed on 09.03.2023"。引用時刊登處須另行核對。

####### 5.2 硬體與組態
- Q: "features commercial off-the-shelf components like an 8 cores Intel i7-7700K CPU and Ubuntu operating system (OS)"（§III-A；此處「8 cores」為虛擬核，Fig. 4 顯示 4 實體核）
- Q: "6 computing cores are reserved for the shared pool by means of systemd's CPUAffinity."（核 0、4 給 OS，核 1–3、5–7 給 vBS 容器）
- Q: "Both UEs and vBSs use a USRP B210 board as a radio head, and the srsRAN [13] software to implement the radio protocol stack."
- Q: "Each UE is connected to one vBS, emulating the aggregated traffic volumes generated over a cell. In our testbed, we support a maximum of 5 UEs and 5 vBS."
- 流量 MGEN；SMA 線＋20 dB 衰減器；頻寬在 computing dataset 段未明示（energy dataset 有 BW 欄）。天線未明示。
- 可收集的指標包含 Q: "as well as the uplink decoding time and the subframe time processing"（§IV-B）
- 資料集：Q: "The datasets are available on the IEEE DataPort portal"（[6]，doi 10.21227/64s5-q431）

####### 5.3 量到的佔用數字與條件
- 量測粒度（§V-A）：Q: "We run a 20-second experiment for each row in the dataset with a specific context"；Q: "The resulting per-core CPU utilization is the average of the samples collected every 200 ms."
- Q: "different network parameters (e.g., the MCS index) have impacts on the CPU load, mainly due to coding/decoding workloads"（§V-A）
- Fig. 5（§VI；1–5 個 vBS × Low/Mid/High SNR；y 軸 CPU usage (cores) 0–6，Measured vs Ideal isolation）：Q: "we observe that the CPU usage does not scale linearly with the number of vBS due to the interference among processes (called the noisy neighbor problem), even when the processes are pinned"；Q: "we also observe that the CPU usage also depends on other parameters, such as the channel quality"
- **內文沒有寫出任何 CPU 核數／利用率的數值**；數字只在 Fig. 5 圖上與公開資料集中（欄位 cpu i＝Avg. CPU usage、explode＝是否服務成功，Table I）。

####### 5.4 隨時間／流量如何變
- Q: "the computing resources needed by a virtualized BS (vBS) vary with the context, including network load, the modulation and coding scheme (MCS) used, channel quality, etc."（§I）
- Q: "The mapping between this high-dimensional set of parameters and the requirements for computing resources or energy consumption is very complex and hard to predict"（§I；句尾引 [2]）
- Q: "the higher level of flexibility comes at the cost of less predictable performance and computing resource demand"（§I）
- Q: "a deficit of computing resources can lead to synchronization loss and drastic network throughput decay"（§VI）

####### 5.5 能證明／不能證明
- 能證明：有一份公開資料集記錄 srsRAN vBS 在不同 MCS／負載／CPU set／vBS 數量下的每核 CPU 利用率（200 ms 取樣、20 s 平均）；CPU 用量隨 vBS 數非線性、且隨通道品質改變。
- 不能證明：文內無數值；無 over-provisioning／peak／idle 的論述或數字；LTE srsRAN、桌機 i7-7700K、最多 5 vBS、每 vBS 一 UE；資料為 20 s 平均值，不是逐 TTI；發表處未印。若要數字需直接分析資料集。

####### 5.6 自量 vs 引用
- 自量：Fig. 5 與三份資料集。
- 引用：Q: "resource contention between NFs sharing computing infrastructure may lead to up to 40% of performance degradation compared to dedicated platforms"（引 [3] Manousis et al. SIGCOMM 2020，一般 NFV）。

---

###### 跨來源小結（對研究大題的可用度）

| 需求 | 最強證據 | 性質 |
|---|---|---|
| 「為尖峰過度配置」的原句 | vrAIn §1（見 2.5 第一句）；AIRIC §IV-A（見 4.5 第一句）；Nuberu §1.1（見 1.5 第一句） | vrAIn 句為引用 [1, 26]；AIRIC／Nuberu 為作者論述。皆**非實測閒置比例** |
| 運算需求隨流量／通道變動 | Nuberu §3（PUSCH/PDSCH 時間隨 SNR、load）；Bayes §III（解碼時間 +52%，20→15 dB，MCS 23）；vrAIn Fig. 2–4；Salvat §I | 自量，但全是 srsLTE/srsRAN、LTE、10 MHz、SDR |
| 單 cell 佔用上限 | vrAIn §5.2（單一 vRAP 至多一整顆 CPU 核，SISO 10 MHz LTE；見 2.3） | 自量，小頻寬單天線 |
| 靜態 vs 動態配置的差 | vrAIn §5.2（靜態需 >20% 更多 CPU）；AIRIC §V-D（約 17% 節省）、§VII（最多 30%） | 自量，合成流量樣式 |
| 截止時間與失步 | Nuberu §3、§5.5（27%、<5%）；AIRIC Fig. 2；Bayes §III | 自量 |

缺口：五份都沒有「營運網路或商用 5G vDU 的 CPU 利用率分佈／閒置百分比」。40%、5x、22%、10-15% 均為轉引，須回原始文獻（Manousis SIGCOMM'20、ResQ NSDI'18、Marquez TNSM'19、CloudIQ MobiCom'12）核對後才可使用。


---

### 附錄 B：Agora／Savannah／Hydra／CloudRIC

##### notes_B：基頻（PHY／DU）運算佔用與隨流量變動 — Agora／Savannah／Hydra／CloudRIC

閱讀方式：四份 `.read.txt` 皆以 Read 工具分段從第 1 行讀到檔尾（含參考文獻）。
格式約定：凡以 `> ` 起頭的行為英文逐字引文（原文連續字串），下一行為出處（節號／圖表）。未加 `> ` 的數字為表格或圖軸讀值之轉述，或筆記者自行換算（會標明「自行換算」）。

總覽（對研究大題的貢獻）

| 來源 | 直接量到「佔用隨流量變動」？ | 直接量到「為尖峰預留而閒置」？ | 最關鍵數字 |
|---|---|---|---|
| Agora | 否（固定尖峰負載） | 否（只有成本論述） | 64×16、20 MHz、1 ms frame：上行 26 核／下行 21 核；26 ms 核時預算中有效運算 16.63 ms、LDPC 解碼 9.67 ms |
| Savannah | 部分（以上行符號數調負載、MCS 掃描） | 是，但對象是加速器：單 cell 只用 ACC100 峰值的 5% | 2×2、100 MHz FR2：1 核＋ACC100；純軟體需 5 核；4×4 需 21 核 |
| Hydra | 是（四階段人工負載，CPU 用量 100%→54%→80%→70%） | 動機句＋引用（4G cell 75% slot 全閒，引自 Concordia） | 150×32、20 MHz：上行 71 核／下行 83 核；低負載省 46% CPU |
| CloudRIC | 是（三國實網 trace 重放；TTI 尺度） | 是：專屬 GPU 加速器 x1 負載下利用率 <12% | 每 TTI 活躍 UE 中位數 1、P99 為 6；UE buffer 中位數 2 Kb、P99 78 Kb |

---

###### 1. Agora（agora.read.txt）

####### 1.1 發表狀態（照檔案所印）

> In The 16th International Conference on emerging Networking EXperiments and Technologies (CoNEXT ’20), December 1–4, 2020, Barcelona, Spain.
— 首頁 ACM Reference Format

> © 2020 Association for Computing Machinery.
— 首頁版權列（同頁印有 ACM ISBN 978-1-4503-7948-9/20/12、https://doi.org/10.1145/3386367.3431296，頁碼 232–244）

檔案上沒有 "author version"／"accepted" 等字樣；印的是 ACM 正式版權列與會議頁眉。

####### 1.2 硬體與組態

- CPU：
> The server has four Intel Xeon Gold 6130 CPUs. Each CPU has 16 cores running at 2.1 GHz, and 22 MB of last-level cache.
— §5.1
- 加速器：無（純 CPU 軟體）。LDPC 用 Intel FlexRAN 公開的 LDPC 函式庫、矩陣運算用 Intel MKL、AVX-512／AVX2、DPDK 收發封包（§4）。
- 伺服器設定（影響「利用率」解讀）：
> We disable Turbo Boost, Hyper Threading, and CPU idle states to reduce performance variance.
— §4.3
> The worker threads run an infinite loop busy polling (and dequeuing) messages from the task queues.
— §3.3
  → worker 核是 busy-poll，作業系統看到的 CPU 利用率恆為滿載，與流量無關；論文裡的「核數」是配置量，不是利用率。
- 無線參數（§5.2）：20 MHz、64-QAM、2048 subcarriers（1200 個載資料）、AWGN 25 dB SNR、frame 長 1–5 ms、symbol 約 71 μs、LDPC 1/3 碼率 base graph 1（作者稱為最耗運算的組態，用於壓力測試）、最多 5 次迭代。
- 天線／使用者：模擬 RRU 最大 64×16；實體 RRU 為 Skylark Faros 64 天線＋8 個 Iris 使用者、3.6 GHz CBRS、受 10 GbE fronthaul 限制只測 5 MHz（§5.3）。
- cell／DU 數：1 個 RRU（單 cell）。
- 負載產生方式：另一台伺服器上的 DPDK IQ sample 產生器（§5.2），且為固定滿載：
> Our experiments consider a constant peak load, i.e., all users are always active and all symbols in a frame are in use to carry either pilot or data.
— §5（Evaluation setups 開頭）
- 每個實驗蒐集 8000 個 frame（§5.1）。

####### 1.3 量到的佔用數字與條件

- 核數（64×16、20 MHz、1/3 碼率、滿載）：
> Figure 6 shows that Agora keeps up with the IQ sample rate for 64 × 16 MIMO with 26 worker cores for the uplink, and 21 worker cores for the downlink.
— §6.1.1，Figure 6
> Uplink baseband processing requires more cores than the downlink due to the high computational overhead of LDPC decoding.
— §6.1.1
- 另需 2 核專做網路 I/O：
> We dedicate two threads for network I/O, which is the minimum number required to handle the 44.5 Gbps of fronthaul traffic rate from 64 RRU antennas.
— §4.3
- 摘要／導論版本的同一結果（8/9 碼率時的吞吐）：
> Using 26 cores from a single multi-core server, Agora supports a 64-antenna massive MIMO RRU to serve 16 data streams (or layers), achieving 1.25 Gbps baseband throughput in the uplink with 64-QAM modulation and a 8/9 LDPC code rate.
— §1
- 延遲（1 ms frame、8000 frames）：
> For 64×16 MIMO, the most expensive configuration, Agora’s 99.9th percentile and maximum latencies are 1.29 ms and 1.36 ms, respectively, which meet the 4 ms target of eMBB.
— §6.1.1，Figure 7
- 各處理區塊耗時（Table 3：64×16、1 ms frame、26 核、上行；每 frame 跨核累計時間）：
  - FFT：896 tasks、每 task 2.7 μs、合計 2.45 ms
  - ZF（precoder）：75 tasks、每 task 21.1 μs、合計 1.59 ms
  - Demod（含 equalization）：15600 tasks、每 task 0.19 μs、合計 2.92 ms
  - Decoding（LDPC）：208 tasks、每 task 46.5 μs、合計 9.67 ms
  - 自行換算：LDPC 解碼佔有效運算 9.67/16.63 ≈ 58%，佔 26 ms 核時預算 ≈ 37%。
> We observe that LDPC decoding takes the largest share of Agora’s processing time budget.
— §6.2.1
> We find that, not surprisingly, LDPC decoding contributes to almost half the total processing time.
— §1
- 「預算中有多少是有效運算」：
> Finally, we observe that the cumulative time across all 26 cores spent in doing useful baseband processing work is 2.45 + 1.59 + 2.92 + 9.67 = 16.63 milliseconds, which is less than the 26 ms (one millisecond per core) available budget.
— §6.2.1
> Combined, data movement and inter-core synchronization account for nearly 8.9 ms of cumulative CPU core time with 26 cores, which is 34% of our 26 ms budget.
— §6.2.3
  → 注意：剩下的 34% 是跨核資料搬移與同步的「平行化稅」，不是因流量低而閒置。
- 與使用者數／天線數的關係：
> The number of LDPC decoding tasks and total LDPC decoding time increase linearly with the number of users.
— §6.2.1
  - 64×8 時每次 ZF 反矩陣由 21.5 μs 降為 10.1 μs（§6.2.1 轉述）。
- 與 LDPC 參數／SNR 的關係：
> We find that processing time increases linearly over the number of iterations and the lifting size (Z ).
— §6.2.4，Figure 12
> A lower SNR leads to significantly higher processing time and BER.
— §6.2.4
- 小組態的核數（實體 RRU、5 MHz、8 使用者、4 ms frame）：
> Agora comfortably supports the 64 × 8 MIMO setup in real-time using only 7 cores while the block error rate (BLER) remains below the 10% target rate defined by the 5G NR standard.
— §6.1.3
- 不同 CPU 世代（Table 5，64×16、1 ms、上行）：Xeon E5-2697 v4（AVX2）32 核、Gold 6130 26 核、Gold 6252N 23 核、Gold 6240 23 核（轉述）。
- 時間尺度：以 frame（1–5 ms）為單位量延遲；沒有任何「隨時間變動」的量測。

####### 1.4 隨時間／流量如何變

沒有量測。全文僅在動機與限制段提到專用硬體與「不用時不付費」：

> All existing massive MIMO baseband processing solutions use dedicated and specialized hardware like FPGAs, which can efficiently process baseband data but are expensive, inflexible and difficult to program.
— Abstract
> Existing virtualized RAN (vRAN) solutions, typically built on top of Intel’s FlexRAN [7] baseband processing software, leave the most computationally-intensive parts of baseband processing at the RRUs, or use specialized and dedicated hardware such as FPGA and ASIC for them.
— §1
> On the other hand, by using general-purpose processors in a shared infrastructure, the operator no longer needs to pay for the time that it is not using, which is not true for implementations with dedicated, specialized hardware seen in traditional base stations.
— §8 Limitations
> However, our work says little about the profitability of a software approach.
— §8 Limitations

####### 1.5 能證明什麼／不能證明什麼

- 能證明：在固定滿載下，massive MIMO 上行 PHY 的 CPU 需求量級（64×16／20 MHz 需 26+2 核）；LDPC 解碼是最大宗；需求隨使用者數（解碼）與天線數（FFT、demod、同步開銷）成長；LDPC 耗時隨迭代數、lifting size、低 SNR 上升。
- 不能證明：(1) 佔用隨流量／時間變動——實驗只有 constant peak load；(2) 為尖峰預留導致閒置——文中只有一句未量化的成本論述，且作者自承 "says little about the profitability"；(3) 商用 DU 行為——研究原型、僅 PHY（無 MAC／排程器）、每 symbol 最多一個 code block、TDD 只測全上行或全下行兩個極端；(4) 利用率——worker 為 busy polling 且關閉 idle state，量不到「閒置」。

####### 1.6 自行量測 vs 引用

- 作者自量：核數、延遲、Table 3–5、Figure 6–13。
- 引用／標準：4 ms eMBB／1 ms URLLC 延遲目標（3GPP TR 38.913、ITU-R M.2410）；通道 coherence time 7 ms 引自作者群先前量測 [15]；「軟體比 ASIC 低效數個量級」引自 [39]；「單機已可有 200 核以上」為作者陳述、無量測。

---

###### 2. Savannah（savannah.read.txt）

####### 2.1 發表狀態（照檔案所印）

> ACM MobiCom ’24, November 18–22, 2024, Washington D.C., DC, USA
— 首頁版權區與各頁頁眉
> © 2024 Copyright held by the owner/author(s).
— 首頁版權列（同頁印有 ACM ISBN 979-8-4007-0489-5/24/11、https://doi.org/10.1145/3636534.3690707，ACM Reference Format 記為 15 pages）

檔案上沒有 "author version" 字樣。

####### 2.2 硬體與組態

- CPU：
> We perform experiments on a Dell PowerEdge R750 server, equipped with a 56-core Intel Xeon Gold 6348 CPU @2.6 GHz and runs Ubuntu OS (20.04.6 LTS).
— §6
- 加速器：Intel ACC100 eASIC（Silicom Lisbon P2 ACC100 FEC accelerator 介面卡），經 DPDK 21.11.2 bbdev／igb_uio 存取，設定 2 個 VF（§6）。
- 軟體堆疊：建在 Agora 程式碼之上（10K 行 C++）；Savannah-mc＝多核＋FlexRAN 軟體 LDPC；Savannah-sc＝單核＋ACC100 解碼（§4.5、§6）。另有 2 個執行緒專做網路 I/O（streamer cores）。
- 無線參數：5G NR FR2、numerology 3（SCS 120 kHz、slot 0.125 ms）、100／200／400 MHz、SISO／2×2／4×4、MCS10／17／22／28（Table 1、Table 3）；DDDSU frame；PHY 期限設為 3 slot＝0.375 ms（99.9 百分位）。
- cell／DU 數：1 條鏈路（單 cell）。
- 負載產生方式：
> For emulated RUs, we use one edge server that integrates an ACC100 accelerator, whose configurations are described above, to emulate RU traffic with different PHY parameters and MIMO dimensions.
— §6
> As described in §3.3, we focus on the baseband processing of uplink traffic and refer to full (100%) traffic load with 16 uplink symbols corresponding to the DDDSU frame schedule (see Fig. 3).
— §7
> The traffic load can also be varied by adjusting the number of uplink symbols in the frame.
— §7
  → 「負載」= frame 內上行 symbol 數的比例（25／50／75／100%），是合成的，不是真實流量 trace。
- OTA：實驗室兩台 USRP N32x（因無 mmWave 前端改用 3 GHz）；COSMOS 測試床 28 GHz PAAM＋USRP N310＋Dell R740（48 核 Xeon Gold 6226，無 ACC100）（§6）。

####### 2.3 量到的佔用數字與條件

- 單核＋加速器可撐的組態：
> We show that Savannah, using a single CPU core and the ACC100 accelerator, can support a 2×2 MIMO link with 100 MHz bandwidth, yielding a data rate of up to 487 Mbps.
— Abstract
> Under full uplink traffic, Savannah-sc achieves a 99.9th percentile elapsed time of 349 μs and 312 μs for SISO 200 MHz and 2×2 100 MHz, respectively.
— §7.1，Figure 13(b)（100K frames）
- 純軟體所需核數隨 MIMO 維度：
> Specifically, Savannah-mc requires at least 4, 5, and 21 cores to meet the 3-slot processing deadline for SISO, 2×2 MIMO, and 4×4 MIMO with 100 MHz bandwidth, under full traffic load.
— §7.2
- 單核能吃下的最大上行負載比例（更重的組態）：
> These include SISO 400 MHz, 2×2 200 MHz, and 4×4 100 MHz, where the maximum uplink traffic loads that can be supported by Savannah-sc are 50%, 43.75%, and 37.5%, respectively.
— §7.1，Figure 13(c)
- 與 MCS 的關係（解碼已卸載時幾乎無關）：
> We also run Savannah-sc with the 2×2 100 MHz and different MCS listed in Table 3, and observe similar latency with less than 11% variation.
— §7.1
- 處理區塊耗時佔比：
> With the support of the ACC100 accelerator, the most time-consuming tasks for software processing include fft, demod, and equal.
— §7.1，Figure 13(c)
> Fig. 15 shows the breakdown of the 99.9th percentile elapsed time, which is dominated by the software LDPC decoder and increased overhead due to inter-core communication.
— §7.1，Figure 15（4×4、100 MHz、21 核）
  - 圖 13(c)／15／16 只有長條圖，未印各區塊的數值佔比；相對 Agora 的加速倍數：precode 122.4×、equal 22.3×、csi 2.5×（§7.2，Figure 16(b) 轉述）。
- 加核不再縮短延遲：
> It can also be observed that although the CPU time decreases with an increased number of cores for both Savannah-mc and Agora, the elapsed time does not further reduce due the overhead in scheduling and inter-core communication.
— §7.1，Figure 14
- 與 Agora 在 FR1 的對照（同樣 fronthaul 流量）：
> Fig. 1(a) shows that Agora is able to meet the 3-slot deadline of 3 ms in FR1 with 9 cores.
— §1，Figure 1(a)
- 加速器峰值吞吐（單元測試，5,000 次）：
> the ACC100 accelerator achieves the peak decoding throughput of 8.30 Gbps, which aligns with the hardware specifications [49].
— §5.1，Figure 8(a)（MCS28）
- 加速器功耗（含待機）：
> It can be seen that the ACC100 device consumes 20.4 W of power (4.8 W in addition to the idle power of 15.6 W) when achieving an LDPC decoding throughput of 4.93 Gbps
— §5.2，Figure 10
  → 自行換算：待機 15.6 W 佔滿載 20.4 W 的約 76%，即加速器的耗電大部分與流量無關。

####### 2.4 隨時間／流量如何變；閒置

- 加速器在單 cell 下大幅閒置（本篇最貼題的數字）：
> For example, a 2×2 100 MHz link with MCS10 and full uplink traffic load requires a decoding throughput of 0.38 Gbps, which is only 5% of the peak decoding throughput of 8 Gbps [9].
— §5.2
> One instance of Savannah-sc can support a 2×2 MIMO link with 100 MHz bandwidth using one CPU core and an ACC100 accelerator, where the latter is not utilized at its full capacity when serving a single cell (see §5.2).
— §7.1
> The under-utilization of the ACC100 accelerator reveals an opportunity for resource sharing in a multi-cell system.
— §7.1
> Theoretically, one ACC100 accelerator and 20 CPU cores can support 20 instances of Savannah-sc, each running 2×2 MIMO and 100 MHz bandwidth, whereas without the ACC100 accelerator requires 100 CPU cores.
— §7.1（作者自稱 theoretically，未實測）
> Moreover, an ACC100 accelerator can be configured as multiple virtual instances and support multiple cells simultaneously through DPDK.
— §5.2
- CPU 核的閒置來自排程結構而非流量：
> In the case of a single processor core, the scheduler and processor cores will idle half of the time, waiting for each other to complete execution.
— §4.5
> The streamer cores are dedicated and can always be busy to keep up with the high volume of fronthaul traffic.
— §4.5
- vRAN 共享的動機句：
> vRAN enables multiple radio units (RUs) to share compute resources, improving facility utilization and efficiency.
— §1
- 沒有任何隨時間變動的流量 trace；Figure 13(a) 只有四個靜態負載等級。

####### 2.5 能證明什麼／不能證明什麼

- 能證明：(1) 即使在「滿上行負載」下，單 cell 只用到 FEC 加速器峰值能力的約 5%——這是「專屬加速器被單一 cell 嚴重低度使用」的一手算例；(2) PHY 核數需求隨 MIMO 維度與頻寬陡增（SISO 4 核、2×2 5 核、4×4 21 核）；(3) 解碼卸載後延遲對 MCS 不敏感（<11%）。
- 不能證明：(1) 佔用隨真實流量／時間的變動——負載是調上行 symbol 數的合成負載；(2) 多 cell 共享效益——20 instance 是理論推估；(3) 商用 DU——研究原型、僅 PHY、mmWave FR2 小 MIMO、split option 8、未含 MAC；(4) mmWave 實頻段的完整驗證有限——實驗室 OTA 因缺前端改用 3 GHz，COSMOS 只做 SISO 100 MHz 純軟體。
> Due to the lack of mmWave front ends, we set up a 3 GHz wireless link between the radios, while employing PHY parameters that reflect FR2 settings with SISO 100 MHz configuration.
— §6
> Integrating the ACC100 accelerator into a multi-core system requires a precise prediction of task execution time and an adaptive scheduler, since it requires the host CPU to poll the finish signal, and busy-wait polling leads to inefficiency.
— §8 Limitations
- 注意 5% 的分母：句中「8 Gbps」標註引用 [9]（ADLINK 的 ACC100 規格文件），作者自己實測的峰值是 8.30 Gbps（MCS28）；分子 0.38 Gbps 是作者依組態算出的需求量，不是量測到的利用率。

####### 2.6 自行量測 vs 引用

- 作者自量：Savannah-sc／mc 延遲與核數（Figure 13–18）、ACC100 吞吐與功耗（Figure 8–11）、Agora 在 FR2 的重跑結果（Figure 1、14、16、17）。
- 引用：Agora「26 核／454 Mbps」與 Hydra「四台 32 核伺服器、71 核／950 Mbps」是引用原論文：
> For example, Agora [13] requires 26 cores on a single server to achieve a data rates of 454 Mbps using 64×16 MIMO with 64QAM and 1/3 code rate
— §1
- 引用廠商：ACC100 峰值 8 Gbps [9]（ADLINK）、硬體規格 [49]（Silicom）。

---

###### 3. Hydra（par10436968.read.txt）

####### 3.1 發表狀態（照檔案所印）

檔案本身沒有印任何刊登處、會議頁眉、版權列、DOI、"author version" 或 "accepted" 字樣；首頁只有標題、作者（Junzhi Gong／Harvard University、Anuj Kalia／Microsoft、Minlan Yu／Harvard University）與 Abstract。全文唯一與發表場所有關的文字在致謝：

> We thank the NSDI reviewers for their helpful feedback.
— Acknowledgments

（另兩份來源的參考文獻把它列為 USENIX NSDI ’23，但那是別的檔案上的資訊，不是本檔所印。）

####### 3.2 硬體與組態

- 主叢集 CPU：
> Each server has two Intel Xeon Silver 4216 CPUs (2.1 GHz, AVX512 support), with 16 cores per CPU.
— §5.1.1
  - 4 台伺服器：3 台跑分散式 BBU、1 台當 fronthaul 流量產生器；100 GbE Mellanox ConnectX-5、Arista 7060 交換器；每台最多用 29 核。
- CloudLab 叢集：27 台（最多 18 台 BBU＋9 台模擬 RU），每台 1 顆 10 核 Intel E5-2640v4（2.4 GHz、無 AVX512）、25 GbE（§5.1.1）。
- 加速器：無（純 CPU）；作者只提到 ACC100 可望支援更多使用者（§5.4.4），未使用。
- 軟體堆疊：建在 Agora 開源碼上、Intel MKL＋AVX-512、FlexRAN LDPC、啟用 Hyper Threading（§4）。
- 無線參數（§5.1.3）：20 MHz、1200 data subcarriers（共 2048）、1 ms slot、64 QAM、LDPC 1/3 碼率 base graph 1、lifting size 最大 104；每使用者 29.7 Mbps、32 使用者合計 950 Mbps；期限 2.5 ms（99.99 百分位）。
- 天線／使用者：64×8 至 150×32（主叢集）、最大 256×32（CloudLab）。cell 數：1 個 RU。
- 負載產生方式：
> Since O-RAN-compatible massive MIMO radios are not readily available today, we emulate the fronthaul traffic with a software-based generator, using Agora’s DPDK-based generator as a starting point.
— §5.1.2
> Since our primary focus is performance, our experiments use the peak load where all subcarriers and users are active, unless mentioned otherwise.
— §5.1.3
- 執行緒數是照最大負載配置的：
> For each MIMO dimension, we use the fewest number of threads for each thread type (currently determined manually) required to handle the maximum workload.
— §4

####### 3.3 量到的佔用數字與條件

- 最大組態核數：
> For example, the largest massive MIMO configuration considered in this paper—150 antennas and 32 users—requires our system (Hydra) to use 71 CPU cores, cumulatively handling 80.6 Gbps of fronthaul traffic, within a latency deadline of 2.5 ms.
— §1
> For 150×32 MIMO, Hydra uses 71 cores for uplink processing, or 83 cores for downlink processing.
— §5.2，Figure 4（100 秒、100k 個 1 ms slot）
- Figure 4 長條上所印的核數與伺服器數：圖中數字在閱讀順序文字檔內已被打散，無法逐一對回組態；可確定者為內文明載的 64×16 上行 19 核／下行 27 核、128×32 上行 53 核、150×32 上行 71／下行 83 核。
- 與 Agora 的單機對照（Agora 的數字取自其論文）：
> For 64×16 uplink processing, Hydra uses 19 CPU cores compared to Agora’s 28 (including Agora’s two packet I/O cores); for downlink processing, Hydra uses 27 cores compared to Agora’s 23.
— §5.3
- 與天線數的關係（CloudLab）：
> For the regime studied, the number of servers needed for uplink processing scales roughly linearly with the number of antennas: for 32 users, Hydra needs 8, 12, and 18 servers for 64, 128, and 256 antennas, respectively.
— §5.4.3，Figure 6
- 與頻寬／slot 長度的關係（作者陳述，未量測）：
> Note that while this paper focuses on increasing antennas and users as the main driver for higher computation requirements, other important factors such as increasing the frequency bandwidth (e.g., 20 MHz to 100 MHz) and decreasing the slot size (e.g., 1 ms to 0.5 ms) also substantially increase the computation resources required and fronthaul traffic bandwidth.
— §2.3
- 各階段的核數分配（128×16 下行，§5.2.1 轉述）：Hydra packet I/O 4 核、subcarrier 處理 31 核、LDPC 編碼 6 核；BigStation 分別為 24、33（另 IFFT 6 核）、9 核。
- 單核處理速率（Table 2，150×32，含 HT）：150×32 反矩陣 4.8 K/sec、equalization 1.23 M/sec、precoding 0.72 M/sec、LDPC 解碼（一個 UE）23.3 K/sec、LDPC 編碼 60.0 K/sec（轉述）。
- 核等待時間：
> We find that in Agora’s design, the worker threads spend a substantial amount of time blocked and waiting for work from the coordinator.
— §3.3
> In contrast, Hydra’s workers spend only 0.14 ms on average waiting on shared-memory counters to saturate.
— §5.6（128×32、53 核；對照的 Central-Coordination 變體約 0.5 ms／每 1 ms slot，該句被圖 11 文字切斷故不引）
- 延遲（150×32）：上行最大 1.8 ms、99.99 百分位 1.7 ms；下行皆 2.3 ms（§5.4.1 轉述）。

####### 3.4 隨時間／流量如何變

動機（作者陳述＋引用）：

> Besides the above key ideas, we also dynamically increase or decrease the number of CPU cores used, to efficiently handle the varying demands in mobile networks and reduce the energy consumption.
— §1
> Since mobile networks experience highly variable workloads, it is important for the BBU to scale its energy consumption with the workload [1].
— §4（Dynamic CPU core utilization）
> For example, cell sites in residential areas have high utilization during the day time, but almost no utilization at night.
— §4
> While this approach is fairly simple, we believe that it works well because mobile networks experience highly bursty workload patterns, with significant periods of zero load.
— §4
> For example, recent measurements show that a 4G cell is fully idle in 75% of the slots [20].
— §4（[20]＝Concordia, SIGCOMM 2021；非本篇量測）
> During zero-load periods, Hydra disables most of its threads, keeping only the packet I/O threads active.
— §4
> The CPU cores yielded by Hydra may be used by other co-located latency-tolerant edge workloads such as machine learning and analytics [20].
— §4

實測（§5.7、Figure 11；150×32、1200 data subcarriers；四階段、每階段 8–10 秒）：

> The four stages are 1) 32 active users and 100% active subcarriers, 2) 16 active users and 25% active subcarriers, 3) 24 active users and 50% active subcarriers, and 4) 24 active users and 25% active subcarriers.
— §5.7
> Figure 11 shows the real-time CPU usage of Hydra over time, normalized to 71 cores at 100% load.
— §5.7
> Hydra first utilizes full CPU resource for the first stage, and reduces the CPU usage to 54% in the second stage.
— §5.7
> Hydra then dynamically changes the CPU usage to 80% and 70% in the third and the fourth stage.
— §5.7
> Our evaluation also shows Hydra reduces CPU use by 46% when the traffic demand is low, compared to the corresponding system without dynamic core scaling.
— §1

- 自行換算與觀察：(a) 46% = 100% − 54%，即第二階段（使用者減半、子載波剩 1/4）。(b) 使用者數降為 50%、active subcarriers 降為 25% 時 CPU 仍需 54%，佔用下降幅度遠小於流量下降幅度（非正比，有固定底）。(c) Figure 11 圖上的標註為「32 users／100%」「24 users／50%」「24 users／50%」「16 users／25%」，與內文四階段的順序與第四階段數值（內文寫 24 users／25%）不一致；引用時應以內文句為準並註明此出入。
- 時間尺度：機制是 per-slot（1 ms）讓執行緒睡眠；實驗展示的是 8–10 秒的階梯，不是 slot 級突發。

####### 3.5 能證明什麼／不能證明什麼

- 能證明：(1) massive MIMO PHY 的核數需求量級與其隨天線／使用者的成長（150×32 需 71 核、跨 3 台伺服器）；(2) 在人工四階段負載下，PHY 的 CPU 佔用可以跟著 active users／subcarriers 伸縮，若不伸縮就是固定配滿（等同為尖峰預留）；(3) 執行緒數是按「maximum workload」手動配置的。
- 不能證明：(1) 真實網路的流量變動幅度——「日夜差異」「75% slot 全閒」都是引用（[1] Ericsson 部落格、[20] Concordia），非本篇量測；(2) slot 級動態伸縮在真實 MAC 下可行——
> Since we do not currently have a MAC layer, Hydra servers read per-slot configuration from a configuration file.
— §5.7
> In a production RAN, the MAC layer sends commands to the PHY informing it about the number of active users and subcarriers in every slot; the PHY can use this information to adjust its CPU utilization [20].
— §5.7
  (3) 商用 DU——研究原型、僅 PHY、RU 為軟體模擬、20 MHz／1 ms slot、無加速器、未量功耗（「reduce the energy consumption」只以 CPU 用量代表）。

####### 3.6 自行量測 vs 引用

- 作者自量：Figure 4–11、Table 2、71／83 核、54%／80%／70%、0.14 ms 等待。
- 引用他人：4G cell 75% slot 全閒 [20]；workload 高度變動 [1]；Agora 的 28／23 核取自 Agora 論文。
- 引用廠商：
> For example, HPE’s servers targeted for vRAN have at most 28 CPU cores [14].
— §2.3
> Similarly, Dell’s reference architecture for vRAN has 40 cores per server [4].
— §2.3
  另有 T-Mobile 64 天線 8 使用者 5.6 Gbps [12]、AirSpan Air5G 7200 128T128R [2]（轉述）。

---

###### 4. CloudRIC（cloudric.read.txt）

####### 4.1 發表狀態（照檔案所印）

> ACM MobiCom ’24, September 30-October 4, 2024, Washington D.C., USA
— 首頁版權區與各頁頁眉
> This is the author’s version of the work. It is posted here for your personal
— 首頁版權區（此行之後在閱讀順序文字檔中與正文雙欄交錯，故只取連續的一行）
> Not for redistribution. The definitive Version of Record was published
— 首頁版權區（同上；其後接 "in The 30th International Conference on Mobile Computing and Networking (ACM MobiCom ’24), Sept. 30-Oct. 4, 2024, Washington D.C., USA" 與 https://doi.org/10.1145/3636534.3649381）

同區另印 "© 2024 Copyright held by the owner/author(s). Publication rights licensed to ACM."。即：本檔為 author's version，並自述正式版刊於 ACM MobiCom ’24。

####### 4.2 硬體與組態

- CPU 與 GPU：
> Intel FlexRAN LDPC library [30] on an Intel Xeon Gold 6240R CPU core @ 2.40GHz; and commercial driver on an NVIDIA V100 GPU.
— Figure 1 圖說
> For the CPU solution, we set the pool to 16 cores which our earlier results proved to be sufficient (see Fig. 8).
— §3.2
- 軟體堆疊：以 DPDK BBDev 實作 O-RAN AAL（約 1K 行 C）；CloudRIC 的 AAL-Broker（約 2K 行 C++）、RT-RIC／AAL-B-CP（約 1.5K 行 C++、ONNX Runtime）（§3.1、§5）。
- 處理範圍：只有 FEC（LDPC 解碼）這一段，不是整個 PHY。
- 頻寬／DU：sub-6 GHz、100 MHz DU；§3.4 與 §6 用多個 DU（例如 30 個 100-MHz DU、150 個 UE；或 5 個 DU；50–350 個 UE 聚合於單一伺服器）。
- 負載／trace 來源：
> Using Falcon [18] and 5GSniffer [42], we tracked the workload dynamics experienced by several (sub)urban cells in Madrid, Spain (Vodafone, April 2021), in Frankfurt, Germany (DT, Dec. 2022), and in Boston, US (T-Mobile, May 2023).
— §3
> With the mobile traffic CAGR pegged between 25-30% [16], these multipliers enable us to project expected workloads up to 2030, all the while preserving the genuine dynamics of real users.
— §3（x4、x8…x128 為把 trace 放大的合成檔；Max＝UE 永遠有積壓）
> RUs and UEs are simulated following the bursty demand profiles presented in §3, which generate realistic workload fluctuations with varied levels of stress on our O-Cloud platform.
— §5
  → 實網 trace 用來驅動「模擬的 RU／UE」；訊號在本機編碼、調變、加噪、解調後送解碼器（AWGN 通道）。

####### 4.3 量到的佔用數字與條件

- 真實 cell 在 TTI 尺度的負載很低：
> Consistent with previous studies [19, 55], we observe that the individual loads and the number of concurrently active UEs are low at the TTI scale.
— §3
> show a median and 99th percentile UE buffer of 2 Kb and 78 Kb, respectively.
— §3，Figure 5（x1 曲線）
> Moreover, Fig. 6 indicates that the median and 99th percentile of active UEs in one TTI is only 1 and 6, respectively.
— §3，Figure 6
- 專屬加速器利用率（本篇最貼題的數字）：
> For “x1”-generated workloads, the HA utilization is below 12% even with 10 concurrently active UEs.
— §3.3，Figure 11（單一 100-MHz 5G DU、GPU HA 的 relative busy time）
> In fact, 10 “Max” UEs concurrently active every TTI—or 85 “x4” UEs, though not shown in the figure—would be required to saturate the HA.
— §3.3
> In conclusion, modern HAs are largely underutilized by individual DUs when handling real-world workloads, which creates clear opportunities for sharing, even in a relatively far future.
— §3.3
- CPU 單核解碼延遲與 TB 大小：
> As an example, Fig. 1 (left) shows that a CPU core can decode within 1 ms TBs below 100 Kb (which correspond to a large portion of today’s real-world TBs, see §3) consuming ∼5.7× less energy than a GPU-based HA (right plot).
— §1，Figure 1
> In fact, 100% of the TBs observed in the “x1” UE profile fall within this range.
— §3.2.1，Figure 9（指 CPU 能在 1–3 ms 期限內解完的範圍）
- CPU-only 的可靠度隨負載下降：
> Conversely, the CPU-only approach can only meet the 99.999% reliability target for small loads.
— §3.1，Figure 8（CPU 池 1–32 核、D = 1／2／3 ms、負載 0–80 Mb/s）
- 解碼延遲與 MCS／SNR／RB 數的關係：Figure 9 熱圖（MCS 0–27 × SNR 1–30 dB × 50／100／150／200 RBs，約 2M 筆樣本）；HA 約快一個量級，CPU 延遲隨 TB 大小上升、GPU 延遲對 TB 大小近乎不變（§3.2.1 轉述）。
- 能耗：最低頻寬設定下 HA 耗能為 CPU 的 28 倍以上；最嚴苛頻寬設定下 HA 只比 CPU 多約 71%（§3.2.2 轉述，Figure 10）。
- CloudRIC 上的資源使用：
> for instance, 100% of the workload is assigned to the CPU pool to save energy in the case of “x1” UEs, but around 40% is allotted to the HA to protect reliability in higher-loaded scenarios with “x32” through “Max” UEs.
— §6.2.2，Figure 20(bottom)
> Increasing the CPU pool size provides more savings, but with diminishing returns as many cores remain unused.
— §6.2.2，Figure 22

####### 4.4 隨時間／流量如何變

> These traces also show remarkable burstiness at TTI level.
— §3
> For instance, Fig. 7 shows a 10-second cell traffic snapshot that reveals wide fluctuations within milliseconds.
— §3，Figure 7（縱軸 instantaneous load，Kb/ms，刻度 0–200；文中未給峰均比數值）
> However, as shown in §3 real-world workloads are bursty at small timescales.
— §7
> but the traditional RAN centralization approaches only exploit long-term traffic variations, such as day-night ones [9, 46], which is insufficient for cost-efficient RAN virtualization.
— §1
> harnessing real-time multiplexing opportunities at sub-millisecond timescales where both PHY processing latencies and user loads fluctuate [19]
— §1
> Therefore, CloudRIC must manage sudden upswings of requests (which saturate the LPUs and force radio grant limiting) alternating to low-demand periods (where all grants can be accommodated but resource utilization remains low).
— §6.2.1

「為最壞情況預留」與其代價：

> However, carrier-grade vRANs today are expensive and energy-hungry, as they rely on hardware accelerators (HAs) that are dedicated to individual distributed units (DUs).
— Abstract
> Dedicating HAs to individual DUs results in dramatic under-utilization of expensive resources with real-world workloads, which supports our strategy of HA pooling
— §1（Contributions）
> Note that, because resources are no longer over-dimensioned, rare peak loads risk violating deadlines, which compromises reliability.
— §1
> This is due to the burstiness inherent to real workloads, discussed in §3, which occasionally introduces peaks that exceed the computing capacity.
— §3.4.3
> However, “Industry-std” matches the dependability of CloudRIC by largely over-dimensioning the computing capacity, which yields the worst cost-efficiency performance.
— §6.3.1
> “Industry-std” uses a dedicated in-line HA co-located with every DU, which is the conventional approach in the industry today.
— §6.3.1

與 Agora 的關係（專用核）：

> However, Agora is not suitable for shared computing platforms as it relies upon dedicated CPU cores to provide deterministic computing latency.
— §7

####### 4.5 能證明什麼／不能證明什麼

- 能證明：(1) 以三國實網 cell 的排程 trace 重放時，單一 DU 專屬的 FEC 加速器利用率 <12%（x1、10 個同時活躍 UE）；(2) 真實 cell 在 TTI 尺度下活躍 UE 極少（中位數 1、P99 為 6）且負載在毫秒內劇烈起伏；(3) 「每 DU 配一顆專屬加速器」是以超額配置換可靠度；(4) FEC 的 CPU 延遲取決於 TB 大小、MCS、SNR、RB 數。
- 不能證明：(1) 整個 DU／PHY 的 CPU 佔用——只量 LDPC 解碼（FEC）；(2) 商用 DU 的實際利用率——加速器是 NVIDIA V100 GPU＋「commercial driver」，RU／UE 為模擬，"Industry-std" 基線也是模擬的：
> To test this approach fairly, we simulate as many in-line HAs as DUs
— §6.3.1
  (3) 峰均比的具體數值——Figure 7 只有圖，內文無數字；(4) x4–x128 是把實網 trace 按倍率放大的推估情境，不是實測；(5) ACC100／ACC200／X100 的結論來自對 V100 量測值的縮放（αlat、αpwr），非實測；(6) 未涵蓋 massive MIMO、mmWave。

####### 4.6 自行量測 vs 引用

- 作者自量：三國 cell 的 trace 統計（Figure 5–7）、CPU／GPU 解碼延遲與能耗資料集（Figure 1、9、10，約 2M 樣本，公開於 Zenodo）、HA 利用率（Figure 11）、可靠度（Figure 8、12、19–23、Table 3–4）。
- 引用廠商／他人：
> More broadly, an Intel ACC100 ASIC and an NVIDIA V100 GPU consume up to 52W and 250W respectively [48, 62], i.e., 20-82% of the overall consumption of a commodity server [33].
— §1（[48] NVIDIA 規格、[62] Silicom 規格、[33] 伺服器功耗模型綜述）
  另：Table 1 的單價（CPU 核 $110、GPU $8000、FPGA $4000、ASIC $3000，作者註明為 2022 年 12 月所見市價）；「71% 美國營運商擬於 2025 前做 RAN pooling」引自 Heavy Reading [28]；流量 CAGR 25–30% 引自 Ericsson [16]；「TTI 尺度負載低／突發」並稱與 [19]（Concordia）、[55] 一致。


---

### 附錄 C：Atlas／Slingshot／OAI intensive／ALARM／Pramanik／Tran／Wang & Hu

##### 筆記 C：RAN 元件 CPU 佔用與隨流量變動（七份來源）

說明：英文引文皆為原文逐字連續片段（已由 verify.py 對 `*.read.txt` 比對）。每句後方括號為節號／圖表。七份檔案皆以 Read 逐段讀到檔尾（含參考文獻）。
凡未加引號的數字（例如迴歸係數）為筆記者依原文公式轉述，非逐字引文。

---

###### 1. Atlas — Enabling Resilience in Virtualized RANs with Atlas（atlas.read.txt）

**1. 發表狀態（檔上所印）**："ACM MobiCom '23, October 2–6, 2023, Madrid, Spain"；另印 ACM ISBN 978-1-4503-9990-6/23/10、https://doi.org/10.1145/3570361.3613276。作者單位 Microsoft／Rice／Harvard／UT Austin。

**2. 硬體與組態**
- "We use three HPE Telco DL110 servers, each with one Intel Xeon 6338N CPU"〔§7 Testbed hardware〕；同段另載 Intel E810 100 GbE NIC、Intel ACC100（PHY 前向糾錯加速）、FoxConn O-RAN RU 100 MHz 4x4 MIMO 3.5 GHz、Arista 7170 Tofino 交換器、5 個商用 UE（Raspberry Pi＋Quectel 模組、OnePlus Nord N10）。檔上未印 6338N 的核數。
- "We use Intel FlexRAN v22.03 for the PHY, CapGemini's 5G stack for the higher DU and CU layers, and Metaswitch's Fusion 5G Core."〔§7 Software〕；real-time Linux kernel v5.15。
- "We run the primary and secondary DUs and the CU on different servers."〔§7 Software〕— 主 DU、備援 DU、CU 各佔一台伺服器，共 2 個 cell（PCI 11、51）。
- 負載：iperf，單 UE 下行 TCP 目標 40 Mbps；五 UE 各下行 8 Mbps／上行 2 Mbps。屬極輕載。

**3. 與 CPU 佔用有關的句子（本文無 DU CPU 利用率量測）**
- "A DU server typically hosts several (e.g., ten) cells, and a CU server hosts hundreds of DUs."〔§2.1〕— 背景敘述（無引註、非量測）：一台 DU 伺服器典型承載約十個 cell。
- "vRANs operate with tight CPU and latency budgets, so any overhead must be carefully considered."〔§2.3〕— 定性敘述。
- "To tolerate the failure of a DU server in an edge datacenter with N primary DUs (one per server), Atlas maintains a shared backup DU on a separate server that can take over if any of the N DUs fail."〔§5.1〕— N+1 備援：N 台主 DU 共用一台專用備援伺服器。
- "During failure-free operation, the backup DU performs no work (e.g., PHY signal processing or MAC scheduling), so it can run in a low power mode."〔§5.1〕— 備援 DU 閒置時「不做事、可低功耗」，為設計宣稱，文中沒有給備援 DU 的 CPU 佔用或功耗數字。
- "For reactive failovers, we keep a backup DU always running as a hot standby."〔§7 Software〕。
- "Our eBPF hooks in the PHY, MAC, and RRC layer add at most 2 µs per TTI."〔§7.4 CPU and latency overhead〕— 唯一的 CPU 類量測，量的是 Atlas 自身 hook 的額外開銷（同段稱約佔 PHY／MAC 500 µs TTI 預算的 0.4%），不是 DU 的佔用。

**4. 隨時間／流量如何變**：本文未量測 CPU 佔用隨流量變動。僅在背景提到負載感知的裝箱是 vRAN 效率特性："Such constraints will limit the benefits of virtualization, such as load-aware dynamic RU-to-server bin packing (called BBU pooling [42]), an important vRAN feature for efficiency."〔§2.4〕。

**5. 能證明／不能證明**
- 能：（a）商用級 vRAN（FlexRAN＋CapGemini）實驗床的典型形態是「DU 專用伺服器」，韌性設計需額外一台常駐熱備援 DU 伺服器（N+1）；（b）作者把「BBU pooling／負載感知裝箱」視為重要但受限的效率手段；（c）部署規模參考："Cost should also be kept to a minimum, considering the large scale of DU deployments (e.g., Dish and Rakuten report more than 5K DU sites in their networks [38, 48])."〔§2.3，引自廠商／媒體〕。
- 不能：不能佐證「基頻運算需求隨流量劇烈變動」或「最壞情況預留造成閒置」的量值；無核數、無利用率、無時間序列。「一台 DU 伺服器約十個 cell」沒有引註也沒有量測。

**6. 自量 vs 引用**：自量＝hook 開銷 2 µs、遷移／failover 中斷時間（非 CPU）。引用＝5K DU sites（[38, 48]）、BBU pooling（[42] O-RAN）。背景陳述（十個 cell、tight CPU budgets）無來源。

---

###### 2. Slingshot — Resilient Baseband Processing in Virtualized RANs with Slingshot（slingshot.read.txt）

**1. 發表狀態（檔上所印）**："ACM SIGCOMM '23, September 10–14, 2023, New York, NY, USA"；另印 ACM ISBN 979-8-4007-0236-5/23/09、https://doi.org/10.1145/3603269.3604841、「14 pages」。

**2. 硬體與組態**（Table 1）
- 伺服器 3 台 HPE Telco DL110、Xeon 6338N；Intel ACC100（LDPC）；Intel E810 100 GbE；Tofino 版 Arista 7170；Realtime Linux kernel 5.15；PHY＝Intel FlexRAN v20.11／v21.03／v21.11；L2+＝CapGemini 5G Solution 與 Intel testmac；核心網 Metaswitch Fusion Core。檔上未印核數。
- "We use a four-antenna RU with 100 MHz bandwidth and 30 KHz subcarrier spacing (i.e., 500 µs TTIs)."〔§8〕；TDD「DDDSU」；三種商用 UE。兩台跑主／備 PHY，一台跑 L2+。
- 負載：視訊 500 Kbps、iperf TCP／UDP（上行約 15.8 Mbps、下行 100 Mbps）；高負載以 "To generate a higher load not currently possible in our testbed, we use FlexRAN's test-mode MAC to send traffic at up to 3.4 Gbps."〔§8.7〕產生，但該負載只用來量 Orion 延遲，不是量 CPU。

**3. 與 CPU 佔用有關的句子**
- "on the vRAN's PHY layer, which has the highest CPU cost and software complexity, and the tightest realtime latency deadlines among all vRAN layers"〔§1〕— 定性：PHY 是 vRAN 各層中 CPU 成本最高者。
- "The PHY layer is at one extreme, with no hard state, very high compute usage, and strict latency requirements."〔§10〕— 定性。
- "Figure 1 shows a typical vRAN deployment that statically provisions vRAN servers to handle specific radios."〔§1〕；"Dedicated commodity servers in the edge datacenter run the RAN's different layers as bare-metal or containerized Linux applications."〔§2.2〕— 現行部署＝靜態配置、專用伺服器。
- "Also, naïvely maintaining the compute-intensive secondary PHY by duplicating the primary PHY's processing results in a 100% compute overhead for resilience."〔§3.1 C-1〕— 若備援 PHY 複製主 PHY 的實際運算，韌性成本＝100% 額外運算。
- "Third, it requires additional CPU cores (around 10% of total PHY cores with FlexRAN as the PHY) to be dedicated to the software middlebox."〔§5〕— 軟體版 fronthaul middlebox 需額外約佔 PHY 總核數 10% 的專用核（無絕對核數）。
- "The PHY generates no significant computational work for null requests"〔§6.2〕— 備援 PHY 只收 null FAPI（無 UE 項目）時不產生顯著運算。
- "To estimate the CPU cost for a secondary PHY, we measure the marginal cost of adding the PHY to a server that is already running one primary PHY."〔§8.5〕— 量測方法：在已跑一個主 PHY 的伺服器上加一個備援 PHY 的邊際成本。
- "We find that our use of null FAPI requests makes the PHY compute overhead of secondary PHYs negligible: FlexRAN reports no significant increase in its CPU or FEC accelerator usage."〔§8.5〕— 結果僅為定性「無顯著增加」，依據是 FlexRAN 自報，沒有百分比或核數。
- "In real deployments, Slingshot will co-locate primary and secondary PHYs for different RUs within PHY processes, i.e., our design does not require dedicated servers to run just secondary PHYs."〔§8〕— 作者主張實際部署不需專用備援伺服器（設計主張，非實測）。

**4. 隨時間／流量如何變**：本文未量測 CPU 佔用隨流量變動。間接訊息：null FAPI（零 UE）時 PHY 幾乎無運算量，表示 FlexRAN PHY 的運算量取決於被排程的工作而非固定值，但沒有給曲線或數字。相關工作段提到依負載裝箱的想法只有模擬："Sigwele et al. [68] present an approach to bin-pack RUs to the fewest servers during low load to improve LTE's energy efficiency."〔§9〕；"Due to the lack of systems support for dynamically remapping RUs to PHYs, these projects evaluate their benefits only in simulation"〔§9〕。

**5. 能證明／不能證明**
- 能：（a）一手系統論文確認 PHY 為最吃 CPU 的層、現行為靜態配置專用伺服器；（b）「熱備援若照抄運算＝100% 開銷」與「null FAPI 備援＝邊際開銷不顯著」的對比，可當作「閒置 PHY 佔用可壓到很低」的定性佐證；（c）動態 RU-to-PHY 重映射在 2023 年前缺乏系統支援、效益只在模擬中評估。
- 不能：沒有 PHY 的 CPU 利用率、核數、每 slot 處理時間，也沒有任何隨流量變動的量測；「不顯著」未量化；高負載 3.4 Gbps 用的是 test-mode MAC 而非真實 UE。

**6. 自量 vs 引用**：自量＝備援 PHY 邊際開銷（定性）、軟體 middlebox 約 10% PHY 核（作者自己的 DPDK 版本）、最大封包間隔 393 µs、Orion 延遲低於 200 µs。引用＝Sigwele 等依負載裝箱（[68]，模擬）、vRAN 營運商要求 sub-10 µs 執行緒中斷時間（[18] VMware 白皮書）。

---

###### 3. An intensive vRAN deployment with OpenAirInterface（oai_intensive.read.txt）

**1. 發表狀態**：檔上僅印 "arXiv:2605.22638v1 [cs.NI] 21 May 2026"（作者 Romain Beurdouche、Raymond Knopp，EURECOM）；檔上沒印刊登處。

**2. 硬體與組態**
- 三套系統（§2.2）：HPP＝AMD EPYC 9575F，64 核 Zen5，最高 5 GHz，無加速器；EP-RFSoC＝AMD EPYC 8534P，64 核 Zen4c，最高 3.1 GHz，加 AMD T2 Telco Accelerator Card；vRANP＝Intel Xeon Gold 6433N，32 核，最高 2.7 GHz，內建 vRAN Boost。皆 128 GB DDR5、Intel E810-C-Q2 NIC、realtime kernel。
- 軟體：OpenAirInterface，主線標籤 "2026.w06" 加上未合併的開發分支；LDPC 經 DPDK BBDev（O-RAN AAL）卸載。
- 每個 gNB：4T4R、100 MHz、band n77、numerology 1（TTI 500 µs）、TDD DDDSU、O-RAN 7.2 fronthaul；每個實例一個 Docker 容器、核心隔離。
- 實例數：HPP 最多 5、EP-RFSoC 7、vRANP 3。只有一個實例接真 RU，其餘用 OAI "phy-test" 模式模擬一個 UE 連線。
- 負載："The emulated UE uses entirely all the DL and UL slots but not the shared slot due to a limitation of the UE connection emulation."〔§4.1〕— 即固定滿載（DL 4 層 MCS 27、UL 2 層 MCS 16），不是變動流量。
- "Following the directives from the OpenAirInterface documentation, we also set the processor core frequency to its maximum, disable the idle states of the processor cores and set their frequency governor to performance."〔§4.2〕— 頻率拉滿、關閉 idle state。

**3. 量到的佔用數字與條件**
- 每實例核數："the requirements for cores of one gNB instance of our scenario would be of 13 cores according to the materials we had at our disposal"〔§4.2〕→ "For the interest of optimizing the processor resource usage by our deployment, we reduced the number of required processors to 8 on the three target systems."〔§4.2〕；"We managed to reduce the thread pool to 4 cores on the three target systems."〔§4.2〕。8 核＝4 個單一任務核（DPDK IO、DPDK worker、L1 TX、L1 RX）＋2 個與 thread pool 重疊的核＋2 個純 thread pool 核。
- 容量："On this system, gNB instances manage to execute for a maximum of 5 instances instead of the 7 expected."〔§4.3 Functionality〕— 64 核 HPP 預期 7 個只跑得動 5 個，剩 16 核閒置；作者推測與頻率下降有關（約 4900 → 4660 → 4260 MHz）。
- 每 slot 處理時間（Figure 3、4；一秒內的分布，接真 RU 的那個實例，吞吐測試中）：
  - "The maximum UL decoding time jumps from 200µs to 497µs (+149%) while the median only increases from 155µs to 177µs (+14%)."〔§4.3 Channel coding，EP-RFSoC，1 vs 7 實例〕
  - "The maximum of the DL High-PHY processing time increased from 1175µs for 1 instance to 1921µs for 7 instances (+63%) while the median increased from 545µs to 612µs (+12%)."〔§4.3 Global High-PHY，EP-RFSoC〕；同段 UL High-PHY 最大值 1942 → 2225 µs、中位數 1661 → 1851 µs。
- 功耗（Redfish 量電源輸入，滿實例＋吞吐測試）："The total consumption of the HPP system with 5 gNB instances is 534W which is almost 107W per instance."〔§4.3 Energy efficiency〕；同段 EP-RFSoC 7 實例 309 W（約 45 W／實例）、vRANP 3 實例 268 W（約 90 W／實例）。

**4. 隨時間／流量如何變（逐字）**
- "Depending on the employed modulation and coding and on the number of UEs scheduled on one slot, the number of CBs — or code segments — processed in one slot can vary from 1 to 132 for a 100MHz 4T4R RAN."〔§3.1〕— 每 slot 工作量（碼塊數）隨 MCS 與被排程 UE 數在 1～132 間變動（規格推算，非量測）。
- "Of course, the balance between UL and DL traffic greatly influences the share of computing consumed by the dominant UL and DL components in the whole High-PHY."〔§2.1〕— 定性。
- 量測面只有「實例數 1 → 最大」的變化（中位數 +9～+14%，最大值 +63～+181%），沒有對流量做掃描。

**5. 能證明／不能證明**
- 能：（a）2026 年開源堆疊在 100 MHz 4T4R 下每個 DU 需 8 個「專用、隔離、頻率拉滿、不進 idle」的核——這正是「為最壞情況靜態預留」的具體組態；（b）作者自承此作法違背 vRAN 共享原則："This is a major divergence from a fundamental principle of virtualized RAN as the requirements for dedicated processor resources prevent from sharing these resources concurrently with other vRAN instances or even with other best-effort tasks."〔§5.2〕；（c）共享加速器時尾端延遲暴增而中位數幾乎不動；（d）GPP 未被用滿時有優化空間："Nevertheless, GPPs enable some optimization to increase their efficiency when they are not used at their full potential by a vRAN."〔§6〕。
- 不能：沒有 CPU 利用率（%）數字，也沒有隨流量變動的量測（負載固定滿載）；無法直接給出「閒置比例」；HPP 剩 16 核閒置是 core complex 邊界與穩定性造成，不是流量低造成。處理時間分布只取一秒、單一實例。arXiv 預印本，檔上無同儕審查資訊。

**6. 自量 vs 引用**：自量＝核數配置、可承載實例數、處理時間分布、時脈、功耗。引用／規格推算＝1～132 碼塊（由規格推得）、13 核需求（OAI 官方 CI docker-compose [11]）、T2 加速器標稱吞吐 35／12 Gbps（廠商）、能源佔 OPEX 最高 40%（China Mobile [1]）。

---

###### 4. ALARM — Adaptive Layer-Aware Resource Management for Power-Efficient vRANs（alarm.read.txt）

**1. 發表狀態**：檔上僅印 "arXiv:2609.24765v1 [cs.NI] 21 Sep 2026"（CEDRIC Lab, CNAM, Paris）；檔上沒印刊登處。

**2. 硬體與組態**
- "The gNB is implemented using srsRAN 5G [7], deployed on Odroid H4 (8-core Intel Core i3 @ 1.8 GHz) and Raspberry Pi 5 (4-core ARM Cortex-A76 @ 2.4 GHz) single-board computers."〔§IV-A〕；RU＝USRP B210；UE＝一支商用 5G 手機；核心網 Open5GS。srsRAN 版本檔上未印。
- "The system uses a 30 kHz subcarrier spacing (TTI = 0.5 ms) with a fixed 64-QAM MCS (index 27) over a single and dual 20 MHz channel."〔§IV-A〕；UE 貼近天線以排除通道影響。
- 負載：端到端資料率 10–50 Mbps（Study II）；Study I 的延遲圖為 50 Mbps。產生工具檔上未寫。
- 執行緒：Default 共 18 條（11 條資料面＋7 條控制）；Uniform 7 條；ALARM 5 條（L:2, U:1, D:1, Up:1）。

**3. 量到的佔用數字與條件**
- 各層佔比："physical layer threads collectively consume approximately 82% of total CPU resources, while upper layer processing accounts for only 18%"〔§IV-B、Fig. 2〕；圖上平均值標示為 48.6、20.8、17.8、12.8（%），圖例順序為 Low PHY／Upper Layers／UL High PHY／DL High PHY，對應關係因文字抽取無法確認，只有 Upper Layers 約 18% 與內文一致。
- 每核利用率（Odroid，Fig. 4）："In Default and Uniform scenarios, seven cores exhibit high utilization ranging from 56% to 93% in Default and averaging 65.5% in Uniform"〔§IV-C〕。
- 總 CPU 利用率：Uniform 383% → ALARM 301%（§IV-C 內文；8 核機，多核合計）。Default 的數值在 Fig. 6 上，因文字抽取無法確認對應。
- 功耗："ALARM achieves 29-33% power reduction versus Default and 11-19% versus Uniform, demonstrating that traditional vRAN deployments waste nearly one-third of their energy budget on resource over-provisioning"〔§IV-C、Fig. 3〕；動態調適 ALARM 4.9 W vs Uniform Adaptation 5.4 W（Table II）。
- PHY 處理時間：50 Mbps 下 DL PHY 每個 slot 都低於 500 µs（Fig. 5）；10–30 Mbps（PRB 14.6–29.1）偶有逾時但屬暫態；"At 40 Mbps without adaptation, the system crosses into capacity shortage."〔§IV-D〕— 40 Mbps（PRB 37.2）時最小組態（各層 1 條執行緒、1.1 GHz）容量不足。
- "moderate CPU utilization (60%) can still cause TTI violations if workload parallelization is insufficient"〔§III-C〕— PHY 在 60% 利用率下仍可能違反 TTI，平均利用率不是 PHY 的可靠飽和指標。

**4. 隨時間／流量如何變（逐字）**
- "Given the complexity of processing physical tasks within sub-millisecond slots, per-TTI computational load is high and primarily driven by the number of allocated PRBs [17]."〔§III-C，引 [17] RT-OPEX〕
- "The physical layer dominates processing time [2], [4], with load depending strongly on radio parameters and allocated Physical Resource Blocks (PRBs) [5]."〔§I，引用〕
- "Each layer maintains an approximately constant share of total CPU utilization across traffic types [4]."〔§III-A，引 [4] 5GPerf〕— 各層「佔比」跨流量大致恆定（絕對量仍隨流量變）。
- "The sharp CDF transitions reflect power shifts between idle and active transmission states."〔§IV-C〕— 功耗在閒置／傳輸兩態間跳變（時間面唯一的自量觀察）。

**5. 能證明／不能證明**
- 能：（a）過度配置的一手量測："Traditional uniform resource control approaches satisfy peak demands of compute-intensive layers but over-allocate to lighter layers."〔§I〕與上面 29–33% 功耗浪費；（b）PHY 約佔 gNB CPU 的 82%；（c）所需執行緒數隨流量階梯上升（30 → 40 Mbps 需加 PHY 執行緒）；（d）業界做法是關掉省電機制："Consequently, vRAN deployments [6] carefully constrain or entirely disable Linux-based power management features to avoid performance degradation."〔§II，引 Intel 白皮書 [6]〕。
- 不能：平台是單板電腦（Odroid／Raspberry Pi）＋USRP、20 MHz、單一 UE、固定 MCS，不代表商用 100 MHz DU 伺服器；沒有 CPU 佔用對時間的序列，流量只有 10–50 Mbps 五個靜態點；「浪費近三分之一」是功耗不是核數；arXiv 預印本。

**6. 自量 vs 引用**：自量＝82%／18%、每核利用率、425／383／301%、功耗、處理時間、違反資料量 666.3 KB。引用＝PHY 主導（[2] Concordia、[4]）、負載由 PRB 驅動（[5] Tran 2017、[17] RT-OPEX）、各層佔比恆定（[4]）、RU 佔 60–80% 功耗（[1]）、P/C-state 反應延遲（[9]）。

---

###### 5. Characterizing the Computational and Memory Requirements of Virtual RANs（srsran_char.read.txt）

**1. 發表狀態**：檔上僅印 "arXiv:2201.00673v1 [cs.NI] 3 Jan 2022"（Pramanik／Ksentini／Chiasserini；Politecnico di Torino、EURECOM）；檔上沒印刊登處。

**2. 硬體與組態**
- "The edge host is equipped with an Intel i7-7700HQ 4-cores CPU and 8 GB of DDR4 RAM"〔§III-A〕；§IV 另寫 Intel Core i7-7700HQ 2.80 GHz。UE 端 i7-8550U 4 核 16 GB。Ubuntu 18.04。
- 軟體：srsRAN（srsENB＋srsEPC＋srsUE，LTE Release 9，FDD），版本號檔上未印；USRP B210，UHD v3.15。
- "The eNB is configured in band 7 (FDD) and the transmission bandwidth has been set to 10 MHz, corresponding to 50 RBs."〔§III-B〕；1 個 eNB、1–4 個 srsUE；30 dB 衰減器，SINR ≥ 25 dB。
- BIOS 效能管理功能（TurboBoost、Hyper-thread、SpeedStep）開啟、C-states 關閉；srsRAN 以 root 啟用即時優先權。
- 負載：iperf UDP 下行 9／15／21／30 Mbps（對應 12／24／36／50 RB，使配置的 RB 全被佔用）。

**3. 量到的佔用數字與條件**
- 量法："Specifically, the percentage of consumed CPU is collected by sampling the top reports every second, over a period of 200 seconds."〔§IV〕；10 次實驗平均＋95% 信賴區間。單位是「單一 CPU 的百分比」。
- 單 UE、50 RB、30 Mbps："for MCS= 27, a single user consumes around 51% of a single CPU of the edge node"〔§IV-A、Fig. 2〕；擬合為 MCS 的線性函數，斜率約 0.43%／MCS、截距約 39.6%（MCS 0–27 只差約 12 個百分點）。
- 單 UE、MCS 27："We notice that the CPU utilization increases as the number of occupied RBs increases, with a maximum of 51% for a single UE."〔§IV-A、Fig. 3〕；擬合斜率約 0.29%／RB、截距約 37.0%。
- 多 UE、36 RB、21 Mbps："the average CPU consumption with four UEs is 62% of a single CPU, i.e., about 30% more than with one UE"〔§IV-A、Fig. 4〕。
- 迴歸（36 RB、MCS 27）：斜率約 4.1%／UE、截距約 44.9%，R-squared 99%；"Specifically, every additional UE is expected to entail about 4.1% of increase in CPU usage at the eNB; it follows that 15 users will easily consume up to 100% of a CPU."〔§IV-A〕— 15 個使用者為外插，實測只到 4 個 UE。
- 記憶體：4 個 UE 時 3.24 GB，比 1 個 UE 多 20% 以上（§IV-B）。

**4. 隨時間／流量如何變（逐字）**
- "for a fixed value of the MCS index, the average CPU consumption of the eNB increases significantly as the number of users increases, although the traffic load is kept constant"〔§IV-A〕— CPU 隨「使用者數」上升，即使總流量固定。
- "We notice that the CPU utilization increases as the number of occupied RBs increases, with a maximum of 51% for a single UE."（隨 RB）、"for MCS= 27, a single user consumes around 51% of a single CPU of the edge node"（隨 MCS）。
- 無時間序列：每個點是 200 秒平均。

**5. 能證明／不能證明**
- 能：（a）最貼近本大題的問題陳述："In particular, computing resources are typically pooled inefficiently since most of the implementations over dimension computing capacity to cope with peak demands in real-time workloads [7], [8]."〔§I，引 [7] CARES、[8] Rost 等〕與 "To solve the above issues, it is critical to dynamically adapt the resources allocation to the temporal variations of the demand across vRPAs [9]."〔§I，引 [9] CloudIQ〕；"The work in [9] is one of the first experimental studies that characterize the potential savings in compute resources when exploiting the variations in the processing load across base stations."〔§II〕；（b）一手數據：軟體 eNB 的 CPU 佔用對 MCS、RB、UE 數皆線性；（c）截距很高（零負載外插仍約 37–45% 的一個核），顯示有相當的與流量無關的基礎佔用。
- 不能：LTE 10 MHz、SISO、筆電級 4 核 CPU、最多 4 UE、最高 30 Mbps，不能代表 5G 100 MHz DU；量的是 200 秒平均值而非每 subframe 尖峰，無法顯示「劇烈」變動幅度（MCS 0→27 僅約 +12 個百分點）；「為尖峰過度配置」那句是引用別人，本文沒有量閒置比例；arXiv 預印本，檔上無刊登資訊。

**6. 自量 vs 引用**：自量＝全部 CPU／記憶體百分比與迴歸。引用＝過度配置（[7]、[8]）、需依需求時間變化動態調整（[9]）。

---

###### 6. Tran, Younis, Pompili — Understanding the Computational Requirements of Virtualized Baseband Units…（tran1706.read.txt）

**1. 發表狀態（檔上所印）**："arXiv:1706.06251v1 [cs.NI] 20 Jun 2017"；頁首另印 "IN PROCEEDINGS OF THE IEEE INTERNATIONAL CONFERENCE ON AUTONOMIC COMPUTING (ICAC), JULY 2017"。

**2. 硬體與組態**
- "For the physical sever hosting the BBU, we use a Dell Precision T5810 workstation with Intel Xeon CPU E5-1650, 12-core at 3.5 GHz, and 32 GB RAM."〔§III-A〕；Ubuntu 14.04、kernel 3.19.0-91-lowlatency。注意同文 §III-B 又寫 eNB 機為「12 cores…Intel i7 processor core at 3.6 GHz」，兩處描述不一致。
- "The VM hosting the BBU is configured with 4 virtual cores and 8 GB RAM in a VMware hypervisor, running on a physical machine with 12 cores, 3.5 GHz"〔§IV-A〕— BBU 跑在 VMware VM 內（4 vCPU、8 GB）。
- 軟體：OpenAirInterface LTE（openairinterface5g＋openair-cn），版本檔上未印。
- "our C-RAN experimental testbed consists of one unit of UE and one unit of eNB, both implemented using the USRP B210 boards and running on OAI"〔§III-B〕；LTE FDD band 7，5／10／20 MHz（25／50／100 PRB），MCS 0–27；USRP B210；eNB 與 UE 以可調衰減器直連（無干擾）。
- "In order to achieve a high performance for our testbed, all power-management features in the BIOS, C-states, and CPU frequency scaling have been turned off."〔§III-A〕。
- 負載：iperf UDP 由 eNB 送往 UE（延遲測試用 500 個 ICMP 封包）。

**3. 量到的佔用數字與條件**
- CPU 利用率（top；Fig. 8）："By setting the CPU frequency of the OAI eNB to 3.5 GHz, we have seen that the highest CPU consumption occurred at MCS 27, corresponding to 72%, 80%, and 88% when PRBs are 25, 50, and 100, respectively."〔§IV-C〕— 單位未說明是佔 VM 全部 vCPU 或單核。
- 每 subframe 處理時間（OAI profiler，RDTSC 時戳；Fig. 7）：MCS 27 下圖軸範圍約 250–650 µs（圖上數值，非內文），隨 CPU 頻率（橫軸 1.5–3.5 GHz）下降；"It can be seen that the processing time dramatically decreases when the CPU frequency increases."〔§IV-B〕。擬合模型為「PRB 相關係數除以頻率＋MCS 相關項＋常數」（Table II：PRB 25／50／100 對應係數 900／940／970；MCS 0→27 對應項 0→75 µs；表格抽取後排列混亂，此對應為依數值順序推定）。只有平均值，無最大值或分布。
- "We have recorded that the minimum CPU threshold frequency to run OAI in our scenario is 2.5 GHz."〔§IV-A〕— 低於 2.5 GHz 時 eNB 與 UE 偶爾失去同步；建議 2.8–3.5 GHz。
- "We can conclude that the total processing time and computing resources were mainly spent on the modulation, demodulation, coding, and decoding."〔§IV-C〕— 各階段佔比只有定性結論，無逐模組數字。
- CPU 對下行吞吐的線性擬合（Fig. 9）：斜率約 0.62%／Mbps、截距約 21.4%。

**4. 隨時間／流量如何變（逐字）**
- "It is shown that the processing time and CPU utilization of the BBU increase with the Modulation and Coding Scheme (MCS) index and with the number of allocated Physical Resource Blocks (PRBs)."〔摘要／貢獻〕
- "The flexible reconfigurability of the virtualized BBU allows for it to be dynamically resized 'on the fly' in order to meet the fluctuations in capacity demands."〔§I〕；"However, determining the computational resources of a virtualized BBU (VM) that is capable of providing adequate processing capabilities with respect to the traffic load presents non-trivial challenges."〔§I〕— 動機敘述（無量測）。
- 無時間序列。

**5. 能證明／不能證明**
- 能：（a）早期（2017）一手量測：BBU 的 CPU 利用率與每 subframe 處理時間隨 PRB、MCS 上升，且 CPU 對吞吐近似線性、截距約 21%（即有相當的與流量無關的固定佔用）；（b）頻寬 5→20 MHz 在 MCS 27 下 CPU 由 72% 升到 88%。
- 不能：（a）Fig. 9 的橫軸吞吐是算出來的不是量到的："Based on the MCS index used in each experiment, we can calculate the corresponding DL throughput by multiplying the bit rate by the number of bits in the modulation scheme."〔§IV-C〕；（b）單 eNB、單 UE、LTE、VM 內、USRP 直連，無多 cell、無時間變動；（c）硬體描述前後不一致、CPU% 的基準未定義；（d）沒有量「為最壞情況預留導致閒置」；（e）ALARM 把本文當作「負載取決於 PRB」的出處，屬於二手引用鏈。

**6. 自量 vs 引用**：自量＝CPU%、處理時間、RTT、吞吐對衰減。計算值＝Fig. 9 的吞吐。引用＝C-RAN 統計多工增益等效益（[13]–[15] 等）、40 km 光纖距離（[1]）。

---

###### 7. Wang & Hu — Performance Analysis of 5G NR vRAN Platform and its Implications on Edge Computing（par10252985.read.txt，短文）

**1. 發表狀態（檔上所印）**："2020 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)"；"DOI 10.1109/ISPASS48437.2020.00037"；頁碼 215–217。

**2. 硬體與組態**
- "We choose Intel Xeon machine (Xeon w-2194 @ 2.30GHz) for gNB and Intel Core machine (i9-9900X @ 3.50GHz) for UE."〔§I〕；Ubuntu 16.04。檔上未印核數。
- 軟體：OpenAirInterface5g-nr（gNB 與軟體 UE），版本未印；"Both testbeds are implemented with a real RF front-end (Ettus X310 USRP)."〔§I〕。
- 1 個 gNB、1 個 UE；頻寬、天線數、MCS、流量大小與產生方式檔上皆未寫。邊緣應用：PARSEC 3.0 的 vips、x264。

**3. 量到的佔用數字與條件**
- "we observe that for OpenAirInterface5g-nr gNB, the CPU utilization does not make a large difference during the two stages"〔§III、Fig. 4〕；"The gNB's CPU utilization is around 160%"〔§III〕— gNB 在「流量進來前／後」都約 160%（多執行緒合計，超過 100% 代表多於一核）。
- "the UE's CPU utilization is around 180%. After the traffic coming in, the UE's CPU utilization decreases to 160%."〔§III〕— UE 反而由 180% 降到 160%（同步／偵測執行緒結束）。
- "The thread which handles zero copy reception mechanism consumes the majority of the CPU resource."〔摘要〕；"We observe the CPU consumption of current zero copy reception is high whether there is traffic or not."〔§II〕— 佔用主要來自 zero_copy_recv 收樣本的執行緒，與流量無關。gNB 主導執行緒：zero_copy_recv、thread_FH、nr-softmodem（Fig. 3，無逐字數字）。
- "both gNB and UE consume 1.70GB memory throughout the two stages"〔§III〕。
- 共置："We observe that the performance of the OpenAirInterface5g-nr application does not degrade even though it is sharing the same core with the edge computing applications."〔§V〕；"The prolonged time for MEC applications range from 1.4X to 3.5X."〔§V〕— 靠即時優先權，vRAN 不受影響，邊緣應用被拖慢。

**4. 隨時間／流量如何變**：只有「有流量 vs 無流量」兩個狀態，gNB 幾乎不變："we observe that for OpenAirInterface5g-nr gNB, the CPU utilization does not make a large difference during the two stages"。時間尺度、取樣方式檔上未寫。

**5. 能證明／不能證明**
- 能：提供一個「反向」證據——早期 OAI 5G NR gNB 的 CPU 佔用幾乎與流量無關（閒置時也約 1.6 核），因為 I/O 收樣本執行緒持續忙等；即「閒置時仍佔用」而不是「隨流量劇烈變動」。
- 不能：2020 年早期 OAI NR 原型、單 UE、流量大小未知（很可能極低），不能推論高負載行為；無頻寬／MCS／PRB 條件；只有平均值兩點、無分布；三頁短文（poster 類），細節不足，不宜當作主要證據。與 Tran 2017、srsRAN char. 的「隨 PRB／MCS／UE 線性上升」結論方向不同，引用時須並列說明條件差異。

**6. 自量 vs 引用**：全部數字為作者自量（CPU%、記憶體、MEC 執行時間倍率）；無引用廠商數字。

---

###### 跨來源小結（對應研究大題）

| 來源 | 有無 CPU 佔用對流量的量測 | 最有用的數字 | 條件 |
|---|---|---|---|
| Atlas | 無 | N 台主 DU＋1 台專用熱備援；hook 開銷 2 µs／TTI | FlexRAN v22.03，Xeon 6338N，100 MHz 4x4 |
| Slingshot | 無（僅備援 PHY 邊際開銷，定性） | 照抄運算的備援＝100% 開銷；null FAPI 備援＝無顯著增加 | FlexRAN v20.11–21.11，同上硬體 |
| OAI intensive | 無（固定滿載，只掃實例數） | 每 DU 8 個專用隔離核（官方素材為 13 核）；7 實例時 DL High-PHY 最大值 +63%、中位數 +12% | OAI 2026.w06，100 MHz 4T4R，EPYC／Xeon 6433N |
| ALARM | 部分（10–50 Mbps 靜態點） | PHY 佔 82% CPU；預設配置浪費 29–33% 功耗；40 Mbps 起需加 PHY 執行緒 | srsRAN 5G，單板電腦，20 MHz，單 UE |
| srsRAN char. | 有（MCS／RB／UE 數） | 單 UE MCS 27 約 51%；4 UE 約 62%；約 4.1%／UE | srsRAN LTE 10 MHz，i7-7700HQ，200 秒平均 |
| Tran 2017 | 有（MCS／PRB／頻率） | MCS 27 時 72／80／88%（25／50／100 PRB）；CPU 對吞吐線性、截距約 21% | OAI LTE，VM 4 vCPU，單 UE |
| ISPASS 2020 | 兩點（有／無流量） | gNB 約 160%，有無流量幾乎不變 | 早期 OAI 5G NR，Xeon w-2194，條件未詳 |

整體限制：七份中沒有任何一份提供「商用級 5G DU 的 CPU 佔用隨真實流量的時間序列」或直接量到「最壞情況預留造成的閒置比例」。最接近的逐字問題陳述是 srsRAN char. §I 那句（且為引用 [7]、[8]）；最接近的一手量化是 ALARM 的 29–33%（功耗、單板電腦）與 OAI intensive 的「8 個專用核、頻率拉滿、關 idle」（組態事實，非利用率）。


---

### 附錄 D：vrAIn 期刊版／Samsung／Intel／Dell／SUSE／CloudIQ／JARS

##### notes_D — RAN 元件 CPU 佔用與隨流量變動（D 組：vrAIn 期刊版、Samsung、Intel/Aspire、Dell、SUSE、CloudIQ、JARS）

格式約定：每句英文引文獨立一行，以 `Q:` 開頭，全部收錄於 quotes_D.json 並通過 verify.py。其餘文字為筆記者的中文轉述（非引文）。

閱讀完成度總表

| 來源 | 檔 | 是否讀到檔尾 | 備註 |
|---|---|---|---|
| vrAIn 期刊版 | vrain_tmc.read.txt | 是（全 19 頁） | read.txt 自約第 2400 行起（論文第 12–14 頁，§5.2 末段、§6 全節、§7.1 開頭）為逐字元斷行的亂序抽取；該段改讀同目錄的版面保留版 vrain_tmc.txt 才讀得懂大意，但字序仍被雙欄打散，**該三頁不引逐字句**，只做中文轉述並標「低信度」 |
| Samsung 白皮書 | samsung_vran.read.txt | 是（1481 行） | |
| Intel/Aspire 白皮書 | intel_openran_hw.read.txt | 是（546 行） | |
| Dell InfoHub | dell.read.txt | 是（正文 536–1551 行全讀；前後導覽選單略讀） | 圖 6–11 只有標題，圖內數字未轉成文字 |
| SUSE 部落格 | suse.read.txt | 是（正文 263–1260 行全讀） | htop／Grafana 截圖未轉成文字 |
| (a) CloudIQ | cloudiq.read.txt | 是（1606 行） | 本次新取得 |
| (b) dense vRAN | — | ✗取不到 | 見文末 |
| (c) JARS | jars.read.txt | 是（1313 行） | 本次新取得 |

---

###### 1. vrAIn 期刊版（Ayala-Romero 等）

####### 1.1 發表狀態（照檔上所印）
Q: "IEEE Transactions on Mobile Computing, 21(7), July 2022, Pp. 2652-2670"

檔首標示為 postprint/accepted version，DOI 10.1109/TMC.2020.3043100，© 2020 IEEE。作者群隸屬 Trinity College Dublin、NEC Labs Europe、UC3M、UPCT 等（學術＋NEC 研究院，非設備商產品白皮書）。

####### 1.2 硬體與組態
- 軟體堆疊：srsLTE 的 srseNB（LTE，非 5G NR），Docker 容器以 CFS CPU quota 限制每個 vRAP 的 CPU 時間份額；DSP 執行緒由即時排程改為 SCHED_NORMAL。
- 運算節點：2 核 i7-5600U @ 2.60GHz 或 4 核 i7-8650U @ 1.90GHz（Turbo Boost 與超執行緒關閉，註腳 6）；射頻前端 USRP B210。無硬體加速器。
- 無線組態：
Q: "we configure the vRAPs with SISO and 10 MHz bandwidth"
- UE：每個 vRAP 一個 srsLTE UE（單一 UE 送出聚合負載，註腳 9）；上行 UDP 為主（§6 末另測 TCP）。
- cell 數：實機 1–2 個 vRAP；離線訓練擴到 16 個 vRAP（數位分身，非實機）；§7 模擬 197 個 vRAP。
- 控制週期：每 20 秒一個 stage，每 stage 200 個取樣（§4.3）。

####### 1.3 量到的佔用數字與條件
- 問題陳述（§1，引 [4][5]，屬文獻引述而非本文量測）：
Q: "computing resources are inefficiently pooled since most implementations over-dimension computational capacity to cope with peak demands in real-time workloads"
Q: "substantial cost savings can be expected by dynamically adapting the allocation of resources to the temporal variations of the demand across vRAPs"
- CPU 與 MCS 的關係（§1，引 [5]）：
Q: "it is well known that scheduling users with higher MCS incur in higher instantaneous computational load"
- 本文自己的量測（§1，Fig. 2：SISO 10 MHz、上行滿載、高 SNR、i7-5600U 單核，橫軸 CPU 時間份額 40–70%、縱軸 MCS 0–18）：
Q: "higher modulation levels achieve higher performance, which in turn require larger allocations of computing resources"
Q: "The reason is that vRAPs have tight deadlines to decode data, which are violated when there is not enough computing capacity available, producing decoding errors like low SNR does"
- 與 SNR／負載／平台的關係（§1，Fig. 3 最大負載變 SNR、Fig. 4 高 SNR 變負載 10/30/50/70%，兩種 CPU）：
Q: "system behavior shown in Fig. 2 substantially varies with the context (SNR, load) and the platform pooling computing resources"
  同段並稱此行為高度非線性（Fig. 4 圖說亦同）。圖是熱圖（吞吐率 %），**文中沒有給「MCS x 需 y% CPU」的數值表**。
- 各層佔比（§2.1，引 [17]，文獻引述）：
Q: "PHY (de)modulation/(de)coding operations consume most of the CPU cycles of the stack"
- 每 cell 核數：§6.1（亂序頁，低信度轉述）稱依 Fig. 2–4，每個 vRAP 原型最多需要一顆完整 CPU 核；此句無法逐字引用。
- 摘要的節省幅度（對照 CPU 不知情方法）：
Q: "vrAIn provides savings in computing capacity of up to 30% over CPU-agnostic methods"

####### 1.4 隨時間／流量如何變
- 實機評估用的情境是人工合成的（Fig. 12：SNR 以改 UE 發射功率模擬約 120 秒往返；負載為 Poisson，均值每 6 個 stage 依 5–85% 最大容量變化）。作者自述：
Q: "Note that these sequences are constructed to reflect extreme scenarios with high variability."
- §7（期刊版新增）用 24 小時日流量曲線（Fig. 24b）做大規模模擬；流量樣式來源：
Q: "We simulate one regular week using synthetic traffic patterns obtained from [44], which emulate the behavior of real RANs at scale"
- 以尖峰配置（"100% provisioning"）時的節省（Fig. 26 右圖）：
Q: "vrAIn achieves between 10% and 20% of OPEX savings"
- 低配到尖峰的 85%／70% 時（Fig. 25，18:00–00:00 尖峰時段）：
Q: "vrAIn provides up to 50% and 55% throughput gains over our legacy scheme when, respectively, the computing capacity is under-provisioned to 85% and 70% of the peak load"

####### 1.5 與會議版的差異（期刊版自述的新增內容）
Q: "We propose and evaluate an offline training method, suitable for real-life practical deployments"
Q: "We simulate larger-scale scenarios to assess performance and cost savings in a real RAN deployment"
即：§3.4 離線預訓練（數位分身＋replay buffer＋批次訓練，Algorithm 2）、§5.2 離線學習擴展性（Fig. 15：1/2/4/8/16 個 vRAP 配 2/4/8/12/22 核）與轉移訓練（Fig. 16）、§7 大規模模擬（羅馬尼亞 197 個接取點拓樸，Table 2、Fig. 24–27）。§1 的動機實驗（Fig. 2–4）與 §6 的實機評估看來與會議版同源（本筆記未讀會議版，無法逐項比對）。

####### 1.6 能證明／不能證明
- 能證明：在 srsLTE、SISO 10 MHz LTE、筆電級 CPU 單核上，解碼所需 CPU 份額隨 MCS 升高而升高，且隨 SNR、負載、CPU 型號而變，關係非線性（實機量測，熱圖）。
- 不能證明：(1) 商用 5G NR、多天線、100 MHz 的 CPU 佔用絕對值；(2) 真實網路「閒置比例」——實機流量是合成且刻意極端；(3) §7 的 10–20% OPEX、50–55% 吞吐增益是**模擬**，且其中「何時因 CPU 不足而解碼失敗」是用神經網路近似：
Q: "we have implemented a deep neural network (DNN), trained using our dataset, to determine when decoding errors occur due to lack of computing resources"
  流量樣式也是合成的（[44]，檔上註明 under review）。「為尖峰超額配置」一句是引 [4][5]，非本文量測。

####### 1.7 性質標示
獨立學術量測（§1、§5–6 實機）＋模型推估（§5.2 數位分身離線訓練、§7 全節模擬）。作者含 NEC 研究人員，但非產品自述。

---

###### 2. Samsung 白皮書 vRAN Value Proposition and Cost Modeling

####### 2.1 發表狀態
Q: "Release Date September 2020"

檔上印 White Paper、Version 1.0、作者 Young Lee, Hyunjeong Lee, Jai-Jin Lim、部門 Network Architecture Office (NAO)，© 2020 Samsung Electronics。**廠商自述**；成本模型的主要參考文獻 [1] 是 Samsung 內部報告。

####### 2.2 硬體與組態（皆為模型假設，非實測平台）
- 參考網路：20 個站點 × 15 cell = 300 cell／一個 hub；每站 5 載波 3 扇區。
- cell 組態：NR 700/850 10MHz 4T4R、NR AWS/PCS 20MHz 4T4R、NR C-Band 100MHz 64T64R（DL/UL 16L/8L），皆 30k SCS。
- 基頻：
Q: "vRAN Phase1 is based on current Intel CPU and hardware accelerator."
Q: "vRAN Phase2 is based on new CPU and hardware accelerator, and the performance is estimated to be improved by 2 times."
  **未給 CPU 型號、核數、每 cell 所需核數或 CPU 利用率。**

####### 2.3 佔用／pooling 數字與條件
- 傳輸頻寬的配置規則是「1 個尖峰＋2 個平均」，平均＝尖峰 × 0.2（Table 2-4、2-5 表頭，引 ITU-T）：
Q: "The aggregated midhaul traffic bandwidth for D-RAN, following the 1 peak and 2 averages per carrier"
  注意這是**傳輸頻寬**的配置假設，不是 CPU。
- DU 數量（§2.3.2，C-RAN 參考模型，傳統 DU 滿插通道卡）：
Q: "the total number of DUs is reduced to 11 DUs compared to the D-RAN 30 DUs because of the DU pooling effect"
- CAPEX（§3）：
Q: "C-RAN/vRAN CAPEX savings shows about 30% gains as compared to D-RAN, due to the DU Pooling (Hoteling) effect."
- pooling gain 的條件（Summary）：
Q: "Baseband pooling gain in vRAN architecture depends on cell density at cell site (that is, number of cells per cell site) and baseband pool size (that is, number of cells per C-RAN hub site)."
Q: "there are baseband pooling gain by about 30%"
  條件為「每站平均 10–15 cell、以 4T4R 4L 20MHz 為基準」的 TCO 模型。

####### 2.4 隨時間／流量如何變
Q: "avoid over-provisioning of RAN capacity dimensioned for peak traffic demand"
Q: "under-utilized workload at certain time (e.g., at night) can be re-assigned and aggregated into another vDU server to reduce the total number of active servers"
Q: "change resources required per daily traffic load fluctuation (e.g., by day or night)"
三句都是價值主張的敘述，沒有附量測曲線或數字。

####### 2.5 能證明／不能證明
- 能證明：設備商公開承認 RAN 容量是按尖峰配置、離峰（夜間）伺服器低利用，並把「避免尖峰超配」當 vRAN 賣點；其成本模型把基頻 pooling gain 設為約 30%。
- 不能證明：任何 CPU 利用率、每 cell 核數、實測 pooling gain。30% 是模型輸出（且 11 vs 30 DU 的來源是「集中後通道卡插滿」的硬體裝箱效應，不是流量統計多工）；Phase2 的 2 倍是估計值。

####### 2.6 性質標示
廠商自述；全文數字皆為 TCO **模型推估**，無量測。

---

###### 3. Intel 白皮書 Determining the Right Hardware for Open RAN Deployment

####### 3.1 發表狀態
檔上印 White Paper（Intel 版面，文件編號 351928-001 US，頁尾代碼 0922/TM/HO9/PDF，未印明確日期；0922 可能指 2022 年 9 月，屬推測）。測試執行者：
Q: "Aspire Technology, an independent telecommunications company and an Intel® Network Builders partner, tested both CPU families"

雖自稱 independent，但為 Intel 夥伴計畫成員、由 Intel 發行，應視為**廠商委託／廠商自述**。

####### 3.2 硬體與組態
- baseline：Dell PowerEdge R740xd，
Q: "dual Intel® Xeon® Platinum 8260M processors with 24 cores at 2.4GHz"
  加 QAT 8970、ACC100（Silicom Lisbon）。DUT1：Intel M50CYP，雙 Xeon Platinum 8360Y 36 核 2.4GHz，同樣 QAT＋ACC100；BIOS 停用 54 個邏輯核以便對齊比較。兩者 6×64GB DDR4，HT 開啟，CPU pinning。
- 軟體：
Q: "each server was running FlexRAN v20.11, Radisys 5G Core Network v2.3.3"
  另有 Radisys 5G gNB v2.2（PAL）／v2.3（OTA）。PAL 情境以 Radisys PAL UE Sim 模擬 UE，檔上註明該情境未使用 FlexRAN（即不含真實 L1）。
- 無線：OTA＝1 cell、n78 TDD、100MHz、30kHz、DL 256QAM／UL 64QAM、2x2 MIMO、1 支 Samsung S21；PAL＝1–6 cell、同頻寬、23／60／最多 48 個模擬 UE。
- 負載產生方式：
Q: "The CPU load was generated on the gNB servers, by transferring uplink and downlink user plane traffic at various data rates in different CPU, UE and cell configurations"

####### 3.3 佔用數字與條件
**全文只給「DUT1 相對 baseline 的 CPU 利用率降幅」，沒有任何絕對 CPU 利用率或絕對核數。**
- 與資料率的關係（PAL、6 cell、23 UE、DL 200–350 Mbps，Figure 3 段落）：
Q: "it is noticeable that the rate of increase in CPU utilization for DU-allocated cores becomes greater when increasing the data rate"
Q: "For CU-allocated cores the utilization is more linear"
- 飽和點（同情境）：
Q: "In the 350Mbps test case, the CU CPU became saturated when the 24th UE was added"
- 效率隨資料率：
Q: "For layer 2 and layer 3, the higher the UE data rate the more efficient the CPU utilization (per Mbps transferred)."
- 降幅隨負載放大（PAL、6 cell、60 UE，Figure 7）：DU 全核 12.71%@10Mbps、33.8%@100Mbps、39.13%@160Mbps。
- OTA（1 cell、1 UE、DL 400–800 Mbps）L1 邏輯核數：
Q: "Regarding the number of logical cores required for FlexRAN layer 1 BBU tasks, there is a large reduction on DUT1 vs. baseline."
  （800 Mbps 時 DL 降 72%、UL 降 65%，Figure 13 段落。）
- 結論段的推估：
Q: "This could broadly be mapped to a 40% reduction in compute requirements for DU network functions"

####### 3.4 隨時間／流量如何變
只有「固定資料率階梯」的靜態測點（10–160、200–350、400–800 Mbps），沒有時間序列、沒有日夜流量。可得的定性結論是 DU 核的 CPU 利用率隨資料率超線性上升、CU 較線性。

####### 3.5 能證明／不能證明
- 能證明：(1) 在 FlexRAN＋Radisys 堆疊上，DU 的 CPU 利用率隨使用者面資料率上升且增速加快；(2) L1 所需邏輯核數隨資料率變動（代際降幅在高資料率最大）。
- 不能證明：絕對佔用（幾核、幾 %）、閒置比例、pooling。作者自認限制：
Q: "While DUT1 is observably more efficient on layer 2 and layer 3, the scale of this is difficult to determine as testing was limited to 1 UE in this setup."
  PAL 情境不含真實 L1，所以 PAL 的 DU 數字只反映 L2。

####### 3.6 性質標示
廠商（Intel）發行、夥伴實驗室量測；數字為實測的**相對降幅**；「40% compute reduction」「CAPEX／能耗對映」是推論而非量測。

---

###### 4. Dell InfoHub：5G Disaggregated RAN Performance Benchmarking Insights

####### 4.1 發表狀態
Dell Technologies InfoHub 網頁白皮書（Communication Service Provider Solutions 分類）；頁面上印的日期為 Oct 19, 2026（頁面日期，未必是首次發行日）；作者 Neeraj Sharma、Deepak Ladwa、Vishal Mahajan 等；測試在 Dell Open Telecom Ecosystem Lab (OTEL)。**廠商自述**。

####### 4.2 硬體與組態（Table 1–7）
- 伺服器：Dell PowerEdge XR8000 機箱中的 XR8620t 2U sled（第 16 代）。
Q: "Only 2U single sled of XR8000 chassis is used in all the test-lines to host the DU workload."
- CPU：
Q: "CPU 32C/64T with embedded L1 Acceleration"
  （Look-aside 方案；Inline 方案為 32C/64T＋Inline L1 加速 PCI 卡。型號未印，文中稱 Xeon Gen 4。）
- 軟體：Look-aside＝Ubuntu 22.04.2、RT kernel 5.15、DPDK 22.11、Radisys 裸機 CU/DU 4.0.3；Inline＝RHEL 8.6、RT kernel 4.18、DPDK 22.11、Radisys 4.0.8。
- cell：1–6 個，n78 TDD、100 MHz、30 kHz SCS、4T4R、DL 4 層／UL 1 層、DL 256QAM MCS 27、UL 64QAM MCS 27、DDDSU。RU 與 UE 皆為模擬器（Keysight／Viavi），RF 條件 Excellent，UDP 5 分鐘。
- 負載：
Q: "The KPIs are collected by hosting 1-6 Cells with 100% UEs Load (RBs Utilization) and 16 UEs per Cell."
  Table 6 只有一種負載型態（Dense Urban、100%）。

####### 4.3 佔用數字與條件
- Look-aside L1（Table 8；欄位依序為 1/2/3/4/5/6 cell，對應 16/32/48/64/80/96 UE，DL 1.61→9.68 Gbps）：
Q: "CPU Cores Count 9 9 13 13 16 16 CPU Utilization 12% 12% 25% 25% 35% 36%"
- Inline L1（Table 9；1–6 cell、每 cell 1 UE，DL 1.64→9.86 Gbps）：
Q: "CPU Cores Count 6 6 6 6 6 6 CPU Utilization 10% 11% 12% 12% 13% 14%"
  「CPU Utilization」的分母未定義（KPI 清單同時列有 DU-L2 assigned cores utilization 與 overall CPU utilization，表中是哪一個未說明）。
- 兩種架構對 CPU 的差異（Table 10，Look-aside 欄）：
Q: "Most of the CPU cores are used since only selected functions are offloaded."
- Table 12：可挪作他用或進深度睡眠的核數，Rural 16、Sub-Urban 13、Urban 13（依 32 核伺服器與目標吞吐推算）。

####### 4.4 隨時間／流量如何變
**沒有變動負載下的 CPU 量測**，CPU 數字全在 100% RB 利用率。離峰閒置只有敘述與功耗差：
Q: "there is a possibility that the hosting server is being underutilized during off-peak hours and some CPU cores are running in the idle states"
Q: "The test results show 20 Watts of energy saving at low load and 5+ Watts at full peak load if C6 state is enabled compared to disabled for the unused CPU cores."
代際能效：
Q: "Tests conducted in Dell OTEL reveal that 16G Dell servers are 20 to 28 percent more energy efficient than 15G Dell servers when processing the same 5G telco load."

####### 4.5 能證明／不能證明
- 能證明：在滿載（100% RB、MCS 27、4T4R 100 MHz）下，Look-aside 架構 DU 用 9→16 核支撐 1→6 cell（約每 2 cell 加 3–4 核，非線性階梯），Inline 架構固定 6 核；32 核伺服器在 6 cell 滿載時仍有約半數核未分配給 DU。
- 不能證明：(1) CPU 隨流量／MCS／PRB 的變化（只有滿載一點）；(2) 真實網路閒置比例；(3) 商用堆疊行為。作者自述限制：
Q: "The performance KPIs might vary from production sites because this exercise and these tests are conducted in the lab with the simulated environment using the non-production reference RAN Stack"

####### 4.6 性質標示
廠商自述、實驗室實測（模擬 RU／UE）；Table 11–12 與 TCO 段為推算；傳統 BBU 功耗資料來自第三方分析機構（OMDIA），非 Dell 量測。

---

###### 5. SUSE 部落格：Deploying Intel FlexRan on the SUSE Adaptive Telco Infrastructure Platform

####### 5.1 發表狀態
Q: "Last Updated On: July 22, 2025 | By: Alberto Morgante"

SUSE 官方部落格文章（部署教學）。**廠商自述**；文中指令輸出的時間戳為 2023 年 6 月，spec 檔 changelog 亦為 2023。

####### 5.2 硬體與組態
- Dell PowerEdge XR11，
Q: "Intel XEON Gold 6338N 2.2G"
  8×32GB、Intel E810-CQDA2 100GbE、ACC100 FEC 加速卡。
- 軟體：SLE Micro 5.4、RT kernel 5.14.21-150400.15.11-rt、RKE2 v1.25.9、DPDK 22.11、FlexRAN 22.07（Intel 預建容器 intel/flexran_vdu:v22.07）、Rancher 2.7.5。
- 核隔離：
Q: "With the values shown above, we are isolating 60 cores, and we are using 4 cores for the OS."
- 省電功能被刻意關閉（processor.max_cstate=1、performance governor）：
Q: "Disable c6 and c1e in order to disable the powersaving features in your system"
- 負載不是真實流量：Timer Mode 用 TestMAC＋檔案 IQ：
Q: "FlexRAN Timer Mode use case does not use fronthaul. RF IQ samples are read from files and write to files."
  XRAN Mode 是同一台機器上的 O-DU pod 對 O-RU 模擬 pod（兩張 E810 光纖直連），測試組態目錄為 sub6_mu1_100mhz_4x4。無真實 UE。

####### 5.3 佔用數字與條件
- Timer Mode（83 個測試、約 3 小時）：
Q: "The test case is a setup for one peak cell and two average cells. 8 cores with HT enabled are pinned for `L1APP`, the average core utilization is between 45-65%."
- XRAN Mode（7-2x split）：
Q: "The test case is a setup for six average cells with O-RAN lower layer split option 7-2x. 2 cores with HT enabled are pinned for `L1APP`, the average core utilization is 65%."
Q: "2 cores are pinned for O-RU fronthaul, 2 cores are pinned for L1 fronthaul."
  注意兩句的核數（3 cell 用 8 核 vs 6 cell 用 2 核）彼此不成比例，文中未解釋；「peak cell／average cell」的定義、量測工具與時間窗亦未說明，實際 htop／Grafana 圖未進入文字檔。這兩句的措辭像是沿用 Intel FlexRAN 參考文件的測試案例描述，是否為作者在此機器上實測無法由文字判定。

####### 5.4 隨時間／流量如何變
無。只有「peak cell」與「average cell」兩種測試向量的名目區分，與一個利用率區間（45–65%）。

####### 5.5 能證明／不能證明
- 能證明：FlexRAN 參考 L1 在 Ice Lake-SP＋ACC100 上，官方測試案例本身就以「1 peak＋2 average cell」來定義負載，且釘住的 L1 核平均利用率落在 45–65%（即專屬核有三到五成未用）；部署時需隔離 60/64 核並關閉省電狀態。
- 不能證明：真實流量下的利用率、隨流量變動、每 cell 核數的可靠值（兩個案例數字互相矛盾且無方法說明）。

####### 5.6 性質標示
廠商自述（平台商部落格）；數字為測試案例描述，量測方法未交代，**不宜當作量測證據引用**，至多作旁證。

---

###### 6. (a) CloudIQ（Bhaumik 等）— 本次取得

####### 6.1 發表狀態
Q: "MobiCom’12, August 22–26, 2012, Istanbul, Turkey."

Copyright 2012 ACM 978-1-4503-1159-5/12/08，頁碼 125–136。作者隸屬 Alcatel-Lucent Bell Labs（印度、美國）、UC Berkeley、Cisco。設備商研究院的同儕審查論文。

####### 6.2 硬體與組態
- 實作平台：
Q: "We implement our solution on an Intel Xeon W3690, with 6 physical cores and each core running at 3.47 GHz"
  12 MB L3、Linux 2.6.31＋PREEMPT_RT；無加速器（§4 明言不假設 FFT／turbo 加速硬體）。
- 軟體：OpenAirInterface（OpenAir），3GPP 相容 5 MHz LTE。
- 實驗（§6）：每基地台單一 UE、2×1 MIMO、UE 靜止、full buffer、所有 PRB 都用、MCS 人工指定。
- 真實資料（§3.1）：某營運商 WCDMA 網路、密集都會區 21 個站點、175 個基地台（sector-carrier，各 5 MHz），15 分鐘彙總紀錄，只含下行數據（不含語音、上行資訊不足）。

####### 6.3 佔用數字與條件
- 傳統配置方式（§1.1）：
Q: "In traditional cellular systems, the compute resources are provisioned to handle the peak load at a base station, while meeting the real-time deadlines."
- 處理負載 profiling（§2.2.1，Figure 2，OpenAir 單一 UE）：
Q: "The uplink dominates the downlink processing load and is about 2.5 times the downlink processing load for a given MCS"
Q: "The processing load is well approximated as a linear function of the MCS and channel resources (PRBs)"
  FFT／IFFT 每個 subframe 都做、與 PRB 數與 MCS 無關：
Q: "These functions impose a constant base processing load on the system."
  Figure 2 縱軸為執行時間（微秒）：上行隨 MCS 0→27 升至約 2000–2500 us 量級、下行數百 us（圖讀值，非文字敘述）。Table 3 上行平均處理時間：例如 PRB 20／MCS 12 為 1.526 ms，PRB 12／MCS 4 為 0.701 ms（單基地台）。
- 真實調變分布（§3.2）：
Q: "The distribution of QAMs is skewed in favor of QPSK (roughly 90%), with 16-QAM (roughly 9.9%) used less often, and 64-QAM used rarely (0.1%)."
Q: "Therefore the distribution of QAMs is already indicative of the fact that the typical processing load is far less than the peak processing load."
- pooling 節省（摘要；§3.5 Table 1：失敗機率由高到低四檔，利用率 59.99／73.76／76.74／77.56%，節省 40.01／26.24／23.26／22.44%，尖峰時段 08:00–22:00，基準為 175 站 × 尖峰 75 單位）：
Q: "We show that the centralized architecture can potentially result in savings of at least 22% in compute resources by exploiting the variations in the processing load across base stations."
Q: "we are obtain potential savings of 22.44 %"
  （後句原文文法如此；對應最嚴格的失敗機率檔。）§4.2 Table 2 以五核平台裝箱模擬：基準 59 台（集中）／63 台（站點），最嚴格檔集中式 47.49 台（省 19.5%）。
- 實機容量（§1.1 第 3 點）：
Q: "We evaluate our implementation and show that two 5 MHz LTE base stations at peak load can be run on a single processor, while meeting their individual real time requirements."
- 共置後的最壞情況（§6，Figure 8(a)，16 PRB、MCS 4，1→5 個基地台並行）：
Q: "The average processing time stays almost constant around 0.8 ms but the maximum (worst-case) processing time observed among all active base stations increases from 0.81 ms to 1.04 ms"

####### 6.4 隨時間／流量如何變
Q: "The variations in the load happen at small time scales (order of ms), but it is not possible to change the assignment of base stations to compute resources at such time scales."
Figure 4 畫出尖峰時段（08–22 時）各 15 分鐘區間的利用率（約 0.5–0.9，隨失敗機率檔而異）；Figure 6 為所需處理器數隨時間的變化（約 40–60 台）。兩圖只有圖，文字未給逐時數值。

####### 6.5 能證明／不能證明
- 能證明：(1) 軟體基頻處理時間約為「固定基載＋隨 MCS 與 PRB 線性的動態部分」（OpenAir 5 MHz LTE 實測）；(2) 真實網路絕大多數 subframe 用低階調變，典型負載遠低於尖峰；(3) 以尖峰為基準，允許統計保證可省至少約 22% 運算資源。這是「按最壞情況配置造成閒置」最直接的早期量化來源。
- 不能證明／限制：(1) 22% 不是 CPU 量測，而是由 15 分鐘彙總的 WCDMA 下行紀錄**推估**處理負載分布後算出；作者自陳：
Q: "We are modeling the cellular traffic with a probability distribution that we computed earlier, but we cannot validate this distribution based on the available real-world data."
Q: "we make a crucial assumption that the distributions of QAMs and channel resources used in 5 MHz WCDMA is same as that in 5 MHz LTE"
  (2) 只分析尖峰時段（未含夜間，故對全日閒置是保守值）、只含下行、2012 年 3G 流量；(3) 5 MHz、2×1、無加速器，與今日 100 MHz massive MIMO 差距大；(4) 「負載以毫秒尺度變動」是論述，文中未附毫秒級實測曲線。

####### 6.6 性質標示
設備商研究院（Alcatel-Lucent Bell Labs）同儕審查論文。處理時間＝實機量測；調變分布＝真實網路紀錄；22%／19% 節省＝**模型推估＋模擬**。

---

###### 7. (c) JARS（Malde 等）— 本次取得

####### 7.1 發表狀態
Q: "2023 IEEE/IFIP Network Operations and Management Symposium (NOMS 2023)"

DOI 10.1109/NOMS56928.2023.10154407，©2023 IEEE；作者皆 IIT Hyderabad。致謝註明由 Intel India 資助的 CCRAN 專案支持（學術論文、廠商資助）。

####### 7.2 硬體與組態（Table II、III）
Q: "Intel Xeon CPU E5-2630 @ 2.30 GHz"
- 20 核雙 NUMA、25.6 MB LLC（20 個 LLC way）、62 GB、Ubuntu 18.04.1／kernel 5.4.0-122；C-states 關、Turbo 關、performance governor、硬體預取關閉。無加速器。
- 軟體：srsLTE（srsENB／srsEPC／srsUE），USRP B210，三台伺服器。
Q: "All the experiments are done on band 7 with 1x1 SISO antenna configuration in a controlled indoor environment."
- 負載：iperf3 下行 TCP 120 秒；單一虛擬 UE；吵鄰居為多個 redis 實例。

####### 7.3 佔用數字與條件
- 核數 vs PRB（§III-B-1，Fig. 4；做法是從 1 核往上加到吞吐等於「全部核都給」的理想值）：
Q: "It shows that the required number of CPU cores increases with the number of PRBs, however, up to 25 PRBs, a single core is sufficient to achieve the maximum throughput."
Q: "Furthermore, the number of cores required is a function of PRBs."
- 100 PRB（20 MHz）需 6 核：
Q: "We set the number of PRBs to 100, allocate six CPU cores to vRAN (as shown in Fig. 4)"
  Table IV 查表：75 PRB → 4 核、5 個 LLC way（流量 35–52 Mbps）；100 PRB → 6 核、9 個 LLC way（53–71 Mbps）。
- 靜態（按尖峰）對動態（§V-A，實機，Fig. 13a）：
Q: "Using static, only 70% of cores were allocated to other workloads, whereas JARS scheme allocated 80% of cores."
  即 vRAN 佔用由 30%（6/20 核）降到平均 20%。
- 五台伺服器情境（§V-B，**模擬**）：
Q: "Fig. 15b shows the average percentages of allocated cores, where JARS outperforms static by saving 41% of cores."

####### 7.4 隨時間／流量如何變
- 動機句：
Q: "So, instead of over-provisioning for its peak resource demand, an efficient solution could be to dynamically adjust the amount of system resources allocated to a vRAN based on its current traffic demand."
Q: "As a result of over-provisioning, the underlying resources remain underutilized and negatively impact other co-located workloads."
- 實驗流量來源（120 秒、每秒調整一次）：
Q: "The ingress traffic load to vRAN is taken from the real traces available from [26]."
- §I 有一句常被引用的數字，但它是**轉引 Concordia [4]**，不是 JARS 自己量的：
Q: "It is observed that even during peak hours, more than 50% of CPU cores are not being fully utilized due to variations in the computing demands of uplink and downlink signal processing"

####### 7.5 能證明／不能證明
- 能證明：在 srsLTE、SISO、單 UE、下行 TCP 滿載下，達到最大吞吐所需的最少核數隨 PRB 配置階梯式上升（≤25 PRB 1 核，100 PRB 6 核）；按尖峰靜態配置相對於跟隨流量調整，多佔約三分之一的核（30% vs 20%）。
- 不能證明：(1) 「所需核數」是以平均吞吐不掉為判準的粗略 profiling，不是 CPU 利用率或逐 TTI 處理時間，也沒有驗證期限違反；(2) 單 UE、LTE、SISO、非商用堆疊；(3) 動態調整的「跟隨流量」實際是連 PRB 一起縮（把 cell 頻寬縮小），與真實網路固定頻寬下的行為不同；(4) 120 秒軌跡不能代表日夜變化；(5) 「尖峰仍有 50% 以上核未充分利用」須回溯 Concordia 原文引用。

####### 7.6 性質標示
獨立學術量測（Intel India 資助）；§V-A 為實機，§V-B 為模擬；§I 的 50% 為二手引述。

---

###### 8. 未取得的來源

####### (b) "A framework for experimental dense vRAN deployments"（Beurdouche、Knopp）— ✗取不到
Crossref 後設資料（非原文）顯示：ACM WiNTECH '26（MobiCom '26 workshop），DOI 10.1145/3831662.3844162，2026-10 出版，CC BY 4.0，作者 Romain Beurdouche、Raymond Knopp，頁 1–8。**僅此書目資訊，內容未讀，不做任何內容轉述。**

試過的網址／查詢（皆未得到 PDF）：
1. https://dl.acm.org/doi/pdf/10.1145/3831662.3844162 （前人已試，回 HTML）
2. https://dl.acm.org/doi/pdf/10.1145/3831662.3844162?download=true （回 HTML）
3. http://export.arxiv.org/api/query?search_query=ti:"experimental dense vRAN deployments" （0 筆）
4. http://export.arxiv.org/api/query?search_query=au:Beurdouche AND all:vRAN （1 筆，為另一篇 arXiv 2605.22638 "An intensive vRAN deployment with OpenAirInterface"，標題不同，D 內已有 oai_intensive.read.txt，由他人負責，未當作本篇替代）
5. https://api.archives-ouvertes.fr/search/?q=title_t:"experimental dense vRAN deployments" （HAL，0 筆）
6. https://api.openalex.org/works/doi:10.1145/3831662.3844162 （oa_url 只指回 doi.org，any_repository_has_fulltext=false）
7. https://www.eurecom.fr/en/publication/list?title=dense+vRAN+deployments 與 https://www.eurecom.fr/en/publications?search=dense+vRAN （導向 404／無結果頁）

####### (a) CloudIQ — ✓取得
成功網址：https://web.archive.org/web/2020id_/https://amplab.cs.berkeley.edu/wp-content/uploads/2012/08/cloudIQ.pdf （PDF 956,788 bytes → src/cloudiq_1.pdf → cloudiq.read.txt）。
同批失敗：web.archive.org/web/2015id_/http://www.cs.princeton.edu/courses/archive/spring13/cos598C/cloudiq.pdf、people.eecs.berkeley.edu/~alig/papers/cloudiq.pdf、www.cs.cornell.edu/~ragarwal/pubs/cloudiq.pdf、web.archive.org/web/2016id_/http://www.eecs.berkeley.edu/~alig/papers/cloudiq.pdf（皆回 HTML）。

####### (c) JARS — ✓取得
成功網址：https://web.archive.org/web/2023id_/https://newslab.iith.ac.in/files/conference/JARS.pdf （PDF 9 頁 426,120 bytes → src/jars_1.pdf → jars.read.txt；為 IEEE Xplore 下載版，頁尾有授權使用浮水印字樣）。

---

###### 9. 跨來源小結（供大題使用）

| 主張 | 最強來源 | 性質 | 注意 |
|---|---|---|---|
| 基頻運算按尖峰／最壞情況配置 | CloudIQ §1.1；Samsung §1.1；vrAIn §1（轉引） | 論述 | 三者皆為陳述，非量測 |
| 處理負載＝固定基載＋隨 MCS、PRB 線性 | CloudIQ §2.2.1 Fig. 2 | 實測（OpenAir 5 MHz LTE） | 2012 年、無加速器 |
| CPU 需求隨 MCS 升高，且受 SNR、負載、平台影響，非線性 | vrAIn §1 Fig. 2–4 | 實測（srsLTE 10 MHz SISO） | 只有熱圖，無數值表 |
| 所需核數隨 PRB 階梯上升（1→6 核） | JARS Fig. 4、Table IV | 實測（srsLTE，粗略 profiling） | 以吞吐為判準 |
| 滿載下 1→6 個 100 MHz 4T4R cell 用 9→16 核（Look-aside）或固定 6 核（Inline） | Dell Table 8–9 | 廠商實測（模擬 RU／UE） | 只有滿載一點 |
| 真實網路典型負載遠低於尖峰（QPSK 約 90%） | CloudIQ §3.2 | 真實紀錄（WCDMA 下行） | 3G、2012 |
| 以尖峰為基準可省至少約 22% 運算 | CloudIQ Table 1 | 模型推估 | 只算尖峰時段，作者自陳分布無法驗證 |
| pooling gain 約 30% | Samsung | TCO 模型假設 | 硬體裝箱效應，非流量多工 |
| 跟隨流量可省 10–20%（尖峰配置）／容忍低配至 70–85% | vrAIn §7 | 模擬 | 合成流量＋DNN 近似 |
| 尖峰時仍有 50% 以上核未充分利用 | JARS §I | 二手（轉引 Concordia） | 須引原文 |


## 附錄 3　控制器、xApp、O-CU

研究大題：RAN 網路元件實際佔用多少運算資源、佔用如何隨時間變動（當作「把 RAN 佔用納入實驗環境」的量測依據）。本塊只管 near-RT RIC、xApp／dApp、E2 訊息處理、O-CU（CU-CP／CU-UP、PDCP／SDAP）。

閱讀方式與可信度說明：
- 共 37 份來源，全部取得原文並整份讀完（PDF 以 pdftotext 轉文字；網頁整頁存檔去標籤）。其中 11 份由本組直接讀，26 份由本組派出的四個下層子組讀（各自整份讀完並交回逐字引文），本組再用程式比對全部引文，並抽查表格數值（CORMO-RAN Table III／IV、RIC-O Table I、OCUDU Table 1、Sthamer Table 10）確實與 -layout 版原文一致。
- 表內只寫中文整理與數字；逐字英文原句全部放在表後「逐來源引文」小節，每句都收在 quotes.json。
- 「僅圖」表示數值只在圖上、內文沒有寫出；「表值」表示數字取自原文表格（已用 -layout 版核對欄位）。
- 核對欄：✓全＝整份讀完。本塊沒有 ◐；取不到的列在文末「未完整讀清單」。


#### 二、這一塊可引用的數字範圍

以下每一項都要連條件一起引，不能單獨拿數字。

1. **RIC 平台閒置底**：
   - 精簡版 OSC RIC（7 個容器、1 gNB、1 UE、KPM 1 s）：各容器 CPU 0.00–0.13%、記憶體合計約 35 MiB（Sthamer，獨立量測，單次快照）。
   - 同條件 FlexRIC：約 2.2 MiB、CPU 0.00%。
   - 完整 OSC RIC（OpenShift）閒置節點：120 W、記憶體 5.7 GB、CPU 0.1（CORMO-RAN，擬合參數，單位未印）。
   - RIC 啟動但無 E2 流量：封裝功耗 34.5 W，伺服器自身 28 W（Lima 等，Xeon E5-2640）。
   - OSC 官方最低主機規格：2 vCPU、6G RAM（建議值）。
2. **RIC 隨 E2 負載的增量**：
   - 10 個 agent×32 UE×1 ms：FlexRIC 與 OSC（Cherry）相差 83%；圖上標籤約 4.4% 對 25.9% CPU、1.8 MB 對 1,024 MB（FlexRIC，作者自評，對應為推定）。
   - 26 個 E2 節點×7 KPI×10 ms：E2 流量超過 15 MBps；功耗對節點數、KPI 數線性（Lima 等）。
   - E2 位元率：3 UE×6 KPM 約 200 Kbps，到 10 UE×31 KPM 約 3.5 Mbps（Groen 等）。
   - 編碼：FlatBuffers 的 CPU 約為 ASN.1 的四分之一（FlexRIC）；E3SM 單次編碼 1.2–3.6 µs（OCUDU）。
3. **每個 xApp 的增量**：
   - DRL xApp：1 s 週期 +3.43 W／+0.52 GB；100 ms 週期 +16.48 W／+0.52 GB（CORMO-RAN）。
   - 一台 worker 上 20 個 AI xApp 即 CPU 100%（ScalO-RAN，CPU 型號未印）。
   - xApp 收訊息：E2* 約 1 核（101.5%），RMR 235%，gRPC 260%（FlexApp）。
   - 單一 RIC 實例可承載 xApp 數：17–35 個（資源密集）、38–89 個（輕量）（FlexScale）；35–80 個量級失效（ORAN-HAutoscaling）；超過 50 個推論超過 1 s（ScalO-RAN）。
4. **dApp／即時控制對 gNB 的增量**：
   - 100 MHz 4×4 gNB 容器基準約 2 核／3.5 GB，加 E3Controller＋dApp 後約 4 核／4.4 GB（OCUDU）。
   - 約每個 dApp 1 顆核（dApp 特性化）。
   - Janus 配 1 顆核；EdgeRIC 約 20（單位未明）。
5. **O-CU**：本次讀到的範圍內沒有 CU-CP 或 CU-UP 單獨的 CPU／記憶體數字。可引用的只有旁證：
   - 含 CU 的整個 gNB 容器約 2 核（OCUDU，100 MHz）或約 3 核（Tella 等，40 MHz OAI，pod 為 gNB／DU）。
   - 軟體 CU-UP slowpath 延遲中位 40 µs、99% 約 15 ms（CUP4 海報）。
   - PDCP 加密為 CPU 密集（PRANAVAM／PRAVEGA，定性）。

#### 三、哪些是廠商／作者自述，哪些是獨立量測

- **官方或廠商自述（非量測）**：OSC it/dep 安裝指南的最低規格；ONF SD-RAN 投影片；FlexRIC 轉引的「160 GB 儲存」；RIC-O Table I 的元件需求（模型輸入，來源未交代）；X5G 的「每台 20 cells」（引用新聞稿）。
- **系統作者自評（量的是自己的系統，或以自己的系統當比較基準）**：FlexRIC、FlexApp、ScalO-RAN、CORMO-RAN、OREO、FlexScale、ORAN-HAutoscaling、MANATEE、xDevSM、PACIFISTA、X5G、Janus、EdgeRIC、dApps、dApp CPU 編排、OCUDU E3Controller、PRANAVAM、PRAVEGA、CUP4、Groen 等。其中 FlexRIC 對 OSC RIC 的比較是「競爭者量對手」，且作者自己指出所用 E2 termination 映像效率差。
- **第三方獨立量測**：Sthamer 學士論文（FlexRIC 與 OSC RIC 並列）；Lima 等（量的是 OAI FlexRIC，作者有改過）；Tella 等（OAI）；Pramanik 等（srsRAN eNB）；Mekki 等（OAI AMF）；Castillo Lema 部落格（µONOS RIC 整機）；Raffeck 等、Perera 等、CPQD、Rodrigues 等（後四者無資源數字）。
- **半獨立**：dApp 特性化（第一作者單位獨立，共同作者含框架原作者）。

#### 四、本次讀到的範圍內未見的量測

- O-CU（CU-CP、CU-UP）單獨的 CPU 利用率、記憶體、每核吞吐量：未見。讀到的都是整個 gNB／DU 容器，或只有吞吐／延遲。
- 完整 Kubernetes 版 OSC near-RT RIC 各 pod（e2term、e2mgr、submgr、dbaas 等）在有負載下的逐 pod CPU／記憶體：未見（只有精簡 Docker 版的閒置快照，與 FlexRIC 圖上的合計值）。
- µONOS RIC 的 CPU／記憶體絕對值：未見（只有延遲與整機快照）。
- 「xApp 之間運算資源互相干擾」（noisy neighbor）對延遲的直接量測：未見。讀到的「xApp 衝突」（PACIFISTA、MANATEE）都是控制決策衝突；最接近的是 ScalO-RAN／CORMO-RAN 的「同機 xApp 數 → 推論時間／資源」曲線。
- RIC 或 xApp 佔用的實測日變化或長時間序列：未見。讀到的都是以 xApp 數、E2 節點數、訊息週期為自變數的穩態點；時間變動只出現在動機敘述與幾分鐘的實驗段。
- CPU 隨 UE 數變化的 RIC 側曲線：未見（FlexRIC 每個 agent 固定 32 UE；Groen 等只給 E2 位元率隨 UE 數）。
- E2SM-KPM 的 ASN.1 編解碼單次 CPU 時間：未見（只有 FlexRIC 的相對比較與 OCUDU 的 E3SM 編碼時間）。

#### 五、未完整讀清單（未取得原文，未使用其內容）

1. Thieu 等，"Demystifying the Near-real-time RIC: Architecture, Operations, and Benchmarking Insights"（從另一篇的參考文獻得知）— 試過 arXiv API 題名查詢（export.arxiv.org/api/query，無結果）；未找到可下載的全文網址。
2. OSC wiki "RIC benchmarking" — 試過 https://lf-o-ran-sc.atlassian.net/wiki/spaces/RICP/pages/14123409/RIC+benchmarking 與 https://wiki.o-ran-sc.org/x/1ZE_AQ ，未取得全文。
3. ONF "SD-RAN Techinar" 投影片 — 試過 https://onfstaging1.opennetworking.org/wp-content/uploads/2021/02/2021-02-09-SD-RAN-Techinar.pptx.pdf ，未取得檔案。
4. Groen、Kim、Chowdhury，"The Cost of Securing O-RAN"（明文 CPU 斜率的原始出處）— 未下載。
5. OAI 官方 Helm chart 的 CU／CU-CP／CU-UP 資源值 — 試過 https://gitlab.eurecom.fr/oai/cn5g/oai-cn5g-fed/-/raw/master/charts/oai-5g-ran/ 下的 oai-cu、oai-cu-cp、oai-cu-up、oai-du、oai-gnb 的 values.yaml，皆回 429 Too Many Requests。srsRAN Helm chart 未試。
6. OREO 期刊延伸版（IEEE TMC）— 試過 https://iris.polito.it/bitstream/11583/2996162/1/OREO-2.pdf 、https://zenodo.org/records/14757237/files/OREO-2.pdf?download=1 、https://research.chalmers.se/publication/544879/file/544879_Fulltext.pdf ，皆未取得 PDF；只讀了會議版。
7. MDPI 版 ORAN-HAutoscaling 以倫敦都會大學典藏版讀完（MDPI 原址 https://www.mdpi.com/2078-2489/16/4/259/pdf 回 HTML）。
8. AtlasRAN（arXiv 2603.14661）、"Ujjwal 5GWF"（https://newslab.iith.ac.in/files/conference/Ujjwal_5GWF.pdf ）、Keysight RICtest 資料表、CCI testbed 文件 — 搜尋時出現，未下載、未讀。
9. 補充搜尋的第二輪（OSC／FlexRIC／µONOS 資源比較、RIC 測試平台、E2 控制迴路延遲分解、CU-UP 每核吞吐量、ASN.1 對 protobuf／FlatBuffers 編碼時間）因搜尋額度上限未完成，所以 O-CU、E2 編解碼、xApp 間資源爭用三個缺口沒有新增來源。

#### 六、逐來源引文（逐字英文原句；葡萄牙文來源保持原文）

每句都收在同目錄 quotes.json，並已用程式與對應的原文文字檔比對。表格數值類的引文在閱讀順序版文字檔中呈「整欄連續」，欄列對應以 -layout 版核對。


##### FlexRIC（原文檔：flexric.flow.txt；20 句）

> In The 17th International Conference on emerging Networking EXperiments and Technologies (CoNEXT ’21), December 7–10, 2021, Virtual Event, Germany.

> The results reveal that FlexRIC reduces the round-trip time by two while incurring 83 % less CPU compared with O-RAN’s reference implementation, and uses 10x less CPU and one third of the memory when compared to FlexRAN.

> Additionally, O-RAN’s reference implementation consumes large amount of resources (e.g., 160 GB of storage are recommended

> default deployment requires platform functions in 15 containers (using storage and RAM), and, for instance, E2AP messages need to be decoded both at the “E2 termination” and xApp (see Section 5.4).

> We deactivate the CPU sleep states on all machines to ensure consistent measurements.

> statistics measurement using the built-in statistics of FlexRAN and the integrated statistics SMs of FlexRIC at 1 ms frequency; in both cases, we enable all statistics for MAC, RLC, and PDCP (excluding HARQ)

> The LTE cell runs on an Intel Core i7 with 8 cores @ 3.2 GHz, uses a bandwidth of 5 MHz (25 RBs) and serves 3 UEs at MCS 28. The NR cell runs on an Intel Xeon Gold 6208U with 16 cores @ 2.9 GHz, has a bandwidth of 20 MHz (106 RBs) and serves 3 UEs at MCS 20.

> Fig. 6a shows that both FlexRIC and FlexRAN incur a small overhead. The relative overhead decreases when deploying FlexRIC over NR, due to a more demanding physical layer.

> slightly better performance for many UEs (up to 1 % less CPU load for 32 UEs) due to more efficient encoding of indication messages through Flatbuffers.

> reduces the average RTT by roughly 25 % and 66 % for small and medium payloads, due to the encoding overhead of ASN.1.

> Both controllers are on an Intel Core-i7 machine with 12 cores at 3.2 GHz. As can be seen in Fig. 8a, FlexRIC incurs only one tenth of the CPU usage of FlexRAN, due to using FB instead of Protobuf.

> dummy test agents (not connected to any base station) that export the same statistics (in FB) as from a real base station (statistics for MAC excluding HARQ, and RLC and PDCP), each agent emulating a connection of 32 UEs with a unique default bearer.

> It is apparent that FB has around 4 times lower CPU usage than ASN.1.

> ASN.1 encoding on E2AP can become a limiting factor in terms of CPU, whereas FB is rather limited by the network, as for 18 agents, the signaling reaches almost 700 Mbps. When reducing the message frequency to 10 ms, the FlexRIC SDK was furthermore able to handle around 100 agents (not depicted in the figure), confirming FlexRIC’s scalability.

> in which 10 dummy agents export MAC statistics (excluding HARQ) for 32 UEs using E2AP indication messages every ms. We measure CPU usage and memory footprint as reported by docker stats, shown in Fig. 9b. (For the O-RAN case, we added the CPU and memory usage of the platform components and xApp.)

> The CPU usage of FlexRIC is 83 % lower than O-RAN RIC, the O-RAN xApp alone using as much CPU as FlexRIC, and the rest being used by the “E2 termination”. We attribute this to an inefficient implementation (we used the default “E2 termination” image, version 5.4.8).

> Also, the O-RAN RIC uses much more RAM, which is due to the high number of platform functions running in separate containers, which are also partially written in higher-level languages, such as Go, as opposed to FlexRIC’s C.

> O-RAN RIC increases the RTT by at least three times for small and two times for medium load compared to FlexRIC.

> While the current implementation is single-threaded, a multi-thread extension is conceivable.

> Unfortunately, the implementation is closed, and thus, we could not investigate further.


##### Lima 等（RIC 功耗）（原文檔：ricpower.flow.txt；14 句）

> arXiv:2501.09509v2 [eess.SY] 21 Jan 2025

> The RIC server (Intel Xeon CPU E5-2640) hosts the RIC platform (Near-RT RIC) and the xApp instances. We employ a modified version of OpenAirInterface (OAI) FlexRIC [13]

> The RAN server (Intel Xeon Gold 6154) runs E2 node instances from where the KPIs are shared to RIC

> The RIC server also captures the CPU power consumption, following the measurement methodology of [14], utilizing Turbostat, which samples Intel’s Running Average Power Limit Energy Reporting (RAPL) every second.

> The first experiment was conducted by varying the number of connected E2 nodes while running one instance of the KPI Monitoring xApp sharing 7 KPIs with a constant report period of 10 ms (FlexRIC default configuration).

> When 26 E2 nodes are connected to the RIC, we measure over 15 MBps of traffic.

> The CPU static power consumption is 28 W in the RIC server, which corresponds to the minimum power that is always spent just by having the server on, without RIC-related operations. When RIC is running, the power without E2 traffic is near 34.5 W, we refer to this as the RIC static power consumption.

> In addition, we observe a linear increment in power when increasing the number of connected E2 nodes. From this, the projections indicate a consumption of nearly 55 W for 60 E2 connections, representing an increase of 60%.

> For this test, the report period is fixed at 10 ms and the number of E2 nodes is 4.

> The projections, in this case, show the power exceeding 50 W (an increase of over 50%) when having more than 80 KPIs shared per E2 node, while the traffic can reach up to 35 MBps.

> We find that both E2 traffic and the number of reported KPIs per node are linearly related to RIC’s power consumption

> In our final evaluation, the RIC gross power exceeds 1.4 kW

> Moreover, it is expected that the specific xApp realization and their employed optimization algorithms can pose an additional power overhead to the presented results.

> It is worth noting that for all evaluations the use of processors’ C-states [15] in the RIC server is enabled via the server’s BIOS configuration


##### ScalO-RAN（原文檔：scaloran.flow.txt；12 句）

> This paper has been accepted for publication on IEEE International Conference on Computer Communications (INFOCOM) 2024. This is the author’s accepted version of the article.

> We prototype ScalO-RAN on a Red Hat OpenShift cluster with 8 Dell PowerEdge servers, i.e., 3 control nodes and 5 worker nodes—two of which are reserved for ScalO-RAN workloads—running various Open RAN components, e.g., OSC RICs, Open5GS core network, and cellular base stations based on srsRAN and OpenAirInterface.

> In this case, the OpenShift fails to satisfy the control latency guarantees when the number of xApps exceeds 50, which is a conservative estimate for most real-world applications with hundreds of base stations [13].

> data-driven O-RAN applications consume significant resources (e.g., CPU, RAM), and they might congest the server where they execute (see Fig. 1). To ensure reliability and availability of networking functionalities, we assume that rApps, xApps, and dApps execute on dedicated servers

> we use a CNN with 231,875 parameters and a fully connected output layer; for forecasting we use a LSTM with 49,987 parameters, bidirectional memory cells, and a fully connected output layer; and for control we use a DRL agent with more than 50,000 parameters.

> We consider a single worker node of the OpenShift cluster and we deploy one xApp instance at a time. To collect the data at scale, we developed an E2 traffic generator using the opensource O-RAN dataset from [42].

> We notice that 20 xApps already consume 100% of the CPU: this saturation prevents us from accurately modeling the execution time from the CPU utilization alone. RAM usage brings more insights, but predicting inference time from RAM occupation is hard as two models might use the same RAM but execute at different speeds.

> The idle energy is Esbase = 360 J (Dell PowerEdge R750) and ea,s = {8.77, 16, 22} J for CNN, LSTM and DRL models by combining the inference/s time from Fig. 5 and the energy consumption per inference in [48].

> Our prototype embeds two Dell PowerEdge R340 worker nodes (i.e., WN1 , WN2 , Fig. 3) used for xApp deployment

> Fig. 11 shows the CPU and RAM utilization over time for both ScalO-RAN and OpenShift for a single 4-minute experiment. Here, ScalO-RAN admits only requests r1 and r2 (demanding 350 ms and 1000 ms, respectively) instantiating 82 xApps, while OpenShift admits all requests and all 123 xApps.

> Instead, CPU usage is almost 100% except for the initial deployment phase. The allocation phase is voluntarily slow, as we allocate one xApp at a time to collect reliable data.

> Results demonstrate that scaling AI solutions in O-RAN is not resource-constrained only, but also time-constrained as requirements on the inference time strongly affect how many dApps, xApps and rApps can coexist on the same server.


##### FlexScale（原文檔：flexscale.flow.txt；10 句）

> IEEE WIRELESS COMMUNICATIONS AND NETWORKING CONFERENCE: WS05. WORKSHOP ON OPEN RADIO ACCESS NETWORKS (OPEN RAN):

> Initially, the system runs one pod with a CPU utilization of 3%, monitored on Kubernetes dashboard. The HPA is set to scale between 1 and 5 pods based on CPU usage

> As xApps increase, CPU usage rises to 96%, prompting the HPA to add a pod to balance the load. The Kubernetes dashboard confirms this by showing CPU utilization drop to 46%

> After terminating 4 xApps, the load decreases to 31%, and with one more termination, it drops to 15%

> When idle for 3 minutes, the system scales down from 2 pods to 1

> Scale-Up Condition: When CPU utilization exceeds 80%, a new pod is added to handle the increased load.

> Simulations show that FlexScale efficiently scales xApps across multiple Near-RT RIC pods, addressing system limitations.

> If a single Near-RT RIC is deployed, a significantly higher median latency of 21.1 ms can be experienced.

> The number of highly resource-intensive xApps increased from 17 to 35 (which is an increase of approximately 105.88%), while the less resource-intensive xApps increased significantly from 38 to 89 (134.21%).

> Single Pod strategy shows the highest average utilization (52.8%) compared to HPA (7.9%) and VPA (31.6%)


##### OREO（原文檔：oreo.flow.txt；8 句）

> However, as the use of ML takes a substantial toll on the system resources, it is imperative to devise novel orchestration policies that effectively minimize the xApps computational footprint within the O-RAN architecture, especially when resource availability is limited.

> as long as a minimum memory and disk allocation is guaranteed, only the CPU allocation has an impact on the xApps processing latency

> Our experimental platform includes an O-Cloud environment where xApps can be instantiated as docker containers.

> In our experiments, an MNO module generates a service request every 100 s.

> Each service has a 100-s lifetime and the traffic scenario is determined using the dataset in [9], which refers to a base station serving 6 users, evenly split into eMBB, URLLC, and mMTC-like traffic patterns.

> although OrchestRAN provides lower service latency and higher service quality, it uses 60% and 100% higher CPU consumption than OREO and Optimal, respectively.

> While OrchestRAN employs almost the whole CPU budget under all scenarios (Fig. 5 (left)) and takes a significant toll also on RAM (Fig. 5 (center)) and Disk (Fig. 5 (right)), OREO yields substantial resource savings (25.6% of CPU).

> yielding a 37.5% reduction on CPU consumption with respect to the state of the art.


##### Tella 等（vRAN 資源剖析）（原文檔：resprof.flow.txt；8 句）

> Experimental evaluation of all the vRAN scenarios with OpenAirInterface (OAI) [11] 5G setup.

> A K8s cluster with one node (one master node) has been deployed in R750 Xenon scalable processors servers.

> This paper mainly focuses on profiling the resource utilization and power consumption of the RAN (gNB, DU) network function deployed as k8s pods under various workloads.

> We can observe that throughput increases with the number of cores increase, however, after 3 CPU cores, the throughput is not very much.

> The maximum throughput achieved in monolithic is 249 Mb/sec, dis-aggregated case is 246 Mb/sec, and in the scenario of CUPS is 251 Mb/sec.

> We can observe that in all the considered scenarios around 3000 millicores are used even when we set the 4000 millicores during the experimentation.

> We have observed that the CUPs scenario consumes more power compared to the remaining two for a given workload.

> In all experiments, ten independent runs are performed and derived confidence intervals at a level of 90%.


##### FlexApp（原文檔：flexapp.flow.txt；7 句）

> Furthermore, in Fig. 6b, we compare the CPU utilization of the xApp to receive the transported messages among the E2* interface, the gRPC, and the RMR/SI95. We can see that the E2* interface consumes considerably less CPU resources (i.e., 101.5% compared with 260% and 235%) than the other two.

> Since our focus is on the transport mechanism, a simple 1-to-1 relationship between xApp and FlexRIC is applied (similar to [10]), but with two different TTI values, i.e., 250 µs and 10 ms.

> To represent the RAN functionalities and perform the report service, we use the E2-emulator provided by the FlexRIC.

> increase when there are either 32 E2-emulators4 or 32 xApps, but remain below 1 ms for ultra-low latency operations.

> up to 350 xApps could be supported per machine, and the average E2E latency is around 6 ms. This limitation is due to the thread mode implemented in our prototype and the way messages are enqueued.

> the xApp using RMR/SI95 must handle the message from the NearRT-RIC for routing management before handling the message, and the message must be encoded/decoded several times between each micro-service.

> TABLE I: Experimental environment.


##### PRANAVAM（原文檔：pranavam.flow.txt；6 句）

> 2023 IEEE Future Networks World Forum (FNWF) | 979-8-3503-2458-7/23/$31.00 ©2023 IEEE | DOI: 10.1109/FNWF58287.2023.10520475

> We conducted the experiments in a 6 CPU and 8GB RAM Ubuntu 20.04.6 OS virtual machine created on top of 11th Gen Intel(R) Core(TM) i3, 4 Cores, 8 logical processors machine. The end-to-end 5G system which consists of 5G core, RAN and UE was emulated in a single machine.

> The results shows a performance improvement of around 22-26 percent in PRANAVAM in the downlink direction from the 5G core to UE.

> The downlink throughput for 1 connection from a single UE was around 40 Mbps because of the throughput limitation of several others components in the end-to-end system used for evaluation.

> As it needs to perform operations on every bit of the packet payload, ciphering is CPU intensive [14] and can pollute the cache

> We decided to leverage OAI because OAI supports the O-RAN split using multiple network interfaces.


##### PRAVEGA（原文檔：pravega.flow.txt；3 句）

> In 1st Workshop on eBPF and Kernel Extensions (eBPF ’23), September 10, 2023, New York, NY, USA.

> We argue that the Central Unit User Plane (CU-UP) component is likely the bottleneck in the 5G RAN user plane data path and therefore focuses on optimizing its performance.

> Ciphering/Deciphering are optional CPU-intensive operations in the PDCP layer.


##### CUP4（海報）（原文檔：cup4.flow.txt；2 句）

> Result: CU processing latency with the fastpath is up to 80x (median) and 25,000x (99%-ile) better!

> Under heavy load, cannot deliver bounded performance.


##### Rodrigues 等（SBrT 2025）（原文檔：sbrt.flow.txt；2 句）

> XLIII BRAZILIAN SYMPOSIUM ON TELECOMMUNICATIONS AND SIGNAL PROCESSING - SBrT 2025, SEPTEMBER 29TH TO OCTOBER 2ND, NATAL, RN

> Server-1, equipped with an Intel Core i7-12700 CPU @ 2.10GHz and 16GB of RAM, hosted the srsRAN gNB, acting as the base station in the network setup. Server-2, powered by an Intel Core i7-14700 CPU @ 2.10GHz and 16GB of RAM, runs the emulated srsRAN UE as well as containerized instances of Open5GS and OSC-RIC i-release minimal version.


##### Janus（原文檔：janus.flow.txt；23 句）

> The 29th Annual International Conference on Mobile Computing and Networking (ACM MobiCom ’23), October 2–6, 2023, Madrid, Spain.

> For the evaluation of Janus we use a server equipped with 48 physical cores (Intel Xeon Platinum 8168 @ 2.7GHz) and 196GB of RAM with hyperthreading disabled.

> The server is running Linux v5.15 with the PREEMPT_RT real-time patches applied [93] and optimizations for real-time performance, including disabled P and C-States and hugepages of 1GB.

> we are able to deploy 3 cells with a 4 × 4 MIMO configuration3 and to generate a max of 1Gbps downlink and 45Mbps uplink per cell

> In all setups, the Janus hooks are invoked by affinitized threads and scheduled using the SCHED_FIFO policy, with a scheduling priority of 94.

> Finally, note that Janus requires a single CPU core for all of its functionalities. The rest are allocated to the vRAN functions.

> The difference (orange), is the runtime budget for Janus codelets, and it varies from 200 μs to 600 μs.

> Our design goal assumes a codelet run-time budget can be as low as 20μs.

> We consider the worst execution case for each codelet (i.e., maximum number of devices, maximum bandwidth etc) and report the time for patched codelets.

> We observe that the runtime of all the codelets is well below the 20μs time budget discussed in §7.1 (< 8μs for the worst codelet)

> codelets combined take < 0.5% of the eMBB slot processing time budget.

> We do not observe any change in the link performance after loading the codelets.

> As we can observe, in the case of a single hook call, the overhead is negligible (< 1ns) for all cases. The difference goes up to 10ns for the 99.9 and 99.999 percentile in the case of the 10 hooks (∼ 1ns per hook call).

> All this adds up to more than ∼24ns per checkpoint for a reference Xeon Platinum 8168 CPU @ 2.7GHz.

> The runtime overhead can become significantly high for a small N (e.g. more than 100% for ID), because runtime checks are executed very often

> for small packet sizes (< 2KB) the execution runtime both at the median and the tail remains below 1 μs and then gradually increases for large packet sizes, but always remains below 2μs even for jumbo packets of 9KB.

> For small packets (< 500B), Janus can send more than 80kpps, which drops to 20kpps when sending 9KB packets.

> This means that a single Janus device can handle up to 4 cells (light blue and orange area) for demanding use cases and more than double for more lightweight monitoring.

> The output rate of Janus is currently limited by the socket-based UDP communication.

> the naive interference detection method results in a data collection rate of 172Mbps, while the inline pre-processing method results in a collection rate of 4.5Mbps; almost 40× less.

> this codelet runs for 51.4 μs on the median and 52.2 μs on the 99.999 percentile.

> This allows for static verification at the expense of slightly increased memory consumption (which is not a bottleneck in a vRAN system).

> Xenofon Foukas, Bozidar Radunovic, Matthew Balkwill, Zhihua Lai


##### EdgeRIC（原文檔：edgeric.flow.txt；13 句）

> arXiv:2304.11199v3 [cs.NI] 2 May 2023

> DRAFT, February 15, 2023, ArXiv

> Intel Xeon Gold 5218R CPU @ 2.10GHz, 20 cores and Intel i9 CPU @ 2.4GHz, 12 cores, without using GPUs.

> It can thus run on separate CPU cores from the O-DU microservices.

> We therefore publish RAN-level information once every TTI

> The downlink channel operating at 10 MHz was fully loaded, with an over-the-air throughput between physical radios of approximately 37.5 Mbps during these experiments.

> even while publishing information and receiving control actions for about a hundred UEs (physical and virtual), the median round trip latency of our implementation is an acceptable 100 μs.

> The mean value is less than 100 μs, which implies that TTI-scale execution is straightforward on general purpose compute.

> We observe that the end-to-end latency is always less than 1 ms

> Finally, we measure the computational overhead of running EdgeRIC, as compared to running the vanilla srsRAN stack under a full traffic load.

> We see that the difference in CPU utilization is only about 20%, which means that EdgeRIC is fairly lightweight and does not need execessive additional compute resources.

> Training takes about ten minutes, while execution takes less than 150 μs.

> Our demonstrations are with four users, primarily due to the instability with our setup of srsRAN for a larger number of UEs.


##### dApps（Lacava 等）（原文檔：dapps.flow.txt；11 句）

> This paper has been published in open access on Elsevier Computer Networks. This is the author’s accepted version of the article.

> Both systems used the same version of OAI and our dApp prototype, running on Dell PowerEdge R730 servers and Universal Software Radio Peripheral (USRP) x310 SDRs.

> We use the OAI configuration for the Frequency Range 1 (FR1) band n78, with a center frequency of 3.6192 GHz and a bandwidth of 40 MHz.

> Table 2 presents a summary of the overheads introduced by the different transport layers protocols, i.e., the number of bytes introduced by the protocol stack to guarantee message delivery.

> The additional overhead caused by TCP is 20%

> In our experiments, the ASN.1 PDUs generate a constant 0.05% overhead across all protocols, which adds to the overhead generated by each protocol.

> For the Indication Messages, each I/Q sample is encoded using 4 bytes, and we evaluated four payload sizes of 1536, 3072, 6144, and 8192 bytes, which correspond to 384, 768, 1536, and 2048 I/Q samples, respectively.

> Results in Fig. 9 demonstrate that our dApp prototype achieves real-time control loops with an average aggregated latency of 400 μs, consistently remaining below 450 μs.

> The major contribution to the elapsing time of the loop is represented by the Elaboration of the Indication Message, i.e., the ASN.1 decode and the intelligent control logic implemented by the dApp to analyze the data.

> in the Colosseum testbed, the average throughput measured without the dApp is 71.34 Mbps, while we measure an average throughput of 71.53 Mbps when the dApp is enabled. Similarly, in the Arena testbed, the throughput decreases slightly from 77.98 Mbps without the dApp to 76.37 Mbps with the dApp.

> Additional information is represented by compute telemetry, i.e., information on CPU, RAM, and accelerator utilization that can be streamed at high frequency (e.g., hundreds of microseconds)


##### dApp 特性化（Boeira 等）（原文檔：dappchar.flow.txt；22 句）

> arXiv:2605.05426v1 [cs.NI] 6 May 2026

> Implementation of open-source and reproducibility artifacts available upon acceptance of the paper [8].

> Server: Intel Xeon Silver 4210R (10 cores @ 2.4 GHz), 64 GB RAM, NVIDIA RTX 8000 GPU, BlueField-3 smart NIC (16 ARM cores @ 2.6 GHz, 16 GB memory).

> We use OpenAirInterface v2.3.0 [26] with E3 interface support, operating in TDD mode (20 MHz @ 3.5 GHz), 30 kHz subcarrier spacing (numerology 1), and a proportional-fair MAC scheduler.

> there is no over-the-air wireless segment, so HARQ retransmissions and RF-induced jitter are excluded by design.

> Resource metrics: CPU/GPU utilization (sampled at 1 s intervals).

> Each phase competes with the DU processing budget on shared CPU cores.

> Co-located containers (dApp+RAN in one container) achieve near-identical performance to bare-metal with less than 0.5 ms overhead for all workloads.

> The virtual network bridge introduces 1-2 ms of additional latency from packet copying and context switching between network namespaces.

> Xception’s mean latency reaches 7.31 ms in separated containers versus 6.05 ms in co-located containers

> In the previous experiments, we allocated all ten available CPU cores to both the dApps and the RAN node.

> Assigning additional cores to these workloads degrades performance by 15–30% due to cache invalidation caused by OS-level core migration.

> Performance scales well up to 6 dApps, with latencies consistently below 7 ms.

> with 10 dApps (matching the available core count), the latency reaches 9-10 ms with approximately 10% samples exceeding the deadline.

> The results show that GPU utilization remains below 2% even with 16 dApps, while the CPU becomes fully saturated.

> which consumes 3-4 ms per dApp on the CPU despite inference being offloaded to the GPU.

> Thus, operators should provision roughly one CPU core per dApp or distribute workloads across multiple hosts before reaching saturation.

> Fig. 8: Resource utilization reveals the bottleneck: GPU idle (<10%) while CPU saturates (100%).

> Smart NICs achieve lower latency than bare-metal servers, despite using slower ARM cores (2.6 GHz vs. 3.2 GHz Xeon).

> deadline violations from 18% to 3% when offloading lightweight dApps (EBS, FFT, FCN) to the smart NIC.

> Since the RF simulator excludes HARQ retransmissions and channel-induced jitter, the reported latencies constitute a lower bound

> Fig. 10: Smart NIC deployment outperforms bare-metal in terms of latency despite slower CPUs (2.6 GHz ARM vs. 3.2 GHz Xeon) with all three dApps.


##### dApp CPU 編排（Crespo 等）（原文檔：dappcpu.flow.txt；12 句）

> This work has been submitted to the IEEE for possible publication.

> experiments were conducted on a testbed implementing the O-RAN Split 8 architecture, where the DU carries out both the high and low PHY and the RU is limited to the Radio Frequency (RF) chain.

> The srsRAN RAN stack is run on a computer with ArchLinux as OS running the Linux Kernel 6.10.2, equipped with a Intel(R) CoreT M i9 − 14900K CPU with eight cores with Simultaneous Multithreading (SMT) disabled.

> up to five independent srsRAN gNB containers were launched on the eight physical cores reserved for the O-DU.

> context switches climb rapidly until three gNBs and then plateau; utilisation grows almost linearly; meanwhile, higher IPC and lower MPKI suggest that additional threads exhibit a more cache-friendly access pattern.

> Figure 1a confirms the quadratic relation between frequency and power consumption predicted by the dynamic term of the model, while Figure 1b shows the exponential growth of power consumption with increased CPU utilization.

> Configuration I, the unmodified system with the Linux performance governor, keeps all cores at peak frequency, draws 38 W, and delivers 50 Mbps.

> Configuration III relaxes affinity but enables on-demand frequency scaling. Average consumption declines sharply to 26 W

> Average draw reaches the floor at 19.5 W, a 49 % reduction from the baseline, while throughput improves marginally to 51 Mbps.

> all measurements were taken with the dApp running in user space and communicating via its local API, adding less than 0.3 % CPU overhead

> slot-level latency never exceeded the 1 ms TTI budget in any configuration

> While these were not directly applied in this work, their effects were characterized through extensive profiling.


##### OCUDU E3Controller（Feraudo 等）（原文檔：ocududapp.flow.txt；22 句）

> This paper has been accepted for publication at the 20th ACM Workshop on Wireless Network Testbeds, Experimental evaluation & Characterization (WiNTECH ’26), co-located with ACM MobiCom 2026, Austin, TX, USA, October 30, 2026.

> The cell operates in band n78 with 30 kHz subcarrier spacing and 100 MHz channel bandwidth, corresponding to 273 PRBs.

> using 4 DL and 4 UL antenna ports. We use one Samsung S23 phone as the UE

> The E3Controller executes within the same pod as the OCUDU process, with its polling, worker, and publisher threads pinned to dedicated CPU cores to minimize scheduling interference.

> We drive User Datagram Protocol (UDP) traffic with iperf3 for 60 s at a target rate of 500 Mbps in the DL and 100 Mbps in the UL, repeating each run five times.

> In the DL direction, all four configurations achieve approximately 490 Mbps, with nearly identical distributions.

> We measure the container’s power consumption using Kepler

> The CPU column is the container’s aggregate CPU occupancy in cores, where each core represents a fully utilized CPU.

> Compared with the OCUDU baselines, the E3Controller adds roughly two CPU cores through its polling, worker, and publisher threads, with the dApp contributing a smaller, traffic-gated share on top.

> Because these threads poll rather than compute, the dominant cost of the framework is therefore CPU occupancy, not energy.

> The stack draws only 14 W in the DL and 11 W in the UL, against 11 and 10 W for the baselines, an overhead of a few watts, and its resident memory grows from 3.5 to 4.4 GB, about 0.4 GB each for the E3Controller and the dApp.

> The stack occupies 4 cores in both the DL and UL, and the small power difference between them follows the RAN’s own load rather than the sensing pipeline.

> This matches the expected behavior of an Integrated Sensing and Communication (ISAC) workload, whose footprint tracks the sensed bandwidth rather than the served traffic.

> the median latency remains between approximately 115 and 120 μs, with an interquartile range of only about 10 μs.

> are the only stages handling the I/Q payload and dominate at approximately 69 μs

> the publisher, which performs E3AP encoding and transmission through libE3, adds about 24 μs.

> JSON encodes in about 3.6 μs against 1.2 μs for ASN.1, roughly three times slower, yet remains negligible relative to the overall pipeline.

> In the current E3Controller implementation, both service models support only the reporting interface, while E3 control actions remain under development.

> 12.4 ± 1.1 11.0 ± 1.0 13.9 ± 1.2 14.3 ± 0.7

> 2.12 ± 0.18 2.05 ± 0.30 4.09 ± 0.15 4.28 ± 0.40

> 1.97 ± 0.09 1.85 ± 0.19 3.72 ± 0.57 3.72 ± 0.22

> An OCUDU gNB, deployed as a pod on OpenShift, is connected to a Foxconn


##### ORAN-HAutoscaling（Kumar）（原文檔：info16.flow.txt；40 句）

> Published: 23 March 2025

> Information 2025, 16, 259. https://doi.org/10.3390/info16040259

> The data presented come from tests on an ORAN-compliant FlexRIC deployed on a Kubernetes.

> We deployed ORAN-HAutoscaling on a Dell PowerEdge T550-Tower, which was equipped with a GPU, and ran the near-RTRIC container on Kubernetes.

> Our results showed that the system effectively handled varying numbers of xApps, with CPU and RAM utilization remaining consistent with a Kubernetes setup featuring two cores, 6 GB of RAM, and 80 GB of storage.

> For our evaluation, we use a single node within the cluster, where one xApp instance is deployed at a time.

> To gather a large amount of data, we implemented an E2 traffic generator based on an open-source ORAN dataset.

> Specifically, we use a CNN with 231,875 parameters and a fully connected output layer for classification, an LSTM model with 49,987 parameters and bidirectional memory cells for forecasting, and a DRL agent with over 50,000 parameters for control-related tasks.

> For further analysis, we also used MATLAB (https://ww2.mathworks.cn/products/matlab.html) for numerical simulations, running them on a server equipped with an Intel Core i9-9980HK processor (64 cores, 128 GB RAM).

> Table 1. Configuration parameters from YAML files.

> requests.cpu 100 m

> requests.memory 128 Mi

> limits.cpu 600 m

> limits.memory 1500 Mi

> maxReplicas 3

> targetCPUUtilizationPercentage 80%

> idleTimeBeforeScaleDown 180 s

> With the HPA configuration defined in HPA.yaml, the deployment automatically scales between 1 and 3 replicas based on CPU utilization, maintaining optimal performance without manual intervention.

> The target CPU utilization is set to 80%, ensuring that the system responds to fluctuating workloads by adjusting the pod count as necessary.

> Scale-up condition: When CPU utilization exceeds 80%, a new pod is added to handle the increased load:

> Scale-down condition: If CPU utilization stays idle (below a threshold) for 180 s, a pod is removed, but at least one pod must always remain active:

> if CPUobserved ≤ 0.1 × CPUmax for 180 s,

> We experimented with a range of CPU utilization thresholds (70%, 80%, 90%) and time periods (120 s, 180 s, 240 s) to identify the optimal values.

> The value of Cthreshold is 0.8.

> The key innovation of our framework is its ability to preemptively scale when CPU usage exceeds 80% or when latency nears a critical threshold.

> However, when the number of CPU-intensive xApps exceeds 35, Kubernetes fails to meet the latency requirements, which is a conservative estimate for real-world applications with hundreds of base stations.

> As shown in Figure 3, the system crashes after 35 xApps, yet only 73% of the CPU is used.

> We observe that when deploying 80 xApps of the KPM type, the CPU usage reaches 91%, which leads to application crashes beyond that point.

> In Figure 8, we observe that another type of xApp, which is more computationally intensive, can only run 45 instances before it consumes 75% of the CPU.

> Despite having 25% of the CPU available, these xApps consume large portions of the CPU (around 28%), leaving insufficient resources for additional applications.

> While RAM usage provides some insight, it is not as reliable for predicting total time, since different models might consume the same amount of RAM but process data at different speeds.

> The experimental setup mirrored the conditions discussed earlier, using the same three AI-based xApps, and deploying I = 162 xApp instances.

> The evaluation focused on measuring CPU and RAM utilization over a 20-min period, comparing the performance of ORAN-HAutoscaling with the multiple servers with load balancer and a single-server setup.

> In contrast, OpenShift handled only r1 and r2 requests, deploying a total of 82 xApps before it started crashing due to overutilization.

> The single-server setup, on the other hand, could only manage 40 xApps before failing.

> Specifically, ORAN-HAutoscaling can support approximately three times the number of xApps compared to these traditional systems.

> Specifically, when CPU usage reached 60%, it automatically added another pod.

> Initially, the system started with one pod, and as CPU usage crossed the 80% threshold, a second pod was automatically initiated.

> Consequently, the system was running two pods, with a CPU utilization of 46%.

> Furthermore, the probing mechanisms utilized in this framework introduce some overheads, particularly in terms of CPU and memory consumption, as they monitor and adjust resource allocation.


##### CORMO-RAN（Calagna 等）（原文檔：a250619760.flow.txt；40 句）

> This paper has been accepted for publication in IEEE Transactions on Mobile Computing. This is the authors’ accepted version of the manuscript.

> We deploy an end-to-end O-RAN system, comprising an open-source near-RT RIC [43] from the O-RAN Software Community (OSC) on a Red Hat OpenShift cluster [44].

> From an infrastructure standpoint, our cluster comprises four Dell R760 compute nodes equipped with 128 Intel Xeon 8462Y+ CPUs, 512 GB of RAM (16 × 32 GB DDR5 blocks working at 4.8 GHz frequency) and 960 GB of storage (NVMe disk operating at a maximum link speed of 16 gigatransfer/s).

> Kepler, on the other hand, is a renown framework that uses advanced power models to estimate real-time energy consumption at the pod level (i.e., at the Kubernetes fundamental unit).

> Given the importance of accurately estimating a system carbon footprint [48], Kepler accounts not only for the active computations but also for idle power, i.e., the static node power.

> To run our experiments, we consider two publicly available xApps that differ in terms of computational complexity, namely, the DRL-xApp [52], [53] and the KPM-xApp [54].

> To allow for an accurate scalability analysis of the aforementioned migration strategies when hundreds of xApps are deployed on the RIC, we build an E2 agent emulator capable of synthetically generating traffic with varying loads (see Sec. V-A).

> For fault-tolerance purposes, we fix the size of the etcd cluster to three, i.e., the number of the control-plane nodes in our OpenShift cluster.

> All presented results are averaged over 50 repetitions and have a 95% confidence interval.

> Each class is also evaluated against different values of state size ρ∈{1 MB, 10 MB, 100 MB}

> Eventually, Class D targets scenarios where control is frequent (e.g., every 100 ms) and many KPMs are processed at the same time (i.e., large message size), which models time-critical applications, e.g., self-driving Unmanned Aerial Vehicles (UAVs), requiring low latency control.

> Table III: Experimental parameter settings for SDL, under ρ=1, ν=1 (upper), and xApp resource consumption (lower)

> Table IV: Experimental parameter settings for idle near-RT RIC consumption and SM resource usage ∀k, ρ, ν

> (ii) the load-based resource consumption, which scales linearly with the number of xApps hosted by s [58]; and (iii) the resource consumption required to execute the specific migration strategy.

> Disk resources leveraged by our xApps (Sec. IV) are negligible, yielding pDISK,k =0.

> =128 (virtual) CPU cores

> We notice that the values of CPU and power consumption in both cases are comparable, suggesting that the way the xApp retains its state has no significant impact on its resource consumption.

> Results also underline that CPU and power consumption are independent of the xApp state size but strongly depend on the xApp class.

> In fact, the AI algorithm of an xApp of class D produces an inference on the input metrics every 100 ms, yielding a higher resource consumption than an xApp of class A, which, instead, does that every 1 s.

> Remarkably, regardless of the SM strategy, the instantaneous CPU usage and power consumption remain constant as the state size grows.

> significantly higher than ρ and they are independent of k, as Mk is affected by neither the message size nor the message frequency.

> This behavior is because (i) the xApps’s AI model consumes more memory than that used to store the KPMs received over E2; and (ii) the execution of AI models requires frequent allocation/release of memory pages to handle tensors [57].

> Regardless of the xApp nature, its memory usage Mk and dirty-page rate rk depend primarily on the state size ρ and not the traffic class k.

> Table II: Breakdown of the etcd communication latency overhead within an xApp control loop under high traffic load, i.e., 50 xApps of type D

> Importantly, the PUT latency never exceeds two milliseconds even in extreme scenarios with many xApps of class D.

> These findings reveal than even in such high demand scenario, the total latency overhead never exceeds five milliseconds, which is compatible even with the tightest near-RT RIC control loop deadline of 10 ms.

> Fig. 6 shows that migrating a KPM-xApp yields an approximately 3× lower value of TDSM compared to the DRL-xApp, with highest gap on the network transfer contribution.

> the latency overhead introduced by checkpoint and restore operations dominates the overall migration downtime, which is in the order of 2 s and thus incompatible with any near-RT RIC control loop deadline.

> Additionally, the number of xApps needed to control the RAN might vary significantly from peak hours, when traffic demand is high, to nighttime, when most cells might be in energy-saving mode or even turned off.

> Indeed, [3] profiles various types of xApps in terms of their energy consumption and demonstrates that scaling up the number of concurrently running xApps leads to a proportional increase in the overall energy usage of the near-RT RIC cluster.

> As expected, lower values of ν imply more frequent etcd maintenance operations, yielding an increase on CPU usage and power consumption that is up to two orders of magnitude for low values of Λk (e.g., comparing Fig. 12a and Fig. 12c).

> Moreover, when ν=1 s, both CPU usage and power consumption exhibit a slightly decreasing trend with respect to Λk .

> On the other hand, when ν=120 s (i.e., when etcd is not saturating), CPU usage and power consumption grow with Λk .

> For all xApp classes, both CPU and power consumption exhibit a linear relationship with the total number of xApps.

> In general, both memory and disk usage exhibit a linear relation with respect to the total traffic load, i.e., the number of xApps.

> While we consider CORMO-RAN optimization cycles to run on an hourly basis and as an rApp within the non-RT RIC, the ultimate decision of when and whether to trigger CORMO-RAN is driven by traffic dynamics and is thus left to the network operator.

> (iv) in general, comparing to SDL, SM strategies achieve higher values of energy gain (up to 64%) as they do not require the additional cost to host and maintain the SDL backend database.

> Such gain approaches 0% when the activation ratio is 1, i.e., same energy consumption as the baseline.

> (c) SDL yields up to 87% reduction in energy consumption compared to SM (Fig. 2c).

> However, their contribution to the RIC’s cluster energy consumption is nonnegligible, especially in large deployments with hundreds of xApps [3].


##### Pramanik 等（srsRAN eNB）（原文檔：eurecom6780.flow.txt；23 句）

> Authorized licensed use limited to: EURECOM. Downloaded on May 05,2022 at 08:44:34 UTC from IEEE Xplore. Restrictions apply.

> srsENB+srsEPC (Edge node)

> In particular, we leverage an srsRAN implementation of an eNB and investigate its CPU and memory consumption under different experimental settings.

> The edge host is equipped with an Intel i7-7700HQ 4-cores CPU and 8 GB of DDR4 RAM, while the UEs feature an Intel i7-8550U 4-cores CPU and 16 GB of DDR4 RAM.

> As RF front-end, Ettus Universal Software Radio Peripheral (USRP) B210 devices are used

> It is compliant with LTE Release 9 and supports up to 20MHz bandwidth channels as well as transmission modes from 1 to 4, all using the frequency division duplexing (FDD) configuration.

> The eNB is configured in band 7 (FDD) and the transmission bandwidth has been set to 10 MHz, corresponding to 50 RBs.

> Specifically, the percentage of consumed CPU is collected by sampling the top reports every second, over a period of 200 seconds.

> The results have been obtained by averaging over 10 experiments; in every plot, both the average value of the presented performance metric and the corresponding 95% confidence interval are shown.

> For this experiment, UDP traffic is generated at the eNB at 30 Mbps and sent to the UE, setting the number of allocated RBs to 50.

> as an example, for MCS= 27, a single user consumes around 51% of a single CPU of the edge node.

> well approximated as a linear increasing function of the MCS, i.e., CPU[%] = 0.429 × MCS + 39.58.

> linear increasing function of the number of occupied RBs, i.e., CPU[%] = 0.2892 × No RB + 37.02.

> As an example, for MCS= 27, the average CPU consumption with four UEs is 62% of a single CPU, i.e., about 30% more than with one UE.

> CP U [%] = 4.099 × n + 44.935 .

> Specifically, every additional UE is expected to entail about 4.1% of increase in CPU usage at the eNB; it follows that 15 users will easily consume up to 100% of a CPU.

> CP U [%] = 3.9 × n + 0.369 × m + 35.658

> Furthermore, we observe that 3.24 GB of memory are consumed with four connected UEs, which is over 20% more than when only one UE is connected.

> Memory[%] = 0.42 × n + 4.55,

> for a fixed value of the MCS index, the average CPU consumption of the eNB increases significantly as the number of users increases, although the traffic load is kept constant.

> In particular, the percentage of memory utilization (left-hand side y-axis) increases almost linearly with the number of users, in spite of the constant traffic load.

> If more than 4 cores are available, increasing the number of physical threads above 3 does not add any benefit, because the maximum tolerable latency is 3 ms (3 pipeline stages).

> Though the analysis considered the impact of traffic volume, the evaluation could be extended to considering fluctuating radio conditions.


##### Mekki 等（OAI AMF）（原文檔：srsprof.flow.txt；17 句）

> 3) OpenAirInterface’s 5G Core Network, more specifically the AMF (Access and Mobility Management Function).

> The test facility includes a Kubernetes cluster, which is deployed on top of an Intel server PowerEdge T440 with 128GB of RAM and 64 Core (Intel(R) Xeon(R) Silver 4216 CPU @ 2.10GHz) with hyperthreading enabled.

> The cluster was bootstrapped using Kubeadm v1.20.1, and the host operating system is Ubuntu 18.04.5.

> While the tests are running, the tester collects resource usage from the Prometheus instance in the cluster and stores it in a file.

> To perform the test and generate 5G attach requests, we use my5G-RANTester 4 , my5G-RANTester is a tool for emulating control and data planes of the UE and gNB (5G base station).

> The explored resource allocations vary from 0.5 to 4 CPUs with an increment of 0.5 each test and memory from 256 MB to 4096 MB with an increment of 256 MB each test.

> The number of simultaneous registration requests that are sent to each instance varies between 10 and 400.

> To obtain the performance of the AMF, we measure the registration time, which represents the time between the sending of the attachment requests from the UE (User Equipment) until the UE receives the authentication request.

> Indeed, we remark that the higher the CPU allocation to the AMF is, the lower the registration time is. This is valid between 0.5 and 2 CPU, after which the performance is constant.

> We see that an increase in the relative CPU results leads to high registration times.

> This is true for CPU allocation between 0.5 and 2 CPUs; afterward, providing more CPU does not improve the latency of the web application.

> Similar to the precedent tests we vary the CPU configuration of the RabbitMQ pod from 0.5 to 4 CPU, while we vary the memory from 1024 MB to 4096 with increments of 256 MB.

> Fig. 7 shows that the proportion of high latencies is largest when the relative CPU utilization is between 0.8 and 1.

> when the allocated memory was low (around 1024 MB) it resulted in several container restart due to an OOM signal.

> In this experiment, we consider the relative CPU and memory, which represent the percentage of resources used from the provided limit.

> by aiming to keep the relative CPU and memory values less than 0.8, which anticipate any misconfiguration of application resource.

> If the resource usage/limit ratio approaches one, we update the Edge application with more resources to avoid performance degradation and service disturbtion.


##### RIC-O（Almeida 等）（原文檔：rico.flow.txt；16 句）

> This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible.

> We assume that the Near-RT RIC can be disaggregated and distributed into five main groups of components: Near-RT RIC Management (RIC Man), E2T, SDL/STSL, NIBs, and xApps

> Moreover, a single RIC Man is probably able to serve all E2 nodes.

> In a small RAN with a few dozen or less E2 nodes, it may be possible to deploy a single Near-RT RIC that satisfies the latency-sensitive control loop of the corresponding xApps.

> In this part of the evaluation, we assume as RAN topology a next-generation hierarchical network with 512 E2 nodes organized in three main tiers [24].

> There are two xApps, and both of them access the database, i.e., SDL/STSL and NIBs.

> In this part of the evaluation, we run the experiments in a scenario with five CNs, which are virtual machines (VMs) with the following configuration: 4 vCPUs, 8 GB RAM, and 50 GB of the virtual disk.

> These CNs are worker nodes in a K8S cluster managed by a master node running a sixth VM with the following configuration: eight vCPUs, 16 GB RAM, and 100 GB of the virtual disk.

> All VMs are hosted on a DELL PowerEdge M610 server with four Intel Xeon X5660 processors and 192 GB RAM, which runs VMware ESXi 6.7 as the hypervisor.

> We also employed an E2 simulator to represent four E2 nodes that must be served by the Near-RT RIC.

> Our implementation is based on the open-source versions of the Bouncer xApp* and the E2Sim† from the O-RAN SC.

> In addition, the figure presents the CPU utilization of some essential software components (i.e., RIC-O Deployer, RIC-O Optimizer, xApps, and E2T), which helps keep track of the actions performed by RIC-O.

> However, we have not identified relevant information that justified presenting measurements related to Near-RT RIC nor RIC-O components.

> In this context, our prototype monitors CPU, memory, and network latency from K8S system pods, Near-RT RIC pods, and K8S nodes.

> The Monitoring Loop is executed regularly at every second.

> After 10 seconds, the Monitoring System considers that the event is a consistent control loop violation and notifies the RIC-O Optimizer to compute a new solution, at time instant 160s, as indicated by the event Optimization trigger.


##### MANATEE（原文檔：manatee.flow.txt；24 句）

> This work has been submitted to the IEEE for possible publication.

> We instantiate the OSC Near-RT RIC on a three-node Kubernetes K3s cluster [39]. Each node has an 8-core CPU and 32 GB of RAM, running Linux kernel 5.19.0-41-generic and Ubuntu Server 22.04.

> Istio (demonstration profile) for service mesh capabilities (version: 1.28.0), and Ansible for CI/CD orchestration through declarative playbooks (version: 2.18.0).

> (i) the OSC E2 simulator for synthetic traffic generation; (ii) the ORANInABox solution4 comprising OpenAirInterface (OAI) gNB and User Equipment (UE) components; and (iii) an OAI deployment interfaced with an NI USRP X310 Software-defined Radio (SDR) for realworld validation.

> The metrics collected by Prometheus include infrastructure-level telemetry (CPU, memory, network, pod health).

> requests flow at 100 msg/s for 60 s, then switch to 1000 msg/s for 20 s, and finally return to 100 msg/s.

> Results indicate that Istio service mesh is 61% slower than Istio Ambient mode and the no-mesh deployment. In contrast, Ambient mode exhibits only an 11% average performance degradation compared to the no-mesh baseline.

> In general, across both tests, the Istio service mesh introduces an overhead of between 60-75% compared to the test without a mesh. However, the additional latency remains well below 1 ms and does not significantly impact performance for the considered traffic types.

> Each experiment run is repeated 100 times to ensure statistical significance.

> Create operations range from 6.9 s (Istio Ambient) to 7.6 s (Cilium), representing a maximum overhead of around 10% compared to the no-mesh baseline (7.3 s).

> Update operations exhibit consistent performance (20.0 to 20.5 s)

> Delete operations show minimal impact (10.1 to 10.6 s)

> The pipeline executes in approximately 5.6 s per target gNB on average, introducing minimal overhead for validating xApp behavior across each environment.

> This measurement excludes the duration of manual approval gates

> resulting in a total automated execution time of approximately 16.8 s.

> A mock E2 simulator is configured to generate indication messages at controlled rates

> increasing the percentage of requests directed to the v2 xApp by 5% every 6 minutes, thus completing the full migration in approximately 2 hours.

> in the high-load (1000 msg/s) case it increases to approximately 100 ms.

> This 600 msg/s threshold corresponds to the saturation point of the TCP connection, beyond which the combination of increased round-trip latency, socket buffer exhaustion, and message processing overhead leads to packet drops and retransmissions

> In general, the xApp demonstrates the ability to undergo a traffic load of around 600 msg/s, which also corresponds to 0 errors in the error plot, typical for standard TCP connections.

> More errors, however, appear in the high-load scenario due to resource saturation, which typically triggers an automated rollback in the deployment pipeline.

> This prevents conflicts that would otherwise arise if both xApps simultaneously issued control commands to the same RAN E2 nodes.

> ingress traffic remains balanced at approximately 100 msg/s for both xApp versions throughout the whole experiment

> with no observable overlap and just a slight gap of 6 s in control authority due to the Ansible playbook action delay


##### X5G（原文檔：x5g.flow.txt；18 句）

> This work has been accepted for publication on IEEE Transactions on Mobile Computing.

> The DU-low is implemented using the NVIDIA Aerial Software Development Kit (SDK) [19] on in-line GPU accelerator cards, whereas DUhigh and CU are implemented by OAI on general-purpose Central Processing Units (CPUs).

> In our setup, we also combine the CU and the DU-high into a combined L2/L3 gNB Docker container, but the F1 split has also been deployed and tested.

> The 8 ARC nodes that execute the containerized CU/DU workloads are deployed on Gigabyte E251-U70 servers with 24-core Intel Xeon Gold 6240R CPU and 96 GB of RAM.

> Specifically, the two PCI slots host an NVIDIA A100 GPU, which supports the computational operations of the NVIDIA Aerial PHY layer, as well as a Mellanox ConnectX-6 Dx Network Interface Card (NIC).

> Each GH combines a 72-core NVIDIA Grace CPU Superchip and an NVIDIA H100 Tensor Core GPU, linked through NVIDIA NVLink-C2C technology

> It also features 480 GB of RAM, two BlueField-3 Data Processing Units (DPUs), and ConnectX-7 NICs.

> We leverage additional servers that are part of the OpenShift cluster and are used to instantiate the various CNs and the Near-RT RIC.

> The OpenShift cluster includes three Dell R740 servers acting as controlplane nodes and two Microway Navion Dual servers as worker nodes.

> Additionally, a Dell R750 server with 56 cores and 256 GB RAM is available for the deployment and testing of additional core network elements.

> we deploy the “E” release of the OSC Near-RT RIC on a RedHat OpenShift cluster [4], which manages the lifecycle of edge-computing workloads instantiated as containerized applications.

> On the gNB side, we integrate an E2 agent based on the e2sim software library [27, 28], which is used to transmit the metrics collected by the OAI gNB to the RIC via the Key Performance Measurement (KPM) E2 service model.

> the Digital Signal Processing (DSP) at the Physical (PHY) layer of the stack is a computationally complex element, using about 90% of the available compute when run on general-purpose CPUs

> The UE is a Samsung S23 phone, which cycles randomly every 10 minutes between three different operations:

> showing the resource utilization required to run the NVIDIA ARC gNB with a single cell on a GH200 GPU.

> We can see how the utilization (in blue) drops to nearly 10% when no UE is connected, and rises to approximately 50% during DL data traffic, reflecting the system’s computation demand.

> On the other hand, during idle periods and UL communication, GPU utilization remains stable between 35% and 40%, respectively. The power draw (in orange) follows a similar trend, ranging from 129 to 132 W.

> It is important to note that these results apply to a single cell, but the resource requirements for multiple cells do not scale linearly. Each GH server can support up to 20 cells [17]


##### PACIFISTA（原文檔：pacifista.flow.txt；16 句）

> This paper has been accepted for publication on IEEE Transactions on Mobile Computing.

> proposes PACIFISTA, a framework to detect, characterize, and mitigate conflicts generated by O-RAN applications that control RAN parameters.

> the focus in [6] and in our paper is on avoiding conflicting configurations in the RAN protocol stack.

> Direct Conflicts arise when applications control the same parameter (e.g., network slicing policies).

> distances between control parameters refer to direct conflicts, while distances between KPMs refer to KPM conflicts.

> the set of parameters and KPMs considered consists of PRBs, Scheduling Policy, Buffer Size, and Throughput

> we leveraged the SCOPE and ColO-RAN components of OpenRAN Gym [12] to instantiate a cellular network with a softwarized base station and 6 UEs, and to deploy Near-RT RIC and xApps that interface with the base station through the O-RAN E2 termination.

> We consider 6 UEs uniformly distributed within 50 m from the Base Station (BS), which allocates them in three network slices (eMBB, URLLC, and mMTC) across 10 MHz of spectrum (50 PRBs grouped into 17 Resource Block Groups (RBGs)).

> xApps execute in real time and generate a new random slicing policy every 250 ms based on the distribution assigned to the xApp.

> we collected at least 3,000 samples for each xApp for each slice.

> A single benchmark on our prototype generates 1.66 Mbps/gNB of data when serving 6 UEs and storing more than 30 KPMs for each one of them.

> In our prototype, this procedure takes approximately twenty seconds.

> In our prototype, both modules are implemented in MATLAB.

> We use PACIFISTA to demonstrate that users can experience a 16% throughput loss even in the case of xApps with similar goals, and that applications with conflicting goals might cause severe instability and result in up to 30% performance degradation.

> When both TM and ES xApps coexist at the same time, throughput drops by ≈50% compared to xApp TM, while resource utilization increases compared to xApp ES

> we report the PRB allocation for the eMBB slice resulting from an 8-minute coexistence experiment in which we keep xApp 𝑎 1 always active, and iteratively activate a stochastic xApp every 2 minutes.


##### xDevSM（原文檔：xdevsm.flow.txt；12 句）

> This paper has been submitted on IEEE Transactions on Network and Service Management for possible publication.

> xDevSM is built on top of the Python-based xApp framework provided by OSC [44], [45], namely ricxappframe

> resolve contention between xApps managing the same RAN resources.

> The first deployment, illustrated in Fig. 7a consists of a single UE connected to an E2-enabled gNB running on a general-purpose PC. The gNB interfaces with a Universal Software Radio Peripheral (USRP) N300 Software-defined Radio (SDR) and operates in the 3.9 GHz n77 band with a 40 MHz bandwidth.

> The E2 node is connected to the OSC Near-RT RIC, which is deployed on a virtual machine running Kubernetes within a Proxmox cluster.

> The RAN comprises two Foxconn RPQN Radio Units (RUs), connected to two distributed units and a shared centralized unit, enabling F1-based inter-DU handovers.

> In this deployment, the Near-RT RIC is deployed as a set of OpenShift pods within a datacenter.

> From these two control exchanges performed during the experiment, we also measure the reaction time of the respective RAN software stacks when processing control messages.

> The time between sending a control request and receiving the acknowledgement (see Fig. 3) is, on average, 4.5 ms for the OAI software stack and 7 ms for the srsRAN software stack.

> it issues a slice-level PRB quota action that reduces the maximum PRB allocation by 5% at each control step until the constraint is satisfied.

> while the xApp sends the handover command to the Central Unit (CU), which triggers the F1based inter-DU handover.

> During the automatic test, relevant xDevSM xApps (e.g., KPM xApp, RC xApp) are deployed from an xApp catalog to the Near-RT RIC and interface with the gNB under testing


##### Groen 等（E2 介面加密）（原文檔：e2sec.flow.txt；15 句）

> This paper has been accepted for publication on IEEE Transactions on Mobile Computing, DOI 10.1109 / TMC.2024.3393430.

> Each SRN consists of a 48-core Intel Xeon E5-2650 CPU with an NVIDIA Tesla k40m GPU connected to a USRP X310 Software-defined Radio (SDR).

> offers a minimal version of the O-RAN Software Community (OSC) near-RT RIC (Bronze release) tailored to execute on Colosseum via an LXC-packaged set of Docker containers.

> Our experimental system (see Fig. 3) is composed of up to twelve blocks: 10 UEs, a gNB, and the near-RT RIC.

> We implement the sample KPM monitoring xApp from [18] that periodically polls the gNB for up to 31 KPMs for each UE. This generates between 200 Kbps of traffic with 3 UEs sending 6 KPMs up to 3.5 Mbps of traffic with 10 UEs sending 31 KPMs on the E2 interface.

> The gNB is connected to the near-RT RIC over a wired 10 Gbps backbone network.

> The total average delay we observe for the PT SACK is 61.12 µs, while the CT SACK is 82.64 µs.

> These results show that for the E2 Interface, with low traffic load (≤ 200kbps) and small packets (≤ 138B ), encryption has no meaningful impact on E2 interface traffic.

> We also capture CPU utilization on the gNB (sending node) for each attempted transmission rate using iperf3.

> When sending PT, the CPU utilization increases proportional to 0.00365 × T [20], whereas Fig. 10 shows the CPU utilization for CT grows proportional to 0.2 × T until it reaches saturation.

> Therefore, we conclude that encrypting all traffic increases CPU utilization by roughly two orders of magnitude

> In our system, using AES256 CPU utilization is a limiting factor for encrypting traffic when the attempted transmission rate is ≥ 575 Mbps.

> the processing delay difference between CT and PT is ∆Dproc ≤ 50 µs for all tested packet sizes.

> We use iperf3 to generate traffic at specific bit rates for 10 seconds and regularly increment the transmission rate.

> it is important to point out that the exact values of all these results depend heavily on the specific system resources and network topology considered.


##### Sthamer（TH Köln 學士論文）（原文檔：sthamer.flow.txt；14 句）

> The DN.Lab provided a virtual machine with 8 CPU threads, 16 GB of memory, 80 GB of storage, and Ubuntu 22.04 LTS installed.

> Table 10 shows a comparison in CPU and memory requirements between a minimal FlexRIC and O-RAN SC Near-RT RIC deployment. The O-RAN RIC requires more resources than FlexRIC. This is because the O-RAN RIC is split into multiple functions, each running inside its own container. Despite that, the resource requirements of the O-RAN deployment are manageable and should not be problematic.

> Performance and resource requirements in the real world using hundreds of connected E2 nodes could not be evaluated in this work.

> CPU % 0.01% 0.00% MEM USAGE / LIMIT 1 . 5 1 6MiB / 1 5 . 6 1 GiB 2 . 1 9 5MiB / 1 5 . 6 1 GiB

> ric_dbaas ric_appmgr python_xapp_runner r i c _ e2 t e r m ric_submgr ric_e2mgr ric_rtmgr_sim

> CPU % 0.13% 0.00% 0.00% 0.03% 0.04% 0.02% 0.00% MEM USAGE / LIMIT 2 . 4 4 5MiB / 1 5 . 6 1 GiB 8 . 2 6 2MiB / 1 5 . 6 1 GiB 1 . 6 6 8MiB / 1 5 . 6 1 GiB 2 . 2 3MiB / 1 5 . 6 1 GiB 1 0 . 8 7MiB / 1 5 . 6 1 GiB 7 . 1 8 8MiB / 1 5 . 6 1 GiB 2 . 0 8 2MiB / 1 5 . 6 1 GiB

> The monitoring period is limited by srsRAN to 1s.

> Therefore, they provide a stripped-down version of the Near-RT RIC that does not require a Kubernetes cluster to run but instead uses plain Docker containers.

> The Routing Manager (rtmgr) requires a Kubernetes environment and is therefore simulated using an implementation provided by SRS.

> The limiting factor was the CPU performance of the test server. Multiple cores are at 100% utilization during the measurement, as radio simulation is quite resource-intensive.

> However, starting the CU and DU individually is currently impossible.

> This deployment scenario is the same as scenario 1, except that the gNodeB is configured to connect to FlexRIC.

> The xApp subscribes for two metrics: DRB.UEThpDl and DRB.UEThpUl.

> Bachelorarbeit zur Erlangung des Bachelor-Grades Bachelor of Science im Studiengang Technische Informatik an der Fakultät für Informations-, Medien- und Elektrotechnik der Technischen Hochschule


##### Perera 等（ML-KEM IPsec on E2）（原文檔：a260120378.flow.txt；13 句）

> Using an open-source testbed built from srsRAN, Open5GS, FlexRIC and strongSwan (with liboqs), we compare three configurations: no IPsec, classical Elliptic Curve Diffie–Hellman (ECDH)-based IPsec, and ML-KEM-based IPsec.

> The testbed was deployed on a high-performance server with dual Intel Xeon Gold 6248 CPUs 2.50 GHz, 256 GB DDR4 ECC RAM, and VirtualBox v7.1.12 to support the creation of VMs.

> VM1 has 2 vCPUs, 16GB memory, runs Ubuntu 22.04 LTS, and includes 2 network interfaces: 1) enp0s8, internal network only for interconnection; and 2) enp0s9, internal network only for management. VM2 has a similar configuration to VM1 except for 8GB memory.

> In our testbed, neither UE devices nor hardware radio units are used.

> Finally, the following instruments are used: tcpdump to capture packets at E2 endpoints, IKEv2 debug logs, system resource monitors, and automated scripts to repeat experiments across multiple runs for statistical confidence.

> it is evident that in comparison to the case of baseline latency, IPSec with AES256 introduces an additional latency of around 165 s attributable to encryption.

> No IPSec 125 125 IPSec with AES256 290 291

> In comparison to the classic KEM ECDH Curve 25519 as the baseline, IPSec with ML-KEM-768 and ML-KEM-1024 introduces an additional delay of 3 ms and 4.7 ms respectively for the IKE initiation process.

> In both cases, with and without IPSec, we got the same results as shown in Fig. 14 below. This means IPSec setup has no impact on xApp performance.

> The xApp xapp_oran_moni connects to the Near RT-RIC and uses E2SM_KPM service modules to subscribe for measurement data.

> Results from repeated, automated runs show that ML-KEM integration adds a small overhead to tunnel establishment, which is approximately 3~5 ms in comparison to classical IPsec, while xApp operation and RIC control loops remain stable in our experiments.

> Here, we run 100 iterations of the following command with and without IPSec:

> First, E2 signalling workload: xApps on the Near-RT RIC generate periodic control messages and subscriptions to exercise E2 procedures at realistic rates to observe if tunnel establishment disrupts control loops.


##### Gonçalves 等（WPerformance 2026，葡文）（原文檔：wperf43175.flow.txt；9 句）

> 25º Workshop em Desempenho de Sistemas Computacionais e de Comunicação (WPerformance 2026)

> executado em uma máquina virtual com Ubuntu Desktop 20.04.6, 4 vCPUs e 8 GB de RAM

> Os componentes do Near-RT RIC e dos xApps foram executados em contêineres Docker, permitindo a repetição controlada dos experimentos e a coleta sistemática das métricas.

> Esse parâmetro representa apenas carga computacional artificial controlada, não correspondendo diretamente a métricas reais da RAN.

> 0,316 0,825 0,364 0,886 0,386 0,927

> 0,905 1,753 1,160 2,330 1,346 1,709

> Ainda assim, mesmo nos cenários mais exigentes (800 work units), os tempos médios e os percentis elevados permaneceram abaixo de 1 segundo, indicando que tanto DQN quanto PPO são viáveis para execução no Near-RT RIC sob o ponto de vista temporal.

> as ações geradas por meio de xApp não são aplicadas à dinâmica interna do simulador para alterar os KPIs da rede.

> o xApp foi executado por aproximadamente 60 segundos


##### Raffeck 等（CNSM 2024）（原文檔：cnsm24.flow.txt；6 句）

> This paper investigates the configuration space of 5G NR using open-source 5G standalone deployments based on OpenAirInterface (OAI) and srsRAN (SRS).

> We conduct a detailed study on the impact of Next Generation NodeB (gNB) configurations on uplink and downlink throughput and latency

> Figure 3 illustrates our testbed configuration, featuring three hosts: one each for the UE and gNB, the UPF, and an application server.

> In an isolated environment with a single UE attached to a gNB, as in the measurements for this work

> SRS increases its downlink throughput to between 80 Mbps - 140 Mbps and OAI to 75 Mbps - 125 Mbps, depending on the TDD pattern

> Measurements were consistently performed on the n79 frequency band, operating at 20 and 40 MHz bandwidth.


##### Lima 等（CPQD，葡文）（原文檔：wpeif24655.flow.txt；6 句）

> implementamos o RIC ONF em um computador com processador Intel Broadwell de seis núcleos, memória RAM de 32 GB e disco rı́gido de 100 GB.

> Foram utilizados no nosso experimento uma máquina com 16 GB de memória RAM, processador Intel Core i7 e 256 GB de disco

> O FlexRIC é um controlador de SDN caracterizado pela flexibilidade e pela baixa utilização de recursos de memória e computação.

> A implementação da ONF é feita em um cluster Kubernetes, o que permite alta escalabilidade e a orquestração entre os pods da rede.

> A solução da OAI não é baseada em clusters de pods, e, consequentemente, não é projetada para escalabilidade.

> Um slice é configurado com maior largura de banda e alcança uma taxa de aproximadamente 6 Mbits/s. Em outro slice, diminui-se a largura de banda, reduzindo o tráfego por um fator de aproximadamente 5 para uma taxa próxima a 1, 2 Mbits/s.


##### ONF SD-RAN 概覽投影片（原文檔：onfsdran.flow.txt；6 句）

> Initial Performance Results with the Highly Available µONOS nRT RIC Handover xApp running on 2 µONOS nRT RIC instances with distributed stores providing scaling and HA

> K8 with Flannel CNI on 2 servers CPU: X5650 @ 2.67GHz (Westmere), Physical cores: 24 cores (* 2 thread), Memory: 48G

> Network experiencing 200-300 handovers/sec

> 10,000 25,000 100,000 Average 0.8 ms 1.3 ms 1.5 ms

> Multi Cluster Performance Number of UEs 10,000 100,000 Average 1.2 ms 2.3 ms

> Embargo Until: Tuesday Aug 25th, 8am EST


##### Castillo Lema（SD-RAN-in-a-Box 部落格）（原文檔：riab.flow.txt；5 句）

> In order to run RiaB, we should prepare at least a single machine (any baremetal server or on premises/cloud VM) with the following minimum requirements: CPU: Intel CPU and Haswell microarchitecture or beyond; at least 4 cores OS: Ubuntu 18.04 RAM: At least 16GB

> For this testing it was used a Ubuntu 18.04 t2.xlarge (4 vCPUs / 16 GB) instance on AWS.

> 17:16:22 up 56 min, 2 users, load average: 4.27, 5.60, 5.49

> Mem: 15G 3.0G 228M 836M 12G 11G

> RiaB deploys the complete SD-RAN infrastructure over Kubernetes: the EPC (OMEC) an emulated RAN (CU/DU/UE) the ONOS RAN Intelligent Controller (ONOS RIC)


##### Júnior 等（WPEIF 2026）（原文檔：wpeif42487.flow.txt；4 句）

> this work proposes to evaluate the performance of a private 5G network using an Open5GS core, with one gNodeB installed on-premises in a building in close proximity to the core, and another gNodeB deployed remotely in other building at the university.

> equipped with an Intel Xeon Silver 4310 processor (2.10 GHz), 64GB of RAM, and 2TB of storage, operating with the CentOS 7 operating system.

> The Open5GS VM was created with Ubuntu 24.04, 4GB of RAM, and 40GB of storage

> increase latency by approximately 79.89% and reduce throughput by approximately 44.60% in downlink and 44.60% in uplink


##### OSC it/dep 安裝指南（原文檔：oscitdep.flow.txt；4 句）

> then enter the following in the pop-up: Name it for example myric, of “Linux” type, and at least 6G RAM and 20G disk;

> make sure to give the VM at least 2 vCPUs.

> To run the RIC-AUX cluster in a dev testing setting, the minimum requirement for resources is a VM with 4 vCPUs, 16G RAM and at least 40G of disk space.

> Within the RIC cluster, Kubernetes resources are deployed using three name spaces: ricinfra, ricplt, and ricxapp by default.


##### OSC ric-plt/ric-dep 安裝指南（原文檔：oscricdep.flow.txt；2 句）

> The steps below assume a clean installation of Ubuntu 20.04 (no k8s, no docker, no helm)

> Undeploying RIC platform components [appmgr rtmgr dbaas1 e2mgr e2term a1mediator submgr vespamgr rsm jaegeradapter infrastructure]



## 附錄 4　規範與廠商

研讀日：2026-11-19。英文引文一律逐字，放在半形雙引號內；每句都登錄在同目錄 quotes.json，並對同目錄原文文字檔做過程式比對（結果見文末）。

讀法說明：

- O-RAN 規範的 PDF 以 pdftotext -layout 轉出後，每行行首帶有文件自己的行號。另存一份去掉行首行號的 `*_clean.txt` 供比對，原始轉檔 `oran_*.txt` 也保留。
- CLOUD-REF v02.00 與 CADS v08.01 內文的三層以下標題沒有印條號，下表的條號是依目錄順序推定（CLOUD-REF 內文自己引用過「Section 4.1.3」「Section 5.2.4」，與推定一致）。
- 類別標記：【規範】＝O-RAN 條文；【廠商技術】＝安裝指南、發行說明、參考設計文件；【廠商自述】＝解決方案簡介、白皮書、部落格；【開源文件】＝OAI、srsRAN、O-RAN SC 的官方文件；【營運商白皮書】。


#### 二、逐來源引文（表格放不下的原句與表圖編號）

**1. CLOUD-REF v02.00**

- §4.1.1 Table 4-1（Hardware Accelerator 列）："Acceleration for functions such as LDPC encoding and decoding, and end-to-end high PHY"
- §4.1.2 Table 4-2："Linux kernel with real-time preemption patches for O-DU workloads (i.e., SMP PREEMPT RT). Real-time kernel patch for O-CU is optional."
- §4.1.4 Table 4-4（Configuration Management）："Virtual-to-physical CPU core and NUMA node pinning"
- 第 3 章 Table 3-7（BBU pooling requirements，營運商需求）："Minimum number of TRPs that an O-DU pool supports 32 (AT&T and Orange, others FFS)"；"Carrier capacity (MHz) per O-DU pool Up to 56,000 MHz (AT&T, others FFS)"；"Active UEs (95th percentile) supported per macro sub-6 GHz TRP 256 (AT&T, others FFS)"
- §2.1："One vO-CU and one vO-DU together form a virtual BBU (vBBU), which connects to N O-RUs (typically up to 64, see [1])."
- 第 5 章導言（最重要的限制句）："These platform configurations are informative examples only, not normative, and focus on sub-6GHz scenarios. Support for mmWave and quantification of capacities of these example designs (such as the number of cells, data rates, and so forth) have not been systemized or validated and will be further studied in the next release of this document."
- §5.1.2 Table 5-2（FPGA 邊緣伺服器範例）："2nd-generation Intel Xeon Gold (e.g., 6210U) or Xeon D-2187NT (16-core) or Xeon D-2177NT"；"hyperthreading enabled for O-CU, disabled for O-DU"；加速卡 "FEC Profile 15Gbps Uplink, 5Gbps Downlink, Up to 8 VFs."
- §5.1.2 Table 5-3（GPU 邊緣伺服器範例，加速列）："NVIDIA® T4, PCIe x16/x8 Gen3, HHHL (for smaller capacity, low band deployments)."　這裡的 GPU 是 O-DU high-PHY inline 加速，不是 AI。
- §5.1.5："There is currently no hardware acceleration options required for the Near-RT RIC at this stage of definition but this may evolve in future."；"Note that hardware acceleration for O-RAN network functions is desired but a software-only implementation is also possible."
- §5.2.3："Based on the hardware acceleration choice, the Linux kernel can be “standard” for inline GPU-based acceleration or “real-time” for look-aside FPGA-based acceleration."；Table 5-8（CPU Manager 列）："It is required to pin real-time threads to specific CPU cores in order to improve performance and meet real-time latency."（原文印作 real- time）
- §5.2.4 Table 5-9（RT Linux 範例參數）："isolcpus=1-N irqaffinity=0 tsc=perfect"；"default_hugepagesz=1G hugepagesz=1G"（同表列 hugepages=21，主機命令列範例為 hugepages=35）

**2. CADS v08.01**

- §5.1.2："because mmWave carriers can support much higher channel width (e.g., 400 MHz vs. 20 MHz), mmWave deployments can require a great deal more O-DU and O-CU processing power."
- §5.1.3："The total resources of this shared pool can be smaller than resources of distributed locations, because the peak of the sum of the traffic will be markedly lower than the sum of the individual cell site traffic peaks."
- §5.1.3（Figure 14 的假設）："A legacy BBU processes X MHz (for carriers) and consumes Y watts. For example, a specific BBU might process 1600 MHz and consume 160 watts."；"individual traffic flows (which can last from a few hundreds of msecs to several seconds) will be routed to the least used tile"
- §5.1.3 註腳 1："In this figure, each O-DU block can be thought of as a unit of server resources that includes a hardware accelerator, a GPP, memory and any other associated hardware."
- §5.1.3 註腳 2："With the Option 7.2x split, acceleration of Forward Error Correction (FEC) functionality is required (FEC is optional for e.g. low band.)"
- §5.3："There are many different types of hardware accelerators, such as FPGA, ASIC, DSP, GPU, and many different types of acceleration functions, such as Low-Density Parity-Check (LDPC), Forward Error Correction (FEC), end-to-end high-PHY for O-DU, security algorithms for O-CU, and Artificial Intelligence for RIC."；"The combination of hardware accelerator and acceleration function, and indeed the option to use hardware acceleration, is the vendor’s choice"
- §5.4.3.1.1："Support may be required to support Pre-emptive Scheduling (real time Linux uses the preempt_rt patch)."
- §5.4.3.4："vO-DU, vO-CU and even near-RT RIC can require performance determinism."
- §5.4.3.5："it is critical to be able to ensure that all the containers/VMs are associated with core(s) which are connected to the same NUMA region."
- §5.4.3.6："dynamically, especially for the O-CU, the service needs to be scaled in/out according to service requirements such as subscriber quantity."；"From the cloud platform perspective, it could monitor the CPU load; if the load reaches a level such as 80%, it needs to scale out. If the CPU load drops 40%, it could then scale in."
- §5.4.3.7："For vO-DU, vO-CU and near-RT RIC applications, hardware accelerators such as SmartNICs, FPGAs and GPUs may be required to meet performance objectives that can’t be met by using software only implementations."
- §5.4.3.9（VM-only）："In a virtualization environment, performance-sensitive applications such as vO-DU, vO-CU, and near-RT RIC will need the platform to provide a mechanism to secure the CPU resource."
- §5.4.4："The cloud platform needs to support a large-scale storage solution with redundancy, medium and small-scale storage solutions for two or more servers, and a very small-scale solution for a single server."

**3. AAL-GAnP v13.00**

- §6.1："Each AAL-LPU shares the resources of the associated HW Accelerator with other AAL-LPU(s) mapped to the same HW Accelerator. AAL-LPU can also represent a hard partition of the HW Accelerator where resources are dedicated to the partition."
- §5.1.8（inline 與 look-aside 的差別）："the entire end-to-end High-PHY pipeline is offloaded to the accelerator for inline acceleration."

**4. WG7 OMC-HRD v06**

- §2.2.3.2："Hardware accelerators can be used in O-DU7-2 to offload computationally intensive functions and to optimize the performance under varying traffic and loading conditions."
- §2.2.3.2.5（inline ASIC 方案）："ENIAC unloads L1 from the host, allowing it to focus on L2."

**6. NVIDIA Multicell Capacity（26-1 與 25-1）**

- 測試前提："Supports 500us L2 processing budget and 7 beam peak and average patterns as defined below using 100MHz:"
- 核數表標題："CPU core usage for multicell benchmark (core isolation needed on all cores):"
- 26-1 核數表列（4T4R 與 64T64R 兩欄）："L1 CPU core count* | 10 | 16"
- 25-1 同一列："L1 CPU core count* | 10 | 13"；25-1 的 64T64R 容量："On Grace Hopper: BFP9: 1 64T64R Peak cell / 3 64T64R average cell"
- 表下註："Above core count does not include allocation for PTP applications (phc2sys+ptp4l)"
- Note 1："Stated performance achievement and CPU core count usage is for L1 workload only (additional non-L1 workloads in E2E setting may have an impact on the achieved performance and/or CPU core count usage)"
- Note 2："Performance achievement is measured by running L1 in steady-state traffic mode (e.g. impact of workloads such as cell reconfiguration on other cells is not captured)"
- Supported Systems 26-1 的 Highlights："Grace Hopper MGX system supports 20 4T4R Peak cells / 20 4T4R average BFP9 cells"；"Supports Massive MIMO: 64T64R (16DL | 8UL) @ 100MHz w/ SRS-based Beamforming"

由上可算（這是本筆記的換算，不是原文）：4T4R 為 10 核÷20 cell＝每 cell 0.5 個 L1 CPU 核；64T64R 為 16 核÷6 cell≈每 cell 2.7 個 L1 CPU 核；兩者都另佔整顆 GPU。

**8. NVIDIA Technical Blog（2024-04-22）**

- "Workload consolidation on the MGX GH200 platform hosts DU L1/L2 on the GPU, CU and RIC xApps on Grace CPU cores, and UPF on the BlueField-3 DPU, reducing server count and total cost of ownership."

**9. OAI Aerial_FAPI_Split_Tutorial.md**（表格列，原文為 Markdown 表）

- "| Grace Hopper MGX | ARS-111GL-NHR | 72 | 4-64 |"
- "| `workers_ul` | 4, 5 |"
- "| `workers_dl` | 6, 7, 8 |"
- "| OAI `nr-softmodem` | 13,14,15,16 |"

**10. OAI ORAN_FHI7.2_Tutorial.md**

- "We are taking an example of a 32 core Intel(R) Xeon(R) Gold 6433N"

**12. O-RAN SC O-DU High**（表格列）

- "CPU | 4 | RAM | 8G | Disk | 500G"

**13. O-RAN SC O-DU Low（Assumptions, Dependencies, and Constraints）**

- "FPGA/ASIC card for FEC acceleration that is compliant with the BBDev framework and interface. Only needed to run high throughput cases with the HW FEC card assistance."

**14. OKD 4.15 Telco RAN DU**

- overview："DU worker nodes must have 3rd Generation Xeon (Ice Lake) 2.20 GHz or better CPUs with firmware tuned for maximum performance."；"Has a maximum of 15 pods and 30 containers for the vRAN application including its management and control functions"
- components（CPU partitioning）："Select reserved and isolated cores and ensure that you allocate at least 4 hyperthreads (equivalent to 2 cores) on Intel 3rd Generation Xeon (Ice Lake) 2.20 GHz CPUs or better with firmware tuned for maximum performance."；"You should use the RT kernel to meet performance requirements."；"The SRIOV-FEC Operator uses CPU cores from the isolated CPU set."；"A sufficient number of cores must be allocated to the reserved set to account for operating system, management pods, and expected spikes in CPU use that occur when the workload starts, the node reboots, or other system events happen."
- vDU 設定頁（PerformanceProfile）："The reserved and isolated CPU pools must not overlap and together must span all available cores."

**15. Intel-Dell VRC（Wind River Studio）**

- Table 7 表頭："System 6 Cells Massive 18 Cells Narrowband"；"Test Case 6389 Test Case 18220"
- Table 3："RT_Kernel 5.10.0-6-rt-amd64"

**16. Intel Xeon 6 SoC brief**

- "These processors boast architectural enhancements and more than twice the core count of Intel’s previous generation vRAN solution."

**17. Samsung vRAN Vol.2**

- "it is also possible to dynamically program 3 cells of 800/200/200 UEs and 10Gbps, or 3 cells of 400/400/400 UEs and 10Gbps in the same vDU, depending the influx of traffic demand on each cell."
- "The initial vDU supports 4T4R antenna array in the FDD narrow-band."

**18. SKT & DOCOMO 2024**

- "Typically, a single CPU chipset is installed in a COTS server"
- "the requisite cell capacity can vary based on each MNO’s requirements and operational policies, such as per-cell traffic load, number of MIMO layers per cell, CPU specifications, and software implementation by vendors."

**19. SKT & DOCOMO 2026**

- §3.2.1："In conventional RAN deployments, MNOs tend to over-dimension the computing capacity of CU and DU."；"where the average PRB utilization is just 15%"
- Table 1 的另一組結果（未列入引文，表格值）：LTE DU hub 只池化 L1 時伺服器數為基準的 64%、L1＋L2 為 36%。

**20. srsRAN Performance Tuning**

- "This tutorial does not cover machine-specific configuration steps (e.g., BIOS settings) or the installation and fine-tuning of real-time Linux kernels."

#### 三、這一塊可引用的數字範圍

以下每個數字都只在所附條件下成立。

| 項目 | 數字 | 條件 | 類別 |
|---|---|---|---|
| 跑 O-DU／O-CU 的邊緣伺服器下限 | 16 核 2.2 GHz、128 GB | 整台伺服器；CLOUD-REF v02.00 Table 4-1 | 規範（規範性） |
| O-DU 白盒處理器 | 16 核 32 緒 2.20 GHz、最大 512 GB | WG7 OMC v06 Table 2.2.3-1、IPC v04.00 Table 2-1；設計範例 | 規範（範例） |
| GPU 邊緣伺服器範例 | 12 核以上、64 GB 以上＋T4 或 V100 | CLOUD-REF Table 5-3；資訊性、容量未驗證 | 規範（資訊性） |
| 即時性門檻 | 中斷延遲最大 20 µs（cyclictest） | CLOUD-REF Table 4-2 | 規範（規範性） |
| 即時性門檻（廠商） | 喚醒延遲低於 10 us 連續 12 小時 | Intel-Dell VRC，16 緒 cyclictest | 廠商自述 |
| GPU 基頻每 cell 的 L1 CPU 核 | 4T4R：10 核帶 20 cell；64T64R：16 核帶 6 cell | Grace Hopper、100 MHz、BFP9、穩態、只算 L1、不含 PTP；Aerial 26-1 | 廠商技術文件 |
| 同上，前一版 | 64T64R：13 核帶 1 Peak cell 或 3 average cell | Aerial 25-1 | 廠商技術文件 |
| 單 cell GPU 基頻 gNB 實際釘核 | L1 側約 8 核＋L2 以上 4 核；同機核網再 3 核 | 72 核 Grace Hopper、4T4R；OAI 教學 | 開源文件 |
| x86 內建加速的 L1 基準 | 24 個隔離邏輯 CPU 通過 6 cell massive MIMO 或 18 cell 20 MHz | 20／32 核 4th Gen Xeon with vRAN Boost、FlexRAN 23.03 timer mode；未必全用到 | 廠商自述 |
| 隔離核範圍（配置上限） | 72 核中 4–64；32 核中 4–31；40 緒中 38 | Aerial 安裝指南；OAI 7.2 教學；O-DU Low | 廠商技術／開源文件 |
| 容器平台自身開銷 | 小於 2 實體核（4 超執行緒）、小於 16 GB；穩態設計值 3 CPU | 單節點 vDU 叢集、參考應用負載；OKD 4.15 | 廠商技術文件 |
| hugepage 預留 | 24 GB（48×512M）；20 GB（OAI，gNB 預設用 8 G）；8×1G（VRC）；RT 範例 21×1G | 各自平台 | 廠商技術／開源／規範範例 |
| 開源 gNB 建議核數 | 2（模擬無線電）至 8–10（USRP N3XX 等） | OAI system_requirements；未寫頻寬 | 開源文件 |
| O-DU High 安裝下限 | CPU 4、RAM 8G、Disk 500G | O-RAN SC | 開源文件 |
| 滿載時運算佔比（模型假設） | L1 50%、L2 30%、其他 20% | PRB 100%、每 cell 600 活躍 UE；SKT＆DOCOMO 2026 的分析假設 | 營運商白皮書（假設） |
| 平均負載 | 平均 PRB 使用率 15%（舉例） | 同上 §3.2.1 | 營運商白皮書（舉例） |

#### 四、哪些是規範、哪些是廠商自述

- **規範條文（可當依據引）**：CLOUD-REF v02.00 的 Table 4-1、4-2、4-4（規範性）；CADS v08.01 §5.3、§5.4.2–5.4.4（TR，多為 should／may）；AAL-GAnP v13.00 §6.1；WG7 兩份 HRD 的處理器與加速器表（設計範例）。
- **規範內但屬資訊性範例**：CLOUD-REF 第 5 章全部（Table 5-1 至 5-9）。該章自己寫明容量沒有量化也沒有驗證。
- **廠商技術文件**：NVIDIA Aerial 的 Multicell Capacity、Supported Systems、安裝指南、ARC-OTA BOM；OKD／OpenShift 的 RAN DU 參考設計。
- **廠商自述（行銷或簡介）**：Intel-Dell VRC、Intel Xeon 6 SoC brief、Samsung vRAN Vol.2、NVIDIA 部落格。
- **開源專案文件**：OAI 三份、O-RAN SC O-DU High／Low、srsRAN。
- **營運商白皮書**：SKT＆DOCOMO 2024、2026。

#### 五、本次讀到的範圍內未見的項目

1. O-RAN 規範中「每 cell／每頻寬／每天線組態需要幾核或幾張加速卡」的規範性數字——CLOUD-REF、CADS、AAL-GAnP、WG7 兩份 HRD 讀到的章節內都未見；CLOUD-REF 第 5 章明言尚未量化。
2. near-RT RIC 的核數、記憶體需求——CLOUD-REF 只說它在區域雲且當時不需硬體加速；CADS 只說它也需要 CPU 保證與可能需要加速器。
3. O-CU 單獨的核數——WG7 只說硬體與 O-DU 相同但不需加速器；CADS 只說隨用戶數擴縮。
4. RAN 元件佔用「隨時間變化的實測曲線或序列」——規範與廠商文件都未見。最接近的是 SKT＆DOCOMO 2026 的模型假設（L1 與 PRB 使用率成正比）與其一週 5 分鐘粒度的資料描述，但白皮書沒有公開序列本身，日夜曲線圖讀不到數值。
5. GPU 基頻的 GPU 使用率或 GPU 記憶體佔用——NVIDIA 讀到的頁面只給 CPU 核數與 cell 數。
6. Intel FlexRAN 官方的「每 cell 幾核」明文——讀到的 VRC 只有隔離 CPU 數與測試案通過與否。
7. Qualcomm X100、Marvell OCTEON Fusion 每卡 cell 數的原始文件——取不到（見下節）。
8. srsRAN 官方的硬體需求或每 cell 核數頁——讀到的五個頁面內未見。
9. Ericsson Cloud RAN、Nokia anyRAN、Mavenir 的 sizing 原始文件——搜尋結果沒有出現帶數字的原始文件，本次未取得任何一份。

#### 六、未完整讀清單與試過的網址

| 來源 | 狀態 | 試過的網址與結果 |
|---|---|---|
| O-RAN 規範下載 | 取得 | specifications.o-ran.org/download?id=817（CADS v08.01）、id=55（CLOUD-REF v02.00）、id=969（AAL-GAnP v13.00）、id=1117（WG7 OMC v06）、id=900（WG7 IPC v04.00），皆 HTTP 200。編號取自上一輪留在暫存區的下載清單 |
| CLOUD-REF 較新版本 | 未讀 | 清單中 CLOUD-REF 只有 v02.00 與 CLOUD-REF-B v01.00／v01.01，沒有更新版 |
| AAL-GAnP 第 7 章等 | 未讀 | 檔已在本目錄，第 7 章（AAL Profiles，約 30 頁）等未讀 |
| Intel 4th Gen Xeon with vRAN Boost product brief | ✗ | intel.co.uk 與 intel.com 的 …/2023-02/4th-gen-xeon-scalable-vran-product-brief-final.pdf 皆 HTTP 403 |
| Intel Xeon 6 SoC brief 的 intel.com 版 | 另取得 | intel.com 版 403；改讀 cdrdv2-public.intel.com/846187/ 版（HTTP 200） |
| Wind River／Intel「supports more services with less compute」、Rakuten Symware 2.0、Intel-Dell VRC（OpenShift 版）、Intel-HPE VRC（DL110 Gen11、VMware 版）、Mavenir／Intel brief | ✗ | builders.intel.com/docs/networkbuilders/… 六個網址皆 HTTP 404；networkbuilders.intel.com 同路徑連線逾時。搜尋摘要中的「32 核帶 27 sector」「3 個 200 MHz 64T64R cell 用 20 核」因讀不到原文，沒有採用 |
| Qualcomm X100 product brief | ✗ | issues.redhat.com/secure/attachment/13068867/… 回 404；qualcomm.com 產品頁只取得需瀏覽器執行的外殼。搜尋摘要中的規格沒有採用 |
| ACG Research 的 X100 TCO 報告 | ✗ | acgcc.com/media/reports/files/ACG-TCO_for_Disaggregated_RAN-… 回 404 |
| Marvell OCTEON 10 product brief | ✗ | marvell.com/content/dam/…/marvell-octeon-10-dpu-platform-product-brief.pdf 回 403 |
| 以上 403／404 文件的網頁封存版 | 未取 | 曾打算改抓 web.archive.org 的封存副本，該批下載被本機權限管控拒絕，之後沒有再試 |
| Red Hat 官方 docs.redhat.com（4.21 的 sno-configure-for-vdu、ztp-vdu-configuration-reference） | ✗ | 皆 HTTP 403；改讀 docs.okd.io/4.15 的三個對應頁（上游文件，版本較舊） |
| NVIDIA Aerial「latest」路徑 | 另取得 | …/cuda-accelerated-ran/latest/ 下的 supported_systems、cubb_install 各頁 404；改讀 26-1、25-1 與 archive/24-2.1。Dell R750 安裝頁、cuBB 安裝總頁沒有取得 |
| NVIDIA ARC-OTA gNB 設定頁 | ✗ | current 與 archive/1.5 的 gnb_hw_setup.html 皆 404。搜尋摘要中「隔離 2–10 核給 Aerial」因讀不到原文，沒有採用 |
| NVIDIA ARC-1、ARC-Compact 規格 | 未取 | 只有搜尋結果，沒有下載原始頁 |
| srsRAN 硬體頁 | ✗ | docs.srsran.com/…/knowledge_base/source/hardware/source/index.html 回 404 |
| QCT Developer Kit product brief、Mavenir「Virtualized RAN to reduce TCO」頁 | 掃過 | 兩者都取得，關鍵字掃過，沒有每 cell 核數，未列入總表 |
| CADS Figure 14、SKT＆DOCOMO 兩份的圖、NVIDIA 部落格的圖 | 圖讀不到 | 只讀到圖說與內文 |

#### 七、引文比對結果

程式：同目錄 `tools/verify.py`（空白正規化、行尾連字號接合、Unicode NFKC、彎引號與各式連字號統一；字詞逐字比對）。quotes.json 共 142 句，通過 142 句。另檢查本檔內每一句半形雙引號引文都在 quotes.json 內。


- 【12-10 12:07 補讀 Tarver 等 OJCAS 2021】NSF PAR 接受稿（https://par.nsf.gov/servlets/purl/10314237，影像版 PDF，逐頁目視）。Table 4：This work Titan RTX 低延遲組態 87 µs／290 Mbps、高吞吐組態 700 µs／3964 Mbps；[25]（OAI 自報）Intel i7-6700K 177.7 µs／30 Mbps；[8] Xeon Gold 6154 單核 31.08 µs／271.80 Mbps、18 核 5000 Mbps；[28] 2080Ti 1380 Mbps。比較用碼 BG1 (25344, 8448)、5 次迭代。§V-B："our GPU-based decoder had a latency of 87 µs, a 51% reduction in latency"（對 OAI ldpctest C 解碼 178 µs）。✓ 讀到 Table 4、§V-B。注意：近 4 Gbps 與延遲減半是兩種不同組態；CPU 30 Mbps 是單核 i7 的 OAI 數字，18 核 Xeon 可達 5 Gbps。
