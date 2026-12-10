# 08　邊緣 GPU 上線上訓練與即時推論共存：2023–2026 論文依場景分類　2026-11-19（[8a1fe1·c39cc8]）

**問題**（使用者 11-19）：(1) 2023–2026 在做「邊緣 GPU 上線上訓練與即時推論」的論文有哪些，依應用場景分類；(2) RAN 邊緣端「線上推論＋訓練的編排」是否已有論文提出這個問題或做過。

核對標記：✓＝讀過全文；◐＝只讀摘要頁或搜尋摘要，引用前須讀原文；✗＝原文不支持。
本檔 11-19 新搜的條目多數只到摘要頁（◐）；10-31 已核對的條目沿用 07 檔的標記。作者名取自 arXiv 摘要頁。

---

## 第一部分　依場景分類

### A. 影像分析（最大的一群；重訓理由＝畫面內容漂移，目標＝推論精度）

| 年 | 論文 | 硬體／評估 | 共卡方式 | 是否介入訓練 | 核對 |
|---|---|---|---|---|---|
| 2022（基準） | Ekya, NSDI | 邊緣伺服器 | MPS，200 s 視窗、10% 份額 | 是：選重訓組態（epoch、凍結層、資料比例）、微剖析 | ✓ |
| 2023 | RECL, NSDI | 邊緣伺服器 | 動態 GPU 分配 | 是：模型庫選舊模型 | ✓ |
| 2023 | AdaInf, SIGCOMM | 邊緣伺服器 | 依 SLO 切推論／重訓 GPU 時間 | 是：重訓可暫停、依漂移影響度分配 | ◐ |
| 2024 | ORRIC, INFOCOM（arXiv 2405.16029） | 單台邊緣伺服器（預算抽象） | 每時槽運算預算切分 | 是：離散組態 | ✓ |
| 2024 | OINC, IWQoS | 多台邊緣伺服器（似模擬） | 保留份額給推論、剩餘給重訓 | 否 | ◐ |
| 2024 | Corun, Sensors | 邊緣單卡 | MPS，離線剖析定並行數 | 否 | ✓ |
| 2025 | Zeng 等, INFOCOM | 5 台邊緣伺服器各 2×A100 | MPS 切給流程圖中的任務 | 是：選重訓組態 | ✓ |
| 2025 | CIS, SoCC | 邊緣伺服器 | 暫時把 GPU 從重訓挪給推論 | 是：用中途 checkpoint、重排樣本 | ◐ |
| 2025 | Legilimens（arXiv 2504.21136；Ramanujam, Dai, Jamieson 等） | 行動端 SoC GPU（無人機、行車記錄器） | 重訓與推論分時 | 是：挑高效用樣本、只更新部分模型 | ◐ |
| 2025 | Fulcrum（arXiv 2509.20205） | Jetson 類邊緣加速器（無 MPS／MIG） | 並行訓練與推論的最佳化 | 待讀 | ◐ 僅搜尋摘要 |
| 2025 | ECCO（arXiv 2512.11727；He, Kossmann, Seshan 等） | 多攝影機 | 攝影機群之間分 GPU（推論共卡未述） | 是：分群共用模型、調取樣率 | ◐ |
| 2025/26 | Octopus, Computer Networks vol. 275 | 邊緣伺服器多路影像 | 機制未見於摘要 | 待讀 | ◐ |
| 2026 | DIALER（arXiv 2610.06358） | 邊緣影像，MPS | **不重訓**路線；指出 MPS 不隔離共置串流 | — | ◐ 僅搜尋摘要 |
| 2026 | AdaSprite（arXiv 2608.16188） | 車聯網 V2I，大規模資料漂移下的線上共同調適 | 待讀 | 待讀 | ◐ 僅標題 |

### B. 語言模型（LLM）服務＋持續微調

| 年 | 論文 | 硬體／評估 | 共卡方式 | 是否介入訓練 | 核對 |
|---|---|---|---|---|---|
| 2025 | MACE（arXiv 2510.03283；Li, Fu, Dong 等） | **邊緣**，NVIDIA AGX Orin | 推論（prefill／decode）與微調同卡，逐 iteration 混排 | 是：逐 iteration 配 GPU、調重訓頻率 | ◐ |
| 2025 | LeMix, RTSS 2025（arXiv 2507.21276） | 多 GPU 叢集（非邊緣） | 訓練與推論同節點，離線剖析＋執行預測 | 是 | ◐ |
| 2025 | HyGen（arXiv 2501.14808） | 資料中心 | 線上請求先排、離線請求填空（離線是請求不是訓練） | — | ◐ |

### C. 通用／資料中心（非邊緣，只當機制對照）

| 年 | 論文 | 重點 | 核對 |
|---|---|---|---|
| 2023 | MuxFlow（arXiv 2303.13803） | 線上推論＋離線訓練，MPS，兩級保護，2 萬張卡 | ◐ |
| 2024 | GPUColo（IEEE；NSF PAR 10560010） | 外層調 MPS 份額、內層讓訓練休眠，回饋控制 | ✓ |
| 2024 | MIGRator（arXiv 2407.13126；Wang, Li, Li 等） | 持續學習的重訓與推論共卡，**MIG 動態重配**（整數規劃），比 Ekya 好 17% | ◐ |
| 2025 | SIRIUS, USENIX ATC | 推論用全卡、訓練用剩餘，毫秒級縮訓練記憶體，改 PyTorch | ✓ |
| 2025–26 | LithOS（SOSP 2025）、DetShare（arXiv 2603.15042） | GPU 作業系統層、SM 切分 | ◐ |
| 2026 | Mosaic（arXiv 2610.07504；Strati, Graham, Stephan 等） | 延遲敏感＋盡力而為負載共卡，**kernel 層級干擾預測**做線上准入；預測誤差降 10 倍 | ◐ ⚠ 與本文 F1 相近，須讀全文 |

### D. 電信／RAN（詳見第二部分）

| 年 | 論文 | 共存的是什麼 | 核對 |
|---|---|---|---|
| 2024 | YinYangRAN（Lo Schiavo 等，預印本） | GPU 上的 5G DU vs 機器學習負載 | ◐ |
| 2025 | Basaran 等, ICC 2025 | 同一張 A100 上 L1/L2 與 AI 訓練 | ✓（02 檔） |
| 2025 | Shah 等（arXiv 2507.09124） | RAN 需求 vs AI 負載，MIG＋強化學習 | ◐ |
| 2026 | Bensalem 等（arXiv 2601.17534） | O-RAN 邊緣的模型版本更新與推論放置（CPU） | ◐（讀過 HTML） |
| 2026 | Li, Wu, Simeonidou（arXiv 2605.07547） | AI 服務與 RAN 功能的 GPU／CPU 分配 | ◐（讀過 HTML） |
| 2026 | Shi 等（arXiv 2607.02523） | 單張邊緣 GPU 微調電信故障排除 LLM | ◐ |
| 2026 | Weaver（arXiv 2609.35276） | RAN 實體層 vs 基礎模型訓練 | ◐（讀過前段） |
| 2026 | Beaver（arXiv 2610.02522；Yao, Qi, Zheng 等） | vRAN vs 機器學習負載 | ◐ |
| 2026 | Eunoia（arXiv 2610.15404；Wu, Milenković, Xing 等） | Aerial 實體層 vs LLM 推論 | ◐（讀過 HTML） |
| 2026 | Altarazi, Abdel-Rahman（arXiv 2611.08739） | RAN 處理 vs AI 推論模型放置，MIG | ◐（讀過 HTML） |

### 分類後看到的事
1. 影像分析占大多數，且多數方法**介入訓練**（選組態、換模型、挑樣本）。不介入訓練的只有 Corun、OINC。
2. 2025 起出現第二個場景：LLM 服務加持續微調（MACE 在邊緣、LeMix 在叢集）。
3. 更小的邊緣裝置（Jetson、SoC）是另一條線：沒有 MPS／MIG，只能分時（Legilimens、Fulcrum）。
4. 2026 的 Mosaic 用 kernel 層級的干擾預測做准入，雖在資料中心且未指名訓練，但**論點與本文 F1 相近**，是目前最需要補讀的一篇。

---

## 第二部分　RAN 邊緣端「線上推論＋訓練的編排」：有人提出或做過嗎

### 2a. RAN 文獻目前處理的是三種不同的共存，都不是本文這一種

| 共存類型 | 代表 | 訓練的角色 | RAN 推論的角色 |
|---|---|---|---|
| ① RAN 實體層運算 vs AI 負載（主流） | YinYangRAN、Weaver、Beaver、Eunoia、Shah 2507.09124、Altarazi 2611.08739、Li 2605.07547 | Weaver：訓練是填空的盡力而為負載（基礎模型，與 RAN 無關）；其餘是 LLM 推論或泛稱 AI 負載 | 不是受保護對象；受保護的是實體層的 slot 期限 |
| ② RAN AI 模型的生命週期管理 | Bensalem 2601.17534；Čop 等 2407.11905（非 RAN 專屬） | Bensalem：訓練在外部，只決定新版本何時上線；Čop：樹莓派上訓練與推論都跑，CPU | Bensalem：dApp／xApp／rApp 推論有延遲限制，但資源是 CPU、模擬 |
| ③ RAN 測試床展示訓練與運算同卡 | Basaran ICC 2025；Shi 2607.02523 | Basaran：L1/L2 與訓練同卡，報訓練時間 −32%；Shi：單卡微調，無排程 | 未把推論延遲當受保護指標 |

本文的類型——**RAN 用的 AI 模型（波束、QoE 等）的推論是常駐且有期限，同一批模型的再訓練作業陸續到達，兩者在邊緣 GPU 上的編排**——上表三類都沒有覆蓋。

### 2b. 有人「提出」這個問題嗎
- **有提出共存的事實，沒有當成排程問題處理。**
  - Kundu 等 AI-RAN 2025 [7]：線上訓練與推論都要即時發生在邊緣節點，GPU 由 RAN 與多個 AI 負載共用。✓（02 檔）
  - Basaran ICC 2025 [8]：同卡 co-location of training and inference workloads。✓（02 檔）
  - NVIDIA／VMware 的 near-RT RIC 文章：RIC 功能含模型推論與線上重訓。◐（廠商文章，非研究）
  - Eunoia：把「AI-for-RAN 需與 RAN 處理同優先權配資源」列為未來範圍。◐
  - Čop 等結論：未來要用 GPU 邊緣裝置加速訓練與推論。◐
- 11-19 請代理逐篇檢查上列七篇 RAN 論文，**沒有任何一篇有明文把「RAN AI 模型的線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題**。

### 2c. 有人「做過」嗎
- 11-19 的搜尋（五組查詢，含 near-RT RIC、xApp 重訓、O-Cloud 排程）**沒有找到**以 RAN AI 模型推論為受保護對象、以再訓練作業為被編排對象、在 GPU 上實測的論文。
- 一份 2026 年的 xApp 設計論文把快推論放 xApp、把訓練放到較慢的 rApp／數位分身層——也就是**用架構分層避開**共卡，而不是解決共卡。◐（僅搜尋摘要，arXiv 編號待確認）
- 最接近的是 Weaver（RAN 邊緣真的跑訓練），但它保護的是實體層、訓練的是與 RAN 無關的基礎模型，且明言不做預測。

### 2d. 結論與寫法
- 可以寫：「RAN 邊緣的 GPU 共用研究集中在實體層運算與外來 AI 負載之間；RAN 自身 AI 模型的推論與再訓練在同一張邊緣 GPU 上的編排，尚未充分處理。」
- 不能寫「沒有人做」：搜尋不是窮盡的，多數條目只到摘要；且「用分層避開」本身是一種既有答案，論文要回應為何邊緣站仍會共卡（引 [7][8]）。
- 審稿風險：類型①的方法（Eunoia、Beaver）若把「AI 負載」換成訓練作業、把「RAN」換成 RAN 推論，是否就解決了？本文需說明差別：它們的被保護方是 slot 級的實體層、手段是改 runtime 的 SM 切分；本文是作業級准入、不改 runtime。

### 待補
- 讀全文：Mosaic（最優先）、Beaver、YinYangRAN、AdaInf、CIS、MACE、Fulcrum。
- 確認 2c 那篇 xApp 設計論文的出處。
- 搜尋未涵蓋：IEEE Xplore／ACM DL 內未上 arXiv 的會議論文（ICC、Globecom、WCNC 2026）。

### 來源（11-19 新增）
- MACE https://arxiv.org/abs/2510.03283 ；Legilimens https://arxiv.org/abs/2504.21136 ；LeMix https://arxiv.org/abs/2507.21276 ；Fulcrum https://arxiv.org/html/2509.20205v1
- MIGRator https://arxiv.org/abs/2407.13126 ；Mosaic https://arxiv.org/abs/2610.07504 ；DIALER https://arxiv.org/html/2610.06358v2 ；AdaSprite https://arxiv.org/pdf/2608.16188
- Beaver https://arxiv.org/abs/2610.02522 ；Eunoia https://arxiv.org/abs/2610.15404 ；Weaver https://arxiv.org/abs/2609.35276
- Shah 等 https://arxiv.org/abs/2507.09124 ；Altarazi 等 https://arxiv.org/abs/2611.08739 ；Li 等 https://arxiv.org/abs/2605.07547
- Bensalem 等 https://arxiv.org/abs/2601.17534 ；Čop 等 https://arxiv.org/abs/2407.11905 ；Shi 等 https://arxiv.org/abs/2607.02523
- NVIDIA near-RT RIC https://developer.nvidia.com/blog/enabling-gpu-acceleration-in-near-realtime-ran-intelligent-controllers/
- 10-31 以前的條目來源見 06、07 檔。
