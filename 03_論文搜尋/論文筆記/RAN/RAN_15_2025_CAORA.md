# CAORA（2025 arXiv／IEEE OJ-COMS）

## 0. 基本資料
- 完整標題：Proactive AI-and-RAN Workload Orchestration in O-RAN Architectures for 6G Networks
- 作者／單位：Syed Danial Ali Shah（University of Leeds／Adelaide University）、Maryam Hafeez、Abdelaziz Salama、Syed Ali Raza Zaidi（University of Leeds）
- 發表：arXiv 2507.09124，2025-07-12；https://arxiv.org/abs/2507.09124 。期刊版資訊原文 PDF 未載；據後續論文 C2AIR（arXiv 2611.08739）的參考文獻 [4]，刊於 IEEE Open J. Commun. Soc., vol. 6, pp. 7939–7954, 2025（未親自核對期刊頁面）。
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（13 頁含作者簡介）；讀取來源 https://arxiv.org/pdf/2507.09124 （HTML 版 404；PDF 轉文字，圖 3–12 的曲線讀不到，長條圖數值由圖內標籤與內文對照）
- 備註：指派清單第 9 項「CAORA」經搜尋確認就是本篇的系統名；其前身為同作者 arXiv 2503.07420（INFOCOM Workshops 2025），另寫一檔 `RAN__2025-03__Shah-AI-and-RAN-Interplay.md`。

## 1. 提出的問題
RAN 基礎設施通常為網路功能保留專用資源，離峰時利用率低，同時又難以容納成長中的 AI 負載。AI-RAN Alliance 的「AI-and-RAN」主張兩者共用加速運算（GPU、記憶體）。作者認為靜態或被動的資源配置應付不了流量突增與算力需求波動，需要能預測負載的主動式資源管理；而既有 O-RAN 的 AI 研究只各自處理 RAN 最佳化或 AI 排程。
- 引文（Sec. I）："Traditional static or reactive resource allocation mechanisms are inadequate for the coexistence of dynamic AI and RAN workloads."
- 引文（Sec. II）："the dynamic reallocation of computational resources, e.g., GPU cores, between RAN and AI workloads based on real-time network states remains largely unexplored."

## 2. 方法
- 核心想法：四層架構——外部雲（AI/ML 負載）、可程式 RAN（O-DU／O-RU／O-CU）、Near-RT RIC（監控／流量預測／資源配置 xApp）、端到端編排器。監控 xApp 經 Y1 介面把 RAN KPI 送給編排器；編排器用 SpikeAwareLSTM 預測 RAN 需求並偵測突增，把預測併入 SAC 代理的狀態，由 SAC 輸出 RAN 與 AI 兩群的資源配置調整量。
- 決策變數：r_RAN(t)、r_AI(t)（兩個服務群各拿多少資源，單位是 MIG 實例的比例）；動作為 Δr_RAN、Δr_AI（內文另一處寫動作含 ν_RAN、ν_AI）。沒有逐作業排程、准入或延後。
- 決策訊號：當前需求 d_RAN(t)、d_AI(t)；LSTM 的 H 步預測；上一步配置；LSTM 內部的突增機率（用於調整對預測的依賴）。
- GPU 共用的底層手段：NVIDIA MIG；模擬中採 A100-SXM4-40GB 的 1g.5gb profile（每張 7 個實例），R_max＝21 個 MIG（即 3 張）。原文未述重新切分 MIG 的延遲或流程。
- 演算法要點（Algorithm 1）：
  1. xApp 收集 KPI → d_RAN、d_AI；群優先權＝群內任務最大優先權。
  2. SpikeAwareLSTM（兩層 64→32，序列長 10，輸入為正規化 RNTI 數）輸出未來需求與突增機率；損失＝MSE＋λ_detect·BCE；突增標籤＝超過第 90 百分位。
  3. SAC（3 層 MLP、128 隱藏單元、批次 64、replay 100,000）輸出配置調整量，受速率限制 ν_max 裁切。
  4. 投影到容量內；容量上限加上「預測將釋放的資源」Σ α_δ·Δ̂_free(t+δ)；超出時按優先權比例縮放。
  5. 獎勵＝當前完成比＋μ×預期完成比 − 超額配置的超線性懲罰（κ=2.5）− η×預測競爭因子。
  6. LSTM 與 SAC 聯合訓練。

## 3. 實驗環境
- 硬體：無實機。模擬以 A100-SXM4-40GB、1g.5gb×7、共 21 個 MIG 為資源模型。
- 軟體：Python 模擬；xApp 是「Python 模組」。原文："The monitoring xApp, integrated as a Python module with the NRT-RIC"（Sec. VII-A）。未見實際 RIC／RAN 堆疊、未見 Kubernetes。
- 推論工作負載：沒有具體模型。AI 需求是一條合成的全波整流正弦曲線（評估期間兩個完整週期），正規化到 [0,1]。
- 訓練工作負載：沒有具體訓練作業。原文只在描述 AI 需求曲線時提到："designed to emulate the behavior of modern AI workloads such as large language model inference, batch processing, or scheduled retraining tasks [29]"（Sec. VII-A）；架構圖 Fig. 1 的外部 AI 負載列有 "Generative AI Model Training"、"Model Inference"。
- RAN 負載：巴塞隆納 5G 流量公開資料集的 RNTI 數，min-max 正規化後直接當作「所需資源占最大資源的比例」。三個地點：Les Corts–Camp Nou（含三場足球賽，訓練 12 天）、Poble Sec（住宅區，28 天）、El Born（觀光夜生活，7 天）；各取另一天評估。
- 負載如何隨時間變化：RAN 為真實 trace；AI 為合成週期函數。
- 對照基線：Balanced（各 50%）、RAN Priority（RAN 70%／AI 30%）。皆為靜態。原文自述無可直接比較的前作。
- 指標與主要結果（照原文／圖內標籤）：
  - Les Corts：CAORA 滿足 98.3% 的 RAN 需求、完成 82% 的 AI 負載（圖內標 81.5%）；Balanced 只完成 71% AI（圖內 70.5%）；RAN Priority 只完成 56% AI（圖內 56.1%）。
  - El Born：CAORA RAN 98.6%、AI 81.0%、合計 90.1%。
  - Poble Sec：CAORA RAN 95.9%、AI 78.5%、合計 87.5%。
  - 尖峰時 SAC 把約 80% 的 MIG 給 RAN；El Born 離峰時 AI 用到 60%；Poble Sec AI 拿到 60%–85%。
  - 適應性指標（1−平均|理想比例−實際比例|）CAORA 約 86%–91%，基線約 59%–75%（由圖 12 標籤讀出，逐地點對應未能完全確認）。
- 實測或模擬：trace 驅動模擬。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：只在兩個聚合群之間分資源；AI 負載沒有模型層級的表示，自然也沒有訓練程式可改。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低（重寫模擬）；搬到實機為高
- 需要而我們有的：CPU／單張 A40 足以訓練兩層 LSTM＋SAC；巴塞隆納資料集公開（原文 [27] GitHub：vperifan/Federated-Time-Series-Forecasting）；我們另有米蘭日曲線可替代。
- 需要而我們沒有的：MIG（A40 不支援）；Near-RT RIC／Y1 介面／RAN 堆疊（但原文其實也只是 Python 模組模擬）；程式碼未公開，獎勵係數 μ、λ、η、β、α_δ、ν_max 的數值多未列。
- 可行的替代方式與會損失什麼：
  - 重寫模擬器：環境只是兩條 [0,1] 需求曲線與一個容量上限，數十行即可；但缺超參數，數字對不上是預期中的事。
  - 搬到實機：把 r_RAN／r_AI 對應到 MPS 執行緒百分比。難點不在演算法而在「需求」的定義——原文把 RNTI 數線性當成 GPU 需求、把完成率定義為配置÷需求，這在實機上沒有對應物；必須改用實測的延遲違反率與訓練吞吐，等於重新定義問題。MIG 動態重切在實機需要排空工作負載，原文未建模，換成 MPS 則是要重啟 client。
- 粗估工作量：模擬重現 2–4 天；實機化（重新定義需求與指標）約 2 週以上，且已不是「重現」。

## 6. 對我們有用的地方
- 是 AI-RAN 編排文獻中最常被後續論文拿來當學習式基線的一篇（HAF、C2AIR 都引用），可在相關工作中定位：聚合層級、兩群分資源、模擬。
- 「預測＋突增偵測餵給配置器」的結構與我們 pred 方法同類；可對照指出我們是實機、以延遲違反與訓練完成時間為指標。
- 靜態 70/30、50/50 分割可當我們的固定份額基線命名依據。
- 差異：AI 負載是一條合成正弦波，沒有訓練與推論之分，也沒有期限。

## 7. 疑點與待確認
- (a) 共存的負載＝RAN 負載（聚合需求）＋「AI 負載」（聚合需求，文字上涵蓋 LLM 推論、批次處理、排程重訓、生成式 AI 訓練）。訓練／重訓只出現在文字與架構圖的舉例，沒有被當成獨立的排程、准入或延後對象；AI 群拿不到資源就是完成率下降。
- (b) RAN 被描述為即時、優先，但模型中沒有期限或延遲，只有「需求被滿足的比例」。xApp 在此是監控／預測／配置的控制元件，其自身的推論或訓練所耗資源不在模型內（僅 Sec. V-A 複雜度分析提到 LSTM 與 SAC 的計算量與約 4 MB replay buffer）。
- (c) 資源模型＝MIG 實例數（純量）；決策方法＝LSTM 預測＋SAC 強化學習。
- (e) 全文未見把「RAN AI 模型的線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題或未來工作的句子。未來工作（Sec. VIII-A）只列兩項：聯邦學習（"Collaborative training of LSTM and SAC models across geographically dispersed RAN nodes would reduce centralized data aggregation overhead"，這是指編排器自己的模型，未談其訓練與 RAN 推論搶 GPU）與語意通訊整合。
- Algorithm 1 步驟 8 顯示 LSTM 與 SAC 是線上邊跑邊更新（"Joint Training"），但這個線上訓練跑在哪、占多少資源，原文未述。
- 容量限制式（Eq. 7）把「預測將釋放的資源」加到實體上限上，等於允許超額配置；實機上是否成立存疑。
- 完成率的定義與 AI「任務」的粒度未明確（AI 需求是連續曲線）。
- 圖 9–11 的 Balanced／RAN Priority 各數值與地點的對應，因 PDF 轉文字後標籤順序散亂，僅確認內文明寫的數字。
