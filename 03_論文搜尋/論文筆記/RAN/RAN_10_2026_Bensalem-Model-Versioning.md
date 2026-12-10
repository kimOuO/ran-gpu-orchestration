# Bensalem-Model-Versioning（2026 arXiv）

## 0. 基本資料
- 完整標題：Efficient Self-Learning and Model Versioning for AI-native O-RAN Edge
- 作者／單位：Mounir Bensalem、Fin Gentzen、Admela Jukan（TU Braunschweig）；Tuck-Wai Choong、Yu-Chiao Jhuang、Jenq-Shiou Leu（國立臺灣科技大學）
- 發表：arXiv 2601.17534v1，2026-01-24（cs.NI）；https://arxiv.org/abs/2601.17534 。未見會議資訊。
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2601.17534 （PDF 轉文字；Table I 欄位錯位、Fig. 4–5 箱形圖數值只能讀內文敘述）

## 1. 提出的問題
6G 的 AI-native RAN 需要訓練、部署並持續更新大量 ML 模型（驅動 rApp／xApp／dApp）。無線環境幾分鐘內就會變，RAN 最佳化模型需要頻繁以新資料重訓；每次重訓產生一個新版本，其好處（精度）要與風險（不穩定、安全漏洞、資源尖峰）權衡。O-RAN 規格刻意不規定模型生命週期管理，營運商目前靠人工或經驗法則決定更新，無法擴展到數百個應用。
- 引文（Sec. I）："In radio environments, traffic patterns and user behaviors can change in minutes. To stay effective, RAN-optimization models (e.g., those driving beamforming or hand-over decisions) require frequent re-training on fresh data."
- 引文（Sec. I）："how to manage the life-cycle of a rapidly growing amount of ML models that must be re-trained, versioned, and rolled out at scale while guaranteeing service continuity."

## 2. 方法
- 核心想法：中央／區域雲的訓練管線持續產生新版模型，登錄到版本庫（含資源足跡、精度、穩定度、可靠度、安全分數）。Update Manager 內的 Update Agent 在每次推論請求後檢查有無新版，決定「立即更新（終止舊副本、起一個用新版的副本）」或「延後」。容器編排器執行部署。更新決策用表格式 Q-learning。
- 決策變數：a∈{0,1}——是否把模型 k 的推論副本從版本 x 更新到 x+1（即「何時把新版推上線」）。被決策的是推論副本的版本切換，不是訓練作業本身。
- 決策訊號：狀態 s＝(節點容量狀態 Z_k[CPU／RAM／Disk]、模型識別 f_k、佇列長度 Q_k、事件 e、Ω)；版本庫中的精度與穩定度。
- GPU 共用的底層手段：無。資源模型只有 CPU 單位、RAM、Disk；全文未出現 GPU。
- 演算法要點：
  - 請求總延遲＝RIC 應用處理延遲＋推論延遲＋傳輸延遲＋副本啟動（spawn）時間（僅更新或擴容時）＋排隊延遲。
  - 多目標：最小化平均延遲 O1、最大化平均精度 O2、最大化平均穩定度 O3；獎勵 R＝−(1−α)(w1·ψ + w2·σ) + α·w3·υ，w1=0.025、w2=1、w3=2。
  - Q-learning：α_lr=0.01、γ=0.99、ε 由 1 衰減至 0.001（事件處理到一半時達到）。
  - 放置用 first-fit；擴縮容用監控門檻（負載超過門檻加副本、閒置就移除）。
  - 版本分主版（X，精度約 +2%、穩定度約 −2%、服務時間約 −7%）與次版（Y，精度約 +0.1%、穩定度約 −0.1%）。

## 3. 實驗環境
- 硬體：無實機。模擬拓樸——Edge Cloud 有 2 個 ORAN-worker＋2 個 ML-worker（各 32 CPU 核、32 GB RAM）；Regional 與 Central Cloud 各一個 ML 推論節點，CPU／RAM 無上限。
- 軟體：事件式模擬器（到達間隔與服務時間為負指數分布，98% 信賴水準）。架構上假設容器編排器（文中舉 Kubernetes 為例）。
- 推論工作負載：6 個模擬的 ML 模型——ML-d1／d2（dApp 用，平均服務時間約 2→0.5 ms 與 4→0.8 ms，到達間隔 3–4 ms）、ML-x1／x2（xApp 用，百毫秒級）、ML-r1／r2（rApp 用，秒級）。沒有真實模型或資料集；精度與穩定度是設定的參數（0.7–1.0）。（Table I 轉文字後欄位錯位，個別數值以原 PDF 為準。）
- 訓練工作負載：訓練被視為外部來源，只以「新版本可用」的事件出現；訓練的資源用量、時間都不在模擬內。
- 負載如何隨時間變化：合成（Poisson 到達）；無 trace、無日週期。
- 對照基線：always update、never update、random、server-load-based（節點負載 <0.5 才更新）。
- 指標與主要結果（照原文敘述）：dApp 流程延遲中位數約 10–12 ms；xApp 約 490 ms；rApp 約 4.11 s。always update 的延遲最低、精度最高但穩定度最低；RL 在 dApp 上偏向保穩定度而非追最高精度，在 xApp／rApp 上精度優於 random 與 load-based。
- 實測或模擬：模擬。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：不碰模型與訓練程式；只決定推論副本何時換版。訓練被當成黑盒事件來源。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低（重寫模擬）；搬到實機為中
- 需要而我們有的：32 核 CPU 足以跑事件模擬與表格式 Q-learning；Kubernetes 可直接做「終止舊 pod、起新版 pod」的實機版；我們有波束預測、通道估測、QoE 預測模型可扮演 dApp／xApp／rApp 的模型。
- 需要而我們沒有的：程式碼未公開；多層雲（Edge／Regional／Central）只能用單機上的命名空間與人為加延遲模擬；RIC 應用本體（rApp／xApp／dApp）沒有。
- 可行的替代方式與會損失什麼：
  - 實機版其實比論文更有內容：在 Kubernetes 上用我們的模型做滾動換版，量 pod spawn 時間（含 GPU 模型載入）與換版期間的延遲尖峰，取代論文中設定的常數。損失的是多層拓樸與 RIC 流程的真實性。
  - 「穩定度」「精度隨版本單調上升」在論文中是人為參數，實機上需要自己定義（例如新版在驗證集上的實測精度）。
- 粗估工作量：模擬重現約 2–3 天；Kubernetes 實機換版量測約 1 週。

## 6. 對我們有用的地方
- 是少數把「RAN 用 AI 模型（dApp／xApp／rApp）需要頻繁重訓與換版」當成主題的論文，問題陳述段可引用來支撐「RAN 模型需要持續重訓」的動機。
- 把三種控制迴圈的模型推論當成有延遲約束的請求流（dApp 約 10 ms 級、xApp 約百毫秒級、rApp 秒級），可借用這個分層來設定我們的推論 SLO。
- 與我們的互補關係很清楚：他們管「重訓完之後何時上線」，並把訓練當外部；我們要處理的正是他們略去的那一段（重訓本身的資源與推論共用 GPU）。
- 換版的 spawn 時間成本與我們第三層搶占的重啟成本可並列討論。

## 7. 疑點與待確認
- (a) 共存的負載＝多個 RIC 應用的模型推論副本（CPU／RAM／Disk）。訓練／重訓作業不是被排程、准入或延後的對象；被延後的是「模型更新（換版）」。原文對前作的評語也適用於自身的模擬範圍："those studies assume a homogeneous edge setting and treat model training as an external, offline process."（Sec. II）——本篇宣稱統一了雲端訓練與邊緣推論，但模擬中訓練仍只是版本到達事件。
- (b) 是：dApp／xApp／rApp 的模型推論被建模為有延遲目標的請求（獎勵含延遲項、文中稱 "preserving delay constraints"），但沒有明確的逐請求期限與違反率定義；指標是延遲分布。
- (c) 資源模型＝CPU／RAM／Disk，無 GPU、無 MIG；決策方法＝表格式 Q-learning。
- (e) 全文未見把「線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題的句子（全文無 GPU）。最接近的是架構描述把訓練主機與推論主機分開："Training jobs running in Worker D ... generate candidate models"（Sec. III），即訓練放在中央雲的獨立節點，不與推論共用。未來工作（Sec. VI）："Future work will focus on testbed validation and security-aware reward design."
- 摘要與動機提到安全分數、可靠度，但目標函式只含延遲、精度、穩定度。
- 「always update 延遲最低」是因為設定了新版服務時間較短；這是模擬假設而非實測。
