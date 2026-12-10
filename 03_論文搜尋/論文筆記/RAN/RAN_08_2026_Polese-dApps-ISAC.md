# Polese 等：以 dApp 在 6G RAN 邊緣實現可程式化推論與 ISAC（2026 arXiv，架構／立場論文）

> 清單外補搜加寫。不是系統實作論文；收錄理由是它**明文把「AI 推論與通訊堆疊在共用 O-Cloud 上爭 GPU」列為未解挑戰**，並描述了「集中訓練＋站點本地訓練＋監控觸發再訓練」的生命週期，可作為「問題有人提出」的引用來源。

## 0. 基本資料
- 完整標題：Enabling Programmable Inference and ISAC at the 6GR Edge with dApps
- 作者／單位：Michele Polese, Rajeev Gangula, Tommaso Melodia／Institute for Intelligent Networked Systems, Northeastern University
- 發表：arXiv 2603.29146v1 [cs.NI]，2026-03-31；https://arxiv.org/abs/2603.29146 （原文未標示期刊／會議）
- 程式碼是否公開：未見
- 核對程度：◐ 讀過摘要、導論開頭、§III 中關於 O-Cloud 資源與生命週期管理（LCM）的段落、實驗節一小段、結論的未解挑戰段；其餘以關鍵字抽讀。讀取來源 https://arxiv.org/pdf/2603.29146

## 1. 提出的問題
- 通訊、感測與 AI 在 RAN 匯流，有共用頻譜與基礎設施的經濟誘因；但 O-RAN 與 3GPP 現有抽象缺少：(i) 推論與 ISAC 演算法的動態生命週期（需求與目標會隨時間、隨站點改變）；(ii) AI 驅動 ISAC 所需的資料流、訓練、測試管線；(iii) 在連線、感測、推論三種服務之間做取捨的動態組態。
- 引文（結論）："AI-RAN coexistence poses resource-allocation challenges: sensing dApps and AI inference models compete with the communication stack for GPU cycles, memory, and I/O on shared O-Cloud infrastructure, requiring mechanisms to prevent QoS degradation."
- 引文（§III，O-Cloud 段）："The O-Cloud must therefore schedule compute, memory, and I/O resources so that sensing inference does not starve the real-time communication pipeline, and vice versa."

## 2. 方法
- 核心想法：提出架構——dApp（O-RAN 的即時、使用者面延伸）在 DU 旁做即時推論；一個控制器階層（含 ISAC Orchestrator，與 SMO、RIC 協調）管理演算法的訓練、型錄、部署、監控與再訓練。
- 決策變數（概念層，未實作）：O-Cloud 資源管理者在感測與連線之間動態切分加速器容量；部署前檢查目標 O-Cloud 是否有足夠加速器容量，不足時觸發擴充或工作負載遷移。
- 決策訊號（概念層）：ISAC Orchestrator 下發的政策；監控到的偵測機率、誤警率、定位精度、延遲。
- GPU 共用的底層手段：只列候選，未實作、未評估——"Candidate mechanisms include container-level resource quotas, GPU time-slicing or hardware partitioning (e.g., MIG), and priority-based scheduling that preempts sensing workloads when communication demand spikes."
- 生命週期要點：
  - 集中訓練與模型型錄：SMO 內的訓練管線做資料準備、訓練、驗證、發布到 ISAC Model Catalog。
  - **站點本地訓練**："Local training at individual sites complements centralized training, enabling adaptation to site-specific conditions using data collected by dApps during operation."
  - 監控與調適："When performance degrades, it triggers retraining, model replacement, or reconfiguration."

## 3. 實驗環境
- 硬體／軟體：摘要稱 "Experimental results on an open-source RAN testbed"；已讀到的實驗段是以 CRLB 推導的測距／測速 RMSE 對「感測資料率開銷」的數值分析（頻寬 10–100 MHz、slot 0.25–1.0 ms、43 dBm 發射功率等參數）。測試床的具體組成**未讀到**。
- 推論工作負載：感測 dApp（測距等）；規模、週期、SLO 未讀到。
- 訓練工作負載：無實驗。
- 負載如何隨時間變化：未讀到。
- 對照基線：未讀到。
- 指標與主要結果（已讀到的部分）：把原始 I/Q 經 E3 介面送到同機 dApp 的資料率開銷 300 Mbps 時測距 RMSE 約 3.6 m，3 Gbps 時低於 0.2 m；測速 RMSE 由 45 m/s 降到約 5 m/s。用以說明感測推論必須與 DU 同機（資料量太大，無法外送）。
- 實測或模擬：已讀部分為數值分析；另有測試床結果未細讀。**沒有任何 GPU 共用或訓練／推論共置的實驗。**

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（不適用——無共用機制實作）
- 程度說明：架構層提案。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不適用（無可重現的 GPU 共用實驗）
- 需要而我們有的／沒有的：不適用。
- 可行的替代方式與會損失什麼：不適用。
- 粗估工作量：不適用。本篇只供引用。

## 6. 對我們有用的地方
1. **「問題被提出」的直接證據**：RAN 社群的核心作者群（O-RAN dApp 的提出者）在 2026 年把 AI 推論與通訊堆疊爭 GPU 寫成 open challenge，且指出需要機制防止 QoS 劣化。可與 Eunoia §5 的未來工作句並列引用。
2. **站點本地訓練與再訓練有了出處**：它描述的生命週期包含「站點本地訓練（用 dApp 運作時蒐集的資料做站點調適）」與「效能下降時觸發再訓練」。這兩句支持我們情境的前提——**再訓練會發生在站點、且是由監控觸發而陸續到達的**。
3. **但它沒有把「本地訓練」與「同站的即時推論」放在同一張 GPU 上討論**：資源爭用段只談推論 vs 通訊管線。也就是說，「站點本地訓練」與「站點 GPU 爭用」兩個元素都出現了，卻沒有被接起來——這正是我們可以主張的缺口位置（需注意這是依已讀段落的判斷，全文未逐段讀）。
4. **它列的候選機制（配額、時間切片、MIG、優先權搶占感測負載）方向與我們相反**：被搶占的是 AI（感測推論），受保護的是通訊。可用來說明既有思路預設 AI 是可犧牲方。
5. 「推論必須與 DU 同機」的量化理由（I/Q 外送要數百 Mbps 到數 Gbps）可引來支持「RAN AI 推論留在邊緣站」。

## 7. 疑點與待確認
- 只讀了部分段落；「本地訓練是否明說使用站點 GPU」「測試床組成」「是否有其他段落把訓練與推論的資源爭用連起來」都需讀全文才能下定論。在引用第 6 節第 3 點前務必補讀。
- 屬立場／架構論文，無機制、無量測；只能當問題陳述的出處，不能當技術基線。
- 發表場合未知（可能為雜誌投稿）。
