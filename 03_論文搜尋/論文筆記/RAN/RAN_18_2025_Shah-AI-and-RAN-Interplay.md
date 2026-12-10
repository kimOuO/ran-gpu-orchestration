# CAORA 前身：Shah-AI-and-RAN-Interplay（2025 INFOCOM Workshops）

## 0. 基本資料
- 完整標題：The Interplay of AI-and-RAN: Dynamic Resource Allocation for Converged 6G Platform
- 作者／單位：Syed Danial Ali Shah、Zeinab Nezami、Maryam Hafeez、Syed Ali Raza Zaidi（University of Leeds）
- 發表：IEEE INFOCOM 2025 Workshops（原文首頁註記 "accepted for presentation at the IEEE INFOCOM 2025 Workshop"；會議 2025-05）；arXiv 2503.07420v1，2025-03-10；https://arxiv.org/abs/2503.07420
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2503.07420 （PDF 轉文字；圖 2–4 的曲線讀不到，只讀內文敘述）
- 備註：指派清單第 9 項「CAORA」。以 "CAORA AI-RAN" 搜尋後確認 CAORA＝Converged AI-and-ORAN Architectural framework，由本篇首次提出，擴充版為 arXiv 2507.09124（見 `RAN__2025-07__CAORA.md`）。本檔只寫與擴充版不同之處與本篇特有細節。

## 1. 提出的問題
與擴充版相同：RAN 基礎設施專用資源離峰閒置，AI-RAN Alliance 主張 AI 與 RAN 共用加速運算；作者認為支撐這個願景的架構與動態資源配置策略都還在起步階段，既有方案只各自處理 RAN 最佳化或 AI 排程。
- 引文（Abstract）："However, both the architectural framework required to support this vision and the dynamic resource allocation strategy are still in their infancy."
- 引文（Sec. I）："existing solutions focus either on RAN optimization or AI workload scheduling independently and are insufficient for AI and RAN coexistence scenarios."

## 2. 方法
- 核心想法：四層 CAORA 架構（同擴充版）。Near-RT RIC 內的監控 xApp 經 Y1 介面把 KPI 送給端到端編排器；編排器是一個 SAC 代理，在 RAN 與 AI 兩群之間動態分 MIG。本篇沒有 LSTM 預測，是純反應式。
- 決策變數：r_RAN(t)、r_AI(t)，滿足 r_RAN+r_AI ≤ R_max；動作＝{Δr_RAN, Δr_AI}。
- 決策訊號：狀態＝{d_RAN(t), d_AI(t), r_RAN(t−1), r_AI(t−1)}。
- GPU 共用的底層手段：NVIDIA MIG，A100-SXM4-40GB 的 1g.5gb profile，7 個實例；R_max＝7 MIG（一張卡）。假設每個任務（AI 或 RAN）一次需要 1 個 MIG。
- 演算法要點：
  - 完成量 C_x(t)＝min(p_x·r_x(t), d_x(t))。
  - 獎勵＝w_RAN·C_RAN/d_RAN + w_AI·C_AI/d_AI − λ·(1 − 已配置/R_max)；後項懲罰閒置。權重隨時間變動、和為 1。
  - 標準 SAC（actor＋雙 critic，3 層 MLP、128 隱藏單元、批次 64、replay 100,000、lr 3e-4、γ=0.99、α=0.2），1000 個 episode、每個 100 步。

## 3. 實驗環境
- 硬體：無實機；資源模型為 7 個 MIG。
- 軟體：Python 模擬；xApp 為 Python 模組。
- 推論工作負載：無具體模型；AI 需求為模擬的 MIG 數。
- 訓練工作負載：無具體作業（架構圖列有 "Generative AI Model Training" 作為外部 AI 負載的例子）。
- RAN 負載：模擬的 MIG 需求——離峰 RAN／AI 需求範圍 [2, 5] MIG、尖峰 RAN 需求 [6, 7] MIG。
- 負載如何隨時間變化：合成；第 50 步人為注入 RAN 需求升高。原文明說真實資料留待後續："In future work, we aim to test the proposed model on real datasets ... such as the dataset from Barcelona City presented in [11]."（Sec. IV-A）
- 對照基線：只與「RAN 基礎設施上只跑 RAN」的情境比利用率，無其他演算法基線。
- 指標與主要結果（照原文）：RAN 負載完成比約 99%；運算資源利用率 100%；尖峰時 SAC 把資源轉給 RAN、減少或取消 AI 的配置。原文稱為 "preliminary evaluation"。
- 實測或模擬：模擬。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：只在兩個聚合群之間分 MIG。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低（重寫模擬）；搬到實機為高
- 需要而我們有的：CPU 即可訓練；超參數在 Table I 大致齊全（比擴充版完整）。
- 需要而我們沒有的：MIG；RIC／Y1；程式碼未公開；需求產生方式只給範圍、λ 與權重排程未給。
- 可行的替代方式與會損失什麼：同擴充版——以 MPS 百分比的離散檔位代替 MIG 實例數；但「需求＝MIG 數、完成率＝配置÷需求」在實機沒有對應量，需重新定義指標。
- 粗估工作量：模擬 1–2 天。作為獨立重現目標的價值低，建議只把擴充版當代表。

## 6. 對我們有用的地方
- 引用時可交代 CAORA 的來歷（2025-03 workshop 版 → 2025-07 加 LSTM 與真實 trace 的期刊版）。
- HAF（arXiv 2605.07547）把 CAORA 當基線時描述其為 "Designed for a single MIG-partitioned GPU, it outputs one scalar α ∈ [0, 1] splitting compute between RAN and AI"，與本篇 7 MIG 單卡設定一致。
- 差異：無訓練／推論區分、無期限、無實機。

## 7. 疑點與待確認
- (a) 共存的負載＝RAN 任務＋AI 任務（聚合）；訓練不是被排程、准入或延後的對象。
- (b) 文字上區分 RAN 內的即時任務（訊號處理）與非即時任務（流量分析、報表）並給優先權 p∈[0,1]，但沒有期限；RAN 用 AI 模型的推論未建模。
- (e) 全文未見把「RAN AI 模型的線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題或未來工作的句子。未來工作只提變動資源配置量與真實資料集。
- Algorithm 1 的 SAC 訓練寫在每個時間步內，但內文又說圖 2 是 "tested on the offline-trained model"；線上或離線訓練的界線不清。
- R_max = R_base·f(u) 隨活躍使用者數縮放的函數 f 未給。
