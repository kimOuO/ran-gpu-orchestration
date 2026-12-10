# XAI-on-RAN（2025 NeurIPS Workshop AI4NextG／arXiv）

## 0. 基本資料
- 完整標題：XAI-on-RAN: Explainable, AI-native, and GPU-Accelerated RAN Towards 6G
- 作者／單位：Osman Tugay Basaran, Falko Dressler／TU Berlin
- 發表：NeurIPS 2025 Workshop "AI and ML for Next-Generation Wireless Communications and Networking (AI4NextG)"（2025-12）；arXiv 2511.17514v1 [cs.NI]（PDF 上的日期戳為 7 Oct 2025）；https://arxiv.org/abs/2511.17514
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（正文約 6 頁＋參考文獻）；讀取來源 https://arxiv.org/pdf/2511.17514 （Table 1、2 轉文字後欄位錯位，數值靠 §4.2 正文交叉確認；圖 2 曲線未讀）

## 1. 提出的問題
- O-RAN 的 RIC 讓 AI xApp 做閉迴路控制，但模型是黑箱，營運商無法理解決策原因，在任務關鍵的垂直場域（醫療、工業自動化）難以信任。
- 可解釋 AI（XAI）能補這個缺口，但會增加每次推論的延遲；問題是能不能同時要到精度、低延遲、而且解釋又忠實又快。
- 引文（§1）："How can we get the best of both worlds: high model accuracy and low latency, and explanations that are faithful and fast?"
- 引文（§1）："Our xAI-Native runs on the same NVIDIA A100 GPU that handles L1/L2 processing and AI tasks, ensuring low-latency operation."

## 2. 方法
- 核心想法：在前作（Basaran ICC 2025 的測試床）上加一個 xAI-Native xApp，對流量預測 xApp 的每次推論即時產生解釋。用 GPU 友善的解釋法：模型內建的 attention ＋ Integrated Gradients（IG）混合。
- 決策變數：無排程器。可調的只有解釋方法與其參數（IG 步數 k、SHAP 取樣數 m）。
- 決策訊號：不適用。
- GPU 共用的底層手段：**原文未述**。只說 xApp 與 L1/L2 用同一張 A100；沒有提 MPS／MIG／時間切片，也沒有量 L1 是否受影響。
- 內容要點：
  - 延遲分解：T_total = T_inf + T_xai + T_comm。attention 的額外成本約為推論的 10%；IG 需 k 次前向＋反向；SHAP 需 m 次前向。
  - 忠實度：局部 R²，以及「只餵前 k 個重要特徵時預測變化多少」的分數 Φ。
  - 流程：TP xApp 產生推論 → 寫入 RIC 的 Shared Data Layer → xAI-Native xApp 經 RMR 收到通知、取資料、產生解釋 → 送 dashboard 或回報 Non-RT RIC。

## 3. 實驗環境
- 硬體／軟體：沿用前作測試床（圖 1）——Gigabyte E251-U70 伺服器＋A100、Foxconn RPQN7801 4T4R O-RU、Dell S5248F-ON 交換器、COTS UE 放在遙控機器人上；DU 的 high-PHY／low-PHY 用 NVIDIA Aerial 跑在 GPU、OAI、O-RAN SC RIC E-release、Grafana。
- 推論工作負載：TP xApp 的 LSTM（輸入 {Th, BLER, MCS, RP, SINR}，過去 5 個時間步），預測 UE 下行吞吐。推論週期原文只說 "for the next TTI or next few seconds"，請求率未述。隱含期限：10 ms（"remained well within a 10 ms"）；另稱 near-RT RIC 控制迴路為 10–100 ms。**沒有保護機制**，只是量了延遲並對照這個界線。
- 訓練工作負載：**不在線上**。"The TP model was trained on sample traces offline (with and without attention). We then deploy it online for inference."
- 負載如何隨時間變化：週期性突發流量樣態（"The traffic is a periodic burst pattern"）。
- 對照基線：無 XAI；SHAP（m=16）；只用 attention；本文（attention＋IG，k=5）。
- 指標與主要結果（數字照原文 §4.2 與 Table 2，100 次平均）：
  - 無 XAI：單次 LSTM 推論平均 5 ms（表列 5.1 ms），通訊 0.2 ms，合計 5.3 ms；推論視窗內 GPU 利用率約 63%。
  - Attention only：T_xai 0.6 ms，合計 5.9 ms（+11%），GPU 約 70%。
  - 本文（k=5）：T_xai 2.8 ms，合計 8.1 ms（比無 XAI 慢 52%），GPU 73%。
  - SHAP（m=16）：T_xai 約 15 ms、合計約 20.4 ms、GPU 預估 86%——**這組是離線計時，沒有進線上迴路**（"we did not run it in the live loop, but timed it offline on similar inputs"）。
  - 忠實度：IG 對 SHAP 的局部 R² 中位差 +0.41（95% CI [+0.39, +0.43]）；對 attention +0.17（[+0.15, +0.19]），勝率 93%。
- 實測或模擬：實測（真測試床）為主，SHAP 延遲為離線估計。

## 4. 是否改模型／訓練（標記）
- 標記：【改模型結構或換模型】【改推論端（解析度、批次、提早退出…）】
- 程度說明：為了內建解釋，LSTM 加了 attention 層（訓練了有／無 attention 兩版）；推論端每次多做 k 次反向傳播。這些改動的目的是可解釋性，不是為了資源共用。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（測試床）；低（延遲／利用率量測本身）
- 需要而我們有的：GPU、LSTM 類的 KPM 預測模型（QoE 預測範例）、Captum 之類的 IG／SHAP 實作可下載。
- 需要而我們沒有的：Aerial L1/L2 同卡、O-RU、UE、RIC 與 xApp 之間的 RMR／SDL 路徑（RIC 可純軟體裝）、該測試床資料。
- 可行的替代方式與會損失什麼：在 A40 上單獨量「LSTM 推論＋IG／SHAP」的延遲與 GPU 利用率，可重現 Table 2 的結構。損失：沒有 L1 同卡，63%→73% 這類利用率數字的背景（L1 佔用）不同，無法比較。
- 粗估工作量：2–3 天。

## 6. 對我們有用的地方
1. **RAN AI 模型的推論延遲被拿來對照一個明確的時間界線（10 ms）**——在我們清單裡，這是少數把「xApp 推論」當成有延遲要求的負載來量的論文；但它只量不保護，沒有共置干擾實驗。
2. **可引的量級**：一個小 LSTM 在「與 L1 同卡的 A100」上單次推論約 5 ms、GPU 利用率 63%–86%。可用來說明 RAN AI 推論在與實體層同卡時延遲並非微秒級，且卡上已有相當佔用。
3. **共存類型**：RAN 實體層（Aerial）＋多個 xApp 推論（TP＋XAI）。**訓練在線外**。可對照前作（ICC 2025）宣稱的「訓練也同卡」——到了這篇，作者自己把訓練放回離線。
4. 推論端的「附加運算」（解釋）會讓單次推論成本變動 11%–52%，是推論負載不固定的一個具體例子（若要設計不同推論負載等級可參考）。

## 7. 疑點與待確認
- 5 ms 的 LSTM 推論偏慢，是否含資料搬移、是否受 L1 佔用影響，原文未拆解；「63% 利用率」是整張卡（含 L1）還是只算 xApp，原文寫 "the rest is idle or waiting for next subframe"，語意不清。
- L1/L2 在加入 XAI xApp 後是否有延遲或錯誤率變化，完全沒有量。
- SHAP 那一列是離線估計與「projected」利用率，不能當實測引用。
- arXiv 編號 2511 與 PDF 上的日期（7 Oct 2025）不一致，首版月份以 arXiv 摘要頁為準（未另查）。
- Table 1、2 轉文字錯位，逐格引用前請對照原 PDF。
