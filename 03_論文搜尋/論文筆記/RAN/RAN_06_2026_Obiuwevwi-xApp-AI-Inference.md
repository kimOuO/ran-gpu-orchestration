# Obiuwevwi 等：Near-RT RIC xApp 內嵌 AI 推論的部署與量測（2026 arXiv）

## 0. 基本資料
- 完整標題：Enabling Real-Time AI in O-RAN: Deploying and Measuring AI Inside a Near-RT RIC xApp
- 作者／單位：Lawrence Obiuwevwi, Krzysztof J. Rechowicz, Sampath Jayarathna, Safdar Hussain Bouk, Fahmida Afrin, C. Nicolas Barati, Neda Moghim, Valentina Nannou, Muhammad Enayetur Rahman, Sachin Shetty／Old Dominion University
- 發表：arXiv 2607.01583v2 [cs.NI]，2026-07-07（v2 日期；首版 2026-07）；https://arxiv.org/abs/2607.01583 （原文未標示會議）
- 程式碼是否公開：文中稱釋出 RIC Workbench（"We also release RIC Workbench"），但 PDF 內未見倉庫網址
- 核對程度：✓ 讀過全文（8 頁，含參考文獻）；讀取來源 https://arxiv.org/pdf/2607.01583 （Table IV–VI 轉文字後部分欄位錯位，數值以正文為準；圖未讀）

## 1. 提出的問題
- 很多論文談 AI 驅動的 O-RAN 最佳化，但多半在模擬、離線資料集或外部推論服務上評估，繞過了「推論真的跑在 Near-RT RIC 的 xApp 行程裡」時的時序與整合限制。
- 既有的實機 xApp 多用 Python 推論或外部推論伺服器，沒有逐次推論的計時；Python 的 GC 與 JIT 暖機會造成延遲離群值。
- 作者的問題：輕量 AI 能否直接內嵌在 xApp 裡，具有確定性的時序與可量測的延遲？
- 引文（§I）："Can lightweight AI be embedded directly into a Near-RT RIC xApp with deterministic timing and measurable latency feasibility?"
- 引文（§II-B）："most literature evaluates models in simulation with abstracted timing assumptions, without addressing the Near-RT RIC's hard 10 ms–1 s control cycle budget"

## 2. 方法
- 核心想法：把模型離線訓練好，權重匯出成 C 的 `static const float` 陣列（標頭檔），直接編進 xApp 二進位，推論在 xApp 的 callback 裡同步執行；沒有外部 ML runtime、沒有批次、沒有 RPC。然後量三段延遲。
- 決策變數：無（不是排程論文）。
- 決策訊號：不適用。
- GPU 共用的底層手段：**完全不用 GPU**。推論在 CPU 上，是約 20 次乘加（邏輯迴歸）或約 2,300 次運算（MLP）的小計算。
- 內容要點：
  - 任務：網路狀態四分類（Healthy／Congestion Forming／User-Plane Stress／Control-Plane Stress），輸入 5 維（MAC、RLC、PDCP、GTP 延遲＋UE 數）。
  - 模型：邏輯迴歸（4×5 權重）與兩層隱藏層各 32 單元的 MLP。
  - 資料：**合成資料集**，規則產生＋高斯雜訊（σ=15–30 μs），32,000 筆、80/20 切分。作者一再強調結果只驗證「內嵌與執行可行性」，不代表實網泛化。
  - 三段延遲：service model latency（gNB 產生 indication 到 xApp callback）、inference latency（只算前向）、end-to-end service latency（E2 到達到分類輸出）。
  - RIC Workbench：單一 C 檔編成的網頁儀表板，一鍵起停 OAI CN5G／gNB／FlexRIC／UE、上傳編譯 xApp、iperf3 流量、KPM 圖。

## 3. 實驗環境
- 硬體：一台一般工作站，Intel Core i7（11 代）、32 GB RAM、Ubuntu 22.04。**無 GPU、無無線電**。
- 軟體：OAI CN5G（Docker Compose）；2 個 OAI gNB（RFsim 模式、Band 78、106 PRB）；2 個 OAI UE（RFsim）；FlexRIC Near-RT RIC；C 編譯的 xApp。
- 推論工作負載：xApp 以約 1,000 indications/s 處理 MAC／RLC／PDCP／GTP indication，每筆做一次分類。期限：Near-RT 的 10 ms 預算。
- 訓練工作負載：離線，Python（scikit-learn／NumPy），不在測試床上、不與推論並行。
- 負載如何隨時間變化：iperf3，每 UE 下行 10 Mbps 固定負載；每個模型跑 10 分鐘。
- 對照基線：六種模型的離線精度比較（Rule-Based、LR、Random Forest、Gradient Boosting、SVM-RBF、MLP）。
- 指標與主要結果（數字照原文）：
  - 推論延遲：LR 1–5 μs（中位約 2.5 μs）；MLP 10–25 μs（中位約 15 μs）。
  - 端到端服務延遲典型 0.5–4 ms，中位由 E2 傳輸主導（約 1.5–2 ms）；兩個模型都有 >95% 的（推估）迴路執行落在 10 ms 內。
  - 少於 0.5% 的 indication 出現 >100 ms 尖峰，歸因於 Docker 容器垃圾回收時的 OS 排程搶占。
  - 離線精度：監督式模型 macro F1 落在 0.884–0.898；Rule-Based 0.831。
- 實測或模擬：延遲為實測（真的 OAI＋FlexRIC 軟體路徑，RF 為模擬）；精度在合成資料上；閉迴路控制動作未實作（延遲 CDF 的 "action dispatch" 部分是推估值）。

## 4. 是否改模型／訓練（標記）
- 標記：【改推論端（解析度、批次、提早退出…）】
- 程度說明：改的是推論的部署形式——把模型轉成 C 陣列內嵌，放棄框架 runtime；並因此把模型限制在很小的家族。訓練流程不動（離線）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低
- 需要而我們有的：x86 主機（32 核／125 GB 遠超所需）、Docker、OAI 與 FlexRIC 皆為開源、iperf3。
- 需要而我們沒有的：RIC Workbench 與 xApp 原始碼的確切位置（PDF 未給網址，需另找）；合成資料集的產生腳本。
- 可行的替代方式與會損失什麼：不需要替代——這篇本來就是純軟體（RFsim）。自己照文中描述重寫 xApp（訂閱四個 service model、組特徵、呼叫 C 推論、打時間戳）即可。損失：若拿不到原始合成資料，精度數字無法逐一對上，但延遲量測可重現。
- 粗估工作量：3–5 天（裝 OAI RFsim＋FlexRIC、寫 xApp、量延遲）。若要把推論換成我們的 GPU 模型並量 E2 路徑＋GPU 推論的端到端延遲，再加約 1 週。

## 6. 對我們有用的地方
1. **一條不需要任何無線電硬體、單機可跑的 RAN 軟體路徑**（OAI RFsim＋FlexRIC）。若我們想讓推論請求「真的來自 E2 indication」而不是合成請求產生器，這是成本最低的作法，而且有這篇可引為先例。Weaver 的主要 RAN 實驗也是 OAI RFSIM。
2. **可引的時間界線與量級**：Near-RT RIC 10 ms–1 s；E2 路徑本身就佔 1.5–2 ms 中位、偶發 >100 ms 尖峰；indication 到達率約 1,000/s。這給我們設定推論期限與到達率時一個有出處的參考點。
3. **共存類型**：沒有 GPU 共用，也沒有訓練共置——訓練明確放在離線／Non-RT（"The Non-Real-Time RIC operates above one second and supports policy management, long-term optimization, and ML training through rApps"）。這是「用架構分層把訓練與推論分開」的代表寫法，我們的論文需要回應為何邊緣站仍會同卡。
4. **它的結論對我們是一個需要正面處理的反論**："AI Inference Is Not the Bottleneck"——對微型模型而言推論只要微秒，根本不需要 GPU。我們的情境成立的前提是 RAN 模型夠大（波束預測 CNN、通道估測 Transformer）而必須上 GPU；作者自己在限制一節也留了口："Recurrent, attention-based, or deep RL architectures may be needed... whether they satisfy Near-RT timing constraints without quantization or hardware acceleration remains open."
5. 未來工作提到 "co-resident xApps"（多 xApp 共存的協調）未處理。

## 7. 疑點與待確認
- 特徵是「各層 indication 延遲（μs）」而不是一般的 KPM 數值，且資料是規則合成的；分類任務本身的實用性存疑（作者也承認是 proxy）。
- 端到端 CDF 中含 action dispatch 的部分是 "projected"，不是實測閉迴路。
- 2 個 gNB、2 個 UE、固定 10 Mbps 的小規模；indication 率提高或 xApp 數量增加時的行為未測。
- RIC Workbench 的下載位置未在 PDF 中出現。
- 主持人總覽檔 2c 提到「一份 2026 年的 xApp 設計論文把快推論放 xApp、把訓練放到較慢的 rApp／數位分身層」——本篇符合前半（訓練在 Non-RT／離線），但**沒有提數位分身**，是否就是那一篇仍待確認。
