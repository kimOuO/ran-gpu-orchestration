# Octopus（2026 Computer Networks）

> 2026-11-19 以全文 PDF 重寫（取代先前只有摘要片段的版本）。先前版本記錄的 "34.19%" 已在原文摘要與 Sec. 5.3 對到，見第 3 節。
> 同名系統提醒：另有 "Octopus: SLO-Aware Progressive Inference Serving…" 與 "OctopInf"（arXiv 2502.01277），都是純推論服務，**不是本篇**；引用時用 DOI。

## 0. 基本資料
- 完整標題：Octopus: Accuracy-aware resource scheduling for multi-video streaming inference at the edge
- 作者／單位（原文首頁）：Mingyu Li（南京大學；六盤水師範學院）、Zhuzhong Qian（南京大學，通訊作者）、Andong Zhu、Hesheng Sun（南京大學）、Lingkun Meng（中國移動〔蘇州〕軟體技術公司，通訊作者）、Dongxu Wang、Xiangyu Li（中國移動〔蘇州〕）
- 發表：Computer Networks 275 (2026) 111887；收稿 2025-05-17，修訂 2025-11-19，接受 2025-11-21，線上 2025-11-24；DOI 10.1016/j.comnet.2025.111887
- 硬體：一台邊緣伺服器，Intel Xeon Silver 4210R、128 GB RAM、**2×NVIDIA Tesla V100 16 GB**；另一台對照用伺服器 **2×RTX 3090 24 GB**（Sec. 5.1）
- 程式碼是否公開：未公開。原文只有 "Data will be made available on request."（Data availability）
- 核對程度：✓ 讀過全文（摘要、Sec. 1–6、附錄 A、參考文獻、作者簡介）。讀取來源：本機 PDF `論文/1-s2.0-S1389128625008539-main.pdf`，pdftotext 轉文字。圖 2、3、6–9 的數值只能讀到內文轉述，圖內數字讀不到。

## 1. 提出的問題
邊緣伺服器上同時部署多個（輕量）影像分析模型，每個模型受資料漂移影響、需要在邊緣端持續重訓。GPU 要在「多個模型的推論之間」以及「同一模型的推論與重訓之間」分配，目標是讓多模型的長期平均推論精度最大。作者對 Ekya／AdaInf 的批評有兩點：(a) 它們假設所有終端跑同一模型；(b) 它們依賴「組態→效能」預測器，預測不準會累積誤差，準的預測器又很耗資源。

引文：
- "it is extremely challenging to allocate GPU resources among multiple parallel models and between the inference and retraining tasks of the same model to maximize the overall benefit."（Abstract）
- "these studies generally assume that all terminal devices run identical tasks and use the same model."（Sec. 1）
- "This resource allocation strategy relies heavily on the accuracy of the performance prediction models."（Sec. 1）
- "Ekya [8] and AdaInf [9] utilize time-slicing to enable multi-task sharing of GPU resources … time-slicing operates at a relatively coarse granularity, which can lead to longer wait times for certain tasks"（Sec. 2）

## 2. 方法
- 核心想法：觀察到「同一模型、同一資料集下，精度隨訓練時間的上升曲線可用指數飽和函數擬合」，且 GPU 配額對衰減係數 k 影響小、不同模型的 k 不同。把 k（稱為資源波動敏感度 RFS）當作模型間的偏序，**敏感度高的模型先多分重訓資源**，不需要逐組態預測精度。
  - 式 (1)："𝐴(𝐺, 𝑡) = 𝐴max ⋅ (1 − 𝑒^{−𝑘⋅𝐺⋅𝑡})"；式 (2) 定義 RFS 為 γ_m = e^{−k}（Sec. 3.2）。
  - "for the same model and dataset, the influence of GPU resource allocation on the attenuation coefficient 𝑘 is relatively small."（Sec. 3.2）
  - RFS 取得方式：先對所有受影響的模型**平均分配**重訓資源跑一輪，記錄精度提升、訓練時間與 GPU 用量，代回式 (1) 求係數；"After a sufficient number of cycles, once the RFS values for all models have been obtained, GPU resources for retraining are allocated according to the RFSA algorithm"（Sec. 3.2）。
- 系統組成：影像前處理引擎、推論引擎、重訓引擎、資料漂移監測器、排程器、golden model（ResNet101 或 YOLOv5x6），全部在同一台邊緣伺服器（Sec. 4.1）。golden model 對約 10% 的取樣影格推論產生標籤（Sec. 3.2、4.2）。
- 重訓觸發：漂移監測器比較模型輸出與 golden 標籤，"When the average inference accuracy over multiple consecutive samples falls below a predefined threshold, the system determines that the corresponding model requires retraining"（Sec. 4.1）；形式化為 △a_{i,t} ≥ th 則 x_{i,t}=1（Sec. 4.2）。
- 決策變數（Sec. 4.2–4.3）：
  - x_{i,t} ∈ {0,1}：模型 i 在時槽 t 是否重訓（由觸發門檻決定，不在 RFSA 內最佳化）。
  - G^R_{i,t}：模型 i 重訓的 GPU 比例；d^r_{i,t}：重訓時間。RFSA 的最佳化變數只有這兩個（P″ 寫作 min over d^r_{i,t}, G^R_{i,t}）。
  - G^I_{i,t}（推論比例）與 G^g_t（golden model 比例）出現在資源限制式 (4)(5) "G_t = Σ G^I + Σ x·G^R + G^g ≤ 1"，但 RFSA 不調整它們。
- 目標與限制：P0 "max lim 1/T ΣΣ (a_{i,t−1} + x_{i,t}·δ_{i,t})"（長期平均精度），c1 是長期平均時槽長度限制 d_{i,t} = d^g + d^r + d^s ≤ d_max，意思是 "the retraining time for each model does not exceed the duration of the time slot minus both the time required for the 'golden model' inference … and the time needed for model switching."（Sec. 4.2）。**沒有推論延遲的限制式**；推論只在資源式中佔一份。
- 演算法：
  - 以 Lyapunov 虛擬佇列 q(t+1) = [q(t) + Σ d_{i,t} − d_max]^+ 處理長期延遲限制，drift-plus-penalty 轉成每時槽問題 P′、代入式 (1) 得 P″；作者稱 P″ "is a nonlinear continuous optimization problem and is classified as NP-hard"（Sec. 4.3）。
  - RFSA：外圈對拉格朗日乘數 α 二分搜尋使 ΣG_i = G_t（Alg. 1），內圈固定 G 解 d、固定 d 解 G 交替（座標下降，Alg. 2）；初值 "G_i(0) = k_i / Σk_j · G_t"（Alg. 1 第 4 行）。複雜度 O(maxOuterIter × maxInnerIter × n)（Sec. 4.4）。
- GPU 共用的底層手段：**用 batch size 控制每個工作的 GPU 記憶體**，不是 MPS、也不是 MIG。"Octopus introduces a strategy that dynamically adjusts the batch size to modulate the GPU memory consumed by each task."（Sec. 5.2）；batch size 與記憶體近似線性，擬合誤差 "less than 3 %"（Sec. 5.2）、實測平均約 2%（Sec. 5.3，Fig. 8）。原文未說明算力（SM）如何在行程間分配——推測是多行程預設分時，但原文未述。
- 理論保證：只有 Lemma 1（drift-plus-penalty 上界，附錄 A 證明）。**沒有**最佳性差距、競爭比或延遲保證；RFSA 本身是啟發式，"its overall optimization objective is likely to outperform average or random allocation strategies"（Sec. 4.4，用 "likely"）。

## 3. 實驗環境
- 硬體：見第 0 節。主實驗在 2×V100；Fig. 9(c) 在 2×RTX 3090、重訓窗 200 s。原文未說明兩張 GPU 之間如何分配工作。
- 軟體：Python＋PyTorch、Ubuntu 18.04.6（Sec. 5.1）。無 Kubernetes、無容器描述。
- 資料集：UA-DETRAC（10 小時、14 萬張以上影格）、BITVehicle（9850 張）、NEU-DET（1800 張鋼材表面缺陷）（Sec. 5.1）。
- 推論工作負載：YOLOv5n／s／m（1.9M／7.2M／21.2M 參數）做車輛偵測與缺陷分類；golden model YOLOv5x6。golden model "its resource consumption and inference time are approximately constant values"（Sec. 5.1）。**未給推論請求率、影格率或推論延遲 SLO 的數值**。
- 訓練工作負載：以 golden 標註的取樣影格重訓上述 YOLO 模型；重訓窗 400 s（"we adopted the 400-second window length established in Ekya"）與 200 s（Sec. 5.1）。
- 負載如何隨時間變化：資料流內容自然漂移（Fig. 2：NEU-DET 上三模型平均精度下降約 32%、UA-DETRAC 約 26%，Sec. 3.1）。推論負載量是否變動未述。
- 基線：平均分配 GPU（"evenly distributing GPU resources during model retraining"）、Ekya、AdaInf。Ekya／AdaInf 如何在本系統重新實作，原文未述。
- 指標：只有 mAP。**沒有報告推論延遲、期限違反、GPU 使用率或重訓完成時間**。
- 主要數字（Sec. 5.3）："Relative accuracy improvements within 7 time slot … compared to baseline approach … reached up to 34.19 %, with an average of approximately 22.17 %. The average performance improvement was about twice that of Ekya (average relative accuracy improvement of approximately 10.32 %) and AdaInf (… approximately 10.93 %)."
- batch size 對最終精度影響小：batch 8／16／32 訓 100 epoch，最後一個 epoch 的 mAP50 絕對誤差 < 1%，平均絕對偏差 [0.015, 0.02]（Sec. 5.3，Fig. 7）。
- 實測或模擬：原型系統實測（PyTorch 原型），但只有 7 個時槽、未報告重複次數或變異。

## 4. 是否改模型／訓練（標記）
- 標記：**B（選訓練組態：batch size）＋C（控制重訓執行：觸發、各模型重訓 GPU 比例與時長）**
- 程度說明：不改模型結構、不改框架。重訓用的 batch size 由排程器依分到的記憶體換算（線性擬合），epoch 數由「非線性重訓 epoch 估計演算法」依資料量、GPU 資源與 SLO 決定（Sec. 5.2；該演算法細節原文未給）。推論端不改組態。沒有暫停／搶占重訓的機制。

## 5. 在我們環境重現的難度（只看資源）
- 評級：**低**（照原樣）
- 需要而我們有的：2 張資料中心 GPU（A40 48 GB 比 V100 16 GB 寬裕）、PyTorch、YOLOv5 系列公開權重、三個公開資料集（UA-DETRAC、BITVehicle、NEU-DET）。
- 需要而我們沒有的：作者程式碼（未公開）；「非線性重訓 epoch 估計演算法」與 Ekya／AdaInf 的移植細節原文未給，需自行補。
- 替代方式與損失：RFSA 本身是數十行的二分＋座標下降，可直接重寫；「以 batch size 分記憶體」可照做，也可改用 MPS 百分比（但那就不是原方法）。損失：原文數字只有 7 個時槽，無法確認我們重現結果與原文是否一致。
- 粗估工作量：約 1 週（重寫 RFSA＋漂移監測＋三個 YOLO 模型重訓管線）。

## 6. 對我們有用的地方
- **可當「多模型再訓練之間分資源」的基線**：RFS 偏序（先給精度回升快的模型）是一個只需一輪觀測就能用的啟發式，可套在我們的波束預測與 QoE 預測兩個模型之間。
- 可引的現象：同模型同資料下，GPU 配額主要改變收斂時間、不太改變飽和精度（Sec. 3.2、5.3）——支持「再訓練可延後／放慢，代價是時效不是精度」的說法。
- 可引的批評：Ekya／AdaInf 以分時共享 GPU、粒度粗（Sec. 2）。
- 與我們的差異（作為定位用）：沒有推論延遲限制式、沒有報告推論延遲；沒有不可控的高優先負載；資源分配單位是記憶體（batch size）而非算力；時槽 400 s，比我們的 1 ms／80 ms／1 s 粗三到六個數量級。
- 第二作者單位含中國移動，但應用場景仍是影像，非 RAN。

## 7. 疑點與待確認
- **摘要與正文數字不一致**：摘要與 Sec. 1、Sec. 6 寫成 "increase the model inference accuracy by 34.19 %"／"average accuracy improvement of 34.19 %"，Sec. 5.3 則說 34.19% 是「最高」、平均約 22.17%。引用時應用 Sec. 5.3 的說法。
- 「two times」是相對提升的比較（22.17% 對 10.32%／10.93%），不是精度絕對值兩倍。
- 推論 SLO：Sec. 5.2 說 "since the latency of inference and retraining processes must meet the constraints of the Service Level Objective (SLO)"，但全文沒有 SLO 數值、沒有延遲量測，形式化裡也沒有推論延遲限制。
- GPU「比例」G 的實體意義：形式化中是比例，實作上用 batch size 控制記憶體；算力如何分配、兩張 GPU 如何使用，原文未述。
- Sec. 3.2 文字稱衰減係數為 "r"，式 (1)(2) 用 k；Sec. 4.3 把演算法寫成 "RSFA"，其他處為 "RFSA"；Table 1 標題為 "Frequency of special characters"（與內容不符）。
- Lemma 1 的 B 定義在 PDF 轉文字後殘缺，需看原 PDF 排版。
- "nonlinear retraining epoch estimation algorithm"（Sec. 5.2）只有名稱，無演算法。
- 每個時槽 x_{i,t} 由門檻決定、RFSA 只分重訓資源，因此「推論與重訓之間」的分配實際上沒有被最佳化（G^I 不是 RFSA 的變數）——這與摘要宣稱的範圍有落差，待作者澄清。
