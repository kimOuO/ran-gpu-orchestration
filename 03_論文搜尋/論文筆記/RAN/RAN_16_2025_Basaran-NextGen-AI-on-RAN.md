# Basaran 等：Next-Gen AI-on-RAN 測試床（2025 IEEE ICC）

## 0. 基本資料
- 完整標題：Next-Gen AI-on-RAN: AI-native, Interoperable, and GPU-Accelerated Testbed Towards 6G Open-RAN
- 作者／單位：Osman Tugay Basaran, Hammad Zafar, Martin Kasparick, Falko Dressler, Slawomir Stańczak／TU Berlin、Fraunhofer Heinrich-Hertz-Institut（HHI）
- 發表：IEEE ICC 2025（2025-06，Montréal），頁 5056–5061（頁碼取自 XAI-on-RAN 的參考文獻）；作者版 https://www.tkn.tu-berlin.de/bib/basaran2025next-gen/basaran2025next-gen.pdf
- 程式碼是否公開：未見連結（摘要自稱 "an open-source platform"，但文中沒有給倉庫位址）
- 核對程度：✓ 讀過全文（6 頁）；讀取來源為上列作者版 PDF（圖 4–6 的曲線讀不到，Table II 轉文字後格子對應部分靠正文確認）

## 1. 提出的問題
- O-RAN 測試床需要同時支撐運算量很大的實體層訊號處理，以及用 AI 做網路診斷與最佳化。作者主張用同一套加速硬體同時加速 RAN 與 AI 演算法。
- 既有的 GPU 型 RAN 測試床（NVIDIA Aerial 參考設計、X5G）沒有整合 O-RAN RIC 與 xApp；作者要補上 RIC＋xApp 目錄＋即時監控。
- 引文（Abstract）："A novel aspect of this work is the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction."
- 引文（§I, C2）："This work presents the first instance in the literature where GPU infrastructure is used concurrently for both real-time L1/L2 layer network processing and the execution of an AI-driven traffic prediction model."

## 2. 方法
- 核心想法：這是一篇**測試床論文**，不是排程論文。把 O-RAN SC Near-RT RIC 接到 NVIDIA ARC 的 gNB，做兩個 xApp（KPM 監控、流量預測），並展示流量預測模型在同一台 GPU 伺服器上訓練與推論。
- 決策變數：無排程器。文中列了一個形式化的最佳化問題（選批次大小 B 使吞吐 Φ 最大，受延遲 L ≤ Lmax、GPU 利用率 U ≤ Umax、記憶體限制），但**沒有求解、沒有對應實驗**。
- 決策訊號：不適用。
- GPU 共用的底層手段：**原文未述**。沒有提 MPS、MIG、時間切片或任何隔離設定；也沒有說訓練與 L1 處理之間怎麼分資源。
- 內容要點：
  - KPM xApp：經 E2SM-KPM 收吞吐、BLER、MCS、接收功率、SINR 等，存 InfluxDB、用 Grafana 顯示。
  - TP（Traffic Predictor）xApp：LSTM，輸入過去 L 個時間點的 {Th, BLER, MCS, RP, SINR}，預測下一時刻下行速率。
  - 給出端到端延遲的不等式 D_e2e = T_data_acq + L + T_comm ≤ D_max，但未給 D_max 的數值，也未量測是否滿足。

## 3. 實驗環境
- 硬體：8 個 ARC 節點，Gigabyte E251-U70 伺服器，各有 NVIDIA A100、24 核 Intel Xeon Gold 6240R、96 GB RAM；Broadcom PEX 8747 PCI switch；Mellanox ConnectX-6 Dx NIC（O-RAN 7.2 前傳）；Dell S5248F-ON 光纖交換器；Foxconn RPQN7801 4T4R O-RU；COTS 5G UE 放在遙控機器人上。
- 軟體：DU-Low 用 NVIDIA Aerial SDK（GPU）；DU-High 與 CU 用 OAI（同一容器，CPU），以 5G FAPI 接 DU-Low；OAI 核心網；O-RAN SC Near-RT RIC E-release＋自訂 E2 agent（E2SM-KPM、E2SM-RC）。編排層原文未述。
- 推論工作負載：TP xApp 的 LSTM 推論。週期、請求率、SLO **原文未述**；只舉例「若決策要在 50 ms 內做完，GPU 0.154 ms…」的說明性數字。
- 訓練工作負載：同一個 LSTM。batch 64、最多 500 epoch、Adam、初始學習率 0.01、MSE loss、early stopping（patience 5）。訓練資料 24 段各 30 分鐘（共 12 小時），測試 4 段（2 小時）。何時觸發訓練、是否週期性再訓練：**原文未述**（只在發現 F1 提到 "enabling faster model updates and retraining cycles"）。
- 負載如何隨時間變化：原文未述（資料來自測試床 UE 的 KPM）。
- 對照基線：預測精度比 Random Forest（200 棵、深度 10）與 FNN（64-32-16）；訓練時間比 CPU（"an Intel CPU with 10 cores running at 2.7 GHz and 64 GB of RAM"）vs A100。
- 指標與主要結果（數字照原文）：
  - 訓練時間（Table II，CPU → GPU）：300 epoch 4055 s → 3125 s；400 epoch 5900 s → 4241 s；500 epoch 6980 s → 5286 s。摘要稱 "32% reduced training time"。
  - 預測 MSE：LSTM 0.90、FNN 1.76、RF 2.71（相對降 48.9% 與 66.8%）。
  - 資料傳輸：GPU 送 10 GB/s、收 4 GB/s；10⁸ byte 資料集傳輸延遲 35 ms；讀寫比 CPU 快 6.5×。
- 實測或模擬：實測（真測試床）。但**沒有任何「訓練進行時 L1/L2 的延遲、錯誤率、吞吐」的量測**，也沒有「推論在訓練進行時的延遲」。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：沒有排程或介入機制；只是把訓練放到 RAN 伺服器的 GPU 上跑。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（測試床本身）；低（「LSTM 流量預測在 GPU vs CPU 的訓練時間」這個實驗）
- 需要而我們有的：GPU、PyTorch、O-RAN SC AIMLFW 的 QoE 預測範例（同為 LSTM 類的 KPM 預測）、米蘭流量資料。
- 需要而我們沒有的：NVIDIA ARC／Aerial SDK、A100、Foxconn O-RU、前傳交換器與 NIC、COTS UE、OAI gNB 與核心網、Near-RT RIC（這項可以純軟體裝）、該測試床蒐集的 KPM 資料（未公開）。
- 可行的替代方式與會損失什麼：
  - 只重現 Table II：用我們的 LSTM／QoE 模型在 A40 與 CPU 上各訓練 300／400／500 epoch。損失：完全沒有 RAN 在同一張卡上，等於只是「GPU 比 CPU 快」。
  - 若要補上它沒做的那一半（訓練時推論與 RAN 受多少影響），那正是我們自己的實驗，不是重現。
- 粗估工作量：Table II 等級 1–2 天。

## 6. 對我們有用的地方
1. **可引來支持「RAN 邊緣站的 GPU 上確實會出現訓練」**：一個真的 Aerial＋OAI＋O-RU 測試床，明說同一張 A100 上同時跑 L1 與模型訓練，且訓練的是 **RAN 自己用的模型（xApp 的流量預測 LSTM）**——這比 Weaver（訓練與 RAN 無關的基礎模型）更貼近我們的情境。
2. **也可引來說明缺口**：它把共置當成賣點，卻沒有任何共用機制、沒有量測訓練對 L1 或對推論的影響、沒有期限。即「共置的事實已出現，編排問題未被處理」。
3. **共存類型**：RAN 實體層（Aerial L1）＋xApp 推論＋同一 xApp 模型的訓練，三者同機。推論**沒有**被當成有期限的受保護負載（只有一條未賦值的不等式）。
4. **數字要小心用**：見第 7 節第一點。

## 7. 疑點與待確認
- **「32%」不是共置造成的效益，也不是 (CPU−GPU)/CPU**：Table II 是 CPU 訓練 vs GPU 訓練。以 500 epoch 算，(6980−5286)/6980＝24.3%；6980/5286＝1.32（CPU 多花 32%）。300 與 400 epoch 分別是 22.9%／28.1%（或 1.30×／1.39×）。摘要的「32% reduced training time」對不上任何一列的降幅算法，較像是 1.32× 的誤述。引用時應寫「GPU 訓練時間為 CPU 的約 0.76 倍」並註明比較對象是 CPU，不是「共置 vs 不共置」。
- 訓練進行時，A100 上的 L1 是否真的同時在服務 UE 流量、負載多大，原文沒有交代；「simultaneously」只在摘要與貢獻條列中宣稱，實驗節沒有對應的共跑量測。
- CPU 基線描述前後不一致：測試床是 24 核 Xeon Gold 6240R／96 GB，Table II 的 CPU 卻是「10 核 2.7 GHz／64 GB」。
- LSTM 訓練 500 epoch 要 5000 多秒，對一個 5 維輸入的小 LSTM 而言很長，資料量與實作細節未述；GPU 只快 1.3× 也暗示瓶頸不在 GPU。
- 「open-source platform」未見倉庫。
- 「first instance in the literature」是作者宣稱；YinYangRAN（2024）已在 A100 上同時跑 DU 解碼與 ML 推論。
