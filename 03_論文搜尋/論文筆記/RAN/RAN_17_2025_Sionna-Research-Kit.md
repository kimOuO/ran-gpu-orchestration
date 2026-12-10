# Sionna Research Kit（2025 arXiv，展示論文）

## 0. 基本資料
- 完整標題：Sionna Research Kit: A GPU-Accelerated Research Platform for AI-RAN
- 作者／單位：Sebastian Cammerer, Guillermo Marcus, Tobias Zirr, Fayçal Aït Aoudia, Lorenzo Maggi, Jakob Hoydis, Alexander Keller／NVIDIA
- 發表：arXiv 2505.15848v1 [cs.NI]，2025-05-19；https://arxiv.org/abs/2505.15848 （2 頁的 demo 論文；投稿場合原文未標示）
- 程式碼是否公開：是。專案頁 https://nvlabs.github.io/sionna/rk/index.html （原文："The code examples will be made publicly available"）
- 核對程度：✓ 讀過全文（2 頁）；讀取來源 https://arxiv.org/pdf/2505.15848 。圖 2 的曲線未讀。**注意全文只有 2 頁，以下許多欄位原文根本沒有內容。**

## 1. 提出的問題
- 無線通訊的 AI 演算法提案很多，但很少在硬體測試床與即時條件下驗證；無線系統的延遲與吞吐要求會直接限制神經網路的大小與深度。
- 學界要做系統級實驗，需要：便宜的硬體、可程式化的加速器（同時能做即時訊號處理與 AI 卸載）、以及低進入門檻。這些條件過去把學界擋在外面。
- 引文（§I）："Though many concepts and algorithms have been proposed in the literature, so far little has been demonstrated in hardware testbeds and under real-time conditions."
- 引文（§I）："deploying and validating AI components in the physical layer of a real cellular system under realistic latency conditions remains an open and yet exciting research challenge."

## 2. 方法
- 核心想法：這是一個**研究平台**，不是排程或共用方法。把 OpenAirInterface 的 5G NR 軟體堆疊跑在 NVIDIA Jetson AGX Orin 上，用 CUDA 加速部分實體層、用 TensorRT 跑內嵌的神經網路元件，接上 SDR 與商用 UE 就是一個可動的 5G 網路。
- 決策變數／決策訊號：不適用（沒有排程器）。
- GPU 共用的底層手段：**原文未述**任何共用或隔離機制。文中只區分兩種加速型態：look-aside（把特定工作丟給加速器非同步處理，資料搬移會加延遲）與 inline（直接嵌在處理管線中）；並指出 Jetson 的 CPU 與 GPU 共用統一記憶體，可免去資料複製。
- 內容要點（兩個案例）：
  1. **即時神經接收機（NRX）**：符合 5G NR 標準的神經接收機，取代部分實體層訊號處理；用 Sionna 訓練、用 TensorRT 推論。圖 2 顯示：達到 BLER 0.1 所需的 SNR 取決於網路深度，也就是取決於推論延遲——即時限制直接決定模型能多大。
  2. **CUDA 加速 LDPC 解碼**：寫一個 CUDA LDPC 解碼器無縫接進 OAI；為避免 CPU–GPU 資料搬移延遲，特別最佳化 kernel 的快取行為；統一記憶體讓複製開銷大幅降低。
  - 另提供真實資料蒐集教學與 TensorRT 加速的 neural demapper 教學。

## 3. 實驗環境
- 硬體：NVIDIA Jetson AGX Orin；Ettus USRP B210（SDR 前端）；Quectel RM520N-GL 5G 模組（商用 UE）。
- 軟體：OpenAirInterface（5G NR）；NVIDIA Sionna（訓練）；TensorRT（推論）；CUDA。編排層未述。
- 推論工作負載：實體層內的神經接收機（每個 slot 都要在即時限制內完成）；具體延遲數值、期限、模型規模，本文未給（指向 Wiesmayr 等 arXiv 2409.02912 與 Cammerer 等 2023）。
- 訓練工作負載：離線，用 Sionna；是否在同一台 Jetson 上訓練、是否與 RAN 同時進行，**原文未述**。平台支援「蒐集實網資料供訓練」。
- 負載如何隨時間變化：原文未述。
- 對照基線：無。
- 指標與主要結果：無量化結果（只有圖 2 的定性結論：推論延遲預算越小，可用網路越淺，所需 SNR 越高）。
- 實測或模擬：實機展示。

## 4. 是否改模型／訓練（標記）
- 標記：【改模型結構或換模型】（NRX 的架構為即時推論而特別最佳化："The architecture has been carefully optimized to ensure real-time inference capabilities"）
- 程度說明：模型大小／深度是為了符合 slot 期限而裁的；這是模型設計層的事，與資源共用無關。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（照原樣：Jetson＋USRP＋商用模組）；中（只取軟體部分）
- 需要而我們有的：x86 主機、NVIDIA GPU、OAI 可開源取得、Sionna 與 TensorRT 可安裝。
- 需要而我們沒有的：Jetson AGX Orin（統一記憶體是這個平台的設計前提）；USRP B210；Quectel 5G 模組／SIM。
- 可行的替代方式與會損失什麼：
  - OAI 有純軟體的 RF 模擬模式（Weaver 與 Obiuwevwi 等的論文都用 RFSIM 不接無線電），理論上可把 Sionna RK 的 CUDA LDPC 解碼器或 TensorRT demapper 掛在 OAI RFSIM 上、跑在 A40。**但這個組合能否成立，本文沒有說**：Sionna RK 的外掛是為 ARM＋統一記憶體的 Jetson（以及後來的 DGX Spark——Weaver 即在 DGX Spark 上用它）寫的；在 x86＋獨立 GPU 上會多出 PCIe 資料複製，延遲特性不同，是否能在 slot 期限內完成未知，需查專案文件並實測。
  - 損失：就算跑得起來，延遲數字不能代表 Jetson 或 Aerial；沒有空中介面。
- 粗估工作量：若專案文件支援 x86，約 1–2 週可把 OAI RFSIM＋GPU LDPC 跑起來；若不支援，移植成本不明。

## 6. 對我們有用的地方
1. **共存類型**：同一顆（Jetson 的）GPU 上，RAN 實體層訊號處理（LDPC）與實體層內的 AI 推論（神經接收機）並存。這裡的 AI 推論**本身就是實體層的一部分**，天然受 slot 期限約束——是「RAN 用的 AI 模型推論有硬期限」最直接的例子，但論文沒有討論它與其他負載（尤其訓練）爭用 GPU 的問題。
2. **可引的論點**：即時限制決定模型大小（圖 2）——可支持「RAN AI 推論是延遲敏感負載」的前提。
3. **它是其他論文的基礎元件**：Weaver 的整個 RAN 側就是 OAI＋Sionna RK 的 GPU LDPC。若我們日後要一個「不需 Aerial、開源、GPU 上有 RAN 實體層工作」的對照情境，這是目前看到唯一開源的選項。
4. **與我們環境的差異要講清楚**：這是 Jetson 級（單晶片、統一記憶體）的平台（主持人總覽檔記載 Jetson 類裝置無 MPS／MIG；本文對此未述）；我們是資料中心級獨立 GPU。規格檔已註明我們沒有 Jetson。

## 7. 疑點與待確認
- 2 頁 demo，沒有任何延遲、吞吐、GPU 利用率數字；要量化資料得讀它指向的 NRX 論文（arXiv 2409.02912）與 NVIDIA 部落格。
- NRX 與 CUDA LDPC 是否同時啟用、同時在 GPU 上跑，原文是當成兩個獨立案例介紹，未說明並行情形。
- 「推論頻率」（每 slot 一次？）原文未明寫。
- x86＋獨立 GPU 的支援情形需查 https://nvlabs.github.io/sionna/rk/ （本次未查）。
