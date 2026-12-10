# InterfO-RAN（2025 ACM MobiHoc）

## 0. 基本資料
- 完整標題：InterfO-RAN: Real-Time In-band Cellular Uplink Interference Detection with GPU-Accelerated dApps
- 作者／單位：Neagin Neasamoni Santhi, Davide Villa, Michele Polese, Tommaso Melodia／Institute for the Wireless Internet of Things, Northeastern University
- 發表：ACM MobiHoc 2025（2025-10-27–30，Houston），10 頁；DOI 10.1145/3704413.3764454；arXiv 2507.23177v2（2025-09-24）；https://arxiv.org/abs/2507.23177
- 程式碼是否公開：未見（本文未給倉庫；同組後續的 dApp 框架論文 arXiv 2512.06493 有開源，見另一份筆記）
- 核對程度：✓ 讀過全文（作者接受版，正文到結論；結論最後幾行與參考文獻未讀完）；讀取來源 https://arxiv.org/pdf/2507.23177 。圖 9–12 的曲線只讀到正文敘述的數字。

## 1. 提出的問題
- 超密集 5G 網路靠頻譜重用提高容量，鄰近 cell 的 UE 會在同頻段對服務 gNB 的上行造成干擾；這種干擾不可預測、變化快於一個 subframe，會讓 SINR 下降、扭曲 RSRP／RSSI，進而影響排程與 HARQ。
- 既有研究多半只在模擬中預測干擾，很少在次毫秒尺度、真實測試床上做。
- 需要「即時」偵測，結果才來得及給協定堆疊用。
- 引文（§1）："These conditions are often unknown apriori (e.g., at scheduling time), and can vary on timescales faster than a subframe (i.e., sub-ms). This calls for real-time interference detection to enable a prompt reaction across the protocol stack."
- 引文（Abstract）："InterfO-RAN represents the first O-RAN dApp accelerated on Graphics Processing Unit (GPU), coexisting with the 5G NR physical layer processing of NVIDIA Aerial."

## 2. 方法
- 核心想法：把一個 CNN 做成 O-RAN dApp，直接嵌在 NVIDIA Aerial 的 high-PHY 裡，吃 PUSCH 的原始 I/Q 與幾個 KPM，輸出「有無干擾」的二元判斷；用實體層沒用完的 GPU 餘裕來跑。
- 決策變數：無排程器。設計上的選擇是推論放在哪、何時跑、用什麼執行引擎。
- 決策訊號：不適用。
- GPU 共用的底層手段：**沒有任何隔離機制**（未用 MPS 切分／MIG／Green Context）。推論以 cuPHY 內的自訂 API `CuPhyInferCuDnn()` 實作，掛在 PUSCH 的 CUDA graph 之後當後處理，由 cuPHY driver 丟到一條新起的獨立 CPU 執行緒（綁專用隔離核心），再呼叫 ONNX Runtime 的 `Session.Run()`，執行提供者選 TensorRT。也就是**推論與實體層在同一個行程、同一張 GPU 上直接並行**，靠「排在 PUSCH 管線之後」與「實體層最多只用 50% GPU」來避免互擾。
- 演算法／實作要點：
  1. 輸入：PUSCH 的等化前 I/Q（14 × 3276 × 2，float16）＋RSSI、RSRP、SINR、MCS index、MCS table index、CB 錯誤數、CB 總數；每個上行傳輸區塊約 183,484 bytes，輸入直接留在 GPU 記憶體不搬移。
  2. 模型：由 VGG16 縮減而來——兩個卷積區塊（各兩層 Conv2D，128 與 256 個 3×3 濾波器，ReLU）＋2×2 MaxPooling，展平後與標量特徵串接，接 Dense＋softmax。
  3. **暖機問題**：ORT 第一次 `Session.Run()` 要配置記憶體、最佳化圖、設定執行提供者，CUDA 要 1.25 s、TensorRT 要 9.65 s，與上行 slot 的時序衝突。解法：在 cuBB 初始化階段、基地台上線前，先用假資料跑一次推論，之後重用已初始化的 session。
  4. 資料蒐集模式：每 10 個上行 slot 取一筆，非同步從 GPU 搬到 CPU 寫 HDF5，另開 detached 執行緒避免干擾 PUSCH。
  5. 訓練：離線，TensorFlow；用自訂資料產生器分批載入避免 GPU 記憶體爆掉；遷移學習（以 ISEC 大樓資料訓練基礎模型，凍結第一區塊，用 EXP 大樓資料微調）。

## 3. 實驗環境
- 硬體：X5G 測試床（Northeastern 大學 EXP 大樓整層）。RAN 伺服器為 Gigabyte E251-U70，24 核 Intel Xeon Gold、96 GB RAM、Broadcom PCI switch、**NVIDIA A100**、Mellanox ConnectX-6 Dx NIC；Foxconn O-RU（n78）；COTS UE（OnePlus、iPhone、Samsung、Sierra 模組）。
- 軟體：DU-Low＝NVIDIA Aerial SDK（cuBB／cuPHY）；CU 與 DU-High＝OAI；核心網 Open5GS 等；O-RAN SC near-RT RIC；全部跑在 Docker 容器。合成資料用 Aerial 的 nr_sim（擴充 MATLAB 5G Toolbox）。
- 推論工作負載：干擾偵測 CNN。**推論頻率**：作為 PUSCH 管線之後的後處理步驟執行，即有 PUSCH 的上行 slot 就跑（"This validation phase is a post-processing step always executed after the PUSCH pipeline"）；slot 長 500 μs。**期限**：設計目標是「不到一毫秒（一個 5G NR subframe）內回傳結果」（"the CNN needs to return results in less than a millisecond"）。沒有機制保證，只是量測顯示達成。
- 訓練工作負載：離線。超過 700 萬個 NR 上行 slot 的實測資料＋MATLAB 合成資料；訓練／測試 8 種 CNN 組態（兩種濾波器數 × 四種 batch size）。訓練在哪台機器、是否與 RAN 同卡：**原文未述**。
- 負載如何隨時間變化：UE 用 iPerf 產生上行流量，分 No Traffic 與 High Traffic 兩級。
- 對照基線：無遷移學習的模型；CPU／CUDA／TensorRT 三種執行提供者。
- 指標與主要結果（數字照原文）：
  - 執行提供者（獨立 ORT，Table 1）：CPU（24 核 Xeon Gold）30.354 ms；CUDA 3.675 ms；TensorRT 0.524 ms（A100）。
  - dApp 內平均推論時間（Table 3）：{[64,128]} 401.8 μs；{[128,256]} 621.6 μs。摘要稱「650 μs 以內、精度超過 91%」。
  - 選定模型 {[128,256], 32}：熟悉環境 96.12% 精度；未見環境 91.33%。
  - **GPU 爭用的觀察**："We observe fluctuations during high-traffic scenarios, when InterfO-RAN performs more frequent inferences, likely due to the increased number of operations and contention for GPU resources."（高流量時推論時間起伏，作者推測是運算增多與 GPU 資源爭用。）
  - GPU 利用率與功耗（A100）：暖機階段利用率衝到 21.2%（無 dApp 時 3.3%）、功耗 82.73 W（對 61.79 W）；High Traffic 時功耗 63.83 W → 66.13 W，標準差 0.67 → 1.77。
  - 設計依據："the typical execution of the PHY layer in cuBB utilizes at most 50% of the GPU resources"。
- 實測或模擬：實測（商用 O-RU 與手機的空中介面）＋合成資料輔助訓練。

## 4. 是否改模型／訓練（標記）
- 標記：【改模型結構或換模型】【改推論端（解析度、批次、提早退出…）】
- 程度說明：模型是為了次毫秒推論而從 VGG16 砍到兩個區塊、並比較兩種寬度（小的省 220 μs）；推論端選 TensorRT 並加暖機。另需改 Aerial cuPHY（加自訂 API、OrtCtx 類別、在 CB-CRC kernel 內多算兩個變數）。訓練流程不涉及資源共用。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（系統整體）；低（CNN 推論延遲在不同執行引擎下的量測）
- 需要而我們有的：GPU、ONNX Runtime／TensorRT 可安裝、可照文中描述重建 CNN。
- 需要而我們沒有的：NVIDIA Aerial（cuBB）與其原始碼修改權；A100；Foxconn O-RU、前傳網路、COTS UE；X5G 的 700 萬 slot 資料集（未見公開）；Aerial nr_sim／MATLAB 5G Toolbox。
- 可行的替代方式與會損失什麼：
  - 用隨機或 Sionna 產生的 I/Q 張量（14×3276×2）餵同架構 CNN，在 A40 上量 CPU／CUDA／TensorRT 延遲與暖機時間——可重現 Table 1、Table 3 的型態。損失：沒有實體層同卡，量不到「高流量時推論時間起伏」這個爭用現象；精度無從比。
  - 若要重現爭用現象，需要一個同卡的週期性 GPU 負載來扮演實體層（例如 Aerial cuPHY test vector 重播，見 Beaver 筆記）。
- 粗估工作量：延遲量測 2–3 天。

## 6. 對我們有用的地方
1. **共存類型**：RAN 實體層（Aerial 全 PHY）vs **RAN 用的 AI 模型推論**（實體層 dApp）。訓練在線外。這是清單中最清楚的一篇「RAN AI 推論與實體層同卡、且推論有次毫秒時間要求」的實作。
2. **推論被當成有期限的負載，但沒有被保護**：期限（<1 ms）是設計目標，達成靠模型夠小＋排在 PUSCH 之後；作者自己觀察到高流量時推論時間因 GPU 爭用而起伏，卻沒有任何機制處理。這句引文可直接支持「RAN AI 推論會受同卡負載干擾，而現有實作沒有編排」。
3. **可引數字**：同一模型在 CPU 30 ms、CUDA 3.7 ms、TensorRT 0.52 ms——說明這類 RAN 模型不上 GPU 就進不了期限，回應「推論不是瓶頸、不需 GPU」（Obiuwevwi 等）的反論。暖機 1.25 s／9.65 s 也是「模型上線／換版本」成本的具體數字。
4. **「實體層最多用 50% GPU」**（A100、X5G 規模）與 Beaver（H200 上 20 cell 約 60% SM 吞吐）、Weaver（40–85% 閒置）一起，構成「RAN 站 GPU 有餘裕」的多來源佐證。
5. 再訓練的動機有了實例：模型需要針對站點微調（遷移學習後未見環境精度 91.33% vs 熟悉環境 96.12%）——站點別的再訓練是合理需求，但本文在線外做。

## 7. 疑點與待確認
- 推論是否「每個含 PUSCH 的上行 slot 都跑」是依文意推斷（post-processing step always executed after the PUSCH pipeline）；確切頻率未以數字給出。
- 「GPU 爭用」只是作者的推測用語（"likely due to"），沒有分離實驗。
- 利用率 3.3%／21.2% 是 nvidia-smi 類的粗指標，且只在單 UE 規模；與「PHY 最多用 50%」的說法出自不同情境。
- 加入 dApp 後實體層本身的延遲／錯誤率有無變化，只以功耗與利用率間接說明（"without straining RAN operations"），未見 PUSCH 處理延遲的對照數字。
- 結論末段與未來工作未讀完；偵測到干擾後的緩解動作列為未來工作。
