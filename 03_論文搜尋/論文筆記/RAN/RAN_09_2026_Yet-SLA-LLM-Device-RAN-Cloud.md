# Yet-SLA-LLM-Device-RAN-Cloud（2026 INFOCOM Workshops）

## 0. 基本資料
- 完整標題：SLA-Aware Distributed LLM Inference Across Device-RAN-Cloud
- 作者／單位：Hariz Yet、Nguyen Thanh Tam（前兩位同等貢獻）、Mao V. Ngo、Lim Yi Shen、Lin Wei、Jihong Park、Binbin Chen、Tony Q. S. Quek（Singapore University of Technology and Design, FCCLab；與 Red Hat 合作）
- 發表：IEEE INFOCOM Workshops 2026（6G AI-RAN 2026，東京；原文首頁註記 "Accepted to"）；arXiv 2602.23722v1，2026-02-27；https://arxiv.org/abs/2602.23722 。檔名取 arXiv 首版年月 2026-02（會議月份原文未載）。
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2602.23722 （PDF 轉文字；Table IV–VI 已逐列對照，Fig. 2–3 只讀圖說與內文）

## 1. 提出的問題
具身 AI（機器人感知—推理—行動迴圈）需要次秒級推論。純裝置端受功耗與散熱限制，純雲端受傳輸延遲變動影響；AI-RAN 讓推論可放在裝置、RAN 邊緣或雲端，但把 LLM／VLM 推論與 DU 基頻處理放在同一批 GPU 上，若沒有強隔離就可能破壞即時期限。作者認為既有 AI-RAN 系統偏重架構或控制，缺少可重複的實測證據來回答兩件事：嚴格次秒 SLA 在三層上的可行性，以及硬隔離是否能在並發 AI 負載下保住 DU 的時序健康。
- 引文（Sec. I）："co-locating large language model (LLM) / vision-language model (VLM) inference with distributed unit (DU) baseband processing on shared graphics processing units (GPUs) risks violating real-time deadlines without strong isolation."
- 引文（Sec. I, Gap）："Prior AI-RAN systems emphasize architecture or control, but offer limited repeatable evidence on strict sub-second Hit@L across device/RAN-edge/cloud and on whether hard GPU isolation preserves DU timing-health proxies under concurrent AI load."

## 2. 方法
- 核心想法：量測研究，不提出新的編排器。原文："We do not implement or evaluate an online orchestrator in this paper."（Sec. II-B）用固定、保守的基線策略保持可重複：依 SLA 預算選模型變體 → 在選定的層執行 → 把推論 pod 釘在預先定義的 MIG slice。
- 決策變數：固定策略下沒有線上決策。可變的實驗因子＝執行層（裝置／邊緣／雲）、模型變體（3B／7B × FP16／AWQ／W4A16／W8A8）、並發數 N。
- 決策訊號：無線上訊號。作者提出 TTFT 可作為卡頓／排隊的代理訊號，適合將來的近即時控制。
- GPU 共用的底層手段：NVIDIA MIG（透過 NVIDIA GPU Operator）。每張 GH200 GPU（96 GB）的切法：兩個節點 2×1g.12GB + 1×2g.24GB + 1×3g.48GB；第三個節點 2×3g.48GB，其中一個 3g.48GB 保留給 Aerial low O-DU。Aerial 與推論不共用任何 MIG 實例；全程不重切。Kubernetes device plugin 讓每個 pod 獨占一個 slice；以 PriorityClass 實作層級優先權（Premium 釘在保留 slice，Medium／Basic 共用機會性 slice 並可被搶占）。
- 演算法要點（實為實驗設計）：
  - SLA 三級：Premium L_P=0.5 s（保留 MIG slice、可搶占低級）、Medium L_M=1.0 s（機會性、用量化變體）、Basic ≥1.0 s（盡力而為、退到裝置或雲）。
  - 指標 Hit@L＝端到端延遲 ≤ L 的請求比例；TTFT＝送出請求到客戶端看到第一個回應位元組。
  - RAN 壓力：N∈{1,5,10,15,20} 個並發推論行程＋iperf 打滿下行；另有 N=0 基線；比較同節點（MIG 隔離）與不同節點兩種放置。
  - 明確說明不做「無 MIG 共置」基線的原因（見第 7 節）。

## 3. 實驗環境
- 硬體：邊緣層 3 台 GH200（Red Hat OpenShift）；RU 經 Split 7.2x 前傳連接、PTP 同步；裝置層 Jetson Orin NX；雲層 AWS Mumbai p5.4xlarge（H100）。
- 軟體：OAI O-CU／O-DU＋NVIDIA Aerial 5G low O-DU；本地分流 dUPF；FlexRIC near-RT RIC＋xApp 把 KPI 存入 TimescaleDB；Prometheus／Grafana；推論服務 vLLM。
- 推論工作負載：Qwen2.5-VL 3B／7B，四種格式；任務為人形機器人（Unitree G1）第一人稱影像 → 離散導航指令 {FORWARD, LEFT, RIGHT, STOP}；2.5 分鐘影片以固定 0.5 s 間隔重播，每輪約 300 個請求，每組態 3 輪（每格 n=903）。SLO 0.5 s／1.0 s。
- 訓練工作負載：無。
- RAN 負載：iperf 打滿下行（目標 200 Mb/s）。
- 負載如何隨時間變化：固定節奏重播；並發數階梯。無日週期。
- 對照基線：三層互比；同節點 vs 不同節點放置；N=0 無推論基線。
- 指標與主要結果（照 Table IV–VI）：
  - 裝置層：3B 變體 E2E 約 4651–5385 ms，Hit@0.5／@1.0 皆 0.0%；Jetson 功耗 CPU 6–8 W、GPU 11–16 W。
  - 邊緣層 Hit@0.5／@1.0：3B-FP16 73.9／100.0（E2E 490±35 ms）；3B-AWQ 98.3／100.0（391±29）；3B-W4A16 97.5／100.0；3B-W8A8 97.1／100.0；7B-FP16 0.0／100.0（608±48）；7B-AWQ 99.0／100.0（402±25）；7B-W4A16 49.3／99.8；7B-W8A8 62.9／99.9。邊緣 RTT 約 20 ms。
  - 雲層：Hit@0.5 最高 32.9%（7B-AWQ），Hit@1.0 全部 100%；RTT 約 84 ms。
  - RAN 側（同節點、MIG 隔離，N=0→20）：下行吞吐平均約 198–200 Mb/s；jitter 中位數約 0.098–0.121 ms；封包遺失平均約 0.04–0.88%；SlotInd 速率中位數約 2000 s⁻¹、P01 ≥ 1998.9；U-plane On-time 中位數 99.984%、P05 ≥ 99.954%。
  - 同節點 vs 不同節點：BLER95 與 HARQ 成功率皆無系統性劣化（同節點 BLER95 2.79–6.90%、不同節點 1.18–8.27%）。
- 實測或模擬：實測（5G SA AI-RAN 測試床）。

## 4. 是否改模型／訓練（標記）
- 標記：【改推論端（解析度、批次、提早退出…）】【改模型結構或換模型】
- 程度說明：改的是推論端的模型變體選擇（參數量 3B／7B 與量化格式）；用現成量化權重，不重訓。無訓練。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（原樣：RAN 共置＋MIG）；只做「推論變體 × 期限命中率」為低；用 MPS 補做其缺的軟性共用基線為中
- 需要而我們有的：A40（可跑 Qwen2.5-VL 3B／7B 各量化格式）、vLLM、Kubernetes。
- 需要而我們沒有的：MIG；GH200；Aerial／OAI 與 RU（無法量 SlotInd、U-plane on-time、BLER）；Jetson；雲端 H100 與 WAN 路徑；機器人影片 trace（未公開）。
- 可行的替代方式與會損失什麼：
  - 單做邊緣層的 Hit@L：用任一公開第一人稱影片，以 0.5 s 間隔重播，A40 上跑各變體。損失：無 5G 空口與 RTT 成分、硬體不同，數字不可直接比。
  - 更有價值的是補它明說沒做的那個基線：在 A40 上用 MPS／分時做「軟性共用」，以我們的波束預測／通道估測推論作為有期限的 RAN 側負載代理，另一側放 VLM 推論或訓練作業。損失：沒有真的 DU，時序健康只能用推論延遲代理。
- 粗估工作量：Hit@L 部分 2–3 天；MPS 軟性共用對照約 1 週。

## 6. 對我們有用的地方
- 是目前讀到的少數「真 RAN 堆疊（Aerial＋OAI）＋AI 推論共置」實測，可引為硬隔離（MIG）下共置安全的證據，也可引其量測方法（SlotInd 速率、U-plane on-time 作為 DU 時序健康代理）。
- 它明說沒有做 MPS／分時的軟性共用基線，並把「硬隔離 vs 軟性多工」點名為相關比較——我們的 A40（無 MIG、只有 MPS／分時）正落在它沒量的那一側。
- Hit@L（期限命中率）與 TTFT 當卡頓訊號的作法可直接沿用到我們的推論違反率指標。
- SLA 分級＋PriorityClass 搶占的寫法可對應我們的推論地板與第三層搶占。
- 差異：AI 負載是使用者面的 VLM 推論，沒有訓練；MIG 全程固定不重切；沒有線上編排。

## 7. 疑點與待確認
- (a) 共存的負載＝5G 基頻（Aerial low O-DU，獨占一個 3g.48GB slice）＋VLM 推論（其他 slice）。訓練／重訓不存在，自然不是被排程、准入或延後的對象。未來工作提到的是推論的准入控制："Future work should test additional traces/WAN routes and add admission control that bounds per-slice queueing."（Sec. VI）
- (b) 有期限的是使用者面 VLM 推論（0.5 s／1.0 s）與 DU 基頻時序；RAN 自己用的 AI 模型（xApp 等）推論不是負載——xApp 在此只負責存 KPI。
- (c) 資源模型＝GPU 的固定 MIG slice；無最佳化／學習式決策（固定策略）。
- (e) 未見把「RAN AI 模型的線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題的句子（全文無訓練）。與我們方法選擇直接相關的是 Sec. V-A 關於軟性共用的段落，照錄：
  - "A practical “no-isolation” baseline would therefore require enabling GPU oversubscription (CUDA Multi-Process Service (MPS) or CUDA time-slicing), which multiplexes a GPU across pods without hardware memory/fault isolation. From an O-Cloud deployment perspective, the relevant comparison is hard isolation (MIG) versus soft multiplexing (MPS/time-slicing). Prior work reports that conventional GPU sharing can destabilize virtualized RAN (vRAN) timing under contention, motivating hard isolation for production co-location [8]."
- Table II 把邊緣層寫成「3× GH200 ... NVIDIA H100」，GH200 的 GPU 為 H100 級 96 GB；每台幾張 GPU 原文未明述。
- 7B-AWQ（402 ms）比 3B-FP16（490 ms）快、3B-AWQ E2E 在裝置端反而比 FP16 慢，顯示延遲受 slice 大小與格式交互影響；各變體釘在哪個 slice 原文只說 "inference pinned by variant"，未列對照表。
- N 個並發推論客戶端是否都打在同一個 slice、推論自身的 Hit@L 在 N 增加時如何變化，表中未給（Table V–VI 只給 RAN 側）。
- 同節點 BLER95 在 N=1、5、15 時高於 N=0（5.56／6.69／6.90 vs 2.79），作者判為無系統性劣化；樣本為每條件 3 輪。
