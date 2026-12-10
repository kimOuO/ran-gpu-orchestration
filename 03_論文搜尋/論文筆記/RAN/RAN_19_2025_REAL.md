# REAL（2025 arXiv）

## 0. 基本資料
- 完整標題：REAL: Reinforcement Learning-Enabled xApps for Experimental Closed-Loop Optimization in O-RAN with OSC RIC and srsRAN
- 作者／單位：Ryan Barker、Alireza Ebrahimi Dorcheh、Tolunay Seyfi、Fatemeh Afghah（Clemson University）
- 發表：arXiv 2502.00715v1，2025-02-02（cs.NI）；https://arxiv.org/abs/2502.00715 。未見會議資訊。
- 程式碼是否公開：未見連結（文中強調開源承諾與可重現，但 PDF 內沒有給儲存庫網址）
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2502.00715 （PDF 轉文字；Fig. 2 的 CDF 曲線讀不到，只讀內文敘述；全文沒有數值結果表）

## 1. 提出的問題
O-RAN 允許在 near-RT RIC 上跑 AI 型 xApp，但完整整合、即時的閉迴路最佳化實證很少。作者指出既有平台有兩個缺口：全堆疊整合規模小（UE 數少或侷限於模擬），以及多數框架靠離線訓練或部分控制迴路，無法即時適應。本篇主張線上訓練——RL 代理在訓練期間直接與 srsRAN 互動並即時拿到獎勵。
- 引文（Sec. II）："Real-time RLbased slicing: Many frameworks rely on offline training or partial control loops, deferring real-time decision-making and adaptability"
- 引文（Sec. II）："Unlike many frameworks that rely on offline training, which cannot capture real-time environmental feedback, our work emphasizes online training. In this approach, the RL agent interacts directly with the srsRAN simulator during training, receiving immediate rewards based on its resource allocation decisions."

## 2. 方法
- 核心想法：把 OSC near-RT RIC 與 srsRAN gNB 經 E2 介面接成閉迴路；xApp 內的 PPO 代理決定各切片（eMBB／URLLC／mMTC）的下行 PRB 配額，srsRAN 回報吞吐等 KPI，代理據此線上更新策略。GNU Radio 經 ZeroMQ 插在 srsUE 與 srsGNB 之間模擬通道（FSPL、單 tap 衰落、AWGN、Doppler）。
- 決策變數：切片層級的 PRB 配置（不是逐 UE）；切片內先均分，餘數給路徑損耗高的 UE。這是無線資源決策，不是運算資源決策。
- 決策訊號：狀態＝UE 類型、位元率或緩衝佔用、路徑損耗（來自 srsRAN 的 E2 指標）；KPI 每 500 ms 取樣。
- GPU 共用的底層手段：無。全文未提 GPU；環境跑在一台 PC 的 CPU 上（見第 3 節）。
- 演算法要點：
  - PPO（actor-critic，GAE、clipped surrogate loss）。網路大小、學習率等超參數原文未列。
  - 獎勵 R_t＝α_URLLC·r_URLLC + α_eMBB·r_eMBB + α_mMTC·r_mMTC；各子獎勵裁切在 [−1, 0]：URLLC 看平均延遲對目標（500 ms）、eMBB 看平均位元率對目標、mMTC 看收到位元組對預期。三個 α 皆為 1。
  - 訓練分兩階段：先以實驗量得的「PRB 數→通道吞吐」關係做預訓練（不跑流量模擬），再接入模擬器做線上訓練。
  - 每一步流程：產生新任務 → 組狀態 → PPO 選動作 → xApp 以 RC 訊息套用 PRB → UE 產生流量 → xApp 監看 KPI 寫入 JSON → 算獎勵存入 buffer → 到更新步時更新策略。

## 3. 實驗環境
- 硬體：一台 PC，虛擬化環境；"a 24-core, 32-thread Intel(R) Core(TM) i9-14900K CPU"（Sec. IV-B）。無 SDR、無 GPU 記載。
- 軟體：OSC near-RT RIC、srsRAN 5G（gNB＋srsUE，5G SA）、Open5GS 核心（Docker）、GNU Radio、ZeroMQ。
- 推論工作負載：xApp 的 PPO 策略推論，隨控制迴圈執行（KPI 取樣 500 ms）；沒有單獨量推論延遲，也沒有期限定義。
- 訓練工作負載：同一個 PPO 代理的線上訓練，與推論在同一個迴圈內交替；更新頻率、每次更新耗時、訓練總時長原文皆未述。
- RAN 負載：12 個 UE（URLLC 4、eMBB 4、mMTC 4），但因 ZeroMQ 飽和，同時只有 3 個在傳，分組輪替；未飽和通道總吞吐 28 Mbps。URLLC：2 Hz、10^5–3×10^5 B、延遲目標 500 ms；eMBB：位元率 2×10^5–4×10^5；mMTC：4 Hz、25×10^3–60×10^3 B。
- 負載如何隨時間變化：合成流量產生；UE 分組輪替；無 trace。
- 對照基線：DQN；Equal Allocation；Proportional Allocation；Pre-allocated Proportional；3GPP-PF（比例公平）。
- 指標與主要結果：只有定性敘述與 CDF 圖——PPO 在 URLLC 延遲、eMBB 位元率差、mMTC 位元組差的 CDF 上優於 DQN 與四個基線。原文未給任何數值（無表、無百分比）。
- 實測或模擬：軟體模擬的全堆疊（真的 RIC 與 srsRAN 軟體，但無線電以 ZeroMQ＋GNU Radio 模擬）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（就資源共用而言沒有任何機制）
- 程度說明：訓練與推論是同一個 xApp 行程內的同一個代理，未做任何資源控制或排程；線上訓練的計算成本被列為限制而非處理對象。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：32 核 CPU、125 GB RAM 足以跑 srsRAN＋Open5GS＋OSC RIC＋GNU Radio 的純軟體堆疊（原文也是單機 24 核）；全為開源軟體；不需要無線電硬體（ZeroMQ 模式）。
- 需要而我們沒有的：現成部署（我們目前沒有任何 RAN 軟體堆疊在跑，需從頭架）；作者的 xApp 與 E2 服務模型程式碼未見公開；PPO 超參數未列。
- 可行的替代方式與會損失什麼：
  - 完整重現：自架 OSC RIC＋srsRAN ZeroMQ，xApp 自寫。OSC RIC 與 srsRAN 的 E2 整合（RC 服務模型的 PRB 控制）是主要工程風險；原文也提到 attach 順序、ZeroMQ 飽和等坑。
  - 與我們主題相關的輕量版：不架 RAN，把 PPO 切片代理放在離線的吞吐模型（即原文的預訓練階段）上做線上訓練，把訓練與策略推論放到 GPU 上並量兩者共用時的延遲干擾。損失：沒有真的閉迴路與 E2 延遲，只剩「線上 RL 的訓練／推論計算特徵」。
- 粗估工作量：完整重現 2–4 週（架設與除錯為主）；輕量版約 1 週。

## 6. 對我們有用的地方
- 是「xApp 線上訓練」的實作案例，且作者自己把線上訓練的計算負擔寫成主要限制（原句見第 7 節），可引來支撐「RAN 模型線上訓練有不可忽略的運算成本」這個動機——但要註明它是 CPU 上、且沒有量化數字。
- 控制迴圈節奏（KPI 每 500 ms）可作為 xApp 類推論週期的一個實例；URLLC 切片的延遲目標 500 ms 是切片 QoS 目標，不是模型推論期限，引用時勿混淆。
- 提供一個反面對照：訓練與推論綁在同一行程、沒有資源隔離或排程——正是我們要處理的空白所在的典型做法。
- 差異：無 GPU、無共用機制、無運算資源量測。

## 7. 疑點與待確認
- (a) 共存的負載：xApp 內 PPO 的線上訓練與其策略推論，加上同一台 PC 上的 srsRAN、srsUE、Open5GS、GNU Radio（全在 CPU 上搶核）。訓練作業沒有被排程、准入或延後；它就是持續跑。
- (b) xApp 推論沒有被建模為有期限的負載；文中的延遲是 URLLC 資料封包延遲。
- (c) 運算資源模型：無（只說明硬體是 i9-14900K、ZeroMQ 受 CPU 限制）。是否用 GPU：原文完全未提 GPU，訓練在哪個裝置上執行未述；依行文（"the limited computational resources on one PC"、只列 CPU 型號）推斷為 CPU，但這是推斷不是原文陳述。決策方法＝PPO（對照 DQN）。
- (d) 評估＝軟體模擬全堆疊，合成流量。
- (e) 有。作者把線上訓練的計算負擔寫成限制與未來工作，但沒有提到 GPU，也沒有提到與推論共用加速器。照錄：
  - Sec. V-C（Algorithm 1 之後的段落）："One of the key advantages of using online training for PPO in this context is its ability to dynamically adapt to changing network conditions. ... However, this approach comes with a significant computational cost."
  - Sec. VII（Conclusion）："One key limitation is the high computational demand of PPO, particularly in online training scenarios where policies must dynamically adapt to real-time network variations. This contrasts with offline training methods that rely on pre-collected datasets, reducing computational overhead but limiting adaptability."
  - Sec. VII："Future research should explore hybrid approaches combining online and offline RL training to mitigate computational burdens while preserving adaptability."
  - Sec. IV-B："the limited computational resources on one PC would propose a limitation." 以及 "It is worth noting that more CPU cores would likely improve performance."（後者談的是 ZeroMQ／UE 數的瓶頸）
- 「significant computational cost」完全沒有量化：沒有 CPU 使用率、每次更新耗時、收斂所需步數或訓練總時長。
- 結果只有 CDF 圖與定性描述，無法引用具體改善幅度。
- 標題與摘要稱 "Experimental"，但無線電為模擬（ZeroMQ），同時只能 3 個 UE 傳輸。
- 預訓練用的「PRB→吞吐」資料如何蒐集、量多大，原文未述。
