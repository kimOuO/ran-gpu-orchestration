# Concordia（2021 ACM SIGCOMM）

> 更正註記（11-26）：Concordia 沒有寫「1 ms 期限」；它寫的是次毫秒等級的任務要求，實驗用的處理期限是 1.5 ms 與 2 ms。「1 ms」是 YinYangRAN 引用 Concordia 時自己的說法，引用時不要把 1 ms 歸給本篇。依據 `核對_1124_A_基地台類.md` [26] 與「不一致之處」第 2 點。本註記以下的筆記內文沒有改。

> 早於 2023，因為是「預測式共用運算資源、保護 RAN 期限」的先例而收錄。共用的是 **CPU**，不是 GPU。

## 0. 基本資料
- 完整標題：Concordia: Teaching the 5G vRAN to Share Compute
- 作者／單位：Xenofon Foukas, Bozidar Radunovic／Microsoft（Cambridge, UK）
- 發表：ACM SIGCOMM 2021（2021-08-23–27，線上），頁 580–596，共 17 頁；DOI 10.1145/3452296.3472894
- 程式碼是否公開：未見（建在 Intel FlexRAN v20.02 上；FlexRAN 為授權軟體）
- 核對程度：◐ 讀過摘要、§1 導論全文、§6 實驗設定與主要結果段落；§2–§5（背景、排程器、預測器、實作）與 §6.3 以後、附錄是以關鍵字抽讀，未逐段讀完。讀取來源：https://cs538.github.io/readings/foukas21.pdf （課程閱讀頁的全文 PDF；Microsoft Research 官方連結回 403）。圖表數值只讀得到正文敘述。

## 1. 提出的問題
- vRAN 把多個 cell 的基頻處理放在通用伺服器上的 CPU 核心池。即使做了 RAN pooling，仍有一半以上的 CPU 週期閒置（照尖峰流量配置；3 個 cell 的量測中，每 slot 流量 99 百分位是中位數的 10 倍以上）。
- 想把閒置核心給其他盡力而為的負載（導論列舉：邊緣的 ML 訓練與分類、內容快取、核心網與管理功能）。但 vRAN 任務期限是數十到數百微秒，且要 99.999% 達標。
- 既有共置方案的尾延遲不夠低；能做到微秒級控制的又要求特殊 OS 或 API，不相容一般容器。所以業界實務是讓 RAN 獨佔核心，浪費閒置週期。
- 引文（Abstract）："vRAN tasks have sub-millisecond latency requirements that have to be met 99.999% of times."
- 引文（§1）："a standard practice is to isolate the RAN from other workloads as much as possible by dedicating cores (c.f. [21, 74]) and effectively waste idle CPU cycles."

## 2. 方法
- 核心想法：vRAN 訊號處理任務的最壞執行時間（WCET）其實可以**依輸入參數預測**得很準。排程器拿預測值，算出下一個 slot 最少要幾顆核心才能在期限內做完，其餘核心放給 OS 跑別的負載；每 20 μs 重算一次，快過流量變化，也補償 Linux 的排程延遲。
- 決策變數：每個時刻保留給 vRAN 池的 CPU 核心數（其餘讓出）。
- 決策訊號：每個 RAN 任務的 WCET 預測（輸入特徵＝該 TTI 的 vRAN 狀態：活躍使用者數、MCS、傳輸區塊大小、層數、核心數、SNR 等數十個參數）；屬「離線剖析建模＋線上更新的執行時間預測」。
- 共用的底層手段：Linux 使用者空間的期限排程器（借用混合關鍵度系統的概念）。vRAN 工作執行緒設成最高即時優先權，其他負載只在 vRAN 執行緒主動 yield 時才能用同一顆核心；排程器用核心 id 的 bitmap 通知工作執行緒讓出核心。不需特殊 OS，其他負載是一般容器。**與 GPU 無關**。
- 演算法要點：
  1. **離線**：vRAN 單獨跑，蒐集每 TTI 的狀態與各任務執行時間（實作中取 500K 筆合成負載樣本）。對每個任務做特徵選擇（相關性挑 N 個＋backward elimination 挑 M 個＋領域知識手選），訓練一棵 **quantile decision tree**，把樣本分到葉節點使各葉內執行時間變異最小。
  2. **預測**：給定當前特徵，落到某葉，取該葉樣本的最大值當 WCET。
  3. **線上**：樹結構不變，每個葉掛一個 ring buffer，用共置負載存在時實際量到的執行時間替換離線樣本——以此吸收快取干擾等造成的變慢，不必重訓樹。每個 TTI（0.5–1 ms）更新。
  4. **排程**：把一個 slot 的任務視為有期限的平行 DAG，用 [61] 的聯邦排程式演算法由最長路徑與總工作量算出所需核心數；若進度落後進入 critical stage，就把所有核心收回給 RAN、趕走盡力而為負載。
- 實作量：預測器約 6K 行最佳化 C 碼（由 Python 腳本自動產生），排程器約 2K 行 C，整合在 FlexRAN 的 timer thread 上、獨佔一顆核心。

## 3. 實驗環境
- 硬體：48 核伺服器（Intel Xeon Platinum 8168 @ 2.7 GHz），vRAN 放在第一個 NUMA 節點；Ubuntu 18.04、low-latency kernel、關超執行緒、關省電、huge pages。預設給 vRAN 池 8 顆核心。另有一節加 FPGA LDPC 加速卡做延伸實驗（未細讀）。**未見 O-RU 與真 UE**。
- 軟體：Intel FlexRAN v20.02 的 5G 訊號處理鏈；共置負載跑在容器裡。編排層原文未述。
- RAN 流量來源：模擬 trace。"As real-world 5G deployments are still at an early stage, we do not have access to realistic traffic patterns from real 5G cells and therefore we rely on emulated traces." 以真實 5G 無線樣本組合（不同使用者數、MCS、TB 大小、MIMO 層數），起伏樣態取自 §2.2 的 LTE trace，流量放大到 5G 量級（>10×）。兩種 cell 組態：20 MHz × 7 cell、100 MHz × 2 cell。
- 推論工作負載：無專門的推論負載。
- 共置（盡力而為）負載：Redis（8 容器）、Nginx（5 容器）、TPCC（MySQL）、**MLPerf（訓練 ResNet-50 v1.5，ImageNet 1K）**、Mix（上述隨機開關，間隔 10–70 秒）。所以 **ML 訓練在這裡是 CPU 上的盡力而為填空負載之一**。
- 負載如何隨時間變化：每個 cell 一條獨立的模擬 trace；流量負載由低掃到 Table 2 的尖峰。
- 對照基線：FlexRAN 原生排程器（佇列有任務就多拿核心、空了就放）；§6.3 另比較其他排程器與其他 WCET 預測法（未細讀）。
- 指標與主要結果（數字照原文）：
  - 低流量時可回收超過 70% 的 CPU 核心（20 MHz 與 100 MHz 皆然）；在允許的最大平均負載下分別降到 0% 與 38%。
  - 100 MHz、低流量（回收 83.3% 核心）時，共置負載達到「無 vRAN 理想值」的比例：TPCC 72%、Redis 76.6%、Nginx 82.2%、MLPerf 78%。
  - 全程對 vRAN 池 TTI 處理延遲維持 99.999% 可靠度；15 分鐘實驗（3.6×10⁶–6.3×10⁶ 次排程事件）與 8 小時混合負載實驗（1.152×10⁸–2.016×10⁸ 次）結果一致。
  - 排程器每 20 μs 跑一次。
- 實測或模擬：實測（真的 FlexRAN 訊號處理在真 CPU 上跑），流量為模擬 trace 灌入。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：共置負載（含 MLPerf 訓練）是未修改的容器，隨時可被 vRAN 搶占（靠 OS 的即時優先權）。改的是 vRAN 池的排程框架（FlexRAN 內約 2K＋6K 行）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高（照原樣）；低（只借預測器方法）
- 需要而我們有的：32 核 x86 主機、Linux、容器、ResNet-50／ImageNet 等公開訓練負載。
- 需要而我們沒有的：Intel FlexRAN v20.02（需授權）；5G 無線樣本與 LTE 流量 trace；low-latency kernel 與核心隔離的主機調校（會影響同機上的 Kubernetes，等於要動整台機器的設定）；Concordia 程式碼。
- 可行的替代方式與會損失什麼：
  - 用開源 OAI／srsRAN 的 CPU 實體層代替 FlexRAN：可行但任務切分與執行緒模型不同，等於重新設計；且與我們的 GPU 主題距離遠。
  - **只借方法**：quantile decision tree＋葉節點 ring buffer 線上更新，直接搬到我們的問題上——預測「在某共置狀態下，一次推論（或一個訓練 step）的高百分位延遲」。這只需要我們自己的量測資料，幾天可做。
- 粗估工作量：照原樣重現不建議（數月且需授權軟體）。借預測器：3–5 天（特徵選擇＋樹＋線上更新＋與現有預測法比較）。

## 6. 對我們有用的地方
1. **預測式共用的先例與論述模板**：「受保護方的資源需求可由可觀測的輸入參數預測 → 只保留最少資源 → 其餘讓出」。後來的 YinYangRAN、Eunoia、Beaver 在 GPU 上都沿這條線；Weaver 則反對預測。我們的方法若走預測路線，Concordia 是該引的源頭。
2. **預測高分位而不是平均、並且線上修正干擾**：離線在隔離環境建樹、線上只換葉內樣本來吸收共置造成的變慢。這正好對應我們「隔離剖析在共置時失準」的問題，是可直接試的輕量修正法。
3. **共存類型**：RAN 實體層（CPU）vs 一般負載；ML 訓練（MLPerf）是盡力而為的一種。**RAN 用的 AI 模型不在場**。
4. **可引數字**：vRAN 閒置 CPU >50%；回收 >70%；共置負載達理想值的 72%–82%（因快取污染、搶占、排程延遲而打折）；99.999% 可靠度以 10⁸ 量級事件驗證——可對照後續 GPU 論文多半只驗到 10⁴–10⁵ 個 slot。
5. Weaver 引它來說明「CPU 上靠執行緒搶占與遷移的做法無法直接搬到 GPU」，這句可用來解釋為何 GPU 上需要不同手段。

## 7. 疑點與待確認
- §3–§5 與 §6.3 之後未逐段讀；排程演算法細節（引自 [61] 的 Table 3）、特徵清單、與其他 WCET 預測法的比較數字，引用前須回原文。
- 線上更新用「葉內樣本最大值」當 WCET，ring buffer 長度與冷啟動行為未讀到。
- 流量是由 LTE 樣態放大的模擬 trace，作者自己承認與真實 5G 可能不符。
- 「LDPC acceleration」一節（章節編號未確認）顯示作者考慮過硬體加速器，但 GPU 上的共用列為未來工作（"We plan to extend Concordia to..." 一句未讀全）。
