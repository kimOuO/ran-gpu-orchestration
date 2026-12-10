# Weaver（2026 arXiv）

> 更正註記（11-26）：(1) 本筆記把快速降階寫成「本 slot 配 0 PRB 就快速降階」，不夠精確——原文演算法 1 另有 `HIGH_TIER_CAP` 的兩個條件且只降一階，而該常數在讀到的範圍內沒有給值；(2) 本筆記的「步驟 3」是自己的編號，原文的標號是步驟 (b)；(3) 本篇是 arXiv v1 預印本，未經同儕審查；原文的核心是 MAC 排程器把需求削平，降階遲滯只是其中一部分。依據 `核對_1126_對照重現程度稽核_第一層.md` 第二節與五.4。本註記以下的筆記內文沒有改。

## 0. 基本資料
- 完整標題：WEAVER: A System for AI-RAN Compute Sharing with Foundation Model Training
- 作者／單位：Leyang Xue*, Tianxin Wang*, Xin Zhe Khooi*, Jiaxun Yang, Dheeraj Mahendiran, Yufeng Xia, Mun Choon Chan, Myungjin Lee, Mahesh K. Marina（*同等貢獻）／University of Edinburgh、National University of Singapore、Cisco Research
- 發表：arXiv 2609.35276v1 [cs.DC]，2026-09-28；https://arxiv.org/abs/2609.35276 （原文未標示會議）
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（正文＋附錄 A–F＋演算法 1）；讀取來源 https://arxiv.org/pdf/2609.35276 （PDF 轉文字；多張表格轉文字後欄位錯位，Table 2、3、6、7、8 的逐格對應部分無法還原，以下只引正文明寫的數字）

## 1. 提出的問題
- AI-RAN 會在基地台站點放 GPU，而 RAN 的 GPU 用量隨流量起伏、又照尖峰配置，所以大部分時間閒置。作者想把這些閒置算力拿去做**基礎模型（FM）訓練**——與 RAN 無關的外來負載。
- 三個難點：(1) 沒有人量過 GPU 加速 RAN 上到底剩多少算力、剩在哪個維度；(2) RAN 流量在微觀尺度很突發，直接把起伏暴露給訓練會讓可用算力很難用；(3) 剩餘算力跨站點、跨時間不均勻，分散式訓練會被落後者拖住。
- 既有做法（YinYangRAN 用 MPS、CAORA 用 MIG）靠預測 RAN 負載來動態配置，預測錯就出事，且重設開銷大。
- 引文（§2）："However, both approaches rely on RAN workload prediction for dynamic resource provisioning. Mis-estimation is problematic: overestimation starves co-located workloads, whereas underestimation may violate PHY processing deadlines."
- 引文（Abstract）："Our analysis finds that 40–85% of GPU capacity is unused; although this capacity is temporally bursty at individual sites, it is spatially complementary across sites."

## 2. 方法
- 核心想法：「RAN 優先」而且**不預測**。把控制器放進 RAN 的 MAC 排程器裡，由排程器主動把上行 PRB 配置跨相鄰 slot 抹平，讓 RAN 的 SM 保留量穩定，剩下的 SM 透過 pub-sub 介面公告給訓練端；訓練端把 GEMM 切成能塞進一個 slot 的小塊，並在站點之間搬工作而不搬模型狀態。
- 決策變數：
  - RAN 側：每 slot 的上行 PRB 預算與 RAN 的 SM 保留數（8 SM 一階，DGX Spark 上 8–48）。
  - 訓練側（站內）：哪些 GEMM tile 在這個 slot 准入。
  - 訓練側（跨站）：micro-batch 階段任務派給哪個站（AIR 快路徑）；pipeline 平行的層邊界怎麼切（MLR 慢路徑）。
- 決策訊號：UE 緩衝區積壓、上一 slot 的平均 MCS 與 SM 數、離線剖析的查表（MCS × PRB × SM → LDPC 解碼是否在期限內）；訓練側用 tile 大小 × 剩餘 SM → 完成時間的查表，以及各站完成時間觀測。屬「離線剖析＋當下狀態回饋」，明言不做負載預測（"instead of predicting future demand, WEAVER adopts a RAN-first approach"，§5）。
- GPU 共用的底層手段：CUDA Green Context。每個 worker 啟動時預建最多 16 個 Green Context stream（各約 20 MB，共 320 MB），slot 邊界只把下一個 GEMM tile 重新綁到對應的 context，< 10 μs。每個 Green Context 配一個常駐（persistent）kernel＋GPU 記憶體中的任務佇列，主機用零複製映射記憶體塞任務描述，繞過 kernel 發射路徑。另有 RAN 優先的記憶體逐出：PHY 記憶體需求上升時把訓練張量降到主機記憶體。非 GEMM 的運算（layer norm、activation、GEMV）丟給閒置的主機 CPU。
- 演算法要點：
  - **Compute-aware UL scheduler（演算法 1，每 slot）**：
    1. PRB 預算：用（上一 slot 的平均 MCS、目標 SM 數）查表得可解碼的最大 PRB 數。
    2. 在此預算內跑標準 proportional-fair PUSCH 排程。
    3. SM 調整：任一 UE 積壓 > BACKLOG_THR（64 KB）→ 立即加 SM（ramp-up）；連續 DECR_THR（30 slot，約 15 ms）都可少一階 → 降一階（ramp-down，遲滯）；本 slot 配 0 PRB → 快速降階（fast exit）；否則維持（hold）。
    4. 迭代控制：用真正的平均 MCS 與更新後的 SM 再查表，若配的 PRB 超過或離上限太遠就回到步驟 1，最多 5 次，超過就強制加 SM。
  - **站內**：GEMM 拆成 tile；准入條件＝預測在本 slot 結束前完成、且記憶體／頻寬餘量夠。
  - **跨站 AIR（次秒級）**：只搬 KB–MB 的輸入或 activation，不搬模型；站變慢就把排隊中的 micro-batch 任務改派到持有相同參數的另一副本，必要時投機重跑並以原子 CAS 只收第一個結果。
  - **跨站 MLR（小時級）**：延後比例的移動平均持續高於門檻才觸發，用 PREPARE／COPY／COMMIT 搬跨界層的參數與 optimizer 狀態；只有 PREPARE 排空會停住訓練。
  - 梯度以實際樣本數加權彙總；附錄 C 論證等價於同步 SGD。

## 3. 實驗環境
- 硬體：
  - RAN 側：NVIDIA DGX Spark（48 SM）。OTA 實驗加 USRP B210 與兩支 5G 手機。
  - 訓練側：L40S（48 GB）——單卡實驗一張；跨站實驗 8 個站各一張 L40S，分布在不同城市（站間頻寬約 10–20 Gbps、延遲約 23–30 ms，附錄 Table 11／12）。
  - 128–512 站：模擬。
- 軟體：OpenAirInterface 5G 堆疊＋Sionna Research Kit 的 GPU 加速 LDPC 解碼（**只有 LDPC 解碼在 GPU 上，屬 look-aside 加速，不是全 PHY**）；n78、40 MHz、106 PRB、30 kHz、TDD DDDDDDDSUU。控制器做成 O-RAN dApp 包住 MAC 排程器。模擬器建在 Morphling 上。編排層原文未述。
- RAN 工作負載／流量來源：
  - 特徵量測：OAI ulsim 掃 MCS 0–28 × PRB 0–273；OAI phy-test 重播六個都會／郊區站的商用流量 trace（Fernández Pérez 等）。
  - 控制器評估：OAI RFSIM（純軟體無線電模擬）重播 TRACTOR 資料集兩個 4-UE 情境各 600 秒，並把 trace 裡的 UL RSSI／SINR 換算成 RFSIM 的路徑損耗與雜訊功率；D-ITG 產生突發 UDP（3 個 RFSIM UE）；OTA 用 iperf3 與 WebRTC 通話（2 支手機）。
- 推論工作負載：**無**（AI 側只有訓練）。
- 訓練工作負載：
  - 合成：64 個相依 GEMM 的鏈（M=20480，N=K=1024），與真 RAN 同卡（DGX Spark）。
  - 真訓練：OPT 家族。單卡 L40S 訓練 12 層設定的 OPT-13B（global batch 4、序列長 512）；8 站測試床 OPT-125M–6.7B，資料集 SST-2，global batch 32、序列長 512，跑 1000 步；模擬 OPT-13B–70B。
  - **注意**：L40S 上的訓練實驗沒有 RAN 在同一張卡上跑，而是「重播在 DGX Spark 上錄下的 RAN SM 保留序列（依 L40S 的 SM 數縮放）」。
- 負載如何隨時間變化：TRACTOR 與商用流量 trace（日週期＋毫秒級突發）。
- 對照基線：RAN 側——NoCtrl（未改的 OAI 排程器＋Green Context）、YinYangRAN（MPS；給它未來需求的全知資訊、每秒照區間尖峰配；且是**模擬** MPS 而非真的啟用，因為 MPS 重設需 CPU 後備會打斷 RAN）。訓練側——DTFM、Asteroid、Confidant（皆用 MPS 共卡）。
- 指標與主要結果（數字照原文）：
  - 特徵：最壞組態 LDPC 解碼約 700 μs；單一 DU 最壞 SM 利用率約 35%，多數操作點 < 20%；ACU 最高約 12%；GBU 10–60%（LDPC 是記憶體頻寬受限，與運算受限的 FM 訓練互補）。SM 由 48 降到 16，解碼延遲只由約 550 μs 增到約 820 μs。
  - SM 保留穩定度：SM 轉換次數比 NoCtrl 少 4.0–4.9×，HARQ 期限達成率同為 99.8%；YinYangRAN 轉換數相近但多保留 2.4–2.7× 的 SM。
  - 應用效能：iperf3 吞吐與 NoCtrl 差 < 1%，WebRTC 相當。
  - 合成 GEMM 有效吞吐：約 1.4 TFLOPS，為 NoCtrl 的 2.91×／1.76×、YinYangRAN 的 7.50–7.62×。
  - L40S 真訓練：收割 83% 可用剩餘算力（NoCtrl 67%、YinYangRAN 32%）；4088 tokens/s、142 TFLOPS；隔離違反率由 2.7% 降到 0.6%（118 次 vs 26 次）。
  - 8 站：OPT-1.3B 35K tokens/s，為最強基線 Confidant（17K）的 2.1×；OPT-6.7B 為 3.7×（6.3K vs 1.7K）。6 分鐘 trace 內 80 次容量變化，86.2% 由 AIR 快路徑吸收（中位停頓 66 ms），11 次升級到 MLR（PREPARE 停頓 528 ms）。
  - 開銷：MAC 排程器 p50 +0.8%（0.13 μs）、p99 +13.4%（6.56 μs）；訓練控制面每步約 120 μs。
- 實測或模擬：RAN 控制器為實測（RFSIM＋少量 OTA）；單卡與 8 站訓練為實測但 RAN 側是 trace 重播；128–512 站為模擬。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】
- 程度說明：訓練執行路徑大改——GEMM 拆成 tile、常駐 kernel＋GPU 內任務佇列取代一般 kernel 發射、非 GEMM 運算改到 CPU、分散式訓練的派工與梯度彙總規則都換掉（加權彙總、債務修正、fenced commit）。模型結構不改。RAN 側也改了 MAC 排程器（包成 dApp）。行數原文未述。假設營運商同時掌控 RAN 與訓練軟體（附錄 F："users provide models and data while the operator controls the training software"）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高（完整系統）；中（只取「重播 SM 保留序列，量訓練在變動算力下的吞吐」這一段）
- 需要而我們有的：
  - 2×A40（48 GB，與 L40S 同記憶體等級，但架構不同、SM 數不同，Green Context 在 A40 上是否可用未驗證）。
  - 32 核 CPU 足以跑 OAI gNB＋RFSIM UE（該文與另一篇 xApp 論文都在單機上跑 OAI RFSIM）。
  - OAI、Sionna Research Kit、TRACTOR 資料集、OPT 模型、SST-2 皆公開。
- 需要而我們沒有的：
  - DGX Spark（Sionna RK 的 GPU LDPC 解碼是針對 Jetson／DGX Spark 的統一記憶體設計；在 x86＋獨立 GPU 上能否直接用、延遲特性是否相近，原文未述）。
  - Weaver 的程式碼（compute-aware 排程器、tile 化訓練 runtime、協調器）未公開。
  - 多站點（8 台分散在不同城市的伺服器）；USRP 與手機（僅 OTA 小節需要）。
- 可行的替代方式與會損失什麼：
  - **純軟體路線（原文自己就這樣做）**：(a) OAI＋RFSIM＋TRACTOR 重播完全不需無線電，Weaver 的主結果（Table 4、5）就是在 RFSIM 上得到的；(b) 訓練吞吐實驗是重播 SM 保留序列。我們可以：用公開 trace 或自己在 OAI RFSIM 上錄的 PRB／MCS 序列，經一張查表轉成「RAN 需要的 SM 比例」時間序列，再在 A40 上依序列限制訓練可用的算力。損失：沒有 Green Context 就做不到 slot 級硬隔離；用 MPS 百分比只能在行程啟動時設定，無法逐 slot 變，只能做到秒級以上（那就退化成 YinYangRAN 的粒度）。
  - 兩張 A40 可當「兩個站」的最小跨站情境，但無法反映城際網路延遲（需人為加延遲）。
- 粗估工作量：只做「trace 驅動的可用算力變化下訓練吞吐」約 1–2 週；要在 OAI RFSIM 上讓 GPU LDPC 與訓練真的同卡並量 HARQ 達成率，約 1–2 個月（含確認 Sionna RK 的 LDPC 外掛能在 A40 上跑）；完整 Weaver 無原始碼，不可行。

## 6. 對我們有用的地方
1. **共存類型**：RAN 實體層（只有 LDPC 解碼）vs **基礎模型訓練**。訓練是「外來的、盡力而為的填空負載」，與 RAN 自己的模型無關；受保護的是實體層 slot 期限。**RAN 用的 AI 模型推論不在場**。這是目前 RAN 邊緣真的跑訓練的最接近工作，但角色與我們相反（我們的訓練是 RAN 模型的再訓練，受保護的是 RAN 模型推論）。
2. **「不預測、改由受保護方自己整形需求」是一條與我們相反的設計路線**，論文必須回應：他們能這樣做是因為受保護方（MAC 排程器）可以把工作延後一點點（緩衝在 UE buffer）；我們的受保護方是推論請求，是否也能整形（例如批次、延後）是可討論的對照點。
3. **L40S＝48 GB 級資料中心卡當邊緣站 GPU 的先例**，可支持我們用 A40 代表邊緣站的合理性（"evaluate WEAVER on an eight-site GPU-backed 5G testbed, with one NVIDIA L40S GPU (48 GB) at each site"）。
4. **評估方法可借**：在一台有 RAN 的機器上錄下資源保留序列，再到另一張卡上重播——這讓「沒有 RAN 堆疊」的我們有文獻可引的方法論依據。
5. **可引數字**：RAN GPU 40–85% 閒置；MPS 重設約 0.3 s、MIG 約 7 s、Green Context 約 10 μs／stream 切換約 1 μs（Table 1）；訓練被頻繁打斷時有效吞吐的落差（NoCtrl vs Weaver 2.91×）。
6. 附錄 F 明言未來要把框架擴到 "ML inference and RAN digital twins"——推論共置他們還沒做。

## 7. 疑點與待確認
- YinYangRAN 基線是「模擬的 MPS」加上全知的未來需求，不是真跑 YinYangRAN；其 32% 收割率是這個模擬設定下的數字。
- L40S 訓練實驗裡 RAN 並不在同一張卡上；「隔離違反率 0.6%」的定義是訓練 kernel 在 RAN 解碼開始時仍佔著 RAN 需要的 SM，是對重播序列而言，並非實際 RAN 期限違反。
- 只做 LDPC 解碼；作者自述全 L1 上 GPU 的情形 "we will explore this once the corresponding hardware is available to us"。Eunoia 也以此批評 Weaver。
- 壓 PRB 來抹平 SM 需求，本質上是讓 RAN 讓出一點即時性；99.8% HARQ 達成率與 NoCtrl 相同，但只測 4 個 UE、40 MHz 的小情境。
- 表 2、3、6、7、8 轉文字後錯位，逐格數字引用前需對照原 PDF。
- 站間 8 台 L40S 的實際地點、是否真為「5G 測試床站點」或只是分散的 GPU 伺服器，原文稱 "eight-site GPU-backed 5G testbed"，但訓練實驗重播的是 trace。
