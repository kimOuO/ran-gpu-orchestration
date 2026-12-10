# 三篇對照：Octopus／Dora／AOCL vs 本研究（2026-11-19）

讀取依據：三篇全文（pdftotext），研讀筆記見
- `/home/mitlab/stress_test/kubeflow/standalone/paper/11實驗重新調整/論文搜尋/影像_02_2026_Octopus.md`
- `/home/mitlab/stress_test/kubeflow/standalone/paper/11實驗重新調整/論文搜尋/影像_03_2026_Dora.md`
- `/home/mitlab/stress_test/kubeflow/standalone/paper/11實驗重新調整/論文搜尋/通用_04_2026_AOCL.md`

未讀到：Dora 線上附錄（證明）、Dora Table I／II、三篇圖內數值。

本研究摘要（對照基準）：單台邊緣伺服器、2×A40（無 MIG、用 MPS）、Kubernetes。同卡三負載：(1) RAN 實體層（GPU LDPC 解碼，最高優先、隨基地台流量變動、每 1 ms 時槽有期限、不可控）；(2) RAN AI 推論（波束預測每 80 ms、QoE 預測每 1 s，期限＝週期，p99）；(3) 同批模型的線上再訓練（微調，可延後、可暫停）。問題：在實體層不超時、推論不超時兩個限制下，讓再訓練儘快完成、模型不過久未更新。候選性質：實體層與推論量由同一批使用者驅動、尖峰同時到；MPS 百分比是上限不是保留。

---

## 1. Octopus（Computer Networks 275, 2026）

### 1.1 逐項對照

| 項目 | Octopus | 本研究 | 判定 |
|---|---|---|---|
| 負載種類 | 多路影像推論＋各模型重訓＋golden model 標註推論（Sec. 4.1） | 實體層＋AI 推論＋再訓練 | 兩種重疊（推論、再訓練），缺實體層 |
| 不可控高優先負載 | 無。golden model "resource consumption and inference time are approximately constant values"（Sec. 5.1），且是系統自己的元件 | 實體層，不可控、隨流量變動 | **不同** |
| 資源是否隨時間變 | 不變；總量限制 "G_t ≤ 1"（式 (5)） | 可給再訓練的量隨實體層與推論負載而變 | 不同 |
| 是否同卡共存 | 是，推論／重訓／golden 同一台伺服器、同一組 GPU（Sec. 4.1）；兩張 V100 如何分工未述 | 是 | 重疊 |
| 共用機制 | 以 batch size 控制每工作的 GPU 記憶體（Sec. 5.2）；算力分配方式未述；無 MPS | MPS 百分比（上限非保留） | 不同 |
| 推論期限 | 文字提到 SLO（Sec. 5.2），但無數值、無限制式、無延遲量測 | 80 ms／1 s，p99 | **不同**（它實質上無推論期限） |
| 再訓練觸發與目標 | 觸發：精度下降 ≥ 門檻（Sec. 4.1–4.2）；目標：長期平均精度最大（P0）；限制：重訓須在 400 s 時槽內完成（c1） | 觸發：週期／漂移皆可；目標：再訓練時效（完成時間、不過久未更新） | 不同（精度 vs 時效） |
| 多模型 | 是，n 個模型間分重訓資源（RFS 偏序） | 是（波束、QoE 兩個模型） | 重疊 |
| 硬體 | 2×V100 16GB；2×RTX 3090 | 2×A40 | 同級資料中心／桌上卡，可比 |

### 1.2 是否已做掉我們的候選貢獻
- **C1 三負載共存量測：未做。** 只量 mAP，"employing mean Average Precision (mAP) to measure the accuracy of model inference"（Sec. 5.3）；沒有任何延遲、干擾或使用率量測，也沒有實體層。
- **C2 既有排程法在 RAN 負載下的評估與失效條件：未做。** 它比較 Ekya、AdaInf 與均分，但負載是影像，指標只有精度（Sec. 5.3）。
- **C3 兩個期限限制下最佳化再訓練時效：未做。** 目標是 "maximizing the average accuracy of multi-model parallel inference under resource constraints"（Sec. 1 貢獻 2），唯一的時間限制是「重訓時間不超過時槽」（Sec. 4.2 c1 說明），沒有推論期限、沒有第三負載。

### 1.3 能否當對照基線
- 決策介面：每個 400 s 時槽，對「被觸發的模型」決定重訓 GPU 比例 G^R_i 與重訓時長 d^r_i；需要的資訊是每個模型的 RFS 係數 k_i（先均分跑一輪後擬合）、Lyapunov 佇列 q(t)、總可用量 G_t。
- 在我們環境能否實作：可以。RFSA 是二分＋座標下降，數十行；G^R_i 可直接映射為 MPS 百分比（或照原文改 batch size）。
- 需改動：(a) 時槽從 400 s 縮到我們的決策週期；(b) G_t 不能是常數，要改成「扣掉實體層與推論後的剩餘量」——原文沒有這一步，屬我們加的；(c) 目標的精度項要換成時效（或保留精度、另外報時效），否則與我們的目標不一致；(d) 推論期限要外加保護（原文沒有）。
- 保真等級：**近似**（演算法可照抄，但資源抽象、時槽尺度、目標都需改）。最適合當「多個再訓練工作之間如何分剩餘算力」的子基線，不適合當整體基線。

---

## 2. Dora（IEEE TMC 25(12), 2026）

### 2.1 逐項對照

| 項目 | Dora | 本研究 | 判定 |
|---|---|---|---|
| 負載種類 | 多視角融合推論＋兩模型（擷取、融合）重訓；多伺服器 | 實體層＋AI 推論＋再訓練 | 兩種重疊，缺實體層 |
| 不可控高優先負載 | 無；推論到達依 Alibaba trace，但推論的組態與放置由 Dora 自己決定（x^{i,e}_{kt}） | 實體層不可控 | **不同** |
| 資源是否隨時間變 | 伺服器容量 F_e 固定；Alg. 1 用的「已用量 F̄e」來自同槽推論決策（Alg. 1 第 1 行） | 剩餘量受外部實體層驅動 | 不同（它的變動全是自己造成的） |
| 是否同卡共存 | 是，推論與重訓在同一伺服器以 MPS 分（Sec. V-A） | 是 | 重疊 |
| 共用機制 | "we use Multi-Process Service (MPS) [30] to partition GPU resources for request tasks"（Sec. V-A）；份額如何設未述 | MPS | **相同機制**（但它未討論「百分比是上限」） |
| 推論期限 | 無。延遲只以 λ1 加權進目標（式 (4)）；"This work focuses on the fundamental trade-off between inference latency and long-term accuracy"（Sec. III-E） | p99 期限＝週期 | **不同** |
| 再訓練觸發與目標 | 每 1 s 槽以原始—對偶淨效用決定是否重訓、選組態；"We require the retraining task to be completed within a single time slot."（Sec. III-B）；目標：延遲＋長期精度 | 可延後、可暫停的長時間微調；目標時效 | 不同 |
| 多模型 | 是，每任務兩個耦合模型，且區分其重訓收益不對稱 | 兩個獨立模型（波束、QoE） | 部分重疊 |
| 硬體 | 5×RTX 4080 16GB（容器）＋controller＋2 台 OSS 各一張 | 2×A40 單主機 | 不同規模 |

### 2.2 是否已做掉我們的候選貢獻
- **C1：未做。** 量測的是平均精度、延遲、GPU 記憶體與使用率（Sec. V-B, Fig. 7–18），沒有第三種負載，也沒有共卡干擾的量測（延遲是否實測原文不清，見筆記第 7 節）。
- **C2：未做（就 RAN 而言）。** 它確實把 MRS、ORRIC、Ekya、Octopus 改編後在自己的負載下評估（Sec. V-A "Adaptation Note"），並指出 Ekya "reaches 93% GPU utilization, exceeding the overload-risk threshold"（Sec. V-B）；但負載是多視角影像，不是 RAN，也沒有期限違反這類失效條件。
- **C3：未做。** 無推論期限、無實體層；重訓限於單槽完成、沒有「儘快完成長時間再訓練」的目標。

### 2.3 能否當對照基線
- 決策介面：每 1 s 槽，選推論組態（資源 f_i＋伺服器）與重訓組態（epoch、資料量、資源 f^u、伺服器），需要：各組態的精度預測函數（需校正 C_k、w_k）、各伺服器已用量 F̄e、容量 F_e、價格參數 η。
- 在我們環境能否實作：可以。MPS 已上線；1 s 槽與我們 QoE 推論週期同尺度；Alg. 1 是 O(K·J) 的迴圈。
- 需改動：(a) 「重訓須在一槽內完成」要改成「本槽給進行中的再訓練多少份額」（我們的微調跨很多槽、可暫停）；(b) F̄e 要包含實體層與推論的**量測或預測**用量（原文 F̄e 只含自己的推論決策）；(c) 推論期限要外加（例如把會超時的組態從可行集剔除）；(d) 精度函數要換成我們的效用（時效）或重新校正；(e) 多伺服器放置在單主機兩卡下退化為「選哪張卡」。
- 保真等級：**近似**（Alg. 1 的定價准入可完整保留；問題形式需改）。Alg. 1 是三篇中最容易「加一個不可控負載」的介面：只要把實體層用量放進 F̄e。

---

## 3. AOCL（RTSS 2026，Jetson）

### 3.1 逐項對照

| 項目 | AOCL | 本研究 | 判定 |
|---|---|---|---|
| 負載種類 | 週期推論（τ_inf）＋OCL 訓練（τ_train）＋控制器（Sec. IV-B） | 實體層＋AI 推論＋再訓練 | 兩種重疊，缺實體層 |
| 不可控高優先負載 | 無。最高優先的是推論本身，週期固定（P_inf），屬系統內負載 | 實體層不可控、隨流量變 | **不同** |
| 資源是否隨時間變 | 不變（單一 GPU）；變的是資料分佈與訓練步成本 | 剩餘量隨實體層與推論量變 | 不同 |
| 是否同卡共存 | 是，"concurrent training and inference on a single embedded GPU"（Abstract） | 是 | 重疊 |
| 共用機制 | 多行程、單 stream、驅動在 kernel 粒度交錯；"CUDA event and nsys traces confirm the two processes do not overlap"（Sec. IV-B）；無 MPS | MPS 空間共用（兩行程可同時佔 SM） | **不同**，且影響其分析前提 |
| 推論期限 | 有，硬性週期期限 D_inf = P_inf；量 DMR @16/33/100 ms 與 p99／p99.9（Sec. VI-C, Table II） | 有，80 ms／1 s，p99 | **重疊**（只差在我們有兩個期限層級） |
| 再訓練觸發與目標 | 持續 OCL（不觸發）；目標：訓練吞吐 QPS 與串流精度，ω 加權（UAM，Sec. IV-C） | 時效（再訓練儘快完成） | 部分重疊（QPS 最大化 ≈ 儘快完成） |
| 多模型 | 單模型（Table I 有 "Multi-instance Exc." 欄，但評估以單模型為主） | 兩個模型 | 不同 |
| 硬體 | Jetson AGX Orin、Orin Nano | 2×A40 | 不同類別 |

### 3.2 是否已做掉我們的候選貢獻
- **C1：部分。** 它量了「訓練＋週期推論」二負載共卡時的推論尾延遲與期限違反率："We collect ≥ 10,000 consecutive per-frame L_inf samples per cell on Jetson Orin under sustained ER training"（Sec. VI-C）。但只有兩負載、在嵌入式 GPU、無 MPS、無實體層。「三負載共存」在三篇中未見。
- **C2：未做（就 RAN 而言）。** 它在自己的設定下評估了 Ekya、RECL、DA 並給出失效形態（"DA's p99.9 exceeds 845 ms"；RECL 在 SplitCIFAR100/Nano 失敗，Sec. VI-B–C），這正是 C2 的「方法樣板」，但負載不是 RAN，也沒有不可控負載。
- **C3：部分。** 它在「推論期限」這**一個**限制下最大化訓練吞吐，形狀與 C3 相同："AOCL achieves up to 11.6× higher training throughput … while sustaining the lowest or tied-for-lowest deadline-miss rate"（Abstract）。缺的是第二個、來自不可控負載的限制（實體層 1 ms 期限），以及 MPS 下的干擾模型。

### 3.3 能否當對照基線
- 決策介面：每 100 ms 一拍，調訓練 batch size B、交替間隔 T、模式（TA／AA）；需要的資訊：串流精度 SA、調適窗端到端延遲 L_t、推論 p99／p99.9、R_inf(B) 查表、離線剖析的 B_min／B_max、安全組態 (B_min, T_safe)。不需要任何負載預測。
- 在我們環境能否實作：可以。我們的再訓練是 PyTorch 迴圈，B 與每步之間的間隔（或暫停）都可控；推論 p99 已有量測；100 ms 拍介於我們 1 ms 與 80 ms／1 s 之間。
- 需改動：(a) 期限保護的觸發條件要加入實體層（如 LDPC 時槽超時或其 p99 超過門檻）；(b) R_inf(B) 查表在 MPS 下不再只由「最長訓練 kernel 阻塞」決定，需改為量測表或去掉；(c) 精度項 SA 可設 ω=0 退化為純延遲控制（原文 Sec. IV-G 說 ω=0 "yields a fully label-free controller"）；(d) 兩個推論模型的期限要分別監測；(e) Sec. V 的保證（Prop. 2、Cor. 1）前提是單 stream 非搶占，在 A40＋MPS 不成立，只能當啟發式比較，不能沿用其保證。
- 保真等級：**近似**（控制器與期限保護可完整移植；理論保證不可移植）。是三篇中與我們目標最接近、最應該當主基線的一篇。

---

## 4. 三篇合起來

### 4.1 C1–C3 判定總表

| | Octopus | Dora | AOCL | 合計 |
|---|---|---|---|---|
| C1 三負載共存量測 | 未做 | 未做 | 部分（二負載、Jetson） | 三篇中未見三負載；二負載共卡的期限量測已有（AOCL） |
| C2 既有法在 RAN 負載下的評估與失效條件 | 未做 | 未做（有非 RAN 的改編評估） | 未做（有非 RAN 的改編評估與失效形態） | 三篇中未見 RAN 負載；「改編既有法並比較」的做法本身不新 |
| C3 兩限制下最佳化再訓練時效 | 未做 | 未做 | 部分（單一推論期限下最大化訓練吞吐） | 三篇中未見「不可控高優先負載＋推論期限」雙限制 |

### 4.2 差異化最可能落在哪
1. **不可控、隨時間變動、最高優先的第三負載（實體層）與推論和再訓練同卡。** 三篇的所有負載都由排程器自己決定（Octopus 的 golden model 是常數、Dora 的 F̄e 來自自己的推論決策、AOCL 的推論週期固定）。「可用算力由外部流量決定、而且排程器只能讓、不能控」在三篇中未見。
2. **兩個限制在時間上相關（候選 RAN 性質）。** 實體層與推論量由同一批使用者驅動、尖峰同時到，意味著「推論最需要算力」的時刻正是「實體層也最需要」的時刻，再訓練可用的剩餘量在尖峰時被兩頭擠壓。三篇的模型都沒有兩個外生負載的相關性（Octopus／Dora 的資源總量固定，AOCL 只有一個高優先負載）。

次要差異（可寫但不宜當主軸）：MPS「百分比是上限不是保留」對保護高優先負載的影響——Dora 用 MPS 但完全沒討論隔離性，AOCL 刻意不用空間共用；這可作為我們量測（C1）的一個發現，但要先確認本資料夾其他篇（DIALER、Villa、Mudi）已講到哪裡。

### 4.3 哪些說法不能再用
- 「既有工作沒有在推論期限限制下最大化再訓練進度」——AOCL 正是這樣做（Abstract、Sec. V）。
- 「既有共卡排程的決策粒度都是數十秒到分鐘」——AOCL 控制拍 100 ms、kernel 粒度交錯（Sec. IV-B、IV-E）；Dora 是 1 s 槽。
- 「既有工作不量推論尾延遲／期限違反率」——AOCL 量 DMR 與 p99／p99.9（Table II、Fig. 8）。
- 「既有推論—再訓練共排程沒有理論保證」——Dora 有競爭比（Theorem 1、2）、Octopus 有 Lyapunov 界（Lemma 1）、AOCL 有可行性與收斂界（Prop. 1、2、Cor. 1）。
- 「既有工作沒考慮多個模型之間的再訓練資源分配」——Octopus（RFS 偏序）、Dora（雙模型不對稱）都做了。
- 「用 MPS 分割推論與再訓練是新做法」——Dora 已用（Sec. V-A），本資料夾 GPUColo、Mudi、MuxFlow 亦然。
- 「再訓練可調節奏（改 batch、改間隔、暫停）是我們的新機制」——AOCL 動態調 batch size 與交替間隔、AA 模式下只訓練（Sec. IV-E、IV-F）。
- 「既有方法只追求精度」——對 Octopus／Dora 成立，對 AOCL 不成立（它以訓練吞吐為主要指標）。
- 任何「沒有人做過 X」的說法——一律改寫為「三篇中未見」（或擴大到本資料夾 60 篇時「本資料夾收錄者中未見」），並指明比較範圍。

### 4.4 建議的基線組合（供決定，不代做）
- 主基線：AOCL 控制器（改期限保護觸發條件、ω=0），代表「單一期限下最大化訓練吞吐」的最新做法。
- 准入基線：Dora Alg. 1（F̄e 換成量測的實體層＋推論用量），代表「依剩餘容量定價決定是否跑再訓練」。
- 多模型分配子基線：Octopus RFSA，用於兩個再訓練工作之間分剩餘份額。
- 三者都需要我們補上「實體層用量」這個輸入，這一補本身就是差異化的具體呈現：可以量化「不知道實體層」時它們各在什麼條件下失效（＝C2 的內容）。
