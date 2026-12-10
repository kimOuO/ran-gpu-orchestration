# 01　RAN 環境證明方法以及相關其他 RAN 研究的實驗設定

> 2026-11-19 14:14 改版（第二版）。本版把全文改成三段：**一、實驗背景**；**二、實驗環境**；**三、實驗設計**。
> 與上一版的差別：上一版的引句多數只讀了摘要或關鍵字命中的段落。本版的來源由三個研讀組**重新取得原文並完整讀過**，讀完後有 60 餘條先前說法被更正（重點列在第四節）。
> 逐句的原文、條號、頁碼、每一句的限制，放在同資料夾 `01_來源研讀紀錄/` 的三份附錄；本檔只放結論、最關鍵的原句、以及可以寫與不能寫的話。
> 本檔所有「建議寫法」都是建議，待使用者確認。

## 〇、先看結論

| 你問的問題 | 結論 | 證據強度 |
|---|---|---|
| 一、為何要討論推論與線上訓練並存 | 規範在邏輯上允許兩者同處，並自己點出「要保證訓練不影響執行期處理」但沒給做法。主流做法是把訓練放中央，或同卡錯開時段。兩者同時共用邊緣 GPU 的後果，本次讀到的範圍內未見量測 | 需求「被允許、被點名」：強。需求「是主流」：**不成立** |
| 二之一、資源為何符合 | 單台伺服器、16 核／128 GB 級、可插 GPU、Kubernetes，都有 O-RAN WG6 的條文；一台主機一到兩張 24–48 GB 級 GPU 有多篇論文先例 | 強 |
| 二之二、沒有網路元件為何仍可稱 RAN | 有先例，但最接近我們的先例只是預印本。**我們目前若不加任何 RAN 來源的輸入，會落在最弱的一級** | 中偏弱，要靠負載來源補 |
| 三之一、網路元件與 AI 分開的依據 | 有明文：Ericsson 與 SoftBank 的白皮書說各自叢集貼近現行商用部署；AI-RAN 聯盟把「每台伺服器只跑一類」列為正式情境 | 「存在且被承認」：強。「是主流」「規範規定」：**不成立** |
| 三之二、邊緣算力機台存在 | 位置有規範定義；GPU 伺服器放在站點或邊緣機房有營運商與廠商的公開實例，但全是試驗或參考設計，而且多屬共用派 | 「邊緣有 GPU 主機」：中。「邊緣有專跑 AI 的主機」：規範中未見 |

**核對標記**：✓全＝完整讀過；◐部＝只讀相關章節；✗＝取不到。

---

## 一、實驗背景：為何需要討論推論與線上訓練同時存在

完整表格見 `01_來源研讀紀錄/附錄一_背景_推論與線上訓練並存.md`（19 份來源完整讀、3 份讀部分；212 個引句片段以程式比對原文）。

### 1.1 模型部署後要持續更新

| 來源 | 條號 | 原句 | 核對 |
|---|---|---|---|
| 3GPP TS 28.105 V18.4.0 | §6.2b.2.1 | "As time progresses, the distribution of the input data used for inference might change as compared to the distribution of the data used for training. In such a scenario, the performance of the ML model degrades over time." | ◐部 |
| 3GPP TS 28.105 V18.4.0 | §6.5.1.2.1 | "The performance of a running ML model may degrade over time due to changes in network state, which will affect the related network performance and service." | ◐部 |
| O-RAN WG2 AI/ML 技術報告 v01.03 | §2.1 表 1 | "Model Refine: After deploying a model for certain time, the model should be refined based on the test results or feedback from the test loop due to the shifting of data distribution, changing of environment, accumulated errors, etc." | ✓全 |
| Ericsson Technology Review（2020-12） | — | "Over time, there may also be drift between the model training context and the current operating state. As such, it is necessary to allow for periodic, active retraining with context-specific data and features in phase 3." | ✓全（網頁存檔版） |

- **可以說**：3GPP 與 O-RAN 都把「資料分布或網路狀態改變 → 效能下降 → 監測 → 重訓或更新」寫進模型生命週期；廠商也列了漂移這個理由。
- **不能說**：更新一定是重訓。TS 28.105 把重訓列為監測後的例示動作之一；TR 38.843 把模型切換、模型更新並列。
- **不能說**：有人量過多久重訓一次。本次讀到的只有 LEAF 當實驗變因掃的 7–365 天，以及 Shi 等設想的每日一次。

### 1.2 更新在邊緣還是中央：兩派都有成文依據

| 立場 | 來源 | 原句或內容 | 核對 |
|---|---|---|---|
| 邊緣 | O-RAN WG2 v01.03 §5.2 | "(Note that subsequent online learning would be expected to occur in the execution environment.)" | ✓全 |
| 邊緣 | O-RAN WG2 v01.03 情境 1.4 | "The ML training host in the Near-RT RIC updates the model."；"Note 3: Deployment scenario 1.4 is essential to enable online RL in the Near-RT RIC. However, it is not exclusive for online RL." | ✓全 |
| 邊緣 | Kundu 等（arXiv 2501.09007） | "online training and inference need to occur in realtime at the edge nodes with integrated computing capabilities."（它的邊緣是交換局層級） | ✓全 |
| 中央 | O-RAN WG2 v01.03 §5.2 | "It is assumed that the Near-RT RIC would not be a suitable candidate for offline Training Host. Initial training would typically require a large pool of compute and storage resources." | ✓全 |
| 中央 | O-RAN WG2 v01.03 §7.1 用例表 | 四個用例的模型全部對應情境 1.1 或 1.2（訓練在 Non-RT RIC） | ✓全 |
| 中央 | NVIDIA、VMware 部落格（2021） | 只有一句把 "online retraining" 歸給近即時控制器；文中範例的訓練在中央側的伺服器 | ✓全 |
| 中央 | Ericsson Technology Review（2020） | "In RAN, the hardware and software requirements on the training and inference phases can be vastly different." | ✓全 |
| 中央 | RANPilot（SIGCOMM 2026） | 作者刻意把訓練放在中央側的控制器，理由是保護時間敏感的控制迴路 | ✓全 |

- **必須如實寫**：本次讀到的廠商文件，凡有具體流程的都把（再）訓練放中央。邊緣訓練是被允許的選項與少數研究實作，不是主流。
- **較穩的說法**：規範分的是兩種訓練。初始、離線、大規模的訓練在中央；接在後面的**線上學習**預期在執行環境。**本研究的情境要落在後者才有規範依據。**
- WG2 這份文件是技術報告（informative），不是規格；引用時要標明。

### 1.3 訓練與推論同處

| 來源 | 條號 | 原句 | 核對 |
|---|---|---|---|
| O-RAN WG2 v01.03 | §2.1 表 1 | "ML Inference Host: The network function which hosts the ML model during inference mode (which includes both the model execution as well as any online learning if applicable)." | ✓全 |
| O-RAN WG2 v01.03 | §3.3 | "For online RL in the Near-RT RIC (see Figure 3-3b), ML training host and ML model host/actor shall be co-located as part of Near-RT RIC." | ✓全 |
| **O-RAN WG2 v01.03** | **§5.2** | "…offline learning at the Near-RT RIC would also introduce complexity into its design to provide the assurances that ML training would not affect its runtime network function processing." | ✓全 |
| 3GPP TS 28.105 V18.4.0 | §4a.0 | "ML model deployment may not be needed in some cases, for example when the training function and inference function are co-located." | ◐部 |
| 3GPP TR 38.843 V18.0.0 | §3.1 | "Online training: An AI/ML training process where the model being used for inference) is (typically continuously) trained in (near) real-time with the arrival of new training samples." | ◐部 |
| Basaran 等（ICC 2025） | 摘要 | "A novel aspect of this work is the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction." | ✓全 |
| Shi 等（arXiv 2607.02523） | §IV-E | "With models fine-tuned locally, inference runs on the same edge GPU, eliminating cloud round-trip latency." | ✓全 |

- **§5.2 那句是本研究在規範裡的掛點**：規範自己說，在同一處訓練需要保證訓練不影響執行期處理，但沒有說怎麼保證。要注意原文是拿這句當「不要在近即時控制器做離線訓練」的理由。
- **不能說**規範要求同一台實體主機或同一張 GPU。這些文件講的都是邏輯功能；本次讀到的範圍內，沒有任何一份規範提到訓練與推論共用 GPU。
- **研究面要如實寫**：宣稱同一張 GPU 同時跑訓練與其他負載的只有 Basaran，而且只在摘要宣稱，正文沒有同時執行的量測。Shi 是同卡分時（訓練排夜間）。xSlice、REAL、Federated Neuroevolution 沒有用 GPU 或以專用資源隔離。

### 1.4 邊緣 GPU 少，以及別人怎麼避開同時共用

- 資源有限的規範原句（WG2 §5.2）：近即時控制器所在的邊緣 "compute resources are very limited and hence expensive"。✓全
- 「邊緣主機一到兩張 GPU」**沒有規範或部署統計**。依據只有：Shi 的作者陳述（"the single-GPU accelerators typically available at telecom edge sites"）、NVIDIA 站點級參考設計（單張 L4）、Kundu 概念驗證（兩張）、數個研究測試床。

| 避開方式 | 誰這樣做 | 代價 | 代價有沒有被量 |
|---|---|---|---|
| 夜間或依時段訓練 | Shi 等 | 模型更新延後，最慢一天 | 沒有 |
| 訓練移到中央 | NVIDIA／VMware、Ericsson、Bensalem 等 | 搬資料成本、延遲、資料主權 | 沒有 |
| 用專用資源隔離 | RANPilot、Federated Neuroevolution | 額外運算資源 | 沒有 |
| 硬切一張卡 | Kundu 等（MIG） | 切出去的部分閒置 | 本次未見 |
| 不避開，同時共用 | Basaran 宣稱 | 推論可能被訓練拖慢 | **本次讀到的範圍內未見** |

### 1.5 發展狀況

| 層次 | 做到哪 |
|---|---|
| 規範 | 定義了訓練、推論、監測、更新的功能與介面；允許同處；沒有訓練與推論共用運算資源的隔離、配額或排程規定 |
| 廠商 | 近即時控制器的應用可用 GPU；自動再訓練已有產品化用例，但由中央系統執行 |
| 研究 | 各自量了重訓要多久（RANPilot、Shi）、漂移的普遍性（LEAF）、GPU 對 CPU 的訓練時間（Basaran）。沒有人把訓練與 RAN 模型推論放同一張卡同時跑並量互相影響 |

研究者自己的說法：xSlice "little progress has been made on online training for xApps in Near-RT RIC"；Lu 等綜述（arXiv 2608.14877）對 O-RAN 強化學習研究的評語 "leaving the selection of update cadence and trigger criteria insufficiently evaluated"（◐部，主詞只限 O-RAN 強化學習研究）。

### 1.6 背景段落的建議寫法（待確認）

> RAN 用 AI 模型部署後會因資料分布與網路狀態改變而劣化，3GPP 與 O-RAN 都把監測與再訓練列入模型生命週期。初始訓練通常在中央進行；接續的線上學習則預期在執行環境進行，O-RAN 的 AI/ML 技術報告並把訓練主機與推論主機同處近即時控制器列為部署情境之一，同時指出這需要保證訓練不影響執行期處理。現有做法多以把訓練移到中央、錯開時段或專用資源來避開兩者同時共用，這些做法的代價（模型更新延後、資料搬移、資源閒置）與同時共用的後果都缺乏量測。本文量測後者，並與前者比較。

**這個寫法帶來的實驗義務**：「夜間訓練」「一卡專用推論」「訓練移走」必須成為對照組。上一輪只做了「一卡專用推論」。

---

## 二、實驗環境

完整表格見 `01_來源研讀紀錄/附錄二_環境_資源與RAN屬性.md`（20 篇論文與 WG1 白皮書完整讀；兩份 WG6 文件讀完相關章節；686 個引句以程式比對）。

### 2.1 資源為何符合：規範條文

| 來源 | 條號 | 原句或配置 | 能證明 | 限制 | 核對 |
|---|---|---|---|---|---|
| O-RAN WG1 白皮書（2020-02） | 階層式雲部署段 | "a regional cloud may be hosted in a data center, whereas an edge cloud often resides in traditional telco equipment rooms with limited space, power, cooling capacity, and floor loading" | 邊緣雲＝電信機房 | 白皮書 | ✓全 |
| O-RAN WG6 雲平台參考設計 v02.00 | 第 2 章 | "At a given location, the edge O-Cloud can scale from a single server to a clustered configuration with possibly hundreds of servers." | 邊緣 O-Cloud 可以是單台伺服器 | — | ◐部 |
| 同上 | 表 4-1 | "Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4" | 我們 32 核、125 GB 在同一量級 | 是最低需求；記憶體比它少 3 GB | ◐部 |
| 同上 | 表 5-3 | 12 核以上、64 GB 以上、一張 T4 或 V100 | 邊緣伺服器範例配 GPU | **這張 GPU 是給基頻加速的**，不是 AI；範例為 informative | ◐部 |
| 同上 | §5.2 | "Kubernetes is a common implementation for container orchestration and management." | Kubernetes 是參考平台 | — | ◐部 |
| O-RAN WG6 雲架構與部署情境 v08.01 | §4.3.2 | "An O-Cloud Resource Pool may also comprise one or a set of single servers…" | 單台伺服器可為資源池 | 技術報告 | ◐部 |
| 同上 | §5.4.3.7 | "For vO-DU, vO-CU and near-RT RIC applications, hardware accelerators such as SmartNICs, FPGAs and GPUs may be required to meet performance objectives…" | 近即時控制器的應用可能需要 GPU | 用詞是 "may be required" | ◐部 |

### 2.2 資源為何符合：其他研究的主機（更正版）

| 論文 | 年份 | GPU | CPU／記憶體 | 編排 | 這台主機做什麼 | 是否也跑基頻 |
|---|---|---|---|---|---|---|
| **我們** | — | 2× A40（各 46 GB） | 32 核／125 GB | Kubernetes＋Kubeflow | RAN 模型訓練與推論 | 否 |
| Federated Neuroevolution | 檔上無年份 | 2× RTX A6000 | Xeon／256 GB | Kubernetes | 近即時控制器、兩種 xApp | srsRAN 在同機，無射頻；**全文沒說 GPU 有被用到** |
| RANPilot | 2026 | 1× RTX 4090 | Xeon E5-2620 v4／32 GB | 未寫 | srsRAN、核網、增強模型訓練 | 是（CPU） |
| Upadhyaya 等 | 2022 | 1× RTX A5000 | i9／64 GB | Kubernetes | 近即時控制器 | 否；**GPU 從未被用** |
| Shi 等 | 2026 | 1× RTX A6000 | 未寫 | 未寫 | 語言模型微調與評估 | 無 RAN |
| Kundu 等 | 約 2025 | 2 張（GH200 平台） | 未寫 | 未寫 | 基頻＋語言模型推論 | 是 |
| YinYangRAN | 被引為 2024 | 1× A100 40 GB | Xeon Gold 16 核 | 未寫 | LDPC 解碼＋RNN 推論 | 是（只有 LDPC） |
| Beaver | 2026 | 每次 1 張（H200、A100 等） | — | 未寫 | 完整基頻＋語言模型推論 | 是 |
| Weaver | 2026 | 1× L40S；8× L40S（每站一張） | 未寫 | 未寫 | 訓練；RAN 以重播的佔用序列代表 | L40S 上只重播 |
| FROST | 檔上無年份 | RTX 3080、3090 | i7／64 GB、i9／128 GB | 未寫 | CNN 訓練與推論 | 無 RAN |
| CAORA、C2AIR、HAF、Bensalem | 2025–2026 | 模擬的假設值 | — | — | 模擬 | 模擬 |

完整 19 列在附錄二「硬體對照表」。

- **可以說**：做 RAN 模型訓練或推論的實機主機多為一台機器、一到兩張 24–48 GB 級 GPU、32–256 GB 記憶體；我們的主機在這個範圍內。
- **不能說**：這些作者稱自己的主機為邊緣主機。他們多寫 "workstation"、"one PC"、"COTS computer"；自稱邊緣或 O-Cloud 的只有 YinYangRAN、Shi、Talosi、Weaver。
- A40 這個型號本次未見先例；48 GB 級有 A6000、L40S。

### 2.3 軟體底座

- O-RAN 軟體社群的 AI/ML 框架用 Kubeflow 做訓練、KServe 做推論，最低需求 16 核／32 GB，無 GPU 需求（✓全，官方文件頁）。
- **限制**：這個框架定位在非即時控制器那一側。它只能支持「RAN 模型的訓練管線用 Kubeflow」，不能支持「邊緣主機用 Kubeflow」。本次讀到的論文沒有一篇用 Kubeflow。

### 2.4 沒有部署網路元件，為何仍可說是 RAN 的環境

其他研究主張 RAN 屬性的做法，由強到弱分七級：

| 級 | 做法 | 例子 | 檔上所印的發表狀態 |
|---|---|---|---|
| 一 | 真射頻＋真手機＋真 RAN 軟體 | RANPilot、Upadhyaya、Talosi | RANPilot 印 SIGCOMM '26；其餘預印本 |
| 二 | 真 RAN 軟體，射頻用模擬取代 | Federated Neuroevolution、Obiuwevwi、REAL、ColO-RAN | 預印本或已投稿 |
| 三 | 只跑真的基頻運算核心，負載形狀來自紀錄 | YinYangRAN、Beaver、Kundu 概念驗證 | YinYangRAN 被引為 INFOCOM 2024 |
| 四 | 實機跑真的 AI 工作，RAN 只以重播的佔用序列代表 | Weaver 的 L40S 訓練實驗 | 預印本 |
| 五 | 純模擬，輸入來自真實紀錄 | CAORA、HAF | CAORA 被引為 IEEE OJ-COMS 2025 |
| 六 | 純數值模擬，參數取自規格 | C2AIR、Bensalem | 預印本 |
| 七 | 沒有任何 RAN 元件，只以動機與部署位置連到 RAN | FROST（用 CIFAR-10）、Shi | 預印本 |

**我們的位置：**

- 若實驗的輸入沒有任何 RAN 來源，我們在**第七級**，是最弱的一級。
- 若推論請求的到達序列來自真實基地台紀錄、模型是 RAN 模型、時限取自規範，我們可到**第四級**，而且比第五、六級多了實機量測。
- 第四級的先例（Weaver）只是預印本，而且同一篇另有真 RAN 的部分支撐。**本次讀到的範圍內，未見完全沒有 RAN 軟體、已正式刊登、又以 RAN 實驗為名的實機研究。**
- 所以不能寫「別人這樣做也通過審查」，只能寫「其他研究也採同樣做法」。

**RAN 屬性要從這四樣來**（每樣都要有來源）：

| 項目 | 現況 | 缺口 |
|---|---|---|
| 模型 | 波束預測、通道估測、QoE 預測；QoE 取自官方框架範例 | 波束與通道模型是自建，要對應到 3GPP TR 38.843 的用例 |
| 推論請求的到達 | 米蘭資料集的活動量 | 它不是 UE 數；要補第二份紀錄（如有 RNTI 數的巴塞隆納、馬德里資料） |
| 推論時限 | 自訂（80 ms、100 ms） | 要改用規範的週期或迴圈時間，並寫明出處 |
| 訓練的觸發與頻率 | 自訂 | 文獻沒有實測值，只能當變因掃，並明說 |

要再往上到第二級，需要把 RAN 軟體接進迴圈（例如射頻模擬加控制器）。這要動主機，**待使用者決定**。

### 2.5 環境段落的建議寫法（待確認）

> 實驗主機為單台伺服器（32 核、125 GB、兩張 48 GB 級 GPU、Kubernetes），與 O-RAN WG6 邊緣 O-Cloud 參考配置同量級，訓練管線採用與 O-RAN 軟體社群 AI/ML 框架相同的軟體路徑。主機不執行 O-DU／O-CU，也不做基頻處理；RAN 的屬性來自工作負載：模型取自〔用例來源〕、推論到達序列重播自〔真實紀錄〕、時限取自〔規範條號〕。

- 不要寫「等同邊緣 RAN 站台」。
- **不要寫「不跑任何 RAN 網路元件」**：近即時控制器與它的 xApp 在 O-RAN 架構文件裡本身就是網路功能。若說主機承載 xApp 類的推論，又說沒有網路元件，會自相矛盾。

---

## 三、實驗設計

完整表格見 `01_來源研讀紀錄/附錄三_設計_網路元件與AI分開.md`（25 份以上完整讀；178 段引文以程式比對）。

### 3.1 把網路元件與 AI 功能的運算資源分開：依據

| 來源 | 日期與位置 | 原句 | 能證明 | 核對 |
|---|---|---|---|---|
| Ericsson 與 SoftBank 白皮書《AI-RAN Orchestration: A Practical Step Toward Shared Infrastructure》 | 2026；資源管理情境一節 | "Deploying multiple clusters dedicated to specific workload domains (Scenario 1) is closely aligned with how RAN and adjacent compute resources are deployed in current commercial networks. This approach provides clear isolation boundaries, predictable performance behavior, and straightforward fault containment…" | **最直接的一句**：RAN 與 AI 各用各的叢集貼近現行商用部署；理由是隔離、效能可預測、故障侷限 | ✓全 |
| 同上 | 同節表格 | 各自叢集：隔離 "Very high"、資源效率 "Low"、與現行部署的契合 "Strong"；共用伺服器：隔離 "Limited"、資源效率 "High"、契合 "Limited" | 分開與共用是取捨 | ✓全 |
| 同上 | 共用的考量一節 | "…shared-cluster and shared-server models are better viewed as evolutionary options that may become more attractive as coordination mechanisms mature and as clearer value propositions emerge." | 共用被定位為演進選項 | ✓全 |
| 同上 | 示範一節 | "At a certain point, the rApp running in the EIAP environment detects that its model is degrading in quality and requires retraining on new data. The rApp requests, via the AI-RAN orchestrator API registered via R1, access to a Kubernetes cluster with GPU support to run a training session with fresh network data." | **與我們情境最像的產業示範**：RAN 模型的再訓練跑在一個不承載 RAN 的 GPU Kubernetes 叢集 | ✓全 |
| AI-RAN 聯盟第二工作組《AI-RAN Platform and Infrastructure Orchestrator》 | 2025-10；§2.2 | "Scenario B (Per server) – In this scenario, the types of workloads to be run are isolated per server. … The AI-RAN P&I Orchestrator configures some of them (e.g., worker nodes 01, 02, and 03) for RAN, whereas the rest (worker nodes 04, 05, 06, and 07) are configured for AI." | 「每台伺服器只跑一類」是聯盟文件明列的情境 | ✓全 |
| AI-RAN 聯盟《Architecture Overview and Component Definitions》v1.2 | §3.2 | "AI-for-RAN Apps: These are the AI/ML applications that run on the RAN infrastructure to improve RAN's performance. This application can be hosted on or proximal to gNB or CU or DU." | RAN 用 AI 應用可放在基地台功能旁邊 | ✓全 |
| ScalO-RAN（arXiv 2312.05096，被引為 INFOCOM 2024） | §IV | "To ensure reliability and availability of networking functionalities, we assume that rApps, xApps, and dApps execute on dedicated servers" | 論文把專用伺服器寫成明文假設；原型 5 台工作節點保留 2 台 | ✓全 |

我們的主機對應到上面的哪個位置：Ericsson／SoftBank 的情境一、AI-RAN 聯盟第二工作組的情境 B 或 C 之中，**承載 AI 的那一側**。

另一個硬體事實：A40 不支援 MIG，Kundu 那種「同卡切給 RAN 與 AI」在這個硬體上本來就做不到。這是事實，不是論點。

### 3.2 共用的一派，以及必須交代的反向證據

| 論文 | 它做的事 | 與本文的界線 |
|---|---|---|
| Eunoia、Beaver | 基頻與語言模型推論同卡 | 它們處理基頻對 AI；本文處理 AI 對 AI（推論對訓練）。Eunoia 把 RAN 用模型的資源配置列為未來工作 |
| Weaver | 基頻（僅 LDPC）與大模型訓練同卡 | 它的訓練不是 RAN 模型，優先權永遠低於基頻 |
| Villa 等、InterfO-RAN | dApp 推論與基頻同卡 | 對象是 10 ms 以下、要吃實體層資料的 dApp |
| Basaran 等 | 訓練與基頻同一台伺服器 | 共用的例子，**不能**當分開的依據 |
| Kundu 等 | MIG 切同卡給 RAN 與 AI | 共用派的定義文章 |

反向證據，寫論文時要主動交代：

- O-RAN WG6 雲架構文件 §5.4.2 舉例基頻的 FFT 可用 GPU；第 6 章導言認可各功能在同一台伺服器。
- Beaver 的表 3 顯示輕量 RNN 與基頻同卡沒有違反期限。
- 產業實例（SoftBank、NVIDIA、T-Mobile、Indosat）多屬共用派。

### 3.3 基頻實際用什麼加速

- Kundu 等的硬體加速綜述（arXiv 2305.09588，§III）："The choice of HWAs ranges from fully programmable processors like GPU and DPU, to heavily customized, largely fixed function accelerators with varying degrees of programmability like FPGA, DSP, ASIC, and SoC." ✓全
- WG6 參考設計表 4-1 也並列 FPGA、ASIC、GPU 三種形式。◐部
- **O-RAN 加速抽象層規範這次取不到**（✗）：ETSI 沒有公開版，O-RAN 入口需要瀏覽器登入。lookaside 與 inline 的定義原句無法核對，需要你手動下載。
- **不能說**多數部署不用 GPU 跑基頻：沒有任何來源給市占數字。

### 3.4 邊緣算力機台存在的證明

**位置的定義（規範）**

| 來源 | 條號 | 原句或內容 | 核對 |
|---|---|---|---|
| O-RAN WG6 雲架構與部署情境 v08.01 | §3.1 | Edge Cloud: "This is a location that supports virtualized RAN functions for multiple Cell Sites and provides centralization of functions for those sites and associated economies of scale." | ✓全 |
| 同上 | §6.1、§6.2、§6.7 | 情境 A："the near-RT RIC, O-CU, and O-DU functions are all virtualized on the same cloud platform"；情境 B："The near-RT RIC is centralized further…"；"Scenario B has been selected as the one to address initially" | ✓全 |
| 同上 | §5.8 | "Edge compute / Multi-Access Edge Compute (MEC) services for a given RAN service type are expected to be collocated with the associated UPF function…" | ✓全 |

- 六個情境裡**只有情境 A** 把近即時控制器放在邊緣雲；首要情境 B 把它放區域雲。
- 規範把邊緣雲定義為跑虛擬化 O-DU 的地點。**規範中未見「邊緣機房內專跑 AI 的 GPU 主機」這種情境。**

**邊緣運算的官方定義**

- ETSI 的邊緣運算規範只寫主機 "in or close to the network edge"；「與基地台同址」是 ETSI 第 28 號白皮書列的部署選項之一，不在規範本文。◐部
- 這些文件講的是面向使用者應用的主機，只能證明「邊緣站點放通用運算主機」有官方定義，不能證明該主機跑 RAN 用 AI。

**產業實例**

| 來源 | 日期 | 內容 | 性質 |
|---|---|---|---|
| NVIDIA 技術部落格，ARC-Compact | 2025-05 | 站點級參考設計；"RAN and AI centric: Utilizes an additional L4 GPU dedicated for AI or visual processing, while supporting high-end RAN workloads simultaneously…" | 參考設計；這個組態是一張卡專給 AI |
| SoftBank AITRAS | 官方頁 | "…a single AITRAS server successfully processed 20 cells with a 100MHz 4T4R profile"（慶應大學湘南藤澤校區的驗證環境） | 驗證環境；同機共用 |
| Ericsson／SoftBank 白皮書 | 2026 | rApp 的模型再訓練借用獨立的 GPU Kubernetes 叢集（見 3.1） | 示範 |

- **可以說**：營運商與設備商已公開展示放在站點或邊緣機房的 GPU 伺服器，規模為一到數張 GPU；商用導入多處於試驗或評估階段。
- **不能說**：邊緣機房已普遍部署 AI GPU 伺服器。本次讀到的原始頁面全是試驗、驗證環境、參考設計。
- 這些實例裡的 AI 工作幾乎都是面向使用者的推論。明確提到 RAN 用模型再訓練的，只有 Ericsson／SoftBank 的示範。

### 3.5 設計段落的建議寫法（待確認）

> 把 RAN 功能與 AI 工作負載放在各自的運算資源上，是現行商用網路的部署方式之一，也是 AI-RAN 相關文件明列的情境（Ericsson／SoftBank 的情境一；AI-RAN 聯盟第二工作組的情境 B、C）。本文考慮這個情境中承載 AI 的節點：它位於邊緣雲，不執行 O-DU／O-CU、不做基頻處理，承載 RAN 用 AI 模型的推論與線上再訓練。基頻與 AI 共用同一張 GPU 是另一條研究路線，處理基頻對 AI 的時槽級隔離；本文與之互補。分開部署的資源效率較低，這也是本文要在 AI 這一側把訓練與推論排在一起的原因。

- 不能說：分開是主流；規範規定分開；共用不可行。
- 引 Ericsson／SoftBank 白皮書時要標明它是廠商白皮書，代表 Ericsson 的立場；NVIDIA 的立場不同。

---

## 四、讀完全文後更正的先前說法（重點）

完整清單在三份附錄的「更正」節（24＋23＋18 條）。影響論述的如下：

| # | 先前說法 | 全文實際 |
|---|---|---|
| 1 | WG2 情境 1.4 支持邊緣訓練 | 只支持線上學習；WG2 自己的用例全對應訓練在中央的情境；初始訓練明說不適合放邊緣 |
| 2 | FROST："Fine-tuning is usually performed at the inference hosts" 是轉述規範 | 是作者自行引申；WG2 全文沒有 fine-tuning 一詞。**停用此句** |
| 3 | NVIDIA、廠商主張線上重訓在邊緣 | 只有一句這樣歸類；凡有具體流程的都把訓練放中央 |
| 4 | 近即時控制器位於邊緣雲 | 綜述的圖與規範的首要情境都放區域雲；只有情境 A 在邊緣 |
| 5 | WG6 表 5-3 證明邊緣伺服器配 GPU 給 AI | 那張 GPU 是基頻加速用。改引雲架構文件 §5.4.3.7 |
| 6 | Kubeflow 與官方框架相同，所以符合邊緣 | 官方框架在中央側；只支持「訓練用 Kubeflow」 |
| 7 | Kundu：第二張 GPU 整張給其他應用，支持分開 | 那是併卡後騰出的，屬共用派論據。**不能當分開的依據** |
| 8 | Kundu：邊緣節點要線上訓練與推論 | 邊緣是交換局層級；概念驗證沒有訓練 |
| 9 | Basaran：訓練與推論同卡同時跑；訓練時間 −32% | 同時執行只在摘要宣稱，無量測；正文只有 DU-Low 在 GPU；32% 是對另一台 CPU 主機，且與其表 II 不符 |
| 10 | RANPilot：邊緣單卡重訓 29 分鐘 | 29 分鐘是基線的停機時間，其中 25 分鐘在收資料；作者刻意把訓練放中央側 |
| 11 | Shi：單卡上訓練與推論並存 | 同卡分時 |
| 12 | Federated Neuroevolution 最接近我們 | 只有硬體規模相同；全文沒說 GPU 被用；以專用資源隔離 |
| 13 | Upadhyaya：控制器主機用 GPU 跑 AI | GPU 從未被用 |
| 14 | xSlice、REAL：訓練與推論同行程 | xSlice 是兩個 xApp、無 GPU；REAL 是對模擬器訓練 |
| 15 | Bensalem：邊緣有 ML 節點做訓練；指數到達是重訓 | ML 節點只推論、訓練在中央雲、純模擬；指數到達是推論請求 |
| 16 | ScalO-RAN：管理 GPU 上的 AI 應用 | 全文無 GPU；壅塞是 xApp 互搶 CPU |
| 17 | Villa：共卡使推論超出 0.5 ms | 是第 99 百分位、預算為作者自訂、受害者是 dApp |
| 18 | 「評估不足」出自 2507.18538 | 出自 Lu 等 2608.14877，主詞只限 O-RAN 強化學習研究 |
| 19 | 這些做法「通過了審查」 | 檔上印有刊登處的只有 RANPilot；多數是預印本 |
| 20 | 主機「不跑任何 RAN 網路元件」 | 與 O-RAN 架構文件衝突。改「不跑 O-DU／O-CU、不做基頻」 |
| 21 | 邊緣運算規範規定主機與基地台同址 | 同址是白皮書的選項，不在規範本文 |
| 22 | YinYangRAN 的負載來自馬德里自錄紀錄 | 會議版沒寫馬德里、沒寫自錄 |

---

## 五、仍缺的證據與待決定事項

**文獻中未見、無法靠再查補上的：**

1. 一個站點的一個模型實際多久重訓一次。
2. 邊緣主機 GPU 張數的規範或部署統計。
3. 各種避開法之間、或與同時共用之間的代價比較。
4. 規範對訓練與推論共用運算資源的任何規定。

**可以再查的：**

- O-RAN 加速抽象層規範（需你手動下載）。
- WG2 AI/ML 技術報告有沒有比 v01.03 新的版本。
- Lu 等綜述引的一個校園測試床（四張 GPU 支援近即時控制器的推論、監測與學習）原始出處未讀。
- 兩份 3GPP 規範與一篇 67 頁綜述只讀了相關章節。

**待你決定的（都不動主機，除非你說要）：**

1. 背景採 1.6 的寫法嗎？採了就要把「夜間訓練」「訓練移走」加進對照組。
2. 研究的訓練是否限定為「線上學習或輕量再訓練」？這是唯一有規範依據放在邊緣的類型，也會決定訓練作業的大小與長度。
3. RAN 屬性要做到第四級（只換負載來源），還是第二級（把 RAN 軟體接進迴圈）？
4. 推論時限與到達序列改用哪份規範與哪份紀錄（接 `03` 與 `04` 檔）。

---

## 附：檔案與版本

- 附錄一、二、三：`01_來源研讀紀錄/`，為三個研讀組的原始輸出，未經我改寫。
- 上一版（第一版）的三部分內容已被本版取代；其中的相關研究表併入 2.2 與 2.4 並依全文更正。
