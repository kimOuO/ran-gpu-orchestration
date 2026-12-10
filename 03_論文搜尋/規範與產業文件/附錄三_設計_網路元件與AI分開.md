# 背景三　實驗設計：網路元件與 AI 功能的運算資源分開（問題 C、D）　2026-11-19

**核對標記**：✓全＝完整讀過；◐部＝只讀部分（寫明範圍）；✗＝取不到。
**引文慣例**：引文為英文逐字。pdftotext 會吃掉斷行處的連字號（如 `AIRAN`、`softwaredefined`），本檔已依原 PDF 補回連字號，其餘不動；「…」表示中間省略。原始檔與文字檔都在 `bg01/g3/`（`txt/` 論文、`web/` 網頁與 ETSI／3GPP／AI-RAN Alliance／Ericsson 文件、`specs/` O-RAN 規範）。長篇論文的逐句行號見 `g3/notes_S3_long_papers.md`，O-RAN 規範的逐條筆記見 `g3/notes_S1_oran_specs.md`。

**機器核對**：本檔 178 段引文已用 `g3/scripts/verify_quotes.py` 對原文文字檔比對（只比字母與數字），175 段命中。未命中的 3 段：Ericsson 表格的評等片段（中英夾雜，非連續原句）；Kundu "consolidated into GPU 1, freeing up…" 與 Basaran "Centralized Units (CUs) use OAI software…" 兩句在文字檔中被換頁與雙欄排版切斷，已人工對照原文確認。

**一句話結論**：「AI 功能有自己的節點或 GPU、不與基頻共用」是有文件依據的既有部署（Ericsson／SoftBank 白皮書明說它最貼近現行商用網路的做法；AI-RAN Alliance 自己的編排文件把「每台伺服器只跑一類」「每個叢集只跑一類」列為正式情境；ScalO-RAN 把它寫成系統模型假設）。但它不是唯一的方向：AI-RAN 一派主張同卡共用，而且共用派裡「AI-for-RAN 模型」正是預設與基頻同平台的。本文只能寫「這是一種存在且被文件承認的部署」，不能寫「這是主流」或「共用不可行」。

---

## C1　分開的一派：AI 工作負載有自己的節點或 GPU

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| Ericsson（與 SoftBank 合著）, *AI-RAN Orchestration: A Practical Step Toward Shared Infrastructure* | PDF 建檔日 2026-07-03，共 9 頁；「Resource management scenarios and architectural implications」節（p.4–5） | "Deploying multiple clusters dedicated to specific workload domains (Scenario 1) is closely aligned with how RAN and adjacent compute resources are deployed in current commercial networks. This approach provides clear isolation boundaries, predictable performance behavior, and straightforward fault containment, all of which are critical for maintaining network reliability." | **最直接的一句**：RAN 與 AI 各用各的叢集，貼近現行商用網路的部署方式；理由＝隔離、效能可預測、故障侷限 | 廠商白皮書，非規範、非量測；沒有數字；討論對象是叢集層級，不是單機內兩張 GPU | ✓全 |
| 同上 | 同節 Table（p.5） | 表列 Scenario 1（Multiple clusters）：Workload isolation "Very high"、Performance predictability "High"、Resource Efficiency "Low"、Alignment with current deployments "Strong"；Scenario 3（Shared server）：isolation "Limited"、Resource Efficiency "High"、Alignment "Limited" | 分開與共用的取捨：分開換到隔離與可預測，代價是資源效率低 | 表格為定性評等；表格字句在文字檔中錯位，欄位對應依 PDF 第 5 頁版面判讀 | ✓全 |
| 同上 | 「Considerations for shared clusters and shared servers」（p.5） | "Without a strong and explicit business driver, this added complexity may outweigh the benefits of finer-grained sharing, especially if it risks degrading RAN performance or increasing operational overhead. As a result, shared-cluster and shared-server models are better viewed as evolutionary options that may become more attractive as coordination mechanisms mature and as clearer value propositions emerge." | 連 AI-RAN Alliance 創始成員（Ericsson、SoftBank）也把同叢集／同伺服器共用定位為「演進選項」 | 同一段也承認共用可提高利用率；這是 Ericsson 的立場，NVIDIA 的文件立場不同（見 C2） | ✓全 |
| 同上 | 「AI-and-RAN – demonstrating sharing edge resources…」（p.6–7） | "At a certain point, the rApp running in the EIAP environment detects that its model is degrading in quality and requires retraining on new data. The rApp requests, via the AI-RAN orchestrator API registered via R1, access to a Kubernetes cluster with GPU support to run a training session with fresh network data." | **與本文情境最像的產業示範**：RAN 用 AI 模型的再訓練，跑在一個不承載 RAN 的 GPU Kubernetes 叢集上 | 模型是 rApp（非即時）；RAN 是模擬的（"RAN workloads, simulated for this purpose"）；實驗室示範；GPU 叢集被描述為 "cloud-based compute resources with GPU capabilities, typically associated with an AI domain"，推論在 CPU 叢集 | ✓全 |
| AI-RAN Alliance WG2, *AI-RAN Platform and Infrastructure Orchestrator* | 文件歷程最後一筆 2025/10/29；PDF 建檔 2026-01-16（Ericsson 文件引為 Feb. 2026）；共 25 頁；§2.2 | "Scenario B (Per server) – In this scenario, the types of workloads to be run are isolated per server. … The AI-RAN P&I Orchestrator configures some of them (e.g., worker nodes 01, 02, and 03) for RAN, whereas the rest (worker nodes 04, 05, 06, and 07) are configured for AI." | 共用派自己的聯盟文件，把「一台伺服器只跑 RAN 或只跑 AI」列為正式的資源管理情境 | 文件前提仍是 AI-and-RAN：節點角色可由編排器隨時間改換（"can change this configuration over time"），不是永久專用 | ✓全 |
| 同上 | §2.2 | "Scenario C (Per cluster) – In this scenario, the types of workloads to be run are isolated per cluster." … "None of the resource management scenarios is excluded from the scope of this document. Note also that these management scenarios are not necessarily mutually exclusive" | 每叢集只跑一類也是正式情境；三種情境並存 | 同上 | ✓全 |
| AI-RAN Alliance, *AI-RAN Architecture Overview and Component Definitions* | Version 1.2；PDF 建檔 2026-01-09；共 7 頁；§3.2 | "AI-for-RAN Apps: These are the AI/ML applications that run on the RAN infrastructure to improve RAN's performance. This application can be hosted on or proximal to gNB or CU or DU." | AI-for-RAN 應用可以放在 gNB／CU／DU「上」或「鄰近」——鄰近即另一組運算資源 | 同一句前半說它 "run on the RAN infrastructure"；"proximal" 未定義距離或是否同機 | ✓全 |
| ScalO-RAN（Maxenti 等, INFOCOM 2024, arXiv 2312.05096v2） | §IV Infrastructure | "Although in principle servers in S could also host RAN functions and RICs (see Fig. 2), data-driven O-RAN applications consume significant resources (e.g., CPU, RAM), and they might congest the server where they execute (see Fig. 1). To ensure reliability and availability of networking functionalities, we assume that rApps, xApps, and dApps execute on dedicated servers" | 論文把「AI 應用跑在專用伺服器、不與 RAN 功能和 RIC 同機」寫成明文假設，並給理由：AI 應用會壅塞所在伺服器 | 是系統模型的**假設**，不是量測結論；資源指標是 CPU／RAM，全文沒有出現 GPU；只看推論不含訓練 | ✓全 |
| 同上 | §III Prototype | "We prototype ScalO-RAN on a Red Hat OpenShift cluster with 8 Dell PowerEdge servers, i.e., 3 control nodes and 5 worker nodes—two of which are reserved for ScalO-RAN workloads" | 原型也照做：5 台工作節點有 2 台保留給 AI 應用 | 沒有逐台說明 RIC、核心網、基地台在哪一台 | ✓全 |
| Villa 等（arXiv 2512.06493v3） | §1 Challenge #1 | "O-RAN programmable applications, xApps and rApps, are deployed in dedicated controllers that aggregate data from tens of Next Generation Node Bs (gNBs)." … "This design is intentional" | 共用派論文自己陳述：xApp／rApp 部署在專用控制器，與 gNB 分離，而且是刻意的設計 | 該文接著主張 dApp 應與 gNB 同機；這句是背景陳述 | ✓全 |
| 同上 | §3.2 Shared Memory | "our design provides a general access path for dApps regardless of whether they execute on a different MIG partition, a separate GPU, or the CPU." | 連 dApp 框架也把「另一張 GPU」當成合法的執行位置 | 沒有實測 separate GPU | ✓全 |
| InterfO-RAN（MobiHoc 2025, arXiv 2507.23177v2） | §2 O-RAN Primer | "dApps complement xApps and rApps residing within external RAN Intelligent Controllers (RICs)" | xApp／rApp 在外部 RIC；只有 dApp 與 CU／DU 同處 | 背景陳述 | ✓全 |
| Bensalem 等（arXiv 2601.17534v1） | §V Numerical Evaluation | "In the Edge Cloud we assume 2 ORAN-worker nodes, and 2 ML-worker nodes for ML model inference. All of the Edge Cloud nodes are assumed to have 32 CPU cores and 32 GB of RAM." | 邊緣雲內把 O-RAN 節點與 ML 節點分成不同機器 | **純模擬**；節點只有 CPU、RAM、磁碟，沒有 GPU；ML 節點只做推論，訓練在中央雲（見「更正」第 3 點） | ✓全 |
| NVIDIA Technical Blog, *Deploy AI-RAN at Cell Sites with NVIDIA ARC-Compact* | 頁面 2025-05-18（datePublished 2025-05-19T03:40Z）；整頁 | "RAN and AI centric: Utilizes an additional L4 GPU dedicated for AI or visual processing, while supporting high-end RAN workloads simultaneously with single C1 and L4." | 連 NVIDIA 的站點參考設計也有「AI 另加一張專用 GPU」的組態 | 同頁另有同卡組態；AI 指影像、LLM 等邊緣應用；是產品說明，不是部署統計 | ✓全 |
| NVIDIA Technical Blog, *AI-RAN Goes Live and Unlocks a New AI Opportunity for Telcos* | 2024-11-13；整頁 | "The SoftBank orchestrator intelligently assigns whole GPUs or some MIGs within a GPU to run AI and some to run RAN workloads and switches them dynamically when needed." | AITRAS 的分配單位包含「整張 GPU」——同一機架內某些卡只跑 AI、某些只跑 RAN 是其運作方式之一 | 會動態切換；同句也含同卡 MIG 切分 | ✓全 |
| O-RAN.WG6.CADS-v08.01（Technical Report，59 頁；變更紀錄最後一筆 2024-11-20） | 6.2 Scenario B，p.46 | "In this scenario, the near-RT RIC Network Function is virtualized on a Regional Cloud Platform, and the O-CU and O-DU functions are virtualized on an Edge Cloud hardware platform that in general will be at a different location. The interface between the Near-RT RIC network function and the O-CU/O-DU network functions is E2." | O-RAN 首要聚焦情境中，AI 所在的 RIC 與基頻所在的 O-DU 在不同雲平台、一般而言不同地點 | 分開的方式是「RIC 往上放到區域雲」，不是「邊緣機房內分節點」；講的是網路功能，不是 AI 運算或 GPU；Technical Report，不規定實作 | ✓全 |
| 同上 | 6（導言），p.45 | "the two functions on each side of an interface could be on different devices separated by physical transport connections (e.g., fiber or Ethernet transport connections), could be on different devices within the same cloud platform, or could even exist within the same server." | 「同一雲平台內的不同裝置」是明文認可的三種情形之一 | **同一句也認可同一台伺服器**；講的是介面兩端的網路功能 | ✓全 |
| 同上 | 5.3，p.28 | "There are many different types of hardware accelerators, such as FPGA, ASIC, DSP, GPU, and many different types of acceleration functions, such as Low-Density Parity-Check (LDPC), Forward Error Correction (FEC), end-to-end high-PHY for O-DU, security algorithms for O-CU, and Artificial Intelligence for RIC." | 規範把「AI 加速」歸在 RIC 底下，與 O-DU 的實體層加速是不同的加速功能 | 沒有說兩者必須在不同加速器或節點；型態與功能是兩份清單，沒有配對；全文只有這一處提到 AI，沒有提到訓練 | ✓全 |
| 同上 | 4.3.2，p.17 | "An O-Cloud Node Group is a set of O-Cloud Nodes within an O-Cloud Node Cluster that are to be treated as equal by some aspects e.g., the O-Cloud Node Cluster scheduler." | 同一叢集內可分節點群組——「不同節點群承載不同工作負載」的結構依據 | 只定義分組機制，沒有說 AI 一組、DU 一組 | ✓全 |
| 同上 | 5.1，p.22 | "Below are some factors that will affect the cost of implementations and can drive a carrier to require separation of or combining of different logical functions." | 規範把分開與合併都當成營運商的正當選擇 | 兩邊都認可 | ✓全 |
| O-RAN Architecture Description（ETSI TS 103 982 V14.0.0, 2026-03；＝O-RAN.WG1 OAD v14.00，38 頁） | 5.3.2，p.19 | "In the event of a Near-RT RIC failure, the E2 Node shall be able to provide services but there may be an impact to certain optimization capabilities that are provided by the Near-RT RIC." | 規範性要求（shall）：RIC 故障時 CU／DU 仍須服務——AI 不在基頻的關鍵路徑上，故障域可分 | 講邏輯功能的獨立性，不是實體隔離；OAD 的 node 一律是邏輯實體（clause 4），不能用來證明實體分機 | ✓全 |
| O-RAN.WG2.AIML-v01.03（Technical Report；Wayback 封存的官方下載） | 5.2，p.39 | "In addition, offline learning at the Near-RT RIC would also introduce complexity into its design to provide the assurances that ML training would not affect its runtime network function processing." | O-RAN 文件自己承認：訓練與執行期處理放在一起時，要保證訓練不干擾執行期處理 | 講的是**離線初始訓練**；同節另有 "(Note that subsequent online learning would be expected to occur in the execution environment.)"，兩句要一起引；TR、版本舊、本次只讀部分 | ◐部 |

**分開的理由（各來源原文所給）**：隔離與故障侷限（Ericsson）；效能可預測（Ericsson）；AI 應用會壅塞伺服器、危及網路功能的可靠與可用（ScalO-RAN）；各領域可用各自的編排與生命週期流程獨立演進（Ericsson："this separation also allows each workload domain to evolve independently"）；即時性——共卡時 AI 被基頻擠壓（Villa 的分時數字，見 C2）；加速器型態不同——基頻若用 FPGA／ASIC，AI 必須另有運算資源（Villa §7，見 C3）。

---

## C2　共用的一派：AI 與基頻共用同一張 GPU（AI-RAN、AI-and-RAN）

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| AI-RAN Alliance, *Vision and Mission White Paper* | PDF 建檔 2026-02-20；共 13 頁；§3.1（現址 ai-ran.org/documents/AI-RAN-Alliance-Whitepaper.pdf） | "AI-and-RAN: seeks to create a shared infrastructure between RAN and AI workloads, enabling concurrent resource utilization on this converged computer-and-communications infrastructure. The goal is to increase the overall utilization of such platform infrastructure supporting the RAN workloads and open new monetization opportunities for running non-RAN AI applications on the same infrastructure." | 官方定義：AI-and-RAN＝RAN 與 AI 共用基礎設施，目的是提高利用率與變現 | 定義講「基礎設施」共用，沒有規定要同一張 GPU；全文沒有閒置率數字 | ✓全 |
| 同上 | §3.1 | "AI-for-RAN: focusing on the integration of AI into RAN to significantly enhance RAN performance, such as improving spectral and operational efficiency, optimizing radio resource management, and enabling predictive maintenance." ／ "AI-on-RAN: aims to enable new RAN services to enhance AI applications running at the network edge, to be able to offer new consumer and enterprise services and applications from the edge of the network." | 三名詞的官方定義原文 | 現檔建檔日為 2026-02，與先前引用的 2024-12 版是否逐字相同，本次未比對 | ✓全 |
| 同上 | §5.2 | "Concentrating on the co-location of non-RAN AI workloads with RAN infrastructure, this group explores how both can coexist on shared platforms" | WG2 的共置對象寫明是「非 RAN 的 AI 工作負載」 | — | ✓全 |
| Kundu 等, *AI-RAN: Transforming RAN with AI-driven Computing Infrastructure*（arXiv 2501.09007） | §II AI-and-RAN | "AMCOP monitors the resource utilization of RAN and dynamically allocates unused GPU cycles to AI applications, improving underlying hardware utilization from an average 30%-40% (running only RAN workload) to nearly 100% (running AI and RAN workloads in parallel)." | 共用派的閒置論據：只跑 RAN 時硬體利用率平均 30–40% | 這是對 Aarna Networks 產品的描述，文中沒有給量測條件與出處；作者為 NVIDIA | ✓全 |
| 同上 | §V Proof-of-Concept | "MIG technique is used to segmentize the first GPU into two instances: the first GPU instance utilizes up to 40% of the total GPU 1's resources to execute the 5G RAN workload, while the second GPU instance executes AI workloads on the remaining 60% of the total GPU 1's resources." … "as opposed to a RAN-only workload that would peak at 40% GPU usage, leaving 60% underutilized." | 概念驗證：RAN 與 AI 以 MIG 切同一張卡；對「RAN 獨占」的批評＝60% 閒置 | 40% 是 MIG 切給 RAN 的上限（"up to"），不是量到的需求；單一 gNB、4T4R、100 MHz；只給利用率曲線，沒有 RAN 效能數字 | ✓全 |
| NVIDIA Technical Blog, *AI-RAN Goes Live…* | 2024-11-13；整頁 | "With AI-RAN, telcos can achieve almost 100% utilization compared to 33% capacity utilization for typical RAN-only networks." | 產業面的閒置率說法：RAN 專用網路容量利用率 33% | 廠商部落格，沒有給 33% 的來源與量測條件；同頁說明藤澤試驗是 "based on static allocation of resources between RAN and AI workloads" | ✓全 |
| Eunoia（arXiv 2610.15404v1） | §1 | "NVIDIA offers Multi-Instance GPU (MIG) [15] that statically partitions the GPU into fixed slices at the hardware level based on a set of predefined configurations. Thus, each partition has to be provisioned for the worst case, which leads to underutilized resources in lower load scenarios." … "Both MIG and MPS solutions force the operator to choose between RAN reliability and AI throughput" | 對靜態切分的批評：要照最壞情況配置，低負載時閒置 | 批評的是**同卡內**的靜態切分，不是「AI 另用一張卡」；全文沒有閒置率百分比 | ✓全 |
| 同上 | §2.2 | "In the unmanaged case, the RAN simply stalls at 120 seconds while using Eunoia, the RAN stably runs with the AI workload." | 無管理的同卡共用會讓基頻停擺——共用需要專門機制 | GH200、4 個 UE、TimelyLLM（70B Llama）；單一實驗 | ✓全 |
| 同上 | §5 | "In AI-for-RAN, AI models directly drive RAN decisions in real time, either within the PHY pipeline or through disaggregated interfaces such as the real-time RIC; the framework must therefore allocate resources to these models at the same priority as RAN processing" | 共用派對 RAN 用 AI 模型的看法：與基頻同卡、同優先權；列為未來工作 | 這句的前提是模型與基頻在同一張 GPU；不能拿來支持「分開」 | ✓全 |
| Beaver（arXiv 2610.02522v1） | §1 | "Profiling the production Aerial uplink pipeline on an NVIDIA H200 GPU [19], we find that a 20-cell load uses about 60% of peak streaming multiprocessor (SM) compute throughput and less than 10% of peak high bandwidth memory (HBM) bandwidth." | 閒置數字（作者自量）：20 cell 用約 60% SM、不到 10% 記憶體頻寬 | 條件：H200、測試向量 tv-28（273 PRB、4 層）、每槽都當全上行、重播單槽並複製到多 cell，沒有 RU／UE | ✓全 |
| 同上 | §1 | "Second, existing SM partitions are mostly static and cannot be reconfigured at the radio slot timescale of 500 μs. The required SM budget varies from slot to slot (Fig. 2(a)) [6, 9], whereas reconfiguring MIG or MPS takes milliseconds to seconds" | 對靜態切分的批評：趕不上時槽尺度 | 同樣是同卡內切分的批評 | ✓全 |
| 同上 | §6.1 | "Under GC only, six of the seven co-tenant kernels push the vRAN's median latency beyond the 1.5 ms deadline, producing deadline miss rates of 58%–99%." | 即使 SM 不相交，同卡共用仍可讓基頻期限違反 58–99%——「閒置率」不等於可安全共用的量 | 16 個 tv-28 cell、72:60 切分、H200 | ✓全 |
| 同上 | §6.1 Comparison with YinYangRAN | "the (lightweight) RNN forecaster used in YinYangRAN consumes only 0.6 GB/s of HBM bandwidth and causes no vRAN deadline misses." | **對共用派有利、須誠實呈現**：輕量 RAN 用模型與基頻同卡（MPS）沒有造成違反；出問題的是 LLM 類高記憶體頻寬負載 | 是推論不是訓練；表 3 未說明 cell 數與切分比 | ✓全 |
| Weaver（arXiv 2609.35276v1） | Abstract | "Our analysis finds that 40–85% of GPU capacity is unused; although this capacity is temporally bursty at individual sites, it is spatially complementary across sites." | 閒置數字（作者自量）：40–85% | 條件很窄：GPU 上只有 LDPC 解碼、DGX Spark（48 SM）、單一 DU、以 OAI phy-test 重播六站流量；40% 下界的推導句本次未見 | ✓全 |
| 同上 | §2 | "They also incur substantial reconfiguration overheads (∼0.3 s for MPS and ∼7 s for MIG), during which the GPU cannot service workloads or processing must fall back to CPUs" | 對 MPS／MIG 動態調整的批評 | 批評對象是同卡內動態切分 | ✓全 |
| Villa 等（arXiv 2512.06493v3） | §4.4 | "All GPU combinations take about 500 µs at p50 and 720–860 µs at p99, and the native engine needs 502 µs instead of 36 µs with MPS." … "The CPU baseline is unaffected (594 µs) and becomes as fast as the GPU backends, while at p99 all of them exceed the 0.5 ms budget of Section 4.2." | 分時共卡時 dApp 推論由 36 µs（MPS）變 502 µs（p50）；p99 超出 0.5 ms | GH200（H100）、PRB Power 這個極輕量 dApp、1 個 UE、100 Mbps 上行；0.5 ms 是作者依上行時槽間隔自訂的預算；**受害者是 dApp，不是 L1** | ✓全 |
| 同上 | §4.4 | "The native TRT engine processes one I/Q slot in 41 µs with MIG and 36 µs with MPS" ／ "MPS gives the lowest latency but no guaranteed isolation, as the dApp joins the MPS server of L1, although L1 reported no errors during subscriptions in our runs." | 三種模式都比了：MIG 41 µs、MPS 36 µs、分時 502 µs | L1 受 dApp 影響多少沒有量化，只有 "L1 reported no errors" 一句 | ✓全 |
| InterfO-RAN（arXiv 2507.23177v2） | §4；§6.3 | "the typical execution of the PHY layer in cuBB utilizes at most 50% of the GPU resources, leaving substantial computational capacity available for additional tasks." ／ "We observe fluctuations during high-traffic scenarios, when InterfO-RAN performs more frequent inferences, likely due to the increased number of operations and contention for GPU resources." | 共用動機＝GPU 有餘裕；同卡時推論時間在高流量下起伏 | 「at most 50%」在 §6 正文找不到對應數字（應為圖 12 讀值，本次未能由文字檔核對）；爭用是作者推測（"likely"）；A100、每 cell 1 個 UE；沒有量 RAN 端 KPI | ✓全 |
| Basaran 等（IEEE ICC 2025，作者版 PDF） | Abstract | "A novel aspect of this work is the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction." | 有人把 RAN 用模型的**訓練**放在基頻那張 GPU 上 | 沒有任何干擾量測；沒有說用什麼共享機制；正文與摘要對「L2 在 GPU」有出入（見「更正」第 2 點） | ✓全 |
| Polese 等（arXiv 2603.29146v1） | §III-A；§V | "Sensing dApps and communication stack functions share the same accelerated hardware—Graphics Processing Unit (GPU)s, NPUs, or FPGAs—provisioned through the O2 interface between the SMO and the O-Cloud platform." ／ "sensing dApps and AI inference models compete with the communication stack for GPU cycles, memory, and I/O on shared O-Cloud infrastructure, requiring mechanisms to prevent QoS degradation." | 共用派的架構主張，以及它自己承認的爭用問題 | 架構與願景文章；沒有共卡實測（實驗是 CRLB 分析與測距 dApp） | ✓全 |
| Kundu 等, *Hardware Acceleration for Open RAN*（arXiv 2305.09588） | §VI | "Multitenant cloud RAN: Pooling HWAs into a cloud-native environment allows for dynamically orchestrating resources between the RAN processing and off-peak workloads." | 2023 年時，RAN 與其他負載共用加速器被列為**未來方向** | 展望段落 | ✓全 |

**共用派的主張歸納**：(1) 基頻照尖峰配置，平時閒置（30–40%、33%、40–85%、約 60% 等數字，條件各異且多為自述或窄條件量測）；(2) 靜態切分（MIG、固定 MPS 配額）要照最壞情況配、又趕不上時槽尺度；(3) 即時 dApp 需要實體層資料，必須與基頻同機。**本次讀到的範圍內**，共用派批評的「靜態分開」都是指同一張卡內的固定切分；未見哪一篇直接批評「AI 另有一台主機或另一張卡」這種部署，最接近的是 Kundu 與 NVIDIA 部落格對「RAN 專用系統利用率低」的說法。

---

## C3　基頻運算實際用什麼加速

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| Kundu, Lin, Agostini, Ditya, *Hardware Acceleration for Open Radio Access Networks: A Contemporary Overview*（arXiv 2305.09588；後刊於 IEEE Commun. Mag. 62(9), 2024） | §III | "The choice of HWAs ranges from fully programmable processors like GPU and DPU, to heavily customized, largely fixed function accelerators with varying degrees of programmability like FPGA, DSP, ASIC, and SoC." | 加速器有多種型態，GPU 是其中一種 | 沒有任何市占或採用比例數字 | ✓全（8 頁） |
| 同上 | §III | "In lookaside mode, the host CPU invokes data processing offload to an HWA and receives the result back from the HWA once the processing is complete. Since the 4G LTE era, traditional RAN accelerations for PHY layer have primarily been implemented in this mode, e.g., forward error correction (FEC) for physical control and shared channels." | lookaside 的定義；傳統上實體層加速「主要」是 lookaside（例如 FEC） | "primarily" 沒有附數字或引用 | ✓全 |
| 同上 | §III | "The core principle of inline PHY acceleration is to offload the entire L1 processing pipeline to HWA, and upon completion of the processing, to send the output data directly from HWA to the next destination (i.e., the RRU) instead of routing via CPU." | inline 的定義 | 文中稱 inline 為 "emerged as a promising solution" | ✓全 |
| 同上 | §III | "A purely central processing unit (CPU) based 5G RAN platform can drive cost and power consumption levels beyond practical limits." | 純 CPU 基頻的成本與功耗問題 | 作者為 NVIDIA；無數字 | ✓全 |
| 同上 | §IV-A | "AALI-C APIs are currently under development by O-RAN, while AALI-P APIs are maturing primarily for two AAL-profiles: FEC in lookaside mode and high-PHY in inline mode." | 截至 2023 年 O-RAN AAL 的兩個主要 profile | 2023 年狀態；現況以 AAL 規範為準 | ✓全 |
| 同上 | §V | "In general, a fully programmable, software-defined solution like GPU accelerated inline high-PHY [10] is one of the most versatile options" | 該綜述對 GPU 基頻的定位：「最多用途的選項之一」 | 是作者評價，不是採用現況；§V 整節是 NVIDIA 自家實作 | ✓全 |
| 同上 | §VI | "Currently hardware acceleration is mainly used for the PHY layer processing in RAN. One key direction is to explore the role of hardware acceleration beyond PHY, such as for scheduling in L2 or artificial intelligence (AI) workloads on RAN intelligent controller (RIC) platforms." | 2023 年時「加速器用於 RIC 上的 AI 工作負載」是未來方向 | 展望 | ✓全 |
| Kundu 等, *AI-RAN*（arXiv 2501.09007） | §III | "Traditional RAN computing infrastructure typically utilizes custom-made application-specific integrated circuit (ASIC) for baseband processing and multi-core central processing unit (CPU) for higher layer processing." | 傳統基頻用客製 ASIC | "typically" 無數字；作者為 NVIDIA | ✓全 |
| NVIDIA Technical Blog, *Deploy AI-RAN at Cell Sites with NVIDIA ARC-Compact* | 2025-05-18 | "AI-RAN makes it possible, by evolving the current ASIC-based, single-purpose 5G/RAN-only systems to multi-purpose, commercial off-the-shelf (COTS) systems" | NVIDIA 自己把現況描述為「以 ASIC 為基礎的單一用途系統」 | 行銷用語；無數字 | ✓全 |
| NVIDIA Technical Blog, *AI-RAN Goes Live…* | 2024-11-13 | "Traditional CPU or ASIC-based RAN systems are designed only for RAN use and cannot process AI traffic today." | 同上；並指出這類系統不能處理 AI——AI 必須另有運算資源 | 同上 | ✓全 |
| Weaver | §2 | "While ASICs and FPGAs have traditionally served this role, GPUs are increasingly attractive due to their massive parallelism and programmability [60]. For example, NVIDIA's SionnaRK [8] accelerates LDPC decoding, while Aerial [39, 40] offloads the entire 5G PHY pipeline to GPUs" | 傳統＝ASIC／FPGA；GPU 基頻又分「只加速 LDPC」與「整條實體層」兩種 | 無數字 | ✓全 |
| Beaver | §2 | "These operations traditionally run on dedicated FPGAs or ASICs; software-defined basebands use commodity CPUs and GPUs" | 同上；軟體基頻用 CPU 與 GPU | 無數字 | ✓全 |
| Villa 等 | §7 | "Inline accelerators such as Field Programmable Gate Arrays (FPGAs) speed up fixed PHY functions, but do not offer a programmable host for third-party AI models." | 基頻用 FPGA inline 加速時，加速器不能承載 AI 模型——AI 必然在別的運算資源上 | 一句背景陳述 | ✓全 |
| Eunoia | §1 | "it uses Green Context as GPU sharing mechanism, only considers RAN LDPC decoding (look-aside RAN acceleration) on the GPU and does not generalize to many concurrent cells." | GPU 基頻也分 lookaside（只做 LDPC）與 inline（整個 L1） | 是對 Weaver 的評語 | ✓全 |
| Indosat／Nokia 新聞稿（ioh.co.id 版） | 2026-06-09 | "As part of the agreement, Nokia will deploy its latest Habrok and Pandion radio families, Levante basebands, Centralized RAN and advanced network management and automation platforms" ／ "moving from the first AI-RAN call completed at Mobile World Congress 2026 to field trials in Indonesia by the end of 2026." | 同一家營運商、同一份新聞稿：全國性 5G 建設用的是廠商基頻產品，AI-RAN 在 2026 年中仍是「年底前場測」 | 新聞稿沒有說 Levante 基頻用什麼晶片；不能據此說它不是 GPU | ✓全 |
| O-RAN.WG6.CADS-v08.01 | 5.1.1，p.22 | "The acceleration hardware most often referred to includes: • Field Programmable Gate Arrays (FPGAs) • Graphical Processing Units (GPUs) • System on Chip (SoC)" | 規範文件列的常見加速硬體：FPGA、GPU、SoC | 沒有比例 | ✓全 |
| 同上 | 5.3，p.28 | "The combination of hardware accelerator and acceleration function, and indeed the option to use hardware acceleration, is the vendor’s choice" | 用哪種加速器、用不用，都是廠商選擇，規範不規定 | — | ✓全 |
| 同上 | 5.3.2，p.29 | "Moreover, this API shall also support different offload architectures including look aside, inline and any combination of both." | CADS 對 AAL 的要求：look aside、inline 與兩者組合 | 這是 CADS 的轉述，不是 AAL-GAnP 的定義句 | ✓全 |
| 同上 | 5.4.2，p.33 | "For example, some L1 protocols require an FFT algorithm (to compute the DFT) that could be implemented in an FPGA or GPU, and the vO-DU would need the PCI Pass-Through to assign the accelerator device to the vO-DU for access and use." | **與本文前提相反的例子**：規範舉例 L1 的 FFT 可用 GPU 實作並直通給 vO-DU——「基頻不在 GPU 上」不是規範的普遍假設 | "For example"、"could be" | ✓全 |
| 同上 | 6.3 Scenario C，p.47 | "the O-DU Network Functions are virtualized on an Edge Cloud hardware platform that is expected to include significant hardware accelerator capabilities." | 邊緣雲的加速器預期是給 O-DU 用的 | 同句把 RIC 所在的區域雲寫成 "a general server hardware platform"，與 5.3 的 "Artificial Intelligence for RIC" 並不協調 | ✓全 |
| O-RAN.WG6.AAL-GAnP | — | — | — | **取不到原文**。lookaside／inline 的定義原句、AAL-LPU 與 AAL-profile 的定義、一個 LPU 能否給多個應用、文件是否提到 AI 工作負載——本次全部無法回答，不以記憶或二手來源補。C3 中關於 lookaside／inline 的句子只來自 Kundu 綜述與 CADS 的轉述 | ✗ |

**C3 小結**：本次讀到的來源對現況的用語一致是「traditionally ASIC／FPGA」「primarily lookaside」「current ASIC-based」，GPU 基頻被描述為 "increasingly attractive"、"one of the most versatile options"。**沒有任何一份來源給出市占或採用比例的數字**，所以不能下市占結論。這些描述多數出自 NVIDIA 作者或採用 NVIDIA 平台的論文——連最有動機強調 GPU 基頻的一方，也把現況寫成 ASIC／FPGA 為主。

---

## C4　綜合：選「分開」這個情境，可以怎麼寫、不能怎麼寫

**情境在各文件分類裡的位置**：
- Ericsson／SoftBank 三情境中的 **Scenario 1**（各領域各自的叢集），或 AI-RAN Alliance WG2 的 **Scenario B／C**（每伺服器或每叢集只跑一類）。
- 我們的主機是「AI 領域」那一側：上面只有 RAN 用 AI 模型的推論與再訓練，沒有 RAN 功能。Ericsson／SoftBank 示範中 rApp 借用的 GPU Kubernetes 叢集就是這個角色。
- 兩張 A40 都不支援 MIG，所以 Kundu 概念驗證那種「同卡 MIG 切給 RAN 與 AI」在這個硬體上本來就做不到；這是硬體事實，不是論點。

**必須劃清界線的共用派論文**：

| 論文 | 它做的事 | 與本文的界線 |
|---|---|---|
| Eunoia（2610.15404） | 基頻（Aerial 全 L1）與 LLM 推論同卡，逐時槽分 SM | 它處理基頻對 AI；本文處理 AI 對 AI（推論對訓練），卡上沒有基頻。它的 §5 把 AI-for-RAN 模型的資源配置列為未來工作 |
| Beaver（2610.02522） | 基頻（Aerial 全 L1）與 LLM 推論同卡，另管記憶體頻寬 | 同上。共租戶全是推論或壓力器，本次讀到的範圍內未見訓練 |
| Weaver（2609.35276） | 基頻（僅 LDPC）與基礎模型訓練同卡 | 它的訓練是非 RAN 的大模型，且優先權永遠低於基頻；本文的訓練是 RAN 用模型的再訓練，對手是 RAN 用模型的推論 |
| Villa 等（2512.06493） | dApp 推論與基頻同卡，比較 MIG／MPS／分時 | 它的對象是 10 ms 以下、要吃 I/Q 的 dApp；本文的模型不取即時實體層資料。它的分時數字可引來說明「沒有管理的共卡會傷到推論」，但條件要寫清楚 |
| InterfO-RAN（2507.23177） | CNN 嵌在基頻行程內 | 同上；訓練離線，線上訓練列為未來工作 |
| Basaran 等（ICC 2025） | 訓練與基頻同一台伺服器 | 是共用的例子，**不能**當「分開」的依據；沒有干擾量測 |
| Kundu 等（2501.09007） | MIG 切同卡給 RAN 與 AI | 是共用派的定義文章；不能再寫成「它自己也留一張卡不給 RAN，所以支持分開」（見「更正」第 1 點） |
| Polese 等（2603.29146） | dApp 與通訊堆疊共用加速器的架構 | 可引它承認爭用問題與「站點本地訓練」一句，但它整篇立場是共用 |

**可以怎麼說、不能怎麼說**：
1. 可以說：「把 RAN 功能與 AI 工作負載放在各自的運算資源上，是現行商用網路的常見做法之一，也是 AI-RAN 相關文件明列的部署情境（Ericsson／SoftBank Scenario 1；AI-RAN Alliance WG2 Scenario B、C）；本文考慮這個情境中承載 AI 的那一側。」
2. 可以說：「同卡共用基頻與 AI 是另一條研究路線（Eunoia、Beaver、Weaver、Villa），處理的是基頻對 AI 的時槽級隔離；本文與之互補，處理 RAN 用 AI 模型的推論與再訓練之間的編排。」並且要寫出代價：分開的資源效率較低（Ericsson 表格自己評為 "Low"）。
3. 不能說：「分開是主流」「多數部署不用 GPU 跑基頻」「共用不可行或不安全」。沒有市占數字；Beaver 表 3 顯示輕量模型與基頻同卡沒有違反期限。
4. 不能說：「規範規定 AI 與基頻分開」。規範與聯盟文件是並列多種情境，沒有規定哪一種。
5. 不能把共用派的閒置率數字（30–40%、33%、40–85%）當成既定事實引用；若要引，須連條件一起寫，並註明多為廠商自述或窄條件量測。也不能拿它們反推「分開很浪費所以沒人這樣做」。

---

## D1　規範對部署位置的定義，以及各網路功能的位置

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| O-RAN.WG6.CADS-v08.01（Technical Report，59 頁全讀） | 3.1 Cell Site，p.8 | "This refers to the location of Radio Units (RUs); e.g., placed on same structure as the Radio Unit or at the base." | Cell Site＝放 RU 的地點 | — | ✓全 |
| 同上 | 3.1 Edge Cloud，p.9 | "This is a location that supports virtualized RAN functions for multiple Cell Sites and provides centralization of functions for those sites and associated economies of scale." … "However, the sites served by the Edge Cloud must be near enough to the O-RUs to meet the network latency requirements of the O-DU functions." | Edge Cloud 是一個有運算資源、服務多個 cell site 的地點；位置受 O-DU 延遲需求約束 | 定義寫的是承載虛擬化 RAN 功能；沒有說可以有一台只跑 AI 的主機，也沒有禁止 | ✓全 |
| 同上 | 3.1 Regional Cloud，p.9 | "The sites served by the Regional Cloud must be near enough to the O-DUs to meet the network latency requirements of the O-CU and near-RT RIC." | Regional Cloud 的位置受 O-CU 與 near-RT RIC 延遲需求約束——near-RT RIC 的預設位置是區域雲 | — | ✓全 |
| 同上 | 3.1 Tiered Cloud NOTE，p.9 | "The Tiered Cloud and its different locations are conceptual and intended to enable discussions around functional placement and its requirements in O-RAN. It is not an exact definition, and it doesn’t have a direct mapping to the realization of the functionality." | 文件自己的限制語：分層是概念性的 | 引「edge cloud 有什麼」時必須帶這句 | ✓全 |
| 同上 | 3.1 Cloud Site，p.9 | "This refers to a physical place that has Cloud Infrastructure resources that can be used for O-Clouds and potentially other non-O-Cloud resources." | 一個實體機房可同時有 O-Cloud 資源與其他非 O-Cloud 資源——最接近「機房裡有不屬於 RAN 雲的主機」的一句 | "potentially"；沒說那是什麼、沒提 AI | ✓全 |
| 同上 | 4.3.1，p.14 | "An example of an O-Cloud Platform is an OpenStack and/or a Kubernetes Cluster deployment on a set of COTS servers (including FPGA and GPU cards), interconnected by a spine/leaf networking fabric." | 規範舉的 O-Cloud 平台例子＝帶 GPU 卡的通用伺服器上的 Kubernetes 叢集，與本文主機型態相符 | "An example" | ✓全 |
| 同上 | 5.2.1，p.27 | "Radios (O-RUs) are always located in the Cell Site tier, while O-DU can be located “up to” Edge Cloud tier." | O-RU 一律在 cell site；O-DU 最遠放到 edge cloud | — | ✓全 |
| 同上 | 5.5（導言），p.37 | "we call the site which runs the vO-DU the “Edge Cloud”, while the Control, User and Synchronization (CUS) Plane Specification [7] calls it the “Central Site”. However, the meaning is the same." | 文件把 Edge Cloud 等同於跑 vO-DU 的站點 | **對本文是限制**：本文主機不跑 vO-DU，它所在機房算不算 CADS 意義下的 Edge Cloud，取決於同機房是否另有 vO-DU | ✓全 |
| 同上 | 6.1 Scenario A，p.45 | "In this scenario, the near-RT RIC, O-CU, and O-DU functions are all virtualized on the same cloud platform, and interfaces between those functions are within the same cloud platform." … "Therefore, it does not attempt to centralize the near-RT RIC more than the limit that O-DU functionality can be centralized." | **唯一把 near-RT RIC 放在邊緣的情境**：密集都會、前傳充足，RIC 與 O-DU 同層 | 同一雲平台不等於同一節點；「Edge Cloud」字樣只在圖 27；6.1.1 Key Use Cases and Drivers 為 FFS | ✓全 |
| 同上 | 6.2 Scenario B，p.46（原句見 C1）；6.7，p.53 | "Scenario B has been selected as the one to address initially, and to be the subject of detailed treatment in a Scenario document" | 首要情境 B：O-CU＋O-DU 在邊緣，near-RT RIC 在區域雲 | — | ✓全 |
| 同上 | 6.2.1，p.47 | "The near-RT RIC is centralized further to allow for optimization based on a more global view (e.g., a single large metropolitan area), and to reduce the number of separate near-RT RIC instances that need to be managed." | RIC 往區域雲集中的理由 | 與「AI 放邊緣」的敘事方向相反 | ✓全 |
| 同上 | 6.4 Scenario D，p.51 | "This scenario is a variation on Scenario C, but in this case the O-DU functionality is supported by an O-RAN Physical NF rather than an O-Cloud." | 存在 O-DU 為專用實體設備的情境；此時基頻的運算與 O-Cloud 天然分開 | 圖 27 對 D 的中間層寫 "Edge Location" 而非 "Edge Cloud" | ✓全 |
| 同上 | 5.8，p.44 | "Note that vendors are not required to support all scenarios – it is a business decision to be made by each vendor. Similarly, each operator will decide which scenarios it wishes to deploy." | 情境不是強制的 | — | ✓全 |
| 同上 | 5.2.1，p.27 | "Edge compute / Multi-Access Edge Compute (MEC) services for a given RAN service type are expected to be collocated with the associated UPF function to take advantage of the associated service latency reduction potential." | 規範承認邊緣層有非 RAN 的運算工作負載（MEC） | 5.8 明說 "the specification of MEC itself is out of scope of this document" | ✓全 |
| O-RAN Architecture Description（ETSI TS 103 982 V14.0.0, 2026-03，38 頁全讀） | 5.1，p.14 | "The O-Cloud, on the other hand, is a cloud computing platform comprising a collection of physical infrastructure nodes that meet O-RAN requirements to host the relevant O-RAN NFs (such as Near-RT RIC, O-CU-CP, O-CU-UP, and O-DU, etc.)" | O-Cloud＝一群實體基礎設施節點 | 沒說哪個功能在哪個節點 | ✓全 |
| 同上 | 3.1，p.9 | "Near-Real-Time RAN Intelligent Controller: O-RAN Network Function (NF) comprised of the Near-RT RIC platform and Near-RT RIC Applications (xApps)" | **對本文措辭的限制**：Near-RT RIC（連同 xApp）在規範裡本身就是 O-RAN 網路功能 | 「主機不跑任何 RAN 網路元件」若主機上跑的是 xApp 類推論，與此定義衝突；應寫「不跑 O-DU／O-CU、不做基頻處理」 | ✓全 |
| 同上 | 5.2，p.16；5.3.2，p.19 | "Typical execution time for use cases involving the Non-RT control loops is 1 second or more; Near-RT control loops are in the order of 10 milliseconds or more; control loops in the E2 Nodes can operate below 10 milliseconds (e.g. O-DU radio scheduling)." ／ "with control loops in the order of 10 ms - 1 s." | 三層控制迴圈的時間尺度原句 | 5.2 開頭有 "The timing of these control loops is use case dependent."；「10 ms–1 s」出自 5.3.2，不是 5.2 | ✓全 |
| 同上 | 4，p.13 | "In any case, they always refer to a logical entity and not to a physical or cloudified instantiation of an O-RAN NF or an O-RAN node." | OAD 的 node 一律是邏輯實體 | OAD 不能用來證明任何實體位置；v14 全文沒有 training host、inference host、GPU 等詞 | ✓全 |
| 同上 | Annex A.4（informative），p.31 | "it is possible in the implementation to aggregate some or all of these O-RAN NFs, and thus collapsing some of the internal interfaces, e.g. F1-c, F1-u, E1, and E2." | 相反方向：實作可把 Near-RT RIC 與 O-DU 等聚合 | informative | ✓全 |
| O-RAN 白皮書 *O-RAN Use Cases and Deployment Scenarios*（2020-02，21 頁全讀） | Hierarchical Cloud Deployment，p.16 | "a regional cloud may be hosted in a data center, whereas an edge cloud often resides in traditional telco equipment rooms with limited space, power, cooling capacity, and floor loading." | **「邊緣機房」最直接的一句**：邊緣雲常在傳統電信機房，空間、電力、冷卻、承重都有限 | 白皮書；"often"、"may" | ✓全 |
| 同上 | Deployment Scenarios，p.17 | "The O-CU and O-DU run on O-Cloud in an edge location, while the Near-RT RIC runs on a different O-Cloud in a regional location." | 首要情境 B 的白皮書版：RIC 在區域的另一個 O-Cloud | 其他情境只在圖 3（圖片，讀不到） | ✓全 |
| 同上 | QoE Optimization，p.9 | "ML models can be trained offline in Non-RT RIC, while model inference will be executed real-time in Near-RT RIC." | 典型安排：離線訓練在 Non-RT RIC、推論在 Near-RT RIC | 邏輯位置；離線訓練，不是線上再訓練 | ✓全 |
| O-RAN.WG2.AIML-v01.03（Technical Report，59 頁；只讀 1.3 兩個定義、2.2、4 章情境清單、5 章開頭至 5.2 推論主機判準） | 4 章情境清單，p.22 | "Deployment Scenario 1.4: Non-RT RIC acts as the ML training host for offline model training and the Near-RT RIC as the ML training host for online learning and ML inference host." | O-RAN 定義了「Near-RT RIC 同時是線上學習的訓練主機與推論主機」的情境——推論與線上訓練同處一個功能的文件依據 | TR、informative；邏輯功能，沒有說共用同一張 GPU；版本舊（v01.03），是否有更新版本次未查 | ◐部 |
| 同上 | 5.2，p.39 | "The Near-RT RIC may run in an “edge” location where compute resources are very limited and hence expensive. The Non-RT RIC may more likely run in a location with more ready access to compute resources, such as a data center." | Near-RT RIC 可能跑在邊緣，那裡運算資源很有限且昂貴 | "may"；與 CADS 多數情境把 near-RT RIC 放區域雲不完全一致，應並陳 | ◐部 |
| 同上 | 4 章，p.22 之後 | "Processing capability of the inference host (for example: dedicated resources such as CPU/GPU, memory etc. for ML model inference)." | 本次讀到的 O-RAN 文件中，唯一把 GPU 與 ML 推論逐字連在一起的句子，且用詞是 dedicated resources | "for example"；TR | ◐部 |
| 同上 | 同清單 | "Deployment Scenario 1.5: Continuous Operation/Model management/Data Preparation/ML Training host are in Non-RT RIC. O-CU/O-DU act as the ML inference host (for FFS)." | 相反方向：也列了 O-CU／O-DU 本身當推論主機的情境 | 明標 FFS | ◐部 |

**各情境中每個網路功能的位置（CADS v08.01 第 6 章；「僅圖」＝只在圖 27 看得到，條文內文沒有寫）**

| 情境 | near-RT RIC | O-CU | O-DU | O-RU |
|---|---|---|---|---|
| A | 邊緣雲（「Edge Cloud」字樣僅圖） | 邊緣雲 | 邊緣雲 | Cell site（實體設備） |
| B（首要情境） | 區域雲 | 邊緣雲 | 邊緣雲 | Cell site |
| C | 區域雲 | 區域雲 | 邊緣雲 | Cell site |
| C.1／C.2 | 區域雲 | 控制面在區域雲；部分 CU-UP 在邊緣雲 | 邊緣雲 | Cell site |
| D | 區域雲 | 區域雲 | 邊緣位置的實體設備（非 O-Cloud） | Cell site |
| E（未來情境） | 區域雲（僅圖） | 區域雲（僅圖） | Cell site（與 O-RU 同一 O-Cloud） | Cell site（虛擬化） |
| F（未來情境） | 區域雲（僅圖） | 區域雲（僅圖） | 邊緣雲 | Cell site（另一個 O-Cloud） |

Non-RT RIC 在 SMO 內（OAD 3.1："functionality within SMO"），CADS 各情境未把它放在邊緣。**near-RT RIC 位於邊緣雲的情境只有 Scenario A。** 本次讀到的範圍內，未見任何情境描述「邊緣機房內有一台不承載任何 O-RAN 網路功能、專跑 AI 的 GPU 主機」。
| Bensalem 等（arXiv 2601.17534v1），引 O-RAN.WG6.CADS-v08.01 為其 [10] | §III Reference Architecture | "The Edge-Cloud layer hosts the O-DU and O-CU functions. The Regional-Cloud layer accommodates the Near-RT RIC, and (iv) the Central-Cloud layer contains the Non-RT RIC together with SMO services." | 一篇自稱依 CADS 的論文所採用的一種配置：邊緣雲放 O-DU／O-CU，Near-RT RIC 在區域雲 | 這是論文作者選的**一種**情境，不代表 CADS 只有這一種；二手轉述，以 CADS 原文為準 | ✓全 |

**可以怎麼說、不能怎麼說**：
1. 可以說：「O-RAN 雲架構文件把部署位置分為 cell site、edge cloud、regional cloud、central cloud；edge cloud 是服務多個 cell site、承載 O-DU 等虛擬化功能的地點，常位於空間與電力受限的傳統電信機房（白皮書 2020）。」引分層時要帶「分層是概念性的」這句限制。
2. 可以說：「Near-RT RIC 與 O-DU 同在邊緣雲是 O-RAN 列出的部署情境之一（Scenario A）；O-RAN 的 AI/ML 技術報告也指出 Near-RT RIC 可能位於運算資源有限的邊緣。」同時必須交代：O-RAN 首要聚焦的是 Scenario B，其中 near-RT RIC 在區域雲。
3. 不能說：「規範定義了邊緣機房內的 AI 專用主機」或「near-RT RIC 通常在邊緣」。六個情境裡只有 A 把它放邊緣；CADS 把 Edge Cloud 等同於跑 vO-DU 的站點，本文主機不跑 vO-DU。
4. 不能說：「本文主機不跑任何 RAN 網路元件」而同時說它承載 xApp 類推論——Near-RT RIC 在規範裡是 O-RAN 網路功能。較安全的寫法是「不跑 O-DU／O-CU，不做基頻處理」。
5. 「推論與線上訓練同在一個功能」可引 AIML 技術報告的 Deployment Scenario 1.4，但要標明它是 informative 的技術報告、v01.03、本次只讀部分，且講的是邏輯功能，不是同一張 GPU。

---

## D2　邊緣運算的官方定義：邊緣主機與基地台同址或鄰近

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| ETSI GS MEC 003, *MEC; Framework and Reference Architecture* | V4.1.1（2025-05），共 35 頁；讀了 clause 1、3–7.1.4、Annex A.1–A.2、A.6，其餘條以關鍵字掃過 | clause 5："Multi-access Edge Computing enables the implementation of MEC applications as software-only entities that run on top of a Virtualisation infrastructure, which is located in or close to the network edge." | 規範層級：MEC 的虛擬化基礎設施位於網路邊緣或其附近 | 沒有說「與基地台同址」；"network edge" 未量化 | ◐部（上列條文逐行讀；clause 7.1.5 以後與 clause 8、Annex B–E 僅關鍵字掃過） |
| 同上 | clause 7.1.1 | "The MEC host is an entity that contains the MEC platform and a Virtualisation infrastructure which provides compute, storage and network resources for the MEC applications." | MEC host 的定義 | 定義不含位置 | 同上 |
| 同上 | clause 8（RNIS／Location 服務描述） | "the radio node(s) associated with the MEC host" | 規範用語預設 MEC host 有「相關聯的無線節點」 | 「相關聯」不等於同址 | 同上 |
| ETSI GR MEC 001, *MEC; Terminology* | V4.1.1（2026-06）；clause 4 全部 | "Multi-access Edge Computing (MEC): system which provides an IT service environment and cloud-computing capabilities at the edge of an access network which contains one or more type of access technology, and in close proximity to its users" | MEC 的官方定義：在接取網路邊緣、貼近使用者 | — | ✓全（clause 4 術語全讀） |
| 同上 | clause 4.1 | "aggregation point: location in a physical network deployment intermediate between the core network and a number of homogeneous or heterogeneous network termination points (base station, cable modems, WLAN access points, etc.) which can act as a location for a MEC host" | 官方術語明列：介於核心網與基地台之間的匯聚點可作為 MEC host 的位置 | Group Report（資訊性） | ✓全 |
| ETSI White Paper No. 28, *MEC in 5G networks* | First edition, June 2018；全文（含 Conclusions） | "Figure 3. Examples of the physical deployment of MEC. 1. MEC and the local UPF collocated with the Base Station. 2. MEC collocated with a transmission node, possibly with a local UPF 3. MEC and the local UPF collocated with a network aggregation point 4. MEC collocated with the Core Network functions (i.e. in the same data centre)" | **「與基地台同址」的原句在這裡**：四種實體部署位置，第一種就是與基地台同址 | 白皮書，不是規範；2018 年；講的是 MEC 應用主機，不是 RAN 用 AI | ✓全 |
| 同上 | 「MEC deployment scenarios」 | "The locations of the data networks and the UPF are a choice of the network operator and the network operator may choose to place the physical computing resources based on technical and business parameters such as available site facilities, supported applications and their requirements, measured or estimated user load etc." | 實體運算資源放哪裡由營運商決定 | — | ✓全 |
| 同上 | 「Capabilities exposure」 | "The MEC host, on the other hand, might be deployed at the edge of 5G RAN" … "it is possible that the MEC platform may need direct exposure to the Centralized Units (CUs) of the 5G RAN and potentially even the Distributed Units (DUs)." | MEC host 可部署在 5G RAN 邊緣，並直接取用 CU／DU 的無線資訊 | "might"、"possible" | ✓全 |
| ETSI White Paper No. 24, *MEC Deployments in 4G and Evolution Towards 5G* | 2018；只讀「Bump in the wire」一節 | "In all the other locations, either in proximity of the radio node or at an aggregation point, the MEC platform sits on the S1 interface of the 4G system architecture." | 4G 時代的同一說法：無線節點附近或匯聚點 | 只讀一節 | ◐部（僅該節，其餘關鍵字掃過） |
| 3GPP TS 23.548, *5G System Enhancements for Edge Computing* | V19.5.0（2025-12, Rel-19）；clause 1、3、4 全讀，clause 5 以後看過目錄 | clause 4.1："Edge Computing enables operator and 3rd party services to be hosted close to the UE's access point of attachment, so as to achieve an efficient service delivery through the reduced end-to-end latency and load on the transport network." | 3GPP 對邊緣運算的定義：服務放在靠近 UE 接取點的位置 | 沒有定義實體位置 | ✓全（相關條） |
| 同上 | clause 3.1；clause 4.1 | "Edge Hosting Environment: An environment providing support required for Edge Application Server's execution." ／ "5GS supports Edge Hosting Environment (EHE) deployed in the DN beyond the PSA UPF. An EHE may be under the control of either the operator or 3rd parties." | EHE 的定義；它在 UPF 之後的資料網路裡 | 3GPP 把 EHE 放在資料網路，不在 RAN 內 | ✓全 |
| 同上 | clause 4.3 | "Distributed Anchor Point: For a PDU Session, the PSA UPF is in a local site, i.e. close to the UE location." | 3GPP 用 "local site" 指靠近 UE 的站點 | — | ✓全 |
| 3GPP TS 23.558, *Architecture for enabling Edge Applications* | V20.3.0（2026-09）；clause 1、3.1、4.1 | "Edge hosting environment, details of which are outside the scope of 3GPP" | 3GPP 明說邊緣承載環境的細節不在其規範範圍 | 只讀定義與概述條 | ◐部（clause 1、3.1、4.1） |

**可以怎麼說、不能怎麼說**：
1. 可以說：「ETSI MEC 把邊緣運算定義為在接取網路邊緣、貼近使用者提供雲端運算能力；ETSI 白皮書列出的實體部署位置包含與基地台同址以及網路匯聚點。」引白皮書時要標明它是白皮書。
2. 可以說：「3GPP 將邊緣運算定義為把服務放在靠近 UE 接取點的位置，並把邊緣承載環境的細節留在規範之外。」
3. 不能說：「ETSI GS MEC 003 規定 MEC host 與基地台同址。」GS MEC 003 只寫 "in or close to the network edge"；同址是白皮書列的選項之一。
4. 不能把 MEC host 直接等同於本文的主機。MEC／3GPP 邊緣運算講的是面向使用者應用的主機（UPF 之後的資料網路）；本文的主機承載的是 RAN 用 AI 模型，對應 O-RAN 的 O-Cloud／RIC 脈絡。D2 只能證明「邊緣站點放通用運算主機」這個概念有官方定義，不能證明該主機跑 RAN 用 AI。

---

## D3　產業實例：營運商或廠商公開描述的邊緣 AI／GPU 伺服器

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| SoftBank 研究專頁, *From Proof-of-Concept to Commercial Deployment of AI-RAN*（softbank.jp/en/corp/technology/research/topics/224/） | 2026-07-16；整頁 | "At Keio University's Shonan Fujisawa Campus (SFC), SoftBank built an AI-RAN verification environment designed for urban area operations, testing AI and RAN processing using servers equipped with the NVIDIA GH200. In this environment, a single AITRAS server successfully processed 20 cells with a 100MHz 4T4R profile" | 有營運商在戶外場域放了 GPU 伺服器同時跑 RAN 與 AI | **是共用的例子**（同一台伺服器）；驗證環境，非商用；AI 是影像、LLM、自駕等應用的推論 | ✓全 |
| 同上 | 同頁 §5 | "SoftBank is advancing the development of AITRAS with the goal of introducing it into its commercial network from fiscal year 2026 onward." | 商用導入是目標，尚未宣稱完成 | — | ✓全 |
| 同上 | 同頁 §4 | "SoftBank established an AI-RAN environment using AITRAS at an edge data center located within MHI's Yokohama Hardtech Hub, and is conducting a field trial for edge AI applications in an on-premises environment." | 「邊緣資料中心裡的 AI-RAN 主機」的具名實例 | 場測；企業內部環境 | ✓全 |
| SoftBank 新聞稿, *SoftBank Corp. Announces Development of "AITRAS," a Converged AI-RAN Solution* | 2024-11-13；整頁 | "a convergence solution based on the AI-RAN concept that can host both AI and RAN (Radio Access Network) workloads on the same NVIDIA-accelerated computing platform." | AITRAS 的官方定位＝同一平台承載 AI 與 RAN | 共用派；新聞稿沒有說伺服器放在站點還是機房 | ✓全 |
| NVIDIA Technical Blog, *AI-RAN Goes Live and Unlocks a New AI Opportunity for Telcos* | 2024-11-13；整頁 | "This implementation uses multiple GH200 servers in a single rack, serving AI and RAN workloads concurrently, for an aggregated-RAN scenario. This is comparable to deploying multiple traditional RAN base stations." | 藤澤試驗的實體型態：單一機架多台 GH200，集中式（聚合）RAN | 試驗；共用 | ✓全 |
| 同上 | 同頁 | "At the Fujisawa City trial, concurrent AI and RAN processing was successfully demonstrated over GH200 based on static allocation of resources between RAN and AI workloads" | 該試驗的 AI 與 RAN 是**靜態配置** | — | ✓全 |
| NVIDIA Technical Blog, *Deploy AI-RAN at Cell Sites with NVIDIA ARC-Compact* | 2025-05-18；整頁 | "ARC-Compact combines the NVIDIA Grace CPU C1 with 72 Arm Neoverse V2 cores, an L4 Tensor Core GPU PCIe card, and a ConnectX-7 NIC to deliver 5G vRAN and AI workloads within a 2RU, half-depth form factor." | 站點級主機的具體規格：單張 L4（24 GB、72 W）、2RU 半深 | 參考設計；頁面寫 OEM 版本 "expected … later this year"、營運商 "evaluating" | ✓全 |
| 同上 | 同頁 | "RAN centric or RAN only: This is expected to be the primary use case for most distributed deployments and is served with a single Grace C1 CPU and single L4 GPU configuration." ／ "AI centric: Primarily uses the Grace CPU for RAN (like FDD) and dedicates the L4 GPU for AI or visual processing applications." | NVIDIA 自己預期站點多數是 RAN 為主；並有「RAN 在 CPU、GPU 整張給 AI」的組態——這正是「卡上沒有基頻」的型態 | 預期用語（"is expected to be"）；AI 指影像等應用 | ✓全 |
| 同上 | 同頁 Table 1 | "Advanced AI models and AI for RAN innovations, including neural networks, site-specific learning accelerated on NVIDIA GPUs" | 廠商文件把「站點專屬學習」列為站點 GPU 的用途 | 一個表格項目，沒有說明 | ✓全 |
| T-Mobile 新聞稿, *T-Mobile Announces Technology Partnership with NVIDIA, Ericsson and Nokia…* | 2024-09-18；整頁 | "are investing in an industry-first AI-RAN Innovation Center based in Bellevue, Washington" ／ "AI will not only power RAN performance and automate operations but will supercharge mobile network infrastructure to simultaneously run third-party AI application workloads at the network edge." | 營運商設立 AI-RAN 創新中心；願景含邊緣跑 AI 工作負載 | **研發中心與願景**，新聞稿沒有任何硬體、站點或部署數字 | ✓全 |
| Indosat Ooredoo Hutchison 新聞稿（Nokia 聯合發布，ioh.co.id 版） | 2026-06-09；整篇 | "the companies are on track for the next milestone: moving from the first AI-RAN call completed at Mobile World Congress 2026 to field trials in Indonesia by the end of 2026." ／ "supported by the AI-RAN Innovation Center in Surabaya" | Indosat 的 AI-RAN 截至 2026-06 的狀態＝展場通話完成、年底前場測；泗水有創新中心 | 尚非商用；沒有硬體細節 | ✓全 |
| Ericsson／SoftBank, *AI-RAN Orchestration…* | 2026-07-03 | "In the SoftBank laboratory environment, multiple single-node clusters are managed under an AI-RAN orchestrator" | 產業實驗室裡的型態：多個單節點 GPU Kubernetes 叢集 | 實驗室 | ✓全 |
| AI-RAN Alliance WG2, *AI-RAN P&I Orchestrator* | §2.5 | "In the edge data centers, specialized hardware known as "AI Accelerators" is increasingly employed to enhance the performance of machine learning (training) and inference tasks." | 聯盟文件陳述：邊緣資料中心裡的 AI 加速器用於訓練與推論 | 一般性陳述，沒有數字或實例 | ✓全 |
| Kundu 等（arXiv 2501.09007） | §IV | "the RAN traffic and AI workload coming at the telco edge data centers (such as central offices and mobile switching offices)" | 產業參考架構把主機位置寫明為電信邊緣資料中心（中心局、行動交換局） | 參考架構 | ✓全 |
| Nokia 官方頁（nokia.com AI-RAN 頁與兩則新聞稿） | — | — | — | 三個網址皆回 HTTP 403（nokia.com/mobile-networks/ran/ai-ran/、…/newsroom/nokia-accelerates-ai-ran-adoption…、…/releases/2026/06/09/…）；第三則改讀 Indosat 官網的同文版本 | ✗ |

**可以怎麼說、不能怎麼說**：
1. 可以說：「營運商與設備商已公開展示放在站點或邊緣機房的 GPU 伺服器（SoftBank AITRAS 於藤澤與橫濱的試驗；NVIDIA ARC-Compact 的站點級參考設計為單張 L4），商用導入多處於試驗或評估階段。」
2. 可以說：「這類主機的規模是一到數張 GPU」——ARC-Compact 單張 L4、Kundu 概念驗證 2 張、Weaver 假設每站 1 張 L40S。本文的 2 張 A40 在這個量級內。
3. 不能說：「邊緣機房已普遍部署 AI GPU 伺服器。」本次讀到的原始頁面全部是試驗、驗證環境、參考設計、創新中心或目標宣示。
4. 不能把這些實例當成「分開」的證據：SoftBank、NVIDIA、T-Mobile、Indosat 的實例都屬共用派（同平台跑 RAN 與 AI）。它們只能證明 D（邊緣有 GPU 主機），不能證明 C1。能同時支持 C1 與 D 的產業來源是 Ericsson／SoftBank 白皮書與 ARC-Compact 的「AI centric」「additional L4」組態。
5. 這些實例裡的 AI 工作負載幾乎都是面向使用者的推論（LLM、影像、機器人）；本次讀到的產業頁面中，明確提到 RAN 用模型再訓練的只有 Ericsson／SoftBank 的 rApp 示範與 ARC-Compact 表格裡 "site-specific learning" 一詞。

---

## D4　論文測試床中「邊緣 AI 節點」與「RAN 節點」是否為不同機器

| 來源 | 版本與條號或日期 | 逐字原句 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| ScalO-RAN（arXiv 2312.05096v2） | §VIII | "Our prototype embeds two Dell PowerEdge R340 worker nodes (i.e., WN1, WN2, Fig. 3) used for xApp deployment" | **分開的實機例子**：同一 OpenShift 叢集內，兩台工作節點專供 AI 應用，RAN 元件在其他節點 | 無 GPU；延遲量測用 E2 流量產生器，RAN 不在迴路內 | ✓全 |
| Ericsson／SoftBank 白皮書 | p.6 | "During normal operation, the rApp executes its AI model on a generic CPU-based Kubernetes cluster in the SMO environment in the Ericsson lab." ／ "The model training workload can leverage the clusters' GPU to quickly iterate over a number of training epochs" | **分開的實機例子**：推論在 CPU 叢集、再訓練在另一個 GPU 叢集，RAN 在第三處（模擬） | 產業示範，非論文；RAN 為模擬 | ✓全 |
| Bensalem 等（arXiv 2601.17534v1） | §V | "In the Edge Cloud we assume 2 ORAN-worker nodes, and 2 ML-worker nodes for ML model inference." | 分開的拓樸 | 模擬，無實機、無 GPU | ✓全 |
| Weaver（arXiv 2609.35276v1） | §7.2 | "we evaluate WEAVER on an eight-site GPU-backed 5G testbed, with one NVIDIA L40S GPU (48 GB) at each site." … "We replay the SM-reservation traces from §7.1.1, rescaled to the L40S SM count, to reproduce millisecond-scale RAN compute dynamics." | 訓練那張 GPU 上沒有跑 RAN，RAN 以重播序列代表——實驗手法上與本文相近（AI 卡上沒有活的基頻） | 它的論點是共用；分機是實驗手法，不是主張 | ✓全 |
| Villa 等（arXiv 2512.06493v3） | §4.1 | "The complete gNB stack, comprising NVIDIA Aerial L1, OAI L2 and above, the dApp framework, and OAI CN, runs within the GH200 node." | **反例**：AI 與 RAN 同一台、同一張卡 | — | ✓全 |
| InterfO-RAN（arXiv 2507.23177v2） | §5.1 | "hosting an NVIDIA A100 GPU and a Mellanox ConnectX-6 Dx Network Interface Cards (NICs). This setup enables direct connectivity, bypassing CPU involvement, while ensuring high transfer speeds and providing the necessary GPU computational power to run the RAN software along with additional workloads, such as InterfO-RAN." | 反例：同機同卡 | Near-RT RIC 跑在哪台機器未說明 | ✓全 |
| Basaran 等（ICC 2025） | Abstract；§II | "the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server" | 反例：訓練、推論、基頻同一台伺服器 | 測試床有 8 個節點，但沒有說 Near-RT RIC 與 xApp 在哪一個節點上 | ✓全 |
| Eunoia（arXiv 2610.15404v1） | §2.2 | "the NVIDIA Aerial RAN stack is running on a GH200 server with a Foxconn O-RU and an Amarisoft UE emulator." | 反例：同機同卡 | — | ✓全 |
| Kundu 等（arXiv 2501.09007） | §V | "a mobile user interacts with a chatbot or digital human both served by an LLM running on the same server that processes 5G RAN workload." | 反例：同一台伺服器 | — | ✓全 |

**可以怎麼說、不能怎麼說**：
1. 可以說：「既有研究中，AI 工作負載與 RAN 功能分屬不同機器的測試床確實存在（ScalO-RAN 以專用工作節點承載 xApp；Ericsson／SoftBank 以獨立的 GPU 叢集做 rApp 模型再訓練）。」
2. 可以說：「以 NVIDIA Aerial 為基礎的測試床（Villa、InterfO-RAN、Eunoia、Basaran）則採同機同卡。」兩種都要寫。
3. 不能說：「RAN AI 研究通常把 AI 與 RAN 分機。」本次讀到的 GPU 測試床論文以同機居多；分機而且有 GPU 的實機例子只有 Ericsson／SoftBank 的示範（非論文）與 Weaver 的訓練側（手法，非主張）。
4. 本組沒有重讀 RANPilot、Federated Neuroevolution、Talosi、Shi 四篇（先前筆記列為「不跑實體層的 GPU 主機」的例子）；它們若要當 D4 的主要依據，須另行完整讀過。

---

## 讀全文後對先前說法的更正

（對象：`11實驗重新調整/方法計畫討論/01_…md` 與 `02_problem.md` 引用對照表）

1. **Kundu（01 檔主張三）**「GPU 1 切給 RAN 與 AI，GPU 2 整張給其他應用」「連主張共卡的文章，自己的邊緣伺服器也有一整張 GPU 不給 RAN」——字面沒錯，但原文的意思是相反方向：因為用 MIG 把 RAN 與 AI 併進 GPU 1，才「騰出」GPU 2（"5G RAN and AI workloads can be consolidated into GPU 1, freeing up an entire GPU 2 for use by other applications"）。這是在展示共用的好處，不能當「分開」的佐證。另外「RAN 尖峰 40%」是 MIG 切給 RAN 的上限（"utilizes up to 40%"），不是量到的 RAN 需求。
2. **Basaran（01 檔反論 3、02_problem #8）**：摘要寫 GPU 同時跑 "real-time L1/L2 processing"，但正文 §II 寫 "Centralized Units (CUs) use OAI software which is ported onto the CPU"、DU-high 與 CU 為 OAI 容器、GPU 用於 "PHY layer operations"。也就是 GPU 上是 DU-Low（實體層），「L2 在 GPU」正文沒有支持。又，「訓練時間減少 32%」是 A100 對另一台 CPU 主機（"an Intel CPU with 10 cores running at 2.7 GHz and 64 GB of RAM"）的比較，不是「有無與基頻共卡」的比較；全文沒有共卡干擾的量測。
3. **Bensalem（01 檔主張三）**「邊緣雲拓樸把 ORAN-worker 與 ML-worker 分成不同節點」——句子正確，但要補三點：(a) 該文的 Near-RT RIC 在**區域雲**，不在邊緣（"The Regional-Cloud layer accommodates the Near-RT RIC"）；(b) ML-worker 只做推論，訓練在中央雲（圖 1 "Node D Model Training Host" 位於 Central Cloud；摘要 "training pipelines in the Central/Regional Cloud"）；(c) 節點只有 CPU、RAM、磁碟三種資源，沒有 GPU。它支持「邊緣有獨立的 ML 推論節點」，不支持「邊緣訓練」。
4. **Polese 2026（01 檔主張一、五）**：「Local training at individual sites」全句是 "Local training at individual sites complements centralized training, enabling adaptation to site-specific conditions using data collected by dApps during operation."——主體是集中訓練（SMO 內），站點訓練是補充，而且全文沒有說站點訓練用什麼硬體。該文整體立場是共用（"share the same accelerated hardware"），引它時不能讓讀者以為它主張分開。
5. **Villa（01 檔主張五、丙-1）**「分時共卡使 dApp 推論 36 μs → 502 μs，超出 0.5 ms 預算」「比較 MPS 與分時」——(a) 36→502 µs 是 p50；「超出 0.5 ms 預算」原句的主詞是 p99（720–860 µs）；(b) 該預算是作者依上行時槽間隔自訂，不是規範期限；(c) MIG 也比了（41 µs）；(d) 被拖慢的是 dApp，不是基頻；(e) 現行版本是 v3（2026-11-10），章節為 §4.4。
6. **InterfO-RAN（01 檔主張五）**「高流量時推論時間因 GPU 爭用而起伏」——原文是 "likely due to the increased number of operations and contention for GPU resources"，屬作者推測，後面接 "However, the system maintains overall stability"。另，「PHY 最多用 50% GPU」在 §6 正文沒有對應數字。
7. **ScalO-RAN（01 檔主張三、五）**：(a) "poorly-managed O-Cloud environments…" 句在 §I，證據是多個 xApp 在 CPU 上互搶（超過 50 個 xApp 破 1 秒），不是 AI 與 RAN 互搶，也不涉及 GPU；(b) 全文沒有 "GPU" 一詞，「推論在 CPU」是判讀而非原句；(c) 對本題真正有用的是 §IV 的專用伺服器假設，先前筆記沒有引到。
8. **Weaver（01 檔主張四）**「GPU 上只放 LDPC 解碼」正確。補：它的 40–85% 閒置率正是在這個窄條件下量的，不能套到整條實體層上 GPU 的情形（Beaver 在 Aerial 全 L1 下量到的是 20 cell 用約 60% SM）。
9. **Kundu 綜述 2305.09588（01 檔主張四，原標「◐ 未讀」）**：已全文讀。可引的句子見 C3。它沒有市占數字；它說傳統實體層加速「主要」是 lookaside，並把 GPU inline 稱為 "one of the most versatile options"。作者全為 NVIDIA，§V 是自家實作。
10. **AI-RAN Alliance 白皮書（02_problem #5，原標「◐ 站點阻擋抓取」）**：舊網址（/wp-content/uploads/2024/12/…）現在回傳網站首頁外殼；文件已搬到 ai-ran.org/documents/AI-RAN-Alliance-Whitepaper.pdf，可直接下載，已全文讀。三名詞定義可直接引白皮書，不必再經 Kundu 轉述。現檔建檔日為 2026-02，與 2024-12 版是否逐字相同未比對，引用時寫取得日期。
11. **Ericsson（02_problem #6）**：先前只讀網頁摘要。PDF 全文另有三點要一起引：訓練 "generally centralized"；Scenario 1（各自叢集）最貼近現行商用部署；同叢集／同伺服器共用是「演進選項」。只引 "share edge infrastructure in a controlled manner" 會讓人誤以為 Ericsson 主張細粒度共用。
12. **「MEC host 與基地台同址」**：ETSI GS MEC 003 沒有這句話（只有 "in or close to the network edge"）。同址的原句在 ETSI White Paper No. 28（2018）的圖 3 說明。
13. **Eunoia §5 引句（01 檔主張六）**：句子正確，但語境是「AI-for-RAN 模型與基頻在同一張 GPU 上、給予與基頻相同的優先權」。它證明「RAN 用模型的資源配置尚未處理」，不證明這些模型會在基頻以外的卡上。
14. **Near-RT RIC 的位置**：CADS v08.01 六個情境中只有 Scenario A 把 near-RT RIC 放在邊緣雲；首要情境 B 以及 C–F 都在區域雲。凡寫「Near-RT RIC 在邊緣」之處，須改成「Scenario A 的擺法」並註明非首要情境。另可補 O-RAN AIML 技術報告 5.2 的 "may run in an “edge” location" 一句。
15. **「主機不跑任何 RAN 網路元件」的措辭**：OAD 3.1 把 Near-RT RIC（含 xApp）定義為 O-RAN Network Function。若主機承載的是 xApp 類推論，這個說法與規範用語衝突；改為「不跑 O-DU／O-CU、不做基頻處理」。
16. **控制迴圈「10 ms–1 s」的出處**：是 OAD 5.3.2 與 2020 白皮書 p.5；OAD 5.2 寫的是 "in the order of 10 milliseconds or more"，且有 "use case dependent" 的限制語。
17. **O-RAN 規範並沒有把「基頻不在 GPU」當前提**：CADS 5.4.2 舉例 L1 的 FFT 可用 FPGA 或 GPU 實作並直通給 vO-DU；CADS 5.3 與 5.1.1 都把 GPU 列為加速器型態。不能寫「規範下 GPU 是留給 AI 的」。
18. **OAD 沒有 ML training host／inference host 條文**（v14.00 全文無這些詞，也無 GPU）。這兩個名詞出自 O-RAN.WG2.AIML 技術報告（informative）。

---

## 未完整讀的來源

| 來源 | 狀態 | 說明 |
|---|---|---|
| O-RAN.WG6.AAL-GAnP | ✗ | ETSI 公開目錄（TS／TR 103 8xx–104 5xx）沒有任何 WG6 文件；O-RAN 規範入口 specifications.o-ran.org/specifications 是需瀏覽器執行的單頁應用，靜態抓取只有外殼；Wayback 對 specifications.o-ran.org/download?id=* 的封存取回 20 餘筆皆非此份（受 HTTP 429 限速，其餘未取回）；7 組關鍵字搜尋沒有搜到官方下載連結。需以瀏覽器手動下載後補讀。在補讀前，任何關於 AAL-LPU、lookaside／inline 定義、加速器共用規則的句子都不能標為已核對 |
| O-RAN.WG2.AIML-v01.03 | ◐部 | 不在必讀清單，因 OAD v14 沒有 training／inference host 條文而補取。只讀 1.3 兩個定義、2.2、4 章情境清單與 capability query 一段、5 章開頭至 5.2 推論主機判準、3 章線上強化學習一句；其餘未讀。版本舊，是否有更新版未查 |
| O-RAN OAD v15.00、v16.00 | 未讀 | 本次讀的是 ETSI 公開的 V14.0.0；O-RAN 端已有更新版 |
| O-RAN CADS 的圖 7、圖 27–40、表 2–3 | 圖表讀不到 | 情境表中標「僅圖」的格子來自圖中零散文字；CADS 第三層條號為依標題順序推定（PDF 自動編號未轉出） |
| ETSI GS MEC 003 V4.1.1 | ◐部 | 逐行讀 clause 1、3–7.1.4、Annex A.1–A.2、A.6；clause 7.1.5 以後、clause 8、Annex B–E 只以關鍵字（close to、collocat、base station、radio node、deployment、GPU、accelerat）掃過 |
| ETSI White Paper No. 24 | ◐部 | 只讀「Bump in the wire」節與關鍵字命中處 |
| 3GPP TS 23.558 V20.3.0 | ◐部 | 只讀 clause 1、3.1、4.1 |
| 3GPP TS 23.548 V19.5.0 | ✓（相關條） | clause 1、3、4 全讀；clause 5 以後為 DNS／EAS 探索程序，看過目錄確認與部署位置無關 |
| 3GPP TS 23.501 clause 5.13 | ✗ 未取 | 未下載；其定義句已由 TS 23.558 clause 3.1 轉引 |
| Nokia 官方 AI-RAN 頁與新聞稿 | ✗ | nokia.com 三個網址皆 HTTP 403；Indosat／Nokia 2026-06-09 聯合新聞稿改讀 ioh.co.id 版 |
| Ericsson 官方網頁版（ericsson.com/…/ai-ran-orchestration） | ◐部 | 直接抓取回 403；網頁版只經抓取工具轉出摘要（發布日 2026-07-03）。**PDF 全文已取得並完整讀**，引文皆取自 PDF |
| AI-RAN Alliance WG3 白皮書（*AI-on-RAN: Enabling Monetizable Differentiated Connectivity for AI*，40 頁） | ◐部 | 已下載，只讀目錄與摘要首段；主題為差異化連線，與 C、D 無直接關係，未引用 |
| InterfO-RAN 圖 12、Villa 表 3、Ericsson 表格 | 圖表未能由文字檔核對 | 「at most 50%」的圖讀值、Villa 表 3 欄位對應須回 PDF 版面確認後才能引 |
| RANPilot、Federated Neuroevolution、Talosi、Shi | 本組未讀 | 不在本組必讀清單；01 檔用它們支撐主張三，須另行完整讀 |
