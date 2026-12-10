# 背景二：環境的資源規模與 RAN 屬性（研讀組 g2）

讀法與標記說明

- 所有 PDF 下載到 `g2/pdf/`，以 pdftotext 轉文字後整份讀完；網頁存於 `g2/web/`。規格書（1、2、3、5）由本組主讀者親讀；論文（4、6–24）由五位分工讀者各自從第一行讀到檔尾，筆記在 `g2/notes_R1.md`–`notes_R5.md`。
- 論文引句經程式比對（`g2/vq.py`）：686 句中 685 句為抽出文字的逐字子字串；唯一不符的一句（MX-AI Sec. V，被圖說打斷）本檔未引用。
- 引句保留 pdftotext 的斷行痕跡（行尾連字號遺失，如 `offthe-shelf`、`singleGPU`、`endto-end`；小型大寫如 `W EAVER`），未自行修補，以便回查。
- 核對欄：✓全＝全文讀完；◐部＝只讀了註明的章節；✗＝未讀到。
- 「發表處」只寫檔案上印的狀態。檔案只印 arXiv 編號者，一律不稱「已通過審查」。
- 我們的環境：單一主機、32 核、125 GB 記憶體、2 張 NVIDIA A40（各 46 GB）、Kubernetes＋Kubeflow；未部署 gNB 軟體、無射頻、無 E2／RIC。

---

## A1　邊緣雲／邊緣伺服器的官方定義與範例配置

| 來源 | 版本與條號 | 逐字原句或配置 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| O-RAN WG1 白皮書 "O-RAN Use Cases and Deployment Scenarios" | 2020-02，21 頁；Executive Summary、"Hierarchical Cloud Deployment" 段 | "The O-Cloud is the cloud computing platform comprising a collection of physical infrastructure nodes that can host the relevant O-RAN functions, the supporting software components and the appropriate management and orchestration functions."；"a regional cloud may be hosted in a data center, whereas an edge cloud often resides in traditional telco equipment rooms with limited space, power, cooling capacity, and floor loading."；"The term O-Cloud refers to an infrastructure element (or collection elements) that is based on COTS servers, uses hardware accelerator add-ons as needed, and has a software stack that is decoupled from the hardware." | O-Cloud＝COTS 伺服器＋視需要的加速卡；邊緣雲受空間、電力、散熱限制 | 白皮書非規範；未給核心數、記憶體、GPU 型號；未說邊緣雲跑 AI 訓練 | ✓全 |
| 同上 | 同上，Scenario B 段；QoE Optimization 用例 | "As part of the O-RAN cloudification work, Scenario B is currently the first priority of focus. … The O-CU and O-DU run on O-Cloud in an edge location, while the Near-RT RIC runs on a different O-Cloud in a regional location."；"ML models can be trained offline in Non-RT RIC, while model inference will be executed real-time in Near-RT RIC." | 優先情境 B 中，Near-RT RIC 在區域雲，不在邊緣；訓練在 Non-RT RIC | 對「Near-RT RIC 在邊緣」的說法不利 | ✓全 |
| O-RAN WG6 CLOUD-REF（Cloud Platform Reference Designs） | v02.00，43 頁；讀完第 1–5 章（pp.1–39），Annex ZZZ 授權條款未讀。內文標題無編號，條號依目錄順序推定 | 第 2 章："At a given location, the edge O-Cloud can scale from a single server to a clustered configuration with possibly hundreds of servers."；§3.2："The edge cloud often resides in a traditional telecommunications equipment room with limited space, cooling capacity, floor loading, and so forth." | 邊緣 O-Cloud 可以只有一台伺服器 | 沒有說單台伺服器做 AI 訓練 | ✓（第 1–5 章） |
| 同上 | Table 4-1（邊緣雲需求） | "Edge cloud: depth ≤ 450mm, height ≤ 2RU, width ≤ 19in"；"Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4"；Hardware Accelerator："Required for O-DU in the edge cloud in forms such as FPGA, ASIC, and GPU … Acceleration for functions such as LDPC encoding and decoding, and end-to-end high PHY" | 邊緣雲伺服器最低 16 核、128 GB；我們 32 核、125 GB 與此同一量級（核數高於最低、記憶體略低 3 GB） | 是「最低需求」不是典型值；加速器是給 O-DU 基頻，不是 AI | ✓ |
| 同上 | 第 5 章開頭；Table 5-3（邊緣伺服器範例） | "These platform configurations are informative examples only, not normative"；Processor "12C x86 CPU complex or better (e.g. Xeon)"；Memory "64 GB, 2400 MHz; or higher"；Expansion "At least 1x HHHL and 1x FHFL Dual Slot"；Acceleration "(inline, end-to-end HIGH PHY profile)"："NVIDIA® T4, PCIe x16/x8 Gen3, HHHL (for smaller capacity, low band deployments). NVIDIA® Tesla® V100, PCIe x16 Gen3, FHFL (for higher capacity, to enable support for multi-sector massive MIMO (100 MHz and above) with advanced beam-forming techniques)" | 官方邊緣伺服器範例含 NVIDIA GPU 插槽，12 核以上、64 GB 以上；我們的主機落在「or better／or higher」範圍內 | 資訊性範例；表中 GPU 明寫為 O-DU 的 high-PHY inline 加速，不是 AI 訓練或推論；T4 16 GB、V100 是 2020 年代初的型號，與 A40 46 GB 不同級 | ✓ |
| 同上 | §5.1.5；§5.2；Table 5-8 | "There is currently no hardware acceleration options required for the Near-RT RIC at this stage of definition but this may evolve in future."；"Kubernetes is a common implementation for container orchestration and management."；"server node scalability down to a single node for cell-site deployments"；Table 5-8："GPU Operator … (optional – leveraged only if specific Nvidia hardware support is required)" | Kubernetes 是官方參考平台的編排層；單節點是認可的規模；GPU Operator 是選配 | v02.00 明說 Near-RT RIC 當時不需要硬體加速 | ✓ |
| O-RAN WG6 CADS（Cloud Architecture and Deployment Scenarios，TR） | v08.01（PDF 2024-12 產生），59 頁；讀完 §1、§3.1–3.2、§4 全（含 4.3.1–4.3.3、4.4）、§5.1、§5.2.1、§5.3、§5.4.2、§5.4.3.1–5.4.3.10、§5.6–5.8、§6.1–6.7。未讀：§5.4.1、§5.4.4、§5.4.5、§5.5、Appendix A 本文、修訂紀錄 | §3.1 Edge Cloud："This is a location that supports virtualized RAN functions for multiple Cell Sites and provides centralization of functions for those sites and associated economies of scale. … the sites served by the Edge Cloud must be near enough to the O-RUs to meet the network latency requirements of the O-DU functions."；Cell Site："This refers to the location of Radio Units (RUs)…"；Regional Cloud："…near enough to the O-DUs to meet the network latency requirements of the O-CU and near-RT RIC." | 邊緣雲的官方定義是「位置」：由到 O-RU 的延遲決定，不是由硬體規模決定 | 定義沒有硬體門檻，因此不能靠規格「證明」某台主機是邊緣雲；Tiered Cloud 附註說這是 "conceptual … It is not an exact definition" | ◐部 |
| 同上 | §4.3.1、§4.3.2、Fig. 11 | "An example of an O-Cloud Platform is an OpenStack and/or a Kubernetes Cluster deployment on a set of COTS servers (including FPGA and GPU cards), interconnected by a spine/leaf networking fabric."；"The size of the O-Cloud Site can be from a single to thousands of O-Cloud Resources."；"Note that an O-Cloud Node could also exist as a stand-alone O-Cloud Node."；"An O-Cloud Resource Pool may also comprise one or a set of single servers without any associated O-Cloud Site Network Fabric, e.g., infrastructure deployed at a cell site."；Fig. 11 標題 "Edge O-Cloud Site deployment example without an O-Cloud Site Network Fabric (Single servers)" | 「Kubernetes＋帶 GPU 卡的 COTS 伺服器」是官方舉的 O-Cloud 例子；單一伺服器、無交換網的邊緣站是官方畫出的部署例 | 我們的主機沒有 O2／IMS／DMS 等 O-Cloud 管理介面，只符合「硬體＋Kubernetes」這一層 | ◐部 |
| 同上 | §5.3、§5.4.3.7 | "…many different types of acceleration functions, such as Low-Density Parity-Check (LDPC), Forward Error Correction (FEC), end-to-end high-PHY for O-DU, security algorithms for O-CU, and Artificial Intelligence for RIC."；"For vO-DU, vO-CU and near-RT RIC applications, hardware accelerators such as SmartNICs, FPGAs and GPUs may be required to meet performance objectives…"；"in Kubernetes we can leverage the device plugin framework" | 到 v08.01，官方已把「RIC 的 AI」列為加速用途，並說 near-RT RIC 應用可能需要 GPU；GPU 以 Kubernetes device plugin 接入（與我們做法相同） | "may be required"，非必要；沒有說訓練；沒有型號或數量 | ◐部 |
| 同上 | §6.1、§6.2、§6.7 | Scenario A："the near-RT RIC, O-CU, and O-DU functions are all virtualized on the same cloud platform"；Scenario B："The near-RT RIC is centralized further to allow for optimization based on a more global view"；"Scenario B has been selected as the one to address initially" | 只有情境 A 把 Near-RT RIC 與 O-CU／O-DU 放在同一個（邊緣）雲平台 | 情境 B 才是優先情境；情境 A 是六種之一 | ◐部 |
| Polese 等 "Understanding O-RAN"（arXiv 2202.01032v2） | 2022-08-01；本文全讀，附錄與參考文獻未逐條讀 | Sec. II-C："Specifically, the O-Cloud is a set of computing resources and virtualization infrastructure that are pooled together in one or multiple physical datacenters."；Sec. II-D："An example of deployment (i.e., Scenario B [8]) is shown in Figure 2, with the RICs deployed in the cloud, the CUs and DUs at the edge, and the RU cell sites."；"Other deployment strategies, with the RICs and the RAN nodes co-located are also possible, for example to support local and private 5G networks."；Sec. II-B："The near-real-time (or near-RT) RIC is deployed at the edge of the network and operates control loops with a periodicity between 10 ms and 1 s [25]." | 綜述同時有兩種說法：圖 2 把 RIC 放雲端；Sec. II-B 文字說 near-RT RIC 在網路邊緣；共置「也可能」，例子是私網 | 檔上印 "This work has been submitted to the IEEE for possible publication."；是綜述不是規格；沒有硬體數字 | ✓（本文） |

A1 小結：規格支持三件事——(1) 邊緣 O-Cloud 可以是單台伺服器；(2) 邊緣伺服器的最低／範例配置是 12–16 核、64–128 GB、可插 GPU，我們的主機在這個量級內；(3) Kubernetes 是參考平台。規格不支持的：範例中的 GPU 是給基頻用的；邊緣雲由位置定義而非硬體；優先情境 B 的 Near-RT RIC 在區域雲。

---

## A2　已發表研究中做 RAN 模型訓練／推論的主機配置

| 來源 | 版本與條號 | 逐字原句或配置 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| Kouchaki 等，Federated Neuroevolution O-RAN（arXiv 2506.12812） | 檔上無發表處；Sec. III-A、II | "The srsRAN software Version 21.10 runs on Ubuntu 20.04 LTS with Docker Engine Version 24.0 on a commercial offthe-shelf computer."；"We use an Intel Xeon server, 256 GB DDR5 RAM, and a dual NVIDIA RTX A6000 GPU."；"Instead of SDR hardware, we employ Zero Message Queue (ZMQ) for message passing between the srsrRAN and the srsUE software."；"We therefore introduce the FONRL employing separate computing engines within the K8s platform used for deploying O-RAN’s near RT RIC." | 單機、2 張 48 GB 級 GPU、Kubernetes、無射頻，作者稱 "a real-world O-RAN testbed"——與我們的硬體形態最接近 | 論文沒說兩張 A6000 用來做什麼；CPU 型號核數未寫；有真的 RIC／E2 與 srsRAN 軟體，我們沒有；"sequentially handles optimization requests"，並非多版本並行 | ✓全 |
| Yu 等，RANPilot（arXiv 2607.05038v3） | 檔上印 "In ACM SIGCOMM 2026 Conference (SIGCOMM ’26), August 17–21, 2026, Denver, CO, USA"；Sec. 5 | "The RAN stack is hosted on a workstation running Ubuntu 22.04.1 LTS, equipped with an Intel Xeon(R) E5-2620 v4 CPU (32 GB RAM) and an NVIDIA RTX 4090 GPU (24 GB VRAM)."；"Two USRP X310 SDRs serve as the RUs."；"The GPU VRAN consumption is roughly 1.5 GB." | 頂會論文用一台 32 GB、單張 24 GB GPU 的工作站同時放 RAN 軟體堆疊與模型訓練 | 作者稱 "workstation"，不稱邊緣；未提 Kubernetes；GPU 只報 1.5 GB 用量；有真射頻與手機；附錄自述 "has not been peer-reviewed" | ✓全 |
| Upadhyaya 等（arXiv 2205.13178v1） | 2022-05-26，檔上無發表處；Sec. III-B | "The near-RT RIC is deployed on a virtualized workstation with an Intel i9 11th Gen Processor, 64 GB of RAM, an Nvidia RTX A-5000 GPU to handle AI functionality, and 1 TB of storage capacity."；"Our testbed adopts the near-RT RIC software package with individual components being deployed as Kubernetes pods." | Near-RT RIC 主機被配置成「一台工作站＋1 張 GPU＋Kubernetes」 | 全文 "GPU" 只出現這一次；兩個示範 xApp（KPIMON、輪詢切片）都沒有 ML；只能當「怎麼配置」的證據，不能當 GPU 負載證據 | ✓全 |
| Talosi 等（arXiv 2603.13567v1） | 2026-03-13，檔上無發表處；Sec. III-A、IV-A、IV-B.3 | "Four Quanta D51B-1U servers, each with two Intel Xeon E5-2600 v3 processors, 32 GB of RAM, and a 500 GB hard drive, are used in the testbed."；"All perception inference, data processing, and trajectory generation run on two workstations used for model training and testing."；"The workstations are equipped with an NVIDIA RTX 4070 GPU, enabling efficient handling of high-resolution 3D data and AI inference tasks."；"…forwarded to the Remote server located at the edge." | 邊緣 AI 主機與 RAN 主機分開；邊緣 AI 主機是帶消費級 GPU 的工作站 | Xeon／32 GB 是 RAN 主機（無 GPU），RTX 4070 是另外兩台工作站（CPU／RAM 未寫），兩句不可併成一台；模型是機器人視覺，不是 RAN 模型；未量測 AI | ✓全 |
| Shi 等（Ericsson，arXiv 2607.02523v1） | 2026-05-06，檔上無發表處；Sec. I、II、IV | "We conduct our experiments on an NVIDIA RTX A6000 GPU with 48 GB of VRAM, representative of the singleGPU accelerators deployed at regional NOCs and edge aggregation points [3]."；"A gap therefore remains in understanding the resource envelopes and configuration trade-offs for LLM finetuning on the single-GPU accelerators typically available at telecom edge sites."；Abstract："deploying GPUs at cell sites is fundamentally constrained by power, cooling, space, and weight limitations" | 設備商作者把「單張 48 GB GPU」當成電信邊緣站的代表配置；沒有任何 RAN 元件也自稱 "an edge-representative single-GPU setting" | "typically available" 一句沒有引用；另兩句只引 [3]（NVIDIA EGX 產品簡介），屬作者主張；CPU／RAM／編排未寫；模型是維運問答 LLM | ✓全 |
| Kundu 等（NVIDIA，arXiv 2501.09007） | 檔上印 "This work has been submitted to the IEEE for possible publication."；Sec. III、IV、V | "In Figure 4, the MGX GH200 server is equipped with 2 GPUs."；"MIG technique is used to segmentize the first GPU into two instances: the first GPU instance utilizes up to 40% of the total GPU 1’s resources to execute the 5G RAN workload, while the second GPU instance executes AI workloads on the remaining 60% of the total GPU 1’s resources."；"Offline training of large AI models may happen in the cloud, while online training and inference need to occur in realtime at the edge nodes with integrated computing capabilities."；"…commercial grade cloud operating system (e.g., Kubernetes)…" | 一台 2 GPU 伺服器是廠商的 AI-RAN 概念驗證配置；Kubernetes 是其參考架構舉的例子 | 概念驗證只跑 LLM 推論，只報 GPU 使用率曲線；「線上訓練在邊緣」是 Sec. III 的需求陳述，未示範 | ✓全 |
| Groen 等，TRACTOR+（arXiv 2312.07896v2） | 檔上印 "This paper has been submitted to IEEE for possible publication."；Sec. 3、4.2 | "All computations run on an NVIDIA A100 GPU."；"This near-RT RIC is structured as Docker containers within the ColO-RAN LXC…" | 模型訓練與推論計時用單張 A100 | 這句在 Model Training 小節；A100 主機完全未描述；線上 xApp 用什麼硬體沒寫；無 Kubernetes | ✓全 |
| Irazabal 等，MX-AI（arXiv 2508.09197v1） | 2025-08-08，檔上無發表處；Sec. III、IV | "Local 70–72B models (llama3.3:70b-q4, qwen2:72b) delivered strong coherence with end-to-end latencies around 12–14 secs on 40 GB VRAM, offering a viable on-prem option with full data control."；"We attach lightweight watchers to Kubernetes resources—including native objects and custom resource definitions (CRDs)…" | SMO 層本地推論需要約 40 GB 級顯存；平台有 Kubernetes | GPU 型號、張數、CPU、RAM 全未寫；只做推論 | ✓全 |
| Lo Schiavo 等，YinYangRAN（Zenodo 作者版） | 檔上未印發表處（Beaver、Weaver 的參考文獻引為 IEEE INFOCOM 2024）；Sec. VI、III-A、IV | "The O-Cloud server is an HP server with an Intel Xeon Gold 6240R CPU at 2.4GHz with 16 cores and an NVIDIA A100 GPU."；"We consider an O-Cloud platform comprising one GPU that runs two services at the same time…" | 被稱為 "O-Cloud server" 的主機＝16 核＋1 張 A100 40 GB | 主機記憶體、Kubernetes 未寫；圖 8 另畫 "SMO server" 方塊，是否另一台機器未說明 | ✓全 |
| Yao 等，Beaver（arXiv 2610.02522v1） | 2026-10-01，檔上無發表處；Sec. 5、Table 2 | "Most experiments are conducted on server #1 (srv1) with an H200 (Hopper) GPU, and our cross-GPU study considers server #2 (srv2) with an A100 (Ampere) GPU, a DGX Spark with a GB10 (Grace-Blackwell) Superchip, and a GH200 (Grace Hopper) Superchip." | 每個實驗＝一台機器一張 GPU | 核數、主機記憶體、編排未寫 | ✓全 |
| Xue 等，Weaver（arXiv 2609.35276v1） | 2026-09-28，檔上無發表處；Sec. 7.1、7.2 | "…on a 48-SM DGX Spark, using band n78 (3.5 GHz TDD, 40 MHz)…"；"…an eight-site GPU-backed 5G testbed, with one NVIDIA L40S GPU (48 GB) at each site." | 每站一張 48 GB GPU 是作者設定的 AI-RAN 站點配置；L40S 與 A40 同為 48 GB 級 | CPU、RAM、Kubernetes 未寫 | ✓全 |
| Bensalem 等（arXiv 2601.17534v1） | 2026-01-24，檔上無發表處；Sec. V | "All of the Edge Cloud nodes are assumed to have 32 CPU cores and 32 GB of RAM."；"In the Edge Cloud we assume 2 ORAN-worker nodes, and 2 ML-worker nodes for ML model inference." | 模擬研究把邊緣雲節點設為 32 核 | 是假設值（"assumed"）；無 GPU；邊緣只做推論，訓練在 Central／Regional Cloud | ✓全 |
| Obiuwevwi 等（arXiv 2607.01583） | 檔上無發表處；Sec. IV-A | "All experiments used a commodity workstation (Ubuntu 22.04, Intel Core i7-11th Gen, 32 GB RAM) running OAI CN5G, two OAI gNB instances (RFsim, Band 78, 106 PRBs), two OAI UEs, and the FlexRIC Near-RT RIC, coordinated via RIC Workbench." | 一台 32 GB 工作站承載整個 RIC 內推論實驗 | 全文未提 GPU（也未說「沒有 GPU」）；模型是 LR／MLP | ✓全 |
| REAL（arXiv 2502.00715） | 檔上無發表處；Sec. IV-B | "We run our environment via virtualization on a 24-core, 32-thread Intel(R) Core(TM) i9-14900K CPU."；"…the limited computational resources on one PC would propose a limitation." | 單台 PC 承載 RIC＋srsRAN＋線上強化學習訓練 | GPU、RAM、Kubernetes 未寫 | ✓全 |
| FROST（arXiv 2310.11131） | 檔上無發表處；Sec. IV | "The first included: Intel Core i7-8700K, 64 GB DDR4 DRAM (4×16 GB DIMMs at 3600 MHz), Nvidia GeForce RTX 3080 …"；"The second is: Intel Core i9-11900KF, 128 GB DDR4 DRAM (4 × 32 GB DIMMs at 3200 MHz), Nvidia GeForce RTX 3090 …" | 自稱 O-RAN ML 管線研究的主機＝單張消費級 GPU 的桌機 | 無 RAN 元件、無 Kubernetes | ✓全 |
| Polese 等，ColO-RAN（arXiv 2112.09559） | 檔上印 "This work has been submitted to the IEEE for possible publication."；Sec. 3.2、Fig. 2 | "The SMO (left) features three compute nodes to train large ML models, 64 Terabyte of storage for models and datasets, and the xApp catalogue."；圖 2 標籤 "2x NVIDIA DGX A100"、"SuperMicro server w NVIDIA V100"；"…it does not require a full Kubernetes deployment, contrary to the O-RAN Software Community (OSC) RIC…" | 大型測試床把訓練放在 SMO 側的專用 GPU 節點 | 訓練在 SMO（中央）不在邊緣；無 Kubernetes；規模遠大於我們 | ✓全 |
| Shah 等，CAORA（arXiv 2507.09124） | 檔上無發表處（C2AIR 參考文獻 [4] 引為 IEEE Open J. Commun. Soc., vol. 6, 2025）；Sec. VII-A | "For the simulation environment, we adopt the MIG 1g.5gb profile of the NVIDIA A100-SXM4-40GB GPU, which supports up to seven MIG instances…"；Table III "21 MIGs" | 模擬中的資源池＝3 張 A100 等量 | 純模擬的參數，沒有實體主機 | ✓全 |
| C2AIR（arXiv 2611.08739v1）、HAF（arXiv 2605.07547v1） | 檔上皆只印 arXiv；C2AIR Sec. V-A；HAF Sec. IV | C2AIR："Sites 1 to 4 have 1, 2, 2, and 3 NVIDIA A100-SXM4-80GB GPUs [28]."；HAF："We build a discrete-event simulation environment with six heterogeneous nodes…" | 數值／模擬研究把每個站設為 1–3 張 GPU | 都是模型參數，不是實機 | ✓全 |

### 硬體對照表

| 論文 | 年份（檔上日期） | GPU | CPU／RAM | 編排 | 這台主機做什麼 | 是否也跑基頻 |
|---|---|---|---|---|---|---|
| 我們的環境 | — | 2× A40（各 46 GB） | 32 核／125 GB | Kubernetes＋Kubeflow | RAN 模型訓練與推論 | 否（無任何 RAN 軟體） |
| Fed. Neuroevolution | 檔上無年份 | 2× RTX A6000 | Intel Xeon（型號未寫）／256 GB | Kubernetes（RIC）＋Docker | near-RT RIC、DRL xApp 與演化優化 xApp | srsRAN 軟體在所述電腦上，ZMQ 無射頻；GPU 是否做基頻未寫 |
| RANPilot | 2026 | 1× RTX 4090（24 GB） | Xeon E5-2620 v4／32 GB | 未寫 | srsRAN、Open5GS、增強模型訓練 | 主機跑 srsRAN（CPU）；GPU 未參與基頻 |
| Upadhyaya 等 | 2022 | 1× RTX A-5000 | i9 11 代／64 GB | Kubernetes | near-RT RIC（未跑 ML） | 否，RAN 在別的運算節點 |
| Talosi 等 | 2026 | RTX 4070（張數未寫） | 工作站未寫；RAN 伺服器 2× Xeon E5-2600 v3／32 GB | 未寫 | 機器人視覺推論、模型訓練與測試 | 否，基頻在另外四台 |
| Shi 等 | 2026 | 1× RTX A6000（另 4× 驗證） | 未寫 | 未寫 | LLM 微調與評估 | 無 RAN |
| Kundu 等 | 約 2025 | MGX GH200，2 GPU | 未寫 | 參考架構舉 Kubernetes；PoC 未寫 | Aerial 基頻＋LLM 推論 | 是（GPU 1 的 MIG 分區，上限 40%） |
| TRACTOR+ | 2025（v2） | A100（張數未寫） | 未寫 | 未寫（RIC 為 Docker／LXC） | 分類器訓練、推論計時 | 未寫 |
| MX-AI | 2025 | 未寫（約 40 GB 顯存） | 未寫 | Kubernetes（資源監看） | SMO 層 LLM 推論 | 未寫 |
| YinYangRAN | 檔上無；被引為 2024 | 1× A100 40 GB | Xeon Gold 6240R 16 核／未寫 | 未寫 | GPU LDPC 解碼＋TES-RNN 推論 | 是（只有 LDPC／FEC） |
| Beaver | 2026 | 每次 1 張：H200／A100／GB10／GH200 | EPYC 9355、Xeon Gold 6348／未寫 | 未寫 | Aerial L1＋LLM 推論 | 是（完整 L1） |
| Weaver | 2026 | DGX Spark；1× L40S；8× L40S（每站 1 張） | 未寫 | 未寫 | DGX Spark：OAI＋LDPC；L40S：OPT 訓練 | DGX Spark 是；L40S 上只重播 RAN 佔用序列 |
| Bensalem 等 | 2026 | 無 | 32 核／32 GB（假設） | 文中舉 Kubernetes | 模擬中的邊緣推論節點 | 模擬 |
| Obiuwevwi 等 | 檔上無年份 | 未提 | i7 11 代／32 GB | Docker Compose | OAI 核網、2 gNB（RFsim）、FlexRIC、xApp 推論 | 是（CPU，RF 模擬） |
| REAL | 檔上無年份 | 未寫 | i9-14900K 24 核／未寫 | Docker | OSC RIC、srsRAN、PPO 線上訓練 | 是（CPU，ZeroMQ） |
| FROST | 檔上無年份 | RTX 3080；RTX 3090 | i7-8700K／64 GB；i9-11900KF／128 GB | 未寫 | 16 個 CNN 訓練與推論 | 無 RAN |
| ColO-RAN | 檔上無年份 | 2× DGX A100＋V100 伺服器 | 未寫 | 無 Kubernetes（LXC） | SMO 側離線訓練 | 否，基頻在 Colosseum SRN |
| CAORA／C2AIR／HAF | 2025–2026 | 模擬：21 個 MIG；每站 1–3 張 A100-80GB；六節點 | — | — | 模擬 | 模擬 |

A2 小結：本次讀到的範圍內，做 RAN 模型訓練或推論的實機主機多為「一台機器、1–2 張 24–48 GB 級 GPU、32–256 GB 記憶體」；我們的 2×A40／32 核／125 GB 落在此範圍內，最接近 Fed. Neuroevolution（2×A6000＋Kubernetes，無射頻）。但作者對這些主機的稱呼多是 "workstation"、"commodity workstation"、"one PC"、"COTS computer"；自稱邊緣或 O-Cloud 的只有 YinYangRAN（"O-Cloud server"）、Shi（"edge-class GPU"）、Talosi（"Remote server located at the edge"）、Weaver（每站一張）。Kubernetes 明寫的只有 Fed. Neuroevolution 與 Upadhyaya；本次讀到的範圍內未見任何一篇使用 Kubeflow，也未見量測訓練與推論在同一張 GPU 上互相競爭。

---

## A3　O-RAN 官方參考實作的軟體基礎與我們的平台

| 來源 | 版本與條號 | 逐字原句或配置 | 能證明什麼 | 限制 | 核對 |
|---|---|---|---|---|---|
| O-RAN SC AIMLFW 文件（docs.o-ran-sc.org，aiml-fw-aimlfw-dep） | 首頁、Overview、Installation Guide、Release Notes、RANPM 指南、5 個元件 overview，各頁整頁讀完 | Hardware Requirements："16 cpu cores / 32 GB RAM / 60 GB harddisk"（Ubuntu 24.04）；安裝腳本 `bin/install_traininghost.sh`；Pod 位於 `kubeflow` 與 `traininghost` 命名空間 | 官方參考實作的訓練主機是單機 Kubernetes＋Kubeflow，最低 16 核／32 GB；我們的 32 核／125 GB 高於此門檻，軟體基礎相同 | 文件沒有 GPU 需求；`architecture.html`、`user-guide.html`、`developer-guide.html` 不存在（404） | ✓全（所列頁面） |
| 同上 | Installation Guide；Kubeflow adapter overview | "Once submitted, the pipeline runs within Kubeflow, leveraging AIMLFW's orchestration capabilities…"；"A pipeline must be defined in code (e.g., Python) using Kubeflow Pipelines SDK."；"This module is responsible for providing connectivity to Kubeflow for creating AI/ML training pipelines and executing AI/ML training jobs"；"Deploy trained qoe prediction model on Kserve"；"Any subsequent training requests will be considered retraining" | 訓練走 Kubeflow Pipelines、推論走 KServe、支援再訓練——與我們平台同一條軟體路徑 | 範例模型是 QoE 預測（TensorFlow），規模很小 | ✓全 |
| 同上 | Installation Guide；Release Notes（K release） | "Standalone InfluxDB Installation and Prepare Non-RT RIC DME as a Data Source"；"Align with Specification as per R1AP v6.0; Exposure of AIMLFW over R1 interface" | AIMLFW 掛在 Non-RT RIC／R1 一側 | 文件沒有明寫部署位置；「在 SMO／Non-RT RIC 側」是由 R1、DME 推得。這支持「中央側訓練用 Kubeflow」，不支持「邊緣站用 Kubeflow」 | ✓全 |
| Samsung Research 部落格（AIMLFW 介紹，整頁）；O-RAN SC wiki AIMLFW 概覽頁 | 整頁讀完 | "The project was motivated by the study presented in the technical report by O-RAN alliance Working Group 2 (WG2) dealing with Non-Real-Time (NRT) RIC"；"The Training Host Platform requires a Training Platform Service (TPS) for model training, and we used Kubeflow Pipeline [6] for the purpose in the initial version."；"Therefore, we used KServe [7] for Inference Platform Service (IPS) to serve models on RIC platform."；wiki 列 "Kserve adapter for near-RT RIC: aiml-fw/aihp/ips/kserve-adapter" | 選 Kubeflow／KServe 是專案方自己的說明；KServe 用於 RIC 平台上的推論 | 部落格非規格；原定的 kickoff 簡報網址 404，未讀到 | ✓全（兩頁）；簡報 ✗ |
| CLOUD-REF v02.00 §4.1、§5.2；CADS v08.01 §4.3.3、§5.3 | 見 A1 | "Kubernetes for container deployments"；"Kubernetes is a common implementation for container orchestration and management."；"in Kubernetes we can leverage the device plugin framework" | Kubernetes 與 device plugin 是規格層級的參考做法 | 規格未提 Kubeflow 或 KServe | 見 A1 |
| Understanding O-RAN | Sec. III、VI | "The OSC near-RT RIC is based on multiple components running as microservices on a Kubernetes cluster [71]."；"All the AI/ML models are required to go through an offline training phase…"；"However, this does not preclude online training, which is still supported by O-RAN provided that it is only used to finetune and update a model previously trained offline [21, 131]."；"…they are published and stored in an AI/ML catalog on the SMO/non-RT RIC." | 參考 RIC 以 Kubernetes 為底；線上訓練僅限微調已離線訓練過的模型 | 沒有文字把線上訓練放在邊緣 | ✓（本文） |

A3 小結：「Kubernetes＋Kubeflow Pipelines＋KServe」與 O-RAN SC 官方 AI/ML 框架同源，這點有直接文件證據。但該框架定位在 Non-RT RIC／R1 一側的訓練主機，不能用它證明「邊緣站會跑 Kubeflow」。

---

## B　沒有部署網元仍被稱為 RAN 實驗的先例

**YinYangRAN（Lo Schiavo 等）**　真的部分：一台 HP 伺服器上的 GPU LDPC／FEC 解碼（未具名的 "commercial solution"）、FlexRAN CPU 備援、MPS／MIG 重配置量測、TES-RNN 推論。來自 trace 的部分：以 Falcon 與 5GSniffer 記錄的基地台負載，"A 24-hour cell load snapshot of the aggregated load of 4 cells from a large operator in a major European city."。模擬部分：RU 與 UE，無射頻、無核網。作者原句：Sec. VI "RUs and UEs are simulated following real-world wireless load patterns like those presented in §III-C. To this end, we encode and modulate the corresponding user data according to the 5G specification and add noise to match the observed patterns."；Sec. VIII "Tests with real RAN workloads show that YinYangRAN significantly outperforms traditional GPU sharing models…"。全文無 limitations 段。發表處：檔上未印（他人引為 IEEE INFOCOM 2024）。✓全

**Beaver（Yao 等）**　真的部分：NVIDIA Aerial L1（release 25-3）在 GPU 上執行、vLLM 服務 Llama-3.3-70B、Nsight 量測每 slot 延遲。來自 trace 或規格的部分：廠商測試向量與兩個公開 trace（各重播 30 秒）。合成部分：把同一向量複製到 N 個 cell；無 RU、UE、空口、L2 以上。作者原句：App. A "The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."；Sec. 6.2 "We replay two public traces that capture complementary sources of variation."；Sec. 5 "…they provide conservative stress tests for Beaver."。無 limitations 段。發表處：檔上只印 arXiv v1（2026-10-01）。✓全

**Weaver（Xue 等）**　真的部分：DGX Spark 上的 OAI gNB 堆疊＋SionnaRK GPU LDPC；一次小型空口（USRP B210＋兩支手機）；L40S 上真實的 OPT 訓練。來自 trace 的部分：TRACTOR 流量與通道、WiNTECH'23 流量。重播／模擬部分：跑訓練的 L40S 上，RAN 以先前錄下的 SM 保留序列代表；128–512 站為模擬器。作者原句：Sec. 7.1.2 "Here, we use a datacenter grade GPU, an NVIDIA L40S, and replay the earlier RAN SM-reservation traces (rescaled to the L40S SM count) to train a OPT-13B [83] configured with 12 layers"；Sec. 7.2 "We replay the SM-reservation traces from §7.1.1, rescaled to the L40S SM count, to reproduce millisecond-scale RAN compute dynamics."；Table 6 標題 "L40S training under recorded RAN SM reservations."。App. F 的三項 limitations（收斂範圍、單一營運商、廠商相依）都不涉及重播；作者並未把「訓練 GPU 上沒有 RAN」列為限制。與即時 RAN 同卡共置的只有合成的 64-GEMM 鏈。發表處：檔上只印 arXiv v1（2026-09-28）。✓全

**CAORA（Shah 等）**　真的部分：無（純 Python）。來自 trace 的部分：巴塞隆納公開資料集的 RNTI 數，"RAN demand is derived from normalized RNTI counts, where temporal RNTI values are scaled linearly to the [0, 1] interval through min-max normalization."。合成部分：GPU 以 MIG 建模；"AI demand follows a synthetic representative periodic pattern"；NRT-RIC 與 xApp 是 Python 模組。作者原句：Abstract "Using real-world 5G traffic traces from Barcelona, our trace-driven simulations demonstrate that CAORA achieves near 99% fulfillment of RAN demands…"；Sec. VII-A "We simulated realistic O-RAN infrastructure dynamics…"。無 limitations 段。發表處：檔上未印（C2AIR 引為 IEEE OJ-COMS vol. 6, 2025）。✓全

**C2AIR（Altarazi、Abdel-Rahman）**　真的部分：無。來自規格／公開量測的部分："NVIDIA Aerial SDK 23-1 runs 12 average-load or 6 peakload 100 MHz 4T4R cells on one A100X GPU [29]…"、MLPerf 推論數字。合成部分：全部需求分布。作者原句：Sec. V "No demand data are sampled: the distribution parameters are set from the published measurements by the method of moments…"；"Because the evaluation uses the distributions assumed by C2 AIR, its plans meet their targets by construction…"；Sec. VI-J "The evaluation also exposes three limits of a static single-interval model."。發表處：檔上只印 arXiv v1（2026-11-05）。✓全

**HAF（Li、Wu、Simeonidou）**　真的部分：只有擔任放置代理的開源 LLM。來自 trace 的部分：AI 請求 "are drawn from the Azure LLM inference trace [15]"。合成部分："We build a discrete-event simulation environment with six heterogeneous nodes…"；"requests are synthetic with URLLC and eMBB hard deadlines per 3GPP TR 38.913 [16]."。無 limitations 段。發表處：檔上只印 arXiv v1（2026-05-08）。✓全

**Bensalem 等**　真的部分：無。合成部分："We employ an event-based simulator with interarrival and service times following a negative exponential distribution…"；六個模型的參數為設定值。作者原句：Sec. VI "Future work will focus on testbed validation and security-aware reward design."。動機句 "To stay effective, RAN-optimization models (e.g., those driving beamforming or hand-over decisions) require frequent re-training on fresh data." 及前一句 "can change in minutes" 皆無引用。發表處：檔上只印 arXiv v1（2026-01-24）。✓全

**FROST**　真的部分：兩台桌機上 16 個 CNN 的訓練、推論與功耗量測。資料集：CIFAR-10。RAN 部分：完全沒有。作者原句：Sec. IV-A "CIFAR-10, even though not directly related to O-RAN and the optimisation of a 5G network, was chosen due to the large availability of existing models from the community."；Abstract "…a solution for energyaware ML pipelines that adhere to O-RAN’s specifications and principles."。作者只承認資料集與 O-RAN 無關，未把缺少 RAN 元件列為限制。發表處：檔上未印。✓全

**Obiuwevwi 等**　真的部分：OAI 核網、兩個 OAI gNB、兩個 UE、FlexRIC、xApp 內推論與延遲量測。模擬／合成部分：RF 模擬模式；訓練資料 "This dataset is synthetic and rule-structured."。作者原句：Sec. III-E "…results characterize AI inference feasibility within the Near-RT RIC software path, not production end-to-end latency."；Sec. VI "Limited testbed scale. Experiments used RF simulation on a single workstation with few gNBs and UEs; over-the-air propagation, dense deployments, and heterogeneous hardware introduce dynamics not captured here."。發表處：檔上未印。✓全

**REAL**　真的部分：OSC RIC、srsRAN、Open5GS、PPO 訓練。模擬部分：ZeroMQ 取代 SDR，GNU Radio 通道模型。作者原句：Abstract "…a lightweight O-RAN testbed"；Sec. VII "Additionally the constraints imposed by not using SDRs particularly in handling increased numbers of UEs due to ZeroMQ."。發表處：檔上未印。✓全

**ColO-RAN**　真的部分：Colosseum 上的 SDR、srsRAN／SCOPE、OSC RIC（Bronze）、E2；Arena 空口（1 基地台＋3 支手機）。模擬部分：通道由 MCHEM 以 FPGA 模擬；流量由 TGEN 產生。作者原句：Abstract "…the first publicly-available large-scale O-RAN testing framework with software-defined radios-in-the-loop."；Sec. 6 "…performing online training on a production RAN may be something a telecom operator cannot afford…"。發表處：檔上印 "This work has been submitted to the IEEE for possible publication."。✓全

**A2 各篇的 RAN 真實度（細節見 A2 表）**　Fed. Neuroevolution：srsRAN＋ZMQ 無射頻、真 RIC，作者稱 "a real-world O-RAN testbed"。RANPilot：真射頻與手機，"All results presented in this section are based on real-world KPM traces and over-the-air experiments."。Shi：無任何 RAN 元件，僅資料集。TRACTOR+：手機在商用 5G 上錄的流量於 Colosseum 重播，"While we do not cover all possible use cases in this work, we believe using select cases of real traffic is a better starting point than using statistical based traffic generation."。MX-AI："…three OAI user equipments (UEs) replaying enhanced mobile broadband (eMBB) and ultra reliable low latency communication (URLLC) traces…"。

### 主張 RAN 屬性的做法分級表

| 級 | 做法 | 本次讀到的例子 | 發表狀態（檔上所印） | 與我們的距離 |
|---|---|---|---|---|
| 一 | 真射頻＋真 UE＋真 RAN 軟體 | RANPilot；ColO-RAN 的 Arena 部分；Upadhyaya；Talosi | RANPilot 印 SIGCOMM '26；其餘 arXiv 或 submitted | 遠 |
| 二 | 真 RAN 軟體堆疊，射頻以 RF 模擬／ZMQ／通道模擬器取代 | Fed. Neuroevolution；Obiuwevwi；REAL；ColO-RAN 與 TRACTOR+（Colosseum）；MX-AI；Weaver 的 DGX Spark 部分 | 皆 arXiv 或 submitted | 遠（我們沒有 RAN 軟體） |
| 三 | 只跑真的基頻運算核心，RU／UE 模擬或用測試向量，負載形狀來自 trace | YinYangRAN；Beaver；Kundu PoC | YinYangRAN 被引為 INFOCOM 2024；其餘 arXiv 或 submitted | 中（我們沒有基頻核心） |
| 四 | 實機上跑真的 AI 工作，RAN 只以重播的佔用序列代表 | Weaver 的 L40S 與八站訓練實驗 | arXiv | 最近：若我們重播 RAN 佔用／到達序列，屬這一級 |
| 五 | 純模擬，輸入來自真實 trace | CAORA；HAF（AI 側 trace，RAN 側合成） | CAORA 被引為 IEEE OJ-COMS 2025；HAF arXiv | 我們有實機，比這一級多 |
| 六 | 純數值／模擬，參數取自規格或公開量測 | C2AIR；Bensalem | arXiv | 同上 |
| 七 | 無任何 RAN 元件，僅以動機與部署位置敘述連到 RAN | FROST（CIFAR-10）；Shi（維運 LLM） | arXiv | 我們若不加任何 RAN 來源的輸入，就落在這一級 |

---

## 末節

### 對我們環境的對照

有先例的項目

- 單台伺服器作為邊緣 O-Cloud：CLOUD-REF 第 2 章、CADS §4.3.2 與 Fig. 11。
- 32 核／125 GB 的量級：CLOUD-REF Table 4-1 最低 16 核／128 GB、Table 5-3 範例 12 核／64 GB 以上；AIMLFW 最低 16 核／32 GB。
- 一台主機 1–2 張 24–48 GB 級 GPU 做 RAN 相關訓練或推論：Fed. Neuroevolution（2×A6000）、Shi（1×A6000）、YinYangRAN（1×A100）、Weaver（每站 1×L40S）、Kundu（2 GPU）。
- Kubernetes 作為編排層：CLOUD-REF §5.2、CADS §4.3.1；論文中 Fed. Neuroevolution、Upadhyaya。
- Kubeflow Pipelines＋KServe：O-RAN SC AIMLFW。
- 不部署完整網路仍稱 RAN 實驗：第三至七級各有例子；跑訓練的 GPU 上完全沒有 RAN 軟體、只重播 RAN 佔用序列的做法，有 Weaver L40S 實驗。
- 無任何 RAN 元件而自稱邊緣／O-RAN 情境：Shi、FROST。

本次讀到的範圍內未見先例的項目

- 邊緣站主機上跑 Kubeflow：AIMLFW 在 Non-RT RIC／R1 側；論文中未見任何一篇用 Kubeflow。
- A40 這個型號。
- 訓練與推論在同一張 GPU 上競爭的量測。
- 規格把邊緣雲 GPU 指定給 AI 訓練：CLOUD-REF 的 GPU 是基頻加速；CADS v08.01 只說 near-RT RIC 應用 "may be required"。
- 完全沒有基頻運算核心、也沒有 RAN 軟體，卻刊登在經審查場合且以 RAN 實驗為名的實機研究：第四級的 Weaver 只是 arXiv，且同一篇另有真 RAN 的部分支撐；第七級兩篇皆 arXiv。本次讀到、檔上或他人引用顯示已刊登的只有 RANPilot（第一級）、YinYangRAN（第三級）、CAORA（第五級）。

因此較站得住的寫法是：硬體與軟體基礎「與 O-RAN 邊緣 O-Cloud 參考配置及官方 AI/ML 框架同一量級、同一軟體路徑」，RAN 屬性來自負載（模型、到達序列、時限）而非網元；不宜寫「等同邊緣 RAN 站台」。

### 讀全文後對先前說法的更正

對照檔：`paper/11實驗重新調整/方法計畫討論/01_RAN環境證明方法以及相關其他RAN研究的實驗設定.md`。

1. 「Understanding O-RAN 圖 2 顯示 Near-RT RIC 在邊緣雲」不準確。圖 2 是情境 B，原文 "with the RICs deployed in the cloud, the CUs and DUs at the edge"。可引的是 Sec. II-B 的文字 "deployed at the edge of the network"，以及共置「也可能」一句。
2. WG1 白皮書、CLOUD-REF、CADS 的優先情境 B 都把 Near-RT RIC 放在區域雲；只有情境 A 與 O-CU／O-DU 同平台。
3. CLOUD-REF Table 5-3 的 T4／V100 是 O-DU high-PHY inline 加速，不是 AI；v02.00 §5.1.5 說 Near-RT RIC 當時不需硬體加速。要引「RIC 的 AI 用 GPU」應改引 CADS v08.01 §5.3、§5.4.3.7。
4. 與我們主機最接近的規格數字是 Table 4-1 的最低需求（16 核／128 GB），不是 Table 5-3。
5. AIMLFW 最低 16 核／32 GB、無 GPU 需求，定位在 Non-RT RIC／R1 側；它支持「訓練用 Kubeflow」，不支持「邊緣用 Kubeflow」。
6. YinYangRAN 會議版沒有寫馬德里，也沒有寫 trace 是作者自己錄的；GPU 解碼器未具名；「一台伺服器」非字面所述（圖 8 另有 SMO server 方塊）；共置的 ML 只有一個推論模型，沒有訓練。
7. Beaver 的測試向量是一個 cell 一個 slot，"it is not a multi-slot traffic trace"；無空口、無端到端 RAN；"End-to-End Evaluations" 指 LLM 服務堆疊。
8. Weaver 作者沒有把重播當限制；「L40S 上沒有 RAN」「在 DGX Spark 上錄的」是我們的推論；與即時 RAN 同卡的只有合成 GEMM 鏈；摘要的 83% 出自重播實驗；Sec. 7.2.2 的跨站適應依 App. D.4 是模擬器結果。
9. CAORA 的「21 MIG」是總資源上限（每張 A100 七個），是建模不是實機；NRT-RIC 是 Python 模組。
10. C2AIR 的 "9,600 cellular towers" 只用來定谷值係數；全篇不取樣需求資料。
11. Bensalem 的 32 核／32 GB 只是邊緣節點的假設，無 GPU；訓練在 Central／Regional Cloud，不能當「邊緣共置再訓練」的先例；"can change in minutes" 無引用。
12. Obiuwevwi 沒有寫「沒有 GPU」，只是全文未提；"AI Inference Is Not the Bottleneck" 是 Sec. V-A 標題，不是實驗結論句。
13. FROST 作者承認的只有資料集與 O-RAN 無關。
14. REAL 有預訓練階段再接線上訓練，不是純線上。
15. ColO-RAN 不用 Kubernetes，也沒有做「模擬對比實機」的比較；訓練在 SMO 側。
16. Fed. Neuroevolution：「多個模型版本並行」不準確（"sequentially handles optimization requests"）；論文沒說 A6000 用途；RAN 無射頻。
17. RANPilot 的 29 分鐘是被動式基線的 "AI downtime"，其中 25 分鐘是資料收集，不是訓練時間；GPU 用量只有約 1.5 GB。
18. Upadhyaya 的 GPU 沒有在任何實驗中使用。
19. Talosi 的 Xeon／32 GB 與 RTX 4070 是兩組不同的機器；模型不是 RAN 模型。
20. Shi 的「電信邊緣站典型為單 GPU」無引用或只引廠商產品簡介。
21. Kundu：未來工作句在 Sec. VI 不在 Sec. V；「線上訓練在邊緣」是需求陳述，PoC 只有推論；30–40%→近 100% 是 Aarna 產品敘述。
22. TRACTOR+：「模型在 A100 上服務」不準確，原句在訓練小節，線上 xApp 硬體未寫。
23. 發表狀態：FROST、Obiuwevwi、REAL、C2AIR、HAF、Bensalem、Beaver、Weaver、Fed. Neuroevolution、Upadhyaya、Talosi、Shi、MX-AI 的檔上都沒有印刊登處；Understanding O-RAN、ColO-RAN、Kundu、TRACTOR+ 印的是 "submitted to the IEEE"。這些在所讀版本上都不能寫「已通過審查」，需另查正式刊登版。

### 未完整讀的來源

| 來源 | 狀態 | 說明 |
|---|---|---|
| CADS v08.01 | ◐部 | 未讀 §5.4.1（網路）、§5.4.4（儲存）、§5.4.5（通知）、§5.5（同步）、Appendix A 本文、修訂紀錄；與問題相關章節已全讀 |
| CLOUD-REF v02.00 | ◐部 | 第 1–5 章全讀；Annex ZZZ（授權條款）未讀。只取得 v02.00，較新版本未讀 |
| Understanding O-RAN | ◐部 | 本文全讀；附錄與參考文獻未逐條讀；讀的是 arXiv v2 |
| AIMLFW kickoff 簡報 | ✗ | 原 wiki 連結 404（wiki 已遷移）；改讀文件站、Samsung 部落格、wiki 概覽頁 |
| AIMLFW `architecture.html`、`user-guide.html`、`developer-guide.html` | ✗ | 三頁皆 404，文件站無此頁 |
| YinYangRAN | ✓全（作者版） | curl 取 Zenodo 得 403，改以另一抓取方式取得作者版 PDF（10 頁）；IMDEA 典藏庫檔案不開放；IEEE 正式版未讀 |
| O-RAN WG2 AI/ML 技術報告 | ✗ | 不在指定清單內，未取得；相關內容只經由 Understanding O-RAN 與 Samsung 部落格轉述 |
| 其餘 19 篇論文、WG1 白皮書 | ✓全 | 皆為 arXiv 版本（RANPilot 為 v3，印有 SIGCOMM '26） |
