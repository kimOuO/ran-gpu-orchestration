# 查證：「DU 所在的邊緣 O-Cloud 主機」這個說法能不能用

- 查證時間：2026-11-27 18:41–18:51（CST，以 `date` 讀取）
- 範圍：只讀文件與網頁；未動 GPU、docker、sudo；未改任何既有檔。
- 標記：✓＝本次親自打開原文並逐字比對（註明節次與讀了多少）；◐＝取自我們既有筆記（先前 session 已核對，本次未重開原文）；✗＝本次找不到。
- 本次親自重新下載並轉文字比對的原文：
  - O-RAN.WG6.CADS-v08.01 TR（59 頁，PDF 建檔 2024-12-10）：全文轉文字後關鍵字搜尋；逐行讀 §3 定義表、§4.3.2（圖 8 下的名詞清單）、§5.1 BBU 段、§5.3、§5.4.3.7、第 6 章導言、§6.1–§6.7 各節開頭。
  - O-RAN.WG6.CLOUD-REF-v02.00 TS（43 頁）：全文轉文字後搜尋；逐行讀第 2 章開頭與情境 B 段、Table 4-1、Table 5-2、Table 5-3。
  - 3GPP TR 37.817 V17.0.0（2022-04）：.doc 抽文字後讀 §5.1.2.1、§5.2.2.1、§5.3.2.1（訓練與推論位置）。
  - 3GPP TS 38.300 V19.4.0（2026-09）：抽文字後讀 §16.20 全節、§22.1–22.2 開頭、目錄。
  - O-RAN nGRG RR-2024-10（23 頁）：讀 §2.5 與首頁聲明、§3.2.1 那一句。
  - 論文 8 篇（arXiv PDF 或作者版，轉文字後以位置相關字詞全文搜尋並讀命中段）：Weaver、Beaver、Eunoia、Villa 等、CAORA、C2AIR、Kundu 等、Basaran 等。
  - NVIDIA Aerial 文件 26-1 "Supported Systems" 頁（Last updated Sep 16, 2026）。
- 本機事實（`lscpu`、`free -g`、`nvidia-smi`，18:4x 讀取）：KVM 虛擬機（"Hypervisor vendor: KVM"）；32 個 vCPU，客體看到 1 socket × 32 core × 1 thread；CPU 型號顯示為虛擬化模擬的 "Intel Xeon E3-12xx v2 (Ivy Bridge)"，**實體 CPU 型號、實體核數與基頻從客體看不到**；記憶體 125 GiB；2 × NVIDIA A40，各 46068 MiB；核心 6.8.0-149-generic（非 PREEMPT_RT）。

---

## 總表

| 問題 | 結論 | 最關鍵的出處 | 標記 |
|---|---|---|---|
| Q1 O-Cloud 是正式用語嗎 | 是。O-RAN WG6 與 WG1 都有正式定義 | CADS §3 定義表 "O-Cloud"；OAD 5.3.8 | ✓／◐ |
| Q1 O-DU 所在地點的正式名稱 | 地點叫 **Edge Cloud**（CADS 定義為「一個位置」）；在那裡的雲平台叫 **edge O-Cloud**（CLOUD-REF 用詞）；那個地點上的 O-Cloud 資源集合叫 **(Edge) O-Cloud Site**；其中一台機器叫 **O-Cloud Node** | CADS §3、§4.3.2、圖 10／11；CLOUD-REF 第 2 章 | ✓ |
| Q1 「O-DU 部署在 edge O-Cloud」是標準說法嗎 | 是，逐字有："O-CU and O-DU functions are virtualized or containerized on an edge O-Cloud"（情境 B）；情境 A、B、C、F 的 O-DU 都在 Edge Cloud | CLOUD-REF 第 2 章；CADS §6.1–6.6、圖 27 | ✓ |
| Q1 4G BBU 的類比 | 可用，CADS 自己就這樣寫："via on-site BBUs today"、"allows BBU functionality to be pooled"、"a given 'virtual BBU' supports both vO-CU and vO-DU functions" | CADS §5.1、§6.1、§6.2 | ✓ |
| Q2 規範給的伺服器下限 | Table 4-1：最低 16 核、2.2 GHz 基頻、128 GB DDR4；O-DU 在邊緣雲「需要」加速器（FPGA、ASIC、GPU），用途 LDPC 編解碼與 high PHY | CLOUD-REF Table 4-1 | ✓ |
| Q2 規範的範例設計 | FPGA 範例：14–16 核（或 Xeon Gold 6210U）、12×32 GB、O-DU 關超執行緒；GPU 範例：12 核以上、64 GB 以上、T4 或 V100（給 high PHY） | CLOUD-REF Table 5-2、5-3（informative） | ✓ |
| Q2 NVIDIA 的 gNB 平台 | Grace Hopper MGX：72 核 Grace、480 GB LPDDR5X、H100（96 GB HBM3），20 個 4T4R 峰值 cell；26-2 支援清單只剩 MGX ARC Pro、Grace Hopper MGX、DGX Spark，A100／A100X 已 EOL | Aerial 26-1 Supported Systems；26-2 Software Manifest | ✓／◐ |
| Q2 我們的主機在合理範圍內嗎 | **量級相同，但不能說符合**：vCPU 不等於規範的核；記憶體 125 GB 低於 128 GB；A40 不在 Aerial 支援清單、不支援 MIG、CC 8.6；虛擬機、非即時核心、無前傳網卡與 PTP | 本機實測＋上列文件 | ✓ |
| Q3 規範是否提到邊緣的推論 | WG6 兩份文件全文 **0 次** "training"、0 次 "inference"；只說 RIC 的 AI 可能需要加速、O-DU／O-CU／near-RT RIC 可能需要 GPU | CADS §5.3、§5.4.3.7 | ✓ |
| Q3 3GPP 的位置 | 訓練在 OAM 或 gNB；CU-DU 分離時只列 **gNB-CU**（或 CU-CP），**沒有 gNB-DU**；gNB 可接續訓練 OAM 訓練好的模型 | TR 37.817 §5.1.2.1、§5.3.2.1；TS 38.300 §16.20 | ✓ |
| Q3 O-RAN 的線上學習 | WG2：線上學習預期在執行環境；情境 1.4 的線上訓練主機在 Near-RT RIC（只有 WG6 情境 A 的 Near-RT RIC 與 O-DU 同在邊緣） | WG2 AIML v01.03 §2.1、§4.1、§5.2 | ◐ |
| Q3 DU 內的推論與線上訓練 | 只有 nGRG 研究報告明寫 "run-time online training in DU"，且聲明不代表聯盟立場 | nGRG RR-2024-10 §2.5 | ✓ |
| Q3 同一台伺服器共用加速器跑 AI 與 RAN | AI-RAN 聯盟 WG2 明列 Scenario A（共用）與 Scenario B（每台伺服器分開） | AI-RAN Alliance WG2 §2.2 | ◐ |
| Q4 論文的用詞 | 沒有一篇寫 "DU server"（0 次）；寫 "O-Cloud" 的只有 Kundu 1 次。常見的是 "AI-RAN servers"、"gNB host"、"RAN sites"、"edge sites"、"GPU-centric RAN server"、"same commodity hardware" | 8 篇全文搜尋 | ✓ |
| Q4 誰在這個位置做「訓練」 | Weaver（基礎模型訓練，不是 RAN 模型）、Basaran（摘要宣稱訓練與 L1/L2 同卡）；Kundu 只是主張；Beaver、Eunoia、Villa、C2AIR 都只做推論 | 各篇 | ✓ |

---

## Q1　O-Cloud 與 O-DU 所在位置的正式用詞

### 1.1 O-Cloud 是正式用語

| 來源 | 位置 | 原文 | 標記 |
|---|---|---|---|
| O-RAN.WG6.CADS-v08.01 | §3 定義表 | "O-Cloud: This refers to a collection of O-Cloud Resource Pools at one or more location and the software to manage Nodes and Deployments hosted on them. An O-Cloud will include functionality to support both Deployment-plane and Management services." | ✓（逐行讀定義表） |
| 同上 | §4.3.2，圖 8 下名詞清單 | "An O-Cloud Site refers to a set of O-Cloud Resources at a Cloud Site with a geographical location. The size of the O-Cloud Site can be from a single to thousands of O-Cloud Resources." | ✓ |
| 同上 | 同上 | "An O-Cloud Node is a network connected (physical and/or logical) computer or a network connection terminating function. … Note that an O-Cloud Node could also exist as a stand-alone O-Cloud Node." | ✓ |
| 同上 | §4.3.2，圖 10、圖 11 標題 | "Figure 10: Edge O-Cloud Site deployment example with an O-Cloud Site Network Fabric (Hub)"；"Figure 11: Edge O-Cloud Site deployment example without an O-Cloud Site Network Fabric (Single servers)" | ✓ |
| ETSI TS 103 982 V14.0.0（O-RAN WG1 OAD） | 5.3.8 | "O-Cloud is a cloud computing platform comprising a collection of physical infrastructure nodes that meet O-RAN requirements to host the relevant O-RAN NFs (i.e. Near-RT RIC, O-CU-CP, O-CU-UP, and O-DU)" | ◐（附錄丙） |
| O-RAN WG1 白皮書（2020-02） | Scenario B 段 | "The O-CU and O-DU run on O-Cloud in an edge location, while the Near-RT RIC runs on a different O-Cloud in a regional location." | ◐（附錄二） |

注意 CADS 的 O-Cloud 定義含「管理軟體」（"the software to manage Nodes and Deployments"），也就是 O2 介面的 IMS／DMS。我們的主機只有「硬體＋Kubernetes」，沒有 O2 管理層。

### 1.2 地點的正式名稱

CADS §3 定義表（✓，逐行讀）把雲的層級定義為「位置」，不是硬體規格：

| 名詞 | 原文 |
|---|---|
| Edge Cloud | "This is a location that supports virtualized RAN functions for multiple […] and provides centralization of functions for those sites and associated economies of scale. … However, the sites served by the Edge Cloud must be near enough to the O-RUs to meet the network latency requirements of the O-DU functions." |
| Regional Cloud | "This is a location that supports virtualized RAN functions for many […] in multiple Edge Clouds and provides high centralization of functionality. The sites served by the Regional Cloud must be near enough to the O-DUs to meet the network latency requirements of the O-CU and near-RT RIC." |
| Central Cloud | "This is the highest location tier, that supports virtualized RAN and other functions, and provides the centralization of functionality that has the least strict network latency requirements." |
| Cloud Site | "This refers to a physical place that has Cloud Infrastructure resources that can be used for O-Clouds and potentially other non-O-Cloud resources." |

（[…] 處為原文的基地台站點一詞，依本專案用詞規定省略；引用時可放原文。）

CLOUD-REF v02.00（✓，第 2 章逐行讀）用的是 **edge O-Cloud／regional O-Cloud**：
- "O-Clouds are deployed at both regional and edge locations. At a given location, the edge O-Cloud can scale from a single server to a clustered configuration with possibly hundreds of servers."
- 情境 B："the near-RT RIC is virtualized or containerized on a regional O-Cloud, and the O-CU and O-DU functions are virtualized or containerized on an edge O-Cloud that typically resides at a different location."

所以兩份 WG6 文件的分工是：**Edge Cloud** 是位置（CADS），**edge O-Cloud** 是在那個位置上的雲平台（CLOUD-REF），**O-Cloud Site** 是該位置上的資源集合，**O-Cloud Node** 是其中一台機器。

### 1.3 部署情境 A–F 中 O-DU 的位置（CADS 第 6 章，✓ 逐節讀開頭）

| 情境 | 原文 | O-DU 在哪 |
|---|---|---|
| A（§6.1） | "In this scenario, the near-RT RIC, O-CU, and O-DU functions are all virtualized on the same cloud platform, and interfaces between those functions are within the same cloud platform." 下一段："This scenario supports deployments in dense urban areas with an abundance of fronthaul capacity that allows BBU functionality to be pooled in a central location with sufficiently low latency to meet the O-DU latency requirements." | 圖 27 標 Edge Cloud；RIC、CU、DU 同一雲平台 |
| B（§6.2） | "the near-RT RIC Network Function is virtualized on a Regional Cloud Platform, and the O-CU and O-DU functions are virtualized on an Edge Cloud hardware platform that in general will be at a different location." | Edge Cloud |
| C（§6.3） | "the O-DU Network Functions are virtualized on an Edge Cloud hardware platform that is expected to include significant hardware accelerator capabilities." | Edge Cloud（明說要大量加速器） |
| D（§6.4） | "the O-DU functionality is supported by an O-RAN Physical NF rather than an O-Cloud." | 不在 O-Cloud |
| E（§6.5） | "the O-RU and O-DU would be implemented in the same O-Cloud … Note, this seems to be a future scenario, and is not part of our initial focus." | 與 O-RU 同 O-Cloud |
| F（§6.6） | "the O-DU and O-RU are both virtualized, but in different O-Clouds." | 圖 27 標 Edge Cloud |
| §6.7 | "Scenario B has been selected as the one to address initially" | — |

第 6 章導言（✓）："the two functions on each side of an interface could be on different devices … could be on different devices within the same cloud platform, or could even exist within the same server." 這句適用所有情境，**不是情境 A 專屬**。

### 1.4 與 4G BBU 的對應（✓）

- CADS §5.1："Managing O-DU in equipment at individual […] (via on-site BBUs today) has multiple challenges"；同節以 "legacy DU ('BBU')" 對比 "oDU"、"poDU"。
- CADS §6.2："In this scenario, a given 'virtual BBU' supports both vO-CU and vO-DU functions and can connect many O-RUs."

所以 CADS 自己的對應是：**4G 的 BBU ≈ 5G 的 vO-CU＋vO-DU 合起來**；而「O-DU＝legacy DU（BBU）」的說法也出現在 §5.1。寫「O-DU 所在、相當於 4G BBU 的位置」站得住；若要更精確，寫「承接 4G BBU 即時基頻部分的 O-DU」。

### 1.5 建議的用詞對照

| 英文（照規範） | 中文 | 用在哪 |
|---|---|---|
| Edge Cloud | 邊緣雲（位置） | 講位置 |
| edge O-Cloud | 邊緣 O-Cloud（該位置上的雲平台） | 講平台 |
| O-Cloud Node | O-Cloud 節點（一台伺服器） | 講我們那一台 |
| (Edge) O-Cloud Site | 邊緣 O-Cloud 站點 | 講該地點的資源集合，可不用 |
| vO-DU | 虛擬化 O-DU | 講承載的網路功能 |

不建議：「Edge O-Cloud Node」不是規範中的固定詞組（本次未見）；「DU server」規範與論文都 0 次。

---

## Q2　該位置的運算資源，以及我們的主機

### 2.1 O-RAN 規範（CLOUD-REF v02.00，✓ 逐行讀表 4-1、5-2、5-3）

| 項目 | 原文 | 性質 |
|---|---|---|
| Table 4-1 Server | "Regional cloud: standard COTS server / Edge cloud: depth ≤ 450mm, height ≤ 2RU, width ≤ 19in / Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4" | 需求表（TS 第 4 章） |
| Table 4-1 Hardware Accelerator | "Required for O-DU in the edge cloud in forms such as FPGA, ASIC, and GPU … Acceleration for functions such as LDPC encoding and decoding, and end-to-end high PHY" | 需求表；**用途是基頻，不是 AI** |
| Table 4-1 OS（◐，核對_1124_C） | "Linux kernel with real-time preemption patches for O-DU workloads (i.e., SMP PREEMPT RT)." | 需求表 |
| Table 5-2（FPGA 邊緣伺服器範例） | "2nd-generation Intel Xeon Gold (e.g., 6210U) or Xeon D-2187NT (16-core) or Xeon D-2177NT (14-core); hyperthreading enabled for O-CU, disabled for O-DU"；Memory "12x 32 GB, 2400 MHz TruDDR4" | informative |
| Table 5-3（GPU 邊緣伺服器範例） | Processor "12C x86 CPU complex or better (e.g. Xeon)"；Memory "64 GB, 2400 MHz; or higher"；Acceleration "(inline, end-to-end HIGH PHY profile)" "NVIDIA® T4 … NVIDIA® Tesla® V100" | informative；第 5 章開頭 "These platform configurations are informative examples only, not normative" |
| §5.1.5（◐，附錄二） | "There is currently no hardware acceleration options required for the Near-RT RIC at this stage of definition but this may evolve in future." | — |

CADS v08.01 §5.4.3.7（✓）："For vO-DU, vO-CU and near-RT RIC applications, hardware accelerators such as SmartNICs, FPGAs and GPUs may be required to meet performance objectives that can't be met by using software only implementations." 並接 "the cloud platform can achieve this by supporting implementation of Device Plugins in Kubernetes"。

### 2.2 廠商平台

| 來源 | 內容 | 標記 |
|---|---|---|
| NVIDIA Aerial 26-1 "Supported Systems" 頁（Last updated Sep 16, 2026） | Grace Hopper MGX："72-core NVIDIA Grace CPU"、"NVIDIA H100 Tensor Core GPU"、"480GB of LPDDR5X memory with ECC"、"Supports 96GB of HBM3"、"BF3 NIC x2"；"Grace Hopper MGX system supports 20 4T4R Peak cells / 20 4T4R average BFP9 cells"。Dell R750（Xeon Gold 6336Y 24C/48T、512 GB）標 "RU emulator only" | ✓（WebFetch 讀表） |
| Aerial 26-2 Software Manifest | "Aerial support of Gigabyte E251-U70, NVIDIA AX800, A100X, A100, CX6-DX has reached End of Life (EOL)."；支援的 gNB 平台只剩 NVIDIA MGX ARC Pro System、Supermicro Grace Hopper MGX ARS-111GL-NHR、NVIDIA DGX Spark | ◐（附錄丙；本次 latest 頁 404） |
| Aerial pyAerial 頁 | "by default built for GPUs with compute capabilities 8.0 and 9.0 … There is no guarantee that pyAerial will work correctly with other GPUs." | ◐（附錄丙） |
| NVIDIA CUDA Compute Capability 表 | A40 屬 8.6 | ◐（附錄丙） |
| A40 datasheet | "MIG support No" | ◐（附錄丙） |
| NVIDIA 部落格 ARC-Compact（2025-05） | "RAN and AI centric: Utilizes an additional L4 GPU dedicated for AI or visual processing, while supporting high-end RAN workloads simultaneously…" | ◐（01_背景調查 3.4） |
| Kundu 等（arXiv 2501.09007） | "In Figure 4, the MGX GH200 server is equipped with 2 GPUs." | ◐（附錄二）；本次全文搜尋確認同篇 "AI-RAN servers" 用詞 ✓ |
| Basaran 等（ICC 2025，作者版） | "NVIDIA COTS Gigabyte E251-U70 Servers with A100 GPUs"（圖 2 標註）；文中另提 "a 24-cor[e]"（轉文字斷句） | ✓（命中段） |
| Dell PowerEdge XR8000 系列、HPE ProLiant DL110 Gen11 | 搜尋摘要稱 XR8610t／XR8620t 單顆 4 代 Xeon 最多 32 核、最多 512 GB；DL110 Gen11 為 1U 單路、搭 vRAN Boost。**本次原始規格表抓不到**（Dell PDF 回傳 HTML） | ✗（只有搜尋摘要，不可引） |
| ARC-1 規格 | 本次未查到原文 | ✗ |

### 2.3 我們的主機對照

| 項目 | 我們 | 規範／平台 | 判斷 |
|---|---|---|---|
| CPU | 32 vCPU（KVM 虛擬機；客體報 1 thread/core；實體 CPU 型號、核數與基頻看不到） | Table 4-1 最低 16 核、2.2 GHz 基頻；Table 5-2 O-DU 關超執行緒；GH MGX 72 核 | 數量上超過下限；**但 vCPU 不等於規範的核**，若 32 vCPU 對應實體超執行緒，則實體核可能只有 16；基頻無法證明 ≥ 2.2 GHz |
| 記憶體 | 125 GiB | Table 4-1 最低 128 GB；Table 5-3 64 GB 以上；GH MGX 480 GB | 低於 Table 4-1 下限約 3 GB（單位 GiB 與 GB 也不同，125 GiB ≈ 134 GB，但 `free -g` 顯示的是可用總量，不宜拿單位差來辯）；高於 Table 5-3 範例 |
| GPU | 2 × A40，各 46068 MiB；CC 8.6；無 MIG | Table 5-3 範例 T4、V100（給 high PHY）；Aerial 支援 H100（GH）、RTX PRO 4500 Blackwell（ARC Pro）、GB10（Spark） | 記憶體量級與 L40S 同級、比 T4／V100 大；**A40 不在 Aerial 支援清單，也不在 WG6 範例** |
| 加速用途 | GPU 跑 LDPC 解碼＋AI 推論＋線上訓練 | Table 4-1 加速器「Required for O-DU」，用途 LDPC 與 high PHY | LDPC 用途對得上；AI 用途規範沒寫 |
| 作業系統 | 6.8.0-149-generic（非 PREEMPT_RT），虛擬機 | Table 4-1 要求 O-DU 用即時核心 | 不符 |
| 前傳、同步 | 無前傳網卡、無 PTP | Table 4-1 "At least 2x 25GbE ports for front-haul interface"；CLOUD-REF 以 LLS-C3 為準 | 不符（我們不接 O-RU，本來就沒有） |
| 編排 | Kubernetes＋GPU device plugin | CADS §5.4.3.7 Device Plugin；CLOUD-REF §5.2 "Kubernetes is a common implementation" | 相符 |
| 規模 | 單台 | CLOUD-REF 第 2 章 "can scale from a single server"；CADS 圖 11 單伺服器 | 相符 |

**可以說**：主機為單台伺服器，CPU 數量、記憶體與 GPU 記憶體和 O-RAN WG6 邊緣 O-Cloud 伺服器的需求與範例配置同一量級（16 核／128 GB 下限；12 核／64 GB 的 GPU 範例），編排方式（Kubernetes＋device plugin）與規範一致。

**要明說的差異**：vCPU 而非實體核；記憶體略低於 128 GB 下限；A40 不在 Aerial 支援清單、不支援 MIG；虛擬機、非即時核心、沒有前傳與同步；只跑 LDPC 解碼核心，不是完整 O-DU。

---

## Q3　該位置上預期或允許做推論、線上訓練嗎

### 3.1 各文件實際寫了什麼（分推論與訓練）

| 文件 | 推論 | 訓練 | 原文 | 標記 |
|---|---|---|---|---|
| O-RAN WG6 CADS v08.01 | 未提 | 未提 | 全文 "training" 0 次、"inference" 0 次、"machine learning" 0 次；只有 §5.3 "…end-to-end high-PHY for O-DU, security algorithms for O-CU, and Artificial Intelligence for RIC." | ✓（全文搜尋＋§5.3 逐行） |
| O-RAN WG6 CLOUD-REF v02.00 | 未提 | 未提 | 全文 "training" 0 次、"inference" 0 次、"Artificial Intelligence" 0 次 | ✓（全文搜尋） |
| CADS §6.1 情境 A | — | — | near-RT RIC、O-CU、O-DU "all virtualized on the same cloud platform" | ✓ |
| O-RAN WG2 AIML v01.03 §2.1 表 1 | 是 | 線上學習包含在推論主機內 | "ML Inference Host: The network function which hosts the ML model during inference mode (which includes both the model execution as well as any online learning if applicable)." | ◐ |
| 同上 §5.2 | — | 線上學習在執行環境 | "(Note that subsequent online learning would be expected to occur in the execution environment.)"；同節要求 "assurances that ML training would not affect its runtime network function processing" | ◐ |
| 同上 §4.1 情境 1.4 | Near-RT RIC | 離線在 Non-RT RIC、線上在 Near-RT RIC | "Deployment Scenario 1.4: Non-RT RIC acts as the ML training host for offline model training and the Near-RT RIC as the ML training host for online learning and ML inference host." | ◐ |
| 同上 §4.5 | — | 回饋給訓練主機 | "PM data is sent back to ML training hosts from Near-RT RIC, O-DU and O-CU for retraining." | ◐ |
| O-RAN nGRG RR-2024-10 §2.5 | DU 內 dApp | **DU 內 dApp 線上訓練** | "The decoder is a part of a complete autoencoder in this case, residing within the O-DU. This AI model will require online training, testing, and validation of the model and model inference. It can be done at a configurable frequency of TTI for training and inference."；"…can be used to provide input to dApps for run-time online training in DU."；"Reinforcement learning (RL) based AI model's run time model training and inferences can also be used by dApps." | ✓（§2.5 逐行） |
| 同上 首頁、§3.2.1 | — | — | 首頁："…does not reflect the views of the O-RAN ALLIANCE as a community"；§3.2.1："In the case of dApps, intelligence is directly co-located with O-CU-CP/UPs and O-DUs." | ✓（命中行） |
| AI-RAN Alliance WG2《AI-RAN Platform and Infrastructure Orchestrator》§2.2（2025-10） | 是 | 泛指 AI 工作負載 | "Scenario A – AI-RAN infrastructure servers can run both AI and RAN workloads concurrently by sharing AI accelerators, CPUs, and other resources (e.g., RAM/networking)."；"Scenario B (Per server) – In this scenario, the types of workloads to be run are isolated per server." | ◐（附錄乙、01_背景調查） |
| AI-RAN Alliance 架構文件 v1.2 §3.2 | 是 | 未明寫 | "AI-for-RAN Apps … This application can be hosted on or proximal to gNB or CU or DU." | ◐ |
| 3GPP TR 37.817 V17.0.0 §5.1.2.1（節能） | gNB；分離時 gNB-CU | OAM 或 gNB；分離時 gNB-CU | "AI/ML Model Training is located in the OAM and AI/ML Model Inference is located in the gNB. / AI/ML Model Training and AI/ML Model Inference are both located in the gNB. / Note: gNB is also allowed to continue model training based on AI/ML model trained in the OAM / In case of CU-DU split architecture, the following solutions are possible: / AI/ML Model Training is located in the OAM and AI/ML Model Inference is located in the gNB-CU. / AI/ML Model Training and Model Inference are both located in the gNB-CU." | ✓（§5.1.2.1、§5.2.2.1、§5.3.2.1 逐行） |
| 同上 §5.3.2.1（移動性） | CU-CP | CU-CP 或 OAM | "AI/ML Model Training is located in CU-CP or OAM, and AI/ML Model Inference function is located in CU-CP" | ✓ |
| 3GPP TS 38.300 V19.4.0 §16.20 | NG-RAN node | OAM 或 NG-RAN node | "For the deployment of AI/ML for NG-RAN the following scenarios may be supported: -AI/ML Model Training is located in the OAM and AI/ML Model Inference is located in the NG-RAN node; -AI/ML Model Training and AI/ML Model Inference are both located in the NG-RAN node."；"AI/ML algorithms and models are out of 3GPP scope." §16.20 未提 CU／DU 分工 | ✓（§16.20 全節） |
| TS 38.300 §22（空中介面 AI/ML） | 網路側或 UE 側 | 只有離線訓練的資料收集 | "For AI/ML-based beam management, both Network-side model and UE-side model are supported."；目錄 "22.5 Data Collection for Offline Model Training" | ✓（§22.1–22.2 開頭與目錄） |
| Kundu 等（NVIDIA，雜誌型） | 邊緣 | 主張線上訓練在邊緣 | "Offline training of large AI models may happen in the cloud, while online training and inference need to occur in realtime at the edge nodes with integrated computing capabilities." | ✓（命中段） |

### 3.2 綜合判斷

- **推論在 O-DU 所在位置**：有支持——nGRG（dApp 與 O-DU 共置）、AI-RAN 聯盟（AI-for-RAN App 可放在 DU 旁）、Aerial 文件（"Aerial RAN + AI inference" 同平台，◐ 附錄丙）。3GPP 只說 NG-RAN node／gNB-CU，沒有寫 gNB-DU。
- **線上訓練在 O-DU 所在位置**：
  - 標準組織的規範文字裡**沒有**：WG6 兩份文件不談訓練；3GPP 在 CU-DU 分離時只列 gNB-CU；WG2 把線上學習放 Near-RT RIC。
  - 與我們最接近的是：WG2 的「線上學習預期在執行環境」（邏輯位置）＋ WG6 情境 A（Near-RT RIC 與 O-DU 同一雲平台）＋ nGRG 的「DU 內線上訓練」（研究報告、非聯盟立場）＋ AI-RAN 聯盟 Scenario A（共用加速器，泛指 AI）。
  - 所以合理的寫法是「**規範允許、研究報告提出**」，不是「規範規定」。
- 我們的另一個前提「每個 cell 一個模型」本次未見任何文件規定，只能當設計選擇。

---

## Q4　其他論文怎麼稱呼這個位置（全文搜尋，✓）

位置字詞在各篇出現次數（轉文字後不分大小寫）：

| 字詞 | Weaver | Beaver | Eunoia | Villa | CAORA | C2AIR | Kundu | Basaran |
|---|---|---|---|---|---|---|---|---|
| "AI-RAN site" | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| "RAN site" | 4 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| "edge site" | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| "edge server" | 1（參考文獻標題） | 1（圖 1 標籤） | 0 | 0 | 0 | 0 | 0 | 0 |
| "O-Cloud" | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| "DU server" | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| 論文 | 怎麼稱呼位置（原文） | 該位置上做什麼 | 有訓練嗎 |
|---|---|---|---|
| Weaver（arXiv 2609.35276） | "Efficiently utilizing the available spare GPU compute resource for FM training within and across […] in an AI-RAN compute infrastructure"；"exposes more usable spare compute at RAN sites"；"on OPT-13B across 8 edge sites with NVIDIA L40S GPUs"；"The Distributed Unit (DU) hosts the most compute-intensive MAC and PHY functions, with LDPC decoding as the dominant bottleneck" | LDPC 解碼＋基礎模型訓練 | 有，但是 OPT-13B 等基礎模型，**不是 RAN 用模型**；"AI-RAN site" 一詞 0 次（筆記若寫 Weaver 用 "AI-RAN site" 要改） |
| Beaver（arXiv 2610.02522） | "AI-and-RAN seeks to co-locate virtualized radio access network (vRAN) workloads and AI services on shared GPUs"；圖 1 標 "Edge Server with GPU"；"Co-locating virtualized radio access network (vRAN) workloads and AI services on shared GPU infrastructure is becoming an industry-wide objective" | Aerial L1＋LLM 推論 | 無 |
| Eunoia（arXiv 2610.15404） | "co-locating AI and RAN workloads on the same commodity hardware"；"The RAN must deliver carrier-grade availability with per-slot processing deadlines at the DU"；"co-locate diverse AI models with equally diverse RAN workloads, such as distributed units (DUs) serving cells with different configurations" | 基頻＋AI 推論；SM Predictor 為離線訓練 | 無（RAN 模型資源配置列為未來工作，◐ 01_背景調查） |
| Villa 等（arXiv 2512.06493） | "GPU-accelerated gNB host (e.g., GH200, DGX Spark)"；"dApps run on the gNB host and receive PHY data from an E3 Agent in the Distributed Unit (DU)-Low"；"gNBs are becoming programmable edge nodes that expose data and compute to AI workloads" | DU-Low（cuPHY）＋dApp 推論 | 圖 1 的 "Process, train" 在資料湖側，不在 gNB host |
| Basaran 等（ICC 2025） | "the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction"；"NVIDIA COTS Gigabyte E251-U70 Servers with A100 GPUs" | L1/L2＋流量預測模型訓練 | 摘要宣稱有；◐ 我們先前讀全文的結論是正文未量同時執行（01_背景調查更正 #9） |
| C2AIR（arXiv 2611.08739） | "AI-service placement over geographically distributed RAN sites equipped with GPU resources partitioned into fixed, isolated multi-instance GPU (MIG) profiles"；"distributed AI-RAN sites"；"RAN sites whose GPUs are shared by RAN processing and AI inference" | 模擬：RAN 與 AI 推論 | 無（"training" 0 次） |
| CAORA（arXiv 2507.09124） | "The coexistence of RAN and AI workloads on shared infrastructure"；圖中有 "Generative AI Model Training" 層 | 模擬 MIG 分配 | 架構圖有訓練層；實驗是模擬 |
| Kundu 等（arXiv 2501.09007） | "distributed units (DUs) (and in some cases, central Units (CUs) and core networks (CNs) as well) running on AI-RAN servers"；"the telco edge data centers (such as central offices and mobile switching offices)"；"an LLM running on the same server that processes 5G RAN workload"；"by virtue of O-cloud" | Aerial 基頻＋LLM 推論（MIG） | 只有主張（見 3.1），概念驗證無訓練 |
| YinYangRAN（INFOCOM 2024） | 筆記寫「一台 O-Cloud 伺服器」，但那是我們的轉述，原句未取得（會議版 PDF 抓不到） | LDPC＋RNN 推論 | — ◐ |

**小結**：論文界最常用的是 "AI-RAN server(s)"（Kundu）、"gNB host"（Villa）、"RAN sites"（Weaver、C2AIR）、"same GPU-centric RAN server"（Basaran）；沒有人寫 "DU server"，寫 "O-Cloud" 的只有 Kundu 一次。用 O-RAN 規範詞（edge O-Cloud）比論文更正式，可在第一次出現時並列 "AI-RAN server" 讓讀者對上文獻。把 RAN 模型的線上訓練放在這個位置，論文中**只有 Basaran 的摘要宣稱**；Weaver 訓練的是基礎模型。

---

## 建議寫法

### 中文

> 本文考慮 O-DU 所在的邊緣 O-Cloud 主機（O-RAN WG6 所稱 edge O-Cloud 中的一個 O-Cloud 節點，對應 4G 中 BBU 所在的位置）。依 O-RAN WG6，O-DU 在邊緣雲須有硬體加速器，型態包括 GPU，用途包括 LDPC 編解碼；邊緣 O-Cloud 可以只有一台伺服器。在這台主機上，一張不做硬體切分的 GPU 同時承擔 c 個 cell 的實體層 LDPC 解碼、RAN AI 模型的推論，以及各 cell 模型的線上再訓練。O-RAN 的 AI/ML 工作流程預期線上學習在執行環境中進行，部署情境 A 允許 near-RT RIC 與 O-DU 位於同一雲平台，AI-RAN 聯盟亦列出 RAN 與 AI 共用同一台伺服器加速器的情境；本文據此設定場景，而非宣稱標準規定訓練必須在此執行。

簡稱用「邊緣 O-Cloud 主機」即可；第一次出現時寫全稱。

### English

> We consider an edge O-Cloud server hosting the O-DU — an O-Cloud Node of the edge O-Cloud in O-RAN WG6 terms (the location of the BBU in 4G, often called an AI-RAN server in the literature). O-RAN WG6 requires hardware acceleration for the O-DU in the edge cloud, in forms including GPUs, for functions such as LDPC decoding, and notes that an edge O-Cloud can be as small as a single server. On this server, a single GPU without hardware partitioning concurrently runs high-PHY LDPC decoding for c cells, RAN-AI inference, and online retraining of per-cell RAN-AI models. This placement follows the O-RAN expectation that online learning occurs in the execution environment, WG6 Scenario A (near-RT RIC and O-DU on the same cloud platform), and the AI-RAN Alliance scenario in which AI and RAN workloads share a server's accelerators; it is not mandated by any standard.

實驗環境句：

> Our testbed is a single virtualized server (32 vCPUs, 125 GB RAM, two NVIDIA A40 48 GB GPUs without MIG, Kubernetes), comparable in scale to the O-RAN WG6 edge O-Cloud server requirements (≥16 cores, 128 GB) and example designs; it runs the LDPC decoding kernel rather than a full O-DU, and the A40 is not an NVIDIA Aerial–qualified platform.

### 不能說的

1. 不能說 O-RAN 或 3GPP「規定」或「預期」線上訓練在 O-DU／邊緣 O-Cloud 執行。WG6 兩份文件全文沒有 training、inference；3GPP 在 CU-DU 分離時只列 gNB-CU，沒有 gNB-DU；WG2 的線上訓練主機在 Near-RT RIC。
2. 不能說「3GPP 允許 AI/ML 推論在 gNB-DU」。TR 37.817 與 TS 38.300 §16.20 都沒有寫 gNB-DU。
3. 不能說主機是「符合 O-RAN 的 O-Cloud」或「符合 WG6 參考設計」：沒有 O2／IMS／DMS、不是即時核心、虛擬機、沒有前傳與 PTP、記憶體低於 128 GB 下限、vCPU 不等於核。只能說「同量級」。
4. 不能說主機「跑 O-DU」：只跑 LDPC 解碼核心。寫「承擔 O-DU 實體層 LDPC 解碼的負載」。
5. 不能說 A40 是 Aerial 支援或 NVIDIA AI-RAN 參考平台的 GPU；也不能說 Table 5-3 的 GPU 是給 AI 用（是 high PHY）。
6. 不能說情境 A 是「同一台伺服器」；情境 A 原文是 "same cloud platform"，「同一台伺服器」是第 6 章導言對所有情境的說明。也不能說情境 A 是首要情境（首要是 B，Near-RT RIC 在區域雲）。
7. 不能把主機稱為 Near-RT RIC 或說推論「在 RIC 上」（與既有決策一致）；若引 WG2 情境 1.4，要說明那是 Near-RT RIC 的邏輯位置，只在 WG6 情境 A 與 O-DU 同處。
8. 不能說 Weaver 用 "AI-RAN site"（0 次）；不能說 Weaver 訓練 RAN 模型；不能說 Basaran 量了訓練與 L1 同時執行（只有摘要宣稱）。
9. 不能把 nGRG RR-2024-10 當 O-RAN 規範或聯盟立場引用；它是研究報告，首頁聲明不代表聯盟。
10. 不能說「每個 cell 一個模型」有規範依據；本次未見。

### 本次未能核對（✗）

- Dell PowerEdge XR8000／XR8720t、HPE ProLiant DL110 Gen11 的原始規格表（只有搜尋摘要；Dell PDF 回傳網頁）。若要引廠商 DU 伺服器，需另行下載。
- NVIDIA ARC-1 的原始規格。
- Aerial 26-2 Software Manifest 頁本次 404，EOL 句沿用附錄丙（◐）。
- WG2 AIML v01.03、WG1 OAD、AI-RAN 聯盟 WG2 文件本次未重開原文，沿用既有筆記（◐）。
