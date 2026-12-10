# H2　別人如何把 RAN 佔用放進實驗

> 研讀組 H2，2026-11-19。主題：其他研究在「RAN 元件與 AI 工作負載共用運算資源」的實驗裡，用什麼方式把 RAN 的佔用放進環境。
> 本檔結構：〇 讀法與核對統計；一 逐篇索引總表；二 (a) 做法分類總表；三 (b) 對我們主機的逐類判斷；四 (c) 公開 trace 與資料集；五 (d) 訓練是否與 RAN 佔用同時出現；六 (e) 更正與未完整讀清單；附錄 A–J 為逐篇完整紀錄（每篇含硬體、RAN 部分、負載來源、佔用數字、AI 部分、共用機制、逐字原句、類別、能證明／不能證明、核對）。
> 所有「可以這樣寫」都是建議，待使用者確認。

## 〇、讀法與核對統計

- 做法：點名的 24 篇＋自行搜尋補上的 60 餘份來源，PDF 下載到工作目錄 `h2/pdf/`，以 pdftotext 轉成 `h2/txt/`，由十組讀者分批從第一行讀到最後一行後寫紀錄（附錄 A–J）。官方文件（NVIDIA MIG／MPS／Aerial、OAI、srsRAN、Sionna Research Kit）由我直接取得網頁原文存成 `h2/txt/doc_*.txt`。
- 引文比對（程式 `h2/verify.py`，忽略空白與斷行連字號後逐字比對原文文字檔）：

| 紀錄 | 篇數 | 引句通過／總數 |
|---|---|---|
| 附錄 A（Weaver、Beaver、Eunoia、YinYangRAN、Concordia） | 5 | 97／97 |
| 附錄 B（Kundu、Villa、InterfO-RAN、Basaran、CAORA、Shah） | 6 | 81／81 |
| 附錄 C（C2AIR、HAF、ScalO-RAN、Bensalem、Polese dApps／ISAC、RANPilot） | 6 | 77／77 |
| 附錄 D（Fed. Neuroevolution、xSlice、REAL、Obiuwevwi、ColO-RAN、Talosi、MX-AI） | 7 | 101／101 |
| 附錄 E（補搜：GPU／AI-RAN 一） | 8 | 69／69 |
| 附錄 F（補搜：GPU／AI-RAN 二） | 11 | 85／85 |
| 附錄 G（補搜：vRAN 共用伺服器一） | 10 | 162／162 |
| 附錄 H（補搜：vRAN 共用伺服器二） | 12 | 167／167 |
| 附錄 I（補搜：數值模型與資料集出處） | 10 | 119／119 |
| 附錄 J（補搜：MegaStation、X5G、EdgeRIC 等） | 11 | 94／94 |
| 本檔第三節引用的官方文件 | 11 頁 | 33／33 |
| 合計 | 86 篇論文＋11 頁文件 | 1085／1085 |

- 類別代號：A 真 RAN 軟體堆疊與 AI 同機同卡；B 只跑基頻運算核心；C 先錄 RAN 資源佔用序列再重播；D 合成佔用程式／壓力器代表 RAN；E 模擬器或數值模型以參數代表 RAN；F 靜態切分；G 不屬 A–F（沒有 RAN 佔用與 AI 共用資源，RAN 只是資料來源，或完全沒有 RAN）。
- 核對標記：✓全＝全文讀完；◐部＝只讀部分（寫明）；✗＝取不到。
- 讀的方式有兩處要先說明：(1) 附錄 G 的 vrAIn、EdgeBOL 兩版、RENC 四個檔由該組的下一層讀者全文讀，該組組長只抽核；(2) 圖內曲線的數值在文字檔中讀不到，各篇只採用正文與圖說明寫的數字。

## 一、逐篇索引總表

「發表狀態」一律照檔上所印；檔上沒印的寫「檔上無刊登註記」。「RAN 佔用怎麼放進去」是本主題的核心欄。

### 1.1 點名的 24 篇

| 簡稱（編號） | 發表狀態（照檔） | 硬體 | RAN 佔用怎麼放進去 | 同時的 AI | 共用機制 | 類 | 核對 |
|---|---|---|---|---|---|---|---|
| Weaver（2609.35276） | 檔上只見 arXiv v1 | DGX Spark（48 SM）；L40S | (1) 真 OAI gNB，只有 LDPC 解碼在 GPU，RFSIM UE 重播 TRACTOR，另有 USRP＋2 支手機；(2) 在 L40S 上沒有 RAN，重播在 DGX Spark 錄下的 SM 保留序列並依 SM 數縮放；(3) 模擬器吃同一序列 | (1) 合成 64-GEMM 鏈；(2) OPT 訓練 | Green Context；MPS 只當（模擬的）基線 | A／C／E | ✓全 |
| Beaver（2610.02522） | 檔上只見 arXiv v1 | H200、A100、GB10、GH200 | Aerial cuPHY 25-3 的 L1 管線，重播單 slot 測試向量並複製成 6–40 cell；時變段由 Madrid 與 TRACTOR 驅動 | 壓力器、推論 kernel、vLLM 推論 | Green Context＋HBM 守衛 | B | ✓全 |
| Eunoia（2610.15404） | 檔上只見 arXiv v1 | GH200 | (1) Aerial 全 PHY＋Foxconn O-RU＋Amarisoft UE 模擬器，1 cell；(2) TestMAC＋RU emulator 驅動真 Aerial PHY，至多 27 cell | LLM 推論 | libsmctrl；MPS 靜態切分為基線 | A | ✓全 |
| YinYangRAN（Zenodo 作者版） | 檔上無年份、無刊登註記 | 1× A100 40 GB，Xeon Gold 6240R 16 核 | 商用 GPU LDPC 解碼庫（BBDev），RU／UE 模擬，TB 依自錄負載樣態合成；FlexRAN CPU 後備 | TES-RNN 推論（RAN 用模型） | MPS 動態 SM% | B | ✓全 |
| Concordia | ACM SIGCOMM 2021 | 48 核 Xeon Platinum 8168，無 GPU | 真 FlexRAN PHY 在 CPU；自製產生器的 emulated trace（LTE 樣態放大） | CPU 上的 Redis／Nginx／TPCC／MLPerf 訓練 | 使用者空間期限排程＋即時優先權 | A（CPU 版） | ✓全 |
| Kundu（2501.09007） | submitted to the IEEE | GH200，2 GPU | 真 Aerial，1 gNB 4T4R 100 MHz；MIG 實例「up to 40%」 | LLM 推論 | MIG 40／60 | A＋F | ✓全 |
| Villa（2512.06493） | submitted to IEEE（arXiv v3） | GH200（H100）；DGX Spark | 真 Aerial L1＋OAI，1 UE 100 Mbps 上行；10 cell 用 RU emulator＋滿載測試向量 | RAN 用推論 dApp | MIG 4g／3g、MPS、時間切片三種都測；隔離核心 | A＋F（多 cell 為 B） | ✓全 |
| InterfO-RAN（2507.23177） | accepted, ACM MobiHoc 2025 | Gigabyte E251-U70，1× A100，24 核，96 GB | 真 Aerial cuBB＋OAI，每 cell 一支 UE 的 iPerf 上行 | RAN 用 CNN 推論 | 無切分；同行程 | A | ✓全 |
| Basaran | 檔上無刊登註記（網址檔名含 2025） | Gigabyte E251-U70，A100 | 真 Aerial DU-low＋OAI；流量未寫 | RAN 用 LSTM 的訓練與推論（「同時」只有聲稱，無共存量測） | 未寫 | A（聲稱） | ✓全 |
| CAORA（2507.09124） | 檔上無 arXiv 戳記、無刊登註記 | 無實機 | 模擬：巴塞隆納基地台 RNTI 數正規化後當 RAN 需求比例 | 合成正弦需求 | MIG 個數（模擬） | E | ✓全 |
| Shah（2503.07420） | accepted, IEEE INFOCOM 2025 Workshop | 無實機 | 模擬：RAN 需求＝離峰 2–5、尖峰 6–7 個 MIG | 合成 MIG 需求 | MIG 個數（模擬） | E | ✓全 |
| C2AIR（2611.08739） | 檔上只見 arXiv v1 | 無實機 | 數值模型：每 cell 9／18 SM（由廠商產品簡介換算） | 推論（MLPerf 數字） | MIG profile（模型內） | E＋F | ✓全 |
| HAF（2605.07547） | 檔上只見 arXiv v1 | 無實機 | 離散事件模擬：合成 RAN-only 請求（1 ms／4 ms 期限）＋容量地板 | LLM／小模型推論 | 連續容量（模型內） | E | ✓全 |
| ScalO-RAN（2312.05096） | accepted, IEEE INFOCOM 2024 | OpenShift 8 台 Dell，無 GPU | 無共用：AI 應用明文放專用伺服器；E2 流量產生器從資料集抽 KPI | xApp 推論（CPU） | 節點分開 | G | ✓全 |
| Bensalem（2601.17534） | 檔上只見 arXiv v1 | 無實機 | 模擬；RAN 沒有資源需求模型 | 推論副本；訓練為外部事件 | 節點分開 | G | ✓全 |
| Polese dApps／ISAC（2603.29146） | 檔上只見 arXiv v1 | 未寫 | OAI 測試床做測距；共用只在論述 | 感測 dApp（MUSIC） | 只列候選 | G | ✓全 |
| RANPilot（2607.05038） | ACM SIGCOMM 2026 | 單台工作站，RTX 4090，Xeon E5-2620 v4 | 真 srsRAN＋Open5GS＋2× USRP X310 同機；RAN 佔用未量 | RAN 用模型的訓練與推論 | 未描述 | A（弱）／G | ✓全 |
| Fed. Neuroevolution（2506.12812） | 檔上無刊登註記 | Xeon／256 GB／2× RTX A6000 | 真 srsRAN＋srsUE＋ZMQ；RAN 佔用未量 | DRL xApp＋演化 xApp | K8s 分 pod | G | ✓全 |
| xSlice（2509.14343） | PUBLISHED IN IEEE TRANSACTIONS ON NETWORKING | 4 台 i9-14900K | 真 OAI＋USRP＋10 支手機；分機 | PPO＋GCN 線上訓練與推論 | 分機 | G | ✓全 |
| REAL（2502.00715） | 檔上只見 arXiv v1 | "one PC"，24 核 i9 | 真 srsRAN＋srsUE＋GNU Radio＋RIC 同機（CPU） | PPO 線上訓練 | 無 | G（近 A，CPU） | ✓全 |
| Obiuwevwi（2607.01583） | 檔上只見 arXiv v2 | 單台 i7／32 GB | OAI gNB×2＋RFsim＋FlexRIC 同機（CPU） | xApp 內 LR／MLP 推論 | 無 | G（近 A，CPU） | ✓全 |
| ColO-RAN（2112.09559） | submitted to the IEEE | Colosseum；DGX | 真 SCOPE／srsRAN；訓練在另處 | DRL 訓練（離線／線上） | 分機 | G | ✓全 |
| Talosi（2603.13567） | 檔上只見 arXiv v1 | 多台伺服器 | 真 srsRAN，各元件分機 | 機器人視覺推論（另機） | 分機 | G | ✓全 |
| MX-AI（2508.09197） | 檔上只見 arXiv v1 | 未寫 | 真 OAI＋FlexRIC；同機與否未寫 | LLM 多代理推論 | 未寫 | G | ✓全 |

### 1.2 自行搜尋補上的來源（摘要；細節見附錄 E–J）

**GPU／AI-RAN 方向**

| 簡稱（編號） | 發表狀態（照檔） | RAN 佔用怎麼放進去 | 同時的 AI | 類 | 核對 |
|---|---|---|---|---|---|
| ScaleRAN（2610.23072） | submitted to the IEEE | 只跑 Aerial cuPHY 上行 LDPC 解碼器，自製 LDPCSim 驅動，合成每 UE 流量（CBR／正弦／三角／週期突發）；DGX Spark，RAN 得 4–44 SM | 推論（ResNet、MLP、LLM） | B | ✓全 |
| Workload-Aware Monitoring（2610.31627） | Accepted, ACM CoNEXT 2026 Student Workshop | 真 OCUDU gNB＋Open5GS＋USRP X310＋1 支手機，同一台 DGX Spark | 合成 GPU co-runner（1 ms 工作＋9 ms 睡眠） | A | ✓全 |
| Polese Beyond Connectivity（2507.06911） | submitted to IEEE | 真 Aerial＋OAI，單節點 OpenShift，一張 GPU，MIG 三分（RAN 40 GB／LLM 20 GB／CNN 10 GB） | CNN／ResNet **訓練**＋LLM 推論（非 RAN 用） | A＋F | ✓全 |
| dApps 效能特性（2605.05426） | 檔上無刊登註記 | 真 OAI＋RFsim，RAN 在 CPU；共用 CPU | RAN 用推論 dApp | A（CPU） | ✓全 |
| Sionna Research Kit（2505.15848） | 檔上無刊登註記 | 真 OAI＋USRP＋商用 UE，Jetson AGX Orin；CUDA LDPC 與神經接收機同卡 | 神經接收機推論 | A | ✓全 |
| DecodeX（2511.02952） | 檔上無刊登註記 | 只跑 LDPC 解碼單元測試（FlexRAN、Aerial、ACC100、Jetson），參數掃描 | 無 | B 的素材／G | ✓全 |
| Distributed AI Platform（2410.03747） | 檔上無刊登註記 | GPU 上無 RAN；srsRAN 是資料來源 | 推論 | G | ✓全 |
| AI-RAN on NPUs（2607.04224） | 檔上無刊登註記 | 只跑自製 OFDM 鏈，無 AI 同時 | 無 | G | ✓全 |
| AI-RAN 技術經濟模型（2603.28680） | ACCEPTED, ICCCN 2026 | 數值模型：每伺服器基頻容量（MHz）＋Milan 逐時負載，以整張 GPU 為粒度 | LLM 推論（BurstGPT） | E | ✓全 |
| Control-Compute Contract（2610.04578） | 檔上只見 arXiv v1 | 真 OAI gNB 的 LDPC 解碼在 GB10，USRP＋1 個商用模組；LLM 連續推論使解碼約 175 µs → 約 1.4 ms | LLM 推論；另以 25%／75% emulated GPU load 代替 LLM | A＋D＋E | ✓全 |
| Signaling-storm 編排（2611.03406） | 檔上只見 arXiv v1 | 離散事件模擬；爭用＝門檻式減速參數（ωth=0.65，a∈{0.5,1.0}，無來源） | 外部 LLM API | E | ✓全 |
| SLA-LLM（2602.23722） | Accepted, IEEE INFOCOM Workshops 2026 | 真 Aerial＋OAI＋RU，3 台 GH200；MIG 3g.48GB 保留給 Aerial | vLLM 推論 | A＋F | ✓全 |
| AI Model Partitioning（2509.01906） | 檔上只見 arXiv v1 | Aerial＋OAI；tail model 在 2× A40 的伺服器；RAN 佔用與共用機制未寫 | VGG16 split 推論 | A（弱） | ✓全 |
| Swin Partitioning（2604.23554） | 檔上只見 arXiv v1 | GH200＋Aerial＋OAI，「MIG-based partitioning」，無數字 | Swin split 推論 | A＋F（弱） | ✓全 |
| OAI 密集 vRAN 部署（2605.22638） | 檔上只見 arXiv v1 | 真 OAI，一個實例接真 RU，其餘用「phy-test」模式模擬滿載 UE；每實例 8 個獨占核；無 GPU、無 AI | 無 | G（RAN 半邊：A＋F） | ✓全 |
| MegaStation | USENIX NSDI 2025 | 只跑 massive MIMO 基頻核心（Agora 流量產生器）；以忙碌輪詢或 GEMM 背景工作佔住 SM 製造共用 | 無 | B（反向 D） | ✓全 |
| X5G（2406.15935） | accepted, IEEE TMC | 真 Aerial＋OAI，RAN 單獨量測：GH200 單 cell 100 MHz 4×4，GPU 約 10%（無 UE）／35–40%（閒置、上行）／約 50%（下行） | 無 | G（RAN 基線） | ✓全 |
| Real-Time dApps（2609.07805） | 檔上只見 arXiv v1（Preview version） | 真 OCUDU cell 上線（OTA、51 PRB、3 UE，DGX Spark）當作干擾條件 | 推論 | A | ✓全 |
| OCUDU CUDA PHY（2608.04338） | 檔上只見 arXiv v1 | 完整 gNB＋dummy RU，full-buffer；GB10 上 4T4R 六 sector GPU 平均 21% | 無 | G（RAN 基線） | ✓全 |
| XAI-on-RAN（2511.17514） | NeurIPS 2025 AI4NextG workshop | 自稱 Aerial L1 與 xApp 推論同一張 A100，合計 63–73%；構成未寫 | xApp 推論 | A（弱） | ✓全 |
| EdgeRIC | USENIX NSDI 2024 | 真 srsRAN 10 MHz，RIC 在分開的 CPU 核，多用約 20% CPU | PPO 推論；訓練在離線模擬器 | A＋F（CPU） | ✓全 |
| Janus、Agora、PACIFISTA、BRAIN、Agentic SemS、O-WiN、InferSlice、Vitamin-E、When Does a Neural Receiver Help? | 見附錄 | 與本主題無直接關係，短記 | — | G | ✓全 |

**vRAN 與其他工作負載共用伺服器（CPU／快取／加速器）方向**

| 簡稱 | 發表狀態（照檔） | RAN 是什麼 | 鄰居（干擾者）用什麼代表 | 類 | 核對 |
|---|---|---|---|---|---|
| Nuberu | MobiCom '21 | 真 srsRAN＋srsUE，共用 5 核 | 另一個真 vDU；0–10 個「DU job 時長服從常態分布」的合成競爭 vDU；縮減解碼能力 | G | ✓全 |
| CloudRIC／demo | MobiCom '24（作者版） | 只跑 LDPC（FlexRAN 與一張 V100），DU／RU／UE 模擬，TTI 級商用 trace 放大 | 其他 DU | B | ✓全 |
| AIRIC（2311.04649） | As accepted, IEEE JSAC 2023 | 真 srsRAN LTE 10 MHz | 其他飽和的真 vBS | G | ✓全 |
| MemorAI（2405.02029） | As accepted, IEEE ICMLCN 2024 | 真 vBS＋射頻 | 其他 vBS；pinning＋Intel CAT | G | ✓全 |
| vrAIn | IEEE TMC 21(7), 2022（後印本） | 真 srsLTE，Docker CPU quota | 另一個真 vRAP | G | ✓全（下層讀者） |
| EdgeBOL 兩版 | CoNEXT '21；IEEE/ACM ToN 2023 | 真 srsRAN 在 NUC；AI 在另一台 | 不同機 | G | ✓全（下層讀者） |
| RENC | USENIX NSDI '25 | FlexRAN＋CapGemini＋真 RU＋真 UE；1 cell 用 11 個即時核 | 無鄰居 | G | ✓全（下層讀者） |
| Constellate | 檔上無刊登註記 | 無 RAN 軟體；以 PRB 使用率當運算需求代理量 | — | E | ✓全 |
| Hades（2502.00603） | 檔上只見 arXiv v1 | 改過的 srsRAN（CPU），Falcon 側錄 trace 做成的流量產生器＋模擬射頻前端 | 無 | B | ✓全 |
| Nexus（2509.04625） | 檔上只見 arXiv v2 | 只跑 Agora／Savannah 上行 PHY，RU 另機模擬 | 無 | B＋F | ✓全 |
| AtlasRAN（2603.14661） | 檔上只見 arXiv v5 | OAI gNB＋RFSim＋Sionna-RK CUDA LDPC，DGX Spark；GPU 19–45%，DU CPU 206–325% | 無 | G（RAN 基線） | ✓全 |
| SMEC（2601.19162） | 檔上只見 arXiv v2 | srsRAN 與邊緣 AI 分機 | stress-ng 與自寫 CUDA 壓力器（代表其他邊緣任務） | G | ✓全 |
| Sensors Cloud-RAN | Sensors 2024 | 真 OAI LTE eNB 5 MHz＋B210＋手機 | stress-ng（附完整命令列）、UDP 背景流量 | 反向 D＋F | ✓全 |
| PRINCIPIA（Ocampo） | IEEE TNSM 20(3) 2023（後印本） | 真 OAI LTE eNB，vBBU 釘 4 核 | stress-ng（含以 RT 優先權 99 代表即時應用） | A＋F＋D（CPU） | ✓全 |
| UT Dallas 兩篇 | ICCD 2019；另一篇頁首亂碼 | 真 OAI LTE eNB 5 MHz，Docker 同核 | PARSEC vips／x264 代表 MEC；OAI 模擬模式的 2 DU＋2 RU 當佔用者 | G（近 A，CPU） | ✓全 |
| vRAN 運算與記憶體特性（2201.00673） | 檔上只見 arXiv v1 | 真 srsENB LTE 10 MHz；給出 CPU% 對 MCS／RB／UE 數的線性式 | 無 | G（E 的係數來源） | ✓全；EURECOM 修訂版 ◐部 |
| ALARM、Noisy Neighbor B5G、HarvestContainers、D-STACK | 見附錄 | 無共置或無 RAN，短記 | — | G | ✓全 |

**數值模型與資料集出處**：LARV（2208.05282，accepted TNSM，E）、Bayesian BDDQN（2312.16142，E）、Fair O-RAN（2402.11285，POMACS，B＋E）、FALCON（GLOBECOM 2019）、Madrid LTE（WiNTECH'23）、Milan／Trentino（Scientific Data 2015）、NG-Scope（Proc. ACM MACS 2022）、TGaming（2402.04454）、Twinning（WiNTECH '24）。內容見第四節與附錄 I。

## 二、(a) 做法分類總表

| 類 | 讀到的例子 | 所需硬體與軟體 | 真實程度 | 審稿上的弱點（依作者自述或原文可見者） |
|---|---|---|---|---|
| A 真 RAN 堆疊與 AI 同機同卡 | Eunoia、Kundu、Villa、InterfO-RAN、SLA-LLM、Polese Beyond Connectivity、Weaver §7.1、Control-Compute Contract、Workload-Aware、Real-Time dApps、Sionna RK；CPU 版：Concordia、EdgeRIC、PRINCIPIA、REAL、Obiuwevwi | 全 PHY 在 GPU 者一律是 Aerial＋GH200／H100／A100／GB10，另加 O-RU 或 RU emulator、PTP 與前傳網卡；只有 LDPC 在 GPU 者是 OAI＋Sionna RK 或 OCUDU，平台全是 DGX Spark／Jetson；CPU 版只需 OAI／srsRAN＋RFsim／ZMQ 或 USRP | 最高 | 規模小（多為 1 cell、1–4 UE）；多數沒有報 RAN 的 GPU 佔用數字；Eunoia 自稱 "early prototype"；Weaver 自述只有 LDPC 在 GPU |
| B 只跑基頻運算核心 | YinYangRAN、Beaver、ScaleRAN、CloudRIC、Fair O-RAN、MegaStation、Hades、Nexus、Weaver §3、Villa 的 10 cell 段、DecodeX | GPU LDPC 或 cuPHY 管線＋測試向量；不需射頻、不需 L2。Beaver 用 Aerial 25-3，ScaleRAN 用 Aerial 的 LDPC 解碼器，YinYangRAN 用未具名商用庫 | 中高（運算是真的，流量是重播或合成的） | 不含 MAC 排程、前傳、UE 行為；Beaver 自述 "it is not a multi-slot traffic trace"；trace→需求的映射多未公開；YinYangRAN 的 cell 數與天線未寫 |
| C 錄佔用序列後重播 | 只有 Weaver §7.1.2 後半與 §7.2（把 DGX Spark 上錄到的 SM 保留序列縮放後搬到 L40S，再對上真的訓練） | 需要先有一台能跑 RAN 的機器錄序列；重播端只需能設定保留量的機制（Weaver 用 Green Context） | 中 | 卡上沒有 RAN，看不到 AI 對 RAN 的反向干擾；序列未見公開；只代表 LDPC、單 cell、40 MHz；僅 arXiv |
| D 合成佔用程式／壓力器 | 代表 RAN 的：本次讀到的範圍內未見。代表「鄰居」或「另一方」的：MegaStation（忙碌輪詢／GEMM 佔 SM）、Workload-Aware（合成 co-runner）、Control-Compute Contract（25%／75% emulated GPU load 代替 LLM）、SMEC（stress-ng＋自寫 CUDA 壓力器）、Sensors Cloud-RAN 與 PRINCIPIA（stress-ng）、Nuberu（常態分布時長的合成 vDU） | 任意 GPU／CPU | 低 | 文獻裡壓力器代表的一律是干擾者，受測的 RAN 是真的；反過來用壓力器代表 RAN 沒有先例可引 |
| E 模擬器或數值模型的參數 | CAORA、Shah、C2AIR、HAF、AI-RAN 技術經濟模型、Signaling-storm、LARV、Bayesian BDDQN、Constellate | 不需硬體 | 最低 | Shah 自述 "preliminary evaluation"、每任務 1 MIG 為假設；CAORA 未給 RNTI→GPU 的換算依據；C2AIR 自述尾巴分布 "must be measured rather than assumed"；HAF 未公布工作量數值 |
| F 靜態切分 | MIG：Kundu（40／60）、Villa（4g／3g）、SLA-LLM（3g.48GB）、Polese（40／20／10 GB）、C2AIR（模型內）。MPS 百分比：Eunoia 的基線（108／24、52／80 SM）、YinYangRAN（動態版）。CPU 專用核：Concordia 所述業界慣例、EdgeRIC、Villa、OAI 密集部署（每實例 8 核）、RENC（1 cell 11 個即時核） | MIG 需支援的 GPU；MPS 與 CPU pinning 無特殊需求 | 視 RAN 是否真跑 | Beaver Table 3：MPS 只切運算不切記憶體頻寬，重推論負載會讓 vRAN 超時；YinYangRAN 自述 MPS 不提供記憶體與快取隔離 |

**可直接引用的 RAN 佔用數字（都連條件；全部不是 A40）**

| 來源 | 條件 | 數字 |
|---|---|---|
| X5G §5.6 | GH200、Aerial L1、1 cell、100 MHz、4×4、1 UE | GPU 利用率約 10%（無 UE）、35–40%（閒置與上行）、約 50%（下行） |
| Kundu Sec. V | GH200、Aerial、1 gNB、4T4R、100 MHz；量法未寫 | RAN-only "would peak at 40% GPU usage" |
| InterfO-RAN Sec. 4 | A100、Aerial cuBB；條件未細列 | "at most 50% of the GPU resources" |
| Beaver §3.1、Table 4 | H200、Aerial 25-3、tv-28（100 MHz、273 PRB、4 層、MCS-27） | 20 cell 用約 60% SM 運算、HBM 頻寬 <10%；最小安全配置 72／132 SM；每 cell 48.3–113.5 µs |
| Weaver §3.1 | DGX Spark 48 SM、OAI＋GPU LDPC、單 DU、40 MHz | 最壞 SMU 約 35%，多數操作點 <20%；最壞解碼約 700 µs |
| YinYangRAN §III-A | A100、100 MHz DU、LDPC、1 ms 目標 | 所需 SM 比例 1%–80%（隨 MCS／SNR／負載） |
| CloudRIC | V100、單一 100 MHz DU、x1 負載、10 個活躍 UE、LDPC | GPU 使用率 <12% |
| OCUDU CUDA PHY 表 I | GB10、100 MHz、4T4R 六 sector、full-buffer 單 UE | GPU 平均 21%、峰值 30%，主機 CPU 平均 50% |
| AtlasRAN | DGX Spark、OAI＋RFSim＋CUDA LDPC、106 PRB、1–12 UE | GPU 19–45%，DU CPU 206–325%（作者警告為模擬時間膨脹） |
| C2AIR Sec. V-B（換算，非量測） | A100X、100 MHz 4T4R，引 Aerial SDK 23-1 product brief | 每 cell 9 SM（平均負載）／18 SM（尖峰） |
| Concordia Fig. 4a、Table 2 | Xeon Platinum 8168、FlexRAN v20.02 | 2× 100 MHz TDD cell 需 12 核、平均使用率 33%；7× 20 MHz 需 8 核 |
| RENC | FlexRAN＋CapGemini、100 MHz 4×4 | 1 cell 11 個即時核、2 cell 13 個 |
| OAI 密集部署 §4 | OAI、100 MHz 4T4R µ=1、純 CPU＋FEC 加速器 | 每 gNB 實例 8 個獨占核 |
| EdgeRIC §6.2 | srsRAN 10 MHz 滿載 | 同機 RIC 多用約 20% CPU |

本次讀到的範圍內未見：CU、near-RT RIC 的 GPU 佔用數字；任何在 A40 上量到的 RAN 佔用。

## 三、(b) 對一台「2 張 A40、32 核、125 GB、無射頻、無 MIG、可用 MPS」的主機

只根據文獻與官方文件判斷，沒有做任何實際測試。「硬性障礙」指官方文件或論文原文明寫不支援或沒有；其餘寫成「文件未涵蓋」。

**與每一類都有關的官方文件事實**

| 事實 | 原句（逐字）與出處 |
|---|---|
| A40 不支援 MIG | "MIG is supported on GPUs starting with the NVIDIA Ampere generation (that is, GPUs with compute capability >= 8.0). The following table provides a list of supported GPUs:"——NVIDIA MIG User Guide，Supported GPUs，Table 1（頁面標 Last updated Nov 04, 2026）。Table 1 的 Ampere 列只有 A100 與 A30；A40 不在表中。A40 的 compute capability 在 NVIDIA 開發者網站 developer.nvidia.com/cuda/gpus 的表中列在 8.6 一欄 |
| MPS 的百分比不是保留 | "Setting the limit does not reserve dedicated resources for any MPS client context. It simply limits how much resources can be used by a client context."——NVIDIA MPS 文件，When to Use MPS，Dynamic Execution Resource Provisioning |
| Aerial 的受支援平台 | Software Manifest（Release Version: 26-2）的 gNB Server 欄只列 "NVIDIA MGX ARC Pro System"、"Supermicro Grace Hopper MGX ARS-111GL-NHR (Config 2)"、"NVIDIA DGX Spark"；並註 "Aerial support of Gigabyte E251-U70, NVIDIA AX800, A100X, A100, CX6-DX has reached End of Life (EOL)." |
| Aerial 與 MIG 的關係 | "While MIG enables sandboxed operation and GPU utilization optimization, it is not necessary to run workloads such as (Aerial RAN + dApps)."——Aerial CUDA-Accelerated RAN，Overview，Hardware Architecture |
| cuPHY 有不接網卡與 L2 的獨立測試台，且本身靠 MPS | "cubb_gpu_test_bench: a C test bench that runs the multi-cell multi-channel cuPHY standalone GPU workload (that is, without I/O to and from NIC or layer 2)."；"It relies on NVIDIA Multi-Process Service (MPS) to share the GPU among multiple channels."——Running Aerial cuPHY，Running cuPHY Performance Testing Scripts |
| cuPHY／pyAerial 的 GPU 測試範圍 | "pyAerial, similarly to Aerial cuPHY, is by default built for GPUs with compute capabilities 8.0 and 9.0, and these are also what pyAerial has been tested against. There is no guarantee that pyAerial will work correctly with other GPUs."——pyAerial，Getting Started |
| 測試向量要先產生 | "Test vectors must be generated before running these examples."——Running Aerial cuPHY（產生方式為 Aerial Python mcore 模組或 Matlab 5GModel） |
| OAI 可不接射頻 | "This is an RF simulator that allows to test OAI without an RF board."；"It is not designed to do high performance testing."——OAI radio/rfsimulator/README.md 與 doc/system_requirements.md；後者列模擬射頻下 gNB 最低需求 "CPU: 2"、"Memory: 4Gi" |
| OAI 的 GPU 卸載文件講的是 UE 端 | "This tutorial explains how OAI nrUE can use GPU to offload LDPC decoder."——OAI doc/NR_SA_Tutorial_OAI_nrUE_GPU_offload.md，測試平台列 Jetson AGX Orin 與 DGX Spark |
| Sionna Research Kit 的平台 | "If you have your DGX Spark (DGX OS 7.3 or later) or Jetson (Jetpack R36.3 or later) system ready and if you are experienced with OAI, the shortest path to get started is:"——Sionna Research Kit，Quickstart |
| srsRAN 可不接射頻 | "srsUE is intended to be used for proof-of-concept and initial testing to allow users to test srsRAN Project without the need for expensive hardware."——srsRAN Project 文件，srsRAN gNB with srsUE（ZeroMQ 設定在同頁） |

**逐類判斷**

| 類 | 需要什麼 | 對這台主機 | 依據 |
|---|---|---|---|
| A（全 PHY 在 GPU：Aerial 端到端） | Aerial 受支援的 gNB 伺服器、前傳網卡、PTP、O-RU 或另一台跑 RU emulator | **有硬性障礙**：平台不在 Software Manifest 內（x86＋A40 未列，連 A100 也已 EOL）；端到端需前傳網卡；Eunoia 的 RU emulator 另佔一台 GH200 | Aerial Software Manifest；Eunoia §4 |
| A（只有 LDPC 在 GPU：OAI＋Sionna RK 或 OCUDU CUDA PHY） | OAI gNB＋RFsim UE（無需射頻）＋GPU LDPC 外掛 | **文件未涵蓋**：讀到的全部案例都在 DGX Spark／Jetson（統一記憶體）；Sionna RK 文件只列這兩種平台；另一篇原文寫 "Mainstream OpenAirInterface does not feature any maintained capability of offload to a GPU."（2605.22638 §5.2）。x86＋離散 GPU 能否運作，文件與論文都沒寫 | Weaver、AtlasRAN、Sionna RK Quickstart |
| A（CPU 版：RAN 堆疊只佔 CPU，GPU 全給 AI） | OAI＋RFsim 或 srsRAN＋ZMQ；每個 gNB 幾個核 | **無硬性障礙**：純 CPU、不需射頻；先例有 Obiuwevwi（單台 i7／32 GB，2 個 OAI gNB＋FlexRIC）、REAL（"one PC"）、Fed. Neuroevolution、dApps 效能特性。但這樣 RAN 不佔 GPU，與 AI 只爭 CPU | OAI system_requirements；srsRAN 文件 |
| B（只跑基頻核心） | 一個能在 A40 上跑的 GPU 基頻核心＋輸入（測試向量或合成 TB）＋驅動負載形狀的 trace | **無文件明寫的禁止，但也沒有保證**：(1) cuPHY 獨立測試台不需網卡與 L2，且本身用 MPS，形式上最貼近「無射頻、可用 MPS」；(2) 但 A40 是 compute capability 8.6，文件寫 cuPHY 預設只對 8.0 與 9.0 建置與測試，對其他 GPU "no guarantee"；(3) 測試向量要另行產生；(4) DecodeX 在 RTX 6000 Ada 上觀察到不規則行為並歸因於缺原生支援（附錄 E）。YinYangRAN 的 LDPC 庫未具名、無從取得 | Running Aerial cuPHY；pyAerial Getting Started；Beaver 附錄 A |
| C（重播佔用序列） | 一份 RAN 的 GPU 佔用序列＋在重播端能強制保留量的機制 | **兩個缺口**：(1) 本次讀到的範圍內沒有公開的 RAN GPU 佔用序列（Weaver 的序列未見釋出；第四節所有資料集都只有無線面或流量面）；(2) Weaver 用 Green Context 強制保留，而 MPS 的百分比依官方文件是上限不是保留。可行的替代是用文獻裡的 RAN 佔用數字（第二節數字表）配合公開流量 trace 的時間形狀自行合成序列——那就不再是 C，而是 D／E | Weaver §7.2；MPS 文件 |
| D（合成佔位程式） | 任意 CUDA 程式 | **無硬性障礙**。但文獻中壓力器代表的都是干擾者而非 RAN；作為「RAN 的代表」沒有先例，須靠第二節的數字與 trace 形狀說明佔位量從何而來 | MegaStation §3.2；SMEC 附錄 A.2 |
| E（模擬／數值參數） | 不需硬體 | **無障礙**，但真實程度最低，且與「實機量測」的定位不合 | CAORA、C2AIR |
| F（靜態切分） | MIG：不可用。MPS 百分比：可用。整卡：2 張 A40 可一張給 RAN 佔位、一張給 AI。CPU pinning：32 核可行 | **MIG 有硬性障礙**；MPS 百分比可用但不是保留、也不隔離記憶體頻寬；整卡與 CPU 專用核無障礙 | MIG Supported GPUs；MPS 文件；Beaver Table 3；YinYangRAN §III-D |

與 A40 同型號的出現處：本次讀到的範圍內只有 2509.01906，原句 "Tail model: Hosted on a high-performance GPU server with 512GB of RAM, and 2x NVIDIA A40 GPUs."——A40 承載的是 AI 的後半模型；該檔沒有寫 Aerial 基頻跑在哪種硬體上，不能當作「Aerial 可在 A40 上跑」的依據。

## 四、(c) 用來驅動 RAN 負載的公開 trace 與資料集

**先講結論**：本次讀到的範圍內，所有公開資料集都只有無線面排程或流量面資料，沒有一份包含基地台的 CPU／GPU 佔用序列。把 trace 換成運算量的做法都是各論文自己加的一層映射。

| 名稱 | 來源（照檔上所印） | 內容 | 誰用它驅動 RAN 負載、怎麼用 |
|---|---|---|---|
| Madrid LTE dataset（Fernández Pérez, Fiandrino, Widmer，ACM WiNTECH'23） | 檔上連結印為 https://git2.networks.imdea.org/wng/madridlte-dataset（斷行處是否含連字號無法確定；本機舊筆記記為 madrid-lte-dataset） | FALCON＋USRP B210 被動解 PDCCH；Madrid 6 個基地台、三家業者、2020 與 2021、各站 74–353 小時；毫秒級；欄位 timestamp／方向／RNTI／TBS。授權檔上未寫 | Beaver：選單一基地台，"map its traffic intensity to vRAN demand"，複製到 16 cell（映射規則未寫）。Weaver §3.2：以改過的 OAI phy-test 重播六站流量。Twinning：聚合成 1 s 後轉成 MGEN 腳本在 Colosseum 上重現 |
| TRACTOR（Groen 等，IEEE ICC 2024） | 引用它的論文未附連結；本機舊筆記記為 https://genesys-lab.org/tractor（本次未讀其原文） | 依 Weaver 與 Beaver 的描述：4-UE 情境的應用流量、每 UE 上行 RSSI／SINR、時變 MCS | Weaver：OAI RFSIM 重播兩個 4-UE 情境各 600 s，RSSI／SINR 換成 path-loss 與 noise-power。Beaver：每個裝置的 MCS 序列複製到 4 cell，假設 PRB 全用 |
| Open RAN commercial traffic twinning dataset（Bonati 等，WiNTECH '24） | https://github.com/wineslab/open-ran-commercial-traffic-twinning-dataset | 超過 500 小時／450 GB 的 PHY／MAC／App KPM（250 ms 視窗），srsRAN on Colosseum，LTE FDD 10 MHz；CC BY-NC-SA 4.0（NSF 典藏版所印）；欄位不含 CPU／GPU | 該文自己：Madrid trace → 分群 → MGEN → srsRAN |
| ColO-RAN dataset（Polese 等） | ColO-RAN 檔上只承諾釋出；本機舊筆記記為 https://github.com/wineslab/colosseum-oran-coloran-dataset | 3.4 GB、73 小時以上的 KPM | ScalO-RAN：E2 流量產生器隨機抽 KPI 餵 xApp（驅動的是 AI 推論負載，不是 RAN 運算） |
| 巴塞隆納基地台量測（Perifanis 等，Computer Networks 235, 2023） | https://github.com/vperifan/Federated-Time-Series-Forecasting/tree/main/dataset | 三個地點（Les Corts–Camp Nou、Poble Sec、El Born），2018–2019；含 RNTI 數 | CAORA：RNTI 數 min-max 正規化後直接當 RAN 的 GPU 需求比例 |
| Telecom Italia Milan／Trentino（Barlacchi 等，Scientific Data 2:150055，2015） | Harvard Dataverse，DOI 10.7910/dvn/EGZHFV；ODbL | CDR 活動量，2013-11-01 至 2014-01-01，10 分鐘粒度、約 235 m 方格。"Internet traffic activity" 是經未公開常數縮放的 CDR 筆數，不是 Mbps | LARV、Bayesian BDDQN：餵進由 srsENB 實測訓練的「流量→CPU 核數」模型。AI-RAN 技術經濟模型：取逐時負載形狀 |
| CloudRIC 資料集 | https://doi.org/10.5281/zenodo.10691661 | MCS×SNR×RB 組合下 CPU／GPU LDPC 解碼的延遲與能耗（約 2M 筆）；另稱 TTI 級流量 trace 亦公開 | CloudRIC：以 TTI 級 trace 放大 x4…x128 驅動 LDPC |
| vrAIn 資料集 | https://github.com/agsaaved/vrain | srsLTE vRAP 的 context–CPU 配置–效能樣本 | vrAIn 自己 |
| Azure LLM inference trace（引 DynamoLLM, HPCA 2025）、BurstGPT | 檔上未附連結 | LLM 請求到達與長度 | HAF、AI-RAN 技術經濟模型：驅動 AI 側，不是 RAN 側 |

**只有工具、沒有資料集**：FALCON（GLOBECOM 2019，只釋出程式）、NG-Scope（只釋出原始碼）、TGaming／NG-Scope5G（無資料集、無連結）、5GSniffer（YinYangRAN 與 CloudRIC 用來自錄）。

**自錄未公開**：YinYangRAN（Falcon＋5GSniffer，"a major European city" 4 個 cell，24 小時、5 分鐘粒度）；Concordia（Falcon，劍橋三個 LTE cell，1 小時）；Hades（Falcon）；Fair O-RAN（Frankfurt 商用網 FALCON trace）；Constellate（非公開商用 5G，2910 個 cell，7 天）；Weaver 的 SM 保留序列；Eunoia 的訓練資料。

**不靠 trace 的負載產生法**：Aerial 測試向量（Beaver、Villa、Eunoia 的 TestMAC＋RU emulator）；OAI phy-test／ulsim（Weaver §3、OAI 密集部署）；iperf 固定速率（Villa 100 Mbps、InterfO-RAN、SLA-LLM 200 Mb/s、Obiuwevwi 10 Mbps）；D-ITG（Weaver）；MGEN／TGEN（ColO-RAN、AIRIC、Twinning）；合成樣態（ScaleRAN 的 CBR／正弦／三角／週期突發；Shah 的離峰／尖峰區間）。

## 五、(d) 「RAN 用 AI 模型的訓練」是否曾與 RAN 佔用同時出現

| 組合 | 讀到的例子 | 有沒有共存期間的量測 |
|---|---|---|
| RAN 用模型的**訓練**＋真 L1 在同一張 GPU | Basaran（LSTM 流量預測 xApp） | **沒有**。摘要聲稱 "the GPU is simultaneously used for real-time L1/L2 processing and AI model training"，但訓練時間表比的是 CPU 對 GPU，沒寫訓練時 gNB 是否在運作，也沒有 L1 端的量測 |
| RAN 用模型的訓練＋真 RAN 堆疊同機（RAN 在 CPU） | RANPilot（srsRAN 與 RTX 4090 同一台工作站；續調約 3 分鐘、GPU 記憶體約 1.5 GB）；REAL（PPO 線上訓練直接對 srsRAN）；xSlice（線上訓練，但 RAN 分 4 台）；BRAIN（線上訓練，位置未寫） | **沒有量 RAN 的佔用，也沒有量互相的影響**。RANPilot 檔上沒有明寫訓練與 RAN 同時、也沒有明寫訓練在那張 4090 上 |
| **非** RAN 用模型的訓練＋真 RAN 在同一張 GPU | Polese Beyond Connectivity（CIFAR-100 上訓練 CNN／ResNet，MIG 靜態三分，只報 RAN 吞吐與 CRC 中位數「一致」）；Weaver §7.1.2 前半（合成 GEMM 鏈對真 OAI LDPC） | 有，但很有限 |
| 非 RAN 用模型的訓練＋**重播的** RAN 佔用序列 | Weaver §7.1.2 後半、§7.2（OPT 訓練對上重播的 SM 保留序列） | 有（訓練端）；RAN 端不在卡上 |
| 非 RAN 用模型的訓練＋真 RAN 在同一組 CPU | Concordia（MLPerf ResNet-50 訓練，CPU 上） | 有 |
| RAN 用模型的**推論**＋RAN 佔用同卡 | YinYangRAN（TES-RNN）、Villa（PRB Power、cuSense）、InterfO-RAN（CNN）、Sionna RK（神經接收機）、XAI-on-RAN | 有 |
| 訓練只是外部事件或架構元素 | Bensalem、Polese dApps／ISAC、Kundu Sec. III、ColO-RAN | 無實驗 |

**本次讀到的範圍內未見的組合**

1. RAN 用 AI 模型的**訓練**與 RAN 的 GPU 佔用同卡，且有共存期間的量測（任一方的延遲、吞吐或期限違反）。
2. RAN 用模型的**推論與再訓練**同時與 RAN 佔用共用同一張 GPU（三者同卡）。
3. 以 **MPS** 作為訓練與 RAN 佔用之間的共用機制並有量測（MPS 的實測只見於推論：YinYangRAN、Villa、Eunoia 基線、Beaver 的重現）。
4. 在 **A40** 或其他不支援 MIG 的資料中心級離散 GPU 上量到的 RAN 佔用。
5. 公開的 RAN **GPU 佔用序列**資料集。
6. 以壓力器或佔位程式**代表 RAN**（而非代表干擾者）的實驗。
7. O-CU 或 near-RT RIC 的 GPU 佔用量測（CPU 側只有 EdgeRIC 的約 20% 增量與 Concordia §7 的延伸設想）。

## 六、(e) 更正與未完整讀清單

### 6.1 對本機舊筆記與總表的更正

| # | 舊說法 | 原文實際情形 |
|---|---|---|
| 1 | 總表把 CAORA、Shah 的做法類別記為「A」 | 兩篇都是 Python 模擬，沒有跑任何 RAN 軟體，應為 E |
| 2 | Kundu 標「IEEE Communications Magazine」 | 檔上只印 "This work has been submitted to the IEEE for possible publication." |
| 3 | Basaran 標「2025 IEEE ICC」並附頁碼 | 檔上沒有任何刊登註記；ICC 2025 只出現在下載網址檔名與他文參考文獻 |
| 4 | Basaran「訓練與 L1 同卡」當作已有實驗 | 只有聲稱；Table II 是 CPU 對 GPU 的訓練時間，且 24.3%（依表內 500 epochs 的數字計算）與摘要的 32% 對不上，檔上未說明 |
| 5 | CAORA 標「IEEE OJ-COMS」、R_max「即 3 張」 | 檔上無刊登註記；「3 張」是推算，檔上只有 21 MIGs 與每張 7 個實例 |
| 6 | YinYangRAN 的樣態來自「馬德里」 | 檔上只寫 "a major European city"；INFOCOM 2024 也不是本檔所印 |
| 7 | YinYangRAN 稱「DU 工作」在 GPU | 檔上是 FEC／LDPC 解碼，並有 FlexRAN CPU 後備；商用庫未具名 |
| 8 | Villa「比較 MPS 與分時」 | MIG、MPS、時間切片三種都測；10 cell 段用 RU emulator＋測試向量，不是真射頻 |
| 9 | Weaver 的跨站排程分析記為實測 | 附錄 D.4 寫是把 6 分鐘 trace 餵進 "our training simulator"；其 YinYangRAN 基線的 MPS 是模擬的 |
| 10 | ScalO-RAN「兩個租戶」、推論剖析在 Sec. IV | 檔上是 3 個租戶（只接受兩個）、剖析在 Sec. V；且明文假設 AI 應用跑在專用伺服器 |
| 11 | MX-AI「射頻以模擬取代」 | 原文沒寫射頻形式 |
| 12 | Fed. Neuroevolution「同機」「GPU 有被使用」 | 原文都沒明寫 |
| 13 | Concordia 的 LDPC 加速一節未確認 | 是 §7，用 FPGA（Terasic DE5-Net），不是 GPU；附錄註明未經同儕審查 |
| 14 | Polese dApps／ISAC「測試床組成未讀到」 | OAI 5G 測試床、3.6 GHz、40 MHz、gNB 單天線；dApp 用子空間法（MUSIC），不是神經網路 |

### 6.2 對本輪讀者回報的更正（我親自核對原文後）

- 2509.01906：讀者摘要寫「Aerial＋OAI 跑在一台有 2 張 A40 的伺服器」。原文只寫 tail model 在 2× A40 的 GPU 伺服器（§VI-A），Fig. 1 把各元件畫在同一個 "GPU Server" 方塊；Aerial 用哪張卡、是否與 tail model 同卡，檔上未寫。附錄 F 的該節已照此寫。
- 任務分派時我把 s2_1907.10110 與 s2_ocampo_tnsm 歸為數值模型，實際分別是 FALCON（監測工具）與 PRINCIPIA（真 OAI 測試床）。
- s2_2409.16217 與 s2_nsf10642911 是同一篇（Twinning），差別只在頁首頁尾。

### 6.3 各檔自身的不一致（照錄，未裁定）

- xSlice：每支手機流量上限一處寫 210、一處寫 220 Mbps；Table V 文字說四種策略、表有六列。
- dApps 效能特性：GPU 使用率內文 "below 2%"、圖說與結論 "<10%"。
- Kundu：標題句寫動態配置，內文只有固定 40／60。
- C2AIR：每 cell 需求以 108 SM 換算，MIG 設定以 7×14＝98 SM／張，檔上未解釋。
- CloudRIC 主論文與 demo 的會期日期不同；RENC 的功耗與核數各處不一；vrAIn 封面 2022、版權行 2020。
- 5G 控制通道是否加密：Twinning 與 NG-Scope／TGaming 說法不一致。

### 6.4 未完整讀與取不到

| 來源 | 狀態 | 說明 |
|---|---|---|
| KOALA（SSRN 7642217） | ✗ | https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=7642217 回傳 "Content Blocked" 頁；未讀，本檔不對其內容作任何陳述 |
| Savannah（MobiCom 2024） | ✗（已下載未讀） | 「Agora 或 Savannah」只讀了 Agora |
| X5G 的 workshop 版（arXiv 2310.17062）、Janus 技術報告版 | ✗（已下載未讀） | 已讀其期刊版／會議版 |
| TRACTOR 原始論文（Groen 等，ICC 2024） | ✗（未取得） | 其內容只經由 Weaver 與 Beaver 的描述得知；連結取自本機舊筆記 |
| YinYangRAN 的 IEEE 正式版 | ✗ | 讀的是 Zenodo 作者版（10 頁，全文） |
| 2201.00673 的 EURECOM 修訂版 | ◐部 | 以程式比對後只讀差異段；數字與 arXiv 版相同 |
| s2_nsf10642911（Twinning 的 NSF 典藏版） | ◐部 | 只做差異比對 |
| vrAIn 後印本第 2336–8849 行 | ◐部 | 文字檔逐字元碎行、雙欄交錯；圖 17–23 的數值無法還原 |
| Real-Time dApps（2609.07805） | ✓全，但引用前要對 PDF | 雙欄交錯，五句引文以單行片段登錄；表 II 由錯位文字重組 |
| DecodeX Fig. 3、Beaver Table 1／4 中段、Madrid 表 1、EdgeBOL 期刊版 Table I | — | 表圖數值在文字檔錯位，未逐格還原 |
| s2_polito_costeff | ✗ | 第一輪搜尋下載到的是 HTML 頁而非 PDF，未讀；題名未能確認 |
| 各篇參考文獻 | — | Janus、Agora、2609.07805、2608.04338、2602.14033 的參考文獻未逐條讀 |
| NVIDIA Aerial 文件 | ◐部 | 讀了 Overview、Software Manifest、Installation Guide 首頁、Running Aerial cuPHY、Running cuBB End-to-End 開頭、E2E gNodeB on MIG 開頭、RU Emulator、TestMAC、pyAerial Overview 與 Getting Started、Limitations；其餘頁未讀 |
| NVIDIA MPS 文件 | ◐部 | 讀了 When to Use MPS 前段與 Appendix: Environment Variables 的兩個變數；其餘未讀 |

---

# 附錄：逐篇完整紀錄

以下附錄 A–J 為各組讀者的原始紀錄，未經改寫。各節的「與本機舊筆記不符之處」已彙整於第六節。


---

# 附錄 A（原始紀錄 rec_R1.md）

## 研讀紀錄 R1（H2 組）：Weaver／Beaver／Eunoia／YinYangRAN／Concordia

- 讀法：五篇皆以 Read 把 `txt/<名稱>.txt` 從第 1 行讀到最後一行（含參考文獻與附錄）。表格欄位錯位處，Concordia 的 Table 1／2／3 與 Fig. 4a 另對照 `txt_layout/concordia.txt`。
- 引文：全部寫入 `rec_R1.quotes.json`，以 `verify.py` 比對，結果 PASS 97/97。
- 圖中曲線上的數值，文字檔只讀得到正文與圖說寫出的數字；下文未寫出的即「檔上未寫」。
- 類別代號依 `_讀者指示.md`（A 真 RAN 堆疊同機同卡／B 只跑基頻核心＋trace 或合成樣態／C 錄佔用序列後重播／D 合成佔用程式／E 模擬器參數／F 靜態切分／G 不屬 A–F）。

### 總覽（五篇各設定的 RAN 佔用放入方式）

| 篇 | 設定 | RAN 佔用怎麼放進去 | 同卡的 AI | 類別 |
|---|---|---|---|---|
| Weaver | §3.1 微觀量測 | OAI `ulsim`＋SionnaRK GPU LDPC，掃 MCS×PRB（無 AI） | 無 | B |
| Weaver | §3.2 巨觀量測 | 改過的 OAI `phy-test` 重播六站商用流量 trace（無 AI） | 無 | B |
| Weaver | §7.1 控制器 | 真 OAI gNB（只有 LDPC 解碼在 GPU）＋RFSIM UE 重播 TRACTOR；另有 USRP B210＋2 支手機 OTA | 合成 64-GEMM 鏈（同卡 DGX Spark） | A |
| Weaver | §7.1.2 後半／§7.2 訓練 | L40S 上**沒有 RAN**，重播在 DGX Spark 錄到的 SM 保留序列（依 SM 數縮放） | OPT 訓練 | C |
| Weaver | §7.2.3 大規模 | Morphling 模擬器，輸入 TRACTOR 導出的 SM 保留序列 | OPT-13B–70B（模擬） | C＋E |
| Beaver | 全部 | Aerial cuPHY 上行／下行管線，重播單 slot test vector 並複製成多 cell；動態段以 Madrid／TRACTOR trace 驅動 | 壓力器、推論 kernel、vLLM 推論 | B |
| Eunoia | OTA | Aerial（ARC-OTA 1.7）全 PHY＋Foxconn O-RU＋Amarisoft UE 模擬器，1 cell 4 UE | TimelyLLM 推論（70B） | A |
| Eunoia | 多 cell | Aerial PHY 由 TestMAC＋RU emulator 驅動，最多 27 cell | TimelyLLM 推論（Llama-3.1-8B） | A（模擬射頻／L2） |
| YinYangRAN | 全部 | 商用 GPU LDPC 解碼（BBDev 驅動），RU／UE 為模擬，依側錄 trace 樣態合成 TB | TES-RNN 推論 | B |
| Concordia | 全部 | 真 FlexRAN PHY 在 CPU，流量為自製產生器的 emulated trace（LTE 樣態放大） | CPU 上的 Redis／Nginx／TPCC／MLPerf 訓練 | A 的 CPU 版（無 GPU） |

---

### Weaver（arXiv 2609.35276）

- 題名／作者（照檔）：WEAVER: A System for AI-RAN Compute Sharing with Foundation Model Training／Leyang Xue∗, Tianxin Wang∗, Xin Zhe Khooi∗, Jiaxun Yang, Dheeraj Mahendiran, Yufeng Xia, Mun Choon Chan, Myungjin Lee, Mahesh K. Marina（∗同等貢獻）；The University of Edinburgh、National University of Singapore、Cisco Research。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記。逐字："arXiv:2609.35276v1 [cs.DC] 28 Sep 2026"。
- 硬體：
  - RAN 側：NVIDIA DGX Spark（48 SM）一台。OTA 小節加 USRP B210 與兩支 5G 手機。CPU 型號、RAM：檔上未寫。
  - 訓練側：單卡實驗 NVIDIA L40S 一張；八站測試床每站一張 L40S（48 GB），分散在不同城市（站間頻寬 0.3–20.5 Gbps、延遲 0.2–30.5 ms，Table 11／12）。
  - 128–512 站：模擬（建在 Morphling 上）。
  - 編排（Kubernetes 等）：檔上未寫。
- RAN 部分是什麼：
  - OpenAirInterface 5G NR 堆疊（gNB，SA）＋Sionna Research Kit 的 GPU 加速 LDPC 解碼。**只有 LDPC 解碼在 GPU**，其餘 PHY／MAC 在 CPU（Fig. 5 標示 GPU Scope＝"Physical Layer (PHY) [GPU-accel. LDPC Decoding]"）。作者明言全 L1 上 GPU 尚未做（見限制引句）。
  - 控制器是包住 OAI MAC 上行排程器的 O-RAN dApp。
- RAN 的負載怎麼產生（分設定）：
  1. §3.1 微觀特徵：OAI `ulsim` 掃 MCS 0–28 × PRB 0–273，LDPC 固定 10 次迭代；單一 DU；無 AI 同卡。
  2. §3.2 巨觀特徵：改過的 OAI `phy-test` 重播 [52]（Pérez, Fiandrino, Widmer，ACM WiNTECH 2023）六個都會／郊區站的商用流量 trace；無 AI 同卡。
  3. §7.1.1 應用效能：(a) OTA，USRP B210＋2 支手機，iperf3 5 分鐘、WebRTC 10 分鐘；(b) 3 個 OAI RFSIM UE，D-ITG 產生突發 UDP（每 UE 穩定 800 kbps＋20 秒 3.6 Mbps 突發，總尖峰約 13.2 Mbps），通道依 TRACTOR 重播。
  4. §7.1.1 SM 穩定度：OAI RFSIM 重播 TRACTOR [19] 兩個 4-UE 情境各 600 s（Scen.1＝Multi-UE/Trial2/multi4，靜止；Scen.2＝Multi-UE/Trial3/multi4，含步行 UE）；trace 的 UL RSSI／SINR 換算成 RFSIM 的 path-loss 與 noise-power，經 OAI telnet 介面更新；較短的 UE trace 以迴圈補足。
  5. §7.1.2 前半：同上 RAN 設定「真的在跑」，同卡加合成訓練負載（4 UE，每案 120 s）。
  6. §7.1.2 後半與 §7.2：**沒有 RAN 在卡上**，重播先前錄下的 SM 保留序列。
  - cell 數：1 個 gNB／單 DU（多 cell 未做）；頻寬 40 MHz（n78，3.5 GHz TDD，106 PRB，30 kHz SCS，TDD 樣式 DDDDDDDSUU，UL 佔比約 20%）；天線數：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 量法：SMU／ACU／GBU 三個指標；作者指出 nvidia-smi 只給粗略活動指標。佔用以 CUDA Green Context 的 SM 保留數設定（8 SM 一階，8–48）。
  - DGX Spark（48 SM）、單 DU、LDPC 10 次迭代、最壞組態：解碼約 700 µs（1 ms 期限下留 30–70% 餘裕）；最壞 SMU 約 35%，多數操作點（MCS ≤ 20、PRB ≤ 200）低於 20%；ACU 最壞約 12%；GBU 10–60%（Fig. 1）。
  - MCS 15、162 PRB：不設保留時 LDPC 在 48 SM 上爆發約 550 µs（SMU 約 100%、GBU 約 65%、ACU 約 40%），之後閒置約 450 µs；保留 16 SM 時 SMU 約 33%、約 820 µs（附錄 A.2）。
  - 巨觀（六站 trace）：最忙站尖峰時仍約 85% SM 可用；摘要總結 40–85% GPU 容量未用。
  - TRACTOR 4 UE、600 s 的 RAN 平均 SM 保留（Table 4）：Scen.1 NoCtrl 14.2／Weaver 14.4／YinYangRAN（模擬 MPS、全知）34.1；Scen.2 8.4／8.5／22.5；HARQ deadline-met 99.8%。
  - 查表建立用 800 µs 的保守解碼預算（P99）。
  - GPU 記憶體用量（RAN）：檔上未寫（只寫 Green Context stream 共 320 MB）。
- AI 部分是什麼：
  - **訓練**（基礎模型，非 RAN 用模型）。(a) 合成：64 個相依 GEMM 的鏈（M=20480，N=K=1024），與真 RAN 同卡；(b) L40S 上訓練 12 層設定的 OPT-13B（B⋆=4，序列長 512）；(c) 八站 OPT-125M–6.7B，資料集 SST-2，B⋆=32；(d) 模擬 OPT-13B–70B。
  - 訓練與 RAN 佔用同時出現：有，但**真 RAN＋同卡**只有合成 GEMM 那段；真的 FM 訓練對上的是重播的 SM 保留序列。
  - 推論：未做（列為未來）。
- 共用機制：CUDA Green Context（硬體 SM 隔離，逐 slot 重綁，<10 µs）。RAN 的 HBM 分區固定保證、訓練端彈性（附錄 E）。基線用 MPS；YinYangRAN 基線的 MPS 是「模擬」而非真的啟用。
- 作者描述實驗設定與其限制的逐字原句：
  - "we use the OpenAirInterface5G-based SionnaRK [8] to profile GPU-accelerated LDPC decoding on an NVIDIA DGX Spark (48 SMs)."（§3.1）
  - "we replay a large-scale production traffic trace from six urban and suburban cell sites [52] using a modified version of the OpenAirInterface (OAI) phy-test tool [34]."（§3.2）
  - "even the worst-case RAN configuration completes LDPC decoding in ∼700µs, leaving 30–70% of the headroom available given a typical 1-ms deadline [61]"（§3.1，Fig. 1a）
  - "SM utilization reaches only ∼35%, for a single DU, and remains below 20% across most operating points (MCS ≤ 20, PRB ≤ 200), leaving over 80% of the available SMs on the GPU idle."（§3.1，Fig. 1b）
  - "even at the busiest site during peak demand, roughly 85% of SM capacity remains available (Fig. 3b)."（§3.2）
  - "Our analysis finds that 40–85% of GPU capacity is unused"（Abstract）
  - "Unless otherwise stated, we use the OAI [49] 5G stack with GPU-accelerated LDPC decoding [8] on a 48-SM DGX Spark, using band n78 (3.5 GHz TDD, 40 MHz), for the experiments conducted in this section."（§7.1 Testbed）
  - "The gNB runs 5G NR standalone (SA) on band n78 (3.5 GHz TDD) with 106 PRBs at 30 kHz subcarrier spacing (numerology 1), corresponding to a 40 MHz carrier."（附錄 D.1.1）
  - "We emulate MPS for the RAN workload rather than enforcing MPS directly, since MPS reconfiguration requires CPU fallback and disrupts RAN operation on our testbed."（§7.1 Baselines）
  - "evaluate interactive traffic over the air (OTA) using a USRP B210 and two 5G phones."（§7.1.1）
  - "We replay two four-UE TRACTOR 5G scenarios (production O-RAN traffic) [19] in OAI RFSIM for 600 s, while varying the channel conditions accordingly"（§7.1.1）
  - "Each UE runs a steady 800 kbps flow plus a 20 s burst at 3.6 Mbps, so the aggregate peak load (∼13.2 Mbps across three UEs) saturates the uplink."（附錄 D.1.3）
  - "we run the live end-to-end RAN workload, including actual UE transmissions through the OAI stack, while co-locating a synthetic training workload on the same GPU."（§7.1.2）
  - "we use a datacenter grade GPU, an NVIDIA L40S, and replay the earlier RAN SM-reservation traces (rescaled to the L40S SM count) to train a OPT-13B [83] configured with 12 layers"（§7.1.2）
  - "We replay the SM-reservation traces from §7.1.1, rescaled to the L40S SM count, to reproduce millisecond-scale RAN compute dynamics."（§7.2 Testbed）
  - "Each site replays a TRACTOR-derived SM-reservation trace drawn independently at random from the trace pool"（附錄 D.5）
  - "In our evaluation, these baselines use MPS for GPU sharing, while WEAVER uses CUDA Green Contexts."（§7.2 Baselines）
  - "Without an SM reservation (Fig. 12a), LDPC decoding bursts across all 48 SMs for ∼550 µs (SMU ∼100 %, GBU ∼65 %, ACU ∼40 %), after which the GPU sits idle for the remaining ∼450 µs."（附錄 A.2）
  - "Because RAN PHY processing is GPU-bound, the host CPU carries mostly lightweight control-plane signaling and has substantial idle capacity."（附錄 E）
  - 限制："While we demonstrate WEAVER with LDPC decoding – the dominant compute bottleneck for RAN processing – offloaded to the GPU, the key techniques remain applicable when the entire L1 stack is offloaded (that is supported by NVIDIA Aerial [39]); we will explore this once the corresponding hardware is available to us."（附錄 F）
  - 限制："The simulator does not model site failures or stragglers beyond their effect on the available SM reservation."（§7.2.3）
  - 附錄 F 另列三點限制（收斂只驗到短程、單一營運商假設、依賴 NVIDIA Green Context API）；此處未逐字引。
- 該篇用到的公開 trace／資料集：
  - TRACTOR 5G dataset [19]（Groen 等，IEEE ICC 2024）：4-UE 情境的應用流量與每 UE 上行 RSSI／SINR；檔上未附連結。
  - [52] Pérez, Fiandrino, Widmer，"Characterizing and modeling mobile networks user traffic at millisecond level"，ACM WiNTECH 2023：六站商用流量；檔上未附連結。
  - D-ITG [7]（流量產生器）；SST-2 [66]（訓練資料）。
  - 作者自己錄的 SM 保留序列：檔上未寫是否公開。
- 屬 A–F 哪一類：
  - §7.1＝A（真 OAI 堆疊＋RFSIM／USRP，LDPC 與訓練負載同卡）。
  - §3＝B（只跑 LDPC 核心，ulsim／phy-test，trace 驅動）。
  - §7.1.2 後半、§7.2＝C（錄 SM 保留序列，到沒有 RAN 的 L40S 上重播，且依 SM 數縮放）。
  - §7.2.3＝C＋E（模擬器吃重播序列）。
- 能證明什麼／不能證明什麼：
  - 能：(1)「先在有 RAN 的機器錄下 GPU 保留序列，再到另一張沒有 RAN 的卡上重播並縮放」是已出現在論文中的評估方法（C 類的直接先例），且對象正是**訓練**；(2) OAI＋RFSIM＋TRACTOR 不需射頻即可產生 slot 級 RAN 佔用；(3) LDPC-only 的 GPU 佔用量級（單 DU、40 MHz）有數字可引。
  - 不能：(1) 重播段看不到訓練對 RAN 的反向干擾（卡上沒有 RAN）；(2) 佔用只代表 LDPC 解碼、單 cell、40 MHz，不代表全 PHY 或多 cell；(3) AI 側是基礎模型訓練，不是 RAN 用模型的推論／再訓練；(4) 共用機制是 Green Context，不是 MPS；其 MPS 基線還是模擬的；(5) 未出現 CU、near-RT RIC 的資源佔用（附錄 E 只說主機 CPU 多為輕量控制面訊令）。
- 與本機舊筆記不符之處（對照 `RAN_04_2026_Weaver.md`）：
  - 大致相符。補充三點：(a) 附錄 D.4 寫跨站排程分析是把 6 分鐘 trace 餵進 "our training simulator"（OPT-13B、8 站），而 §7.2.2 正文敘述讀起來像實測，兩處說法不一致，舊筆記記為實測；(b) 附錄 D.4 說基線共用 "oracle-MPS substrate"；(c) 舊筆記寫 PRB 範圍「0–273」與檔相符，但實際評估的 gNB 只有 106 PRB。
- 核對：✓全（正文、附錄 A–F、演算法 1、參考文獻；圖內曲線數值讀不到）。

---

### Beaver（arXiv 2610.02522）

- 題名／作者（照檔）：Beaver: Elastic GPU Sharing between ML and Latency-Critical vRAN Workloads／Yuncheng Yao, Zhenzhou Qi, Junyao Zheng, Chung-Hsuan Tung, Danyang Zhuo, Tingjun Chen；Duke University（Computer Science、Electrical & Computer Engineering）。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記。逐字："arXiv:2610.02522v1 [cs.DC] 1 Oct 2026"。
- 硬體（Table 2）：
  - srv1：EPYC 9355＋H200（132 SM，141 GB HBM3e，4.8 TB/s）——主要實驗。
  - srv2：Xeon Gold 6348＋A100（108 SM，40 GB HBM2，1.6 TB/s）。
  - DGX Spark：GB10（48 SM，128 GB LPDDR5X，273 GB/s）。
  - GH200：Grace Hopper（132 SM，96 GB HBM3，4.0 TB/s）。
  - 主機 RAM、編排：檔上未寫。O-RU、UE、L2：檔上未出現於實驗設定（Fig. 1 是目標情境示意）。
- RAN 部分是什麼：NVIDIA Aerial CUDA-accelerated RAN release 25-3 的 L1。上行 PUSCH 八階段 CUDA graph（通道估計、通道濾波、雜訊估計、等化係數、軟解映射、解速率匹配、LDPC 解碼、CRC）**全在 GPU**；下行 PDSCH 另測。沒有 L2／CU／RIC。
- RAN 的負載怎麼產生：
  - **重播 Aerial test vector**：每個 vector 是一個 0.5 ms slot 的頻域接收樣本＋無線組態＋參考輸出；benchmark 重播該 slot 並複製到多個 cell。
  - 上行族：4 接收天線、4 層、1 個使用者、100 MHz、273 RB、30 kHz、14 個符號全給 PUSCH；28 個組態（MCS 0–27）。tv-21（Aerial 編號 8251，MCS-20，compute-heavy）、tv-28（8214，MCS-27，memory-heavy）。
  - 下行：TVnr_3942（100 MHz、273 PRB、4T4R、4 層、MCS-27），複製到 52 cell。
  - cell 數：隨實驗 6–40（特徵量測到 40；評估用 13／14／16／20／23；跨 GPU 為 7／7／16）。
  - 時變負載：重播兩個公開 trace 各 30 秒——Madrid（單一基地台流量強度映射成 vRAN 需求，複製到 16 cell）、TRACTOR（4 個裝置的時變 MCS，假設 PRB 全用，每條複製到 4 cell，共 16 cell）。「流量強度如何映射成 test vector」的規則：檔上未寫。
  - 異質組態：隨機抽 cell 數、每 cell 的 test vector、SM 配置，共 4,000 組（§6.3）。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 量法：每 slot GPU 執行時間取自 Nsight Systems 裝置端 trace；SM 用量為 Nsight Compute 的 SM-throughput 百分比。佔用以 Green Context 的 SM 切分 s:(M−s) 設定（H200 上 8 SM 一階，17 種）。
  - H200、不切分（132 SM）、同質 tv-28 cell：compute 使用率快速上升後在 15 cell 以上停在約 60%；HBM 頻寬到 40 cell 仍 <10%；p99.9 上行延遲在 32 cell 碰到 1.5 ms（Fig. 3a）。
  - H200、20 cell（tv-28）：最小安全配置 72 SM，留 60 SM 給共置者；無 tensor core 使用（Fig. 3b–c）。
  - Table 4（上行獨跑、20 cell、72 SM 分區）：每 cell 計算時間 48.3–113.5 µs；SM 46–68%；HBM 流量 8.0–17.2 MB／cell；持續 HBM 121–217 GB/s；尖峰 336–779 GB/s。tv-21：113.5 µs、68%、14.7 MB、130 GB/s、489 GB/s。tv-28：79.3 µs、64%、17.2 MB、217 GB/s、660 GB/s。
  - 各實驗的切分（vRAN:共置者）：14×tv-21 → 104:28；14×tv-28 → 72:60；16×tv-28 → 72:60；23×tv-28 → 104:28；13×tv-28＋vLLM → 56:76；A100 7 cell → 36/108；GB10 7 cell → 24/48；GH200 16 cell → 64/132；下行 52 cell → 72:60。
  - 期限：上行 1.5 ms（numerology 1 的 3 個 slot）；下行 375 µs。每實驗 50,000 slot。
  - vRAN 的 GPU 記憶體佔用量（GB）：檔上未寫。
- AI 部分是什麼：
  - 全部是**推論或合成壓力器**，沒有訓練；不是 RAN 用的 AI 模型（唯一例外是重現 YinYangRAN 時用它的 RNN forecaster，HBM 需求 0.6 GB/s）。
  - 三類：(1) FMA Burn、HBM Flooder；(2) CUTLASS GEMM（FP8／BF16，K=8192／28672）、FlashAttention-3、Triton fused MoE、FlashInfer；(3) vLLM 跑 Llama-3.3-70B、Mistral-Small-24B（跨 GPU 用 Llama-3-8B-Instruct）。
- 共用機制：CUDA Green Context 成對預建、slot 邊界重綁（1.79 µs）＋PTX 改寫的 HBM 頻寬協作守衛。對照量到 MPS 重設 564 ms、MIG 1.06 s。另以 MPS active-thread 切分重現 YinYangRAN（Table 3）。
- 作者描述實驗設定與其限制的逐字原句：
  - "We build Beaver on NVIDIA Aerial CUDA-accelerated RAN [23] (release 25-3); our implementation adds 8.4K lines of code across Beaver's three modules."（§5）
  - "We consider a set of homogeneous memory-heavy cells, each with 273 PRBs, four MIMO layers, and MCS-27 (test vector tv-28), running the NVIDIA Aerial [23] L1 processing on an H200 GPU featuring 132 SMs and 141 GB of HBM3e memory"（§3.1）
  - "we find that a 20-cell load uses about 60% of peak streaming multiprocessor (SM) compute throughput and less than 10% of peak high bandwidth memory (HBM) bandwidth."（§1）
  - "the p99.9 uplink latency reaches the 1.5 ms deadline at 32 cells even though neither resource is saturated: compute utilization rises quickly but plateaus near 60% beyond 15 cells, while HBM bandwidth utilization remains below 10% even at 40 cells."（§3.1，Fig. 3a）
  - "72 SMs is the smallest allocation that satisfies the p99.9 uplink deadline for 20 cells, leaving 60 SMs for a co-tenant."（§3.1，Fig. 3b）
  - "Both configurations use a 100 MHz channel with 273 physical resource blocks (PRBs) and four antennas, but differ in the MCS."（§5）
  - "For the vRAN workload, we measure per-slot GPU execution time from device-side traces collected with NVIDIA Nsight Systems [22]."（§5）
  - "The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."（附錄 A）
  - "Because our benchmark replays only the full uplink slot, each test vector contains 14 symbols."（附錄 A）
  - "By this measure, vector 21 is the suite's most compute-intensive vector at 113.5 μs per cell."（附錄 A）
  - "in our profiling, moves 17.2 MB through HBM per cell, sustains 217 GB/s across the slot, and reaches 660 GB/s in its busiest kernel."（附錄 A）
  - "All rows are measured uplink-solo at 20 cells on the same 72-SM partition."（Table 4 註）
  - "The Madrid dataset records millisecond-granularity traffic from a commercial base station [6]. We select the single base station trace and map its traffic intensity to vRAN demand, and replicate the resulting workload across 16 cells."（§6.2）
  - "The O-RAN TRACTOR dataset records the time-varying MCS observed by four user devices [9]. Assuming full PRB utilization, we replicate each device's MCS trace across four cells,"＋"yielding a 16-cell workload in which temporal variation is driven by the measured MCS changes."（§6.2；文字檔中這兩段被圖文字隔開）
  - "Across both 30-second trace replays, Beaver incurs no deadline misses, whereas GC only misses the deadline for 37%–51% of the slots."（§6.2）
  - "Finally, the full-stack serving workloads use vLLM [12] to decode tokens with Llama-3.3-70B [14] and Mistral-Small-24B."（§5）
  - "The evaluation replicates this vector across 52 cells and assigns 72 of the H200's 132 SMs to the downlink and the remaining 60 SMs to the co-tenant."（附錄 B）
  - "We reproduce its MPS-based active-thread partitioning and vary only the co-tenant workload."（§6.1，對 YinYangRAN）
  - "MPS [21] caps active thread capacity, while CUDA GC (green context) assigns disjoint SMs within one process [16]; both leave HBM shared and cannot resize on the slot clock."（§2）
  - 未來／限制："Future directions include coordinating multiple ML co-tenants, extending resource management across multi-GPU deployments, and exploring hardware support for finer-grained HBM bandwidth control."（§8）
  - 檔上沒有獨立的 Limitations 節。
- 該篇用到的公開 trace／資料集：
  - Madrid dataset [6]（Fernández Pérez, Fiandrino, Widmer，ACM WiNTECH'23）：商用基地台毫秒級流量；檔上未附連結。與 Weaver 的 [52] 是同一篇。
  - O-RAN TRACTOR [9]（Groen 等，IEEE ICC'24）：4 個裝置的時變 MCS；檔上未附連結。
  - Aerial test vector（隨 Aerial 提供；文件連結 https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/）。
  - 作者稱將開源程式與 benchmark（"We will open-source"），檔上未給連結。
- 屬 A–F 哪一類：B。理由：只跑 Aerial L1 的 GPU 管線，輸入是重播的單 slot test vector，時變形狀由公開 trace 映射而來；無 RU／UE／L2。（附帶 F：每個實驗在固定 SM 切分下量測；動態段才逐 slot 改切分。）
- 能證明什麼／不能證明什麼：
  - 能：(1)「不接射頻、不跑 L2，只重播 PHY test vector 並複製成多 cell，再用公開流量 trace 驅動負載形狀」是已有論文採用的 RAN 佔用放入法；(2) 提供全 PHY（Aerial）在 H200 上的佔用數字（每 cell µs、SM%、HBM GB/s），並含 A100（Ampere）上 7 cell 的切分；(3) MPS 只隔離運算、不隔離記憶體頻寬，重推論負載會讓 vRAN 超時（Table 3）——對「用 MPS 切固定份額給 RAN」是直接的反面證據。
  - 不能：(1) 不含 MAC 排程、fronthaul、UE 行為；test vector 不是多 slot 流量；(2) trace→需求的映射規則未公開，無法照抄；(3) AI 側沒有訓練；(4) 「0 miss」是 50,000 slot 或 30 秒內的觀察；(5) A40 未出現。
- 與本機舊筆記不符之處（對照 `RAN_03_2026_Beaver.md`）：未見實質不符。補充：Fig. 2 圖說內寫的是 16 cell 的時變負載；Table 1 把 YinYangRAN 記為「4 cells」、RAN-LLM「1 cell」、CAORA「3 BS traces」（Beaver 作者的歸納，非原論文自述；YinYangRAN 檔上的「4 cells」只出現在 Fig. 6 的 trace 圖說）。
- 核對：✓全（正文＋附錄 A–D＋參考文獻；Table 1／Table 4 在閱讀順序文字檔中欄位分散，Table 4 的 tv-21／tv-28 兩列以附錄 A 正文數字交叉確認，其餘列只記範圍）。

---

### Eunoia（arXiv 2610.15404）

- 題名／作者（照檔）：Eunoia: Toward Application-Transparent, Scalable GPU Sharing in AI-RAN／Zongshen Wu, Marko Milenković, Jiarong Xing, Rahman Doost-Mohammady；Rice University, Houston, TX, US。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記。逐字："arXiv:2610.15404v1 [eess.SP] 11 Oct 2026"。自稱 "early prototype"。
- 硬體：
  - 訓練資料蒐集與多 cell 評估：兩台 NVIDIA GH200 伺服器互連，跑 NVIDIA TestMAC 與 RU emulator（ARC-OTA 1.7 的一部分）。
  - OTA：一台 GH200 跑 ARC-OTA 1.7；Foxconn 4×4 MIMO O-RU（100 MHz、O-RAN 7.2a split）；Amarisoft SimBox UE 模擬器。
  - SM 總數：檔上未明寫；由靜態切分 108+24 與 52+80 可知合計 132。CPU、RAM、編排：檔上未寫。
- RAN 部分是什麼：NVIDIA Aerial（ARC-OTA 1.7）。O-DU-Low（完整 5G PHY）在 GPU，多個 cell 在同一行程；O-DU-High 與 O-CU 在 CPU（Fig. 1）。RAN Monitor 以 dApp 形式掛在 O-DU，預測器（4 個 MLP 集成）以 C 在 CPU 上推論。
- RAN 的負載怎麼產生（兩個設定）：
  1. OTA 單 cell：4 個 UE 經 Amarisoft UE 模擬器連上，跑起伏的雙向流量；100 MHz、4×4 MIMO。流量產生方式／trace 名稱：檔上未寫。
  2. 多 cell：TestMAC＋RU emulator 建出最多 27 個並行 cell 的動態情境（220 秒測試案例），最多 138 個 DL UE、61 個 UL UE；每 cell 的頻寬／天線：檔上未寫。作者稱之為 "emulated, but fully realistic, workloads"；是否來自真實 trace：檔上未寫。
  - Table 2 的延遲開銷測試：8／16／24／27 cell，DL 5266±887 至 11483±4910 Mbps、UL 266±59 至 594±244 Mbps。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 量法：Nsight（離線）以 slot 級粒度量每 slot SM 用量，作為訓練標籤；預測目標是下一 slot SM 用量的第 99.8 百分位；用 libsmctrl 的 TPC mask 設定（2 SM 粒度）。
  - 檔上**沒有**以正文數字寫出 27 cell 實際用了多少 SM（只在 Fig. 3 畫出，軸到 100 SM）。可引的數字只有靜態 MPS 基線：RAN 優先＝108 SM 給 RAN／24 SM 給 TimelyLLM；AI 優先＝52／80，後者明顯傷害 UL goodput 與延遲。
  - 期限：UL P99 延遲 3 ms。GPU 記憶體、每 slot 時間：檔上未寫。
- AI 部分是什麼：**推論**。TimelyLLM（給機器人控制的低延遲 LLM 服務）；OTA 用 70B 參數 Llama，多 cell 用 Llama-3.1-8B (AWQ-INT4)。不是 RAN 用的 AI 模型（屬 AI-on-RAN）；無訓練。AI-for-RAN 列為未來工作。
- 共用機制：libsmctrl 的 TPC mask（逐 slot、每 TPC＝2 SM 的硬體切分，RAN 與 AI 各一個 mask）；基線是 MPS 靜態 SM 切分。
- 作者描述實驗設定與其限制的逐字原句：
  - "Aerial is capable of running the complete 5G physical layer, the O-DU-Low, for tens of 5G cells on a single Hopper or Blackwell GPU"（§1）
  - "We conduct experiments with an end-to-end 5G network set up in our lab where the NVIDIA Aerial RAN stack is running on a GH200 server with a Foxconn O-RU and an Amarisoft UE emulator."（§2.2）
  - "In the unmanaged case, the RAN simply stalls at 120 seconds while using Eunoia, the RAN stably runs with the AI workload."（§2.2，Fig. 2）
  - "The training labels are per-slot SM usage measured with Nsight"＋"Systems on emulated, but fully realistic, workloads."（§3.2；文字檔中被圖文字隔開）
  - "The SM Allocator converts the SM prediction into TPC mask indexes, and then applies these indexes accessibility through libsmctrl [2]."（§3.3）
  - "We first train Eunoia with the training dataset collected using NVIDIA TestMAC and RU emulator, which are parts of NVIDIA ARC-OTA 1.7 platform [10]. The TestMAC and RU emulator run on two NVIDIA GH200 servers connected together, which support emulating dynamic scenarios with multiple cells as well as scaled-up UE numbers and traffic load."（§4）
  - "The OTA network setup uses a Foxconn 4×4 MIMO O-RU with 100 MHz channel bandwidth"＋"and O-RAN 7.2a split interface, connected with a NVIDIA GH200 server. The server also runs ARC-OTA 1.7 as the RAN. We use Amarisoft SimBox UE emulator as the OTA UEs."（§4；文字檔中被圖文字隔開）
  - "The UEs run fluctuated bidirectional traffic flows, and the TimelyLLM uses a 70B parameter Llama model."（§4.2）
  - "We use TestMAC and RU emulator to build scaled-up multi-cell unseen scenarios for the testing, supporting up to 27 concurrent cells, considering the limitation on building OTA networks with such number of cells."（§4.2）
  - "There are up to 138 UEs with DL traffic and up to 61 UEs with UL traffic in this fluctuated scenario. The TimelyLLM runs the Llama-3.1-8B (AWQ-INT4) model."（§4.2）
  - "The RAN prioritized partition assigns 108 SMs to the RAN and 24 SMs to TimelyLLM. Meanwhile, the AI prioritized partition assigns 52 SMs to the RAN and 80 SMs to TimelyLLM."（§4.2）
  - 限制："However, it remains an early prototype."（§5）
  - 未來："In AI-for-RAN, AI models directly drive RAN decisions in real time, either within the PHY pipeline or through disaggregated interfaces such as the real-time RIC; the framework must therefore allocate resources to these models at the same priority as RAN processing, ensuring RAN stability and performance."（§5）
  - 對 Weaver 的評語："However, it uses Green Context as GPU sharing mechanism, only considers RAN LDPC decoding (look-aside RAN acceleration) on the GPU and does not generalize to many concurrent cells."（§1）
- 該篇用到的公開 trace／資料集：檔上未寫任何公開 trace；負載由 TestMAC／RU emulator 與 UE 模擬器產生。訓練資料集是否公開：檔上未寫。
- 屬 A–F 哪一類：A。OTA 段是真 Aerial 堆疊＋真 O-RU；多 cell 段仍是真 Aerial PHY 在 GPU，但 L2 與射頻由 TestMAC／RU emulator 代替（A 的「模擬射頻」變體，佔第二台 GH200）。基線屬 F（MPS 靜態 SM 切分）。
- 能證明什麼／不能證明什麼：
  - 能：(1) 在五篇中唯一同時有「真全 PHY＋真 O-RU」與「同卡 LLM 推論」的實測；(2) 多 cell 規模以 TestMAC＋RU emulator 代替 OTA 是作者明言因無法架那麼多 OTA cell 而採用；(3) 把 MPS 固定份額留給 RAN 被當成基線，且給了兩組具體份額（108/24、52/80，共 132 SM）。
  - 不能：(1) 沒有寫出 RAN 佔用的數值（SM 數、使用率、記憶體）可供我們校準佔位量；(2) 沒有公開 trace；(3) AI 側只有推論、非 RAN 用模型、無訓練；(4) 四頁短文，評估只有各一個測試案例。
- 與本機舊筆記不符之處（對照 `RAN_02_2026_Eunoia.md`）：未見不符。
- 核對：✓全（正文＋參考文獻；Fig. 2–4 曲線數值讀不到）。

---

### YinYangRAN（Zenodo 作者版，10.5281/zenodo.10686544）

- 題名／作者（照檔）：YinYangRAN: Resource Multiplexing in GPU-Accelerated Virtualized RANs／Leonardo Lo Schiavo∗†, Jose A. Ayala-Romero‡, Andres Garcia-Saavedra‡, Marco Fiore†, Xavier Costa-Perez§‡；∗Universidad Carlos III de Madrid、†IMDEA Networks Institute、‡NEC Laboratories Europe GmbH、§i2CAT Foundation and ICREA。
- 年份與發表狀態：**檔上無年份、無刊登註記、無版權列、無 DOI**（文字檔第 1–5 行只有題名與作者單位）。IEEE INFOCOM 2024、頁 721–730 的資訊是出自 Weaver [60]、Beaver [15]、Eunoia [19] 的參考文獻，不是本檔自己印的。
- 硬體：O-Cloud 伺服器＝HP 伺服器，Intel Xeon Gold 6240R @ 2.4 GHz、16 核，NVIDIA A100（§III-A 寫 40 GB）一張。SMO 另一台伺服器（Fig. 8）。RAM、編排：檔上未寫。Fig. 13 另把 GPU 可用 SM 數限制為 20／30／40／50 做容量實驗。
- RAN 部分是什麼：
  - 自建 O-RAN 系統：O-RAN AAL 以 Intel DPDK BBDev 實作，兩個 LPU——(i) GPU DU processor（Fig. 8 標 "Custom NVIDIA GPU driver"＋"Commercial LDPC library"）、(ii) CPU 池上的 Intel FlexRAN 作為 MPS 重設期間的後備。
  - **在 GPU 上的是 FEC／LDPC 解碼**（§I 貢獻："characterize ... high-end GPUs for computationally intensive LDPC decoding"；Fig. 4 縱軸 "DU FEC latency"；Fig. 8 標 "(FEC) Acceleration Layer"）。其餘 PHY、MAC：檔上未寫在哪跑；RU 為模擬。
  - 所謂 "a commercial solution for GPU-accelerated 5G processing" 的產品名稱：檔上未寫（未說是 Aerial）。
- RAN 的負載怎麼產生：
  - RU 與 UE 皆模擬：依側錄到的真實負載樣態，把使用者資料照 5G 規格編碼、調變並加雜訊，形成 soft bits 送解碼。
  - 樣態來源：作者用 Falcon [22] 與 5GSniffer [23] 在「a few 4G and 5G RAN cells」側錄的 24 小時負載（5 分鐘粒度；Fig. 6 圖說為某大營運商在一個歐洲大城市 4 個 cell 的合計負載）。trace 是否公開：檔上未寫。
  - cell／DU：1 個 100 MHz DU（"a 5G 100-MHz DU"）；Fig. 8 畫了 3 個 DU／3 個 RU 圖示，但評估用幾個：檔上未寫。天線數：檔上未寫。numerology：檔上未寫（背景節只說 µ={0,1,2}）。
  - 特徵量測（§III-B）：單一 100 MHz TB，掃 MCS×SNR×SM 配置（15%／50%／100%）。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 以 MPS 把 SM 百分比分給 DU，餘數給 ML（a_t ∈ 離散集合）。
  - A100、100 MHz DU、1 ms 目標：滿足目標所需的最小 SM 比例隨 context 從 1% 到 80%（Fig. 4）。
  - A100 獨佔時，處理延遲分布遠低於 1 ms（Fig. 2 藍線）；與 ML 以一般軟體並行共用時只有約 50% 機率達標（§I）。
  - 重設開銷（200 次隨機重設，A100）：MIG 6.9 s、MPS 0.266 s；重設期間 GPU 不能跑任何工作，DU 退回 CPU 軟體處理。評估中保守設 r = 0.5 s、δ = 1 s、ϵ = 0.1。
  - Fig. 10 的 DU SM 配置時間序列約落在 10–40%（只有圖軸刻度，正文未寫數字）。
  - GPU 記憶體用量、每 slot 時間：檔上未寫。
- AI 部分是什麼：**推論**；模型是 TES-RNN（行動流量預測器，[21]）——屬「RAN 用的 AI 模型」。指標為每秒推論數。無訓練同卡（可靠度估計器 ζ̂ 是離線訓練，不在共用實驗中）。
- 共用機制：MPS（動態調整 SM 百分比，SMO 層每 1 秒或更長決策一次，經 O2 介面下達）；基線為無 SM 隔離的一般軟體並行。MIG 只做重設開銷比較。
- 作者描述實驗設定與其限制的逐字原句：
  - "Fig. 2 (solid blue curve) shows the results of tests we run on a NVIDIA A100 GPU serving a 5G 100-MHz DU workload recorded from operational RANs: the GPU can keep the processing latency distribution well below 1 ms, a conventional target in 5G [8]."（§I）
  - "We perform extensive measurements with high-end processors and industry-grade PHY pipelines, and characterize for the first time the performance of high-end GPUs for computationally intensive LDPC decoding."（§I）
  - "We experimentally characterize this trade-off by analyzing a commercial solution for GPU-accelerated 5G processing on a NVIDIA A100 GPU with 40 GB of RAM."（§III-A）
  - "we deploy the TES-RNN model [21], which is a state-of-the-art predictor in mobile traffic forecasting that blends statistical modeling and deep neural networks to predict traffic loads."（§III-A）
  - "the minimum fraction of GPU SMs required to fulfil the target ranges all the way from 1% to 80% depending on the DU context."（§III-A，Fig. 4）
  - "Fig. 6 depicts 24-hour snapshots of the real-world load dynamics recorded at five-minute granularity in a few 4G and 5G RAN cells with Falcon [22] and 5GSniffer [23]."（§III-C）
  - "A 24-hour cell load snapshot of the aggregated load of 4 cells from a large operator in a major European city."（Fig. 6 圖說）
  - "re-configuring a MIG partition in the target GPU takes 6.9 seconds, against the 0.266 seconds of re-allocating SM resources using MPS."（§III-D，Fig. 7）
  - "During such re-configuration intervals, we let the higher-priority DU fall back to software processing, e.g., using available CPU cores in the O-Cloud"（§III-D）
  - 限制（作者承認）："We recall that MPS does not provide memory or cache isolation, which could potentially cause resource contention and lower raw performance than MIG."（§III-D）
  - "We use MPS (introduced in §II-B) to allocate GPU resources (SMs) to each of the services."（§IV）
  - "The O-Cloud server is an HP server with an Intel Xeon Gold 6240R CPU at 2.4GHz with 16 cores and an NVIDIA A100 GPU."（§VI System）
  - "We implemented two LPUs to execute (i) the GPU DU processor, and (ii) instances of Intel FlexRAN [30] on a CPU pool for fallback DU operation, which is triggered by an LPU broker on top of the LPUs."（§VI）
  - "RUs and UEs are simulated following real-world wireless load patterns like those presented in §III-C. To this end, we encode and modulate the corresponding user data according to the 5G specification and add noise to match the observed patterns."（§VI）
  - "We also let the same ML model we introduced in §III to concurrently use the spare GPU resources of the O-Cloud."（§VI）
  - "offline considering diverse traffic loads and SNR patterns obtained from real-world traces introduced in §III-C."（§VI，估計器訓練）
  - "we conservatively set r = 0.5 s, and present mean performance values with standard errors as error bars."（§VI）
  - 檔上沒有獨立的 Limitations 節。
- 該篇用到的公開 trace／資料集：無公開資料集名稱。trace 是作者以 Falcon（LTE 控制通道監聽器，[22]）與 5GSniffer（[23]）自行側錄；連結：檔上未寫。
- 屬 A–F 哪一類：B。理由：GPU 上只跑 LDPC／FEC 解碼核心，RU／UE 為模擬，TB 依側錄 trace 的負載與 SNR 樣態合成。共用層面同時是「以 MPS 百分比留給 RAN」的動態版（F 的動態變體）。
- 能證明什麼／不能證明什麼：
  - 能：(1) 與我們條件最接近的先例——單機、單卡、MPS、秒級決策、同卡的 AI 是 **RAN 用模型的推論**；(2)「RAN 佔用＝GPU 上的 LDPC 解碼，輸入為依真實 trace 樣態合成的 TB，RU／UE 模擬」有已刊登論文可引；(3) MPS 重設 0.266 s／MIG 6.9 s、所需 SM 1%–80% 的數字（A100、100 MHz）；(4) 作者自己承認 MPS 不隔離記憶體與快取。
  - 不能：(1) 不是全 PHY、不含 CU／RIC 佔用；(2) cell 數、天線、numerology、GPU 記憶體皆未寫，無法據以定量設定佔位量；(3) 無訓練；(4) AI 是輕量 RNN（Beaver Table 3 量得 HBM 0.6 GB/s），其結論不涵蓋重記憶體頻寬的共置負載；(5) trace 未公開。
- 與本機舊筆記不符之處（對照 `RAN_21_2024_YinYangRAN.md`，舊筆記讀的是博士論文第 5 章）：
  - 本次讀到作者版全文，舊筆記標 ◐ 的部分可升級。
  - 舊筆記寫樣態來自「馬德里等地商用 cell」；本檔只寫 "a major European city"，未寫城市名。
  - 舊筆記的作者單位取自他處；本檔第 4–5 行已印出四個單位。
  - 舊筆記寫「頁 721–730、INFOCOM 2024」；本檔自身未印，仍須以他文參考文獻或 IEEE Xplore 為據。
  - 本檔明示 GPU 側是 FEC／LDPC 解碼並有 FlexRAN CPU 後備（§VI、Fig. 8），舊筆記以「DU 工作」概稱。
- 核對：✓全（正文＋參考文獻；Fig. 4／5／9–13 曲線數值讀不到；§IV–V 公式因抽字錯位只能讀到結構）。

---

### Concordia（ACM SIGCOMM 2021；取自 https://cs538.github.io/readings/foukas21.pdf）

- 題名／作者（照檔）：Concordia: Teaching the 5G vRAN to Share Compute／Xenofon Foukas、Bozidar Radunovic；Microsoft, Cambridge, United Kingdom。
- 年份與發表狀態：已刊登。逐字："In ACM SIGCOMM 2021 Conference (SIGCOMM ’21), August 23–27, 2021, Virtual Event, USA. ACM, New York, NY, USA, 17 pages. https://doi.org/10.1145/3452296.3472894"。頁 580–596。附錄註明："Appendices are supporting material that has not been peer-reviewed."
- 硬體：48 核伺服器（Intel Xeon Platinum 8168 @ 2.7 GHz），vRAN 放第一個 NUMA 節點；Ubuntu 18.04、low-latency kernel、關超執行緒、關省電／調頻、huge pages。**無 GPU**。§7 延伸另用 Intel Xeon W-2295 @ 3 GHz＋FPGA（Terasic DE5-Net）卸載 LDPC。RAM：檔上未寫。編排：共置負載以 Docker 容器跑；Kubernetes：檔上未寫。
- RAN 部分是什麼：Intel FlexRAN v20.02 的 5G 訊號處理鏈（PHY，上行／下行 DAG 共 40 多種任務），**全在 CPU**。vRAN 池工作執行緒 SCHED_FIFO priority 94；另以 isolcpus 專用 1 核給計時／Concordia 排程器、3 核給 MAC 層任務、1 核給 OS 管理。CU、RIC：未跑（只在 §7 討論可延伸到 MAC 與 near-RT RIC 應用）。RU／UE 是否存在：檔上未寫有實體 RU 或 UE；輸入是「5G radio samples」組成的 trace。
- RAN 的負載怎麼產生：
  - 自製流量產生器組合實際 5G 無線樣本（不同使用者數、MCS、TB 大小、資料率、MIMO 層數），每個 cell 一條獨特的上行 benchmark trace；下行同法。
  - 起伏樣態取自 §2.2 的 LTE trace：以 Falcon sniffer 在英國劍橋中央車站附近三個相鄰 LTE cell、尖峰時段（約 12pm）側錄的 1 小時上行流量；量放大 10 倍以上以符合 5G。
  - 兩組 cell 組態（Table 1）：100 MHz × 2 cell（TDD），平均 DL 750 Mbps／UL 80 Mbps，TTI 期限 1.5 ms；20 MHz × 7 cell（FDD），平均 DL 270 Mbps／UL 120 Mbps，期限 2 ms。尖峰（Table 2）：100 MHz 每 cell DL 1.5 Gbps／UL 160 Mbps，需 12 核；20 MHz 每 cell DL 380 Mbps／UL 160 Mbps，需 8 核。
  - 負載由 5% 掃到 100%（Fig. 8）。離線訓練用 500K 筆合成負載樣本（每 TTI 0–16 個傳送 UE 等）。
  - 天線數：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 尖峰所需最少核心與其平均使用率（Fig. 4a，FlexRAN v20.02 同一伺服器）：UL only 3 cell＝4 核、42%；TDD 1 cell＝5 核、38%；TDD 2 cell＝12 核、33%。
  - 評估預設給 vRAN 池 8 核；100 MHz 混合負載下 8 核只到 99.99%，加到 9 核回到 99.999%（Fig. 12）。
  - Concordia 可回收：低負載時 >70% 的 vRAN 池 CPU；最高平均負載時 20 MHz 為 0%、100 MHz 為 38%（Fig. 8a）。
  - 任務佔比（附錄表 5，未經同儕審查）：解碼 >60% 上行時間；編碼 >40% 下行時間。
  - FPGA 延伸（Table 3，100 MHz TDD、每 cell 1.6 Gbps DL／150 Mbps UL、LDPC 上 FPGA）：1／2／3 cell 最少 1／3／4 核，平均使用率 58.2%／46.6%／58.7%。
  - 量測工具：perf（快取）、BCC runqlat（排程延遲）；15 分鐘實驗，另 8 小時混合負載驗證。
- AI 部分是什麼：共置負載有五種——Redis（8 容器）、Nginx（5 容器）、TPCC／MySQL（1 容器）、**MLPerf 訓練 ResNet-50 v1.5／ImageNet 1K（1 容器，在 CPU 核心上）**、Mix（隨機 10–70 秒開關）。訓練與 RAN 佔用同時出現：有（CPU 上）；不是 RAN 用的 AI 模型；無 GPU。MLPerf 結果圖因篇幅省略，只寫 100 MHz 低負載時達理想效能的 78%。（註：[86] 的書目題名是 "Mlperf inference benchmark"，但正文寫的是 train。）
- 共用機制：CPU 核心層的使用者空間期限排程（每 20 µs 決定 vRAN 需幾核，其餘核心讓給 OS）；vRAN 執行緒即時優先權可隨時搶占 best-effort 負載。無 MIG／MPS。
- 作者描述實驗設定與其限制的逐字原句：
  - "We implement Concordia on top of Intel FlexRAN v20.02 [48, 62], a state-of-the-art 4G and 5G reference implementation that is used in most of today's commercial vRAN deployments"（§1）
  - "a 10s snippet of an 1 hour uplink traffic trace captured during rush hour (around 12pm) from three neighboring LTE cells in the area around the central train station of Cambridge UK, using the Falcon sniffer [33]."（§2.2，Fig. 3）
  - "As shown in Fig 4a, the average utilization of the required cores for any of the scenarios under study is at most 42%."（§2.2）
  - "we set the threads of the vRAN pool to a real-time scheduling policy (SCHED_FIFO, priority 94)"（§5）
  - "We use the Linux isolcpus boot kernel parameter to dedicate 1 CPU core for the thread that maintains the time of the vRAN and periodically runs the Concordia scheduler and 3 CPU cores for the tasks of the MAC layer."（§5）
  - "During the offline tree construction phase we obtain 500K training samples from synthetic workloads"（§5）
  - 限制："As real-world 5G deployments are still at an early stage, we do not have access to realistic traffic patterns from real 5G cells and therefore we rely on emulated traces."（§6）
  - "The traces are based on actual 5G radio samples, encoding a varying number of 5G users, modulation and coding schemes, transport block sizes, data rates, MIMO antenna layers etc. We implement a traffic generator that combines these samples to create uplink traffic benchmark traces that are unique to each cell."（§6）
  - "The traces are based on the traffic fluctuation patterns of the LTE traces presented in Section 2.2, but with a volume of traffic that is scaled up to match that expected from 5G deployments (i.e., > ×10 increase in the aggregate traffic of each cell)."（§6）
  - 限制："While we acknowledge that the traffic patterns from real 5G cells might not fully match those of the traces used in this work"（§6）
  - "we deploy our vRAN on the first NUMA node of a 48-core server (Intel Xeon Platinum 8168 @ 2.7GHz) running Ubuntu Linux 18.04, with hyper-threading disabled and configured for high performance as advised for FlexRAN [49]."（§6）
  - "We deploy 1 container running MLPerf [86] to train ResNet50v1.5 [45, 46] for image classification using the ImageNet 1K dataset"（§6）
  - "Unless stated otherwise, we allocate 8 CPU cores for the vRAN pool and run 15 minutes experiments, following the Intel recommendation for quick performance validation [49]."（§6）
  - "Concordia can reclaim more than 70% of the CPU cores for low cell traffic loads both for 20MHz and 100MHz cell configurations. The percentage drops to 0% and 38% correspondingly for cells operating at the max allowed average load."（§6.1，Fig. 8a）
  - 範圍："The focus of this paper has been on vRAN deployments that fully rely on CPUs for signal processing."（§7）
  - "vRAN pool CPU requirements for 100MHz TDD cell configuration (1.6Gbps DL, 150Mbps UL per cell) and FPGA LDPC acceleration"（Table 3 標題）
  - 延伸設想："as well as to applications running as part of a (near) real-time RAN intelligent controller for the optimization of the RAN radio resources"（§7）
- 該篇用到的公開 trace／資料集：
  - 自錄 LTE trace（Falcon sniffer [33]，劍橋三個 cell，1 小時）：是否公開，檔上未寫。
  - ImageNet 1K（http://www.image-net.org/）；MLPerf [86]；TPCC benchmark [80]（https://github.com/Percona-Lab/tpcc-mysql）；Redis benchmark [87]。
  - FlexRAN [49]（https://github.com/intel/FlexRAN）。
- 屬 A–F 哪一類：A 的 CPU 版（真 vRAN PHY 軟體堆疊與其他負載同機同核心池，輸入為 emulated trace）；就 GPU 共用而言屬 G（不涉及 GPU）。其「業界慣例」的對照面是 F（專用核心隔離 RAN）。
- 能證明什麼／不能證明什麼：
  - 能：(1) RAN 的 CPU 佔用量級：FlexRAN PHY 在 48 核 Xeon 上，2×100 MHz 需 12 核、7×20 MHz 需 8 核，平均使用率僅 33–42%——可作為「為 O-DU 保留若干 CPU 核心」的數量依據；(2) 專用核心（isolcpus／CPU pinning）是業界慣例，文中引 OpenNESS／FlexRAN 建議；(3) 在同機上與 **ML 訓練**（MLPerf ResNet-50）共置的先例；(4)「沒有真 5G 流量，用 LTE 側錄樣態放大成 emulated trace」是 SIGCOMM 論文接受的作法，且作者明白承認其侷限。
  - 不能：(1) 與 GPU、MPS、MIG 無關；(2) 沒有 CU／RIC 的佔用數字；(3) 訓練跑在 CPU，不是 GPU 訓練；(4) trace 與 FlexRAN 皆非公開可得的同一份；(5) 2021 年 FlexRAN v20.02 的核心數不能直接套到其他 PHY 軟體。
- 與本機舊筆記不符之處（對照 `RAN_24_2021_Concordia.md`，舊筆記標 ◐ 抽讀）：
  - 本次全文讀完，可升級為 ✓全。
  - 舊筆記寫「LDPC acceleration 一節章節編號未確認」：是 §7 CONCORDIA EXTENSIONS，用的是 FPGA（Terasic DE5-Net）而非 GPU；GPU 只在該節首句與 FPGA 並列為可用加速器。
  - 舊筆記未記的數字：Fig. 4a 三組（4 核 42%／5 核 38%／12 核 33%）、Table 3、Table 1／2、isolcpus 的 1＋3＋1 核配置、8 核不足時加到 9 核。
  - 舊筆記未記：附錄未經同儕審查的聲明；[86] 書目為 MLPerf inference 而正文稱 train。
- 核對：✓全（正文＋附錄 A.1／A.2＋參考文獻；圖內曲線數值讀不到）。

---

### 跨篇觀察（僅就本次五篇讀到的範圍）

1. 五篇中沒有任何一篇用 A40；Ampere 架構只有 A100（YinYangRAN 全篇、Beaver 的跨 GPU 小節）。
2. 「RAN 用 AI 模型的推論」與 RAN 佔用同卡：只有 YinYangRAN（TES-RNN）。「訓練」與 RAN 佔用同時出現：Weaver（GPU，但真訓練段對上的是重播序列）與 Concordia（CPU 上的 MLPerf）。本次讀到的範圍內未見「RAN 用模型的推論＋再訓練＋RAN 佔用」三者同卡的實驗。
3. RAN 佔用以 MPS 表達的只有 YinYangRAN（動態 SM%）與 Eunoia 的靜態基線；Weaver、Beaver 都以 MPS 不夠快或不隔離記憶體頻寬為由改用 Green Context，Eunoia 改用 libsmctrl。
4. 公開 trace 在兩篇重複出現：TRACTOR（Weaver、Beaver）與 Pérez 等 WiNTECH'23 的 Madrid 毫秒級流量（Weaver [52]、Beaver [6]）。YinYangRAN 與 Concordia 都用 Falcon 自行側錄、未見公開。
5. CU 與 near-RT RIC 的資源佔用：五篇皆未量測；Concordia 只在 §7 提到可延伸，Weaver 附錄 E 只說主機 CPU 多為輕量控制面訊令。

### 未完整讀的清單

無。五篇皆全文讀完；僅圖內曲線數值與部分錯位表格（Beaver Table 1／Table 4 中段列、YinYangRAN 公式）無法逐格還原，已在各篇「核對」欄註明。


---

# 附錄 B（原始紀錄 rec_R2.md）

## H2 組讀者 R2 研讀紀錄（6 篇）

- 讀取方式：6 篇皆以 Read 逐段讀完 `h2/txt/` 下文字檔全部行數（2501.09007：619 行；2512.06493：3364 行；2507.23177：1727 行；basaran：735 行；2507.09124：1961 行；2503.07420：681 行）。
- 圖內曲線（各篇的 GPU 使用率曲線、配置曲線）在文字檔中讀不到，只能引用內文敘述的數字；凡屬此類都在各節註明。
- 引文比對：`rec_R2.quotes.json` 共 81 句，`verify.py` 結果 PASS 81/81。
- 類別代號依 `_讀者指示.md`（A 真 RAN 堆疊同機同卡／B 只跑基頻核心／C 錄後重播／D 合成佔用／E 模擬器參數／F 靜態切分／G 不屬 A–F）。

---

### Kundu-AI-RAN（arXiv 2501.09007）

- 題名／作者（照檔）：AI-RAN: Transforming RAN with AI-driven Computing Infrastructure／Lopamudra Kundu, Xingqin Lin, Rajesh Gadiyar, Jean-Francois Lacasse, Shuvo Chowdhury（NVIDIA）
- 年份與發表狀態（照檔上所印）：每頁頁首印 "This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible."。檔上無 arXiv 戳記行、無刊登處；參考文獻 [15] 的存取日為 January 16, 2025。
- 硬體：NVIDIA MGX Grace-Hopper GH200 伺服器，2 張 GPU（型號檔上未寫）；CPU 核數、RAM 檔上未寫。編排：架構章節（Sec. IV、Fig. 3）寫 Kubernetes 作雲端作業系統，但概念驗證（Sec. V）是否實際用 Kubernetes，檔上未寫。
- RAN 部分是什麼：概念驗證中是「5G network enabled by NVIDIA Aerial」，在同一台伺服器上處理 gNB 的訊號。哪些層在 GPU、L2 以上用什麼軟體、有無 CU／核心網同機，Sec. V 都未寫（Sec. IV 只在參考架構層次說 DU／CU／CN 可在 AI-RAN 伺服器上）。屬真跑的 RAN 軟體，但細節極少。
- RAN 的負載怎麼產生：敘述為「a mobile user」透過 5G 網路與聊天機器人／數位人互動；1 個 gNB、4T4R、100 MHz、30 kHz SCS。RU 型號、UE 型號、UE 數、流量大小、是否用流量產生器，檔上未寫。Fig. 5 的「5G RAN workload」GPU 使用率曲線是在什麼流量下錄的，檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 設定值：GPU 1 以 MIG 切成兩個實例，RAN 實例「up to 40%」、AI 實例 60%；GPU 2 整張空出。MIG profile 名稱檔上未寫。
  - 量測敘述：RAN-only 時「would peak at 40% GPU usage」（條件：上述 4T4R／100 MHz／單 gNB；量測工具、取樣週期、流量未寫；Fig. 5 曲線文字檔讀不到）。
  - 另有一句引用第三方產品的數字（Sec. II，Aarna AMCOP）：只跑 RAN 平均 30%–40%，加 AI 後近 100%。這是產品敘述，檔上沒有硬體、cell 數、頻寬等條件，也沒有來源文獻編號。
- AI 部分是什麼：LLM 推論（聊天機器人；數位人另含語音轉碼、影像渲染、串流）。模型名稱、大小檔上未寫。這是「AI-on-RAN／AI-and-RAN」型的外部 AI 應用，不是 RAN 自己用的 AI 模型。概念驗證中沒有訓練；LLM 是事先「trained on customer or telco specific data」。Sec. III 一般性地說線上訓練與推論需在邊緣即時進行，但無對應實驗。
- 共用機制：MIG（硬切分、記憶體／故障隔離）。Sec. V 開頭說多租戶可「in time or in space」，概念驗證做的是空間（比例）切分。標題句雖寫「dynamic allocation of resources between RAN and AI workloads」，內文給的只有固定 40/60 切分，沒有動態調整的過程或數據。
- 作者描述實驗設定與其限制的逐字原句：
  1. "we present a proof-of-concept that concurrently processes RAN and AI workloads utilizing NVIDIA Grace-Hopper GH200 servers."（Abstract）
  2. "This multi-tenancy can be either in time or in space: dividing the resources based on time of the day, or based on percentage of compute."（Sec. V）
  3. "through a 5G network enabled by NVIDIA Aerial, a mobile user interacts with a chatbot or digital human both served by an LLM running on the same server that processes 5G RAN workload."（Sec. V，Fig. 4）
  4. "The RAN workload involves processing signals associated with a 5G node B (gNB) equipped with 4 transmit antennas and 4 receive antennas (4T4R). The 5G signal has a 100 MHz carrier bandwidth with a 30 kHz subcarrier spacing."（Sec. V）
  5. "In Figure 4, the MGX GH200 server is equipped with 2 GPUs. MIG technique is used to segmentize the first GPU into two instances: the first GPU instance utilizes up to 40% of the total GPU 1’s resources to execute the 5G RAN workload, while the second GPU instance executes AI workloads on the remaining 60% of the total GPU 1’s resources."（Sec. V）
  6. "This approach maximizes GPU utilization and minimizes idle states, as opposed to a RAN-only workload that would peak at 40% GPU usage, leaving 60% underutilized."（Sec. V，Fig. 5）
  7. "Figure 5: GPU utilization traces for 1) AI workload, 2) 5G RAN workload, and 3) combined AI and 5G RAN workloads."（Fig. 5 圖說）
  8. "The LLM, trained on customer or telco specific data, runs without affecting the RAN workload."（Sec. V；檔上沒有支撐這句的 RAN 效能數據）
  9. "AMCOP monitors the resource utilization of RAN and dynamically allocates unused GPU cycles to AI applications, improving underlying hardware utilization from an average 30%-40% (running only RAN workload) to nearly 100% (running AI and RAN workloads in parallel)."（Sec. II，第三方產品敘述）
  10. "Offline training of large AI models may happen in the cloud, while online training and inference need to occur in real-time at the edge nodes with integrated computing capabilities."（Sec. III，需求敘述，非實驗）
  11. 限制／未來工作："Testbeds, benchmarks, and real-world trials: To advance AI-RAN from concept to practice, comprehensive testbeds and benchmarking methodologies are essential."（Sec. VI）。作者沒有另列概念驗證的限制。
- 該篇用到的公開 trace／資料集：無。Fig. 5 的使用率曲線未釋出。
- 屬 A–F 哪一類：A＋F。真的 Aerial RAN 與 LLM 在同一張 GPU 上（A），以 MIG 固定 40/60 切分（F）。
- 能證明什麼／不能證明什麼：
  - 能：廠商自己的概念驗證以「MIG 固定份額留給 RAN、其餘給 AI」為做法；單 cell 4T4R 100 MHz 的 RAN 被放進 40% 的實例，且敘述 RAN-only 峰值為 40%。可作為「以固定比例保留代表 RAN 佔用」的一個出處（F 類）。
  - 不能：40% 的量測方法與流量條件未寫，不能當作可重現的 RAN 佔用數字；沒有 GPU 記憶體數字；沒有 RAN 效能（時序、BLER、吞吐）數據佐證「不受影響」；沒有訓練與 RAN 共存；MIG 在我們的 A40 上不可用。
- 與本機舊筆記不符之處：舊筆記 RAN_20 標題寫「2025 arXiv／IEEE Communications Magazine」，期刊資訊是從別篇參考文獻轉引；本檔上只印 submitted to the IEEE，照檔應寫 submitted。其餘（MIG 40/60、GH200、4T4R／100 MHz）一致。
- 核對：✓全（Fig. 5 曲線讀不到，只有內文數字）

---

### Villa-GPU-dApps（arXiv 2512.06493）

- 題名／作者（照檔）：Programmable GPU-Accelerated dApps for Real-Time Edge Inference and ISAC on NVIDIA Aerial Testbed／Davide Villa, Mauro Belgiovine, Nicholas Hedberg, Michele Polese, Chris Dick, Tommaso Melodia（NVIDIA Corporation；Institute for Intelligent Networked Systems, Northeastern University）
- 年份與發表狀態（照檔上所印）：頁首 "This work has been submitted to IEEE for possible publication."；arXiv 戳記行為 "arXiv:2512.06493v3 [cs.NI] 10 Nov 2026"。
- 硬體：
  - 主平台：單台 NVIDIA GH200 Grace Hopper，72 核 Grace CPU、1 張 H100、2 張 BlueField-3 DPU、2 張 ConnectX-7；VIAVI Qulsar QG-2 時鐘；Spectrum-2 SN3750-SX 前傳交換器。RAM 檔上未寫。
  - 第二平台：NVIDIA DGX Spark（GB10，20 核 Arm：10 顆 Cortex-X925＋10 顆 Cortex-A725；整合式 Blackwell GPU；128 GB 統一記憶體；ConnectX-7）。
  - 編排：元件以容器執行（dApp container）；Kubernetes 檔上未提。
- RAN 部分是什麼：NVIDIA Aerial Testbed（ATB）完整 gNB。L1（DU-Low）＝Aerial cuPHY，在 GPU 上；L2 以上（DU-High、CU）＝OAI，在 CPU 上，經 FAPI 相接；核心網＝OAI CN。GH200 上「整個 gNB 堆疊＋dApp 框架＋OAI CN」同機；DGX Spark 上 CN 移到另一台主機。真跑的基頻，不是模擬。
- RAN 的負載怎麼產生（分實驗設定）：
  - 設定 1（框架延遲、推論引擎與共卡模式，Sec. 4.2／4.4／4.5）：真射頻 OTA。4T4R WNC CBRS RU（3.625 GHz、100 MHz）、1 支 Pixel 8、1 個 cell；UE 以 100 Mbps 目標速率送上行 UDP；TDD DDDDDDSUUU（每秒 600 個上行 slot）。每組設定跑 60 s、丟前 2 s。
  - 設定 2（頻寬／天線擴展，Sec. 4.3）：1 個 cell，40 MHz／100 MHz × 2 Rx／4 Rx 四種。此小節的 RU／UE 是否同設定 1，檔上未另寫。
  - 設定 3（多 cell 擴展，Sec. 4.3）：最多 10 個 cell（各 100 MHz、4 Rx）接到一個 E3 Agent，**不是真射頻**：用 RU emulator 加 Aerial 的滿載 cell 測試向量。
  - 設定 4（多 dApp，Sec. 4.3）：1、2、4、10 個 dApp 訂閱同一 E3 Agent（I/Q）。
  - 設定 5（cuSense 資料蒐集與即時推論，Sec. 6）：GH200、4T4R Foxconn CBRS RU、1 支 Samsung Galaxy S22，iperf 上行 UDP 目標 100 Mbps；每輪約 2–3 分鐘，共 18 輪（9 目標、9 背景），約 119 萬筆 CSI。
  - 另有離線工具（Sec. 3.5）：E3 Agent Standalone，不需 Aerial／OAI／射頻，以「synthetic」或「replay」模式餵 dApp 遙測資料（可來自 Data Lake 擷取、dApp 擷取、Sionna 等模擬器）。這是重播**實體層資料**給 dApp，不是重播 RAN 的資源佔用，此模式下 GPU 上沒有 L1 在跑。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - GPU 份額（設定值）：MIG 模式下 L1 用 4g.48gb 實例、dApp 用 3g.48gb 實例（H100）。MPS 模式下 L1 本來就用 MPS server 跑自己的管線，dApp 加入同一 server，全卡並行，未寫百分比上限。時間切片模式下各自 CUDA context 輪替。
  - CPU：L1、L2、作業系統各在不同組隔離核心；E3 Agent、ADL 匯出執行緒、copy helper 另佔專用核心（可設定）。各組核數檔上未寫。
  - **L1 的 GPU 使用率、GPU 記憶體用量：檔上未寫**（全文沒有 L1 佔用 GPU 多少 % 或多少 GB 的數字）。
  - 間接可見的 L1 佔用訊號（都連條件）：
    - 時間切片下 dApp 推論從 36 µs（MPS）變 502 µs（p50），一個上行突發的三個 slot 分別 703／502／323 µs，作者解釋為 dApp 要等 L1 的 context（GH200、1 cell、100 MHz 4T4R、1 UE 100 Mbps 上行）。
    - MIG 讓步驟 1（GPU→主機複製）多 15 µs，作者歸因於 L1 實例只有 8 個 copy engine 中的 4 個。
    - 10 個 cell（RU emulator）時閉迴路 p50 為 399 µs，78% 是兩次複製。
  - 框架本身：每 slot 約 84 µs；含推論的閉迴路 p50 122.5 µs（PRB Power、原生 TensorRT、GH200、MPS、3 個 copy helper）。
- AI 部分是什麼：只有推論，都是 RAN 用的 AI／訊號處理 dApp。
  - PRB Power：基準 dApp，輸入一個上行 slot 的 I/Q（[4,14,273,12,2]，FP16），算每 PRB 平均功率；以 5 種後端（NumPy／Torch／LibTorch／ONNX Runtime／TensorRT）×4 種引擎實作。
  - cuSense：上行 DMRS 通道估計→去背景→ResNet 風格 1D CNN→2D 位置機率圖；即時推論 241 µs（GH200、MIG、原生選項）。
  - 訓練：cuSense 模型為離線訓練（Adam、batch 256、100 epochs），訓練在哪台機器、是否與 L1 同時，檔上未寫。**沒有訓練與 RAN 佔用同時出現的實驗**。
  - 兩個 dApp 共跑：cuSense（原生）＋PRB Power（Triton C API）在 GH200 以 MPS 共卡，cuSense p50 由 275 升到 316 µs，PRB Power 不受影響。
- 共用機制：MIG、MPS、時間切片三種都實測（GH200）；DGX Spark 只有 MPS 與時間切片；外加 CPU core pinning／隔離核心。CUDA green contexts 列為未來工作。
- 作者描述實驗設定與其限制的逐字原句：
  1. "The entire framework runs on the same physical host, requiring partitioning of host resources, such as CPU core pinning and GPU sharing mechanisms like NVIDIA MPS or MIG, or plain time-slicing, to avoid degradation of RAN performance, which remains the highest priority."（Sec. 3.1）
  2. "The baseline setup consists of: (i) a single NVIDIA GH200 Grace Hopper (GH) server for the RAN workloads, featuring a 72-core Grace CPU, an NVIDIA H100 Tensor Core GPU, two BlueField-3 Data Processing Units (DPUs), and two ConnectX-7 Network Interface Cards (NICs);"（Sec. 4.1）
  3. "The complete gNB stack, comprising NVIDIA Aerial L1, OAI L2 and above, the dApp framework, and OAI CN, runs within the GH200 node."（Sec. 4.1）
  4. "(i) MIG, where the GPU is partitioned into a 4g.48gb instance dedicated to L1 and a 3g.48gb instance dedicated to the dApps, isolating their memory and compute resources; (ii) MPS, where the dApps join the MPS server that L1 already uses for its own pipelines, so that their kernels run concurrently with L1 on the full GPU; and (iii) time-slicing, where the dApps keep their own CUDA context and the GPU alternates between contexts."（Sec. 4.1）
  5. "DGX Spark does not support MIG, so the dApps share the GPU through MPS, with the dApp CUDA context created before L1 starts, or through time-slicing."（Sec. 4.1）
  6. "On both platforms, L1, L2, and the operating system run on separate sets of isolated cores, and the E3 Agent, the ADL export threads, and the copy helper threads (Section 3.2) run on further dedicated cores, which are configurable."（Sec. 4.1）
  7. "All benchmarking experiments use a single connected UE generating 100 Mbps of UL User Datagram Protocol (UDP) target traffic."（Sec. 4.1）
  8. "The TDD pattern is DDDDDDSUUU, giving three UL slots per half-frame (slots 7, 8, 9 and 17, 18, 19), i.e., 600 UL slots and indications per second, arriving in bursts of three consecutive slots 0.5 ms apart."（Sec. 4.1）
  9. "We connect up to 10 cells of 100 MHz with 4 Rx antennas to one E3 Agent, using an RU emulator with the Aerial test vectors of a fully loaded cell."（Sec. 4.3）
  10. "With 10 cells, the loop takes 399 µs at p50, 78% of which are the two copies."（Sec. 4.3，Fig. 8）
  11. "The 15 µs added by MIG is consistent with the L1 instance having only 4 of the 8 copy engines of the GPU"（Sec. 4.2）
  12. "All GPU combinations take about 500 µs at p50 and 720–860 µs at p99, and the native engine needs 502 µs instead of 36 µs with MPS."（Sec. 4.4，Fig. 9(c)）
  13. 限制："MPS gives the lowest latency but no guaranteed isolation, as the dApp joins the MPS server of L1, although L1 reported no errors during subscriptions in our runs."（Sec. 4.4）
  14. "Time-slicing is the default without MIG or MPS, but adds about 0.5 ms, which makes it less suitable for latency-sensitive dApps."（Sec. 4.4）
  15. "Other GPU sharing mechanisms, such as CUDA green contexts that partition the streaming multiprocessors among workloads, will be evaluated in future work."（Sec. 4.4）
  16. "we provide the E3 Agent Standalone tool, shown in Figure 6, which allows dApps to be developed and tested offline, without Aerial, OAI, or radio hardware."（Sec. 3.5）
  17. "In synthetic mode, it generates telemetry for one or more cells from a configuration file. In replay mode, it reads a self-describing telemetry trace, extensible to new data types, that currently carries PUSCH, SRS, and Front-haul (FH) I/Q data, together with per-UE metrics and TAI timestamps, for one or more cells, and paces the slots according to the recorded TAI timing."（Sec. 3.5）
  18. "(iv) start uplink UDP traffic through iperf with a target rate of 100 Mbps;"（Sec. 6.1）
  19. "The cuSense latency grows from 275 to 316 µs at p50, while PRB Power is unaffected."（Sec. 6.2）
  20. 限制："In the current prototype, we focus on single-user localization with a static background assumption and environment-specific calibration."（Sec. 5.1）
  21. 限制："The current UL-collaborative bistatic architecture with a transmitting UE offers a practical deployment model but also limits spatial diversity and relies on environment-specific calibration and the availability of collaborative devices."（Sec. 8）
- 該篇用到的公開 trace／資料集：作者自建並釋出 cuSense 資料集（上行 DMRS 通道估計＋每 slot 中繼資料＋相機位置標註），https://huggingface.co/datasets/nvidia/aerial-isac-pusch-hest ；框架程式 https://github.com/NVIDIA/aerial-sample-apps ；Aerial 本體 https://github.com/NVIDIA/aerial-cuda-accelerated-ran 。這是實體層資料集，不是 RAN 資源佔用序列。
- 屬 A–F 哪一類：A＋F 為主，多 cell 擴展屬 B。真 Aerial L1＋OAI 與 dApp 推論同機同卡、真射頻真 UE（A）；MIG 4g／3g 固定切分與 CPU 隔離核心（F）；10 cell 實驗用 RU emulator＋滿載測試向量驅動 L1（B）。E3 Agent Standalone 的重播模式不算 C（重播的是資料，不是佔用）。
- 能證明什麼／不能證明什麼：
  - 能：(1) 目前讀到最完整的「真 L1 與推論共卡」三模式比較，可引用「MPS 下推論延遲與 MIG 相差約 10% 以內、時間切片多約 0.5 ms」，且 L1 本身就跑在 MPS server 上——對我們「無 MIG、可用 MPS」的機器是直接依據。(2) 多 cell 負載以「RU emulator＋滿載測試向量」產生，是 B 類做法的出處。(3) 單 UE 100 Mbps 上行 UDP（iperf）是這組人的標準 RAN 負載。
  - 不能：沒有 L1 的 GPU 使用率或記憶體數字，無法用來設定「RAN 佔多少」；沒有訓練共存；硬體是 H100／GB10，不是 A40；MPS 模式未設百分比上限，也未報 L1 端的時序／解碼效能變化（只說 L1 未報錯、無 slot 遺失）。
- 與本機舊筆記不符之處：舊筆記 RAN_12 寫「單位依作者過往論文推定，本次未讀到單位欄」——本檔作者註腳有印單位（NVIDIA Corporation, Santa Clara；Northeastern University Institute for Intelligent Networked Systems）。舊筆記核對程度為◐，本次全文讀完；舊筆記未記「10 cell 用 RU emulator＋測試向量」這一點。總表把本篇記為「比較 MPS 與分時」，實際三種（MIG／MPS／時間切片）都測。
- 核對：✓全（Fig. 7–11、20 的長條數值在文字檔中散落，本紀錄只採用內文明寫的數字）

---

### InterfO-RAN（arXiv 2507.23177）

- 題名／作者（照檔）：InterfO-RAN: Real-Time In-band Cellular Uplink Interference Detection with GPU-Accelerated dApps／Neagin Neasamoni Santhi, Davide Villa, Michele Polese, Tommaso Melodia（Institute for the Wireless Internet of Things, Northeastern University）
- 年份與發表狀態（照檔上所印）："This paper has been accepted for publication on the Proc. of ACM MobiHoc 2025. This is the author’s accepted version of the article."；ACM Reference Format 印 MobiHoc ’25, October 27–30, 2025, Houston, TX, USA，10 pages，DOI 10.1145/3704413.3764454；arXiv 戳記 arXiv:2507.23177v2 [cs.NI] 24 Sep 2025。
- 硬體：X5G 測試床的 Gigabyte E251-U70 伺服器，每台 24 核 Intel Xeon Gold、96 GB RAM、1 張 NVIDIA A100、Mellanox ConnectX-6 Dx（經 Broadcom PCI switch）。所有 RAN 軟體跑在 Docker 容器；Kubernetes 檔上未提。實驗用兩個 cell site（各一個 gNB）。
- RAN 部分是什麼：真跑的 5G gNB。DU-Low＝NVIDIA Aerial SDK（cuBB／cuPHY），high-PHY 在 GPU（通道估計、LDPC 編解碼、等化等 CUDA kernel，PUSCH 管線以 CUDA graph 執行）；CU 與 DU-High＝OAI（CPU）；核心網來自開源專案（如 Open5GS）；另整合 OSC near-RT RIC。RU 為商用（含 Foxconn，n78）。
- RAN 的負載怎麼產生：
  - OTA（真射頻真 UE）：兩個 cell site，每次每 cell 一支 UE（COTS 手機），UE 以 iPerf 產生上行流量；依 CB 數把流量分成 High Traffic／No Traffic 兩級；LOS 與 NLOS；兩棟建物（EXP、ISEC）。iPerf 目標速率檔上未寫（Fig. 7b 縱軸為 Mbps，數值讀不到）。超過 700 萬個上行 slot 用於訓練與測試。
  - 合成資料（只用於模型訓練／測試，不是共卡實驗的負載）：NVIDIA Aerial 模擬器 nr_sim（擴充 5G MATLAB Toolbox），掃 SNR、SIR、MCS、通道型態等，模擬最多 5 個干擾 UE。
  - cell 數：共卡量測是單一 gNB 的 A100；載波頻寬檔上未明寫（I/Q 區塊以 273 PRB 上限配置；slot 500 µs、30 kHz SCS）；天線數檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 敘述值：cuBB 的 PHY 典型執行「at most 50% of the GPU resources」（Sec. 4；條件未細列，且指向 Sec. 6 的分析，但 Sec. 6.3 內文並未再出現 50% 這個數字）。
  - 引用值：high-PHY 佔 gNB 整體運算複雜度約 85%（引文獻 [14]，不是本篇量測）。
  - 量測值（Sec. 6.3，Fig. 12，A100，同一端到端情境，有／無 dApp 對照）：
    - 暖機階段 GPU 使用率 21.2%（有 dApp）對 3.3%（無 dApp）；功耗 82.73 W 對 61.79 W。
    - High Traffic 階段功耗 63.83 W→66.13 W，標準差 0.67→1.77。其他階段功耗相近。
    - 各階段（gNB Off／No UE／No Traffic／High Traffic）的 GPU 使用率曲線在 Fig. 12，文字檔讀不到數值；**No Traffic 與 High Traffic 下 L1 單獨的 GPU 使用率數字，內文未寫**。
  - GPU 記憶體用量：檔上未寫。
  - 推論時間：{[128,256]} 模型平均 621.6 µs、{[64,128]} 為 401.8 µs；獨立 ORT 測試 CPU 30.354 ms、CUDA 3.675 ms、TensorRT 0.524 ms（A100；24 核 Xeon Gold）。
- AI 部分是什麼：推論。CNN（由 VGG16 縮減的兩個卷積區塊）對 PUSCH 等化前 I/Q＋KPM 做干擾二元分類，是 RAN 自己用的 AI 模型。訓練為離線（TensorFlow、含遷移學習），訓練在哪台機器、是否與 L1 同卡，檔上未寫。**沒有訓練與 RAN 同時**；線上訓練列為未來工作。
- 共用機制：無 MIG／MPS 設定的敘述。dApp 嵌在 cuPHY 行程內，作為 PUSCH CUDA graph 之後的後處理，以 ONNX Runtime（TensorRT execution provider）執行；推論由 cuPHY driver 交給新開的獨立 CPU 執行緒，綁定專用隔離核心。為避開 ORT 首次執行的 GPU 暖機（CUDA 1.25 s、TensorRT 9.65 s），在基地台上線前先以假資料跑一次推論。
- 作者描述實驗設定與其限制的逐字原句：
  1. "Aerial already uses GPU to offload computationally intensive and time-sensitive high-PHY layer workloads, contributing approximately 85% of the overall computational complexity and processing demands in gNBs [14]."（Sec. 2）
  2. "NVIDIA Aerial uses a GPU for inline acceleration of resource-intensive tasks such as channel estimation, Low Density Parity-Check Code (LDPC) encoding/decoding, and channel equalization, among others."（Sec. 3.1）
  3. "As discussed in detail in the results analysis in Sec. 6, the typical execution of the PHY layer in cuBB utilizes at most 50% of the GPU resources, leaving substantial computational capacity available for additional tasks."（Sec. 4）
  4. "To prevent InterfO-RAN from interfering with the tightly time-coupled operations of the PUSCH or other channels, the cuPHY driver delegates the processing to a newly instantiated and independent CPU thread. This thread is assigned to a dedicated CPU core—isolated from other operations—to improve stability."（Sec. 4.1）
  5. "Each node features OAI for the upper layers of the protocol stack (CU and DU-High) and the NVIDIA Aerial SDK for the DU-Low."（Sec. 5.1）
  6. "Each Gigabyte server is equipped with a 24-core Intel Xeon Gold CPU, 96 GB of RAM, and a Broadcom Peripheral Component Interconnect (PCI) switch with two slots, hosting an NVIDIA A100 GPU and a Mellanox ConnectX-6 Dx Network Interface Cards (NICs)."（Sec. 5.1）
  7. "During each data collection session, the UE connects to its RU and generates UL traffic using iPerf."（Sec. 5.2）
  8. "Each experiment involves both cell sites and one UE per cell at a time, tested under Line-of-Sight (LOS) and NLOS channel conditions."（Sec. 5.2）
  9. "We also perform an extensive data collection campaign using the NVIDIA Aerial simulator nr_sim, which complements the cuBB framework by extending the 5G MATLAB Toolbox."（Sec. 5.3）
  10. "CPU-based inference takes approximately 30.354 ms for a 24-core Intel Xeon Gold CPU, while GPU-based inference using TensorRT and CUDA takes 0.524 ms and 3.675 ms using an NVIDIA A100, respectively."（Sec. 4.1，Tab. 1）
  11. "Fig. 12a and Fig. 12b compare A100 GPU utilization and power draw with and without InterfO-RAN in the same end-to-end scenario."（Sec. 6.3）
  12. "During the warm-up phase (see Sec. 4.1), GPU usage spikes to 21.2% (vs. 3.3% without InterfO-RAN), and the power rises to 82.73 W (vs. 61.79 W). In other phases, power remains similar, except in High Traffic conditions, where it increases from 63.83 W to 66.13 W and a higher standard deviation (1.77 vs. 0.67) when using InterfO-RAN."（Sec. 6.3）
  13. 作者承認的互擾跡象："We observe fluctuations during high-traffic scenarios, when InterfO-RAN performs more frequent inferences, likely due to the increased number of operations and contention for GPU resources."（Sec. 6.3）
  14. 未來工作："Finally, we aim to implement online training capabilities allowing the CNN to adapt continuously to specific RF environments and scenarios."（Sec. 8）
- 該篇用到的公開 trace／資料集：無公開釋出的敘述。資料為自行在 X5G 蒐集的上行 slot（HDF5，每 10 個上行 slot 存一筆）與 nr_sim 合成資料。
- 屬 A–F 哪一類：A。真 Aerial L1＋OAI 與推論同機同卡、同一行程，真射頻真 UE；沒有 MIG／MPS 切分（不屬 F），CPU 側有專用隔離核心。
- 能證明什麼／不能證明什麼：
  - 能：(1) 真實 L1 與「RAN 用 AI 推論」直接共卡而不加隔離是有人做過且發表於 MobiHoc 的做法；(2) 可引用「PHY 典型至多用 50% GPU」這一句與暖機 21.2%／3.3% 的量測；(3) 負載以每 cell 一支 UE 的 iPerf 上行、分 No／High 兩級；(4) 作者自己提到高流量時推論時間波動，歸因於 GPU 資源競爭。
  - 不能：50% 沒有對應的量測條件與數值表；No／High Traffic 下 L1 的使用率數字只在圖中；沒有 GPU 記憶體；沒有訓練共存；規模只有單 UE、單 cell 對單 GPU。
- 與本機舊筆記不符之處：舊筆記 RAN_13 在總表的做法類別欄記為「E F」（那是舊分類的代號，與本次 A–F 定義不同，不能直接對照）；舊筆記稱「結論最後幾行與參考文獻未讀完」，本次已讀完，結論末段有「online training」未來工作一句。其餘數字一致。
- 核對：✓全（Fig. 7、9–12 的曲線與長條只讀到內文數字）

---

### Basaran-NextGen-AI-on-RAN（作者版 PDF，tkn.tu-berlin.de）

- 題名／作者（照檔）：Next-Gen AI-on-RAN: AI-native, Interoperable, and GPU-Accelerated Testbed Towards 6G Open-RAN／Osman Tugay Basaran, Hammad Zafar, Martin Kasparick, Falko Dressler, Slawomir Stańczak（TU Berlin；Fraunhofer Heinrich-Hertz-Institut）
- 年份與發表狀態（照檔上所印）：**檔上無刊登註記**（沒有會議名稱、版權行、DOI、arXiv 編號）。「ICC 2025」來自指派說明與下載網址的檔名（basaran2025next-gen），不是檔上所印。檔內網址存取日為 2024 年 8 月。
- 硬體：8 個 ARC 節點，Gigabyte E251-U70 伺服器；NVIDIA A100；24 核 Intel Xeon Gold 6240R、96 GB RAM；Broadcom PEX 8747 PCI switch；Mellanox ConnectX-6 Dx（7.2 前傳）；Dell S5248F-ON 交換器；Foxconn RPQN7801 4T4R O-RU。每節點幾張 A100、訓練實驗用哪一個節點，檔上未寫。編排層檔上未寫（只說 DU-high 與 CU 在同一容器）。
- RAN 部分是什麼：真跑的 gNB。DU-low（High-PHY）＝NVIDIA Aerial SDK，在 GPU；DU-high 與 CU＝OAI，在 CPU，同一容器，經 5G FAPI 接 DU-low；OAI 核心網；O-RAN SC Near-RT RIC E-release＋自訂 E2 agent（E2SM-KPM、E2SM-RC）。註：摘要與貢獻寫「GPU accelerated L1 and L2」「real-time L1/L2 processing」，但內文說明 DU-high／CU 是 OAI 移植在 CPU 上、GPU 支援的是 PHY 層運算；L2 哪一部分在 GPU，檔上未寫。
- RAN 的負載怎麼產生：真射頻 OTA；COTS 5G UE 放在遙控移動機器人上。UE 數、流量如何產生（有無 iperf）、流量大小、cell 數、載波頻寬，檔上未寫。天線：RU 為 4T4R。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**。沒有 L1 的 GPU 使用率、記憶體、MIG／MPS 份額等任何數字。Sec. III-B 只列符號式的關係（GPU 使用率 U、記憶體限制 B×每序列佔用 ≤ M_GPU），沒有代入數值，也沒有對應量測。
- AI 部分是什麼：
  - 模型：流量預測 xApp 的 LSTM（輸入 Th、BLER、MCS、RP、SINR 序列，預測下一時刻下行速率）；對照 FNN、Random Forest。是 RAN 用的 AI 模型。
  - **訓練**：batch 64、最多 500 epochs、Adam、學習率 0.01；訓練資料 12 小時（24 段 × 30 分）、測試 2 小時。Table II 訓練時間（CPU＝Intel Xeon Gold／GPU＝A100）：300 epochs 4055 s／3125 s；400 epochs 5900 s／4241 s；500 epochs 6980 s／5286 s。CPU 對照組的規格寫為 10 核 2.7 GHz、64 GB RAM。
  - 推論：有列延遲公式與舉例數字（GPU 0.154 ms 對 CPU 1 ms 以上），推論週期與請求率未寫。
  - 訓練與 RAN 是否同時：摘要與貢獻 C2 聲稱 GPU 同時用於即時 L1/L2 處理與模型訓練；但 Sec. IV-B 的訓練時間實驗**沒有寫訓練期間 gNB 是否在運作、有無 UE 流量，也沒有任何 L1 端的效能量測**（時序、BLER、吞吐皆無）。
  - 讀者計算（非原文）：依 Table II，500 epochs 時 GPU 比 CPU 少 (6980−5286)/6980≈24.3% 的時間；6980/5286≈1.32。摘要所稱「32% reduced training time」與表內數字的對應方式，檔上未說明。
- 共用機制：檔上未寫（無 MIG、MPS、時間切片、CPU pinning 的任何敘述）。
- 作者描述實驗設定與其限制的逐字原句：
  1. "A novel aspect of this work is the co-location of training and inference workloads on the same NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 processing and AI model training for traffic prediction."（Abstract）
  2. "This work presents the first instance in the literature where GPU infrastructure is used concurrently for both real-time L1/L2 layer network processing and the execution of an AI-driven traffic prediction model."（Sec. I，C2）
  3. "GPU-centric RAN reduced the AI model training time by approximately 32%, enabling faster model updates"（Sec. I，F1；原句後接 "and retraining cycles in AI-native networks."，因文字檔雙欄交錯未納入比對）
  4. "CU/DU NVIDIA COTS Gigabyte E251-U70 Servers with A100 GPUs"（Fig. 2 圖內標示）
  5. "In our testbed, COTS UEs communicate with ARC gNBs, adhering to the fundamental O-RAN architecture divided into CU, DU, and RU. The Foxconn RUs are connected to the DU-low implemented using the NVIDIA Aerial SDK. Meanwhile, DU-high and CU, developed by the OAI are both containerized within a single container and communicate with DU-low via the 5G-FAPI interface."（Sec. II）
  6. "Furthermore, to deploy additional xApps effectively, memory and real-time processing constraints must be carefully managed;"（Sec. III-B）
  7. "For this comparison, we used an Intel CPU with 10 cores running at 2.7 GHz and 64 GB of RAM, alongside an NVIDIA A100 GPU."（Sec. IV-B）
  8. "For instance, the neural network used for data rate prediction required only 5286 seconds to train on the GPU, compared to 6980 seconds on the CPU."（Sec. IV-B，Table II）
  9. "Similarly, substantial reductions in training time were observed across various configurations."（Sec. IV-B）
  10. "By running a computationally efficient PHY layer alongside AI models directly on the GPU, the testbed minimizes overhead and streamlines processing."（Sec. V）
  - 作者沒有寫任何限制或威脅效度的段落。
- 該篇用到的公開 trace／資料集：無。訓練資料為 KPM xApp 自測試床蒐集的 KPI（12 h＋2 h），未見釋出。摘要自稱 open-source platform，但檔上沒有倉庫網址。
- 屬 A–F 哪一類：A（依作者聲稱）。真 Aerial DU-low＋OAI 與 xApp 模型訓練在同一台 GPU 伺服器；無切分機制敘述，故不標 F。但「同時」只有聲稱，沒有共存期間的量測。
- 能證明什麼／不能證明什麼：
  - 能：有論文明確把「RAN 用模型的**訓練**」與「即時 L1 處理」放在同一張 GPU 當作賣點，可引用作「訓練與基頻共卡這個情境有人提出」的出處；硬體組合（A100＋Aerial＋OAI＋OSC RIC）可作為測試床配置的旁證。
  - 不能：不能證明共存時 RAN 佔多少 GPU、訓練會被拖慢多少、L1 會不會受影響——這些都沒有量；Table II 比的是 CPU 對 GPU 的訓練時間，不是「有 RAN／無 RAN」的對照；共用機制未述；刊登處檔上未印。
- 與本機舊筆記不符之處：舊筆記 RAN_16 標題寫「2025 IEEE ICC」並給頁碼 5056–5061（註明取自別篇參考文獻）——本檔上沒有任何刊登註記，照檔應寫「檔上無刊登註記」。舊筆記稱「各有 NVIDIA A100」——檔上寫的是測試床配備 A100、圖上標「Servers with A100 GPUs」，每節點張數未寫。舊筆記未記 32% 與 Table II 數字對不上的問題。
- 核對：✓全（文字檔為雙欄交錯，Table II 與硬體段落另對照 `txt_layout/basaran.txt` 確認；Fig. 4–6 曲線讀不到）

---

### CAORA（arXiv 2507.09124）

- 題名／作者（照檔）：Proactive AI-and-RAN Workload Orchestration in O-RAN Architectures for 6G Networks／Syed Danial Ali Shah, Maryam Hafeez, Abdelaziz Salama, Syed Ali Raza Zaidi（University of Leeds；Adelaide University/University of South Australia）
- 年份與發表狀態（照檔上所印）：**檔上只見題名頁眉與頁碼，無 arXiv 戳記行、無刊登註記**（arXiv 編號來自檔名）。參考文獻最晚存取日為 Mar. 21, 2025。
- 硬體：無實機。模擬中的資源模型為 NVIDIA A100-SXM4-40GB、MIG 1g.5gb profile（每張 7 個實例）；Table III 的 Max Resources（R_max）列為 21 MIGs（幾張卡檔上未寫）。執行模擬的機器規格檔上未寫。
- RAN 部分是什麼：**沒有跑任何 RAN 軟體**。RAN 是 Python 模擬中的一個需求序列 d_RAN(t)；「monitoring xApp」「NRT-RIC」是 Python 模組。文中寫「leveraging the O-RAN 7.2x split」，但沒有任何基頻處理、層別或 GPU kernel 的實作敘述。
- RAN 的負載怎麼產生：trace 驅動。取巴塞隆納三個地點的基地台量測（Les Corts–Camp Nou：2019-01-12 至 01-24，含三場足球賽；Poble Sec：2018-02-05 至 03-05；El Born：2018-03-28 至 04-04）的 RNTI 數，min-max 正規化到 [0,1]，直接解讀成「佔最大可用資源的比例」。評估用另一天的資料。cell 數、頻寬、天線在這個模型中不存在。註：文中稱這些為「5G traffic traces」，資料時間為 2018–2019；資料本身的制式本檔未另說明。
- RAN 佔多少資源、怎麼量或怎麼設定：不是量測，是設定的對應關係——d_RAN(t)＝正規化 RNTI 數＝所需資源比例（式 12）。結果面：尖峰（足球賽）時 SAC 把約 80% 的 MIG 實例給 RAN；El Born 清晨離峰時 AI 用到 60%；Poble Sec 可把 60%–85% 的 MIG 給 AI。基線之一「RAN Priority」固定 70%／30%，「Balanced」固定 50%／50%。RNTI 數與 GPU 需求之間的換算依據，檔上未給（只說 RNTI 數是 RAN 資源需求的指標）。
- AI 部分是什麼：AI 負載沒有任何具體模型或作業，是合成的需求曲線——全波整流正弦（式 13），評估期間內兩個完整振盪，正規化到 [0,1]；作者說用來模仿 LLM 推論、批次處理或排程式再訓練。不是 RAN 用的 AI 模型。**沒有真的訓練或推論在跑**。（編排器自身的 SpikeAwareLSTM 與 SAC 有訓練，但那是方法本身，不是被編排的負載。）
- 共用機制：MIG 實例數量在 RAN 與 AI 兩群之間動態重分（模擬）。MIG 重新切分的延遲、是否需要清空實例，檔上未寫。
- 作者描述實驗設定與其限制的逐字原句：
  1. "Using real-world 5G traffic traces from Barcelona, our trace-driven simulations demonstrate that CAORA achieves near 99% fulfillment of RAN demands, supports dynamic AI workloads, and maximizes infrastructure utilization even under highly dynamic conditions."（Abstract）
  2. "The experimental evaluation of the proposed framework was conducted using Python, leveraging the O-RAN 7.2x split [1]. We simulated realistic O-RAN infrastructure dynamics, incorporating shared computing resources between RAN and AI workloads."（Sec. VII-A）
  3. "For the simulation environment, we adopt the MIG 1g.5gb profile of the NVIDIA A100-SXM4-40GB GPU, which supports up to seven MIG instances, each with one-eighth of the total GPU memory allocated [26]."（Sec. VII-A）
  4. "We trained our proposed model using the RNTI count, which serves as an indicator of demand for RAN resources."（Sec. VI）
  5. "The following open-source datasets [27], [28] were used for our analysis:"（Sec. VI）
  6. "RAN demand is derived from normalized RNTI counts, where temporal RNTI values are scaled linearly to the [0, 1] interval through min-max normalization. The scaled demand values [0, 1] are then interpreted as the proportion of maximum available resources required by the demand."（Sec. VII-A）
  7. AI 需求為合成："designed to emulate the behavior of modern AI workloads such as large language model inference, batch processing, or scheduled retraining tasks [29]."（Sec. VII-A）
  8. "Accordingly, we model AI demand using a full-wave rectified sinusoidal function:"（Sec. VII-A，式 13）
  9. "The chosen representation captures the periodic resource bursts commonly observed in GPU-driven AI tasks while maintaining simplicity and generality for simulation [29]."（Sec. VII-A）
  10. "As this work represents one of the first efforts to enable the coexistence of AI and RAN on a shared RAN infrastructure through dynamic orchestration, there is no directly comparable prior research."（Sec. VII-B）
  11. "RAN Priority Strategy: Reflects a priority-driven model, allocating 70% of the resources to RAN workloads and the remaining 30% to AI tasks."（Sec. VII-B）
  12. "During peak periods, the SAC agent prioritizes RAN workloads by allocating around 80% of MIG instances"（Sec. VII-C，Fig. 6）
  13. "The framework successfully meets 98.3% of RAN workload demands while also completing 82% of AI workloads."（Sec. VII-C，Fig. 9；圖內標籤為 81.5%）
  - 作者沒有列出模擬假設的限制；未來工作只談聯邦學習與語意通訊。
- 該篇用到的公開 trace／資料集：巴塞隆納基地台量測資料集，文獻 [27] https://github.com/vperifan/Federated-Time-Series-Forecasting/tree/main/dataset 與 [28] Perifanis 等，Computer Networks vol. 235, 109950, 2023。三個地點（LCCM、PS、EB），本篇用其中的 RNTI 數。
- 屬 A–F 哪一類：E（模擬器中以正規化 RNTI 數這個參數代表 RAN 的 GPU 需求、以 MIG 實例數為資源單位）。負載形狀來自公開 trace，但重播的是「使用者數」而不是錄到的資源佔用，所以不算 C。基線的 70/30、50/50 屬 F 的概念，但只在模擬中。
- 能證明什麼／不能證明什麼：
  - 能：(1) 有論文把「公開基地台 trace 的使用者數（RNTI 數）→正規化→當作 RAN 的 GPU 需求比例」當作 RAN 佔用的時間形狀來源，這個資料集與做法可引用；(2) AI 需求用合成週期曲線代表（含「排程式再訓練」）有前例；(3) 固定 70/30 與 50/50 保留是被拿來當基線的常見做法。
  - 不能：不能證明 RNTI 數與基頻 GPU 佔用成正比（文中沒有任何量測或換算依據）；沒有真實 RAN、真實 AI 作業、真實 MIG 重切；結果數字都是模擬內部的完成率。
- 與本機舊筆記不符之處：舊筆記 RAN_15 標題寫「2025 arXiv／IEEE OJ-COMS」，期刊資訊為轉引；本檔上無任何刊登註記。舊筆記寫「R_max＝21 個 MIG（即 3 張）」——「3 張」是推算，檔上只有 21 MIGs 與每張 7 個實例兩個數字。總表把本篇做法類別記為「A」，依本次定義應為 E（純模擬）。
- 核對：✓全（Fig. 3–8 的曲線在文字檔中為亂碼，只採用內文數字；Fig. 9–12 的長條標籤可讀）

---

### Shah-AI-and-RAN-Interplay（arXiv 2503.07420，INFOCOM workshop 版）

- 題名／作者（照檔）：The Interplay of AI-and-RAN: Dynamic Resource Allocation for Converged 6G Platform／Syed Danial Ali Shah, Zeinab Nezami, Maryam Hafeez, Syed Ali Raza Zaidi（School of Electrical and Electronic Engineering, University of Leeds）
- 年份與發表狀態（照檔上所印）：arXiv 戳記 "arXiv:2503.07420v1 [cs.NI] 10 Mar 2025"；首頁註腳 "This paper has been accepted for presentation at the IEEE INFOCOM 2025 Workshop and will appear in the IEEE INFOCOM 2025 proceedings."
- 硬體：無實機。資源模型為 NVIDIA A100-SXM4-40GB 的 MIG 1g.5gb profile，R_max＝7 MIGs（Table I，即一張卡的 7 個實例）。執行模擬的機器檔上未寫。
- RAN 部分是什麼：**沒有跑 RAN 軟體**。Python 模擬；monitoring xApp 是 Python 模組，回報來自「micro-cell served by gNBs」的資源需求 d_RAN(t)。文中寫用「O-RAN 7.2x split」，無基頻實作敘述。
- RAN 的負載怎麼產生：純合成的數值參數。每個時間步給一個以 MIG 個數表示的需求；Table I：離峰 RAN／AI 需求範圍 [2, 5] MIGs、尖峰（壅塞）RAN 需求 [6, 7] MIGs；每 episode 100 步，第 50 步人為注入 RAN 需求升高。需求在範圍內如何抽樣（分布），檔上未寫。作者明寫「使用者數的波動以 MIG 需求代表」，真實資料留待未來工作。
- RAN 佔多少資源、怎麼量或怎麼設定：設定值，非量測——每個任務（AI 或 RAN）一次需要 1 個 MIG（1g.5gb）；RAN 離峰 2–5 個、尖峰 6–7 個（共 7 個）。沒有 cell 數、頻寬、天線的對應。
- AI 部分是什麼：無具體模型或作業，AI 需求同樣是合成的 MIG 個數（離峰 [2,5]）。架構圖把「Edge AI Inferencing」「Generative AI Model Training」列為外部 AI 負載的例子，但實驗中不分推論或訓練。不是 RAN 用的 AI 模型。
- 共用機制：MIG 實例在 RAN 與 AI 之間動態分配（模擬），SAC 決定增減量，RAN 優先。
- 作者描述實驗設定與其限制的逐字原句：
  1. "The simulation results demonstrate the benefits of the proposed framework, as it meets nearly 99% of the requests for RAN workload while effectively supporting AI workloads and achieving 100% utilization of the RAN infrastructure resources in a dynamic environment."（Abstract）
  2. "The experimental evaluation of the proposed CAORA framework was performed using Python with the O-RAN 7.2x split [1]. We simulated realistic O-RAN infrastructure dynamics with shared computing resources between the RAN workloads and the AI workloads."（Sec. IV-A）
  3. "The resource configuration for the simulation environment is modelled using the MIG 1g.5gb profile of the NVIDIA A100-SXM4-40GB GPU, which supports up to 7 MIG instances, each with 1/8 of the total GPU memory allocated [10]."（Sec. IV-A）
  4. 限制："For this evaluation, we assumed that each task, i.e., AI or RAN, requires an equal allocation of resources for completion, specifically 1 MIG per task at a time. In future work, we aim to enhance the proposed model by incorporating variable resource allocations."（Sec. IV-A）
  5. 限制："We conducted a preliminary evaluation of the proposed model"（Sec. IV-A）
  6. "This included MIG demands per time slot for off-peak and peak (congested) scenarios, which correspond to the fluctuating number of users in the network at any given time."（Sec. IV-A）
  7. 限制："In this research, we assumed that the fluctuating number of users is represented by MIG demands, as tracked by the xApp. In future work, we aim to test the proposed model on real datasets and heterogeneous measurements collected from different cellular base stations in the city, such as the dataset from Barcelona City presented in [11]."（Sec. IV-A）
  8. "The vertical demarcation at timestep 50 indicates the artificial injection of increased RAN demand, simulating a peak (congested) RAN demand scenario to evaluate the system’s adaptive capabilities."（Sec. IV-B，Fig. 3）
- 該篇用到的公開 trace／資料集：無（巴塞隆納資料集 [11] 只列為未來工作）。
- 屬 A–F 哪一類：E（數值模型中以「MIG 個數」參數代表 RAN 需求，合成樣態）。
- 能證明什麼／不能證明什麼：
  - 能：INFOCOM workshop 接受的論文以「RAN 需求＝若干個 MIG 實例、離峰／尖峰兩段範圍、中途注入尖峰」這種純參數方式代表 RAN 佔用；作者自己把「每任務 1 MIG」「以 MIG 需求代表使用者數」寫成假設與限制，可引用來說明這類做法的粗糙程度是被該社群接受、但也被作者自認為初步。
  - 不能：沒有任何量測；MIG 個數與實際基頻負載的對應沒有依據；不分推論／訓練；無 RAN 效能指標。
- 與本機舊筆記不符之處：舊筆記 RAN_18 內容與本檔一致（合成需求、第 50 步注入、1 MIG／任務、R_max＝7）。總表把做法類別記為「A」，依本次定義應為 E。
- 核對：✓全（Fig. 2–4 曲線讀不到，只有內文敘述）

---

### 六篇對照（只列檔上有寫的）

| 篇 | RAN 是否真跑 | 負載來源 | RAN 佔用數字 | AI 類型 | 共用機制 | 類別 |
|---|---|---|---|---|---|---|
| Kundu | 是（Aerial；層別未寫） | 「a mobile user」，細節未寫 | MIG 實例 up to 40%；RAN-only 峰值 40%（1 gNB、4T4R、100 MHz；量法未寫） | LLM 推論 | MIG 40/60 | A＋F |
| Villa | 是（Aerial cuPHY L1 在 GPU＋OAI L2） | 1 支 UE、100 Mbps 上行 UDP；10 cell 用 RU emulator＋滿載測試向量 | MIG 4g.48gb（L1）／3g.48gb（dApp）；L1 使用率與記憶體未寫 | RAN 用推論（PRB Power、cuSense） | MIG／MPS／時間切片＋隔離核心 | A＋F（多 cell 為 B） |
| InterfO-RAN | 是（Aerial cuBB＋OAI） | 每 cell 一支 UE，iPerf 上行，No／High 兩級 | 「至多 50% GPU」（敘述）；暖機 21.2% 對 3.3%（A100） | RAN 用推論（CNN） | 無切分；同行程、專用 CPU 核心 | A |
| Basaran | 是（Aerial DU-low＋OAI） | COTS UE 於機器人上；流量未寫 | 未寫 | RAN 用模型的訓練與推論（LSTM） | 未寫 | A（聲稱，無共存量測） |
| CAORA | 否（Python 模擬） | 巴塞隆納 trace 的 RNTI 數，正規化 | 需求比例＝正規化 RNTI；R_max 21 MIGs | 合成正弦需求曲線 | MIG 個數動態分配（模擬） | E |
| Shah | 否（Python 模擬） | 合成：離峰 [2,5]、尖峰 [6,7] MIGs | 每任務 1 MIG；R_max 7 MIGs | 合成 MIG 需求 | MIG 個數動態分配（模擬） | E |

本次讀到的範圍內未見：以 C 類（先錄 RAN 資源佔用序列再重播）或 D 類（stress 工具／佔位程式）代表 RAN 的做法；也未見「訓練與真實 L1 共卡且有量測」的實驗（Basaran 只有聲稱）。

### 未完整讀的清單

無。六篇文字檔全部行數皆已讀。圖內曲線數值因文字檔無法呈現而未取得者，已在各節「核對」註明。


---

# 附錄 C（原始紀錄 rec_R3.md）

## 研讀組 H2／讀者 R3 紀錄

- 讀的範圍：6 篇文字檔（`txt/` 下）皆以 Read 分段從第 1 行讀到最後一行（含參考文獻與附錄）。圖中座標數字只能讀到圖說與內文敘述。
- 引文比對：`rec_R3.quotes.json` 共 77 句，`verify.py` 結果 PASS 77/77。
- 引文中若原文在換行處把連字號吃掉（例如檔上印成 `peakload`、`AIRAN`、`opensource`、`capacitysaturated`、`realtime`），本檔引句還原為有連字號的寫法；比對程式忽略連字號差異。
- 總覽（詳見各節）：

| 篇 | 類別 | RAN 佔用是什麼 | 負載來源 | AI | 共用機制 |
|---|---|---|---|---|---|
| C2AIR | E＋F（模型內） | 數值模型的參數：每 cell 9／18 SM，由廠商產品簡介換算 | 無取樣、無 trace；二項式／對數常態分布解析計算 | 推論（RetinaNet、RNN-T、GPT-J 換算 LLM） | MIG 固定 profile（模型內的限制式） |
| HAF | E | 離散事件模擬器內的 DU／CU-UP 實例＋合成的 RAN-only 請求 | RAN：合成；AI：Azure LLM inference trace | 推論（LLM、小模型） | 模型內的 GPU／CPU 容量地板（無對應到 MIG／MPS） |
| ScalO-RAN | G（無共用） | 真 srsRAN／OAI 在同叢集其他節點；AI 明文假設跑在專用伺服器 | E2 流量產生器從 ColO-RAN 資料集隨機抽 KPI | 推論（CNN／LSTM／DRL xApp），CPU | 無（節點層級分開） |
| Bensalem | G（模擬；無共用） | 模擬器裡的「ORAN-worker 節點」，RAN 本身沒有資源需求模型 | 負指數到達／服務時間 | 推論副本的版本切換；訓練是外部事件 | 無（ML-worker 與 ORAN-worker 分開） |
| Polese dApps／ISAC | G（架構文；共用只在論述） | 實驗用 OAI 5G 測試床（硬體未寫）；無資源佔用量測 | 真 UE 的上行 SRS（CIR 觀測） | 感測 dApp（子空間法 MUSIC，非神經網路）；訓練只在架構描述 | 只列候選（配額、分時、MIG、優先權搶占），未實作 |
| RANPilot | A（弱）／G | 真 srsRAN＋2 台 USRP X310＋Open5GS，與 RTX 4090 同一台工作站；但未量 RAN 佔用 | 商用手機（影音串流、下載、iperf UDP）＋ZMQ 模擬 UE | 訓練＋推論（KPM 擴增 Transformer、QoE RNN、RL 配置、異常偵測） | 文中只說模組放在 Non-RT RIC 以「compute isolation」；無 MIG／MPS／pinning 描述 |

---

### C2AIR（arXiv 2611.08739）

- 題名／作者（照檔）：Stochastic AI Model Placement for AI-and-RAN Coexistence in 6G Networks／Alaa M. Altarazi, Student Member, IEEE, and Mohammad J. Abdel-Rahman, Senior Member, IEEE（Princess Sumaya University for Technology；第二作者另掛 Virginia Tech）。
- 年份與發表狀態（照檔上所印）：檔上只見 arXiv 編號，無刊登註記——"arXiv:2611.08739v1 [cs.NI] 5 Nov 2026"。
- 硬體（GPU 型號張數、CPU、RAM、編排）：**無實機、無模擬器取樣**。GPU 只是數值情境的參數：
  - 四站情境（Table II）：A100-SXM4-80GB，四站各 1、2、2、3 張；每張 7 個 MIG slice、每 slice 14 個 SM；slice 預算 7／14／14／21；記憶體 80／160／160／240 GB；profile (slice, GB)＝(1,10)、(2,20)、(3,40)、(4,40)、(7,80)。
  - 七個大情境（Table IV）：每站一張 Hopper 類 GPU——H200（141 GB）、GH200（96 GB）或 H100（80 GB）；每張 7 slice × 16 SM，7g instance 為 132 SM；站數 4–15、cell 數 34–250、每 GPU 4–24 cell、AI 服務 10–40 種。
  - 求解器：docplex＋IBM ILOG CPLEX 22.2；超過 1,000 變數者用 HiGHS。CPU／RAM／編排平台：檔上未寫。
- RAN 部分是什麼：**沒有任何 RAN 軟體在跑**。RAN 是每站一個隨機變數「RAN compute demand」（單位 SM，streaming multiprocessor），以及一個整數決策變數 y_i（保留給 RAN 的 MIG slice 數）。哪些層在 GPU：檔上只在導論說基頻處理搬到站點 GPU（"move baseband processing onto GPUs at cell sites"），模型裡不分層。
- RAN 的負載怎麼產生：不取樣、不用 trace，全部由分布解析計算。
  - 四站情境：cell 數 4／7／9／13（Table II 來源欄標 "scenario"，即作者自設）；100 MHz 4T4R（沿用 Aerial 產品簡介的 cell 規格）。
  - 需求分布：主模型為二項式 N ~ Binomial(n_i, p_i) 乘以固定的每使用者需求 r_i；n_i=100、p_i=0.0841（由動差法從平均與 CV 反推；二項式模型的出處引 [20]–[22] 的切片使用者數／基地台使用者數文獻）。對照模型為對數常態（出處引 [24] 蜂巢網路空間流量密度量測）。
  - 日內四個需求等級：所有平均需求乘 0.11（谷）、0.5（肩）、1.0（忙時）、1.3（活動時段）；谷值依 [32]（9,600 座基地台的峰谷比約 9）。
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）——**全部是換算，不是作者量測**：
  - 每 cell 需求：平均負載 9 SM、尖峰負載 18 SM。來源＝NVIDIA Aerial SDK 23-1 product brief [29] 所載「一張 A100X 可跑 12 個平均負載或 6 個尖峰負載的 100 MHz 4T4R cell」，作者把 108 SM 除以 12 與 6 得到。（讀者註：同一篇在 MIG 設定用 7×14＝98 SM／張，與此處的 108 SM 是兩個不同的數；檔上未解釋差異。）
  - 四站忙時平均 RAN 需求 36／63／81／117 SM（＝cell 數 × 9；Table II 來源欄標 "derived"）。若全部 cell 尖峰，RAN 佔站點 GPU 容量 64%–83%。
  - CV_RAN＝0.33：作者選定的值，理由是「此時對數常態的第 99 百分位＝平均的兩倍，等於尖峰 cell 與平均 cell 的比」（Table II 來源欄標 [24], [29]）。二項式模型的第 99 百分位為平均的 1.78 倍、對數常態 2.01 倍。
  - 忙時、ε=0.05 時機會限制式右端為 55.7／97.4／125.2／180.9 SM（約平均的 1.55 倍），四站因此保留 4／7／9／13 個 slice。
  - 大情境：平均 RAN 需求「依 Beaver timing model [6]、忙時利用率 0.5」得 8 cell＝15.8 SM、16 cell＝32.5 SM、20 cell＝41.2 SM；RAN 必須在單一 MIG instance 上（只能取 16／32／48／64／132 SM）。S2 Operator 每張 GH200 20 個 100 MHz cell，引自商用戶外 AI-RAN 試驗的新聞稿 [34]（SoftBank 2024-11）。
  - slice→RAN 算力的映射 φ_i(l)＝14·l SM（線性，作者自設；文中說可換成實測或非線性映射）。
- AI 部分是什麼：**只有推論，沒有訓練**；不是「RAN 用的 AI 模型」，而是租給外部的 AI 服務。四站情境四種服務：Vision（RetinaNet，100 ms，700.3 frames/s／GPU）、ASR（RNN-T，1 s，13,000 utterances/s／GPU）、LLM7B 與 LLM13B（由 GPT-J-6B 20 s、4.06 requests/s 依參數量換算）；容量取自 MLPerf Inference v3.0／v3.1 server scenario 在 A100-SXM-80GB 上的結果，profile 依 14·s_k/108 比例分攤。AI 需求為 Gamma 分布，CV_AI＝0.30（出處引 AlpaServe、BurstGPT、ServeGen）。大情境最多 40 種服務，站內以 Zipf(0.8) 分配。
- 共用機制：MIG 固定、隔離的 profile，且**只存在於最佳化模型的限制式**（slice 總量、記憶體總量、每服務每站至多一個 profile）。區間內不重切 MIG。RAN 與 AI 不共用任何 slice。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. V）"No demand data are sampled: the distribution parameters are set from the published measurements by the method of moments, and all thresholds, violation probabilities, and overload probabilities are computed exactly from the binomial, lognormal, and Gamma distributions."
  2. （Sec. V）"Because the evaluation uses the distributions assumed by C2 AIR, its plans meet their targets by construction; the purpose of the evaluation is to measure what the baselines lose and what the protection costs."
  3. （Sec. V-B）"NVIDIA Aerial SDK 23-1 runs 12 average-load or 6 peak-load 100 MHz 4T4R cells on one A100X GPU [29], so over the 108 SMs of the GPU a cell needs about 9 SMs at average load and 18 SMs at peak load."
  4. （Sec. V-B）"The four sites host 4, 7, 9, and 13 cells, so their mean busy-hour RAN demands are 36, 63, 81, and 117 SMs."
  5. （Sec. V-B）"If every cell ran at peak load, the RAN would occupy 64% to 83% of the GPU capacity of its site, a usual dimensioning margin for a RAN pool."
  6. （Sec. V-B）"We use CVRAN = 0.33, the value at which the 99th percentile of the lognormal model equals twice the mean, the ratio between a peak-load and an average-load cell."
  7. （Sec. III-B）"To translate the user count into compute demand, we assume that each active user contributes a fixed amount ri > 0 of RAN compute demand."
  8. （Sec. V-E）"The mean RAN demand in SMs follows the Beaver timing model [6] at a busy-hour utilization of 0.5, which gives 15.8 SMs for 8 cells, 32.5 SMs for 16 cells, and 41.2 SMs for 20 cells."
  9. （Sec. V-E）"S2 Operator is an operator RAN pool with 20 cells of 100 MHz per GH200, as in a commercial outdoor AI-RAN trial [34]."
  10. （Sec. V-E）"the RAN runs on a single MIG instance of 1, 2, 3, 4, or 7 slices"
  11. （Sec. IV-B2）"the RAN reservation and the AI models never share a slice."
  12. （Sec. V-C）"The per-GPU rates are 700.3 frames/s for RetinaNet at 100 ms, 13,000 utterances/s for RNN-T at 1 s, and 4.06 requests/s for GPT-J-6B at 20 s."
  13. （Sec. III-E，限制）"it does not model recourse after the demand is observed, cross-site request routing, or MIG reconfiguration within the interval."
  14. （Sec. VI-J，限制）"The evaluation also exposes three limits of a static single-interval model. Its reliability holds only for the demand level used for planning; the cost of protection depends on the tail of the RAN demand, which must be measured rather than assumed; and coarse MIG instances can make a strict RAN target very expensive."
- 該篇用到的公開 trace／資料集：**沒有使用任何 trace**。參數來源為公開文件：NVIDIA Aerial SDK 23-1 product brief（https://docs.nvidia.com/aerial/archive/aerial-sdk/23-1/text/product brief/product brief intro.html，檔上印法）、NVIDIA MIG user guide、A100 架構白皮書、MLPerf Inference v3.0／v3.1 結果（github.com/mlcommons/inference results v3.0、v3.1，檔上印法）、Beaver（arXiv:2610.02522）的時序模型、IMC 2015 基地台流量量測 [32]。
- 屬 A–F 哪一類：**E**（數值模型中以「每 cell 的 SM 需求」代表 RAN）＋**F**（MIG 靜態切分，但只是模型裡的限制式，沒有在真卡上切）。
- 能證明什麼／不能證明什麼：
  - 能證明：有論文以「廠商公布的每 GPU 可承載 cell 數 → 換算每 cell 的 GPU 份額 → 乘上 cell 數」這條路把 RAN 佔用放進評估，且明文交代每個數字的出處（Table II 的 Source 欄）；也能證明「RAN 佔用以平均＋CV＋分布尾巴描述、不取樣」是有人採用的做法；並有「尖峰＝平均的 2 倍」「忙時滿載佔 64%–83%」這類可引用的設定依據。
  - 不能證明：這些佔用數字在真機上成立（作者沒有跑 Aerial，也沒有量 SM 使用量；線性「108 SM÷12」是作者的假設）；不能證明 MIG 下 RAN 與 AI 互不干擾（模型直接假設隔離）；不含訓練負載；A40／無 MIG／MPS 的情況完全不在其範圍。作者自己也說 RAN 需求的尾巴「must be measured rather than assumed」。
- 與本機舊筆記不符之處：對照 `論文搜尋/RAN_01_2026_C2AIR.md` 第 0–3 節，未見不符。本次多記的一點：四站 cell 數與 GPU 張數在 Table II 的來源欄是 "scenario"（自設），平均需求是 "derived"。
- 核對：✓全（第 1–2592 行）。

---

### HAF（arXiv 2605.07547）

- 題名／作者（照檔）：Deadline-Driven Hierarchical Agentic Resource Sharing for AI Services and RAN Functions in AI-RAN／Haiyuan Li, Yulei Wu, Dimitra Simeonidou（Smart Internet Lab, University of Bristol）。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記——"arXiv:2605.07547v1 [cs.DC] 8 May 2026"。
- 硬體：**無實機；自建離散事件模擬**。6 個異質節點——Table I 原字 "6 (2 GPU-heavy, 2 CPU-heavy, 2 balanced)"，全網狀，單跳傳輸延遲 200 µs。各節點的 GPU 容量 G_n（FLOPs/s）、GPU 記憶體 V_n、CPU 核數 C_n 的**數值檔上未寫**。跑模擬與 LLM agent 的機器：檔上未寫。
- RAN 部分是什麼：模擬器內的兩類實例——DU（GPU-bound，實體層基頻，PHY/MAC）與 CU-UP（CPU-bound，PDCP 與使用者面轉送）；各 6 個（每 cell 一組）。DU 有常駐 GPU 記憶體足跡 M_s（"DU PHY/MAC libraries"），CU-UP 的 M_s=0。**沒有真的 RAN 軟體**。
- RAN 的負載怎麼產生：**合成**。背景的 RAN-only 請求 Q^r 為合成，硬期限 1 ms（URLLC）與 4 ms（eMBB），依 3GPP TR 38.913。每個請求帶有每實例的 GPU／CPU 工作量 (Φ^g, Φ^c)；到達過程（分布、速率）、Φ 的數值、頻寬、天線數：**檔上未寫**。負載掃描時 AI 與 RAN-only 到達率以同一倍率縮放（ρ∈{0.75, 1.0, 1.25}，請求數 15,000／20,000／25,000）。
- RAN 佔多少資源、怎麼量或怎麼設定：不是固定份額，而是**隨時間變動的容量地板**（Eq. 15）：DU 的 GPU 地板＝該實例待處理 RAN-only 殘餘 GPU 工作量 ÷ 待處理請求中最小的（剩餘期限 − 傳輸延遲 − 下游 CU-UP 預估處理時間）；CU-UP 的 CPU 地板同理；沒有待處理 RAN-only 請求時地板為零。AI 的負載比 ρ＝λ·W̄/G 中的 G 定義為「扣掉 RAN 地板後可給 AI 的叢集 GPU 容量」。RAN 實際佔了多少（百分比或 FLOPs/s）：**檔上未寫**。DU 的 M_s 數值：Table I 只列 AI 模型權重（large 28 GB、small <1 GB），**DU 的值檔上未寫**。RAN 功能遷移延遲約 0.05 s（Table I）。作者對 RAN 需求的唯一依據性說法是「demand bounded by physical-layer parameters」，未給出處或數字。
- AI 部分是什麼：**推論**。2 個 large-AI 服務（長上下文 LLM 推論，權重 28 GB，每請求 KV cache 0.4–0.6 GB，遷移約 8 s）＋4 個 small-AI 服務（輕量視覺／embedding，<1 GB，遷移約 0.5 s）。不是 RAN 用的 AI 模型。請求取自 Azure LLM inference trace，算力與記憶體由 prompt／回應長度換算；期限 100 ms 至數秒。被編排的負載中**沒有訓練**（critic MLP 是離線訓練、部署時凍結，屬方法本身）。LLM agent（qwen3:32b 等五種）是編排器的一部分，其本身的資源用量檔上未寫。
- 共用機制：模型內 GPU 是可連續切分的 FLOPs/s 容量，以「RAN 地板＋其餘按 sqrt(緊迫度×工作量) 比例分」的封閉式解分配；**沒有對應到 MIG／MPS／分時的實作**。MIG 只在相關工作被歸為靜態切分，以及在描述 CAORA 基線時提到。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. IV）"We build a discrete-event simulation environment with six heterogeneous nodes connected through a full-mesh fabric with one-way transport delay"
  2. （Sec. IV；主詞為 AI service requests Q^e）"are drawn from the Azure LLM inference trace [15], split chronologically, and mapped to small-AI and large-AI services."
  3. （Sec. IV）"Per-request compute and memory follow from prompt and response lengths."
  4. （Sec. IV；主詞為 Background Q^r）"requests are synthetic with URLLC and eMBB hard deadlines per 3GPP TR 38.913 [16]."
  5. （Sec. I）"RAN functions are hard real-time, with demand bounded by physical-layer parameters."
  6. （Sec. II）"Each instance s has a persistent GPU memory footprint Ms for AI model weights or DU PHY/MAC libraries, while CU-UP functions run on the CPU and have Ms = 0."
  7. （Sec. III-C）"For each resident RAN function, a capacity floor is assigned on its dominant resource. The floor is determined by the remaining RAN-only workload and the minimum remaining time before the deadline among pending RAN-only requests."
  8. （Sec. IV-2）"For fairness, all baselines use the same RAN floor reservations defined around Eq. (15), so that constraint (5b) is enforced consistently."
  9. （Sec. IV-1）"G is the cluster GPU capacity available to AI services after the RAN floor reservation in (15)."
  10. （Sec. IV-3）"the AI service and RAN-only request arrival rates are scaled by the same factor"
  11. （Table I）"6 (2 GPU-heavy, 2 CPU-heavy, 2 balanced)"；"1 ms (URLLC), 4 ms (eMBB)"
  12. （Sec. IV-3，接近限制的說法）"This result indicates a capacity-saturated regime in which aggregate AI demand exceeds the cluster's effective serving capacity and limits the optimization space."
  - 本篇沒有專門的 limitations 段；結論也未列限制。
- 該篇用到的公開 trace／資料集：Azure LLM inference trace（引 [15] DynamoLLM, HPCA 2025）；連結檔上未寫。RAN 側無 trace。
- 屬 A–F 哪一類：**E**（離散事件模擬器內以合成請求的工作量參數與期限代表 RAN 需求）。不屬 F：RAN 份額是動態地板，非靜態切分。
- 能證明什麼／不能證明什麼：
  - 能證明：有論文用「合成的 RAN-only 請求（1 ms／4 ms 硬期限）＋ trace 驅動的 AI 請求」的組合放進同一個共用運算池評估；能支持「RAN 當作有硬期限、必須先保住的地板，AI 用剩下的」這種環境假設；也可引用「DU 佔 GPU、CU-UP 佔 CPU」的分法。另一個可注意的結果：HAF 的 RAN-only 達成率 94.5%，低於各基線的 96.6%–97.9%（Table III）。
  - 不能證明：任何具體的 RAN 佔用量（Φ、G_n、DU 記憶體都沒給數字）；合成 RAN 負載的形狀是否貼近真實；GPU 以連續 FLOPs/s 任意切分在真卡上可行。不含訓練負載。
- 與本機舊筆記不符之處：對照 `論文搜尋/RAN_07_2026_HAF.md`，未見不符。
- 核對：✓全（第 1–987 行）。

---

### ScalO-RAN（arXiv 2312.05096；IEEE INFOCOM 2024）

- 題名／作者（照檔）：ScalO-RAN: Energy-aware Network Intelligence Scaling in Open RAN／Stefano Maxenti∗†, Salvatore D'Oro∗, Leonardo Bonati∗, Michele Polese∗, Antonio Capone†, Tommaso Melodia∗（∗Northeastern University；†Politecnico di Milano）。
- 年份與發表狀態（照檔）："This paper has been accepted for publication on IEEE International Conference on Computer Communications (INFOCOM) 2024." 檔上另印 arXiv:2312.05096v2 [cs.NI] 15 Jan 2024 與 ©2024 IEEE。
- 硬體：全程 **CPU／RAM，檔上沒有出現 GPU**。
  - 原型：Red Hat OpenShift 叢集，8 台 Dell PowerEdge——3 控制節點＋5 工作節點，其中 2 台保留給 ScalO-RAN 負載；實驗節指明這兩台是 Dell PowerEdge R340（WN1、WN2）。各機 CPU 核數／RAM：檔上未寫。
  - 數值評估：MATLAB＋Gurobi，跑在 Intel Core i9-9980HK（16 核）、64 GB RAM 的機器上；能耗參數用 Dell PowerEdge R750 閒置 360 J，CNN／LSTM／DRL 每實例 8.77／16／22 J。
- RAN 部分是什麼：叢集上有 OSC RIC、Open5GS 核網、以 srsRAN 與 OpenAirInterface 為基礎的基地台。**但這些 RAN 元件不與被量測的 AI 負載共用伺服器**：系統模型明文假設 rApp／xApp／dApp 跑在專用伺服器，集合 S 只含這些伺服器；原型也是把 xApp 放在兩台保留的工作節點上。RAN 各層在哪、佔多少 CPU：檔上未寫。
- RAN 的負載怎麼產生：**不是真 UE**。為了大量收集資料，作者做了一個 E2 流量產生器，從公開的 O-RAN 資料集 [42]（ColO-RAN）持續隨機抽 KPI，格式對齊各 xApp 模型輸入。剖析時在單一工作節點上一次加一個 xApp 實例。cell 數、頻寬、天線：檔上未寫（對本篇量測不相關）。
- RAN 佔多少資源、怎麼量或怎麼設定：**沒有量、沒有設定**。量的是 AI xApp 自己造成的佔用：20 個 xApp（CNN／LSTM／DRL 均勻混合）就吃滿 100% CPU；xApp 數超過 50 時 OpenShift 守不住 1 s 控制期限；兩台工作節點在實驗中 CPU 幾乎 100%（初始部署階段除外）。
- AI 部分是什麼：**推論**，是 RAN 用的 AI 模型（xApp）：CNN（231,875 參數，分類）、LSTM（49,987 參數，預測）、DRL agent（>50,000 參數，控制）。作者明說只看推論時間，模型有沒有訓練過都一樣（即模型內容不重要，只取其運算量）。**沒有訓練負載**。原型只做 xApp 的實例化。實驗：I=123 個 xApp 實例、R=3 個租戶、期限 350–1000 ms；ScalO-RAN 只收 r1、r2 共 82 個 xApp。
- 共用機制：無 GPU 共用。AI 應用之間共用同一台伺服器的 CPU／RAM（OpenShift 預設排程，未見 pinning 或配額的描述）；AI 與 RAN 之間以「專用伺服器」分開。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. III）"We prototype ScalO-RAN on a Red Hat OpenShift cluster with 8 Dell PowerEdge servers, i.e., 3 control nodes and 5 worker nodes—two of which are reserved for ScalO-RAN workloads—running various Open RAN components, e.g., OSC RICs, Open5GS core network, and cellular base stations based on srsRAN and OpenAirInterface."
  2. （Sec. IV）"Although in principle servers in S could also host RAN functions and RICs (see Fig. 2), data-driven O-RAN applications consume significant resources (e.g., CPU, RAM), and they might congest the server where they execute (see Fig. 1)."
  3. （Sec. IV）"To ensure reliability and availability of networking functionalities, we assume that rApps, xApps, and dApps execute on dedicated servers and let S denote their set only."
  4. （Sec. V-A）"To collect the data at scale, we developed an E2 traffic generator using the open-source O-RAN dataset from [42]. The generator emulates E2 traffic by constantly extracting at random KPIs from the dataset"
  5. （Sec. V-A）"We consider a single worker node of the OpenShift cluster and we deploy one xApp instance at a time."
  6. （Sec. V-A）"Thus, we only focus on evaluating their inference time, which is the same whether the AI has been trained or not, as the number of operations (e.g., multiplications, convolutions, additions) to perform is the same."
  7. （Sec. V-A）"Specifically, for classification, we use a CNN with 231,875 parameters and a fully connected output layer; for forecasting we use a LSTM with 49,987 parameters, bidirectional memory cells, and a fully connected output layer; and for control we use a DRL agent with more than 50,000 parameters."
  8. （Sec. V-B）"We notice that 20 xApps already consume 100% of the CPU: this saturation prevents us from accurately modeling the execution time from the CPU utilization alone."
  9. （Sec. I）"In this case, the OpenShift fails to satisfy the control latency guarantees when the number of xApps exceeds 50"
  10. （Sec. VIII）"Our prototype embeds two Dell PowerEdge R340 worker nodes"
  11. （Sec. III，範圍限制）"our prototype focuses on xApp instantiation."
  - 本篇沒有專門的 limitations 段。
- 該篇用到的公開 trace／資料集：ColO-RAN 的開源 O-RAN 資料集（引 [42]，IEEE TMC 2022；連結檔上未寫）——內容為 RAN KPI，用來當 xApp 的輸入，不是資源佔用序列。
- 屬 A–F 哪一類：**G（不屬 A–F）**——無共用；RAN 元件雖在同一叢集，但作者明文把 AI 應用放專用伺服器，RAN 只是資料來源（而且資料實際上來自資料集重播的 E2 流量產生器）。若勉強對應，最接近「節點層級的靜態分開」，但那是避開共用而非代表 RAN 佔用。
- 能證明什麼／不能證明什麼：
  - 能證明：(1) 有 INFOCOM 論文明文主張「AI 型 O-RAN 應用會塞滿伺服器，為保網路功能可靠，放到專用伺服器」——可作為「RAN 元件與 AI 分開、不必在同一顆 CPU 上真跑 RAN」的依據；(2) 用資料集重播的流量產生器取代真 UE／真 RAN 來驅動 RAN 用 AI 模型的推論負載，是被接受的做法；(3) 小模型推論的瓶頸在排隊時間與實例數，CPU 利用率不足以預測延遲。
  - 不能證明：任何 RAN 基頻／CU 的資源佔用量；GPU 上的共用行為；訓練與推論並存。
- 與本機舊筆記不符之處：`論文搜尋/RAN_22_2024_ScalO-RAN.md` 是抽讀（◐）。(a) 該筆記把推論時間剖析標為 Sec. IV，檔上是 Sec. V（Sec. IV 是 System Model）。(b) 筆記寫「負載如何隨時間變化：未讀到細節」——檔上寫明是 E2 流量產生器從 ColO-RAN 資料集隨機抽 KPI、xApp 一次部署一個。(c) 筆記寫實機為「兩個租戶」——檔上是 R=3 個租戶各一個請求，ScalO-RAN 只接受其中兩個（r1、r2）。(d) 筆記未記「專用伺服器」假設，本次補上。
- 核對：✓全（第 1–1891 行，分兩段讀完）。

---

### Bensalem 等，model versioning（arXiv 2601.17534）

- 題名／作者（照檔）：Efficient Self-Learning and Model Versioning for AI-native O-RAN Edge／Mounir Bensalem∗, Fin Gentzen∗, Tuck-Wai Choong†, Yu-Chiao Jhuang†, Admela Jukan∗, Jenq-Shiou Leu†（∗Technische Universität Braunschweig；†National Taiwan University of Science and Technology）。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記——"arXiv:2601.17534v1 [cs.NI] 24 Jan 2026"。
- 硬體：**無實機；事件式模擬**。模擬拓樸：Edge Cloud 2 個 ORAN-worker 節點＋2 個 ML-worker 節點（皆 32 CPU 核、32 GB RAM）；Regional Cloud 的 Near-RT RIC 在 ORAN 站點、另配一個 ML 推論雲節點（CPU／RAM 無上限）；Central Cloud 同此假設。資源維度只有 CPU 單位、RAM、Disk；**全文沒有 GPU**。
- RAN 部分是什麼：架構圖中有 O-RU、O-DU、O-CU-UP／CP、Near-RT RIC、Non-RT RIC／SMO；模擬裡只以「跑 RIC 應用的 O-RAN 節點」出現。RAN 元件本身**沒有資源需求模型**；只有一個「RIC 應用處理延遲」項（文中說含所有 O-RAN 操作），數值檔上未寫。
- RAN 的負載怎麼產生：沒有 RAN 流量。推論請求的到達間隔與服務時間為負指數分布（合成）。Table I 的每模型參數（轉文字後欄位錯位，以下照可辨識的部分）：ML-d1／d2 平均服務時間 2→0.5 ms、4→0.8 ms，平均到達間隔 3、4 ms，CPU 需求 1、2；ML-x1／x2 服務時間 200–100、300–200 ms，到達間隔 350、525 ms，CPU 16、8，RAM 32、32；ML-r1／r2 服務時間 1000–900、2000–1800 ms，到達間隔 1750、3500 ms，CPU 32、32，RAM 48、64。這些數字的來源依據：**檔上未寫**（未引任何量測）。
- RAN 佔多少資源：**未建模**。ORAN-worker 節點有容量（32 核／32 GB），但檔上沒有說 RAN 功能佔其中多少。
- AI 部分是什麼：RAN 用的 AI 模型（驅動 dApp／xApp／rApp）的**推論副本**，共 6 個「模擬的 ML 模型」，沒有真實模型或資料集；精度與穩定度是設定的參數。**訓練**只以「新版本可用」的事件出現（架構上在 Central／Regional Cloud 的 Worker D），訓練的資源用量與時間不在模擬內。所以訓練與推論不在同一節點上競爭資源。
- 共用機制：無。ML 推論在 ML-worker 節點，RIC 應用在 ORAN-worker 節點；模型副本以 first-fit 放置，受 CPU／RAM／Disk 容量限制式約束。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. V）"We employ an event-based simulator with interarrival and service times following a negative exponential distribution and report the results with 98% confidence level."
  2. （Sec. V）"In the Edge Cloud we assume 2 ORAN-worker nodes, and 2 ML-worker nodes for ML model inference. All of the Edge Cloud nodes are assumed to have 32 CPU cores and 32 GB of RAM."
  3. （Sec. V）"In the Regional Cloud, Near-Real-time RIC is deployed on the ORAN site and a cloud node is allocated for ML inference, with unlimited CPU and RAM capacities."
  4. （Sec. IV-A）"We assume that each node is constrained by a certain amount of capacity modeled as a number of CPU units Cn , RAM space Sn , and Disk space Dn ."
  5. （Sec. V）"We simulate six ML models that power O-RAN RIC functions (Table I)."
  6. （Sec. V）"A first-fit algorithm is used for resource allocation in assigning ML model instances to worker nodes."
  7. （Sec. III）"In the depicted architecture, the ML models reside on O-Cloud compute nodes"
  8. （Sec. II，講前作的限制）"However, those studies assume a homogeneous edge setting and treat model training as an external, offline process."
  9. （Sec. VI，限制／未來工作）"Future work will focus on testbed validation and security-aware reward design."
- 該篇用到的公開 trace／資料集：無。
- 屬 A–F 哪一類：**G（不屬 A–F）**——純模擬，且 RAN 沒有被當成資源佔用者；AI 推論節點與 O-RAN 節點分開，無共用。若只看形式，最接近 E（模擬器參數），但參數描述的是 AI 模型，不是 RAN。
- 能證明什麼／不能證明什麼：
  - 能證明：有論文把「模型推論主機（ML-worker）與跑 RIC 應用的 O-RAN 節點分成不同節點」當成預設拓樸；有論文把 RAN 用模型的重訓視為持續發生、需要管理的事件（問題存在的佐證）。邊緣節點 32 核／32 GB 的設定與我們的主機同量級，但那是作者假設值。
  - 不能證明：任何 RAN 佔用量；GPU 共用；訓練與推論同卡並存的行為。Table I 的數字沒有出處，不能當量測引用。作者自己把 testbed 驗證列為未來工作。
- 與本機舊筆記不符之處：對照 `論文搜尋/RAN_10_2026_Bensalem-Model-Versioning.md`，未見不符。
- 核對：✓全（第 1–982 行）。

---

### Polese 等，dApps／ISAC（arXiv 2603.29146）

- 題名／作者（照檔）：Enabling Programmable Inference and ISAC at the 6GR Edge with dApps／Michele Polese, Rajeev Gangula, Tommaso Melodia（Institute for Intelligent Networked Systems, Northeastern University）。
- 年份與發表狀態：檔上只見 arXiv 編號，無刊登註記——"arXiv:2603.29146v1 [cs.NI] 31 Mar 2026"。
- 硬體：GPU、CPU、RAM、編排平台**檔上未寫**。只知道實驗二用「OAI-based 5G testbed」。
- RAN 部分是什麼：架構論述層——dApp 與 DU 的 RLC／MAC／PHY-high 並列，經 E3 介面取 I/Q、CSI、SRS；感測 dApp 與通訊堆疊共用同一份加速硬體（GPU、NPU 或 FPGA），由 O2 介面佈建。實驗層——OpenAirInterface 的 5G gNB（哪些層在 GPU：檔上未寫；未提 Aerial）。
- RAN 的負載怎麼產生（分兩個設定）：
  - 設定一（Sec. IV-A，純數值）：全雙工單站感測的 CRLB 分析，無 RAN 軟體。OFDM，fc=3.6 GHz，子載波間隔 30 kHz，CP 開銷 7%；目標為小型無人機（距離 500 m、徑向速度 25 m/s、RCS −20 dBsm）、發射功率 43 dBm；頻寬 10–100 MHz 與 slot 長 0.25–1.0 ms 一起掃。
  - 設定二（Sec. IV-B，實測）：OAI 5G 測試床，3.6 GHz、40 MHz、室內多路徑環境、gNB 單天線；gNB 由 UE 送出的 SRS 估計上行 CIR；dApp 保留 M=20 或 60 筆連續 CIR 觀測。UE 種類與數量、流量：檔上未寫（細節指向 [15]，ICC 2025）。
- RAN 佔多少資源、怎麼量或怎麼設定：**沒有量任何運算資源佔用**。唯一的量化「開銷」是資料搬移量：把原始 I/Q 由 DU PHY 送到同機 dApp 的資料率 O＝M·N·b·8/T_slot（b＝4 bytes／樣本）；300 Mbps 時測距 RMSE 約 3.6 m，3 Gbps 時低於 0.2 m；測速 RMSE 由 45 m/s 降到約 5 m/s。
- AI 部分是什麼：實驗中的 dApp 是**子空間估計法（例如 MUSIC）**做測距，不是神經網路推論；對照組是現行 5G 的純量峰值偵測回報給 LMF。架構描述中提到 dApp 可用同機加速器做 CNN 目標分類推論（引 [10]），以及 SMO 內的集中訓練管線、站點本地訓練、效能下降時觸發再訓練——這些**都沒有實驗**。沒有訓練與 RAN 佔用同時出現的量測。
- 共用機制：只列候選、未實作——容器層級資源配額、GPU 分時或硬體切分（例如 MIG）、通訊需求尖峰時搶占感測負載的優先權排程。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. III-A）"Sensing dApps and communication stack functions share the same accelerated hardware—Graphics Processing Unit (GPU)s, NPUs, or FPGAs—provisioned through the O2 interface between the SMO and the O-Cloud platform."
  2. （Sec. III-A）"The O-Cloud must therefore schedule compute, memory, and I/O resources so that sensing inference does not starve the real-time communication pipeline, and vice versa."
  3. （Sec. III-A）"Candidate mechanisms include container-level resource quotas, GPU time-slicing or hardware partitioning (e.g., MIG), and priority-based scheduling that preempts sensing workloads when communication demand spikes."
  4. （Sec. III-C）"the Orchestrator must verify that the target O-Cloud instance has sufficient accelerator capacity (e.g., GPU cores, memory) to host the sensing dApp alongside existing communication workloads before instantiating it, and may trigger O-Cloud scaling or workload migration when resources are insufficient."
  5. （Sec. III-C）"Local training at individual sites complements centralized training, enabling adaptation to site-specific conditions using data collected by dApps during operation."
  6. （Sec. III-C）"When performance degrades, it triggers retraining, model replacement, or reconfiguration."
  7. （Sec. IV-B）"We validate the dApp concept experimentally using a ranging dApp (dApp 3 in Figure 2) implemented on an OAI-based 5G testbed [15]. The testbed operates at 3.6 GHz with 40 MHz bandwidth in an indoor environment with rich multipath, using a single antenna at the gNB."
  8. （Sec. IV-B）"A ranging dApp co-located with the DU instead retains M successive CIR observations through the E3 interface and applies a subspace-based estimation method (e.g., MUSIC) jointly across snapshots."
  9. （Sec. V，未解挑戰）"AI-RAN coexistence poses resource-allocation challenges: sensing dApps and AI inference models compete with the communication stack for GPU cycles, memory, and I/O on shared O-Cloud infrastructure, requiring mechanisms to prevent QoS degradation."
- 該篇用到的公開 trace／資料集：無。
- 屬 A–F 哪一類：**G（不屬 A–F）**。有真 RAN 軟體（OAI）但那個實驗量的是測距精度，不是 RAN 與 AI 的資源共用；共用只出現在架構論述與未解挑戰。
- 能證明什麼／不能證明什麼：
  - 能證明：O-RAN 圈的主要作者群明文把「推論／感測 dApp 與通訊堆疊在同一份加速硬體上爭 GPU、記憶體、I/O」列為需要機制的未解問題，並點名分時、MIG、搶占為候選機制——可當「問題成立、機制選項合理」的引用。也可引用「站點本地訓練」「效能下降觸發再訓練」作為 RAN 側線上再訓練存在的敘述性依據。
  - 不能證明：任何 RAN 佔用數字、任何共用機制的效果；不能拿來支持某種「代表 RAN 佔用」的具體方式。
- 與本機舊筆記不符之處：`論文搜尋/RAN_08_2026_Polese-dApps-ISAC.md` 是抽讀（◐），寫「測試床的具體組成未讀到」「另有測試床結果未細讀」。本次全文讀完補上：OAI 5G 測試床、3.6 GHz／40 MHz／室內／gNB 單天線、測距 dApp 用子空間法、M=20 時超過 90% 估計達次公尺精度；硬體型號檔上確實沒寫。筆記的其餘內容（未解挑戰、候選機制、無共用實驗）與檔相符。
- 核對：✓全（第 1–792 行）。

---

### RANPilot（arXiv 2607.05038；ACM SIGCOMM 2026）

- 題名／作者（照檔）：RANPilot: Making AI Functionalities Robust to Dynamic O-RAN Reconfigurations／Shiming Yu†, Leming Shen†, Jianing Zhang†, Xin Li†, Xianjin Xia†, Yuanqing Zheng†, Yaxiong Xie‡（†The Hong Kong Polytechnic University；‡University at Buffalo, SUNY）。
- 年份與發表狀態（照檔）："In ACM SIGCOMM 2026 Conference (SIGCOMM '26), August 17–21, 2026, Denver, CO, USA." 檔上另印 "arXiv:2607.05038v3 [cs.NI] 23 Jul 2026"、DOI 10.1145/3789240.3829146、CC BY 4.0；附錄標明未經同儕審查。
- 硬體：**單台工作站**，Ubuntu 22.04.1 LTS，Intel Xeon E5-2620 v4（檔上寫 32 GB RAM），NVIDIA RTX 4090 一張（24 GB VRAM）；2 台 USRP X310 當 RU（Figure 11 標 10GbE）；UE 為 OnePlus 8T 與 Xiaomi 13 Pro（sysmoISIM-SJA2 卡）。編排平台（K8s 等）：檔上未寫；RIC 用 OSC RIC 框架。
- RAN 部分是什麼：**真 RAN 軟體**——開源 srsRAN（CU 與 DU，Figure 11）＋Open5GS 核網，都在同一台工作站；OSC RIC 提供 Near-RT／Non-RT RIC。哪些層在 GPU：檔上未寫（未說 srsRAN 使用 GPU）。另有一個「virtual O-RAN」——以軟體化 RAN 單元建成的 trace 驅動模擬器，用途是**合成重組態後的 KPM 訓練資料**，不是用來代表運算資源佔用。
- RAN 的負載怎麼產生：
  - 主要實驗：商用手機經空中介面連線，UE 隨機輪替影音串流、檔案下載、iperf UDP 測試；室內與室外、低／高移動性；收集超過 3,000 萬個 KPM 量測點、每點 >60 個指標，自訂 hook 每 40 ms 取一次。
  - 擴展性實驗（Sec. 6.4）：真 UE 與 ZMQ 模擬的 UE 並用，UE 數 1–8（Figure 18(b) 橫軸）。
  - cell 數：1–4 個（加 cell、shared-cell 兩 RU 接一 DU、dual-cell、四 cell 部署）；頻寬、天線數：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**——沒有任何 srsRAN／Open5GS 的 CPU 或記憶體佔用數字，也沒有量 AI 訓練對 RAN 即時性的影響。有數字的是 AI 側：KPM 擴增模型（6 層 Transformer，batch 4）在 1 小時 KPM 資料庫上預訓練約 18 分鐘，每次重組態後在 10 分鐘資料庫上續調約 3 分鐘，GPU 記憶體用量約 1.5 GB（檔上印作 "GPU VRAN consumption"）；meta augmentation 每個重組態計畫耗時 14–15 分鐘。
- AI 部分是什麼：**訓練與推論都有，且都是 RAN 用的 AI 模型**。(1) KPM 擴增 Transformer 的預訓練、meta-learning 與續調；(2) 下游模型在重組態前用合成資料調適、上線後以真 KPM 做增量訓練（selective replay）；(3) 三個用例：QoE／吞吐預測（RNN，預測未來 2 秒平均吞吐）、RL 資源配置（PRB 與換手）、異常偵測（分布學習模型）。訓練與真 RAN 是否同時在同一台機器上跑：檔上只說 RAN 堆疊在該工作站、Open5GS 在同一台工作站，並在同段給出訓練時間與 GPU 用量；**沒有明寫訓練與 RAN 同時執行，也沒有明寫訓練在這張 RTX 4090 上**（由上下文可如此理解，但屬推論，此處照實標示）。
- 共用機制：檔上只有一句設計原則——輕量的 KPM 收集做成 Near-RT RIC 的 xApp，重的資料合成與擴增模組全放 Non-RT RIC，稱為 "strict compute isolation"。**沒有描述 MIG／MPS／分時／CPU pinning 等實際隔離手段**。
- 作者描述實驗設定與其限制的逐字原句：
  1. （Sec. 5）"We implement RANPilot on the open-source srsRAN stack [78], utilizing software-defined radios (SDRs) and commercial UEs, as illustrated in Figure 11."
  2. （Sec. 5）"The UEs include OnePlus 8T and Xiaomi 13 Pro smartphones equipped with programmable SIM/USIM cards (sysmoISIM-SJA2 [81])."
  3. （Sec. 5）"The RAN stack is hosted on a workstation running Ubuntu 22.04.1 LTS, equipped with an Intel Xeon(R) E5-2620 v4 CPU (32 GB RAM) and an NVIDIA RTX 4090 GPU (24 GB VRAM). Two USRP X310 SDRs serve as the RUs."
  4. （Sec. 5）"We deploy Open5GS [67] on the same workstation to provide core network functionality."
  5. （Sec. 5）"Pre-training the KPM augmentation model on a 1-hour KPM database takes approximately 18 minutes, and continually tuning it on a 10-minute KPM database after each reconfiguration takes around 3 minutes. The GPU VRAN consumption is roughly 1.5 GB."
  6. （Sec. 5）"RANPilot enforces strict compute isolation to protect time-sensitive control loops in O-RAN operation. Only the lightweight KPM collection module is implemented as an xApp within the Near-RT RIC, while the heavy data synthesis and augmentation modules are deployed entirely in the Non-RT RIC."
  7. （Sec. 5）"we integrate custom hooks [24] into the stack to capture more granular and informative KPMs every 40 ms."
  8. （Sec. 6.1）"We collect over 30 million KPM measurement points in our testbed, each point includes >60 metrics with details shown in Table 3."
  9. （Sec. 6.1）"All results presented in this section are based on real-world KPM traces and over-the-air experiments."
  10. （Sec. 6.2）"In these experiments, the UEs randomly alternate traffic loads between video streaming, file downloads, and iperf UDP tests to generate realistic, dynamic workloads."
  11. （Sec. 6.4）"To evaluate sensitivity to UE scale, we conduct experiments using both real UEs and ZMQ-emulated UEs with varying UE counts."
  12. （Sec. 4.2.2）"The virtual O-RAN is a trace-driven emulator built from softwarized RAN units."
  13. （Sec. 7，範圍）"our system evaluation is grounded on a typical O-RAN base station mirroring this cell settings."
  14. （Sec. 7，限制）"RANPilot abstracts PHY changes into signal strength variations using a simplified wireless channel model."
  - 其他作者承認的限制（Sec. 7，轉述）：種子 KPM 不具代表性時（在未服務區新設 RU、極端空間變化）合成資料失真（Figure 12(f)）；只處理營運商計畫內的重組態，不處理非計畫變動；仍需人工經 API 提供重組態計畫；針對單一基地台（1–4 cell），非全市同步佈建。
- 該篇用到的公開 trace／資料集：無公開資料集；KPM 是作者自己在測試床收集的（Table 3 列出 srsRAN 的 KPM 欄位：E2 訂閱 14 項＋hook 取得的其餘項）。是否釋出：檔上未寫。
- 屬 A–F 哪一類：**A（弱）／G**。屬 A 的理由：真 RAN 軟體堆疊（srsRAN＋Open5GS）＋真射頻（USRP X310）＋商用 UE，與帶 GPU 的 AI 工作負載在同一台工作站。標「弱」並同時標 G 的理由：論文主題是模型調適，不是資源共用；沒有量 RAN 佔用、沒有量 AI 對 RAN 的干擾、沒有說 RAN 用 GPU，「同機同卡」中的「同卡」不成立（srsRAN 未見使用 GPU）。其 virtual O-RAN 雖是 trace 驅動模擬器，但重播的是 KPM 而非資源佔用序列，不屬 C。
- 能證明什麼／不能證明什麼：
  - 能證明：(1) SIGCOMM 等級的論文把「真 srsRAN＋核網＋RIC」與「RAN 用模型的訓練／再訓練／推論」放在**單台工作站（單張消費級 GPU）**上做完全部實驗——我們單機的規模不是特例；(2) RAN 用模型的線上再訓練是真實需求，且有時間量級：重組態後持續學習要 20–29 分鐘才回到 95% 最佳效能，每次重組態後續調約 3 分鐘、GPU 記憶體約 1.5 GB；(3) 負載來源可用「商用 UE 的影音／下載／iperf」加「ZMQ 模擬 UE」補數量；(4) 把重運算放 Non-RT RIC、只留輕量模組在 Near-RT RIC，是文中明講的隔離原則。
  - 不能證明：RAN 元件佔多少 CPU／GPU（完全沒量）；訓練與 RAN 同機時 RAN 不受影響（沒有驗證）；任何 GPU 共用機制的行為。不能拿來支持「以某種方式代表 RAN 佔用」的具體數字。
- 與本機舊筆記不符之處：`論文搜尋/` 下沒有 RANPilot 的專篇筆記；`方法計畫討論/02_RAN模型重訓頻率與觸發_文獻.md` 中引用的數字（持續學習 29／20 分鐘、每次重組態後調整約 3 分鐘、RTX 4090）與檔相符。
- 核對：✓全（第 1–3067 行，含參考文獻與附錄 A.1–A.7）。

---

### 跨篇小結（僅就這 6 篇，本次讀到的範圍內）

1. 這 6 篇中**沒有任何一篇量測真 RAN 軟體的運算資源佔用**。把 RAN 佔用放進評估的只有 C2AIR（廠商產品簡介換算的每 cell SM 數）與 HAF（合成請求的工作量參數，數值未公布）；兩者都是模型／模擬。
2. C2AIR 是這批裡唯一逐項交代 RAN 佔用數字出處的：Aerial SDK 23-1 product brief → 每 cell 9／18 SM；Beaver timing model → 8／16／20 cell 的 15.8／32.5／41.2 SM；SoftBank 新聞稿 → 每 GH200 20 cell。這些都是二手換算，作者自己也說尾巴分布「must be measured rather than assumed」。
3. 有真 RAN 軟體的三篇（ScalO-RAN、Polese、RANPilot）都把 RAN 當資料來源或功能驗證對象，而非資源佔用者；ScalO-RAN 更是明文把 AI 應用放專用伺服器以避開共用。
4. 訓練負載只在 RANPilot 真的跑（且是 RAN 用模型的再訓練），其餘 5 篇的被編排負載都是推論；Bensalem 與 Polese 只把訓練當外部事件或架構元素。
5. 共用機制：C2AIR＝MIG（模型內）；HAF＝連續容量地板（模型內）；Polese＝只列候選；其餘無。本次讀到的範圍內未見使用 MPS 的。


---

# 附錄 D（原始紀錄 rec_R4.md）

## H2 研讀紀錄 — 讀者 R4（7 篇）

- 讀法：7 篇皆以 Read 讀完 `txt/<編號>.txt` 全部行數（含參考文獻、作者簡介）。圖只讀到圖說與被抽出的座標文字，圖形本身未看。
- 引文：本檔所有英文引句都收在 `rec_R4.quotes.json`，以 `verify.py` 比對 `txt/`，結果 **PASS 101/101**。
- 類別代號依 `_讀者指示.md`（A–F；G＝不屬 A–F）。
- 總結一句：這 7 篇**沒有任何一篇量測或設定「RAN 佔了多少運算資源」，也沒有任何一篇讓 RAN 軟體與 AI 工作負載共用同一張 GPU**。出現 GPU 的三篇（Fed. Neuroevolution、Talosi、MX-AI）都沒寫 RAN 用到 GPU；RAN 一律是 CPU 軟體堆疊（srsRAN／OAI）。

---

### Fed. Neuroevolution／F-ONRL（arXiv 2506.12812）

- 題名／作者（照檔）：Federated Neuroevolution O-RAN: Enhancing the Robustness of Deep Reinforcement Learning xApps／Mohammadreza Kouchaki, Aly Sabri Abdalla, Vuk Marojevic（Mississippi State University）
- 年份與發表狀態：檔上未見 arXiv 戳記行與任何刊登註記（文字檔第一行只有頁碼「1」）；年份檔上未寫（參考文獻最晚為 2024）。只能寫「檔上無刊登註記；編號 2506.12812 來自檔名」。
- 硬體：Sec. III-A "We use an Intel Xeon server, 256 GB DDR5 RAM, and a dual NVIDIA RTX A6000 GPU."；另一句 "The srsRAN software Version 21.10 runs on Ubuntu 20.04 LTS with Docker Engine Version 24.0 on a commercial off-the-shelf computer."。兩句相鄰，但**檔上沒有明寫「COTS computer」與「Xeon server」是否同一台**，也沒寫 Xeon 型號、核數。編排：Kubernetes（near-RT RIC 以 K8s 部署，xApp 各自一個 pod）＋Docker。
- RAN 部分是什麼：srsRAN 21.10（gNB/eNB 型態檔上未細分）＋srsUE，OAIC 平台的 O-RAN SC E-Release near-RT RIC、E2。全部為 CPU 軟體；**檔上沒有任何一句說 RAN 或 xApp 用到 GPU**（A6000 只出現在硬體清單）。
- RAN 的負載怎麼產生：無射頻。"Instead of SDR hardware, we employ Zero Message Queue (ZMQ) for message passing between the srsrRAN and the srsUE software."。UE 為 srsUE 模擬 UE：單 E2 node 13 個 active UE（"NE-DQN, is deployed as a single-agent DQN model to manage a single E2 node with 13 active UEs."）；MARL 為 2 個 E2 node 共 28 UE（"Lastly, the MARL model is deployed to manage two E2 nodes serving a total of 28 UEs."）。Table I：Max Downlink Traffic per UE 1 Mbps、Bandwidth 10 MHz。流量產生工具檔上未寫；通道／CQI 等為設定值："Key parameters, such as channel quality indicator (CQI), data rates, and user distribution, are modeled based on standard 5G benchmarks to ensure consistency with real-world deployments."。無公開 trace。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**。沒有 srsRAN 的 CPU／記憶體用量，也沒有 pod 的 request/limit 數字。唯一與資源有關的量是 Table I 的動作時間：DRL action 10–40 ms／episode、NE action 120 ms–1 s／episode。
- AI 部分是什麼：RAN 用的 AI（near-RT RIC xApp，做 traffic steering／資源分配）。DRL xApp（DQN、A2C、MARL）線上與 RAN 互動（推論＋梯度更新）；另一個 NE xApp 以基因演算法演化 DRL 的 DNN 權重（屬「訓練／權重調整」，非梯度）。兩者與 srsRAN 同時運作（DRL xApp 持續控制、NE xApp 被觸發時並行）。是否同機：未明寫（見硬體欄）。是否用 GPU：檔上未寫。
- 共用機制：K8s pod 級的專用資源（非 GPU 共用機制）。"F-ONRL leverages the K8s platform's containerization and a custom resource definition (CRD) to allocate dedicated resources to each DRL and NE agent."；NE agent 會 "queries the K8s API and CRD to gain knowledge of resource requests, limits, and the current near-RT RIC's K8s cluster utilization" 以縮放 GA 參數（Scaling Factor 0–1）。但實驗把該因子固定為 1（見下）。MIG／MPS／CPU pinning：檔上未寫。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. III-C："Setting the Scaling Factor to 1 in these experiments assumes sufficient resources are available to fully exploit the GA configurations for optimization."（＝資源感知機制在實驗中沒有被實際壓到）
  - Sec. III-E："However, because the F-ONRL framework deploys the NE and DRL agents in separate K8s pods with dedicated computational resources, the DRL action times remain consistent"
  - Sec. III-E："In these experiments we assume the worst case scenario, where the GA triggers when the reward drops to zero."
  - Sec. II-A："In the current version of our solution, the NE xApp sequentially handles optimization requests"
  - Sec. V："While the presented F-ONRL model incurs more computing than traditional DRL-based xApp solutions, its performance benefits overweigh the overhead."
- 公開 trace／資料集：無。程式 "will be available through the OAIC repository"（https://github.com/openaicellular）。
- 屬 A–F 哪一類：**G（接近 A 的無射頻、純 CPU 變體）**。真 RAN 軟體（srsRAN＋ZMQ）在跑，但 RAN 沒有用 GPU、RAN 資源佔用未量測；AI 之間以 K8s pod 專用資源隔離，可勉強算 F 的「CPU 側靜態切分」，但被切分的是兩個 xApp，不是 RAN 與 AI。
- 能證明什麼／不能證明什麼：
  - 能：有研究在「無射頻、srsRAN＋ZMQ＋K8s RIC、256 GB／2×A6000 的單一伺服器級主機」上做 RAN 用模型的線上權重調整，並以「分 pod、專用資源」讓訓練型工作不干擾控制型工作（指標＝DRL action time 不變）。硬體級距與我們相近。
  - 不能：不能證明 RAN 佔多少 CPU/GPU；不能證明 GPU 被共用（GPU 用途未寫）；資源感知縮放在實驗中固定為 1，沒有資源不足情境的數據。
- 與本機舊筆記不符之處：舊筆記（附錄二）把本篇寫成「2×A6000＋Kubernetes，無射頻」相符；但要注意原文沒有明說 srsRAN 所在的 "commercial off-the-shelf computer" 與 Xeon server 是同一台，也沒說 GPU 有被使用，舊筆記若寫成「同機」屬推測。
- 核對：✓全

---

### xSlice（arXiv 2509.14343v2）

- 題名／作者（照檔）：Near-Real-Time Resource Slicing for QoS Optimization in 5G O-RAN using Deep Reinforcement Learning／Peihao Yan, Jie Lu, Huacheng Zeng, Y. Thomas Hou
- 年份與發表狀態：每頁頁首印 "PUBLISHED IN IEEE TRANSACTIONS ON NETWORKING"；arXiv 戳記 "arXiv:2509.14343v2 [eess.SY] 12 Jan 2026"。卷期頁碼檔上未寫。
- 硬體：Table III "Intel(R) Core(TM) i9-14900K Core 24 (4x)"——4 台伺服器。"We implement the O-RAN system using 4 servers for"（跨頁，接續於）"O-DU, O-CU, Near-RT RIC, and 5G Core. Specific parameter settings are detailed in Table III."。RU：USRP N310（"The O-RU is set up on the USRP N310 device, supporting 4x4 MIMO configurations."），外部時鐘 GPSDO CDA-2990，Netgear GS308v3 交換器。**GPU：全文未出現**。RAM：檔上未寫。編排：檔上未寫（未提 Kubernetes／Docker）。
- RAN 部分是什麼：OAI 5G RAN（改寫下行排程器與 slicing 的 E2 介面，"We use OAI [23], [65] 5G RAN for our experiments. However, OAI does not support slicing."）、OAI CN5G（擴充）、FlexRIC（"We use Mosaic5g Flexric [66], [67] as our Near-RT RIC."）。全在 CPU；O-DU、O-CU、RIC、核網各一台伺服器（依上句的列舉；哪台對哪個功能未逐一寫明）。
- RAN 的負載怎麼產生：真 OTA、真手機。"The testbed also includes 10 smartphones from OnePlus, Google Pixel, Motorola, and Samsung Galaxy"；1 個 gNB、TDD n78、中心頻率 3319.68 MHz、SCS 30 kHz、4x4 MIMO；**頻寬（MHz／PRB 數）檔上未寫**。流量：由核網端以 iperf 向手機灌下行（"We implement this traffic session from the gNB to a smartphone using the iperf command."），三種情境：light 20–80 Mbps、medium 80–160 Mbps、intensive 160–210 Mbps（內文另一處寫 160–220 Mbps，檔上兩處不一致）／每支手機。例："In this case, the 5G core network generates light traffic ranging from 20 Mbps to 80 Mbps to each of the 10 smartphones."。另有 YouTube／Zoom 的需求觀察（Fig. 2，僅作動機）。無公開 trace。合法性："The n78 band was used for this project under an FCC Experimental License with Call Sign #WA3XEP."
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**（無 DU/CU 的 CPU 使用率、核數配置）。
- AI 部分是什麼：RAN 用的 AI（near-RT RIC xApp，PPO actor-critic＋GCN，決定各 slice 的 PRB 比例）。**推論與線上訓練同時進行**，且對象就是正在服務真手機的 RAN："The Actor-Critic algorithm of the DRL agent is integrated into the PPO framework, supporting online training."；"As the agent continuously interacts with the environment, it updates its policy in real-time"。訓練分 warm-up（預訓練）＋online-learning 兩步。模型很小（actor/critic 四層 MLP，hidden 32；GCN 3 層、embedding 12）。訓練與 RAN 是否同機：xApp 在 Near-RT RIC（四台之一），與 O-DU 不同機；用 CPU 還是 GPU 檔上未寫。
- 共用機制：無（硬體層）。軟體層把工作拆成兩個行程：Monitor xApp（取 KPM、下發策略）與 AI-model xApp（"The AI-model xApp primarily focuses on model training and online learning."），理由是讓策略能即時下發，不是資源隔離。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. II："most existing learning-based xApps rely on offline training, and little progress has been made on online training for xApps in Near-RT RIC"
  - Sec. VII-F："As shown in Fig. 22, the resource slicing decision is completed within 4 ms in nearly all cases"
  - Sec. VII-D："Increasing the hidden layer size further may enhance convergence speed, but it will also increase computational load."
  - Sec. VI-A：上列 4 台伺服器、N310、10 支手機三句。
  - 本文沒有 Limitations 小節；作者未自陳限制（除「OAI 不支援 slicing 所以改寫」外）。
- 公開 trace／資料集：無。原始碼 https://github.com/xslice-5G/code 。
- 屬 A–F 哪一類：**G**。真 RAN（OAI＋USRP＋真手機）確實在跑，但 RAN 與 AI 分在不同伺服器、無 GPU、無資源佔用量測——不是「RAN 佔用與 AI 共用運算資源」的實驗。
- 能證明什麼／不能證明什麼：
  - 能：RAN 用模型的「線上訓練與推論同時存在」有期刊級先例（真 OTA、10 支手機），且作者自己說線上訓練在 Near-RT RIC 很少有人做；推論 4 ms 內。負載用「iperf＋三檔流量區間」是可引用的負載設定方式。
  - 不能：不能支持任何「RAN 佔多少算力」或「GPU 共用」的說法；模型極小、未提 GPU，不能拿來說 RAN 模型訓練需要 GPU。
- 與本機舊筆記不符之處：舊筆記 RAN_14 核對程度是 ◐（只讀部分）；本次全文讀完，補上：(1) 伺服器是 4 台 i9-14900K、各功能分機；(2) 頻寬未寫；(3) intensive 流量區間檔上自相矛盾（160–210 vs 160–220 Mbps）；(4) Table V 說「four policies」但表內有 6 列；(5) 全文無 GPU 字樣（與舊筆記「無 GPU」相符，但準確說法是「未提」）。
- 核對：✓全

---

### REAL（arXiv 2502.00715v1）

- 題名／作者（照檔）：REAL: Reinforcement Learning-Enabled xApps for Experimental Closed-Loop Optimization in O-RAN with OSC RIC and srsRAN／Ryan Barker, Alireza Ebrahimi Dorcheh, Tolunay Seyfi, Fatemeh Afghah（Clemson University）
- 年份與發表狀態：檔上只見 "arXiv:2502.00715v1 [cs.NI] 2 Feb 2025"，無刊登註記。
- 硬體：單台 PC。Sec. IV-B "We run our environment via virtualization on a 24-core, 32-thread Intel(R) Core(TM) i9-14900K CPU."。GPU、RAM：檔上未寫。編排：Open5GS 以 Docker 化服務；OSC RIC（其 K8s 細節檔上未寫）；「via virtualization」的具體形式未寫。
- RAN 部分是什麼：srsRAN gNB（CU＋DU 合一，5G SA）、srsUE、Open5GS、OSC near-RT RIC、E2；GNU Radio 區塊插在 srsUE 與 srsGNB 的 ZeroMQ 串流之間做通道（FSPL、單 tap 衰落、AWGN、Doppler）。全 CPU、**全部在同一台 PC**（作者稱 "one PC"）。
- RAN 的負載怎麼產生：無射頻、模擬 UE（srsUE）＋合成流量。最多 12 UE（URLLC/eMBB/mMTC 各 4），但 "In total, the deployment accommodates up to 12 UEs, though only three transmit actively at any given time to avoid ZeroMQ saturation."。流量為 Table I 的合成產生參數（URLLC：2 Hz、10^5–3×10^5 B；eMBB：bit rate 2×10^5–4×10^5；mMTC：4 Hz、25×10^3–60×10^3 B）；產生工具名稱檔上未寫。頻寬／PRB 數檔上未寫。通道：GNU Radio，距離 0.5–2 km 隨機、URLLC 40 km/h。
- RAN 佔多少資源、怎麼量或怎麼設定：沒有 CPU 使用率數字。唯一的量化上限是吞吐面的飽和點："Extensive testing shows that an unsaturated channel in this environment supports a total of 28 Mbps across all UEs."；"However, when more than three UEs transmit simultaneously, the channel saturates, leading to substantial performance degradation and system instability."。成因歸於 ZeroMQ："ZeroMQ, being CPU-bounded and operating as a lightweight TCP/IP-based point-to-point transport layer, manages inter-process communication between srsGNB and each simulated srsUE."；並說 "It is worth noting that more CPU cores would likely improve performance."
- AI 部分是什麼：RAN 用的 AI（PPO xApp 做 slice 級 PRB 分配；對照 DQN 與四個基線）。**線上訓練**，與 srsRAN 同時執行："In this approach, the RL agent interacts directly with the srsRAN simulator during training, receiving immediate rewards based on its resource allocation decisions."。兩階段：預訓練用先前量到的吞吐表、不跑流量（"The first phase is the pre-training phase which utilizes the channel throughput we accomplished during our experiments with different number if PRBs in the simulator, rather than simulating the traffic."），再接線上訓練。網路結構大小、是否用 GPU：檔上未寫。訓練與 RAN 同機：依「one PC」的敘述為同一台（原句是 "the limited computational resources on one PC would propose a limitation"，放在談 RL 方法的段落）；但沒有逐一列出哪些元件在該 PC 上。
- 共用機制：無（未提 pinning、cgroup、MIG/MPS）。因應 CPU 瓶頸的做法是**降低負載**（每次只讓 3 個 UE 傳、分批輪替、PRACH 隨機延遲），不是資源隔離。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. VII："One key limitation is the high computational demand of PPO, particularly in online training scenarios where policies must dynamically adapt to real-time network variations."
  - Sec. VII："Additionally the constraints imposed by not using SDRs particularly in handling increased numbers of UEs due to ZeroMQ."
  - Sec. V-C："However, this approach comes with a significant computational cost."
  - Sec. III-B："The channel modeling is implemented using GNU Radio, which communicates with srsUE and srsGNB via ZeroMQ streams for seamless data exchange."
  - 以及上列 Sec. IV-B 各句。
- 公開 trace／資料集：無。
- 屬 A–F 哪一類：**G（A 的無射頻、純 CPU 變體）**。真 RAN 軟體與線上訓練同機並行，是本批中最接近「RAN 與 AI 訓練共用一台主機的運算資源」的一篇，但共用的是 CPU、沒有 GPU、沒有量測各自佔用。
- 能證明什麼／不能證明什麼：
  - 能：(1)「單台 24 核 PC 同時承載 srsRAN＋模擬 UE＋RIC＋線上 RL 訓練」會撞到運算上限，作者自陳這是限制；(2) 無射頻時 UE 模擬與 ZeroMQ 本身就吃 CPU，3 個同時傳輸的 UE／28 Mbps 即飽和——這是「純軟體 RAN 佔用不可忽略」的一個具體（但屬吞吐面）數字；(3) 線上訓練計算成本高是作者原話。
  - 不能：沒有 CPU%、核數分配、訓練耗時等數字；飽和原因作者歸於 ZeroMQ 而非基頻運算，不能引伸成「DU 基頻需要 N 核」；無 GPU。
- 與本機舊筆記不符之處：舊筆記（附錄二）寫「單台 PC 承載 RIC＋srsRAN＋線上強化學習訓練」——方向相符，但原文只說 "We run our environment via virtualization on…" 與 "one PC"，沒有逐項列出同機元件，引用時宜用原句。舊筆記「對模擬器訓練」相符（作者自稱 srsRAN simulator）。
- 核對：✓全

---

### Obiuwevwi 等（arXiv 2607.01583v2）

- 題名／作者（照檔）：Enabling Real-Time AI in O-RAN: Deploying and Measuring AI Inside a Near-RT RIC xApp／Lawrence Obiuwevwi, Krzysztof J. Rechowicz, Sampath Jayarathna, Safdar Hussain Bouk, Fahmida Afrin, C. Nicolas Barati, Neda Moghim, Valentina Nannou, Muhammad Enayetur Rahman, Sachin Shetty（Old Dominion University）
- 年份與發表狀態：檔上只見 "arXiv:2607.01583v2 [cs.NI] 7 Jul 2026"，無刊登註記。
- 硬體：單台 commodity workstation。Sec. IV-A "All experiments used a commodity workstation (Ubuntu 22.04, Intel Core i7-11th Gen, 32 GB RAM) running OAI CN5G, two OAI gNB instances (RFsim, Band 78, 106 PRBs), two OAI UEs, and the FlexRIC Near-RT RIC, coordinated via RIC Workbench."。GPU：全文未提。核數：未寫。編排：CN5G 用 Docker Compose；其餘由作者自製的 RIC Workbench（單一 C 執行檔）啟停。無 Kubernetes。
- RAN 部分是什麼：OAI CN5G（AMF/SMF/UPF）、2 個 OAI gNB（RFsim 模式）、2 個 OAI UE（RFsim）、FlexRIC。全 CPU、**全部與 AI 推論同機**。
- RAN 的負載怎麼產生：無射頻（OAI RF simulator）、模擬 UE（OAI UE）、流量產生器 iperf3："Latency measurements were collected over 10-minute runs per model; iperf3 traffic (10 Mbps DL per UE) provided representative load."。2 cell、Band 78、106 PRB（頻寬 MHz 與 SCS 檔上未寫）、天線數未寫。xApp 每秒處理約 1,000 筆 indication。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫** RAN 的 CPU／記憶體佔用，也沒有 pinning。只有間接證據：端到端服務延遲 0.5–4 ms、<0.5% 的 indication 出現 >100 ms 尖峰，作者歸因為 "are attributed to OS scheduling preemptions during Docker container garbage collection, not model computation, and would be substantially reduced by a PREEMPT RT kernel with CPU isolation."——即同機共用 CPU、未隔離時的排程干擾。
- AI 部分是什麼：RAN 用的 AI（near-RT RIC xApp 內的網路狀態四分類）。**只有推論在線上**：邏輯迴歸與兩層 MLP（32 units）匯出成 C 陣列編進 xApp；推論 1–5 µs／10–25 µs，CPU。訓練是離線："Both models are trained offline in Python (scikit-learn/NumPy)"，資料是合成的（"This dataset is synthetic and rule-structured."），**訓練沒有與 RAN 同時進行**（訓練在哪台機器檔上未寫）。注意：模型是用合成資料訓練的，線上只驗證「嵌入與延遲」。
- 共用機制：無。作者把 CPU isolation／PREEMPT_RT 列為「可改善」而非已採用。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. III-E："The RIC operates with live OAI gNB instances in RF simulation mode; results characterize AI inference feasibility within the Near-RT RIC software path, not production end-to-end latency."
  - Sec. VI："Experiments used RF simulation on a single workstation with few gNBs and UEs; over-the-air propagation, dense deployments, and heterogeneous hardware introduce dynamics not captured here."
  - Sec. VI："Both models were trained on a structured synthetic dataset that does not incorporate live traffic, real channel dynamics, or observed RAN failure modes"
  - Sec. VI："The xApp classifies state but does not issue live control actions"；"Multi-xApp coordination not addressed."
  - Sec. V-A："End-to-end latency is dominated by the E2 message path (kernel scheduling, socket I/O, FlexRIC callback dispatch), not by the model."
  - Sec. IV-E："These measurements thus represent a conservative upper bound under commodity OS conditions."
  - 另：Fig. 8 左圖的「end-to-end loop latency」圖說用字是 projected（含 action dispatch 的部分是推估，因為沒有實際下控制）。
- 公開 trace／資料集：無公開 trace。合成資料集 32,000 筆（每類 8,000；80/20 切分；高斯雜訊 σ=15–30 µs），連結檔上未給；RIC Workbench 稱已釋出但檔上無網址。
- 屬 A–F 哪一類：**G（A 的無射頻、純 CPU 變體；只有推論）**。真 RAN 軟體（OAI RFsim）與 AI 推論同機、共用 CPU，但無 GPU、無佔用量測、無訓練並存。
- 能證明什麼／不能證明什麼：
  - 能：(1)「單台工作站、OAI RFsim＋OAI UE＋iperf3 10 Mbps／UE」是被用來代表 RAN 側負載的一種現成做法（我們主機無射頻，這個組態可照搬）；(2) 同機未隔離時會有 OS 排程造成的 >100 ms 尾端尖峰（<0.5%），作者主張 CPU isolation 可改善——可作為「RAN 與其他負載同機需要隔離」的旁證；(3) 小模型推論不是瓶頸、不需 GPU（這是對我們「需要 GPU」主張的反例，需界定範圍）。
  - 不能：不能證明 RAN 佔多少資源；無 GPU；無訓練並存；規模 2 cell／2 UE。
- 與本機舊筆記不符之處：舊筆記 RAN_06 與附錄二的摘述與原文相符（單機、RFsim、合成資料）。補充一點：舊筆記若把端到端閉環延遲當量測值，需注意 Fig. 8 用字為 projected。
- 核對：✓全

---

### ColO-RAN（arXiv 2112.09559v2）

- 題名／作者（照檔）：ColO-RAN: Developing Machine Learning-based xApps for Open RAN Closed-loop Control on Programmable Experimental Platforms／Michele Polese, Leonardo Bonati, Salvatore D'Oro, Stefano Basagni, Tommaso Melodia（Northeastern University）
- 年份與發表狀態：檔首印 "This work has been submitted to the IEEE for possible publication."；戳記 "arXiv:2112.09559v2 [cs.NI] 12 Jan 2022"。（其他篇的參考文獻把它列為 IEEE TMC vol. 22 no. 10, 2023，但那不是本檔所印。）
- 硬體：Colosseum 模擬器。"Colosseum includes 256 USRP X310 SDRs."（一半給使用者、一半屬 MCHEM，64 顆 Virtex-7 FPGA）；超過 170 台伺服器。SMO 側："The SMO (left) features three compute nodes to train large ML models, 64 Terabyte of storage for models and datasets, and the xApp catalogue."；Fig. 2 標籤 "2x NVIDIA DGX A100" 與「SuperMicro server w NVIDIA V100」。SRN 伺服器（跑基地台與 RIC 的 bare-metal 機）的 CPU／RAM：檔上未寫。編排：LXC 容器（內含 Docker），刻意不用 Kubernetes。Arena：1 個 SDR 基地台＋3 支商用手機（硬體細節未寫）。
- RAN 部分是什麼：SCOPE（srsRAN/srsLTE 的擴充，CU＋DU 合一，LTE 協定棧，PHY–RRC 全在 CPU）跑在 Colosseum SRN 上，射頻前端 USRP X310；near-RT RIC 為 OSC Bronze 的精簡版，放在另一個 SRN 的 LXC（"It is implemented as a standalone Linux Container (LXC) that can be deployed on a Colosseum SRN."）。原句："These nodes run the publicly available SCOPE framework [9], which extends srsRAN [19] with open interfaces for runtime reconfiguration of base station parameters and automatic collection of relevant KPMs."
- RAN 的負載怎麼產生（分設定寫）：
  - **設定 1：Colosseum 大規模資料蒐集＋離線訓練＋線上推論**。7 個基地台、42 個 UE（每站每 slice 2 UE；"We instantiated a softwarized cellular network with 7 base stations through the SCOPE framework."）；10 MHz（50 PRB）、DL 0.98 GHz／UL 1.02 GHz。射頻為真 SDR＋硬體通道模擬（MCHEM），場景仿羅馬市區、站點取自 OpenCelliD（"The large-scale RF scenario mimics a real-world cellular deployment in downtown Rome, Italy, with the positions of the base stations derived from the OpenCelliD database [26]."）。流量由流量產生器產生（"Colosseum also features a user-controlled source Traffic Generator (TGEN), based on MGEN [17]"）：slice-based（"In slice-based traffic, users are distributed among different traffic profiles (4 Mbit/s constant bitrate traffic to eMBB users, and 44.6 kbit/s and 89.3 kbit/s Poisson traffic to MTC and URLLC, respectively)."）與 uniform（每 UE 1.5 Mbit/s）。產出資料集："In our data collection campaign, we gathered 3.4 GB of data, for a total of more than 73 hours of experiments."
  - **設定 2：Colosseum 線上訓練（online-training xApp）**。把離線預訓練的模型放到 1 個 ColO-RAN 基地台上，改用 uniform 流量繼續做線上探索訓練。
  - **設定 3：Arena 空口線上訓練**。"perform training with one SDR base station and three smartphones"，LTE band 7、每站 3 UE。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**（無基地台或 RIC 的 CPU/GPU 佔用）。
- AI 部分是什麼：RAN 用的 AI（三個 xApp：sched-slicing、sched、online-training；PPO，actor/critic 各 5 層×30 神經元；autoencoder 256-128-32-3；TensorFlow 2.4＋TF-Agents）。
  - 離線訓練在 SMO 側的 DGX／V100 節點上做，與 RAN 分機、不同時（"Following O-RAN specifications, training is performed offline on the dataset."）。
  - 線上推論：xApp 在 RIC 容器（Colosseum SRN），與基地台不同 SRN。
  - 線上訓練：由 online-training xApp 在 RIC 內進行，與 live RAN 同時、但與基地台不同機；是否用 GPU 檔上未寫。作者自己說這不合 O-RAN 建議："While this is not recommended by O-RAN [5], it specializes the trained model to the specific deployment."
- 共用機制：無。RAN 與 AI 以「不同 SRN／不同節點」實體分開；線上訓練的代價被表述為 **RAN 效能（探索動作造成吞吐下降）**，不是運算資源競爭。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. 6："Because of this, the Colosseum DGX supports the simultaneous exploration of 45 network configurations. Instead, online training can explore one configuration at a time, leading to a higher wall-clock time."
  - Sec. 6："Therefore, performing online training on a production RAN may be something a telecom operator cannot afford, as it may temporarily lead to disservices or reduced quality of service for the end users."
  - Sec. 3.2："The OSC near-real-time RIC was adapted into a minimal version, which does not require a Kubernetes cluster, and can fit in a lightweight LXC container."
  - Sec. 1："ColO-RAN and the dataset created for this paper will be open-sourced and made publicly available to the research community."
  - 另（轉述）：Sec. 6 Summary 提出未來需要「能依營運者需求在訓練與推論／控制之間交替的排程演算法」——與我們題目直接相關，但作者指的是 RAN 效能面的交替，不是 GPU。
- 公開 trace／資料集：ColO-RAN 資料集（3.4 GB、73+ 小時、30+ 種 KPM；7 站 42 UE）。本檔只承諾會釋出，**檔上沒有印出資料集網址**。場景站點來源 OpenCelliD（https://opencellid.org）；流量產生器 MGEN（https://tinyurl.com/beexe8yc）。
- 屬 A–F 哪一類：**G**。RAN 是真軟體＋真 SDR＋通道模擬器，但 RAN 與 AI 訓練／推論不同機，無共用、無佔用量測。對我們有用的是它的**資料集可當 C 類（重播）或負載形狀的來源**，以及「TGEN 的 CBR／Poisson 流量樣態」可當合成樣態的出處。
- 能證明什麼／不能證明什麼：
  - 能：(1) RAN 模型「線上訓練對 live RAN」有先例，且作者明說有代價與需要訓練／推論交替排程；(2) 負載可用「slice-based CBR 4 Mbit/s＋Poisson 44.6／89.3 kbit/s」與「uniform 1.5 Mbit/s」這種明列的合成樣態；(3) 離線訓練用 DGX A100 級 GPU、可並行 45 個環境，線上只能一次一個。
  - 不能：不能支持任何 RAN 運算佔用數字；不能支持 RAN 與 AI 同機／同卡；KPM 資料集是無線面指標（吞吐、buffer、PRB…），不是 CPU/GPU 佔用序列，拿來「重播 RAN 佔用」需要自行另立對應關係，原文不提供。
- 與本機舊筆記不符之處：舊筆記（附錄二）「2× DGX A100＋V100 伺服器；無 K8s（LXC）；SMO 側離線訓練；基頻在 Colosseum SRN」相符。補充：線上訓練是在 RIC 側 xApp 內做的（非 DGX），硬體未寫。
- 核對：✓全

---

### Talosi 等（arXiv 2603.13567v1）

- 題名／作者（照檔）：End-to-End O-RAN Testbed for Edge-AI-Enabled 5G/6G Connected Industrial Robotics／Sasa Talosi, Vladimir Vincan, Srdjan Sobot, Goran Martic, Vladimir Morosev, Vukan Ninkovic, Dragisa Miskovic, Dejan Vukobratovic（University of Novi Sad；The Institute for Artificial Intelligence Research and Development of Serbia）
- 年份與發表狀態：檔上只見 "arXiv:2603.13567v1 [cs.RO] 13 Mar 2026"，無刊登註記。
- 硬體：RAN 側 "Four Quanta D51B-1U servers, each with two Intel Xeon E5-2600 v3 processors, 32 GB of RAM, and a 500 GB hard drive, are used in the testbed."，Cisco N5K-C56128P 交換器、10G SFP+ DAC、三個 VLAN。AI 側 "All perception inference, data processing, and trajectory generation run on two workstations used for model training and testing. The workstations are equipped with an NVIDIA RTX 4070 GPU"（Control server 與 Remote server；每台幾張、CPU/RAM 未寫）。編排：檔上未寫（提到 MEC platform，但無 K8s 等細節）。
- RAN 部分是什麼：srsRAN Project，split 8（"O-DU interfaces to standard software defined radios (SDR) as radio units via fronthaul (FH) - functional split 8 interface."）。逐機配置："In particular, ran1 hosts the srsRAN DU [23] set up for TDD operation at 3825 MHz, 2×2 MIMO, and 20 MHz channel bandwidth; ran2 hosts the matching srsRAN CU [23]; and ran3 hosts the Open5GS-based 5G core [24]."；"FlexRIC is deployed on ran4 and instantiated on VLAN13"。全 CPU；RAN 伺服器無 GPU 記載。
- RAN 的負載怎麼產生：真射頻、真 UE。"On the radio side, a National Instruments USRP B210 with 4 antennas is directly connected to ran1 via USB 3.0."；"We use two commercial 5G UE kits (Quectel RMU500-EK) based on the RM500Q-GL modem."。1 cell、20 MHz、DL 2x2／UL 單天線。規劃中的應用負載是 3D 相機點雲上行（原始 30 MB／frame、5 FPS≈1.2 Gbps；壓縮後 120–240 Mbps），但**本文尚未實跑該應用流量**；實測只有吞吐與延遲樣本，產生吞吐的工具檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**。
- AI 部分是什麼：**不是 RAN 用的 AI**，是應用層的邊緣 AI（機器人視覺：instance segmentation、6D pose estimation），推論；工作站也「用於模型訓練與測試」，但沒有訓練與 RAN 並行的實驗。AI 跑在 Remote／Control 工作站（RTX 4070），與 RAN 四台伺服器不同機。
- 共用機制：無。各網路功能各一台實體機；AI 在另外的工作站。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. V："Although extensive testing and evaluation of complete end-to-end autonomous welding enabled by E-AIaaS will be provided in our future work, here we provide a sample of initial testing results."
  - Sec. V："The throughput ranges between 43-116 Mbps for DL (2x2 MIMO) and 13-40 Mbps for UL (single-antenna setup) data for 20MHz PHY configuration"
  - Sec. V："Our initial latency tests measured between the UE and the UPF demonstrate characteristic periodic latency variation between 16-32 ms due to NR uplink scheduling implementation in srsRAN."
  - Sec. V："Further work and optimisation is required to properly minimise and adequately control both DL and UL latency."
- 公開 trace／資料集：無。
- 屬 A–F 哪一類：**G**。無共用；真 RAN 在四台專用伺服器，AI 是應用層推論、在另外的 GPU 工作站。是「測試床描述」論文，端到端 AI 實驗尚未做。
- 能證明什麼／不能證明什麼：
  - 能：一個真射頻 O-RAN 測試床把 DU／CU／核網／RIC 各放一台 2×Xeon E5-2600 v3／32 GB 伺服器、邊緣 AI 另放 GPU 工作站——可當「RAN 與 AI 實體分機」這種對照配置的例子；srsRAN DU 20 MHz 2x2 可在單台舊 Xeon 上跑。
  - 不能：不能支持 RAN 佔用數字、GPU 共用、RAN 用 AI、訓練並存中的任何一項。
- 與本機舊筆記不符之處：舊筆記「RTX 4070（張數未寫）；基頻在另外四台」相符（精確說是 DU 一台、CU 一台、核網一台、RIC 一台）。舊筆記把 Talosi 列入「自稱邊緣」——原文確有 "servers located at the network edge"、"Remote server located at the edge"、MEC platform 等字樣，相符。
- 核對：✓全

---

### MX-AI（arXiv 2508.09197v1）

- 題名／作者（照檔）：MX-AI: Agentic Observability and Control Platform for Open and AI-RAN／Ilias Chatzistefanidis, Andrea Leone, Ali Yaghoubian, Mikel Irazabal, Sehad Nassim, Lina Bariah, Merouane Debbah, Navid Nikaein（EURECOM、BubbleRAN、Aalto University、Khalifa University）〔檔上作者區塊排版順序為 Mikel Irazabal、Ali Yaghoubian、Andrea Leone、Ilias Chatzistefanidis…，與 email 列順序不同；此處依 email 列〕
- 年份與發表狀態：檔上只見 "arXiv:2508.09197v1 [cs.NI] 8 Aug 2025"，無刊登註記。
- 硬體：**GPU 型號、張數、CPU、RAM、gNB 所在主機：檔上皆未寫**。只有顯存佔用（Table II）：llama3.3:70b-q4 42.0 GB、qwen2:72b 41.0 GB、llama3.1:8b-q4 4.9 GB、llama3.2:3b-q4 2.0 GB、mistral:7b 4.4 GB、llama3.2:1b-q4 1.3 GB；GPT-4.1／4.1-mini 為雲端 API。編排：BubbleRAN MX-AI／MX-PDK 商用平台，Kubernetes（"We attach lightweight watchers to Kubernetes resources"，含 CRD）。
- RAN 部分是什麼：OAI gNB＋5G core、OAI UE、BubbleRAN FlexRIC near-RT／non-RT RIC 與 SMO。"Our testbed mirrors a realistic network: An indoor OAI gNB and 5G core, three OAI user equipments (UEs) replaying enhanced mobile broadband (eMBB) and ultra reliable low latency communication (URLLC) traces, and production-grade BubbleRAN FlexRIC Near-RT and Non-RT RICs and SMO."。射頻是真 SDR 還是 RF 模擬：**檔上未寫**（只說 indoor、live）。RAN 是否用 GPU：未寫。
- RAN 的負載怎麼產生：3 個 OAI UE「重播 eMBB 與 URLLC traces」——**trace 名稱、來源、連結、內容皆未寫**。cell 數、頻寬、天線未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：**檔上未寫**。
- AI 部分是什麼：RAN 維運用的 LLM 多代理（SMO 的 R1 介面；routing／monitoring／deployment／save-answer 等代理；RAG＋工具），**只有推論**，無訓練。指標：50 題（"The suite comprises 50 operator questions: 10 control actions (we currently support 10 actions such as UE lifecycle, blueprint deploy/delete, and slice PRB changes) and 40 observability queries spanning KPIs, policies, slices, CRDs, and logs."）；端到端延遲 1.3–13.5 s；本地 70B 級 "Local 70–72B models (llama3.3:70b-q4, qwen2:72b) delivered strong coherence with end-to-end latencies around 12–14 secs on 40 GB VRAM, offering a viable on-prem option with full data control."；最小 "The fastest is a local llama3.2:3b-q4 at 1.3 secs, trading coherence for speed"。LLM 與 gNB 是否同機同卡：檔上未寫。
- 共用機制：無（未提 MIG／MPS／pinning）。
- 作者描述實驗設定與其限制的逐字原句：
  - Sec. III-B："round-trip latency of 1–12 secs—depending on whether the models run in-cloud or on-prem GPUs—is operating at non-real-time intervals"
  - Sec. I："connects to an OAI gNB through the R1/E2 interfaces of FlexRIC, and handles both natural-language queries and commands"
  - Sec. III-C："Although this paper concentrates on the R1 instantiation, the modular agent graph can be re-deployed closer to the RAN edge once trimmed SLMs or distilled tool-agents meet the tighter latency targets of the Near-RT domain."
  - Sec. V："Latency Budgeting: Even with Non-RT placement, LLM inference may bottleneck emergency procedures (e.g., cell"（此句在文字檔被 Fig. 5 圖說打斷，後半 "outage recovery)." 在圖說之後，故只引前半）
  - Sec. VI："Future work will close the loop on real-time actuation, explore edge-resident micro-agents, and cultivate an open, interoperable agent ecosystem for 6G networks."
- 公開 trace／資料集：無可辨識者（"traces" 未具名）。作者稱公開 agent graph、prompts、evaluation harness，但檔上只給產品頁與 YouTube 示範連結。
- 屬 A–F 哪一類：**G**。真 RAN 在跑（OAI），AI 是 SMO 層 LLM 推論；兩者是否共用主機／GPU 未寫，無佔用量測。
- 能證明什麼／不能證明什麼：
  - 能：RAN 維運類 LLM 推論的顯存級距（70B 量化約 41–42 GB、小模型 1.3–4.9 GB）與延遲（秒級）——可用來說明「若把維運助理也算進邊緣 GPU 的 AI 負載，一張 46 GB 的 A40 幾乎被一個 70B 模型佔滿」。
  - 不能：不能支持 RAN 佔用；不能支持同卡共用；"replaying traces" 沒有來源，不能當作 trace 出處引用。
- 與本機舊筆記不符之處：舊筆記（附錄二 A2 分類表）把 MX-AI 歸在「真 RAN 軟體堆疊，射頻以 RF 模擬／ZMQ／通道模擬器取代」。**原文沒有寫射頻是模擬還是真 SDR**（只有 "indoor OAI gNB"、"Live OAI+FlexRIC"），此歸類缺原文依據，應改為「射頻形式未寫」。其餘（GPU 型號未寫、約 40 GB 顯存、Kubernetes）相符。
- 核對：✓全

---

### 跨篇對照（R4 這 7 篇）

| 篇 | RAN 軟體是否真的在跑 | 射頻／UE | 負載來源 | RAN 與 AI 同機？ | GPU | AI：推論／訓練 | RAN 佔用有無數字 | 類別 |
|---|---|---|---|---|---|---|---|---|
| Fed. Neuroevolution | 是，srsRAN 21.10 | 無射頻，ZMQ＋srsUE（13／28 UE） | 每 UE 上限 1 Mbps、10 MHz；產生工具未寫 | 未明寫 | 2×RTX A6000 列於硬體，用途未寫 | DRL 線上＋GA 演化（並行） | 無 | G（近 A，純 CPU）＋pod 專用資源 |
| xSlice | 是，OAI | USRP N310 4x4＋10 支真手機 OTA | iperf，20–80／80–160／160–210 Mbps | 否（4 台分機） | 未提 | 推論＋線上訓練（PPO＋GCN） | 無 | G |
| REAL | 是，srsRAN | 無射頻，ZMQ＋GNU Radio＋srsUE（12，同時 3） | 合成（Table I 產生頻率／位元組） | 是（"one PC"，24 核） | 未提 | 線上訓練（PPO） | 無 CPU 數字；28 Mbps／3 UE 飽和 | G（近 A，純 CPU） |
| Obiuwevwi | 是，OAI（2 gNB） | 無射頻，RFsim＋2 OAI UE | iperf3 10 Mbps DL／UE | 是（單台 i7／32 GB） | 未提 | 只有推論（C 內嵌 LR／MLP）；訓練離線、合成資料 | 無；有 >100 ms 排程尖峰 <0.5% | G（近 A，純 CPU） |
| ColO-RAN | 是，SCOPE／srsRAN | X310＋MCHEM 通道模擬；Arena 為真空口＋3 手機 | TGEN（MGEN）：CBR 4 Mbit/s、Poisson 44.6／89.3 kbit/s、uniform 1.5 Mbit/s | 否（不同 SRN；離線訓練在 DGX） | 2×DGX A100、V100（SMO 側） | 離線訓練＋線上推論＋線上訓練 | 無 | G（資料集可供 C 類取材） |
| Talosi | 是，srsRAN DU/CU 分機 | USRP B210＋2 個 Quectel 模組 | 吞吐／延遲樣本；工具未寫 | 否（RAN 4 台、AI 2 台工作站） | RTX 4070（AI 工作站） | 應用層視覺推論（非 RAN 用） | 無 | G |
| MX-AI | 是，OAI | 未寫（indoor） | 3 OAI UE「重播 eMBB／URLLC traces」（未具名） | 未寫 | 型號未寫；顯存 1.3–42 GB | LLM 推論（維運） | 無 | G |

對「我們以 X 方式代表 RAN 佔用有依據」這件事，本批能提供的只有三點，都屬旁證：
1. **無射頻的真 RAN 軟體組態是常見做法**（srsRAN＋ZMQ：Fed. Neuroevolution、REAL；OAI RFsim：Obiuwevwi），負載用 iperf／iperf3 或明列的 CBR／Poisson 樣態（ColO-RAN、xSlice、Obiuwevwi）。若我們選「真的跑 RAN 軟體」這條路，這些是可直接比照的設定。
2. **同機共用 CPU 會有可見的干擾／上限**：REAL（3 UE／28 Mbps 飽和，作者說更多核會改善）、Obiuwevwi（<0.5% 的 >100 ms 尖峰，作者說 CPU isolation 可改善）。
3. **線上訓練對 live RAN 有先例且作者承認代價**：ColO-RAN（RAN 效能下降、需要訓練／推論交替排程）、xSlice、REAL（PPO 線上訓練計算成本高）。

本次讀到的範圍內未見：RAN 的 GPU 佔用數字、RAN 與 AI 同卡共用、MIG／MPS、佔用序列重播、以壓力器代表 RAN。這些依據需由其他讀者負責的來源提供。


---

# 附錄 E（原始紀錄 rec_T1.md）

## 研讀紀錄 T1（H2 組第二輪讀者）

範圍：8 篇，皆以 txt/ 文字檔從頭到尾讀完。引句格式固定為「  - "英文逐字" （出處）」，rec_T1.quotes.json 由本檔引句行產生。未對照本機舊筆記（本輪只讀原文）。

<!-- src: s1_2610.23072.txt -->
### ScaleRAN（arXiv:2610.23072v1）
- 題名／作者（照檔）：ScaleRAN: A Runtime for Elastic GPU Resource Management in AI-RAN／Arthur Hamard, Jérémie Leguay, Gopalasingham Aravinthan, Alberto Conte, Julien Lallet, Abdelkader Outtagarts（Nokia Bell Labs；Nokia Mobile Networks, France）
- 年份與發表狀態：檔上印「arXiv:2610.23072v1 [cs.NI] 16 Oct 2026」，首頁註記逐字：
  - "This work has been submitted to the IEEE for possible publication." （首頁腳註）
- 硬體：NVIDIA DGX Spark 一台（GPU 共 48 個 SM）；CPU 型號、RAM 檔上未寫；編排＝Docker Engine API 起兩個容器（RAN 容器、AI 容器），非 Kubernetes（Kubernetes operator 列為未來工作）。
- RAN 部分是什麼：**不是完整 RAN 堆疊**。只跑 NVIDIA Aerial cuPHY 的上行 LDPC 解碼器（GPU），由自製 Python 產生器 LDPCSim 經 PyAerial 算 TB 大小／LDPC 分段後，把每個時槽的碼塊批次送進 cuPHY 解碼 API。無射頻、無 MAC、無 CU、無 UE。Fig. 5 的 O-DU/cuPHY/cuMAC 是整合構想圖，不是實驗。
- RAN 的負載怎麼產生：合成樣態。每 UE 可設流量樣式（constant-bit-rate、sinusoidal、triangular、periodic-burst），slot-level allocator 把 PRB 預算分給活躍 UE。訓練資料 105 條 trace × 3000 slots（單 UE PRB 掃描跨 MCS／MIMO 層＋密集多 UE）；評估 8 條未見過的 trace × 10,000 slots（重 sinusoidal 與 bursty 混合；前 500 slot 做 conformal 校正）。Fig. 6 例為 7 UE。numerology µ=1、時槽期限 0.5 ms。cell 數、頻寬（MHz）、天線數：檔上未寫（只有 PRB 數、MIMO layers 作為特徵）。trace 為作者自產，無公開連結。
- RAN 佔多少資源、怎麼量或設定：以 SM 數為單位。Green Context 階梯 11 階，RAN 得 {4,8,…,44} SM（共 48），RAN 與 AI 各至少 4 SM。Fig. 6（DGX Spark、7 UE、動態流量、µ=1、0.5 ms 期限、關 early termination、最多 35 次迭代）：平均吞吐 1115.81 Mbps、峰值 1711.63 Mbps；未設上限時量到的峰值 SM 與「滿足期限的最小 SM」平均差 26.6 SM、最大差 35 SM。量法＝CPU 端量 kernel launch 到完成的解碼延遲（含 launch／同步開銷）。
- AI 部分是什麼：**只有推論**，且不是 RAN 用模型：ResNet-18、ResNet-152、MLP（3／10／40 層 × 1024／2048 寬）（Fig. 10）；Fig. 2 另量 Mistral-7B-Instruct-v0.3、gemma-4-E4B-it、yolov4、resnet 對 SM 數的延遲／吞吐曲線。訓練只在引言提到「inference and training workloads for AI-for-RAN applications」，實驗中**沒有訓練與 RAN 佔用同時出現**。原型僅 1 個 RAN worker＋1 個 AI worker。
- 共用機制：NVIDIA Green Contexts（SM 級空間切分、預建階梯、時槽粒度切換）＋MPS（兩容器連同一 MPS server 並行）；POSIX 共享記憶體控制面。對照的是 MIG／靜態切分的既有做法。
- 作者描述實驗設定與其限制的逐字原句：
  - "Consequently, our simulator and experiments focus on reproducing its GPU execution behavior to capture the dominant compute dynamics of the RAN pipeline (Sec. VI-A)." （Sec. III-A）
  - "For the remainder of this paper, we consider the RAN workload to be the LDPC decoding task, which dominates the GPU execution time of the 5G uplink processing pipeline (see Sec. III-A), and assume a single AI workload co-located with the RAN function." （Sec. IV-B）
  - "To evaluate ScaleRAN under representative GPU-enabled RAN workloads, we developed LDPCSim, a Python-based workload generator built on NVIDIA Aerial CUDA-Accelerated RAN (ACAR) [20]." （Sec. VI-A）
  - "Consequently, the decoder workload is determined by valid physical-layer configurations rather than by independently selected synthetic LDPC parameters." （Sec. VI-A）
  - "In dynamic scenarios, each UE has a configurable traffic pattern, such as constant-bit-rate, sinusoidal and triangular waves, or periodic-burst traffic." （Sec. VI-A）
  - "All experiments are conducted on an NVIDIA DGX Spark platform equipped with 48 SMs, using cuPHY for 5G uplink LDPC decoding with numerology µ = 1 and a slot deadline of D = 0.5 ms." （Sec. VI-B）
  - "To evaluate the runtime under a conservative decoder configuration representative of low-SNR operation, we disable early termination and set the maximum number of LDPC iterations to 35." （Sec. VI-B）
  - "The evaluation dataset consists of 8 previously unseen slots traffic traces made of 10, 000 slots each with a mix of heavy sinusoidal and bursty traffic patterns." （Sec. VI-B）
  - "Although the current prototype targets one RAN worker and one AI worker, the same architecture naturally extends to a larger number of co-located workloads." （Sec. IV-E）
  - "is limited to synchronization points rather than individual kernel launches." （Sec. IV-E；句首為 "The library-based interface is intrusive, since it requires minor application modifications, and its switching granularity"，文字檔中被 Fig. 4 程式碼隔開）
  - "LDPC decoding occupies by far the largest portion of the GPU execution timeline, making it the dominant computational component and the target for elastic GPU resource allocation." （Sec. III-A，依 Fig. 1 cuPHY PUSCH 接收管線的 Nsight 追蹤）
  - "We are also considering open-sourcing LDPCSim and ScaleRAN." （Sec. VII；即目前未公開）
- 公開 trace／資料集：無。trace 由 LDPCSim 自產；LDPCSim 與 ScaleRAN 尚未開源。底層軟體 NVIDIA Aerial CUDA-Accelerated RAN：https://github.com/NVIDIA/aerial-cuda-accelerated-ran （參考文獻 [20]）。
- 屬哪一類：**B**（只跑基頻運算核心＝cuPHY LDPC 解碼器，負載形狀由合成的每 UE 流量樣式經 3GPP 合規的 TB／分段計算驅動）。共用面另有動態切分（Green Context＋MPS），不是 F 的靜態切分。
- 能證明什麼／不能證明什麼：能證明「以單一基頻核心（LDPC 解碼）代表 RAN 在 GPU 上的佔用、負載由合成流量樣式驅動」是 2026 年已投稿論文採用的做法，且作者以「LDPC 佔 PUSCH GPU 時間線最大宗」為理由；也能證明 RAN 佔用隨時槽變動（同一情境最小需求與峰值差平均 26.6 SM／48）。不能證明：完整 RAN 堆疊的佔用量；A40 上的數字（該文只有 DGX Spark）；訓練與 RAN 共用的行為（只測推論、且非 RAN 用模型）；多 cell；Kubernetes 編排下的行為。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1417 行全讀）

<!-- src: s1_2610.31627.txt -->
### Workload-Aware Monitoring for AI-RAN（arXiv:2610.31627v1；CoNEXT-SW '26）
- 題名／作者（照檔）：Workload-Aware Monitoring for AI-RAN／Babak Azkaei, Georgios Exarchakos, Kishor Chandra Joshi（Eindhoven University of Technology）
- 年份與發表狀態：檔上印「arXiv:2610.31627v1 [cs.NI] 22 Oct 2026」；2 頁；刊登註記逐字：
  - "Accepted for publication. To appear in the proceedings of the ACM CoNEXT 2026 Student Workshop." （首頁頁首）
- 硬體：NVIDIA DGX Spark 一台（Arm CPU、GB10 GPU），同機跑 Open5GS 核網＋CUDA 版 OCUDU gNB；USRP X310（UHD）；一支 5G 手機。RAM、核數、編排：檔上未寫（無 Kubernetes 字樣）。
- RAN 部分是什麼：真 RAN 堆疊＋真射頻（over-the-air）。OCUDU gNB（Fig. 2 標「PDSCH, lower PHY」）；被比較的階段是下行 PDSCH codeword 處理：direct＝所有 TB 上 GPU；hybrid＝TB < 4,096 bytes 走 CPU、其餘走 GPU。
- RAN 的負載怎麼產生：真 UE（一支手機）；UDP 流量源 30 Mbps、20 s；TB 大小由 gNB 排程器決定。1 cell（單一 gNB）、20 MHz、單天線 1×1、band n77。引言稱一支手機約每秒 1,400 個下行 TB。16 次成功實驗（四種設定各四次），保留 223,979 筆 single-codeword callback，取每次流量請求後 [5,15) s。
- RAN 佔多少資源、怎麼量或設定：**沒有給 GPU 佔用率／記憶體數字**。量的是 host-callback duration（processor entry → callback entry）：Table 1 各 run 平均的最小–最大：無 co-runner，direct 全 TB 49.4–52.5 µs、hybrid 34.3–38.2 µs；有 GPU co-runner，direct 48.8–51.9 µs、hybrid 37.0–39.8 µs。hybrid 全 TB 平均低 29.66%／22.93%（無／有 co-runner）；小 TB 低 36.09%／30.29%。條件：DGX Spark GB10、20 MHz 1×1、一支手機 30 Mbps。
- AI 部分是什麼：**沒有真的 AI 工作**。以「合成 GPU co-runner」代表 AI-and-RAN 共用：名目 1 ms GPU 工作＋9 ms host sleep 的週期。非推論、非訓練、非模型。
- 共用機制：檔上未寫（未提 MPS／MIG／time-slicing；co-runner 與 gNB 同卡同時執行，機制未說明）。
- 作者描述實驗設定與其限制的逐字原句：
  - "An NVIDIA DGX Spark (Arm CPU, GB10 GPU) runs the Open5GS core and a CUDA-enabled OCUDU base station (gNB) [6] (Figure 2)." （Sec. 3）
  - "A USRP X310 radio serves one phone over a 20-MHz single-antenna (1×1) link in 5G NR band n77; a UDP source sends 30 Mbps for 20 s, and the gNB's scheduler sets the TB sizes." （Sec. 3）
  - "To emulate AI-and-RAN GPU sharing, a synthetic co-runner is configured for nominal 1-ms GPU work followed by 9-ms host sleep." （Sec. 3）
  - "This host-callback duration excludes pre-entry queueing and logger submission, not all internal waiting." （Sec. 3）
  - "GPU callbacks can precede output readiness." （Sec. 3）
  - "Policy and size imply, rather than trace, execution; run settings and receiver reports supply context." （Sec. 3）
  - "Overlapping callback-duration ranges do not establish equal GPU performance." （Sec. 4）
  - "The logs do not identify whether processing delay, buffering or link adaptation caused the different TB-size proportions." （Sec. 4）
  - "one phone in our testbed produces about 1,400 downlink transport blocks (TBs) per second." （Sec. 1）
- 公開 trace／資料集：無（檔上未提供資料連結）。
- 屬哪一類：**A**（真 gNB＋真射頻＋真手機，與共跑程式同機同卡）；注意方向相反：這篇是「RAN 為真、AI 端用合成佔位程式（1 ms 工作／9 ms 睡眠）」，AI 端的做法對應 D 的手法。
- 能證明什麼／不能證明什麼：能證明「以週期性合成 GPU 佔位程式代表共用對象」在已被接受（學生工作坊、2 頁）的 AI-RAN 量測中被採用，且佔位樣態寫明為 1 ms 工作＋9 ms 睡眠；能給 PDSCH 階段的 callback 時間量級（約 30–60 µs／TB，20 MHz 1×1）。不能證明：RAN 佔 GPU 多少比例；用合成程式代表 **RAN** 是否合理（該文合成的是 AI 端）；訓練共用；多 cell／大頻寬。篇幅 2 頁、16 次實驗，證據力有限。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–289 行全讀）

<!-- src: s1_2505.15848.txt -->
### Sionna Research Kit（arXiv:2505.15848v1）
- 題名／作者（照檔）：Sionna Research Kit: A GPU-Accelerated Research Platform for AI-RAN／Sebastian Cammerer, Guillermo Marcus, Tobias Zirr, Fayçal Aït Aoudia, Lorenzo Maggi, Jakob Hoydis, Alexander Keller（NVIDIA）
- 年份與發表狀態：檔上只見「arXiv:2505.15848v1 [cs.NI] 19 May 2025」，無刊登註記（內文自稱 demo；2 頁）。
- 硬體：NVIDIA Jetson AGX Orin（CPU／GPU 統一記憶體）＋Ettus USRP B210＋Quectel RM520N-GL 5G 模組（商用 UE）。核數、RAM、編排：檔上未寫。
- RAN 部分是什麼：OpenAirInterface（OAI）完整 5G NR 軟體堆疊；其中 LDPC 解碼以 CUDA 加速（整合進 OAI），另有神經接收機（NRX）以 TensorRT 在 GPU 推論取代部分 PHY 處理。其餘層在 CPU（檔上未逐層列）。
- RAN 的負載怎麼產生：真射頻＋商用 UE。cell 數、頻寬、天線數、流量：檔上未寫。
- RAN 佔多少資源、怎麼量或設定：**檔上未寫任何資源佔用數字**（只有 Fig. 2：NRX 深度／推論延遲對達成 BLER 0.1 所需 SNR 的關係，圖取自 NVIDIA 部落格）。
- AI 部分是什麼：推論；模型＝5G NR 標準相容神經接收機（NRX），**是 RAN 用 AI 模型**，在 RAN 即時路徑內（inline）。訓練用 Sionna 離線完成；檔上提到可蒐集實測資料供訓練，但**沒有訓練與 RAN 同機同時執行的實驗**。
- 共用機制：無（未提 MPS／MIG；AI 模型是 RAN 管線的一部分，不是另一個租戶）。
- 作者描述設定與限制的逐字原句：
  - "To demonstrate the capabilities, we deploy a real-time neural receiver—trained with NVIDIA Sionna and using the NVIDIA TensorRT library for inference—in a 5G NR cellular network using commercial user equipment." （Abstract）
  - "Certainly, the stringent latency and throughput requirements of wireless systems impose strict constraints on neural network (NN) architectures, effectively limiting their size and depth." （Sec. I）
  - "In a second example, we demonstrate GPU offloading in wireless systems by implementing a CUDA-accelerated LDPC decoder which seamlessly integrates into the OAI stack." （Sec. II-B）
  - "While some data movement between CPU and GPU still occurs, the unified memory architecture of the Jetson AGX Orin significantly reduces the overhead of copying data." （Sec. II-B）
  - "These results demonstrate that real-time considerations significantly influence the performance and, thus, the design of AI/ML components in wireless systems." （Sec. II-A，Fig. 2）
- 公開 trace／資料集：無 trace。平台文件 https://nvlabs.github.io/sionna/rk/index.html （檔上腳註 2）；檔上稱兩個實驗「will be made publicly available」。
- 屬哪一類：**A**（真 OAI 堆疊＋真射頻，RAN 用 AI 推論與 RAN 同機同 GPU）。但沒有「RAN 與另一個 AI 租戶共用資源」的量測，嚴格說是平台介紹。
- 能證明什麼／不能證明什麼：能證明「RAN 用 AI 模型（神經接收機）的推論與 GPU 加速 LDPC 可在同一 GPU、真 OAI 堆疊內即時執行」有 NVIDIA 的公開平台為例。不能證明：任何 RAN 佔用數字；線上訓練與 RAN 共存；資料中心級 GPU（該文是 Jetson）；共用機制效果。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–157 行全讀）

<!-- src: s1_2507.06911.txt -->
### Polese 等 Beyond Connectivity（arXiv:2507.06911v2）
- 題名／作者（照檔）：Beyond Connectivity: An Open Architecture for AI-RAN Convergence in 6G／Michele Polese, Niloofar Mohamadi, Salvatore D'Oro, Leonardo Bonati, Tommaso Melodia（Northeastern University；zTouch Networks）
- 年份與發表狀態：檔上印「arXiv:2507.06911v2 [cs.NI] 2 Dec 2025」；頁首註記逐字：
  - "This paper has been submitted to IEEE for publication. Copyright may be transferred without notice." （首頁頁首）
- 硬體：Northeastern X5G 測試床內的單節點 OpenShift 叢集；Gigabyte 伺服器、x86 CPU（型號未寫）、一張 GPU，檔上印作「NVIDIA A100 GPU」（照檔；型號寫法如此）。RAM、核數：檔上未寫。編排＝single-node OpenShift。
- RAN 部分是什麼：真 RAN 堆疊。NVIDIA Aerial GPU 加速實體層（GPU）＋OpenAirInterface（高層，CPU）；X5G 有多個商用 O-RAN RU 與 fronthaul。論文主體是架構提案（AI-SMO、AI-RAN Orchestrator、AI-O2、AI-RAN Site），實驗只有 Sec. IV-C 一小節（Fig. 5、Fig. 6）。
- RAN 的負載怎麼產生：有 UE 流量（「experiments with User Equipment (UE) traffic」）；UE 數、流量樣式、cell 數、頻寬、天線數：檔上未寫（僅知 X5G 為 private 5G、商用 RU）。無 trace。
- RAN 佔多少資源、怎麼量或設定：**以 MIG 靜態設定，不是量出來的**。GPU 切成 3 份：RAN 40 GB、LLM 20 GB、ResNet/CNN 10 GB（由 AI-SMO 設定）。無 GPU 使用率數字。量的是 RAN 側結果：Fig. 5 MAC 層下行吞吐與 CRC 錯誤率的中位數（含重傳，95% bootstrap 信賴區間），RAN-only 與共存「一致」；Fig. 6 部署延遲：RAN 與 ResNet 1–4 s，LLM 5.8–34.4 s（平均）。
- AI 部分是什麼：推論＋**訓練都有**，且訓練與 RAN 同時出現：Ollama LLM（Llama-3-8B、Llama-3.2-3B、Llama-3.2-1B、Qwen2.5-1.5B）處理 prompt（推論）；CNN 或 ResNet「trained live on CIFAR-100」（訓練）。皆**非 RAN 用模型**（AI-on-RAN 型）。架構文字把 AI-for-RAN（dApps、AI CU/DU、AI 加速 Near-RT RIC）列為同一站點的工作負載類別，但實驗未跑。
- 共用機制：MIG（三個實例，靜態）；OpenShift namespace 作租戶隔離（架構敘述）。
- 作者描述實驗設定與其限制的逐字原句：
  - "We integrate in X5G a single-node OpenShift cluster with a Gigabyte server with an x86 CPU and an NVIDIA A100 GPU." （Sec. IV-C）
  - "For the RAN software, we use the NVIDIA Aerial GPU-accelerated physical layer and OpenAirInterface." （Sec. IV-C）
  - "The AI-SMO configures the AI-RAN site GPU with Multi-Instance GPU (MIG), an NVIDIA technology for resource partitioning." （Sec. IV-C）
  - "For these experiments, the GPU is partitioned in 3, with 40 GB for RAN, 20 GB for LLM, and 10 GB for ResNet/CNN." （Sec. IV-C）
  - "The solid bars report the performance without AI; dotted bars are for experiments with User Equipment (UE) traffic, the CNN/ResNet training, and the LLM being prompted." （Sec. IV-C，Fig. 5）
  - "The performance is consistent across all experiments, validating AI-RAN coexistence even in a single-node site." （Sec. IV-C）
  - "At the same time, processing for a specific configuration (bandwidth, number of MIMO streams) requires a fixed and predictable amount of resources." （Sec. II-A；論述，非量測）
  - "Moreover, the unpredictability of AI workloads, and in particular that of large-scale training tasks, can introduce latency spikes that may negatively impact RAN performance [11, 12]." （Sec. III）
  - "Near-term extensions of this work include further development of the architecture into an end-to-end prototype serving as a platform to validate resource allocation strategies." （Sec. V；即目前尚非端到端原型）
  - "RAN deployments are over-provisioned for peak loads, therefore, by leveraging AI during low RAN activity periods, operators can maximize infrastructure efficiency without compromising connectivity [5]." （Sec. II-A）
- 公開 trace／資料集：CIFAR-100（AI 訓練用，非 RAN trace）。無 RAN trace。
- 屬哪一類：**A＋F**（真 Aerial＋OAI 堆疊與 AI 同機同卡；資源以 MIG 固定三分，RAN 得 40 GB）。
- 能證明什麼／不能證明什麼：能證明「RAN（Aerial PHY）與 AI 訓練＋LLM 推論在單節點單卡上以 MIG 靜態切分共存」有實作先例，且有一句可引的論述：RAN DSP 對固定配置需要固定且可預測的資源量（支持「以固定保留量代表 RAN」的說法，但那是作者主張，未附量測）。不能證明：RAN 實際用掉 40 GB 中多少；無 MIG（MPS／時間切片）下的共存；RAN 用模型的訓練；負載條件（UE 數、頻寬全未寫）；Fig. 5 只報中位數與「一致」，未報尾端延遲或 slot 逾時。
- 與本機舊筆記不符之處：未對照。提醒：檔上 GPU 型號印為「NVIDIA A100」，引用時照印，不要自行改成 A100 40/80GB 的其他寫法。
- 核對：✓全（1–932 行全讀）

<!-- src: s1_2605.05426.txt -->
### dApps 效能特性（arXiv:2605.05426v1）
- 題名／作者（照檔）：Performance Characterization of dApps in Open Radio Access Networks／Conrado Boeira, Eduardo Baena, Andrea Lacava, Tommaso Melodia, Dimitrios Koutsonikolas, Israat Haque（Dalhousie University；Northeastern University）
- 年份與發表狀態：檔上只見「arXiv:2605.05426v1 [cs.NI] 6 May 2026」，無刊登註記（內文有「available upon acceptance of the paper」，即尚未被接受時的稿）。
- 硬體：RAN Server＝Intel Xeon Silver 4210R（10 核 @ 2.4 GHz）、64 GB RAM、NVIDIA RTX 8000 一張、BlueField-3 smart NIC（16 ARM 核 @ 2.6 GHz、16 GB）；UE Server＝Intel i7-9700（8 核 @ 3.0 GHz）、32 GB。編排＝Docker 容器（非 Kubernetes）；比較 bare-metal／同容器／分容器／smart NIC 四種部署。
- RAN 部分是什麼：真 RAN 軟體堆疊但無真射頻。OpenAirInterface v2.3.0（含 E3 介面，wineslab dApp-openairinterface5g），gNB 跑在 CPU（檔上未寫 PHY 用 GPU；GPU 只給 Xception dApp）。dApp 透過 E3 從 DU 取 I/Q 樣本、回控制訊息。
- RAN 的負載怎麼產生：OAI RF simulator 連 UE–gNB（UE 在另一台伺服器，以 Ethernet 相連）；TDD、20 MHz @ 3.5 GHz、30 kHz SCS（numerology 1）、proportional-fair MAC。UE 數、流量樣式、天線數：檔上未寫。1 個 gNB。每個實驗跑 5 分鐘以上、約 300 筆處理過的 I/Q 樣本（預設輸入 1536 個 I/Q 樣本）。
- RAN 佔多少資源、怎麼量或設定：**RAN 本身的 CPU 佔用沒有單獨報數字**。先前實驗把 10 核全給 dApp 與 RAN 節點共用（未 pin 給 RAN）。報的是 dApp 側：16 個並行 Xception dApp 時 CPU 100% 飽和、GPU 使用率內文寫「below 2%」而 Fig. 8 圖說與結論寫「<10%」（檔內兩處不一致，引用時須擇一並註明）；Xception 前處理每 dApp 佔 CPU 3–4 ms、GPU 推論 < 2 ms。量法＝CPU／GPU 使用率每 1 s 取樣。
- AI 部分是什麼：**推論，且是 RAN 用 AI 模型**（dApp）：FCN（3 層 512-256-128，DeepSense 資料集訓練，頻譜感測；LiteRT／CPU）、Xception（70+ 層 CNN，RF fingerprinting；TensorRT／GPU）；另兩個非 AI dApp（EBS、FFT）。訓練為離線，**沒有訓練與 RAN 同時出現**。並行 2–16 個 dApp（同一工作負載）。
- 共用機制：CPU 核數配置（Docker cgroups／cpuset；建議輕量 dApp 用 cpuset 釘單核）；GPU 多個 dApp 同卡但共用機制檔上未寫（未提 MPS／MIG）。RAN 與 dApp 共用的是 **CPU 核與 E3 管線**，不是 GPU。
- 作者描述實驗設定與其限制的逐字原句：
  - "Both servers are connected via Ethernet with the smart NIC inline between network and RAN Server; there is no over-the-air wireless segment, so HARQ retransmissions and RF-induced jitter are excluded by design." （Sec. IV Testbed）
  - "We use the OpenAirInterface radio frequency simulator for the UE–gNB link." （Sec. IV Testbed）
  - "In production, real RF processing (channel estimation, equalization, HARQ) could increase DU CPU load, which would amplify the CPU bottleneck reported in Section V, but we expect the general trends in performance to remain similar." （Sec. IV Testbed）
  - "In the previous experiments, we allocated all ten available CPU cores to both the dApps and the RAN node." （Sec. V-B Resource allocation）
  - "The results show that GPU utilization remains below 2% even with 16 dApps, while the CPU becomes fully saturated." （Sec. V-C）
  - "Since the RF simulator excludes HARQ retransmissions and channel-induced jitter, the reported latencies constitute a lower bound; production RF conditions would increase DU CPU utilization and amplify the bottleneck identified in RQ2." （Sec. V-E Real Radio Link）
  - "However, further evaluation in terms of larger RAN deployments, considering multiple DUs, RUs, and connected smart NICs can further improve results, outlining the impact of network scale on dApp performance." （Sec. V-E Deployment Scale）
  - "Each phase competes with the DU processing budget on shared CPU cores." （Sec. II）
  - "Thus, operators should provision roughly one CPU core per dApp or distribute workloads across multiple hosts before reaching saturation." （Sec. V-C Takeaway）
- 公開 trace／資料集：DeepSense 資料集（[27] Uvaydov 等，INFOCOM 2021；用來訓練 FCN，檔上未給連結）。程式：https://github.com/PINetDalhousie/dApp-library （[8]，稱 acceptance 後提供）、https://github.com/wineslab/dApp-openairinterface5g （[26]）。無 RAN 佔用 trace。
- 屬哪一類：**A**（真 OAI 堆疊＋RF 模擬器，與 RAN 用 AI 推論同機；共用的是 CPU）。GPU 上沒有 RAN 佔用，故對「GPU 上 RAN 與 AI 共用」而言是「GPU 無共用；RAN 在 CPU」。
- 能證明什麼／不能證明什麼：能證明「RAN 用 AI 推論（dApp）與 RAN 節點同機時，RAN 的影響先出現在 CPU（E3 解析、前處理），GPU 幾乎閒置」——提示我們若要納入 RAN 佔用，CPU 側的佔用不可省略；也能作為「以 RF simulator 取代真射頻」的先例與其作者自認限制（延遲為下界）。不能證明：GPU 上 RAN 基頻的佔用；訓練共存；RAN 自身 CPU 佔用的具體數字；多 cell。
- 與本機舊筆記不符之處：未對照。檔內自身不一致兩處：GPU 使用率「below 2%」對「<10%」；Xeon「2.4 GHz」（Sec. IV）對「3.2 GHz Xeon」（Sec. V-D Takeaway、Fig. 10）。
- 核對：✓全（1–1261 行全讀）

<!-- src: s1_2607.04224.txt -->
### AI-RAN on NPUs（arXiv:2607.04224v1）— 判定：與主題不相關（縮短節）
- 題名／作者（照檔）：AI-RAN on NPUs: Baseband Processing Without Baseband Chips／Shilong Zhang, Luping Xiang, Jienan Chen, Kun Yang（Nanjing University；UESTC）
- 年份與發表狀態：檔上只見「arXiv:2607.04224v1 [eess.SP] 5 Jul 2026」，無刊登註記。
- 一句內容：把完整 OFDM 收發鏈（LDPC、QAM、IFFT/FFT、RRC、同步、CFO、LS+ZF）改寫成矩陣／向量運算，跑在 8 W 的 Ascend 310B1 邊緣 NPU（Orange Pi AI Pro 兩塊＋USRP X300，SISO、3.0 GHz、256 點 FFT、5 MHz 取樣率、64-QAM、LDPC(512,256)），並與 Jetson Orin NX（25 W）、Intel Core Ultra 7 270K+（125 W）、同板 ARM 核比延遲與每瓦效能。
- 為何不相關：**沒有 RAN 佔用與 AI 工作負載共用資源的實驗**。全篇只跑基頻（自製 OFDM 鏈，非 5G NR 堆疊、無 MAC／排程／UE），沒有任何 AI 推論或訓練同時執行；AI-and-RAN 共用只在討論段當未來方向。屬 **G（不屬 A–F）**：無共用；只是基頻運算在 AI 加速器上的可行性。
- 可留用的原句（僅作背景，不作佔用依據）：
  - "End-to-end NPU processing takes 30.7 ms for the TX chain and 46.2 ms for the RX chain." （Results, Cross-platform latency；310B1、8 W、一個 OFDM 訊框）
  - "The 46.2 ms receive latency on the 310B1 is well above the sub-millisecond budget of 5G NR; on the GPU side, real-time sub-millisecond neural receivers have been demonstrated on datacenter-class inference platforms [11], where the relevant comparison is not absolute latency but latency under matched power envelopes, since edge AI-RAN nodes operate at one to two orders of magnitude lower power than those platforms." （Discussion；作者自述未達即時）
  - "A distinctive research opportunity opened by NPU-based AI-RAN, enabled by the kernel-level access nCUDA-class interfaces provide, lies in on-chip orchestration once sufficient AI Cores host both workload classes concurrently." （Discussion；共用為未來工作）
  - "For example, NVIDIA Aerial has demonstrated the concurrent execution of 5G RAN processing and large language model (LLM) inference on GH200 servers, where graphics processing unit (GPU) resources are dynamically partitioned between the two workloads using Multi-Instance GPU technology [1], [16], [17]." （Introduction；二手轉述，需回到 [1]、[16]、[17] 原文才可引用）
- 公開資料：Zenodo https://doi.org/10.5281/zenodo.20107954 （200 個 OTA 訊框 IQ、位元真值、BER、各平台延遲；非 RAN 佔用 trace）；程式 https://github.com/refresh3939/AI-RAN-on-NPU 。
- 與本機舊筆記不符之處：未對照。附註：該文參考文獻 [15] 把 Polese 等一文列為「IEEE Commun. Mag. (2026)」，但我們手上的 Polese 檔（v2, 2 Dec 2025）印的是 submitted；Polese 一文的發表狀態仍應照其本身檔上所印，或另行查證後再改。
- 核對：✓全（1–949 行全讀）

<!-- src: s1_2511.02952.txt -->
### DecodeX（arXiv:2511.02952v1）
- 題名／作者（照檔）：DecodeX: Exploring and Benchmarking of LDPC Decoding across CPU, GPU, and ASIC Platforms／Zhenzhou Qi, Yuncheng Yao, Yiming Li, Chung-Hsuan Tung, Junyao Zheng, Danyang Zhuo, Tingjun Chen（Duke University）
- 年份與發表狀態：檔上只見「arXiv:2511.02952v1 [cs.NI] 4 Nov 2025」，本檔無刊登註記。（旁證，非本檔所印：同批的 ScaleRAN 參考文獻 [4] 與 Workload-Aware 參考文獻 [7] 都把它列為 HotMobile 2026, pp. 127–132, doi:10.1145/3789514.3792034；引用時若要寫刊登處，應以該 DOI 頁面另行核對。）
- 硬體：(1) CPU 基準：雙路 Intel Xeon Gold 6348、112 硬體執行緒（2.6 GHz、AVX512）、84 MB L3、Ubuntu 22.04；(2) 雙路 AMD EPYC 9355（128 硬體執行緒）＋4 張 NVIDIA H200 NVL，跑 NVIDIA Aerial v25.2-cuBB；另測 RTX 3090、RTX 6000 Ada；同機另有 Intel ACC100 與 Silicom ACC100 各一（DPDK BBDev）；(3) Jetson Orin AGX＋Sionna-RK v1.2.1。RAM、編排：檔上未寫（單元測試，無容器編排）。
- RAN 部分是什麼：**只跑基頻核心**——LDPC 解碼的單元測試／kernel（FlexRAN FEC SDK 的 AVX512 解碼器；Aerial cuPHY／PyAerial 的 LDPC 解碼；ACC100 經 rte_bbdev；Sionna-RK LDPC）。不是完整 RAN、無射頻、無 MAC、無 UE。
- RAN 的負載怎麼產生：測試向量＋參數掃描：MCS index（圖軸 0–28）× SNR（0–30 dB）× PRB 配置（50／100／150／200 RBs）；平行實驗以 UE 數（至 50）切分固定總量（例：10 UE、200 PRB → 每 UE 20 PRB）。cell 數、頻寬（MHz）、天線數：檔上未寫。無 trace。
- RAN 佔多少資源、怎麼量或設定：主要報延遲不報佔用。Fig. 3 為每 TB 解碼延遲熱圖（色階刻度：CPU 約 0.2–0.8 ms；ACC100 與 H200 約 0.16–0.22 ms；RTX 3090 與 RTX 6000 Ada 約 0.16–0.40 ms——刻度由版面抽出的數字讀得，未能逐格對應，引用前須看原圖）。Fig. 4(a) 有 GPU 使用率軸（刻度 0–17.5%）對 UE 數（0–50）：循序處理使用率幾乎不變、平行處理隨串流數線性上升；平行的 kernel 時間最多小 20×。Fig. 4 用哪一張 GPU：檔上未寫明。ACC100 bulk enqueue/dequeue 吞吐最多 30×。
- AI 部分是什麼：**無**。沒有任何 AI 推論或訓練實驗；與 ML 共存只在 Sec. 5 討論段作為展望。
- 共用機制：無（展望中提到 time- or spatially-partitioned）。
- 作者描述實驗設定與其限制的逐字原句：
  - "For full inline acceleration, we also perform LDPC unit tests using NVIDIA Aerial (v25.2-cuBB) on a dual-socket AMD EPYC 9355 server (128 hardware threads, AVX512-enabled) equipped with four NVIDIA H200 NVL GPUs running Ubuntu 24.04 (kernel 6.8.0)." （Sec. 4 Implementation）
  - "LDPC decoding typically dominates the L1 processing latency as it involves fine-grained data dependencies, irregular memory access, and iterative message-passing updates." （Sec. 2）
  - "We exclude Jetson AGX results from this comparison since its embedded-class CPU and GPU resources are not directly comparable to server-grade acceleration environments." （Sec. 4）
  - "Sequential processing maintains a nearly constant utilization regardless of UE count, while parallel execution scales utilization linearly with the number of active streams." （Sec. 4，Fig. 4）
  - "For fairness, the total data volume remains constant across both settings; for instance, with 10 UEs and 200 PRBs assigned, sequential processing assigns 20 PRBs per UE and decodes them sequentially, whereas parallel processing decodes all PRBs assigned to the 10 UEs concurrently." （Sec. 4）
  - "By contrast, the RTX 6000 Ada behaves differently from all other devices: its irregular latency pattern likely stems from architectural differences (SM89) and the lack of native PyAerial support [15] for this GPU generation, meaning kernel scheduling and memory handling may not align with Aerial's optimized execution paths." （Sec. 4；非原生支援之 GPU 上跑 Aerial kernel 的警語）
  - "Since the current implementation does not yet support the full MCS set with variable code rates, we evaluate three representative cases" （Sec. 5，Sionna-RK 部分的限制）
  - "For instance, during non-URLLC periods or under light traffic conditions, GPU resources used for L1 tasks can be time- or spatially-partitioned to support large ML model training and/or inference workloads." （Sec. 5 Coexistence with ML workloads；展望，非實驗）
- 公開 trace／資料集：無 trace。基準程式與單元測試腳本：https://github.com/functions-lab/DecodeX （[1]；檔上因斷行印作 functionslab/DecodeX，連字號位置以實際網址為準）。
- 屬哪一類：**B 的 RAN 端素材／G**——只跑基頻運算核心（LDPC），負載由 MCS×SNR×PRB 參數掃描驅動；但**沒有 AI 共用**，所以就「共用實驗」而言是 G（無共用）。
- 能證明什麼／不能證明什麼：能證明「LDPC 解碼通常主導 L1 處理延遲」這句可引（支持以 LDPC kernel 代表基頻佔用），且 Aerial 的 LDPC kernel 可在非 Aerial 官方平台的桌機／工作站 GPU（RTX 3090、RTX 6000 Ada）上跑單元測試；同時有警語：RTX 6000 Ada 行為不規則、可能與無原生 PyAerial 支援有關——**對我們的 A40 是直接相關的風險提示**（A40 未在該文測試）。不能證明：任何 RAN＋AI 共用結果；A40 上的數字；完整 PHY 鏈的佔用（只有 LDPC）。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1184 行全讀；Fig. 3 熱圖數值在文字檔中為散亂刻度，未能逐格還原）

<!-- src: s1_2410.03747.txt -->
### Distributed AI Platform for the 6G RAN（arXiv:2410.03747v2）
- 題名／作者（照檔）：Distributed AI Platform for the 6G RAN／Ganesh Ananthanarayanan, Matthew Balkwill, Xenofon Foukas, Zhihua Lai, Bozidar Radunovic, Connor Settle, Yongguang Zhang（Microsoft Research）
- 年份與發表狀態：檔上只見「arXiv:2410.03747v2 [cs.NI] 29 Sep 2025」，無刊登註記。
- 硬體：遠邊（far edge）＝一台 HPE DL110 Linux 伺服器＋一張 Nvidia L4（24 GB）；雲端＝Azure VM＋一張 GPU，檔上印作「Nvidia A100 GPU with 40GB」（照檔）。CPU 型號、RAM：檔上未寫。編排＝自製概念驗證 orchestrator，編排 container 應用（未寫 Kubernetes）。另有 enterprise scale private 5G testbed [2] 用來量探針延遲。
- RAN 部分是什麼：srsRAN（開源 RAN 堆疊）加上 jbpf userspace eBPF 掛鉤（fronthaul 封包、MAC 排程事件、PDCP 封包等）＋jrt-controller（far edge AI processor runtime，約 5K 行 C/C++）。RAN 在 CPU；**RAN 不佔 GPU**。Sec. 6.1 只量「探針↔runtime」的通訊延遲；Sec. 6.2 的 orchestrator 實驗沒有寫 RAN 是否同時在那台 L4 伺服器上執行。
- RAN 的負載怎麼產生：Sec. 6.1 檔上未寫流量／UE 數／頻寬／天線（只說部署在企業級 private 5G 測試床）。Sec. 6.2 的 SpotLight 輸入用 [25]（SpotLight, MobiCom 2024）提供的資料集，即**離線資料集餵入**，不是即時 RAN；「10 cells」是 10 個 SpotLight 實例。
- RAN 佔多少資源、怎麼量或設定：**RAN 本身的資源佔用沒有數字**。有的是 RAN 用 AI 應用的佔用（以 profiling 取得）：SpotLight 每個 5G cell 約佔 L4 的 4%、500 Kbps 網路；10 cells 約 40%（L4）。vSLAM 單實例 8 GB GPU 記憶體、約 40 Mbps（RGB-D 1280×720、15 FPS）；3 個實例需 24 GB。Fig. 7：Case 2 邊緣 GPU 100%、回程 5 Mbps、雲端 GPU 24%；Case 2-Alt 邊緣 40%、回程 120 Mbps、雲端 60%。探針通訊延遲兩方向皆 < 16 µs（Fig. 6，「in a well tuned system」）。文中另一句背景數字：vRAN 利用率 < 50%（引 [20] Nvidia 文章，非本文量測）。
- AI 部分是什麼：**推論**。SpotLight（AI-based RAN 異常偵測，**RAN 用 AI 模型**，AI-for-RAN）＋Nvidia Isaac ROS visual SLAM（AI-on-RAN，非 RAN 用）。兩者都需 GPU。**沒有訓練**實驗（runtime 敘述中提到 inference or training tasks 屬設計要求）。
- 共用機制：orchestrator 依 GPU 與網路需求做**放置／遷移**（整個應用搬去邊緣或雲端），不是同卡細粒度切分；同卡上 10 個 SpotLight 實例如何共用：檔上未寫（未提 MPS／MIG）。設計面提到 admission control、CPU 用 Linux deadline scheduler、應用要申請「a fraction of the CPU time or the GPU area」。
- 作者描述實驗設定與其限制的逐字原句：
  - "For our evaluation, we consider a setup composed of a far edge location with a single HPE DL110 Linux server equipped with an Nvidia L4 GPU, with 24GB of memory, and an Azure cloud VM equipped with an Nvidia A100 GPU with 40GB of memory." （Sec. 6.2）
  - "By profiling the applications, we observe that SpotLight requires approximately 4% of the edge GPU and 500Kbps of network bandwidth for performing anomaly detection for a single 5G cell, when using the dataset provided by [25]." （Sec. 6.2）
  - "The two applications were chosen as representative examples of AI-for-RAN and AI-on-RAN scenarios, and they both require a GPU." （Sec. 6.2）
  - "To demonstrate the benefits of distributed AI orchestration, we developed a proof of concept orchestrator." （Sec. 6.2）
  - "It should be noted that the current reference implementation does not support WASM for deploying applications." （Sec. 6.1）
  - "To evaluate the efficiency of our far edge AI processor runtime under realistic conditions, we instrumented the popular open source RAN stack of srsRAN [24] with hooks that allow us to capture several important events across all the layers of the RAN (e.g., fronthaul packets, MAC scheduling events, PDCP packets, etc.), and to send back control decisions [17]." （Sec. 6.1）
  - "Furthermore, the far edge is resource constrained, with only a small fraction of CPUs available for AI applications, and with a small or no GPU present." （Sec. 5；論述）
  - "The vRAN is largely underutilized (< 50%) [20] due to overprovisioning and traffic inbalance [10]," （Sec. 1；二手數字，來源為 [20]；句子後半 "but AI can be leveraged to achieve sharing without violating the RAN's realtimeness [10, 11, 21]." 在文字檔中被 Fig. 1 文字隔開）
  - "All AI applications deployed on the processor runtime need to request a fraction of the CPU time or the GPU area." （Sec. 5；設計，非實作量測）
- 公開 trace／資料集：SpotLight 的資料集（「the dataset provided by [25]」，Sun 等，MobiCom 2024；本檔未給連結）。程式：https://github.com/microsoft/jrt-controller 、https://github.com/microsoft/jrtc-apps 、https://github.com/microsoft/jbpf 。
- 屬哪一類：**G（不屬 A–F）**：GPU 上無 RAN 佔用；RAN（srsRAN）是資料來源與控制對象，共用的是「RAN 用 AI 推論」與「非 RAN AI 推論」之間的 GPU，以放置決策處理。若只看 Sec. 6.1 則有真 RAN 堆疊（A 的要素），但未與 AI 的資源共用一起量。
- 能證明什麼／不能證明什麼：能證明「RAN 用 AI 模型的推論佔用可用『每 cell 佔 GPU 百分比』表示並隨 cell 數線性疊加」（L4 上 SpotLight 約 4%／cell、10 cell 約 40%），這是把推論負載寫成「每 cell × cell 數」的一個有出處的例子；也能證明以離線資料集驅動 RAN 用 AI 推論是被採用的做法。不能證明：RAN 網路功能本身的佔用；同卡細粒度共用；訓練共存；A40 上的數字；該 4% 的量法細節（只寫 profiling）。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–997 行全讀）

---
### 總表（T1）
| 篇 | 類別 | RAN 佔用如何放入 | 負載來源 | AI | 訓練與 RAN 同時 |
|---|---|---|---|---|---|
| ScaleRAN 2610.23072 | B | 只跑 cuPHY LDPC 解碼（LDPCSim） | 自產合成 trace（CBR／sin／三角／突發；105×3000＋8×10000 slots） | 推論，非 RAN 用（ResNet、MLP、LLM） | 否 |
| Workload-Aware 2610.31627 | A（AI 端為合成佔位） | 真 OCUDU gNB＋USRP＋手機，20 MHz 1×1 | UDP 30 Mbps、一支手機 | 無真 AI；1 ms GPU 工作／9 ms 睡眠的合成 co-runner | 否 |
| Polese 2507.06911 | A＋F | 真 Aerial PHY＋OAI；MIG 給 RAN 40 GB | UE 流量（細節未寫） | LLM 推論＋CNN/ResNet 現場訓練（CIFAR-100），非 RAN 用 | **是** |
| dApps 2605.05426 | A（共用 CPU） | 真 OAI v2.3.0＋RF simulator，20 MHz | rfsim UE（細節未寫） | RAN 用模型推論（FCN、Xception）2–16 並行 | 否 |
| Sionna RK 2505.15848 | A（平台介紹） | 真 OAI＋USRP B210＋商用 UE，Jetson | 真 UE（細節未寫） | RAN 用模型推論（神經接收機，inline） | 否 |
| AI-RAN on NPUs 2607.04224 | G | 無共用；只有 OFDM 基頻鏈在 NPU | 隨機位元、200 個 OTA 訊框 | 無 | 否 |
| DecodeX 2511.02952 | B 素材／G | 只跑 LDPC 單元測試，無 AI | MCS×SNR×PRB 掃描 | 無 | 否 |
| Distributed AI 2410.03747 | G | GPU 上無 RAN；srsRAN 為資料來源 | SpotLight 資料集（離線） | RAN 用模型推論（SpotLight 4%／cell on L4）＋vSLAM | 否 |


---

# 附錄 F（原始紀錄 rec_T2.md）

## 研讀紀錄 T2（H2 組，第二輪讀者）

主題：RAN 佔用如何放進「RAN 與 AI 共用運算資源」的實驗。以下 11 篇皆以 txt/ 文字檔從頭讀到尾。

### AI-RAN 技術經濟模型（arXiv:2603.28680v3）
- 題名／作者（照檔）：A Techno-Economic Framework for Cost Modeling and Revenue Opportunities in Open and Programmable AI-RAN／Gabriele Gemmi, Michele Polese, Tommaso Melodia（Northeastern University）
- 年份與發表狀態（照檔）：檔首印「THIS PAPER HAS BEEN ACCEPTED FOR PUBLICATION ON THE 35TH INTERNATIONAL CONFERENCE ON COMPUTER COMMUNICATIONS AND NETWORKS (ICCCN 2026). © 2026 IEEE.」；arXiv:2603.28680v3 [cs.NI] 14 May 2026。
- 硬體（GPU 型號張數、CPU、RAM、編排）：無實機實驗，純數值模型。模型中的平台取自公開基準與廠商規格（Table I）：Supermicro ARS-111GL（GH200，Aerial，$45000、1200 W）；EGX74I／DL110（VRB1 FEC 加速器，FlexRAN，$6000／$7200、300 W）。編排：檔上未寫。
- RAN 部分是什麼：只把「Layer-1 基頻處理容量」當成一個量（baseband capacity B = LDL × NC × BW，式 (1)），以「每台伺服器（＝一顆 GPU）可承載多少 MHz」表示；沒有跑任何 RAN 軟體。
- RAN 的負載怎麼產生：使用者需求驅動的模型。每用戶下行速率 Ruser(0)=300 Mbps（IMT-2030，[29]）× 年成長 ρR × 正規化每小時曲線 λRAN(h)；λRAN(h) 來自米蘭實測資料集 [31]（Barlacchi et al., Scientific Data 2015）。面積需求 Darea = ρpop·ηpen·αBH·Ruser（式 (4)）。Table II 參數（逐字值）：Population density 7500 /km2 [34]；Smartphone penetration 80% [35]；Busy-hour concurrency 10% [36]；Per-user downlink rate 300 Mbps [29]；Avg. spectral efficiency 9 bit/s/Hz [37]；L1/L2 overhead 20% [38]；PUE 1.5 [39]；Electricity cost 0.04 $/kWh [40]；RAN demand growth factor 1.2 [41]。
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：以「整台伺服器／整顆 GPU」為單位，GRAN(w,h)=⌈A·Darea(w,h)/Cnet⌉（式 (6)），Cnet = B·SE·(1−ηOH)（式 (5)）。Table I：GH200＋Aerial，4/4 層 × 40 cell × 100 MHz＝16000 MHz（[21]）；16/8 層 × 6 cell × 100 MHz＝9600 MHz（[22]）；1:3 macro:micro 加權平均 14400 MHz／伺服器。FlexRAN＋VRB1：16/8 × 6 cell × 100 MHz＝9600 MHz；4/4 × 36 cell × 10 MHz＝1440 MHz；4/4 × 18 cell × 20 MHz＝1440 MHz；加權 3480 MHz。結果：Scenario 1 RAN 平均佔 15 GPU；Scenario 2 部署時約 15 GPU、十年末約 100 GPU（Fig. 5）。皆為模型輸出，非量測。
- AI 部分是什麼：外部租戶的 LLM 推論（Llama 3.1 70B FP8；TGPU(0)=37 tok/s [42]、ρmax=23.5 req/GPU [43]、T̄req=969.17 [32]）。不是 RAN 用的 AI 模型。無訓練；fine-tuning 只在未來工作被提到。
- 共用機制：無 GPU 內共享機制；以「整顆 GPU 依小時切換」計：Gfree(w,h) = Gtotal − GRAN(w,h)（式 (9)）。未提 MIG／MPS。
- 作者描述實驗設定與其限制的逐字原句：
  - （Abstract）"In this paper, we present a techno-economic analysis of AIRAN deployments by combining publicly available benchmarks of 5G Layer-1 processing on heterogeneous platforms—from x86 servers with accelerators for channel coding to modern GPUs— with realistic traffic models and AI service demand profiles for Large Language Model (LLM) inference."
  - （§III-B）"Table I summarizes the baseband processing capacity and economic efficiency of representative server platforms from publicly available benchmarks and vendor specifications."
  - （§III-B）"The GPU-based ARS-111GL achieves 9600 MHz in the macro-cell configuration and up to 16 GHz in micro-cell mode, both at a platform cost of $45000 and 1200 W power draw."
  - （§IV）"The weekly profile λRAN (h), derived from empirical urban macro-cell measurements [31], is shown in Fig. 3."
  - （§IV）"Because the cluster is dimensioned to a fixed peak, servers are partially idle at all other times and their spare capacity is available for AI workloads."
  - （§VII-A）"In Scenario 1, RAN demand is constant and consumes on average 15 GPUs throughout."
  - （§V）"To characterize temporal demand patterns and per-request workload, we use the BurstGPT dataset [32], a real-world trace of LLM inference requests containing timestamped records with input token counts."
  - （§VIII 限制）"The LLM demand model assumes a single workload type (LLMs); incorporating heterogeneous AI workloads such as image generation, embedding computation, or fine-tuning jobs would broaden the revenue base and potentially smooth the demand profile."
  - （§VIII 限制）"Finally, the analysis also assumes a single geographic market with synchronized RAN and LLM diurnal patterns;"
- 該篇用到的公開 trace／資料集：(1) 米蘭多來源資料集 [31] G. Barlacchi et al., "A multi-source dataset of urban life in the city of Milan and the Province of Trentino," Scientific Data 2015, https://doi.org/10.1038/sdata.2015.55 —— 用來導出 RAN 每小時（週）曲線 λRAN(h)。(2) BurstGPT [32] arXiv:2401.17644 —— LLM 請求的時間戳與 token 數。程式：www.github.com/wineslab/AIRAN-revenue-model。
- 屬 A–F 哪一類：E（數值模型；RAN 需求以「每台伺服器的 MHz 容量＋每小時流量曲線」換算成整數顆 GPU）。
- 能證明什麼／不能證明什麼：能證明——以「公開基準的每伺服器 cell 容量＋實測日夜流量曲線（米蘭資料集）」換算 RAN 佔用隨時間變化，是已被會議接受論文採用的建模方式；Table I 的 Aerial 容量數字（GH200：4T4R 40 cell／16 層 6 cell，100 MHz）可作為引用點（但其來源是 NVIDIA 部落格與文件 [21][22]，本篇只是轉引）。不能證明——同一顆 GPU 內 RAN 與 AI 並存時的干擾或佔用比例（本篇粒度是整顆 GPU／整台伺服器、小時級）；也沒有訓練與 RAN 同時出現的情境。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1449 行全讀，含參考文獻）

### Control-Compute Contract（arXiv:2610.04578v1）
- 題名／作者（照檔）：Control-Compute Governance in Agentic AI-RAN: AI Agents as Both Controllers and Workloads／Le Xia, Rose Qingyang Hu, Yuan Zhou, Haijian Sun（Virginia Tech；University of Georgia）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2610.04578v1 [cs.NI] 3 Oct 2026」，無刊登註記（內文自稱 "this article"）。
- 硬體：NVIDIA DGX Spark（GB10 GPU，一顆，RAN 的 LDPC 解碼與 LLM 同卡）；USRP-2901 射頻前端；一個商用 5G 模組。CPU 核數／RAM／編排：檔上未寫。
- RAN 部分是什麼：OpenAirInterface gNB（O-CU 與 O-DU 聚合），**只有上行 LDPC 解碼在 GB10 GPU 上**；Near-RT RIC 經 E2 連接。其他 PHY 功能在哪裡跑：檔上未寫。
- RAN 的負載怎麼產生：(1) OTA 段：一個商用 5G 模組經 USRP-2901 無線接入，上行速率設定 1 Mbps；30 kHz 子載波間隔（slot 0.5 ms）；cell 數 1；頻寬、天線數檔上未寫。(2) 個案研究段（模擬）：上行 active／quiet 期間平均 3 s／2 s，只有 active slot 有 LDPC 解碼；四個 MCS 指標對應每個 active 0.5 ms slot 有 1–4 個 LDPC code block（引 TS 38.214 [14]）；代理人每 30 s 啟動一次 LLM 推論；每個設定跑四次、每次 4000 s。
- RAN 佔多少資源、怎麼量或怎麼設定：不報 RAN 的 GPU 佔用率，而是量「解一個上行 LDPC code block 所花的 GPU 時間」。LLM 僅載入不推論時約 175 µs；LLM 連續推論時約 1.4 ms（約八倍）；以 25%／75% 的 emulated GPU load 取代 LLM 時介於兩者之間。1278 個樣本；以 500 µs（一個 slot）為參考線，基準 99.9% 樣本低於 500 µs，LLM 連續推論時只有 6.9%。測試為 19 個連續 90 秒 time frame。模擬段的 PHY time budget 設為「illustrative 2-ms」，f* 取使解碼時間以 99% 機率落在預算內的最大比例。
- AI 部分是什麼：只有推論。Qwen2.5-7B，以 llama.cpp 服務，常駐同一顆 GPU，持續對 gNB 控制任務做推理（即「RAN 用的 AI」：LLM 驅動的 xApp／代理人）。無訓練。另有「emulated GPU load 25%／75%」作為 LLM 的替身（文中未說明用什麼工具產生）。
- 共用機制：OTA 段為無治理的同卡並行（未提 MIG／MPS／時間切片設定）。提出的合約以「f ∈ [0,1]＝共享運算池分給 LLM 的比例」做准入控制；模擬段假設推論時間＝全池推論時間 ÷ f。實際以何機制實現 f：檔上未寫。
- 作者描述實驗設定與其限制的逐字原句：
  - （§II-C）"Specifically, the OTA deployment on the right of Fig. 1 comprises an NVIDIA DGX Spark, an OpenAirInterface gNB with aggregated O-CU and O-DU functions running the uplink LDPC decoding on a GB10 GPU, and a Near-RT RIC connected over E2."
  - （§II-C）"In addition, a commercial 5G module is wirelessly attached through a USRP-2901 front end with a configured 1-Mbps uplink rate, and the GPU time consumed in decoding an uplink LDPC code block serves as the PHY processing-time metric."
  - （§II-C）"The test spans 19 consecutive 90-s time frames, and each places the GPU under a certain test condition, covering no LLM loaded, LLM loaded but not reasoning, an emulated GPU load of 25% or 75% in place of the LLM, and LLM reasoning continuously."
  - （§II-C，Fig. 2(a)）"With continuous LLM inference, the time rises to about 1.4 ms, approximately eight times the baseline level, while that under emulated GPU loads"（原文此處被圖文字打斷，後接 "falls in between."）
  - （§II-C）"The direct LLM-PHY contention described above is first put to an OTA test, which targets only the first coupling path, since the action-to-workload link of the second is already evidenced in [9]."
  - （§IV）"Consider an AI agent that serves as the uplink MCS controller of the gNB, where uplink active and quiet periods average 3 s and 2 s, respectively, with LDPC decoding only in active slots to trigger admission rechecks under R1."
  - （§IV）"Four MCS indices are set therein corresponding to one to four LDPC code blocks per active 0.5-ms slot [14]."
  - （§IV）"Accordingly, the duration of an admitted inference is approximated as the OTAmeasured full-pool inference duration divided by its granted fraction."
  - （§IV）"For tractability, the operator requirements are considered met, and thus a verified MCS selection is always available under R2."
  - （§V 限制）"This work does not quantify how much additional LLM reasoning improves the quality of gNB control in tasks involving operator intent and changing RAN conditions."
  - （§V 限制）"In practical O-RAN deployments, the PHY processing cost calibrated in Section IV may drift over time, while the compute occupied by an ongoing inference is released only some time after a stop request."
- 該篇用到的公開 trace／資料集：無。流量為單一 UE 的固定 1 Mbps 上行與合成的 active／quiet 樣態。
- 屬 A–F 哪一類：A（真 OAI gNB＋USRP＋商用 UE，LDPC 與 LLM 同卡）＋D（以 25%／75% emulated GPU load 作替身——但替的是 LLM 而非 RAN）＋E（以 OTA 量測校準的模擬個案：RAN 需求＝每 slot 1–4 個 code block、active／quiet 3 s／2 s）。
- 能證明什麼／不能證明什麼：能證明——(a) 在同一顆 GPU 上，推論工作會使 GPU 上的 LDPC 解碼時間變成約八倍（GB10、單 UE、1 Mbps 上行、30 kHz SCS）；(b) 「以固定百分比的合成 GPU 負載取代一方工作負載來量對另一方的影響」是該文採用的手法；(c) 「先實測校準、再以參數化的 PHY 負載（code block 數／slot、active／quiet 週期）跑模擬」有先例。不能證明——RAN 佔多少 GPU（未報佔用率）；多 cell／高流量情況；合成負載可代表 RAN（該文合成負載代表的是 LLM）；與訓練並存的情況（無訓練）。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1022 行全讀）

### Agentic SemS（arXiv:2610.07829v1）——判定不相關，縮短寫
- 題名／作者（照檔）：Agentic Semantic Sensing for Resource-Adaptive AI-RAN／Zhongqin Wang, Xiaoqi Zhang, Nan Yang, Kai Wu, J. Andrew Zhang, Y. Jay Guo
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2610.07829v1 [cs.AI] 6 Oct 2026」，無刊登註記（註腳："The source code will be made publicly available upon acceptance."）。
- 一句內容：以因果 Transformer＋效用網路，依語意信念閉迴路選擇「感測 profile」與提早結束感測；在 Widar3.0（WiFi CSI／RSSI 手勢資料集）上以六個離線模擬的感測 profile 評估，成本是自訂的正規化「感測資源指標」。
- 為何不相關：G＝不屬 A–F。全文沒有 RAN 元件與 AI 工作負載共用運算資源的實驗——沒有 RAN 軟體、沒有 GPU／CPU 佔用量測、沒有硬體描述；「AI-RAN」只是應用情境的名稱，RAN 的角色僅是抽象的「communication-feasible profile set」（式 (1)）。資料為 WiFi（Intel 5300 網卡，5 GHz）而非蜂巢式 RAN。所謂資源成本是相對指標而非實測。
- 佐證原句：
  - （§V-A-1）"We use Widar3.0 [31] for six-class WiFi gesture recognition."
  - （§V-A-2）"For each source recording, all profile observations are generated offline and temporally aligned over their common interval so that the same CPI represents the same underlying time interval"
  - （§V-A-3）"The resulting cp is a relative resource index rather than a measurement of physical energy consumption."
  - （§VI）"Future work will dynamically update the communication-feasible profile set and evaluate end-to-end energy, latency, signaling overhead, and control overhead on physical AI-RAN platforms."
- 用到的公開資料集：Widar3.0 [31]（165,724 筆、六種手勢、16 位受測者）。
- 能證明什麼／不能證明什麼：對「如何代表 RAN 佔用」無可引用之處。
- 核對：✓全（1–2428 行全讀）

### Signaling-storm 多時間尺度編排（arXiv:2611.03406v1）
- 題名／作者（照檔）：From Reactive to Agentic Resilience: Multi-Timescale AI-RAN Orchestration Under Signaling Storms／Sotiris Chatzimiltis, Mahdi Boloursaz Mashhadi, Mohammad Shojafar, Rahim Tafazolli（5G/6GIC, University of Surrey）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2611.03406v1 [cs.NI] 2 Nov 2026」，無刊登註記。
- 硬體：無實機；離散事件模擬器（https://github.com/sotirischatzimiltis/AI-for-RAN-Resilience）。GPU／CPU／RAM：檔上未寫。LLM 為外部商用模型 API（GPT-5.4-Mini、GEMINI-3.1-Flash-Lite、QWEN3.7-Plus、CLAUDE-HAIKU-4.5、GPT-4o-Mini），以每次評估的延遲與美元成本計。
- RAN 部分是什麼：只模擬「UE 初始附著（RRC Setup Request／Setup／Setup Complete，M=3 則控制面訊息）在 vCU／vDU 的處理」，以 M/M/c 排隊（c 台平行 server）表示；不含 PHY、不含 GPU。
- RAN 的負載怎麼產生：合成樣態＋真實活動人數換算。到達率 λ(t) 由平靜基準（約 20 UEs/s）以 step 或 ramp 上升再回落；惡意 botnet ramp＋良性排程活動 step。人群→負載：λ = ϕN/Trw，ϕ≈0.2、Trw≈60 s，83,664 人 → 約 279 UEs/s。十二個真實活動（Wembley 等場館的球賽、演唱會）只取其「實際到場人數」當真值；出處檔上未寫。重試：T300=1000 ms、退避至多 500 ms、K=5、botnet Tb=200 ms。
- RAN 佔多少資源、怎麼量或怎麼設定：全為模型參數（Table S1）：cmax=16 台 server；Tp=30 ms（CU/DU 內部處理總時間）；Doneway=1.6 ms（O-FH ∼100 µs 級 [20]＋F1-C 1.5–10 ms 下界 [21]）；滿池容量 cmax·µ ≈ 459 UEs/s；供裝延遲 τprov ∈ {0,2,5,10} s。**共享運算競爭以參數式表示**：佔用率 ω=b/κ（b＝忙碌的 attach worker 數，κ=cmax），ω ≤ ωth=0.65 時不變慢，超過後處理時間線性上升至 1+a 倍，a ∈ {0.5, 1.0}；只影響處理時間 Tp，不影響傳輸延遲。ωth 與 a 的來源依據：檔上未寫（未引文獻或量測）。結果：穩定邊界由約 459 UEs/s 移至 321（a=0.5）與 247 UEs/s（a=1.0）。
- AI 部分是什麼：LLM 推論（Non-RT 代理人與 SMO orchestrator），屬「RAN 用的 AI」（控制面決策），但**不在被模擬的共享運算池上**——競爭模型中的佔用只來自 attach worker 自己；文中說池子「shared with other workloads」，但其他工作負載並未被個別建模。無訓練。
- 共用機制：無（參數式 slowdown 函數；無 MIG／MPS／pinning）。
- 作者描述實驗設定與其限制的逐字原句：
  - （§II-B）"In AI-RAN, the virtualized CU (vCU) and virtualized DU (vDU) processing runs on a finite compute pool shared with other workloads, so its speed depends on the pool load."
  - （§II-B）"A shared pool runs undisturbed while it has headroom and only contends once heavily loaded, so the processing time is the same up to a threshold ωth and then rises linearly,"
  - （§II-B）"We assume that only the processing part of the service time is affected, while the transport delay M Doneway stays fixed,"
  - （§II-B）"Because the pool size is κ = cmax , contention begins only when most servers are busy (ωth = 0.65), which happens when the controller provisions heavily."
  - （§II-A）"so a crowd of 83,664 maps to about 279 UEs/s."（前半句：ϕ ≈ 0.2、Trw ≈ 60 s，λ ≈ N/300）
  - （§II-A）"Because the same mapping converts both the true attendance and every controller’s estimate into load, its constant does not favor any controller and only sets the load scale, which we fix so that the largest events approach cmax µ."
  - （§V-E）"A site cannot observe the occupancy of a shared pool, so the controller plans against the nominal µ and contention acts as an exogenous stressor."
  - （§VI 限制）"Validating the framework on a real Open RAN testbed under live signaling load remains the ultimate test."
  - （§VI）"as is reducing the signaling and compute footprint of the agent, especially where it shares the pool with the radio functions it protects."
- 該篇用到的公開 trace／資料集：無正式 trace。十二個真實活動名稱與到場人數（Table III／Fig. 6），來源檔上未寫。
- 屬 A–F 哪一類：E（離散事件模擬；RAN 的運算需求＝每次附著的處理時間 Tp 與 server 數，共享競爭＝門檻式線性 slowdown 參數 ωth、a）。
- 能證明什麼／不能證明什麼：能證明——有論文以「門檻＋線性 slowdown」的參數式函數代表共享池上的 RAN 控制面處理變慢，並做敏感度掃描（a=0／0.5／1.0）。不能證明——參數值有實測依據（ωth=0.65、a、Tp=30 ms 均未給量測來源）；GPU 共享；AI 工作負載與 RAN 真的搶同一資源（AI 不在池內）；訓練並存。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–2783 行全讀，含附錄 prompts、Table S1/S2、補充證明）

### SLA-LLM（arXiv:2602.23722v1）
- 題名／作者（照檔）：SLA-Aware Distributed LLM Inference Across Device-RAN-Cloud／Hariz Yet, Nguyen Thanh Tam, Mao V. Ngo, Lim Yi Shen, Lin Wei, Jihong Park, Binbin Chen, Tony Q. S. Quek（SUTD）
- 年份與發表狀態（照檔）：檔上印「Accepted to IEEE INFOCOM Workshops 2026 (6G AI-RAN 2026), Tokyo, Japan.This arXiv version is a preprint / author version.」；arXiv:2602.23722v1 [cs.NI] 27 Feb 2026。
- 硬體：RAN-edge＝3× GH200（Red Hat OpenShift），每顆 GPU 96GB、MIG 啟用（Table II 該列另寫 "NVIDIA H100 MIG enabled"，照檔）；裝置層 Jetson Orin NX；雲端 AWS Mumbai p5.4xlarge（NVIDIA H100）。編排：OpenShift／Kubernetes＋NVIDIA GPU Operator＋PriorityClass。CPU 核數／RAM：檔上未寫。
- RAN 部分是什麼：5G SA；OAI O-CU／O-DU（高層）＋NVIDIA Aerial 5G low O-DU（GPU 上的 L1），RU 經 Split 7.2x 前傳連接，PTP 同步；本地分流 dUPF；E2→FlexRIC。全部容器化。
- RAN 的負載怎麼產生：真 RU＋真 UE（Jetson Orin NX 為 client）；以 iperf 流把下行打到飽和（目標 200 Mb/s）；numerology µ=1（0.5 ms slot，SlotInd 2000 s−1）。cell 數、頻寬、天線數：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：**靜態設定**——三台中的一台切成 2×3g.48GB，其中 1×3g.48GB 保留給 Aerial low O-DU（即 96GB GH200 的一半）；另兩台切 2×1g.12GB＋1×2g.24GB＋1×3g.48GB 給推論。MIG 配置全程固定不重配。Aerial 在該 slice 內實際用掉多少（利用率）：檔上未報數字（僅列「GPU/MIG util」為記錄項目）。RAN 健康以代理指標量：SlotInd rate 中位數 1999.9–2000.0 s−1（P01 ≥ 1998.9）、U-plane On-time 中位數 99.984%（P05 ≥ 99.954%）、DL 198–200 Mb/s、封包遺失 <1%，N=0…20 皆然。
- AI 部分是什麼：只有推論。vLLM 服務 Qwen2.5-VL（3B／7B × FP16／AWQ／W4A16／W8A8），為 AI-on-RAN 的具身導航 VLM 服務，不是 RAN 用的 AI。無訓練。
- 共用機制：MIG 硬隔離（Aerial 與推論不共用任何 MIG instance；Kubernetes device plugin 每 pod 獨占一個 slice）；PriorityClass 做層級搶占。明確未做 MPS／time-slicing 對照。
- 作者描述實驗設定與其限制的逐字原句：
  - （§II-A）"GPU resources are managed via the NVIDIA GPU Operator with Multi-Instance GPU (MIG) enabled [13], pinning Aerial to reserved MIG slices and assigning inference pods to disjoint slices for hardware isolation."
  - （§II-D）"Across the three servers, two nodes use the split 2×1g.12GB + 1×2g.24GB + 1×3g.48GB, while the third node uses 2×3g.48GB, with one 3g.48GB slice reserved for Aerial low O-DU."
  - （§II-D）"No MIG instance is shared between Aerial and inference, and MIG profiles remain fixed (no reconfiguration) throughout all runs for all experiments."
  - （§III-E-2）"To evaluate RAN stability, we run N ∈ {1, 5, 10, 15, 20} concurrent inference processes while saturating downlink traffic using an iperf flow."
  - （§III-E-2）"We keep RU/DU/CU configuration, UE location, and traffic load constant; only vLLM placement changes."
  - （§III-A）"we capture a 2.5-minute firstperson video sequence from the robot-mounted camera and replay it with a fixed inter-request interval of 0.5,s."
  - （§V-A 限制）"With MIG disabled, Red Hat OpenShift exposes GPUs as exclusive scalar resources (e.g., nvidia.com/gpu); thus NVIDIA Aerial low O-DU typically claims the full GPU and prevents co-scheduling an inference pod on the same device"
  - （§V-A）"A practical “no-isolation” baseline would therefore require enabling GPU oversubscription (CUDA Multi-Process Service (MPS) or CUDA time-slicing), which multiplexes a GPU across pods without hardware memory/fault isolation."
  - （§V-A）"Prior work reports that conventional GPU sharing can destabilize virtualized RAN (vRAN) timing under contention, motivating hard isolation for production co-location [8]."
  - （§II-B）"We do not implement or evaluate an online orchestrator in this paper."
- 該篇用到的公開 trace／資料集：無公開 trace。AI 請求為自錄的 2.5 分鐘機器人第一人稱影片，以 0.5 s 間隔重播（每 run 約 300 請求，三次重複）；RAN 負載為 iperf 飽和下行。
- 屬 A–F 哪一類：A（真 Aerial＋OAI＋RU＋UE，同機同卡）＋F（固定 MIG：3g.48GB 留給 RAN）。
- 能證明什麼／不能證明什麼：能證明——(a) 「把 GPU 的固定一份（96GB GH200 的 3g.48GB）靜態保留給 L1、其餘給推論」是被研討會接受的真實測試床做法；(b) 在 MIG 隔離下，飽和下行＋至多 20 個並行推論 client，DU 時序代理指標無可觀察的劣化；(c) 作者自己把 MPS／time-slicing 歸為「軟性多工」並說明未做該對照。不能證明——RAN 實際利用率（未報）；MPS 下的情況（未做）；多 cell；訓練與 RAN 並存；無 MIG 的 GPU（如 A40）上的行為。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–867 行全讀）

### Adaptive AI Model Partitioning over 5G（arXiv:2509.01906v1）
- 題名／作者（照檔）：Adaptive AI Model Partitioning over 5G Networks／Tam Thanh Nguyen, Tuan Van Ngo, Long Thanh Le, Yong Hao Pua, Mao Van Ngo, Binbin Chen, Tony Q. S. Quek（SUTD）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2509.01906v1 [cs.NI] 2 Sep 2025」，無刊登註記；註腳稱原型曾在 MWC Barcelona 2025 的 AI-RAN Alliance 攤位展示。（另：本批 s1_2602.23722 的參考文獻 [5] 把它列為 "in 2025 IEEE Globecom, 2025"——那是他篇的引用寫法，不是本檔所印。）
- 硬體：GPU 伺服器 512GB RAM＋**2× NVIDIA A40**（承載 tail model；Fig. 1 把 Aerial High PHY、OAI CU/DU、5G Core、頻譜感測與吞吐估計器、tail model 都畫在同一個「GPU Server」方塊內）。UE 端為 4GB RAM、2 CPU 核的 VM，經 Pegatron 5G dongle 或 Keysight UE-SIM 接入。CPU 型號、編排：檔上未寫。A40 兩張各自跑什麼（Aerial 與 tail model 是否同卡）：檔上未寫。
- RAN 部分是什麼：NVIDIA Aerial CUDA-Accelerated RAN（Aerial High PHY 在 GPU）＋OAI CU（RRC/PDCP）＋OAI DU（RLC/MAC）＋5G Core；Aerial Data Lake 擷取前傳 IQ；xApp 每 0.1 s 從 Near-RT RIC 取數據。
- RAN 的負載怎麼產生：真 UE（Pegatron 5G dongle）或 Keysight UE Simulator；iPerf3 上行（高載 128 Mbps／低載 1 Mbps）；干擾源三種：Keysight 訊號產生器（jammer）、鄰近 5G 基地台、鄰近 UE；OTA（法拉第籠內）與 conducted 兩種模式。CNN 輸入形狀顯示 273 PRB × 12 子載波 × 14 符號（即 273 PRB 的載波）；cell 數 1（另有 1 個干擾鄰 cell）；頻寬（MHz）、天線數：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：檔上未寫（無任何 GPU／CPU 佔用數字，也未量 AI 對 RAN 的影響）。
- AI 部分是什麼：推論。(1) VGG16 分割推論（head 在 UE、tail 在邊緣 GPU 伺服器；ImageNet 200 張／分割點）＝AI-on-RAN 應用；(2) LSTM＋CNN 的上行吞吐估計器（吃 KPM 與 IQ spectrogram）＝RAN 用的 AI 模型，其訓練為離線、未描述與 RAN 佔用同時發生。
- 共用機制：檔上未寫（僅一句稱 Aerial 框架可讓 AI 推論與 RAN 處理在共享 GPU 伺服器上並行；無 MIG／MPS／pinning 描述）。
- 作者描述實驗設定與其限制的逐字原句：
  - （§III）"This framework enables the concurrent execution of both AI inference and RAN processing on a shared GPU server, thereby optimizing resource utilization."
  - （§VI-A）"Tail model: Hosted on a high-performance GPU server with 512GB of RAM, and 2x NVIDIA A40 GPUs."
  - （§VI-A）"A virtual machine with 4GB RAM and 2 CPU cores simulates the limited resources of a mobile device."
  - （§III）"Experiments are conducted in both over-the-air (OTA) and conducted modes."
  - （§III）"In conducted mode, interference signals are directly injected into the RF path using splitters, combiners, and attenuators placed between the UE and the gNB."
  - （§IV-B）"In our experiment, we use the iPerf3 tool to measure the maximum achievable throughput between UE and Edge server under incremental noise levels"
  - （§VI-C）"Under the E2E delay-only objective (w1 = 1, w2 = w3 = 0), we simulate three throughput conditions: (i) 60 Mbps— excellent signal quality; (ii) 30 Mbps—stable network condition; and (iii) 15 Mbps—degraded signal quality or high interference."
- 該篇用到的公開 trace／資料集：ImageNet（200 張／分割點，用來量 P(l) 與 EUE(l)）。無 RAN trace。
- 屬 A–F 哪一類：A（真 Aerial＋OAI 堆疊與 AI 推論在同一 GPU 伺服器；但該文不研究資源共享，RAN 主要是通道與遙測的來源）。偏向「無共用量測；RAN 是資料來源與傳輸通道」。
- 能證明什麼／不能證明什麼：能證明——有論文在「2× A40 的 GPU 伺服器」上跑 Aerial CUDA-Accelerated RAN 並同機承載 AI 推論（與我們主機同型 GPU，可作「A40 能跑 Aerial L1」的旁證，但細節不足）。不能證明——RAN 在 A40 上佔多少、AI 與 RAN 是否同卡、共用機制、彼此干擾；全文無資源佔用數字。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1167 行全讀）

### Adaptive Swin Transformer Partitioning（arXiv:2604.23554v1）
- 題名／作者（照檔）：Adaptive Swin Transformer Partitioning over AI-RAN Networks／Tam Thanh Nguyen, Yong Hao Pua, Tuan Van Ngo, Mao V. Ngo, Jihong Park, Binbin Chen, Tony Q. S. Quek（SUTD）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2604.23554v1 [cs.NI] 26 Apr 2026」，無刊登註記；稱曾在 MWC Barcelona 2026 的 AI-RAN Alliance 攤位展示。
- 硬體：NVIDIA Grace Hopper GH200＋ConnectX-7 NIC（AI-RAN 節點，RAN 與 tail model 同平台）；LiteON O-RU（Open Fronthaul）；5G Core（Fraunhofer FOKUS Open5GCore）在另一台伺服器；UE 以無 GPU 筆電（i9-13900H、32 GB）＋Pegatron 5G dongle 模擬；Keysight Power Analyzer 量 UE 能耗。GH200 台數、編排：檔上未寫（僅稱沿用 [5]＝SLA-LLM 的 AI-RAN 節點設計）。
- RAN 部分是什麼：NVIDIA Aerial（L1，GPU）＋OAI O-CU（PDCP/RRC）＋OAI L2 DU（RLC/MAC），全部在 GH200；dUPF 與 AI-RAN 節點同處。
- RAN 的負載怎麼產生：真 O-RU＋真 5G dongle；上行傳的是分割推論的中間啟動值（壓縮後約 5–6 MB／幀）；以干擾／jammer 把干擾功率由 −40 dB 調到 −5 dB。cell 數、頻寬、天線：檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：檔上未寫數字。只說邊緣伺服器「allocates GPU resources via MIG-based partitioning」，MIG profile、RAN 拿哪一份：本檔未寫（指向 [5]）。未量 AI 對 RAN 的影響。
- AI 部分是什麼：推論。Swin Transformer backbone＋FPN／RPN／RoIAlign 偵測頭的即時影片物件偵測（AI-on-RAN 應用，非 RAN 用的 AI）；沿用前作的頻譜感測與吞吐估計器（RAN 用的 AI，本檔未描述其訓練）。無訓練與 RAN 並行的情境（明言不重新訓練模型）。
- 共用機制：MIG（僅一句，無 profile 細節）。
- 作者描述實驗設定與其限制的逐字原句：
  - （§V-A）"Edge Server (AI-RAN node): A high-performance NVIDIA GH200 platform that allocates GPU resources via MIG-based partitioning."
  - （§V-A）"Following the AI-RAN node design in [5], this node co-locates tail model execution with 5G RAN base station workload, enabling joint RAN processing and Edge AI inference on the same platform."
  - （§III-A）"The entire stack runs on an NVIDIA Grace Hopper GH200 platform with an NVIDIA ConnectX-7 NIC for hardware-accelerated processing, as shown in Fig. 1."
  - （§III-A）"We use a commercial-grade LiteON O-RU, connected to the base station via the Open Fronthaul (OFH) interface."
  - （§V-A）"The backhaul between the cUPF and Cloud AI is emulated using Linux Traffic Control (tc) by injecting a one-way delay of 100 ms with 5 ms jitter on each direction."
  - （§V-A）"For repeatable and fair benchmarking, we use a fixed 20-second prerecorded video clip to profile privacy leakage P (l) and UE energy consumption EUE (l) at each split point."
  - （§V-C 限制）"Rather than seeking a globally optimal split, this work studies the feasibility of representative split points to expose key trade-offs, motivating future automated split selection that accounts for network uncertainty, activation compression, and edge resource orchestration to enable robust online mode switching."
- 該篇用到的公開 trace／資料集：無；自錄 20 秒影片重播。
- 屬 A–F 哪一類：A＋F（真 Aerial＋OAI 與 AI 同一台 GH200，MIG 切分）；但資源共享不是研究對象，無佔用或干擾量測。
- 能證明什麼／不能證明什麼：能證明——同一團隊在後續工作中沿用「GH200＋MIG 切分，RAN 與邊緣推論同平台」的節點設計（作為 SLA-LLM 做法被重複使用的旁證）。不能證明——任何 RAN 佔用數字、MIG 比例、干擾情況。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–713 行全讀）

### O-WiN／Wireless Neural Processing（arXiv:2603.02109v1）——判定不相關，縮短寫
- 題名／作者（照檔）：Orchestrating Multimodal DNN Workloads in Wireless Neural Processing／Sai Xu, Kai-Kit Wong, Yanan Du, Hyundong Shin
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2603.02109v1 [eess.SP] 2 Mar 2026」，無刊登註記。
- 一句內容：以事件驅動模擬器，聯合排程「OFDMA 上行資源塊分配」與「多模態 DNN 在多核加速器（共享 NoC 頻寬）上的運算子排程」，比較 RTFS（先傳完再算）與 PACS（傳算重疊）的端到端 makespan。
- 為何不相關：G＝不屬 A–F。全文沒有 RAN 元件佔用運算資源：無線側只是「資料送達時間」的來源（每 slot 每子載波速率為 i.i.d. 合成樣本，1–10 Mbps），沒有基頻／DU／CU 運算，也沒有 RAN 與 AI 搶同一加速器；競爭只發生在 DNN job 之間的 NoC 頻寬。無 GPU、無實機；延遲與頻寬需求皆合成。AI 為推論，無訓練。
- 佐證原句：
  - （§V-A）"For wireless transmission, per-slot per-subcarrier achievable rates ρk,f,t are generated as independent and identically distributed (i.i.d.) samples within a range to simulate time-varying channels, and a suffix-mean predictor is used to estimate future effective rates."
  - （§V-A）"On the computing side, each job v ∈ V has a core-dependent latency Lv,c and a bandwidth demand bv,c , both synthetically generated as functions of the slice token size and the operator type."
  - （§V 註 3）"These synthetic inputs can be seamlessly replaced with real measurements."
  - （§I-A）"From a system perspective, the wireless channel fundamentally serves as the data-supply path during inference."
- 模擬參數（Table II，僅供備查）：K=6 模態；加速器 4 核；NoC 頻寬預算 1.0（正規化）；通訊步長 1 ms；每 slot 16 子載波；速率 1–10 Mbps；trace 長 8000 slot；核速度抖動 ±0.08；延遲縮放 ×6。作者未給這些值的外部來源。
- 用到的公開 trace／資料集：無。
- 能證明什麼／不能證明什麼：對「如何代表 RAN 佔用」無可引用之處；唯一可借的是「按需求比例分配共享頻寬」的事件驅動競爭模型（式 (21)），但對象是 DNN job 之間。
- 核對：✓全（1–1990 行全讀，分兩段）

### InferSlice（arXiv:2610.32638v1）——判定不相關，縮短寫
- 題名／作者（照檔）：InferSlice: A Reference Architecture for SLO-driven LLM Inference over a Telco Wide-Area Network／Juan Parra-Ullauri, Anthony Chiu, Hari Madhukumar, Zhaozhou Wu, Anderson Bravalheri, Alex Healing, Andy Corston-Petrie, Dimitra Simeonideou, Nektaria Efthymiou（BT Group；University of Bristol）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2610.32638v1 [cs.DC] 23 Oct 2026」；註腳印「This is a paper preprint. The final version may differ. The reported results and conclusions will not change.」無刊登處註記。
- 一句內容：在 JOINER 英國／愛爾蘭廣域測試床的六個 PoP（每台 VM 一張直通的 L40S 48 GB、16 vCPU、62 GiB）上，以 Run:ai 分數 GPU（0.5／1.5／3 GPU）、Kube-OVN 網路切片、KubeRay＋vLLM 提供三個服務層級的 LLM 推論，並量測 TP／PP／DP／prefill-decode 拆分跨 PoP 的可行邊界。
- 為何不相關：G＝不屬 A–F。全文沒有任何 RAN 元件在跑，也沒有 RAN 佔用運算資源；「telco」指的是電信商的廣域網與機房。作者明言 AI-RAN（RAN 與 AI 同機）是另一條路線，本文的 LLM 推論「不需要把運算放在無線邊緣」。GPU 上只有 LLM 推論的各層級互相共享；無訓練。
- 佐證原句：
  - （§2.3）"AI-RAN primarily targets the co-location of AI and RAN workloads at the radio edge, with its broader commercial opportunity depending on the emergence of latency-critical, edge-native applications such as physical AI, robotics, and autonomous systems."
  - （§2.3）"LLM inference presents a complementary opportunity that does not require compute to be placed at the radio edge."
  - （§4.3.1）"At the compute layer, Run:ai assigns each slice a fractional GPU project of 0.5, 1.5 and 3 GPUs, with 4, 8 and 16 CPU cores respectively, so that prioritisation is enforced without dedicating hardware to a tenant."
  - （§6.2 限制）"Compute heterogeneity is emulated through Run:ai’s fractional GPU scheduler."
  - （§6.2 限制）"Service tiers were realised through statically configured per-slice policies, so the evaluation shows that coordinated policy enforcement yields distinct and predictable regimes, but not that the control plane can select configuration and serving location dynamically under changing load;"
- 用到的公開 trace／資料集：ShareGPT（vLLM benchmark CLI，Poisson 到達；100 requests/s、並行 2–32）。無 RAN trace。
- 能證明什麼／不能證明什麼：對「如何代表 RAN 佔用」無可引用之處。旁證價值僅在：(a) 無 MIG 描述的 48 GB 卡（L40S）以 Run:ai 分數 GPU 做層級切分是被採用的做法；(b) 作者自承以靜態設定的 per-slice 政策評估、未做閉迴路控制。
- 核對：✓全（1–3465 行全讀，分三段，含附錄 A–D）

### Vitamin-E GPU spatial sharing（arXiv:2603.15042v4）——判定不相關（無 RAN），縮短寫；共用機制旁證另列
- 題名／作者（照檔）：Determinism-Preserving GPU Spatial Sharing with Vitamin-E／Zhenyuan Yang, Wenxin Zheng（Equal contribution）, Mingyu Li, Haibo Chen（Key Laboratory of System Software (Chinese Academy of Sciences)；Institute of Software, Chinese Academy of Sciences；University of Chinese Academy of Sciences；Shanghai Jiao Tong University）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2603.15042v4 [cs.DC] 5 Aug 2026」，無刊登處註記。（圖內殘留系統名「PROTEUS」，內文稱 Vitamin-E；檔上未解釋。）
- 一句內容：以 LD_PRELOAD 攔截 CUDA 呼叫，把每次 kernel launch 原樣（不改 grid／block）晚綁定到預先建立的 NVIDIA Green Context 池（階層式、以 SM 數為單位），在訓練＋訓練、訓練＋LLM 推論同卡時做空間共享，並保證輸出逐位元相同。
- 為何不相關：G＝不屬 A–F。全文沒有 RAN、基頻或任何電信工作負載；同卡的兩方都是 ML（訓練／LLM 推論）。對「如何代表 RAN 佔用」無可引用之處。
- 可作旁證的事實（共用機制、訓練與推論同卡）：
  - 硬體：端到端共置實驗用 H20（單卡，分散式訓練用 8 張）；決定性驗證、機制／政策／開銷量測用單張 H200。
  - 混合負載：ResNet／BERT 訓練為背景，Llama 3／GPT-J 推論為前景；即「訓練與延遲敏感推論同卡」確有實測，但延遲敏感方是 LLM 推論（p99 以秒計），不是 RAN。
  - 比較對象：temporal sharing、MPS、MIG、Orion、Salus；混合負載另加作者自行重做的 LithOS。
  - 預留：TPOT-First 政策常駐一塊專屬 SM 份額給 decode，不足時先排空重疊的 best-effort 配置再換寬的；作者稱大小由離線 profile 決定，檔上未給 SM 數值。
  - 開銷（H200，BF16 GEMM）：原生 p95 404 µs；即時建立 context 2.069 ms（+412.1%）；階層池預建 407 µs（+0.7%）；池佔 GPU 記憶體 1,163 MiB、主機 RSS 318 MiB（MPS-Pool 為 2,533 MiB／552 MiB）。
- 佐證原句：
  - （§7.1）"End-to-end colocation experiments use H20 GPUs."
  - （§7.1）"The mixed suite pairs ResNet and BERT training [20, 30] with Llama 3 and GPT-J inference [25, 60]."
  - （§4.3）"In the CUDA backend, it comprises an NVIDIA Green Context plus associated backend streams and workqueue state [45]."
  - （§7.3.2）"Using geometric means across workloads, Vitamin-E reduces inference p99 latency by 8.1–58.4% and achieves 1.05–1.36× the background-training throughput of the compared systems."
  - （§7.1，作者自述限制）"While this may not capture all optimizations in the original implementation, our goal is to compare against the structure-altering approach."
  - （§8 Discussion，作者自述限制）"Vitamin-E currently disables CUDA Graph replay [46] and focuses on eager submission, which remains common for dynamic shapes and online serving."
- 用到的公開 trace／資料集：Azure LLM Trace 2024、LongBench、BurstGPT（僅 LLM serving 政策評估）。無 RAN trace。
- 能證明什麼／不能證明什麼：能證明「訓練作背景、延遲敏感推論作前景」的同卡空間共享在 H20／H200 上有實測，且 MPS／MIG 等固定綁定被當作基線。不能證明任何與 RAN 佔用、子毫秒級 slot 期限有關的事；也未在 A40 或 vGPU 環境測試（檔上未寫）；Green Context 在其他卡的可用性檔上未寫。
- 核對：✓全（1–2464 行全讀，分三段；1861 行後為參考文獻）

### An intensive vRAN deployment with OpenAirInterface（arXiv:2605.22638v1）
- 題名／作者（照檔）：An intensive vRAN deployment with OpenAirInterface／Romain Beurdouche, Raymond Knopp（EURECOM, Biot, Provence Alpes Côte d’Azur, France）
- 年份與發表狀態（照檔）：檔上只見 arXiv 編號「arXiv:2605.22638v1 [cs.NI] 21 May 2026」，無刊登處註記。
- 硬體（三台，皆無 GPU）：
  - HPP：AMD EPYC 9575F（64 Zen5 核，至 5 GHz，AVX512），128 GB DDR5，Intel E810-C-Q2 NIC，Ubuntu 25.04 realtime 核心；無硬體加速器。
  - EP-RFSoC：AMD EPYC 8534P（64 Zen4c 核，至 3.1 GHz）＋AMD T2 Telco Accelerator Card（RFSoC，8 個 SD-FEC 核，PCIe gen3 x16，經 DPDK BBDev／O-RAN AAL），128 GB DDR5。
  - vRANP：Intel Xeon Gold 6433N（32 核，至 2.7 GHz，內建「vRAN Boost」LDPC 加速器），128 GB DDR5，RHEL 10.1。
- RAN 部分是什麼：真 RAN 堆疊。OpenAirInterface gNB（High-PHY 在主機；O-RAN 7.2 fronthaul；LDPC 在 HPP 走 CPU、其餘兩台卸載到加速器），每個 gNB 一個 Docker 容器；100 MHz、4T4R、n77、numerology 1（TTI 500 µs）、TDD DDDSU。
- RAN 的負載怎麼產生：混合。只有一個 gNB 實例接真 RU 並做端到端吞吐測試（DL 1200 Mb/s、4 層、調變階數 8；UL 90 Mb/s、2 層、調變階數 6）；其餘實例用 OAI 的「phy-test」模式模擬一個 UE 的連線（7.2 fronthaul 照常執行但未實接 RU），DL 4 層 MCS 27（表 2）、UL 2 層 MCS 16（表 2），佔滿全部 DL／UL slot（共享 slot 除外）。無流量 trace，屬固定滿載。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 設定值（CPU 核靜態獨占，核於 kernel 參數隔離）：OAI 文件與範例原要求 13 核／gNB（6 個固定任務核＋7 核 thread pool）；作者壓到 8 核／gNB（4 個單任務核＋2 個與 thread pool 重疊的核＋2 個純 thread pool 核）。EP-RFSoC 另需 1 個專用核跑加速器管理程式。
  - 可承載實例數：HPP 預期 7、實得 5（6 個時部分實例因內部期限違反而中止）；EP-RFSoC 7／7；vRANP 3／3。HPP 時脈由無 gNB 約 4900 MHz 降至 1 個約 4660 MHz、5 個約 4260 MHz。
  - 量測值（接真 RU 的那個 gNB、吞吐測試中、取 1 秒）：EP-RFSoC 上 1→7 實例，UL 解碼最大值 200→497 µs（+149%）、中位數 155→177 µs（+14%）；DL 編碼最大值 177→498 µs（+181%）、中位數 127→139 µs（+9%）；UL High-PHY 最大值 1942→2225 µs（+15%）、中位數 1661→1851 µs（+11%）；DL High-PHY 最大值 1175→1921 µs（+63%）、中位數 545→612 µs（+12%）。
  - 整機功耗（Redfish，滿載）：HPP 5 實例 534 W（約 107 W／實例）；EP-RFSoC 7 實例 309 W（約 45 W／實例）；vRANP 3 實例 268 W（約 90 W／實例）。
  - 檔上未給 CPU 利用率百分比；無 GPU 佔用數字（無 GPU）。
- AI 部分是什麼：無。全文沒有 AI 推論或訓練工作負載；GPU／ML 共置只在未來工作與相關研究提及（引 YinYangRAN、Aerial）。
- 共用機制：RAN 實例之間共用一台伺服器。CPU 核為靜態獨占分割（每 gNB 一個 8 核 core complex，不得跨 core complex／die）；NIC 與加速器以 SR-IOV＋VFIO 分成多個虛擬 PCIe 裝置共用；加速器共用造成處理時間尖峰（作者歸因於實例間爭用 RFSoC）。無 RAN 與 AI 共用。
- 作者逐字原句：
  - （§4.1）"Fortunately, the OpenAirInterface stack offers a "phy-test" mode to stress the stack by emulating the connection of a User Equipment (UE)."
  - （§4.1）"Then, each instance has an O-RAN 7.2 fronthaul, but only one instance connects to a real RU [12]."
  - （§4.1）"All the gNBs operate with 4 DL antennas and 4 UL antennas, a bandwidth of 100 MHz on frequency band n77 and numerology 1, corresponding to a Transmission Time Interval (TTI) of 500 µs."
  - （§4.1）"of a UE has 4 layers and MCS index 27 from MCS index table 2 in the DL direction and 2 layers and MCS index 16 from MCS index table 2 in the UL direction."
  - （§4.1，限制）"The emulated UE uses entirely all the DL and UL slots but not the shared slot due to a limitation of the UE connection emulation."
  - （§4.2）"We managed to reduce the thread pool to 4 cores on the three target systems."
  - （§4.3）"On this system, gNB instances manage to execute for a maximum of 5 instances instead of the 7 expected."
  - （§4.3）"The maximum of the DL High-PHY processing time increased from 1175µs for 1 instance to 1921µs for 7 instances (+63%) while the median increased from 545µs to 612µs (+12%)."
  - （§4.3）"The summed theoretical uncoded throughputs of the 7 gNB instances reaches around 12 Gigabits per second for DL and less than 1 Gigabits per second for UL."
  - （§4.3）"The 16 cores remaining unused may eventually be reused for other best effort workloads if and only if they do not excessively affect the behavior of the gNB instances."
  - （§5.2，作者自述限制）"This is a major divergence from a fundamental principle of virtualized RAN as the requirements for dedicated processor resources prevent from sharing these resources concurrently with other vRAN instances or even with other best-effort tasks."
  - （§5.2，GPU）"Mainstream OpenAirInterface does not feature any maintained capability of offload to a GPU."
  - （§5.2，GPU）"As of writing theses line, our work is not mature enough to match the network performance achieved with the other architectures."
- 公開 trace／資料集：無。程式碼指向 OAI 主線 tag「2026.w06」與作者稱尚未合併的開發分支。
- 屬 A–F 哪一類：就「RAN 與 AI 共用」而言為 G（無 AI 工作負載）。就「RAN 佔用怎麼放進實驗」可記為：真 RAN 堆疊（A 的 RAN 半邊）＋以 phy-test 模擬 UE 產生的固定滿載（非重播、非外部佔位程式）＋CPU 核靜態獨占（F）。
- 能證明什麼／不能證明什麼：
  - 能證明：(1) 用真 OAI 堆疊時，可用「phy-test」模式在沒有 RU／UE 的情況下產生 High-PHY 負載，這是一種被實際採用的 RAN 負載產生法；(2) 100 MHz 4T4R µ=1 的 OAI gNB 在這三台 CPU 機上每實例需 8 個獨占核，且共用加速器時最大處理時間會出現尖峰（數字如上，條件為滿載、mobile broadband）；(3) 作者自承其部署靠專用核、未做到與 best-effort 工作共用。
  - 不能證明：任何 GPU 上的 RAN 佔用（本文無 GPU，作者稱 OAI 主線沒有維護中的 GPU 卸載能力、自家 GPU 工作尚未成熟）；RAN 與 AI 推論／訓練同機的干擾；隨流量變動的 RAN 佔用（負載為固定滿載）。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1521 行全讀，分兩段；1271 行後為參考文獻）



---

# 附錄 G（原始紀錄 rec_T3.md）

## rec_T3：研讀組 H2 讀者 T3 紀錄（vRAN 與其他工作負載共用伺服器 CPU／快取／加速器）

### Nuberu（ACM MobiCom '21；s2_nuberu.txt）
- 題名／作者（照檔）：Nuberu: Reliable RAN Virtualization in Shared Platforms／Gines Garcia-Aviles, Andres Garcia-Saavedra, Marco Gramaglia, Xavier Costa-Perez, Pablo Serrano, Albert Banchs（i2CAT、NEC Laboratories Europe、UC3M、IMDEA Networks）
- 年份與發表狀態（照檔上所印）：2021。檔上註記："In The 27th Annual International Conference on Mobile Computing and Networking (ACM MobiCom ’21), October
25–29, 2021, New Orleans, LA, USA. ACM, New York, NY, USA, 13 pages."
- 硬體（GPU 型號張數、CPU、RAM、編排）：無 GPU、無任何硬體加速。Intel Xeon D-1528，6 個 x86 核 @1.90GHz；Linux containers 裝 vDU；關 hyper-threading、CPU shielding 把 5 核給 vDU、1 核留 OS。RAM 檔上未寫。另有兩個小量測：§3 Fig. 9 用「one Intel i7 core in a 10-MHz band」；Fig. 4 用 FlexRAN FEC 函式庫在一個專屬核上解碼。
- RAN 部分是什麼：真跑的 vRAN 軟體＝srsRAN（vanilla 為 baseline；Nuberu 是改寫 srsRAN 的 DU 管線），含上層（RLC、PDCP）與 srsRAN 輕量 vEPC，可與 3GPP 相容 UE 端到端通訊。全部在 CPU。E-HARQ 以 turbo decoder 資料（Fig. 15）設計，實作面是 4G LTE／srsRAN（M=4）。射頻前端／是否過空中介面：檔上未寫（只寫 srsUE 與「over the air」字樣，未列 SDR 型號）。
- RAN 的負載怎麼產生：UE＝srsUE（§1.1 每個 vDU 配一個 srsUE）。流量＝飽和負載（「as much load as possible」）或 on-off 產生程序（§5.2 以 duty cycle 調負載）；§1.1 的 vDU 2 用「random process」產生流量。頻寬：§3 的量測為 10 MHz；§5 各實驗的頻寬與天線數檔上未寫。cell 數＝vDU 數（1、2、或 1＋0～10 個競爭者）。無公開流量 trace。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：三種方式都**不是**真的第三方應用，也不是 stress-ng：
  1. §1.1（Fig. 3）：另一個真的 srsRAN vDU，以隨機流量造成常態分布的運算負載——"vDU 2 transmits and receives traffic following a random process
with different parameters, which generate normally-distributed
computing workload with the mean (line) and variance (shaded
area) shown at the bottom of Fig. 3"
  2. §5.5（Fig. 23）：0–10 個「競爭 vDU」，其 DU job 時長由常態分布合成——"we let one vDU under test (Nuberu or Baseline) compete for resources with a variable number of competing vDUs that
generate DU jobs with a duration that follows a normal distribution
with average 1 ms and standard deviation 0.25 ms."
  3. §5.1／§5.4：直接把編碼器／解碼器可得的運算能力縮成 k·c0（怎麼縮，檔上未寫機制）——"We also vary the amount of computing resources allocated to the
encoder and the decoder by scaling them down to 𝑘 · 𝑐 0 , where 𝑐 0 is
the nominal encoding/decoding capacity of a dedicated Intel Xeon
core @ 1.9GHz, and 𝑘 ≤ 1."
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：
  - 每個 DU job 的時間預算約 M−1 ms（M=4），即每 TTI（1 ms）一個 job。
  - 一個專屬 Intel Xeon 核 @1.9GHz：編碼 200 b/µs；解碼約 80 b/µs per iteration（§5.1、§5.3）。
  - §5.5：五個 Xeon 核 @1.90GHz 共用給 1 個受測 vDU＋0–10 個競爭 vDU；baseline 在超過 1 個競爭者時 UL 崩潰、DL 2 個競爭者只剩 27%。
  - Fig. 9：一個 i7 核、10 MHz、負載 25/50/75/100%、SNR 9–30 dB 下各 PHY 函式的 CPU 時間（PUSCH 解碼與 PDSCH 編碼最重，且隨 SNR／負載變動，其餘近乎常數）。
- AI 部分是什麼：無。全篇沒有 AI 推論或訓練工作負載（E-HARQ 是門檻規則，非學習模型）。
- 共用機制：多個 vDU 容器共用同一組 5 核 CPU pool（CPU shielding 把 pool 與 OS 隔開；pool 內不 pin、由一般 task scheduler 分配）。無加速器共享。
- 作者描述實驗設定與其限制的逐字原句：
  - §1.1："we set up an experiment with two DUs implemented
with vanilla srsRAN [13] (𝑀 = 4), each one associated with one
user implemented with srsUE and virtualized over Linux containers sharing 5 Intel Xeon x86 cores @ 1.9GHz."
  - §5："we use an off-the-shelf Intel(R) Xeon(R) CPU D-1528
server with six x86 cores @ 1.90GHz, and Linux containers to host
vDU instances. To avoid uncontrolled effects, we disable hyperthreading and apply CPU shielding to allocate five cores to host
vDU instances; the remaining core is reserved for the OS and other
processes (e.g., for monitoring). To focus on harsh computing environments, we do not use any hardware acceleration."
  - §5："we rely on srsRAN’s implementation
of higher layers of the stack (RLC, PDCP) and its lightweight vEPC
to carry out experiments with legacy IP traffic."
  - §3（Fig. 9 條件）："we deploy the baseline
vDU, implemented in srsRAN [13], processing downlink and uplink
traffic over one Intel i7 core in a 10-MHz band."
  - §5.2（負載樣態）："the load is varied by changing the
duty cycle of an on-off generation process with no traffic during
the off period and saturating rate during the on period."
  - §6（限制：無法與商用加速 L1 比）："However, they are closed-source and due to the lack of publicly available information, we cannot compare them with Nuberu."
  - §1（動機數字，引他人）："resource contention in shared computing infrastructure,
even when placing virtual functions on separate cores, may lead
to up to 40% of performance degradation compared to dedicated
platforms [24, 39]—the so-called noisy neighbor problem."
- 該篇用到的公開 trace／資料集：未用外部 trace。作者自己釋出 turbo decoder extrinsic LLR 資料（腳註 5：https://github.com/agsaaved/nuberu），內容為 E-HARQ 設計用的解碼器資料，不是資源佔用序列。
- 屬 A–F 哪一類：G（無 AI 共用）。就「干擾者如何代表」而言屬 D 的變形：鄰居是「合成 job 時長（常態 1 ms±0.25 ms）的競爭 vDU」與「把運算能力縮為 k·c0」；RAN 本身是真 srsRAN（A 的 RAN 半邊，但只在 CPU）。
- 能證明什麼／不能證明什麼：能證明（1）頂會論文接受以「合成的、參數化的運算干擾（常態分布 job 時長、容量縮放係數 k）」代表共用平台上的鄰居，而不必跑真的鄰居應用；（2）DU 的運算需求隨負載與 SNR 快速波動、deadline 是硬的（M−1 ms）。不能證明：GPU 上的共用、RAN 與 AI 共置、任何真實鄰居應用的干擾幅度；且干擾者是「另一個 vDU」而非 AI。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 2426 行讀完，含參考文獻）


### CloudRIC（ACM MobiCom '24；s2_cloudric.txt）
- 題名／作者（照檔）：CloudRIC: Open Radio Access Network (O-RAN) Virtualization with Shared Heterogeneous Computing／Leonardo Lo Schiavo, Gines Garcia-Aviles, Andres Garcia-Saavedra, Marco Gramaglia, Marco Fiore, Albert Banchs, Xavier Costa-Perez（IMDEA Networks、i2CAT、NEC Laboratories Europe、UC3M、ICREA）
- 年份與發表狀態（照檔上所印）：2024。檔上註記："(ACM MobiCom ’24), Sept. 30-Oct. 4, 2024, Washington D.C., USA"（即作者版；正式版刊於 MobiCom '24，15 頁）
- 硬體：GPU＝NVIDIA V100（檔上寫作「NVIDIA V100 GPU」，一張，作為 look-aside 硬體加速器，用「commercial driver」／「Custom NVIDIA GPU driver」）；CPU＝Intel Xeon Gold 6240R @2.40GHz，CPU pool 最多 16 核（Fig. 8 掃 1–32 核）；RAM 檔上未寫；無 Kubernetes，單台「Multi-DU server」上以 DPDK EAL 執行緒實作。
- RAN 部分是什麼：**不是完整 vRAN 堆疊**。只跑 DU 的 FEC（LDPC 解碼／編碼）這一段基頻運算核心：CPU 上用 Intel FlexRAN LDPC 函式庫，GPU 上用商用 LDPC 驅動；以 DPDK BBDev 實作 O-RAN AAL 的 LPU。DU、RU、UE 均為模擬／仿真（「RUs and UEs are simulated」「we then emulate five DUs」）。MAC 排程以 trace 驅動的授權產生取代。
- RAN 的負載怎麼產生：以作者自己用 Falcon 與 5GSniffer 在商用網路收到的 TTI 級 trace 驅動（Madrid/Vodafone 2021-04、Frankfurt/DT 2022-12、Boston/T-Mobile 2023-05），每 UE 的 buffer、到達間隔、SNR 分布＋每 TTI 活躍 UE 數分布；再以倍率 x4…x128 放大與「Max」（永遠 backlog）合成更高負載。訊號在本機編碼、調變、加 AWGN、解調。DU 為 100 MHz；DU 數由 5 到數十（30 個 DU、150 UE；50–350 UE）。天線數檔上未寫。
- 共置的干擾者／鄰居是用什麼代表的：沒有非 RAN 的鄰居。爭用者＝其他（仿真的）DU 的 LDPC 工作，全部由上述 trace 產生；無 stress-ng、無真應用。
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：
  - GPU 加速器使用率：單一 100-MHz DU、「x1」負載、10 個同時活躍 UE 時 <12%；要 10 個「Max」UE 或 85 個「x4」UE 才飽和（§3.3、Fig. 11）。
  - 真實 trace：每 UE buffer 中位數 2 Kb、p99 78 Kb；每 TTI 活躍 UE 中位數 1、p99 6（§3）。
  - CPU：單核可在 1 ms 內解 <100 Kb 的 TB，能耗約為 GPU 的 1/5.7（§1、Fig. 1）；16 核 pool 被認定足夠。
  - deadline D=1–3 ms、目標 99.999%。CloudRIC 自身開銷：AAL-B-UP 中位數 2 µs／p99 46 µs；RT-RIC 推論 5／9 µs；LPU 模型 42／62 µs。
- AI 部分是什麼：只有控制面的小模型——RT-RIC 的 soft actor-critic RL（線上訓練，actor 5x140,140x140,140x11）與 LPU 延遲／能耗前饋網路（離線訓練，3x128,128x128,128x1），用 ONNX Runtime 在 CPU 執行緒推論。**不是與 RAN 共用 GPU 的 AI 工作負載**；檔上未寫 RL 訓練在哪個處理器上跑，也未量訓練對 LDPC 的干擾。GPU 只跑 LDPC。
- 共用機制：多個 DU 經 AAL Broker 共用一個 CPU pool＋一張 GPU（LPU 佇列、中央分派、deadline-aware、搭配限縮無線授權）。無 MIG／MPS；CPU pinning 檔上未寫（DPDK EAL 管執行緒）。
- 作者描述實驗設定與其限制的逐字原句：
  - §5："RUs and UEs are simulated following the bursty
demand profiles presented in §3, which generate realistic
workload fluctuations with varied levels of stress on our OCloud platform. To this end, we encode, modulate, add noise
and demodulate signals locally."
  - §3："Using Falcon [18] and 5GSniffer [42], we tracked the workload dynamics experienced by several (sub)urban cells in
Madrid, Spain (Vodafone, April 2021), in Frankfurt, Germany
(DT, Dec. 2022), and in Boston, US (T-Mobile, May 2023). Our
goal is to use this data to emulate the behavior of real UEs."
  - §3："To emulate higher network demands, we generated additional profiles by amplifying our traces by factors of 4, 8,
and so forth, denoted as "x4", "x8", etc. in Fig. 5."
  - §3.1："Every TTI, a number of UEs become active following the distribution shown in Fig. 6, each receiving a fair
amount of the radio resources from a 100-MHz DU."
  - §3.1："To emulate the wireless channel, we add AWGN noise
with zero mean and the appropriate variance to obtain the
target SNR across all OFDM symbols received by the DU."
  - §3.1："we implemented
O-RAN’s AAL using DPDK’s Wireless Baseband Device Library (BBDev) [15], which provides abstractions for wireless
processing tasks that can be used to implement the LPUs
for both processors"
  - §3.3（佔用數字）："For
“x1”-generated workloads, the HA utilization is below 12%
even with 10 concurrently active UEs."
  - §6.3.1（baseline 為模擬）："we simulate as many inline HAs as DUs, each with the same performance of our
NVIDIA V100 GPU, using the dataset presented in §3.2 and
ignoring the look-aside overhead shown in Fig. 16 (blue line)."
  - §6.3.2（其他加速器以縮放係數模擬）："we scale the latency and the power consumption measurements of the NVIDIA V100 GPU by factors
0.2 ≤ 𝛼 lat ≤ 1 and 0.2 ≤ 𝛼 pwr ≤ 1, respectively."
  - §3.4（限制）："several of which are not viable in practice as
they assume perfect knowledge of the future or functions
not supported by O-RAN today."
- 該篇用到的公開 trace／資料集：(1) 作者釋出的資料集（腳註 1）：https://doi.org/10.5281/zenodo.10691661 ——內容為 MCS×SNR×RB 組合下 CPU／GPU LDPC 解碼的延遲與能耗量測（約 2M 筆），並含其他解碼函式庫的實驗；(2) 商用 cell 的 TTI 級流量 trace（Falcon／5GSniffer 收集），檔上寫「Our dataset is publicly available」，但 UE trace 是否含在同一 Zenodo 連結內，檔上未分別寫明。
- 屬 A–F 哪一類：B（只跑基頻運算核心 LDPC，負載形狀由真實 TTI 級 trace 與放大倍率驅動）；部分比較對象屬 E（Industry-std 與未來加速器以資料集／縮放係數模擬）。就 AI 共用而言 G（GPU 上沒有 AI 工作負載與 RAN 共用）。
- 能證明什麼／不能證明什麼：能證明（1）MobiCom 論文接受「不跑完整 RAN、只跑 LDPC 核心＋trace 驅動的 TB 到達」作為 DU 運算負載的代表；（2）真實負載下單一 DU 對 GPU 加速器的佔用很低（<12%，條件如上）且在 ms 尺度高度突發；（3）以倍率放大 trace 來產生更高負載是被接受的做法。不能證明：GPU 上 RAN 與 AI 訓練／推論並存時的干擾；完整 PHY（通道估測、等化等）的 GPU 佔用——本篇 GPU 只做 LDPC；V100 的數字不能直接搬到 A40。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 2863 行讀完，含參考文獻）


### CloudRIC demo（ACM MobiCom '24 demo，3 頁；s2_cloudric_demo.txt）
- 題名／作者（照檔）：CloudRIC demo: Open Radio Access Network (O-RAN) Virtualization with Shared Heterogeneous Computing／作者同 CloudRIC 主論文（Lo Schiavo 等七人）
- 年份與發表狀態（照檔上所印）：2024。檔上註記："ACM MobiCom ’24, November 18-22, 2024, Washington D.C., USA"（檔上另印有「author’s version」字樣；注意此檔印的會期為 November 18-22，主論文檔印的是 Sept. 30-Oct. 4，兩檔所印不同，照錄）
- 硬體：一台 Intel 伺服器，兩個 LPU：一張 NVIDIA V100 GPU＋16 個 Intel Xeon Gold 核的 CPU pool。RAM、編排檔上未寫。
- RAN 部分是什麼：同主論文——只有 FEC（LDPC）加速層是真跑（CPU：Intel FlexRAN LDPC 函式庫；GPU：自訂 NVIDIA 驅動），DU／RU 在圖中標示為 Simulated。
- RAN 的負載怎麼產生：dashboard 佈署可變數量的 DU instance，工作負載型態「based on traces from real base stations」（細節指回主論文）。最多 70 個 DU。
- 共置的干擾者／鄰居：只有其他 DU instance；無非 RAN 鄰居、無壓力器。
- RAN 佔多少資源：本檔無新的佔用數字；只報成果「up to 40x higher cost-efficiency and up to 6x higher energy efficiency when pooling resources for up to 70 DUs」。
- AI 部分：RT-RIC 的輕量 actor-critic 與 LPU 前饋網路（離線訓練），ONNX Runtime 推論；非與 RAN 共用 GPU 的 AI 工作負載。
- 共用機制：AAL Broker 把多 DU 的 TB 路由到共用的 CPU pool／GPU LPU 佇列。
- 逐字原句：
  - §3："Fig. 2 illustrates our implementation of CloudRIC in an Intel
server with two LPUs: an LPU based on an NVIDIA V100
GPU, and an LPU based on a pool of 16 Intel Xeon Gold
CPU cores."
  - §3："It allows
for deploying a variable number of DU instances with different workload types (based on traces from real base stations,
as explained in [17]) and selecting the solution to be employed (CloudRIC or a benchmark)."
  - §3："“Industry-std”: Simulates a dedicated server and hardware
accelerator (HA) per DU to guarantee reliability."
  - 摘要："we
demonstrate that CloudRIC achieves comparable reliability
performance to a DU-dedicated platform while offering up
to 40x higher cost-efficiency and up to 6x higher energy
efficiency when pooling resources for up to 70 DUs."
- 公開 trace／資料集：本檔未列連結（指回主論文 [17]）。
- 類別：B（同主論文）；AI 共用面 G。
- 能證明／不能證明：只補強主論文的設定描述（V100＋16 核、trace 驅動、最多 70 DU）；沒有獨立的新量測方法，不能單獨作為依據。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 393 行讀完）


### AIRIC（arXiv:2311.04649v1；s2_2311.04649.txt）
- 題名／作者（照檔）：AIRIC: Orchestration of Virtualized Radio Access Networks with Noisy Neighbours／J. Xavier Salvat Lozano, Andres Garcia-Saavedra, Xi Li, Xavier Costa Perez（NEC Laboratories Europe；i2CAT／ICREA）
- 年份與發表狀態（照檔上所印）：檔上印 "As accepted in the IEEE Journal on Selected Areas in Communications 2023"，頁首「JOURNAL ON SELECTED AREAS IN COMMUNICATIONS」，側邊 arXiv:2311.04649v1 [cs.NI] 8 Nov 2023，並有 ©2023 IEEE 聲明。卷期頁碼檔上未印。
- 硬體：無 GPU。O-Cloud 主機＝Intel i7-7700K @4.20GHz（4 實體核／8 虛擬核；L1 256 KiB、L2 1 MiB、L3 8 MiB），Ubuntu 20.04.5、kernel 5.13.19；Docker 容器，自製最小編排器（明言不用 Kubernetes／Docker swarm）。SDR＝Ettus USRP B210（§III 最多 10 片→5 個 vBS；§V 用 4 片→最多 4 個 vBS）。SMO／AIRIC 與 EPC 各在另一台主機。RAM 檔上未寫。
- RAN 部分是什麼：真跑的完整堆疊——srsRAN 的 3GPP Rel.10（LTE）vBS／O-eNB，容器化；全部在 CPU。每個 vBS 10 MHz。
- RAN 的負載怎麼產生：每個 vBS 配一個 UE（經 USRP B210 射頻；「legacy user equipment」），用 mgen 在 UE 與 EPC 間產生 UL／DL 流。§III 為飽和負載＋良好通道；§V 訓練資料為均勻隨機的 UL/DL 負載與 SNR、2–4 個 vBS，共 60k 筆樣本；§V-D 另以自行產生的 5 天「realistic」情境曲線（4 條 slice 曲線，其中兩條改編自 [40]）驅動。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：鄰居＝**其他真的 srsRAN vBS instance**（同質、各自飽和流量），不是壓力器、不是第三方應用——"All vBS instances are homogeneous, with
dedicated frequencies and we saturate their wireless capacity
in both UL and DL directions."
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件；i7-7700K、10 MHz srsRAN vBS、飽和 UL＋DL、N=3 實體核）：
  - Fig. 1：實測 CPU 使用隨 vBS 數超線性成長（相對於把單一 vBS 線性外推的「ideal isolation」）；確切核數只在圖上。
  - seccomp：每個 vBS 多約 1.4% CPU 時間，5 個 vBS 共 7%。
  - 即使每個 vBS pin 專屬核，context switch 造成的開銷只解釋 Fig. 1 開銷的 43%；不 pin 時 5 個 vBS 的 context switch 比 pin 時多約 8%。
  - cache：5 個 vBS 時 MPKI 比 1 個時增加 500%，IPC 降到 0.6；作者推論 LLC 爭用是根因。
  - §V：N=2 實體 CPU／4 虛擬核的池，AIRIC 達 >99.9% 服務、最多 30% 資源節省；真實曲線下約 17% 節省。
- AI 部分是什麼：AIRIC 自身＝RN＋DQN（PyTorch；RN 一層隱藏層 128、DQN 一層 256；40k 訓練／20k 測試樣本；推論 <1 ms），部署在另一台主機的 SMO／non-RT RIC。**AI 不與 RAN 共用被量測的運算資源**；訓練是用事先收集的資料集，沒有「訓練與 RAN 同機並行」的量測。
- 共用機制：CPU pinning（§III 對照）vs. 不 pin、由 Linux 預設排程器在共用核池內分配；AIRIC 的動作＝決定啟用幾個核（含 hyper-thread sibling 的選擇規則）。提到 Intel CAT 可分割 cache，但 Docker／cgroups 不原生支援，故未用。
- 作者描述實驗設定與其限制的逐字原句：
  - §III-A："we emulate a vRAN system with an off-theshelf server and up to 10x software-defined radio (SDR) Ettus
USRP B210 front-ends for both vBSs and the corresponding
UEs which allows us to test up to 5 vBSs."
  - §III-A："To implement a vBS, we
use a full 3GPP Rel.10-compliant stack from srsRAN [15]
containerized with Docker, and we pair each vBS with one
UE to generate downlink (DL) and uplink (UL) network load."
  - §III-A："Unless otherwise stated, the default bandwidth of each vBS is
10 MHz and we use N = 3 physical cores in the experiments
shown in this section."
  - §V："To generate uplink and downlink
flows, we use mgen1 to initiate a flow from/to the UE to/from
the EPC. Given the constrained computing capacity of our
testbed, we set the bandwidth of each vBS to 10 MHz."
  - §V："We reserve 1 physical CPU (2 virtual cores) for the
OS and custom scripts to manage the experiments, interact
with Docker API, and collect data, i.e., we emulate a small
GPP vRAN platform with N = 2 physical CPUs and 4 virtual
cores (as in Fig. 13)."（註：4 實體核扣 1 應為 3，檔上卻寫 N=2；照錄，原因檔上未解釋）
  - §III-D（數字）："we observe a rough 1.4% extra burden in CPU time for every
vBS instance in the system, which adds up to 7% total with 5
vBS instances."
  - §III-F（數字）："Fig. 11 shows a dramatic growth of cache
misses per instruction, a 500% increase with 5 vBSs with
respect to 1."
  - §III-F（限制）："Unfortunately, standard virtualization technologies based on cgroups (such as
Docker containers) do not support such a mechanism natively."
  - §V-D："we have generated context profiles for 4 different
vBS instances, implementing network slices with different
context profiles, during 5 straight days."
  - §IV-B（範圍限制）："Note that while the admission control
problem is out of the scope of this paper, we do support
a number of active vBS instances that may vary over time."
- 該篇用到的公開 trace／資料集：無外部公開 trace。作者自收 60k 筆 context-action-reward 樣本，腳註 2 寫 "Our dataset will be publicly available upon publication."（檔上無連結）。流量工具 mgen（https://github.com/USNavalResearchLaboratory/mgen）。
- 屬 A–F 哪一類：G（無 AI 與 RAN 共用資源）。RAN 側是「真 srsRAN＋真 SDR」（A 的 RAN 半邊，但只在 CPU、LTE 10 MHz），鄰居也是真 vBS。
- 能證明什麼／不能證明什麼：能證明（1）同機多個 vRAN instance 之間的干擾主要來自 cache（LLC）爭用，CPU pinning 無法完全隔離——可作為「只做 CPU pinning 不足以代表隔離」的依據（條件：i7-7700K、srsRAN LTE 10 MHz）；（2）JSAC 接受以 5 個以下 10 MHz LTE vBS 的小型測試床做共用平台研究。不能證明：GPU 共用、AI 工作負載作為鄰居、5G NR 或大頻寬下的數字。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 2329 行讀完，含參考文獻與作者簡介）


### MemorAI（arXiv:2405.02029v1；s2_2405.02029.txt）
- 題名／作者（照檔）：MemorAI: Energy-Efficient Last-Level Cache Memory Optimization for Virtualized RANs／Ethan Sanchez Hidalgo, J. Xavier Salvat Lozano, Jose A. Ayala-Romero, Andres Garcia-Saavedra, Xi Li, Xavier Costa-Perez（NEC Laboratories Europe、i2CAT、ICREA）
- 年份與發表狀態（照檔上所印）：檔上印 "As accepted in the 2024 IEEE International Conference on Machine Learning for Communication and Networking (ICMLCN)"；側邊 arXiv:2405.02029v1 [cs.NI] 3 May 2024；©2024 IEEE 聲明。
- 硬體：無 GPU。一台 off-the-shelf 伺服器，CPU 檔上寫作「Intel Xenon E5-2650 v4 CPU @ 2.20GHz」（原文拼字如此）；隔離 12 核＋12 個專屬 LLC way；Docker 容器。RAM、編排器檔上未寫。
- RAN 部分是什麼：真跑的 vBS（最多 5 個），但**本檔未寫用哪套 vRAN 軟體**、也未寫頻寬與 3GPP 版本（只稱前作 AIRIC [11]）；全部在 CPU。每個 vBS 有專屬 RF radio head 接一個 UE（radio head 型號檔上未寫）。
- RAN 的負載怎麼產生：每 vBS 一個 UE「用來仿真 cell 的彙總負載」；§III-A 為 UL＋DL 最大負載、良好通道；§III-B/C 掃不同流量需求（10–100%）、SNR（高／低；11–23 dB）、MCS；§VI 的評估用「random context data」資料集且透過 digital twin 計算（非每筆都在實機跑）。流量產生器名稱檔上未寫。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：鄰居＝其他 vBS instance（同一核池內 1→5 個），無壓力器、無第三方應用——"We confirm this by
deploying multiple vBS instances using Docker containers into
a pool of computing cores in a shared off-the-shelf server."
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件；E5-2650 v4、12 隔離核、最大 UL＋DL 負載）：
  - 無隔離時 CPU 使用比理想（線性外推）高約 50%；1→5 個 vBS cache miss 增為六倍（Fig. 4–6）。
  - Pinning（L1/L2 專屬）降低使用但仍高於理想；再加 LLC 隔離（Intel CAT 均分 way）並未進一步改善。
  - LLC 佔用率在 UL／DL 都 >80%，且幾乎與流量需求無關（需求 10%→100% 只增 2–6%）（Fig. 7）。
  - 低 SNR 需更多運算（FEC 迭代數較多）（Fig. 9）。
  - 量測方法：/proc 讀各 vBS 執行緒 CPU 時間；perf 量 IPC、MPKI。
  - 節能：15 分鐘決策區間內比 random 最多省 1 kJ、比 equal partition 最多 0.35 kJ、比 weighted 最多 0.36 kJ。
- AI 部分是什麼：MemorAI 自身＝digital twin NN（隱藏層 256/128/64）＋分類器 NN（512/384/384/512；測試準確率 92.1%），PyTorch，**離線訓練**，定位為 Non-RT RIC 的 rApp（15 分鐘粒度）。不與 RAN 共用被量測的資源；作者明言離線訓練是為了避免訓練期間降低系統效能。在哪台機器訓練檔上未寫。
- 共用機制：CPU pinning（每 vBS 核數＝總核數/vBS 數的下取整）＋Intel CAT 分配 LLC way；C-state 限 C0/C1、關硬體 P-state、關 Hyper-threading。
- 作者描述實驗設定與其限制的逐字原句：
  - §III-A："we deploy the different vBS
instances in an isolated pool of computing cores from an Intel
Xenon E5-2650 v4 CPU @ 2.20GHz in a shared off-the-shelf
server. Each vBS has its dedicated RF radio head connected
to one UE, which is used to emulate the aggregated cell load."
  - §III-A："(i) we isolated 12 cores with 12
dedicated Last Level Cache (LLC) ways, (ii) the system can
only use C0/C1 C-states and we turned off hardware P-states
and (iii) we deactivated Hyper-threading."
  - §III-A："We
use Intel CAT to allocate the LLC cache ways to the
corresponding computing cores."
  - §III-A（量測法）："To measure the computing usage we use the /proc filesystem to read and store periodically the computing time for the
different threads of a vBS on the computing cores allocated."
  - §III-A（數字）："the computing usage increases by approximately 50% compared to the ideal case, increasing the energy consumption."
  - §III-B（數字）："the LLC occupancy is almost
orthogonal to the demand of the vBS, yielding an increase
of a 2 − 6% when the demand goes from 10% to 100%."
  - §VI-B（評估資料為隨機合成）："We generated a data set with random context data and
compared MemorAI against the following approaches:"
  - §IV（動機／限制）："To avoid the exploration burden of
learning algorithms (e.g., reinforcement learning) that can lead
to suboptimal configurations, we decompose the problem and
use a digital twin system."
- 該篇用到的公開 trace／資料集：無；資料為自收，檔上未提供連結。工具：Intel CAT（https://github.com/intel/intel-cmt-cat）、perf。
- 屬 A–F 哪一類：G（無 AI 與 RAN 共用資源）。RAN 側是真 vBS＋真射頻（軟體名未寫）；隔離手段屬 F 的 CPU 版（pinning＋LLC way 靜態／動態切分），但切的是 vBS 之間，不是 RAN 與 AI 之間。
- 能證明什麼／不能證明什麼：能證明（1）vBS 會把分到的 LLC 幾乎用滿、與流量無關，所以與 RAN 共置的其他工作負載會在 LLC 上受擠壓——這是「RAN 佔用不只是 CPU 時間、還有 cache」的依據（條件：E5-2650 v4、12 核、≤5 vBS）；（2）pinning＋CAT 是此類研究公認的隔離作法。不能證明：GPU 面的任何事；AI 工作負載為鄰居時的干擾；軟體堆疊與頻寬未寫，數字難以外推。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 918 行讀完，含參考文獻）


### Constellate（DU pooling；s2_constellate.txt）
- 題名／作者（照檔）：Constellate: Establishing the opportunity for Distributed Unit pooling in real-world 5G Radio Access Networks／Sri Pramodh Rachuri, Anshul Gandhi, Gueyoung Jung, Shankaranarayanan Puzhavakath Narayanan, Alex Zelezniak（Stony Brook University、AT&T Labs）
- 年份與發表狀態（照檔上所印）：**檔上無任何刊登註記、無 arXiv 編號、無年份**（版面為 IEEE 會議格式，有 Index Terms；參考文獻最晚到 2024 年 12 月的專利）。刊登處檔上未寫。
- 硬體：無。全篇是 trace 驅動的數值分析，沒有跑任何伺服器實驗；伺服器容量以匿名化的 Config 1/2/3（低頻／中頻／mmWave 專用 vDU）與倍率 1x/0.5x/2x/4x 表示。CPU 型號、核數檔上未寫。
- RAN 部分是什麼：**沒有跑 RAN 軟體**。vDU 是 bin-packing 模型中的「箱子」，cell 是「物品」；以 PRB utilization 當作 cell 運算需求的代理量。
- RAN 的負載怎麼產生：一家大型商用 5G 網路 7 天的兩組 trace——(i) 每 cell 每 15 分鐘的 PRB 使用率與資料量彙總，(ii) session 層的起始時間、長度、資料量；共 1549 個低頻 cell、1324 個中頻 cell、37 個 mmWave cell，K-means 分成 Urban／Suburban／Rural 三群（半徑 10 km）。再用作者的內插法把 15 分鐘彙總攤到 1 秒粒度（假設 session 內 PRB 均勻分布）。trace 來自傳統 BBU 佈署，作者外推到 vRAN。
- 共置的干擾者／鄰居是用什麼代表的：不適用——沒有共置實驗、沒有干擾模型；同一 vDU 上多個 cell 的需求直接相加（UvDU + Uc ≤ 1）。
- RAN 佔多少資源、怎麼量或怎麼設定：沒有絕對佔用數字（核數、CPU%）；只有正規化結果：1 秒粒度 pooling 相對 12 小時粒度 Capex −84%、Opex −94%；低頻相對 24 小時 pooling，1 分鐘粒度 Capex −56%，到 1 秒再省 29% 以上；Greedy 比 Affinity-Based Opex 低 4%–22% 但 #Remaps 高 7×–76×。
- AI 部分是什麼：無。
- 共用機制：無（cell→vDU 的重新對映；Greedy／Affinity-Based／Dynamic 三種演算法）。
- 作者描述實驗設定與其限制的逐字原句：
  - §III："We collected two sets of longitudinal traces from a large
commercial 5G network for a period of 7 days."
  - §III："The traces
are obtained from deployments comprising traditional BBUs;
in our study, we extend these traces to vRAN configurations."
  - §III（以 PRB 代表運算需求的理由）："In the RAN processing pipeline,
it is well-known that the majority of the processing time is
spent on the L1 (Physical Layer) and L2 (Data Link Layer)
processing, which is largely proportional to the number of
PRBs processed in a given time period [21], [22]. Hence, we
use PRB utilization per unit time as a proxy for the cell’s
workload, and the compute resources required to serve that
cell."
  - §III（作者承認實際需求更複雜）："The precise estimate of vDU compute resources required in any given time
period for processing the workload from the cells mapped to
it depends on many complex factors including the number
of UEs, antennas, location of the UEs, and channel conditions [20]."
  - §III（內插法的簡化假設）："This interpolation methodology makes a simplifying assumption of uniform distribution of PRB utilization within
each session."
  - §III（匿名化設定）："To simplify
our study, we use (anonymized) configurations that match the
BBU dimensioning observed in the network traces"
  - §IV（範圍限制）："Since our
focus is on understanding the opportunities and overheads of
pooling, we do not include implementation specific metrics
like QoS (Quality of Service) or QoE (Quality of Experience)
metrics in our evaluation."
  - §II（未實作）："Integrating our algorithms in a vDU implementation
is an ongoing work but out of scope for this paper."
- 該篇用到的公開 trace／資料集：**非公開**。商用 5G 營運商 trace（cell 與 session 識別碼已雜湊匿名），檔上未提供下載連結，也未寫營運商名稱（作者隸屬 AT&T Labs）。
- 屬 A–F 哪一類：E（數值模型中以參數——PRB 使用率——代表每 cell 的 RAN 運算需求）；就 AI 共用而言 G（無 AI、無共用實驗）。
- 能證明什麼／不能證明什麼：能證明（1）有論文明確以「PRB 使用率 ∝ L1/L2 運算量」作為 RAN 運算需求代理量，並引 [21][22] 為據——可支持「用 PRB 使用率序列驅動 RAN 佔位負載」的做法；（2）RAN 負載在秒級有顯著變動，粗粒度（15 分鐘）資料會低估波動。不能證明：任何實機佔用數字、任何干擾效應、GPU 或 AI 共用；且發表狀態檔上未寫，引用時須另查刊登處。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（全文 1244 行讀完，含參考文獻）


### RENC（USENIX NSDI '25；s2_renc.txt）
- 題名／作者（照檔）：Towards Energy Efficient 5G vRAN Servers／Anuj Kalia（Microsoft）、Nikita Lazarev（MIT）、Leyang Xue（University of Edinburgh）、Xenofon Foukas、Bozidar Radunovic（Microsoft）、Francis Y. Yan（Microsoft Research and UIUC）
- 年份與發表狀態（照檔上所印）：2025，正式會議論文。檔上註記："This paper is included in the
Proceedings of the 22nd USENIX Symposium on
Networked Systems Design and Implementation.
April 28–30, 2025 • Philadelphia, PA, USA"（頁碼 1205–1219；ISBN 978-1-939133-46-5）
- 硬體（GPU 型號張數、CPU、RAM、編排）：無 GPU。DU 伺服器（Table 3）："HPE DL110 Gen10 “telco” server
Xeon 6338N CPU (32c), 8 ×32 GB DDR4 DIMMs
1 TB NVMe SSD, Intel E810 NIC, ACC100 card [10]"（Ice Lake；ACC100 為 PHY 加速卡，檔上稱「PHY accelerator」，未寫它卸載哪些運算）。OS：Realime Linux v6.1（檔上拼字如此）。Hyper-Threading 關閉。編排（Kubernetes／容器）：檔上未寫。CU 與 5G core 跑在別台伺服器。
- RAN 部分是什麼：真跑的商用級 vRAN，不是 trace 重播也不是模擬。Table 3："Realime Linux v6.1; Intel FlexRAN PHY [46]
CapGemini DU and CU, commercial 5G core"。PHY＝Intel FlexRAN（Lab #1 版本 22.11、Lab #2 版本 22.03），MAC／RLC＝CapGemini DU。RU 是真的："FoxConn 4×4 RUs at 3.5 GHz, 100 MHz bandwidth
30 KHz subcarrier spacing, TDD (DDDSU)"。Lab #1 兩個 cell（不同樓層）、13 個 realtime DU 核；Lab #2 一個 cell、11 個 realtime DU 核（其中 4 核為 PHY BBU pool）。全部在 CPU（另有 ACC100 卡）。
- RAN 的負載怎麼產生：真 UE 過空中介面。Lab #1：九台 Raspberry Pi UE（每層 4 或 5 台，Quectel RM500Q modem）；Lab #2：一支 OnePlus 5G 手機＋一台 Pi UE。流量＝真應用：SpeedTest、對 cloudflare.com 的 ping、每 1 s 下載 1 MB 檔、九台 UE 用 headless mpv 串流 720p 影片、混合流量（3 路影片＋2 路 1 MB 下載＋2 路 256 kB 上傳＋2 路 1 Mbps iperf3 下載＋1 路 1 Mbps iperf3 上傳）、簡單 Python HTTP client／server 的小檔傳輸、UE attach／detach。另有動機用的量測 trace：用 Falcon LTE sniffer 在兩個商用 LTE cell 收的 TTI 級 trace（只用來畫 Fig. 2 的 CDF，不是拿來重播驅動實驗）。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：**根本沒有共置的鄰居工作負載**。全篇沒有 stress-ng、沒有第三方應用、沒有合成干擾者；DU 伺服器只跑 vRAN DU 與 RENC 自己的 agent。檔上與「共用」沾得上邊的只有三處：
  1. RENC 的使用者空間 agent 不佔專屬核，與 DU 自己的管理／日誌執行緒共用核（§9.5）："It runs on shared cores used for
other tasks such as the DU’s management/logging threads."
  2. 沒被 DU 用到的核不拿來跑別的東西，只是壓到最低頻（§8.1）："We minimize
the energy effect of the unused DU server cores by setting
them to the lowest 800 MHz frequency."
  3. 唯一被當成「干擾」算進量測的是 OS 核心執行緒（IRQ、RCU），不是鄰居應用（§5.2.2）："We deliberately chose to include all threads and not"（下接「just DU threads, to include OS thread overheads …」，中間被頁尾切開）。
  與其他工作負載共用 DU 核只在相關研究段被提到，當成別人的方向（§10）："Recent techniques for sharing
the DU’s realtime CPU cores with non-realtime workloads
may be adapted for DU energy saving"
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：
  - 核數：兩 cell（100 MHz、4x4）用 13 個 realtime 核、一 cell 用 11 個（§8.1）；兩 cell 配置只是把 MAC 層的核加倍。32 核 CPU 其餘核閒置並壓到 800 MHz。
  - 伺服器功耗（Fig. 4a，兩 cell、無流量、無節能功能）：CPU 129 W、DIMM 14 W、其他 93 W、合計 236 W。每個 4x4 室內 RU 啟用時約 45 W。
  - 閒置功耗（Fig. 8，Lab #1 九台 UE attach 後閒置）：Default CPU 131 W／整機 242 W；開 C1 後 119 W／225 W；C1＋HWP 123 W／229 W；C1＋RENC 66 W／160 W（CPU −45%、整機 −29%）。
  - 有流量：九台 UE 影片串流平均 CPU 功耗 83 W（無 RENC 121 W）；混合流量 109 W（無 RENC 121 W）。
  - 頻率：基準為核 3400 MHz、uncore 2400 MHz；RENC 低負載區間為 DU 核 1000 MHz、uncore 800 MHz。Table 6（12 核）：3400／2400→117 W、3400／800→80 W、1000／2400→105 W、1000／800→67 W。
  - 「CPU 使用率」這個量在本篇被明講不可靠：top 顯示 MAC-to-PHY <9%、MAC scheduler <27%，但實際 TTI deadline 佔用達 100% 與 92%（§9.2）。本篇改用「deadline slack」（Table 5：無 RENC 且固定低頻時 F1 worker／RLC worker／MAC-to-PHY 為 0%、MAC scheduler 8%、PHY BBU pool 20%）。
  - 量法：整機功耗用 HPE iLO（10 秒粒度）；CPU 功耗用 RAPL；slack 用核心 eBPF（sched_switch hook）與 dyninst 二進位改寫。
  - RENC 自身開銷：agent 佔一個核的 20%（低頻時）；eBPF 程式每次 70 ns（1 GHz）。
- AI 部分是什麼：無。沒有任何 AI 推論或訓練工作負載與 RAN 共置。RENC 方法本身也不用 ML——負載預測是門檻規則："Our current implementation simply uses recent traffic samples as indicators of future load, though more sophisticated
techniques (e.g., time-series analysis) may be applied."（§6.2）。ML 只出現在相關研究（China Mobile 用機器學習挑要關的 cell；vrAIn）。
- 共用機制（MIG／MPS／時槽搶占／CPU pinning／無）：無 GPU 共享、無與其他工作負載的 CPU 共用。本篇的機制是能源面的：P-state（核頻率經 sysfs、uncore 頻率經 MSR）＋淺層 C1；不用 C6（Ice Lake 上 residency 600 µs＋wakeup 170 µs，超過 500 µs TTI）；不用 HWP（反應要 60 ms）。搭配 MAC 層 RB 限速（低負載時只允許 10% RB，經 3GPP slice control 介面）與嚴格先後次序。CPU pinning／isolcpus：檔上未寫（Table 5 只列出執行緒類型，並稱是與廠商花數月調出的預設穩定配置）。背景事實：現行 vRAN 部署通常把 P-state／C-state 全關，CPU 長期維持高頻。
- 作者描述實驗設定與其限制的逐字原句：
  - §1（規模）："Our evaluation in a commercial-grade 5G vRAN testbed,
with two 5G 100 MHz 4x4 cells and nine commercial 5G UEs,
shows that during periods of low traffic, RENC reduces the
power consumption of vRAN CPUs and servers by up to 45%
and 29%, respectively."
  - §8.1（核數配置）："Our DU uses 13 realtime CPU
cores for the two-cell configuration, and 11 for the one-cell
configuration."
  - §8.1（配置來源）："We did not design
these configurations for RENC, but rather used the default
stable configurations created over months with the vendors’
help."
  - §8.1（限制：規模小）："The small size of our
testbeds is a limitation of our work, though lab #2’s size is
close to real deployments, which often have 10–20 active
users per cell [56, Fig. 10]"
  - §3.1（限制：無公開細粒度 trace）："Although large-scale traces of cell site traffic at sub-second
granularity are not publicly available today, several studies
provide evidence for this."
  - §3.1（動機 trace 來源）："we collected TTI-level traces from two
commercial LTE cells, using the Falcon LTE sniffer [34]."
  - §4（限制：只管低負載）："We leave energy saving during high load to future work."
  - §9.2（deadline 違反的後果）："this configuration frequently"（下接「crashes the DU due to deadline violations, but we run it for this experiment.」，中間被圖字切開；另一句完整的："Upon missing a deadline, there is no option but to crash the
program."，§4.1）
  - §9.2（粗粒度 CPU 使用率會誤導）："simply running coarse-grained tool like top always
shows <9% and <27% or the MAC-to-PHY and MAC scheduler
threads, respectively, but their actual TTI deadline utilization
without RENC reaches 100% and 92%, respectively."
  - §9.1（限制：缺 RU 功耗量測）："We currently lack the precise RU power measurements
needed to quantify this"
  - §2.3（業界現況）："Today’s vRANs typically disable these features (e.g.,
FlexRAN [45]), consuming high power at all times [27]."
- 該篇用到的公開 trace／資料集：無公開資料集。作者自己用 Falcon LTE sniffer 收了兩個商用 LTE cell 的 TTI 級 trace（cell #1 在大學、9:30–9:47pm；cell #2 在住宅區、10:11pm–0:11am），檔上未寫釋出連結。檔上也明寫次秒級的大規模 cell 流量 trace 目前沒有公開的。RENC 程式碼／資料的釋出連結：檔上未寫。
- 屬 A–F 哪一類：G（不屬 A–F）。理由：沒有任何其他工作負載（AI 或非 AI）與 RAN 共用伺服器；RAN 是真的商用級堆疊（FlexRAN＋CapGemini DU＋真 RU＋真 UE），但它是唯一的工作負載，題目是 RAN 自身的 CPU 省電。若只看「RAN 半邊怎麼放進環境」，是 A 的 RAN 半邊（真堆疊、真射頻、只在 CPU＋ACC100）。
- 能證明什麼／不能證明什麼（對「以某種方式代表 RAN 佔用有依據」這件事）：
  - 能證明：（1）一組真實、有條件的 RAN CPU 佔用數字可引用——Xeon 6338N 32 核上，1 個 100 MHz 4x4 cell 用 11 個 realtime 核、2 個 cell 用 13 個，閒置時 CPU 約 129–131 W、整機 236–242 W。（2）RAN 的 CPU 佔用即使在零流量時也不為零（每 TTI 都要跑），且 sub-ms 尺度劇烈波動，控制面事件（attach／detach）會造成尖峰。（3）以平均 CPU 使用率代表 RAN 佔用會嚴重低估（top 9% 對上 deadline 佔用 100%）——這是「用固定比例佔位程式代表 RAN」做法要正視的反證。（4）商用部署預設關掉 P-state／C-state、核長期高頻，支持「RAN 核是固定保留、不讓出」的靜態保留寫法。（5）cell 大部分時間低負載（兩個 LTE cell 有 50%–80% 的 50 ms 區間流量低於峰值 1%）。
  - 不能證明：任何共置干擾的幅度或代表方式（本篇沒有鄰居）；GPU 上的 RAN 佔用；RAN 與 AI 共用資源；大規模（多 cell、多 UE）下的數字——作者自承 testbed 小。
- 與本機舊筆記不符之處：未對照。
- 檔上自身數字不完全一致之處（如實記錄，未自行調和）：整機功耗 §1 寫 240 W、Fig. 4a 寫 236 W、Fig. 8 的 Default 為 242 W；閒置 CPU 功耗 Fig. 4a 為 129 W、Fig. 8 為 131 W、Table 6 的 3400／2400 MHz 為 117 W（Table 6 的條件檔上未寫明是否含 C1）；RENC 下 CPU 功耗 Fig. 8 為 66 W、Table 6 為 67 W；核數 §8.1 寫兩 cell 13 核，Table 6 標題寫「CPU core (12x)」，§5.2.1 的舉例用「10 DU cores」。Table 3 的 ACC100 引用編號 [10] 在參考文獻中對到的是 v4l2-loopback，應為檔上引用編號錯置。
- 核對：✓全（本節由 T3 委派的子讀者全文閱讀並撰寫，T3 抽核了刊登註記、UE 與核數字句；全文 1974 行自第 1 行讀到最後一行，含附錄 A 與參考文獻；表格對照以 txt/ 為準）


### EdgeBOL 會議版（ACM CoNEXT '21；s2_edgebol.txt）
- 題名／作者（照檔）：EdgeBOL: Automating Energy-savings for Mobile Edge AI／Jose A. Ayala-Romero（Huawei Ireland Research Center）、Andres Garcia-Saavedra（NEC Laboratories Europe）、Xavier Costa-Perez（i2cat, ICREA and NEC Laboratories Europe）、George Iosifidis（Delft University of Technology）
- 年份與發表狀態（照檔上所印）：2021，會議正式刊登版（檔為 TU Delft 機構典藏封面＋出版版本）。封面註記："Document Version
Final published version"；ACM Reference Format："In
The 17th International Conference on emerging Networking EXperiments and
Technologies (CoNEXT ’21), December 7–10, 2021, Virtual Event, Germany.
ACM, New York, NY, USA, 14 pages." 封面另印頁碼 pp. 397-410、DOI 10.1145/3485983.3494849。
- 硬體（GPU 型號張數、CPU、RAM、編排）：
  - 邊緣伺服器 1 台：CPU Intel i7-8700K @ 3.70GHz、GPU Nvidia GeForce RTX 2080 Ti（文中用單數「a GPU」，張數未另寫；RAM 檔上未寫）。
  - vBS 與 UE：各為 NI USRP B210＋Intel NUC（CPU i7-8559U@2.70GHz）；NUC 台數檔上只寫複數「Intel NUCs」，未寫確切台數；RAM 檔上未寫。
  - vBS 與伺服器之間以 Gigabit Ethernet 交換器相連。功率計 GW-Instek GPM-8213＋GPM-001 轉接器量 BBU 與伺服器功耗。
  - **vBS 與 AI 服務不在同一台機器、不共用 GPU、不共用 CPU**：vBS 的基頻在 NUC 上，AI 服務在另一台有 GPU 的伺服器上。容器／K8s／編排軟體：檔上未寫。
  - 學習代理（EdgeBOL 本身）跑在哪：§4.2 寫 "The GPU speed is configured in the same machine where the learning agent runs"，即與 GPU 伺服器同機；它是否用到 GPU，檔上未寫。
- RAN 部分是什麼：真跑的 vRAN 軟體＝srsRAN 套件（LTE，3GPP R10 相容 eNB；文中稱「emulates an O-eNB」），BBU 全在 NUC 的 CPU 上；**GPU 上沒有任何 RAN 運算**。1 個 vBS。20 MHz、SISO（§3 寫「SISO LTE @ 20MHz bandwidth」）。射頻＝USRP B210，以 SMA 纜線＋20 dB 衰減器直連（非空中傳播），調 RU 發射增益得到不同上行 SNR。作者改了 srseNB 兩處：MAC 排程器（實作 airtime 與 MCS 上限兩個政策）、加 O-RAN E2 介面；另自製概念驗證的 Near-RT RIC／Non-RT RIC。
- RAN 的負載怎麼產生：負載＝AI 服務本身的請求流量（UE 經 LTE 上行送 COCO 影像、下行回 bounding box 與標籤）；沒有獨立的流量產生器或 trace。影像在 UE 端用 OpenCV 縮放。大多數實驗 1 個 UE；§6.4 多個異質使用者（N<7，第一個 SNR 平均 30 dB、每多一個低 20%）——多個 UE 是如何實體實作的（幾台 NUC／USRP），檔上未寫。§3 Fig. 6「10x 負載」是「emulate」，怎麼 emulate 檔上未寫。§6.5 動態情境：無線條件在 5–38 dB 間快速變動（由調增益產生；有無依循某條 trace，檔上未寫）。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：**全篇沒有共置的干擾者／鄰居工作負載**。只有一個服務、放在預先設定的專屬 slice 裡："We assume that
a slice dedicated for this service is created including virtualized
Base Station (vBS) and the edge server [40, 42]." 唯一接近「其他負載」的地方是 §3 用 10 倍負載代表「多使用者或其他服務」，而且只影響 BS 功耗圖："multiple users or other services. To demonstrate this, we emulate a
scenario with 10x more load, and present the same plot in Fig. 6." 多服務共用 GPU／無線資源只在 §4.4 當作未實作的延伸討論："Furthermore, we have assumed above a pre-configure slice hosting the service. Nevertheless, EdgeBOL may be extended to jointly
optimize multiple AI services concurrently with minor changes"，其中第三項是 "add additional
constraints on the coupled resources (i.e., GPU and radio)"。
  - RAN 與 AI 之間**沒有爭用同一運算資源**；兩者的耦合是「流量因果」：airtime／MCS／解析度決定每秒送到 GPU 的影像數，進而決定 GPU 負載與功耗；最佳化目標是兩台機器功耗的加權和（δ1·伺服器功耗＋δ2·vBS 功耗）。
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：只量功耗，不量 CPU 使用率／核數。
  - Performance Indicator 4 定義："Power consumption associated with processing the baseband
unit in a virtualized RAN environment."
  - §6.2："maximum net power consumption of our virtualized BS (around
7.25 W) is much smaller to that of the server (between 85 to 180 W)."
  - §6.3："the range of
power values that the BS can consume (across all policies) goes
between 4 and 8 W, which is substantially smaller to that of the
server (between 50 and 200 W)."（與上一句的伺服器範圍 85–180 W 不一致，見文末「不確定處」。）
  - §3 Fig. 5：流量上限 "higher-res images with 100% airtime generate up
to 2.8 Mb/s, compared to a capacity of around 50Mb/s (SISO LTE
@ 20MHz bandwidth)"；圖軸 BS 功耗約 4.75–5.75 W（一般負載）、5.0–7.0 W（10x 負載）。低負載時 MCS 上限越高 BS 功耗越低；10x 負載時高解析度影像反而隨 MCS 升高而功耗升高。
- AI 部分是什麼：**一般邊緣 AI 應用（行動影像分析／物件辨識），不是「RAN 用的 AI」**；只有推論，沒有訓練工作負載。"The evaluated AI service is
implemented using Detectron2 [67], developed by Facebook, which
performs object recognition. Specifically, Detectron2 is configured
with a region-based convolutional neural network (Faster R-CNN)
[56] comprising a ResNet backbone with conv4 layers and a conv5
head with a total of 101 layers." 輸入＝COCO 影像，最大解析度 640x480。批次大小、FPS 上限、推論精度（FP16 等）：檔上未寫。
  - AI／GPU 佔用與功耗數字：伺服器功耗「dominated by the GPU」（Performance Indicator 3："Power
consumption associated with computational load of the service’s requests, which is dominated by the GPU power consumption."）；§3 圖軸伺服器功耗約 75–175 W、服務延遲約 200–700 ms（Fig. 1）、GPU 延遲約 150–300 ms（Fig. 3 下）。airtime 增 80% → 伺服器功耗增 56%、延遲改善 65–80%；解析度降低 → 請求率升高 → GPU 功耗升高，但高解析度影像的 GPU 延遲較低。GPU 使用率（%）、顯示記憶體：檔上未寫。
  - 唯一與「學習」有關的運算是控制器本身（GP 貝氏線上學習、對照組 DDPG），屬控制面，不是與 RAN 共存的訓練工作負載；其資源佔用檔上未寫。
- 共用機制：**無**（無 MPS、無 MIG、無 CPU pinning／isolation 的任何描述；因為根本不同機）。控制旋鈕四個，各 11 級（共 11^4 ≃ 14.6·10^3 組）：
  1. 影像解析度（UE 端，Policy 1）；
  2. Radio airtime（上行 duty cycle 上限，Policy 2）；
  3. GPU speed（Policy 3）＝GPU 功率上限："We configure the GPU
speed by using the Nvidia driver that allows us to set the maximum
power management limit, ranging between 100 and 280W. This
runtime configuration does not affect the GPU operation. Note that
the actual GPU consumed power depends on its duty cycle."（指令名稱如 nvidia-smi，檔上未寫）；
  4. Radio MCS 上限（Policy 4）。
  決策時間尺度：Non-RT RIC 的「秒級」；每個 time period 的長度本版檔上未寫。
- 作者描述實驗設定與其限制的逐字原句：
  - §6.1（測試床）："The vBS and UE include an
NI USRP B210 as radio unit (RU) and a general-purpose computer
(Intel NUCs with CPU i7-8559U@2.70GHz) deploying the near-RT
RIC (for the vBS) and the baseband unit (BBU), implemented with
the srsRAN suite [26] (which emulates an O-eNB for experimentation)."
  - §6.1（射頻與頻寬）："The vBS and UE are connected through SMA cables with
20 dB attenuators, and we adjust the transmission gain of the RU’s
RF chains to attain different uplink SNR values. Without loss of
generality, we set 20 MHz bandwidth for the LTE interface."
  - §6.1（伺服器）："Our edge server is equipped with a CPU Intel i7-8700K @ 3.70GHz
and a GPU Nvidia GeForce RTX 2080 Ti. The vBS and server are
connected using a switch with Gigabit Ethernet technology."
  - §6.1（限制：單一使用者）："Given the complexity
of running experiments with multiple users, we rely on a single
user in most of our experiments (which render trivial low-layer
controllers)."
  - §6.4 腳註 4（限制：使用者數）："Our experimental setup is constrained to scenarios with" N < 7（N 在 txt 為數學斜體字元，未放入引句）。
  - §3（限制：結果依平台而異）："It is
important to observe that, while this is true in our experimental
testbed, it may well be different for diverse deployments (e.g. a more
energy-efficient GPU, or a higher-bandwidth radio access network)."
  - §6.3（限制：BS 型態）："Needless to say, this may
be different with different types of BS such as macro cells."
  - §4.2（限制：需要標籤）："We assume EdgeBOL is working in a pre-production phase where
the labels of the images are available for training."
  - §3（量測粒度）："Each measurement shown as a dot in the figures of this section is an
average of 150 images."
- 該篇用到的公開 trace／資料集：
  - 輸入資料：COCO（"Each request consists of an image with a variable number of objects from the COCO dataset [38]."）。
  - 作者釋出的量測資料集：https://github.com/jaayala/energy_edge_AI_dataset（§3 腳註 2；"The dataset collecting all the measurements
shown in this section is available online"）——內容是 §3 的政策組合對延遲／mAP／伺服器功耗／BS 功耗量測值，不是資源佔用時間序列。
  - 程式碼：https://github.com/jaayala/constrained_bayes_opt（§5 腳註 3）。
- 屬 A–F 哪一類：**G（不屬 A–F）**。理由：RAN 是真 srsRAN＋USRP（A 的 RAN 半邊），AI 也是真的 GPU 推論，但兩者在不同機器，沒有任何共用的 CPU／GPU；RAN 在這裡是「把 AI 請求送進 GPU 的管道」與「另一個要算功耗的設備」，不是與 AI 爭用運算資源的佔用者。
- 能證明什麼／不能證明什麼：
  - 能證明：（1）頂會論文以「GPU 功率上限」當作 GPU 側的資源控制旋鈕（稱為 GPU speed），並以外接功率計量整機功耗；（2）無線側設定（airtime／MCS）會改變送達 GPU 的請求率，因而改變 GPU 負載與功耗——即 RAN 與 AI 之間可以只有「流量耦合」而無資源爭用；（3）真 vRAN 軟體測試床常見規模是 1 個 vBS、1 個 UE、纜線直連、LTE 20 MHz。
  - 不能證明：任何「RAN 與 AI 同機／同卡共用」的做法或干擾幅度；RAN 佔多少 CPU／GPU；訓練與 RAN 共存；MPS／MIG／pinning 的效果；「RAN 用 AI」的推論負載形狀。不可引用此篇作為「以 X 方式代表 RAN 佔用」的依據。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（本節由 T3 委派的子讀者全文閱讀並撰寫，T3 抽核了硬體、軟體與刊登註記字句；s2_edgebol.txt 全文 2328 行讀完，含參考文獻；圖內文字因雙欄抽取散落，數值軸僅能讀到刻度）

### EdgeBOL 期刊版（IEEE/ACM Transactions on Networking 2023；s2_edgebol_ton.txt）
- 題名／作者（照檔）：EdgeBOL: A Bayesian Learning Approach for the Joint Orchestration of vRANs and Mobile Edge AI／Jose A. Ayala-Romero、Andres Garcia-Saavedra（兩人本版均列 NEC Laboratories Europe GmbH）、Xavier Costa-Pérez（NEC Laboratories Europe、i2CAT、ICREA）、George Iosifidis（Delft University of Technology）
- 年份與發表狀態（照檔上所印）：2023，期刊已接受，檔為「作者接受稿」封面＋IEEE early-access 排版（頁碼未定）。封面註記："Document Version
Accepted author manuscript"；每頁頁首："This article has been accepted for inclusion in a future issue of this journal. Content is final as presented, with the exception of pagination."；稿件歷程："Manuscript received 11 March 2022; revised 19 September 2022 and
22 February 2023; accepted 3 April 2023"。封面的 APA 引用另印「IEEE/ACM Transactions on Networking, 31(6), 2978 - 2993」、DOI 10.1109/TNET.2023.3268981。與會議版的關係："This work has been partially published in a preliminary
conference version [13]."
- 硬體（GPU 型號張數、CPU、RAM、編排）：**與會議版完全相同**——"Our edge server is equipped with a CPU Intel i7-8700K
@ 3.70GHz and a GPU Nvidia GeForce RTX 2080 Ti."；vBS／UE 為 USRP B210＋Intel NUC（i7-8559U@2.70GHz）；Gigabit Ethernet 交換器；GW-Instek GPM-8213 功率計。RAM、NUC 台數、編排軟體：檔上未寫。vBS 與 AI 服務仍在不同機器，不共用 GPU／CPU。
- RAN 部分是什麼：同會議版——srsRAN（LTE，「emulates an O-eNB」）、1 個 vBS、20 MHz、SISO、USRP B210 以 SMA 纜線＋20 dB 衰減器直連；BBU 在 NUC 的 CPU，GPU 上無 RAN 運算。本版新增一句界定範圍："We assume that the RAN technology
can be configured in terms of time domain and data rate (airtime and MCS in this formulation, respectively). Other radio
technologies are out of the scope of this paper." 文中多次宣稱方法與 RAN 世代（4G／5G）無關，但實驗只有 LTE。
- RAN 的負載怎麼產生：同會議版——AI 服務的 COCO 影像上行流量；大多 1 個 UE，§VI-D 多個異質使用者，上限見腳註 6："Our experimental setup is constrained to scenarios with N < 7." 多 UE 的實體實作方式檔上未寫。本版明寫請求率是可變的（非固定 FPS）："Note that this is
a consequence of the variable frame rate considered in our
testbed." 摘要新增「real traces」一詞（"and apply it to a range of experiments with real traces"），但全文沒有指名任何流量或通道 trace；能對應到的只有 COCO 影像與作者自己的量測資料集。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：**同會議版，沒有共置干擾者**。§III 的 10 倍負載："To demonstrate this, we emulate a scenario with 10x more
load, and present the same plot in Fig. 7."（怎麼 emulate 仍未寫）。本版把「多服務」移到附錄 B，並把理由講得更白——單一服務放在專屬 slice 正是為了**不處理**服務間的干擾："In this work, we assume a pre-configured slice hosting the
edge service. This allows us to decouple the impairments and
couplings across different services." 多服務共用 GPU 與無線資源的延伸仍未實作，且作者自己加上警語："hence introducing convergence delays – and therefore must
be employed with caution and in small-scale settings only."
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：數字與會議版相同，只量功耗。§VI-B：vBS 最大淨功耗 "(around 7.25 W) is much smaller than that of the server
(between 85 to 180 W)." §VI-C："the range of power values that
the BS can consume (across all policies) goes between 4 and
8 W, which is substantially smaller than that of the server
(between 50 and 200 W)." §III：100% airtime 高解析度最多 2.8 Mb/s，對 50Mb/s 容量（SISO LTE @ 20MHz）。CPU 使用率／核數：檔上未寫。
- AI 部分是什麼：同會議版——Detectron2 的 Faster R-CNN（ResNet backbone，conv4 layers＋conv5 head，共 101 層）、COCO 影像、只有推論、一般邊緣影像分析應用（非 RAN 用 AI）、無訓練工作負載。本版宣稱方法不綁定模型（"the image recognition model (Faster
R-CNN, RetinaNet, YOLOv3, etc.)"），但 RetinaNet／YOLOv3 只是列舉，沒有實驗。附錄 C 另以「預測性維護」為假想例說明可推廣，並自承："Although we cannot directly transfer the
measurement findings in Sec. III to very different applications,"
- 共用機制：無（無 MPS／MIG／CPU pinning）。旋鈕同會議版四個（影像解析度、airtime、GPU 功率上限 100–280W、MCS 上限），各 11 級。**本版新增決策週期數字**："We configure the duration of the
time periods to 2 seconds."
- 作者描述實驗設定與其限制的逐字原句：（除上列各句外）
  - §VI-A（GPU 旋鈕）："We configure the GPU speed by using the Nvidia driver
that allows us to set the maximum power management limit,
ranging between 100 and 280W."
  - §VI-A（單一使用者）："we rely on a single user in most of our experiments (which
render trivial low-layer controllers)."
  - §VI-C（BS 型態）："Needless to
say, this may be different with different types of BS such as
macro cells."
  - §IV-B（需要標籤）："We assume EdgeBOL
is working in a pre-production phase where the labels of the
images are available for training."
- 該篇用到的公開 trace／資料集：同會議版——COCO；量測資料集 https://github.com/jaayala/energy_edge_AI_dataset（§III 腳註 3）；程式碼 https://github.com/jaayala/constrained_bayes_opt（§V 腳註 5）。
- 與會議版的差異（彙整）：題名改；作者一的單位由 Huawei Ireland 改列 NEC；新增 §IV-D（為何用 contextual bandit 而非完整 RL）、Table I（實驗發現摘要；txt 只抽到表題，表內文字未抽出）、Fig. 13 擴充為成本＋各指標、新增 Fig. 14（多使用者下 EdgeBOL 與最佳政策對照）、附錄 A／B／C（會議版 §4.4 的內容移入並擴寫，新增「異質邊緣服務」）；新增 time period＝2 秒、可變 frame rate 的說明；相關工作新增作者自己的 vBS 節能貝氏學習一文［35］。測試床、模型、資料集、功耗數字、演算法均未變；沒有新增任何「共置／共用運算資源」的實驗。
- 屬 A–F 哪一類：**G（不屬 A–F）**，理由同會議版：真 srsRAN 與真 GPU 推論分處兩台機器，無共用運算資源；附錄 B 還明說用專屬 slice 把跨服務耦合切開。
- 能證明什麼／不能證明什麼：同會議版。期刊版額外可引的只有：（1）非即時控制迴路週期 2 秒的設定；（2）作者自述「單一服務＋專屬 slice」是為了避開跨服務耦合——可作為「文獻中 RAN 與邊緣 AI 聯合編排的工作未處理同機資源爭用」的佐證。仍不能證明任何同機同卡共用、訓練共存或 RAN 佔用代表方式。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（本節由 T3 委派的子讀者全文閱讀並撰寫，T3 抽核了硬體、軟體與刊登註記字句；s2_edgebol_ton.txt 全文 1830 行讀完，含參考文獻與作者簡介；圖本體未抽成文字，只有圖說；Table I 內容未抽出）


### vrAIn（IEEE TMC 21(7) 後印本；s2_vrain.txt）
- 題名／作者（照檔）：vrAIn: Deep Learning based Orchestration for Computing and Radio Resources in vRANs／Jose A. Ayala-Romero, Andres Garcia-Saavedra, Marco Gramaglia, Xavier Costa-Perez, Albert Banchs, Juan J. Alcaraz（Trinity College Dublin、NEC Labs Europe、i2CAT／ICREA、Universidad Carlos III de Madrid、Technical University of Cartagena）
- 年份與發表狀態（照檔上所印）：檔首為機構典藏的後印本封面，註記："This is a postprint/accepted version of the following document:"；"Ayala Romero, J.A., García Saavedra, A., Gramaglia, M., Costa Pérez,
X., Banchs, A. y Alcaraz, J.J. vrAIn: Deep Learning based Orchestration for
Computing and Radio Resources in vRANs. IEEE Transactions on Mobile
Computing, 21(7), July 2022, Pp. 2652-2670"；"DOI: https://doi.org/10.1109/TMC.2020.3043100"；版權行印「© 2020 IEEE」。即：期刊卷期年為 2022 年 7 月，版權年／DOI 年為 2020。另檔上自述為會議版的擴充："This paper extends our preliminary conference version [9] with the following contributions:"（[9] 在參考文獻列為 Proc. of ACM MobiCom 2019）。
- 硬體（GPU 型號張數、CPU、RAM、編排）：無 GPU（GPU 只以假設語氣提到「可加速訓練」）。測試床計算節點兩種：2 核 i7-5600U @2.60GHz、4 核 i7-8650U @1.90GHz（關 Turbo Boost 與 hyper-threading）；每個 RAP 一台 USRP B210 經 USB3.0 接上。編排＝單一計算節點上的 Docker 容器（未用 Kubernetes，只說可整合）。RAM 檔上未寫。量 DRL 開銷時提到的是「i7-8750 CPU core」（與測試床兩種 CPU 型號都不同，見末欄）。
- RAN 部分是什麼（分兩部分）：
  - **測試床（§1、§4–§6）＝真跑的 vRAN 軟體**：srsLTE 的 srseNB（4G LTE eNB 全堆疊，PHY 到 RRC／GTP 都在 CPU），過真射頻（USRP B210）；vRAP 設定為 SISO、10 MHz；PHY 設 3 個 DSP worker。聚焦上行（PUSCH 解碼）。vBS 數：§6.1 為 1 個 vRAP；§6.2 為 2 個 vRAP 共用同一台 i7-5600U、容量限成 1 個 CPU 核。
  - **離線預訓練規模實驗（§5.2、Fig. 15）＝不是真 RAN**：{1,2,4,8,16} 個 vRAP／{2,4,8,12,22} 核是用演算法 2 配「digital twin」（由真系統資料訓練的前饋神經網路）離線算的；檔上未寫有實際架 16 個 vRAP。
  - **大規模評估（§7）＝模擬**：自建模擬器（依 3GPP 指引），197 個 vRAP、每 vRAP 平均 10 UE、下行、每個 vRAP 各自一個 vrAIn 實例（每叢集只含 1 個 vRAP）；「運算不足導致解碼錯誤」由一個以作者資料集訓練的 DNN 判定，不是真跑基頻。
- RAN 的負載怎麼產生：
  - 測試床：每個 RAP 配一個 UE（srsLTE UE 堆疊＋一台 USRP，跑在獨立的計算節點上，不與 vRAP 共用資源），單一 UE 送「聚合負載」。流量＝UDP（Poisson 產生；§1 玩具實驗為最大標稱負載），§6.2 另測 TCP；流量產生器工具名稱檔上未寫。線上實驗用作者自訂的「synthetic context patterns」（Fig. 12：以改 UE 發射功率模擬約 120 秒來回一趟的 SNR 樣態；負載為 Poisson、平均每 6 個 stage 變一次＝最大容量的 5/10/30/50/70/85/50/30/10%），週期 54 stage。訓練資料集三種情境：靜態（負載 1–100%、SNR 10–40 dB）、動態（UE 移動約 25 m 往返）、2 個 UE。
  - 註：§1 的玩具實驗寫的是「off-the-shelf LTE user equipment」，§4 寫的是 srsLTE UE 堆疊——檔上兩處說法不同。
  - 模擬：羅馬尼亞一個營運中 RAN 的拓撲（197 個接取點）＋取自 [44] 的「synthetic traffic patterns」（一週，分析其中 24 小時平日）。
- 共置的干擾者／鄰居是用什麼代表的（逐字）：**鄰居就是另一個真的 vRAP（另一個 srseNB 容器＋自己的 USRP 與 UE）**，不是第三方應用、不是 stress 類壓力器、也沒有 AI 工作負載。全篇沒有出現任何非 RAN 的共置工作負載。
  1. 動機圖（§1，Fig. 1）："Fig. 1 illustrates a set of vRAPs
sharing a common pool of CPUs to perform radio processing tasks such as signal modulation and encoding"
  2. §6.2 受限運算容量實驗（此頁文字檔逐字元碎裂，以下為連續片段，三段原文相連但被圖表字打斷）："second vRAP in our i7-5600U compute node limiting its ca"…"pacity to a single CPU core, i.e., both vRAPs (“vRAP1” and" "“vRAP2”) have to compete for these resources during peak periods"
  3. 兩個 vRAP 的差異只靠負載樣態製造（RAP1 的情境樣態比 RAP2 慢 3 倍；Fig. 22 再把 RAP2 平均負載設為 RAP1 的 k 倍）；圖題："vRAN with 2 heterogeneous vRAPs vs. 4 benchmarks"（Fig. 22）
  4. §7 模擬反而**關掉**多 vRAP 共用："we disable vrAIn for exploiting multi-vRAP"（接續片段："when pooling computing capacity"）——亦即 197 個 vRAP 的模擬裡沒有鄰居競爭。
- RAN 佔多少資源、怎麼量或怎麼設定（數字連條件）：
  - SISO 10 MHz LTE vRAP 原型："shown by Figs. 2-4, each of our vRAP prototypes requires" "one full CPU core at most."（§6.1；即單一 vRAP 最多吃滿 1 核，i7-5600U／i7-8650U）
  - Fig. 2–4：SISO 10 MHz、上行、單一 i7-5600U 核（或 i7-8650U 核），橫軸 CPU time allocation 40–70%、縱軸 MCS 0–18；高 MCS 需要較多 CPU 時間份額，份額不足則解碼逾時、吞吐下降（圖只給熱區，檔上未列逐點數值）。圖題："Fig. 2. A SISO 10-MHz LTE vRAP with maximum uplink traffic load
and high SNR."
  - 時限：HARQ 3 ms（3 個 pipeline stage）；每 1 ms subframe 交給一個 DSP worker。
  - §6.2：2 個 vRAP 共 1 個 CPU 核（即合計需求上看 2 核、只給 1 核）。
  - §7 模擬：「100% provisioning」定義為不用 vrAIn 時尖峰不發生逾時的最小 CPU 量，再縮到 85%、70%；絕對核數檔上未寫。
  - 摘要宣稱：相對 CPU 無感方法省運算容量最多 30%。
- AI 部分是什麼：只有 vrAIn 自己（資源編排器，屬「管 RAN 的 AI」而非與 RAN 搶資源的 AI 工作負載）：3 個稀疏自編碼器／vRAP、DDPG actor-critic（各 5 隱藏層）、每 vRAP 一個 MCS 分類器（11 隱藏層）；Python＋Keras；每 20 秒一個 stage。
  - 訓練在哪：自編碼器與 radio 分類器離線預訓練（Table 1：N1、N3＝∞ (trained offline)）；actor-critic 可線上每 stage 更新（演算法 1）或先用 digital twin＋replay buffer 離線預訓練（演算法 2）。
  - 是否與 RAN 同機：**檔上未寫**。唯一的開銷數字是在「single i7-8750 CPU core」上量的（16 vRAP 時算一個 action <20 ms；一個 100 筆的訓練 batch 約 40 ms），未說這顆核是否就是跑 vRAP 的節點，也**沒有量 vrAIn 的推論／訓練對 vRAP 解碼時限的干擾**。
  - 無其他 AI 推論或訓練工作負載與 RAN 共置。
- 共用機制：Docker（cgroups）＋Linux CFS 的 CPU quota（cpu.cfs_quota_us／cpu.cfs_period_us，預設 100 ms），由 vrAIn 動態設定每個 vRAP 的 CPU 時間上限；為此把 srsLTE eNB 的 DSP 執行緒從 real-time 改成 SCHED_NORMAL。CPU pinning／cpuset／isolcpus：檔上未寫。cpu shares：檔上只泛稱 CFS「weight based allocation」，實作用的是 quota。無加速器。
- 作者描述實驗設定與其限制的逐字原句：
  - §4（測試床）："Our vRAN testbed comprises one SDR USRP5 per RAP
as RRU radio front-end attached via USB3.0 to (i) a 2core i7-5600U @ 2.60GHz compute node or (ii) a 4-core
i7-8650U @ 1.90GHz compute node,6 where we deploy
our vRAP instances."；腳註："5. USRP B210 from National Instruments/Ettus Research." "6. Intel Turbo Boost and hyper-threading are deactivated."
  - §4（軟體與 UE）："We build our experimental prototype around srsLTE’s
srseNB."；"Similarly, we deploy a UE per RAP,9 each using
one USRP attached to an independent compute node where
an srsLTE UE stack runs (UEs do not share resources).
Finally, with no loss in generality, we configure the vRAPs
with SISO and 10 MHz bandwidth.10"
  - §4 腳註 9（限制：單一 UE）："9. We use a single UE transmitting aggregated load (from several
users)—note that vrAIn is scheduler-agnostic."
  - §4（DSP 數）："Since our computing infrastructure
consists of 2 and 4-core processors, we set up a total number
of 3 DSPs, which is sufficient since the HARQ process
imposes a latency deadline of 3 ms (3 pipeline stages)."
  - §4.1（共用機制）："we follow a typical NFV-based approach [38] providing CPU reservations,
which ensures isolation across different vRAPs.11"；"Hence, we implement a computing resource
control action ci ∈ C as a CFS CPU quota, which effectively
upper bounds the relative CPU time allowed to each vRAP
i."
  - §4.1（改排程類別）："In order for vrAIn to exploit Docker’s CFS resource
controller, we need to set the default scheduling policy of
the DSP threads in srsLTE eNB, real-time by default, to
SCHED_NORMAL, which is the default scheduling policy in a
Linux kernel."
  - §4.1（限制：單節點）："although our platform uses, for
simplicity, Docker containers over a single compute node
for resource pooling, vrAIn can be integrated into a multinode cloud using, e.g, Kubernetes or Docker Swarm."
  - §1（玩具實驗條件）："We set up an off-the-shelf LTE user
equipment (UE) and a vRAN system comprising srsLTE,
an open-source LTE stack, over an i7-5600U CPU core @
2.60GHz as BBU and a software-defined radio (SDR) USRP
as RRU radio front-end. We let the UE transmit uplink UDP
data at maximum nominal load with high SNR channel
conditions"
  - §4.3（負載）："The UE is located at a fixed distance
from the vRAP and transmits Poisson-generated UDP
traffic with fixed mean and fixed power for 60 seconds"
  - §5（限制：合成樣態）："we use the synthetic context patterns shown in
Fig. 12, with periods of 54 stages, for most of our online
experiments. Note that these sequences are constructed to
reflect extreme scenarios with high variability."
  - §4.3（DRL 開銷）："For instance, computing an
action takes less than 20ms for a cluster with 16 vRAPs
on a single i7-8750 CPU core. Concerning training (backpropagation), one batch over 100 context-action pairs takes
around 40ms in the same platform. Certainly, the use of
GPUs would expedite these processes."
  - §4.3（實作）："We implemented vrAIn with the parameters shown in
Table 1 using Python and Keras. In our implementation,
the time between two stages takes 20 seconds and each
context sample consists in T = 200 samples."
  - §5.2（離線規模，非實機）："We hence set up vRANs with {1, 2, 4, 8, 16} vRAPs and, respectively, {2, 4, 8, 12, 22} cores of computing capacity"
  - §7.1（模擬的假設與限制）："we assume all RAPs are SISO 10-MHz LTE vRAPs with the"；"Our custom-built simulator follows the 3GPP guidelines"；"due to the difficulty to capture the
computing behavior of our vRAPs in a tractable model for
simulation (see §1), we have implemented a deep neural network (DNN), trained using our dataset, to determine when
decoding errors occur due to lack of computing resources."；"We simulate one regular week using synthetic traffic
patterns obtained from [44], which emulate the behavior
of real RANs at scale (see [44] for details)."
  - §7.1（拓撲）："in Romania15, with 197 access points distributed"
- 該篇用到的公開 trace／資料集：
  - 作者自己釋出的資料集（訓練用，測試床量得的 context／action／效能樣本；digital twin 用了其中 8833 筆）："14. Our dataset is available at https://github.com/agsaaved/vrain."
  - §7 流量樣態取自 [44]（C. Marquez et al., “Identifying Common Periodicities in Mobile Service Demands with Spectral Analysis”，檔上標「under review for MedComNet 2020」，附 github.com/mgramagl/mywebsite 下的 PDF 連結）；檔上稱其為「synthetic traffic patterns」，未說是公開 trace 檔。
  - 羅馬尼亞 RAN 拓撲：檔上只說統計分析見 [15]，未給資料連結。
  - 展示影片：https://youtu.be/1I8mcnHQcW8（腳註 13）。
- 屬 A–F 哪一類：G（無「RAN 與 AI 工作負載共用運算資源」；AI 只是編排器，其與 RAN 是否同機檔上未寫）。就 RAN 半邊而言：測試床是 A 的 RAN 半邊（真 srsLTE＋真射頻，但只在 CPU）；共用手法近 F 的動態版（以 CFS quota 給每個 vRAP 一個可調的 CPU 時間上限，而非靜態切分）；§7 屬 E（模擬器＋DNN 代表運算不足的後果）。鄰居＝另一個真 vRAP，不屬 D。
- 能證明什麼／不能證明什麼：能證明（1）期刊論文以「兩個真 srseNB 容器共用 1 個 CPU 核＋CFS quota」作為共用平台競爭的實驗形式，鄰居就是同類的 vRAP；（2）SISO 10 MHz LTE vRAP 最多約吃 1 核，且 CPU 需求隨 MCS／SNR／負載非線性變動；（3）大規模部分可用「由實測資料訓練的 DNN／digital twin」取代真 RAN。不能證明：RAN 與任何非 RAN 工作負載（含 AI 推論／訓練）共置時的干擾；GPU 上的共用；DRL 控制器本身對 RAN 的資源衝擊（未量）；5G NR／MIMO／更寬頻寬下的佔用（僅宣稱 agnostic，未實測）；真實鄰居應用或壓力器造成的干擾幅度。
- 與本機舊筆記不符之處：未對照。檔內自身不一致處：（a）§1 UE 為「off-the-shelf LTE user equipment」，§4 為 srsLTE UE 堆疊；（b）DRL 開銷量在 i7-8750，測試床 CPU 為 i7-5600U／i7-8650U；（c）§3.4 內文以 B1／B2 稱 replay buffer／digital twin 的抽樣數，演算法 2 與下一段卻用 B4／B5；（d）§7.2 末出現「75% under-provisioning」，其餘皆為 70%／85% provisioning；（e）封面卷期年 2022 與版權年 2020 並存（後印本常態，非矛盾）。
- 核對：✓全（本節由 T3 委派的子讀者全文閱讀並撰寫，T3 抽核了測試床硬體與共用機制字句；s2_vrain.txt 全文 9511 行自第 1 行讀到最後一行，含參考文獻與作者簡介；其中約第 2336–8849 行（論文第 11–14 頁，§5.2 後半、§6、§7.1 前半）在文字檔中被拆成逐字元／音節碎行且雙欄交錯，已逐行拼讀，但該段引句只能取連續片段，圖 17–23 的座標數值無法可靠還原；無版面模式檔可對照。）




---

# 附錄 H（原始紀錄 rec_T4.md）

## H2 研讀紀錄 — 讀者 T4（11 篇＋1 重複版本確認）

- 讀法：每篇以 Read 讀完 `txt/<檔名>.txt` 全部行數。圖只讀到圖說與被抽出的文字，圖形本身未看。
- 引文：本檔所有英文逐字引句以成對的雙層方括號（U+27E6／U+27E7）標示，收在 `rec_T4.quotes.json`，以 `verify.py` 比對 `txt/`。
- 類別代號依 `_讀者指示.md`（A–F；G＝不屬 A–F）。

---

<!--src:s2_2502.00603.txt-->
### Hades（arXiv 2502.00603）

- 題名／作者（照檔）：Hades: Hierarchical Adaptable Decoding for Efficient and Elastic vRAN／Jincao Zhu, Kobus Van Der Merwe（University of Utah）, Xenofon Foukas, Bozidar Radunovic（Microsoft）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2502.00603v1 [cs.NI] 2 Feb 2025」，無刊登註記。
- 硬體：⟦We evaluate Hades using off-the-shelf Intel Xeon Gold 6126 CPU (24 cores @ 2.6 GHz) servers on the edge and remote sides as vRAN servers, connected via a 100 GbE switch.⟧（Sec. 6）。無 GPU；RAM、編排檔上未寫。
- RAN 部分是什麼：真 vRAN 軟體（改過的 srsRAN，5G NR），全在 CPU。⟦We use the open-source srsRAN [14] as the code base for the implementation of Hades.⟧（Sec. 1）；把 LDPC 解碼工作執行緒從 slot worker 拆出，⟦Each decoder worker is assigned to a single CPU core, allowing the parallelization of decoding tasks across multiple CPU cores.⟧（Sec. 5.1）。DU 拆成 edge DU／remote DU，上行解碼的後段迭代可經 midhaul 卸到遠端。
- RAN 的負載怎麼產生：trace 驅動的流量產生器＋模擬射頻前端（非真 UE）。⟦We emulated variable decoding loads using multiple 20MHz cells. To test with realistic cell traffic pattens (packet size, MCS, intervals), we used a traffic generator based on traces collected from real-world cells via the Falcon sniffer [10], capturing a variety of traffic patterns at peak times.⟧；⟦To generate the load, we randomly pick traffic flows from the trace for each cell. The spectrum is fully loaded by adding as many flows as possible.⟧；⟦For injecting emulated traffics, emulated radio front-ends are used.⟧（皆 Sec. 6）。cell 數 2–10、每 cell 20 MHz；天線數檔上未寫。另自述有單 cell 空中實測：⟦We evaluate Hades with both over-the-air single-cell setup and aggregated multiple-cell-emulated traffic setup.⟧（Sec. 1；但 Sec. 6 內文只見多 cell 模擬流量的結果，未見空中實測的硬體描述）。
- RAN 佔多少資源、怎麼量或怎麼設定：以「限制 edge 解碼核心數」設定，不是量測佔用率。⟦To simulate edge computing resource constraints, we limit the number of cores for edge decoding workers, with each core capable of decoding at 250 bits/µs.⟧（Sec. 6）。10 個 20 MHz cell 滿載 UDP 下，基準做法在 10 核時吞吐掉 90%：⟦BaseLine, in particular, encounters an early throughput cliff (90% decrease) as CPU resources dwindle (10 cores)⟧（Sec. 6.1）。背景數字（引他文）：⟦particularly for uplink decoding, which can account for over 60% of the vRAN workload⟧（Sec. 1）；腳註 5 ⟦For example, decoding one cell at the edge needs 24W (a 400W Nokia Airframe server supports 10 cells), while offloading only needs 3.5W of power consumed by an optical module.⟧
- AI 部分是什麼：無 AI 工作負載。只在相關工作提到 vrAIn 與以 LLR 預測可解碼性（門檻法，非模型）。
- 共用機制：無「RAN 與其他工作負載共用」；是 RAN 自身解碼工作在 edge 與 remote 之間分配（CPU 核心綁定＋EDF 佇列）。
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦It is important to note that the original srsRAN implementation lacks a deadline mechanism for uplink processes.⟧（Sec. 6）
  - ⟦Due to this inherent limitations, comparing against native srsRAN as a baseline is not possible.⟧（Sec. 6）
  - ⟦This controlled environment excludes the influence of MAC Control Elements (MAC-CE) and considers a single traffic type for a fair comparison against the native Nuberu framework⟧（Sec. 6.1）
  - ⟦might not precisely reflect typical real-world traffic patterns, the results provide valuable insights.⟧（Sec. 6.3，講混合流量比例 5%／50%／其餘）
- 公開 trace／資料集：自行以 Falcon sniffer（文獻 [10]，Falkenberg & Wietfeld, GLOBECOM 2019）在真實 cell 收的上行排程紀錄（封包大小、MCS、間隔、裝置 ID）；檔上未給下載連結，未說公開。
- 類別：B（只有上行 LDPC 解碼這一段的負載被放大／限制，流量形狀由真實 cell trace 驅動、射頻為模擬前端）；非共置研究。
- 能證明什麼／不能證明什麼：能證明「用真實 cell 的排程 trace（封包大小、MCS、間隔）隨機抽流、灌進 srsRAN＋模擬射頻前端來產生多 cell 解碼負載」是有人用的做法；能引「每核解碼 250 bits/µs」「上行解碼佔 vRAN 工作量 60% 以上（引他文）」。不能證明任何 GPU 佔用、不能證明 RAN 與 AI／其他應用共置時的干擾；沒有干擾者工作負載。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1093 行全讀）

---

<!--src:s2_2509.04625.txt-->
### Nexus（arXiv 2509.04625）

- 題名／作者（照檔）：Nexus: Efficient and Scalable Multi-Cell mmWave Baseband Processing with Heterogeneous Compute／Zhenzhou Qi, Chung-Hsuan Tung, Zhihui Gao, Tingjun Chen（Duke University）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2509.04625v2 [cs.NI] 25 Feb 2026」，無刊登註記。
- 硬體：⟦We perform all profiling (e.g., Fig. 4) and experiments using two Dell PowerEdge R750 servers, interconnected via a Dell EMC PowerSwitch Z29264F-ON using 100 G QSFP28 DAC cables.⟧（Sec. 6）。RU 端 ⟦emulates the RUs, each generating baseband traffic corresponding to multiple UEs. It features a 64-core Intel Xeon Gold 6548N CPU @2.6 GHz⟧；DU 端 ⟦emulates the DUs, executing the vRAN baseband processing pipeline with Nexus. It is equipped with a 56-core Intel Xeon Gold 6348 CPU @2.6 GHz⟧，兩張 Silicom Lisbon P2 ACC100（一張切 16 個 VF）。無 GPU 參與基頻（GPU 只在比較 DL 預測器推論時間時出現，型號檔上未寫；GTX1070 只用來校驗功率量法）。RAM 檔上未寫；無容器編排。
- RAN 部分是什麼：只有上行 PHY 基頻（FFT、通道估計、等化、解調、LDPC 解碼），FR2 numerology 3，無 MAC 以上、無核心網。⟦Built on top of the Agora [11] and Savannah [27] codebases, Nexus extends support for multiple implementations⟧（Sec. 4.3）；⟦This work focuses on split option 8, where the entire baseband stack is centralized in the distributed unit (DU).⟧；⟦As such, Nexus focuses exclusively on uplink processing.⟧（Sec. 3）。DSP 在 CPU、LDPC 解碼可卸到 ACC100 eASIC。
- RAN 的負載怎麼產生：另一台伺服器模擬 RU，把基頻樣本經 100 GbE 串流過來（非真 UE、無射頻、非 trace）；負載形狀是參數掃描：MIMO {1×1, 2×2, 4×4}、頻寬 {100, 200, 400} MHz、時域流量負載與傳輸頻寬比例各 {25, 50, 75, 100}%、MCS {10, 12, 17, 20}；多 cell 實驗一律滿載：⟦to stress-test Nexus under extreme conditions as MCS17 imposes a higher computational load [11, 27].⟧（Sec. 7.3）。cell 數 1–16。
- RAN 佔多少資源、怎麼量或怎麼設定：以每 cell 配幾個 CPU 核＋幾個 ACC100 VF 表示，量 99.9 百分位處理延遲是否在 3-slot（0.375 ms）內。
  - ⟦For example, a single CPU core can support a 1×1 400 MHz cell with⟧（後接「ρt = 25%」，Observation 2，純軟體無加速器）。
  - 1 核＋1 VF 可撐滿載的 1×1 100 MHz、1×1 200 MHz、2×2 100 MHz（Observation 3）；1×1 400 MHz 滿載選 3 核＋1 VF、22.2 W（Sec. 4.4）；4×4 100 MHz 需 4 核＋4 VF，多 cell 時升到 5 核＋5 VF。
  - ⟦Nexus supports up to sixteen simultaneous cells using a total number of sixteen worker cores and sixteen ACC100 VFs, resulting in aggregated data rate of 3.91 Gbps.⟧（Sec. 7.3，1×1 100 MHz、100% 負載、MCS17）
  - ⟦Our experiments are limited to eleven cells, which already occupy 55 of the 56 available cores (including streaming and master cores).⟧（Sec. 7.3，11 個 cell 各 3 核＋1 VF，共 33 worker 核、5.37 Gbps）
  - ⟦Each active core contributes approximately 7 W of dynamic power, consistent with prior studies [27]⟧；每個 VF 約 1.2 W（Sec. 4.2）。
- AI 部分是什麼：只有排程用的隨機森林可行性分類器（50 棵樹，CPU 上微秒級推論，初始化時跑一次），離線訓練；另比較 MLP／1D CNN／TinyNet。不是與 RAN 共用資源的 AI 工作負載。⟦While GPU execution improves throughput, it introduces non-negligible CPU–GPU transfer overhead, which is why GPU inference in our experiments is often slower than CPU inference.⟧（Sec. 7.2）
- 共用機制：cell 與 cell 之間共用同一台伺服器，但核心與 VF 不重疊（CPU pinning＋SR-IOV VF）；仍量到記憶體頻寬／PCIe 競爭造成的延遲上升，用線性模型修正。⟦Academic platforms (e.g., Agora [11], Hydra [19]) and industry-grade implementations (e.g., srsRAN [37], OAI [24], Intel FlexRAN [21]) all dedicate physical cores to baseband tasks by isolating cores, disabling hyper-threading, and using real-time priorities.⟧（Sec. 5.1）；⟦To ensure real-time PHY processing, specific CPU cores are isolated and dedicated to Nexus⟧；⟦We also disable hyper-threading and employ thread affinity, mitigating the impact of sharing resources among logical cores.⟧（Sec. 6）
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦Sharing cores across cells introduces non-deterministic context-switching delays: for example, on modern Intel Xeon CPUs, a single round of context switches among four cells can incur⟧（後接「≈60 μs, which is already 20% of the 3-slot deadline」，Sec. 5.1）
  - ⟦This makes it infeasible to sustain detailed logging beyond sixteen cells without impacting system performance.⟧（Sec. 7.1）
  - 另見上列「Our experiments are limited to eleven cells…」「As such, Nexus focuses exclusively on uplink processing.」
- 公開 trace／資料集：自述開源程式與量測（文獻 [2]，github functions-lab/agora-mmwave）；9K 組剖析實驗、原始 trace 逾 300 GB（Sec. 7.2），是否整包公開檔上未明寫。
- 類別：B（只跑上行基頻運算核心，負載為參數化合成樣態、由模擬 RU 送樣本）＋F（核心／VF 靜態不重疊配置）。無 AI 共置、無非 RAN 鄰居。
- 能證明什麼／不能證明什麼：能證明「不接射頻、用另一台機器模擬 RU 送基頻樣本、以 (MIMO, 頻寬, 流量負載比例, 傳輸頻寬比例, MCS) 五個參數定義每 cell 運算需求」是被接受的做法；能引「每 cell 需幾核」的具體數字（限 FR2、Agora 系 PHY、Xeon Gold 6348＋ACC100）；能引「即使核心不重疊，多 cell 同機仍有競爭」。不能推到 FR1／OAI／srsRAN 全堆疊，也不能推到 GPU；沒有 AI 或其他應用當干擾者。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–1830 行全讀；中段大量為圖座標碎字）

---

<!--src:s2_2609.24765.txt-->
### ALARM（arXiv 2609.24765）

- 題名／作者（照檔）：ALARM: Adaptive Layer-Aware Resource Management for Power-Efficient vRANs／Ali Srour, Farzad Veisi, Sami Taktak, Vania Conan（CEDRIC Lab, CNAM, Paris）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2609.24765v1 [cs.NI] 21 Sep 2026」，無刊登註記。
- 硬體：單板電腦，無 GPU。⟦The gNB is implemented using srsRAN 5G [7], deployed on Odroid H4 (8-core Intel Core i3 @ 1.8 GHz) and Raspberry Pi 5 (4-core ARM Cortex-A76 @ 2.4 GHz) single-board computers.⟧（Sec. IV-A）。RAM、編排檔上未寫。
- RAN 部分是什麼：真的 srsRAN 5G gNB 全堆疊（low-PHY、UL／DL high-PHY、上層 L2/L3），全在 CPU；⟦USRP B210 is used as RU, a commercial 5G smartphone as UE, and the 5G core network is implemented using Open5GS.⟧（Sec. IV-A）
- RAN 的負載怎麼產生：真 UE（一支商用手機）空中傳輸，資料率 10–50 Mbps 分級；產生流量的工具檔上未寫。⟦The system uses a 30 kHz subcarrier spacing (TTI = 0.5 ms) with a fixed 64-QAM MCS (index 27) over a single and dual 20 MHz channel.⟧；⟦To isolate baseband processing effects, high-capacity fronthaul and backhaul links are used, and the UE is placed close to the antennas to reduce the influence of radio-channel impairments.⟧（Sec. IV-A）。1 個 cell；天線數檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：逐執行緒量 CPU 使用率。
  - ⟦physical layer threads collectively consume approximately 82% of total CPU resources, while upper layer processing accounts for only 18%.⟧（Sec. IV-B，Fig. 2：Low PHY 48.6%、另三組 20.8／17.8／12.8%，隨 10–50 Mbps 資料率大致不變）
  - ⟦The RAN spawns 18 total threads 11 data plane and 7 auxiliary control threads⟧（Sec. IV-C，Default 組態）
  - Odroid、50 Mbps：⟦manifested in total CPU utilization decreasing from 383% (Uniform) to 301% (ALARM).⟧（Sec. IV-C，Fig. 6；Default 為 425%，以 100%＝一核計）
  - PRB 與負載：10–30 Mbps 對應 PRB 14.6–29.1；⟦At 40 Mbps without adaptation, the system crosses into capacity shortage. PRB allocation rises to 37.2⟧（Sec. IV-D，最小組態每層 1 執行緒、頻率 1.1 GHz）；50 Mbps 對應 PRB 43.4。
  - ⟦per-TTI computational load is high and primarily driven by the number of allocated PRBs [17].⟧（Sec. III-C）
  - ⟦However, this metric fails for PHY layers: moderate CPU utilization (60%) can still cause TTI violations if workload parallelization is insufficient.⟧（Sec. III-C）
- AI 部分是什麼：無。
- 共用機制：無與其他工作負載共用；是 gNB 內部各層執行緒的 CPU affinity／執行緒數／頻率調整。
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦Per-layer frequency scaling was not applied due to hardware limitations, and the default DVFS governor remained active.⟧（Sec. IV-C）
  - ⟦While these magnitudes are hardware-specific and depend on the underlying mechanisms (e.g., frequency scaling, sleep states)⟧（Sec. V）
  - 另見上列「The system uses a 30 kHz subcarrier spacing…」「To isolate baseband processing effects…」。
- 公開 trace／資料集：檔上未寫。
- 類別：G（真 RAN 軟體＋真射頻＋真 UE，但沒有任何共置工作負載；屬「vRAN 運算需求特性」量測）。
- 能證明什麼／不能證明什麼：能引「srsRAN 單 cell 20 MHz、MCS 27、單支手機 10–50 Mbps 時，PHY 執行緒約佔 gNB CPU 的 82%、各層佔比隨流量大致固定」「總 CPU 約 3–4.25 核（Odroid i3）」作為 CPU 側 RAN 佔用形狀的依據；也能引「PHY 的 CPU 使用率不是飽和指標」。不能證明 GPU 佔用、不能證明共置干擾；平台是單板電腦，數值不可直接搬到伺服器。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–793 行全讀）

---

<!--src:s2_2603.14661.txt-->
### AtlasRAN（arXiv 2603.14661）

- 題名／作者（照檔）：AtlasRAN: Timing-Aware Evaluation of Open-source 5G Platforms for Integrated Wireless Testbeds／Ryan Barker, Tolunay Seyfi, Alireza Ebrahimi Dorcheh, Julia Boone, Fatemeh Afghah（Clemson University）, Joseph Boccuzzi（NVIDIA）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2603.14661v5 [cs.NI] 11 Sep 2026」，無刊登註記。
- 硬體：⟦Both configurations run an OAI 5G base station (gNB) with the standardized F1 interface between the CU and DU on one NVIDIA DGX Spark.⟧（Sec. IV）。單機；GPU 型號細節、核數、RAM、編排檔上未寫（只說 user 以容器跑）。
- RAN 部分是什麼：真的 OAI gNB（CU＋DU，F1 分離）＋5GC＋UE 容器，全在同一台；射頻以 RFSim 取代。對照組 LDPC 在 4 個 CPU worker；實驗組（Sionna-RK）只把 PUSCH LDPC 解碼放到 GPU：⟦Sionna-RK replaces that decode region with a CUDA min-sum decoder and packed hard decisions on one CUDA stream.⟧（Sec. IV）
- RAN 的負載怎麼產生：軟體 UE＋iperf3 飽和上行 TCP，無射頻。⟦RFSim replaces the physical radio and open-fronthaul endpoint with a software channel and sample-socket path. The CU and DU are pinned to disjoint CPU sets; remaining cores support user containers, traffic generation, monitoring, and post-processing.⟧；⟦we run a 60 s saturated uplink Transmission Control Protocol workload using one iperf3 flow per user⟧（Sec. IV）。UE 數 N ∈ {1, 3, 6, 12}；1 個 cell，⟦(106 resource blocks, 30 kHz spacing, 14 symbols/slot, and 16-state quadrature amplitude modulation)⟧（Sec. V）。
- RAN 佔多少資源、怎麼量或怎麼設定：Table II，0.5 s 取樣、60 s，CPU 以「100%＝一個邏輯核」計。
  - 閒置（N=0）：DU CPU 平均 210.16%（OAI）／212.87%（Sionna-RK）、CU 約 1.7–1.9%、GPU 使用率 1.29%／11.48 W。
  - ⟦From one to six users, OAI DU CPU falls from 324.79% to 205.54%, Sionna-RK DU CPU from 349.31% to 231.60%, and Sionna-RK GPU utilization from 44.85% to 19.34%.⟧（Sec. V）
  - ⟦OAI requires 1.02–1.09 ms of estimated cumulative CPU work per transport block, while Sionna-RK requires 0.32–0.37 ms.⟧（Sec. V）
  - 注意：這些數字是在 RFSim 時間膨脹下量到的（RTF 由 1 UE 的 1.84／1.70 掉到 6 UE 的 0.55），GPU 使用率下降是因為解碼器「吃不飽」，不是負載變輕。
- AI 部分是什麼：無 AI 工作負載。GPU 上只有 LDPC 解碼（非 AI）。文中只在論述層次談 AI-RAN。
- 共用機制：CU／DU CPU pinning 到不相交核心集，其餘核心給 UE 容器與量測；GPU 只有 RAN 一個使用者。
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦The case study is intentionally narrow: one CPU–GPU host, one OAI RFSim-derived family, one uplink TCP workload, one CU–DU split, and one accelerator variant.⟧（Sec. VI）
  - ⟦It establishes neither a universal user limit nor a global ranking of OAI, RFSim, Sionna-RK, or GPU acceleration.⟧（Sec. VI）
  - ⟦There is no defensible scalar that turns a dilated host-OS trace into native fronthaul capacity.⟧（Sec. VI）
  - ⟦Emulated goodput is not over-the-air, O-RU, or deployment capacity.⟧（Table I，Host-OS payload emulation 列）
  - ⟦LDPC-only speedup does not prove multi-user RAN capacity.⟧（Table I，Accelerator-backed RAN runtime 列）
  - ⟦Otherwise, training and validation traces can encode host scheduling, socket backpressure, or telemetry stalls rather than the intended radio dynamics.⟧（Sec. VI）
  - ⟦The former captures what a co-located application or operator receives per real second⟧（Sec. VI，講 wall-clock goodput）
- 公開 trace／資料集：自述釋出程式、腳本、原始量測（腳註 1：https://github.com/rcbarke/atlasran）。
- 類別：A 的 RAN 半邊（真 OAI 堆疊＋GPU 上的 LDPC，同機，軟體射頻），但沒有 AI 工作負載共用 GPU；嚴格說 G。
- 能證明什麼／不能證明什麼：能證明「無射頻、單機、OAI＋RFSim＋GPU LDPC」這種環境可以量到 RAN 的 CPU／GPU 佔用序列，且給了具體數字（DGX Spark、1 cell、106 PRB、16QAM、1–6 UE）；更重要的是它明確警告：RFSim 下的佔用與吞吐受主機時序膨脹支配，必須同時回報 RTF，不能當成真實部署的容量或佔用。若我們以 RFSim 類環境產生 RAN 佔用，這篇是「該揭露什麼」的依據，也是「不能宣稱什麼」的依據。不能證明 AI 與 RAN 共用 GPU 的干擾。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–734 行全讀；Table II 以閱讀順序檔讀，欄位對應依表頭順序判讀）

---

<!--src:s2_2601.19162.txt-->
### SMEC（arXiv 2601.19162）

- 題名／作者（照檔）：Enabling SLO-Aware 5G Multi-Access Edge Computing with SMEC／Xiao Zhang, Daehyeok Kim（The University of Texas at Austin）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2601.19162v2 [cs.NI] 21 Mar 2026」，首頁無刊登註記。致謝有一句 ⟦We would like to thank the anonymous NSDI reviewers and our shepherd, Timothy Wood, for their insightful comments and constructive feedback.⟧——只能說「致謝提到 NSDI 審稿人與 shepherd」，檔上沒有印年份屆次或「appeared in」字樣。
- 硬體：RAN 與邊緣運算分兩台。⟦Our 5G MEC testbed consists of a UE emulator (Amari UE Simbox [3]), two x86 servers, and a USRP X310 [5] radio unit. Server-1 acts as the RAN, running srsRAN [12] and Open5GS [10] with Intel Xeon Silver 4310 CPU, 128 GB memory, and Ubuntu 22.04.⟧；邊緣機 ⟦serves as the edge server with NVIDIA L4 GPU [7], Intel Xeon Gold 6430 CPU (32 cores), 256 GB memory, and Ubuntu 24.04, reflecting commercial MEC offerings [22].⟧；⟦To emulate CPU contention, we disable hyper-threading and use 24 cores.⟧（皆 Sec. 7.1）。無容器編排描述。
- RAN 部分是什麼：真的 srsRAN 5G＋Open5GS，在 Server-1 的 CPU；只改 MAC 排程器。RAN 不用 GPU，也不與邊緣應用同機。⟦We configure the RAN in TDD mode with 80 MHz bandwidth and 2×2 MIMO on band 78, representing typical 5G deployments.⟧（Sec. 7.1）
- RAN 的負載怎麼產生：UE 模擬器（Amari UE Simbox）經 USRP X310 真射頻，跑真應用流量。⟦We use 12 concurrent UEs: 2 for smart stadium, 2 for augmented reality, 2 for video conferencing, and 6 for file transfer.⟧（Sec. 7.1 Static）；背景流量 ⟦File transfer (FT) (No SLO): Client devices transfer files with dummy content to a remote server (not the edge server) to simulate best-effort traffic.⟧；動機實驗 ⟦As a background workload, we also deployed five file transfer UEs.⟧（Sec. 2.3.1）。1 個 cell。
- RAN 佔多少資源、怎麼量或怎麼設定：檔上未寫（未量 RAN 的 CPU 佔用；「RAN resources」在本文指 PRB 頻譜資源，見腳註 2）。
- AI 部分是什麼：邊緣機上的推論應用（非 RAN 用模型）：AR＝YOLOv8 medium／large 物件偵測（GPU）、VC＝Real-ESRGAN 超解析（GPU）、SS＝FFmpeg H.264 轉碼（CPU）。無訓練。
- **干擾者／鄰居工作負載用什麼代表**：
  - 商用 MEC 量測（動機段）用壓力器：⟦To quantify the impact of compute resource contention, we emulate competing offloaded tasks by running a CPU stressor (stress-ng [27]) with varying CPU usage levels.⟧（Sec. 2.3.2，Fig. 4 分 0–40% 幾級）
  - GPU 側自寫壓力器：⟦We implement a GPU stressor using CUDA to emulate different contention levels.⟧（附錄 A.2）
  - 自家測試床的正式評估則用真應用互相競爭（SS／AR／VC 同機，加 FT 佔頻譜），不用壓力器。
- 共用機制：邊緣機 CPU 用 sched_setaffinity 動態分核；GPU 用 MPS＋CUDA stream priority。⟦NVIDIA’s Multi-Process Service (MPS) [6] enables multiple applications to share the GPU while maintaining a unified priority hierarchy across their CUDA streams.⟧；⟦These devices lack hardware-level partitioning capabilities like Multi-Instance GPU (MIG) [8]. Even when hardware partitioning is available, it only supports static allocation at application launch and cannot be dynamically adjusted during runtime.⟧（Sec. 5.3）
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦which works well for applications with stable processing pipelines like those in our evaluation.⟧（Sec. 8 Limitations）
  - 另見上列 stress-ng、GPU stressor、「To emulate CPU contention…」三句。
- 公開 trace／資料集：影片來源 AdaPool 資料集 [51]、MOT [36]、ICME-VSR [43]；程式開源 https://github.com/smec-project。
- 類別：G（RAN 的運算佔用沒有進入共用環境；RAN 與邊緣 AI 分兩台）。唯一相關點是「鄰居負載以 stress-ng／自寫 CUDA 壓力器代表」的先例（D 類做法，但代表的是「其他邊緣任務」而非 RAN）。
- 能證明什麼／不能證明什麼：能證明「以 stress-ng 分級 CPU 使用率、以自寫 CUDA 壓力器分級 GPU 負載來代表共置的競爭任務」被用於此類系統論文的動機量測；能引「L4／T4 無 MIG、MIG 只能啟動時靜態切」「MPS 下 CUDA stream priority 可跨行程比較」。不能證明 RAN 佔用可用壓力器代表（本文壓力器代表的是其他卸載任務）；不能證明 RAN 與 AI 共用同一台或同一張卡。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–2419 行全讀，含附錄 A、B）

---

<!--src:s2_2601.12106.txt-->
### Noisy Neighbor in B5G data plane（arXiv 2601.12106）

- 題名／作者（照檔）：Noisy Neighbor Influence in the Data Plane of Beyond 5G Networks／Rodrigo Moreira, Larissa Ferreira Rodrigues Moreira（UFV）, Tereza C. Carvalho（USP）, Flávio de Oliveira Silva（UMinho）
- 年份與發表狀態：檔上只見 arXiv 戳記「arXiv:2601.12106v1 [cs.NI] 17 Jan 2026」，無刊登註記。
- 一句內容：在 Kubernetes 上的 free5GC UPF 核心網使用者面，用 bpftrace 量每封包 GTP-U 解封裝延遲，看其他 PDU session 的流量（鄰居）對 sensor UE 的影響。
- 硬體與設定：⟦We ran experiments on the FABRIC testbed [17] using a virtual machine with 32vCPUs and 32GB RAM. The stack was Ubuntu + Kubernetes v1.28.15, with Free5GC emulating the 5G core.⟧；⟦To avoid bias, the containerized UPF was pinned to a single CPU core.⟧（Sec. IV）。無 GPU。
- RAN 部分：沒有 RAN 軟體。gNB 端由流量工具直接發 GTP-U 封包代替：⟦Traffic was generated by a 5G traffic tool emitting GTP-U packets with valid TEIDs and QFIs across distinct patterns: Constant Bit Rate (CBR) and Packet Capture (PCAP) replays of multimedia applications (Table II).⟧（Sec. IV）
- **干擾者／鄰居用什麼代表**：不是壓力器，是同一個 UPF 上其他 PDU session 的流量——CBR、九種應用的 PCAP 重播（Facebook、Instagram、LinkedIn、PS Now、Spotify、TikTok、Twitter、Wikipedia、YouTube；Table II，全 UDP）、以及「Anomaly」類。⟦additional active PDU sessions on the same UPF to stress its CPU and I/O, while monitoring by a PDU sensor.⟧（Sec. IV）；自述範圍 ⟦Future patterns such as Ultra-Reliable and Low Latency Communications (URLLC) and massive Internet of Things (IoT) are out of this scope.⟧
- 相關工作段對他人做法的轉述（二手，僅供找原文線索，不可當原文引）：⟦Across eight contention scenarios on Kubernetes and Argo with stress-ng and nsjail⟧（講 Volpert et al. [11]）；⟦creating a cpulimit based simulator that throttles the LoadCore agent⟧（講 Muro et al. [7]）；⟦applying stochastic CPU, memory, and network stress with Chaos Mesh while issuing continuous registrations⟧（講 Da Silva et al. [16]）；⟦On a Dockerized srsRAN testbed they quantify overhead sources including hyper threading, namespaces, seccomp, context switches, and cache contention⟧（講 Lozano et al. [8]，即 AIRIC，IEEE JSAC 2024，兩到五個虛擬基地台）。
- AI 部分：無。
- 為何不相關：對象是核心網 UPF 的封包處理，不是 RAN 的運算佔用；無 AI、無 GPU。屬 G。僅「鄰居負載以 PCAP 重播／CBR 代表」與相關工作表可當索引。
- 讀時注意到的疑點（照檔陳述，不推測）：Table III／IV 的延遲中位數寫 12–16 ns 等級，但 Fig. 3 的座標軸刻度是 5000–40000 ns；Sec. V-D 說 Constant-Rate、Multimedia 比 Baseline 延遲更低、Anomaly 無顯著差異，與摘要「even prioritized slices are susceptible to degradation」的語氣不完全對應。引用其結論需小心。
- 公開資料：程式碼 https://github.com/romoreira/5GNF_NoisyNeighbor（腳註 1；檔上網址斷行，底線位置依檔上「5GNF NoisyNeighbor」推回，未驗證）。PCAP 來源檔上未寫。
- 核對：✓全（1–1019 行全讀）

---

<!--src:s2_sensors_cloudran.txt-->
### Sensors Cloud-RAN in the Linux Kernel（Sensors, doi 10.3390/s24072365；Europe PMC 全文 PMC11014084）

- 題名／作者（照檔）：Assessing the Cloud-RAN in the Linux Kernel: Sharing Computing and Network Resources／Andres F Ocampo, Mah-Rukh Fida, Ahmed Elmokashfi, Haakon Bryhni（SimulaMet／OsloMet／Univ. of Gloucestershire／AWS）
- 年份與發表狀態：期刊已刊登。檔首印「Sensors (Basel, Switzerland)…Multidisciplinary Digital Publishing Institute (MDPI)…10.3390/s24072365」，並有 ⟦Received 2024 Feb 6; Revised 2024 Apr 2; Accepted 2024 Apr 6; Collection date 2024 Apr.⟧。卷期頁碼在檔上黏成一串數字，不另拆解。
- 硬體：單機 vBBU：⟦Equipped with eight Intel  i7-8750H physical processors at 2.20 GHz, and 32 GiB of memory.⟧（Table A1；Ubuntu 18.04 low-latency kernel 5.3.28）。Cloud-RAN 情境：DU＝Intel NUC7i7BNB（4 個 i7-7567U、32 GiB），CU＝同上八核機；LXC 容器；SR-IOV NIC。無 GPU。
- RAN 部分是什麼：真 RAN 軟體，LTE（非 5G）。⟦Monolithic eNodeB-LTE implementation from OpenAirInterface (OAI) Version 2.0.0.⟧；Cloud-RAN 情境為兩個 OAI eNB（split 7.1 與 split 2）。核心網為 OAI vEPC（另一台）。全在 CPU。
- RAN 的負載怎麼產生：真 UE（OnePlus-5 手機）＋USRP B210、SISO；⟦25 Physical Resource Blocks (PRB), which provides 5 MHz bandwidth.⟧（Table A1）。流量：⟦Utilizing the synthetic benchmark tool Iperf3 [68], a TCP flow with a target data rate of 10 Mbps was transmitted from an Iperf3 server situated outside the mobile network to an Iperf3 client at the UE.⟧（Sec. 4.1.1）。每情境 6 次 × 10 分鐘。1 個 cell（Cloud-RAN 情境 2 個 vBBU 各 1 UE）。
- RAN 佔多少資源、怎麼量或怎麼設定：沒有量 vBBU 的 CPU 使用率；以 CPU affinity 設定。單機情境把 vBBU 綁在 C4–C7 四核（WA），或逐執行緒綁（TA：ru-thread→C4、lte-softmodem→C5、兩個 fep→C6、非即時執行緒→C7）。Cloud-RAN 情境：⟦Evidence suggests that running vBBU1 on a minimum of four CPUs guarantees stable performance [50].⟧、⟦Consequently, in this deployment, two CPUs are assigned to vBBU2.⟧、⟦Thus, no more than a single CPU is assigned to LXC hosting A.⟧（Sec. 5.2）。背景引述：⟦According to a recent study [50], CPU utilization by a vBBU during peak times does not go beyond 60%, suggesting the possibility of resource sharing.⟧（Sec. 2.3；[50]＝Concordia，為二手轉述）。量測指標是 DL NACK 數與各執行緒排程延遲（BCC 追蹤）、端到端吞吐。
- **干擾者／鄰居工作負載用什麼代表**（三種，全是合成的）：
  - 使用者空間鄰居＝stress-ng：⟦we used the synthetic benchmark tool stress ng [69] to generate workloads on various subsystems of the host machine. For example, we executed stress-ng instances on each CPU to perform I/O operations, stress the virtual memory, and write/read on disk (stress-ng -d 1 –hdd-bytes 200M -m 1 –vm-bytes 1G –iomix 1 –iomix-bytes 100M –mq 0.)⟧（Sec. 4.1.1）
  - 核心執行緒鄰居＝高封包率背景流量引發 Hard-IRQ：⟦The BT is generated by the Anritsu MT1000A Network Master Pro Tester [70] (referred to as the Anritsu device throughout the paper). Configured as a UDP flow with a frame size of 100 bytes and transmitted at 1000 Mbps (i.e., the maximum rate supported by the host’s NIC), BT uses a different NIC port than the one used by the vBBU in the Backhaul network.⟧；⟦The Netcat network utility [71] serves as the receiver user-space application for BT packets.⟧（Sec. 4.1.1）
  - Cloud-RAN 情境的第三個容器 A：⟦Designed as a non-RT user-space application sharing computing and network resources with vBBUs at the CU, A consists of the network utility Netcat, which consumes packets from the traffic flow.⟧（Sec. 5.1）
- AI 部分是什麼：無。
- 共用機制：CPU affinity（WA／TA／NIC Hard-IRQ affinity）、CPU isolation（cpuset shielding、isolcpus）、LXC 容器不相交 CPU 集、SR-IOV VF。
- 主要結果（連條件）：⟦Notably, the User scenario, where the vBBU operates alongside collocated user-space workloads, exhibits a 3% increase in DL NACK compared to the Idle scenario.⟧（Sec. 4.2.1，5 MHz、10 Mbps TCP）；User 情境下即時執行緒至少 35% 的排程延遲事件由 0–1 µs 移到 2–3 µs（Table 2）；Cloud-RAN 情境 IA-WA 使 vBBU1 的 UE 吞吐中位數 5.7→6.7 Mbps、IQR 4.2→2.5（Sec. 5.3）。
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦These results serve as a snapshot of performance under certain hardware specifications, network conditions, and software settings, providing a focused examination that is inherently limited in scope.⟧（Sec. 6）
  - ⟦We recognize the limitations arising from the scope of experimentation at our disposal⟧（Sec. 6）
  - ⟦The vBBU is hosted on a MEC server with eight CPUs, managed by the Linux RT-Kernel.⟧（Sec. 3.1）
- 公開 trace／資料集：無；「Data are contained within the article.」
- 類別：反向的 D——真 RAN 軟體為受測者，鄰居用 stress-ng／流量產生器合成；加 F（CPU pinning／isolation 靜態切分）。無 AI、無 GPU。
- 能證明什麼／不能證明什麼：能證明「共置干擾實驗裡，鄰居工作負載用 stress-ng（並給了完整命令列）與高封包率 UDP 背景流量代表」是期刊論文接受的做法；能引 CPU affinity／isolation 對 vBBU 排程延遲的量化影響。注意方向：這裡壓力器代表的是「鄰居」，RAN 是真的；若我們要反過來用壓力器代表 RAN，本文不能直接當依據。另為 LTE 5 MHz、八核筆電級 CPU、單 UE 10 Mbps，規模小；無 GPU。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（1–947 行全讀，含 Table A1 與參考文獻）

---

<!--src:s2_2201.00673.txt-->
### vRAN 運算與記憶體需求特性（arXiv 2201.00673；另一版 s2_eurecom6780.txt）

- 題名／作者（照檔）：Characterizing the Computational and Memory Requirements of Virtual RANs／Somreeta Pramanik, Carla Fabiana Chiasserini（Politecnico di Torino）, Adlen Ksentini（EURECOM）
- 年份與發表狀態：arXiv 版檔上只見「arXiv:2201.00673v1 [cs.NI] 3 Jan 2022」，無刊登註記。EURECOM 版無 arXiv 戳記，頁尾印 <!--src:s2_eurecom6780.txt-->⟦Authorized licensed use limited to: EURECOM. Downloaded on May 05,2022 at 08:44:34 UTC from IEEE Xplore. Restrictions apply.⟧——只能說「該版取自 IEEE Xplore」，檔上沒有印會議／期刊名稱與年份。
- 兩版是否相同：**不相同**（同題同作者、同實驗同數字，但 EURECOM 版是修訂版）。以空白正規化後逐句比對，約 361／377 句中 326 句相同；EURECOM 版多出：(1) 緒論一段關於 CPU 使用率指標侷限的說明；(2) Sec. III 一句 ⟦The CPU governor of the edge host and the UEs are set to performance mode to allow for maximum computing power and throughput.⟧；(3) 結論改名「Conclusions and Discussion」並新增一段硬體相依性討論（見下方限制原句）；(4) 致謝腳註（POLITO/EURECOM joint Ph.D. program）。arXiv 版多的只有 arXiv 戳記。圖表數字、迴歸式兩版一致。EURECOM 版我只讀了差異段落與首尾，未逐行重讀全文。<!--src:s2_2201.00673.txt-->
- 硬體：⟦The edge host is equipped with an Intel i7-7700HQ 4-cores CPU and 8 GB of DDR4 RAM, while the UEs feature an Intel i7-8550U 4-cores CPU and 16 GB of DDR4 RAM.⟧（Sec. III-A；Ubuntu 18.04）。無 GPU、無容器編排。
- RAN 部分是什麼：真 RAN 軟體，LTE（非 5G NR）：srsRAN 的 srsENB＋srsEPC 同在 edge host，全 CPU；USRP B210 射頻。
- RAN 的負載怎麼產生：真空中傳輸，UE 為 srsUE＋USRP B210（最多 4 個），加 30 dB 衰減器、SINR ≥ 25 dB。⟦The eNB is configured in band 7 (FDD) and the transmission bandwidth has been set to 10 MHz, corresponding to 50 RBs.⟧；⟦We focus on downlink data transfer and used iperf for data packet generation.⟧（Sec. III-B）。UDP 下行 9／15／21／30 Mbps 分別對應佔用 12／24／36／50 RB。1 個 cell。
- RAN 佔多少資源、怎麼量或怎麼設定（全部是 i7-7700HQ、LTE 10 MHz、下行 UDP、以 top 每秒取樣 200 秒、10 次平均；100%＝一個 CPU）：
  - 量法：⟦Specifically, the percentage of consumed CPU is collected by sampling the top reports every second, over a period of 200 seconds.⟧（Sec. IV-A）
  - 單 UE、50 RB：⟦as an example, for MCS= 27, a single user consumes around 51% of a single CPU of the edge node.⟧；隨 MCS 線性 ⟦i.e., CPU[%] = 0.429 × MCS + 39.58.⟧
  - 單 UE、MCS 27、隨佔用 RB 線性：⟦i.e., CPU[%] = 0.2892 × No RB + 37.02.⟧
  - 隨 UE 數（36 RB、MCS 27、總流量固定 21 Mbps）：⟦CP U [%] = 4.099 × n + 44.935⟧；⟦As an example, for MCS= 27, the average CPU consumption with four UEs is 62% of a single CPU, i.e., about 30% more than with one UE.⟧；⟦Specifically, every additional UE is expected to entail about 4.1% of increase in CPU usage at the eNB; it follows that 15 users will easily consume up to 100% of a CPU.⟧（後半句是作者外推，實測只到 4 UE）
  - 雙變數：⟦CP U [%] = 3.9 × n + 0.369 × m + 35.658⟧（n＝UE 數、m＝MCS，36 RB）
  - 記憶體（50 RB、MCS 27、30 Mbps）：⟦Memory[%] = 0.42 × n + 4.55,⟧；⟦Furthermore, we observe that 3.24 GB of memory are consumed with four connected UEs, which is over 20% more than when only one UE is connected.⟧（edge host 共 8 GB）
- AI 部分是什麼：無（只有線性迴歸擬合）。
- 共用機制：無；eNB 與 EPC 同機但未做共置干擾實驗，無鄰居工作負載。
- 作者描述實驗設定與其限制的逐字原句：
  - ⟦It is worth underlining that the result has been obtained under a constant value of traffic load and number of occupied resource blocks.⟧（Sec. V）
  - <!--src:s2_eurecom6780.txt-->⟦These technological advances can thus change the behavior of CPU utilization reporting mechanisms.⟧（EURECOM 版 Sec. I）
  - ⟦System (hardware) parameters, e.g., clock speed and number of cores, are not always directly related to performance, as more factors may affect a CPU performance.⟧（EURECOM 版 Sec. V）
  - ⟦If more than 4 cores are available, increasing the number of physical threads above 3 does not add any benefit, because the maximum tolerable latency is 3 ms (3 pipeline stages).⟧（EURECOM 版 Sec. V）
  - ⟦Though the analysis considered the impact of traffic volume, the evaluation could be extended to considering fluctuating radio conditions.⟧（EURECOM 版 Sec. V）<!--src:s2_2201.00673.txt-->
- 公開 trace／資料集：檔上未寫。
- 類別：G（純特性量測，無共用）。但它是「以參數式（UE 數、MCS、RB）代表 RAN CPU 需求」的直接依據，可支撐 E 類做法的係數來源。
- 能證明什麼／不能證明什麼：能引「RAN 的 CPU 佔用對 MCS、佔用 RB 數、連線 UE 數皆近似線性，且有不小的固定底載（截距約 36–45%）」與具體迴歸式；能引記憶體隨 UE 數線性。不能直接搬數字：是 LTE、srsRAN 舊版、4 核筆電 CPU、10 MHz、最多 4 UE、只測下行；作者自己在 EURECOM 版說硬體參數與效能不直接成比例。無 GPU、無共置、無 AI。
- 與本機舊筆記不符之處：未對照。
- 核對：arXiv 版 ✓全（1–919 行全讀）；EURECOM 版 ◐部（程式逐句比對＋讀差異段落 30–127、202–278、809–910 行附近，其餘視為與 arXiv 版相同未重讀）

---

<!--src:s2_harvest.txt-->
### HarvestContainers（Harvesting Spare CPU Resources in Container Systems）

- 題名／作者（照檔）：Harvesting Spare CPU Resources in Container Systems／Adam Hall, Anirudh Sarma, Umakishore Ramachandran（Georgia Institute of Technology）, Esha Choukse（Microsoft Azure Research）, Sameh Elnikety（Microsoft Research）
- 年份與發表狀態：檔上無 arXiv 戳記、無刊登處與年份註記。致謝有 ⟦We thank our anonymous reviewers, our shepherd Dr. Raja Sambasivan⟧（表示經過有 shepherd 的審稿），但會議名稱檔上未印；參考文獻最晚為 2025。
- 一句內容：在 Kubernetes 上用核心模組把延遲敏感容器（Primary）暫時閒置的 CPU 核借給延遲容忍容器（Secondary），並避開中斷干擾；宣稱可收割 75% 閒置核而 P99 在單獨執行的 4% 內。
- 硬體：⟦All experiments are run on servers from Cloudlab [16] configured with dual 16-core Intel Xeon Gold 6142 CPUs and 384 GB of RAM.⟧（Sec. 5.2；10 GbE、Kubernetes；關 c-state／p-state／turbo／SMT）。無 GPU。
- RAN 部分：**沒有 RAN**。Primary 是 Memcached／MySQL／Xapian，各配 8 核；負載為 mutilate（Facebook 分佈）、YCSB、TailBench。全文只在參考文獻 [17] 引 Concordia，正文歸在「需要應用層指標」的做法之一。
- **干擾者／鄰居工作負載用什麼代表**（對我們最有用的部分）：
  - 合成壓力器當最壞情況：⟦CPUBully allows us to create predictable synthetic workloads that demonstrate a worst-case scenario for managing resource sharing between Primary and Secondary. The other Secondary applications are used to gauge the performance of HarvestContainers under realistic conditions.⟧（Sec. 5.1）；⟦This setup represents harvesting in the most difficult scenario where a Secondary always uses 100% of any core it is given.⟧（Sec. 5.3）
  - 設定：⟦For Secondary workloads, we configure CPUBully to perform enough work to fully utilize all available cores for the entire duration of each benchmark; dedup to repeatedly compress a 20 GB data file with enough threads to occupy all available cores; and x264 to continually encode a 1.5 GB video file with enough threads to occupy all available cores.⟧（Sec. 5.2）
  - 帶網路中斷的壓力器：⟦alongside NetworkBully: a version of CPUBully that both consumes CPU and generates network traffic to create IRQ activity.⟧（Sec. 5.5）
  - 真應用當「實際情況」：⟦To simulate the bursty and unpredictable behavior of real world applications, we select x264 and Dedup as our Secondary workloads.⟧（Sec. 5.6）
- AI 部分：無（僅緒論把 ML 訓練舉為延遲容忍工作的例子）。
- 共用機制：CPU 核層級的動態 affinity（Two-Phase Affinity，30 µs 完成）、保留 buffer 核、IRQ affinity；對照 cgroups shares／quota 與模擬的 SmartHarvest。
- 自述限制：⟦Modifying the OS/application also allows for better estimation and handling of contention for resources like memory and cache. We do not manage these resources directly⟧（Sec. 3.7）；⟦SmartHarvest is closed-source, so we cannot evaluate it directly. Instead, we simulate SmartHarvest by modifying HarvestContainers to use cpuset⟧（Sec. 5.8）
- 為何（大致）不相關：無 RAN、無 GPU、無 AI；屬一般雲端容器 CPU 共用。屬 G。可用之處只有方法論先例：「共置評估同時用合成 100% 佔用壓力器（最壞情況）＋真應用（實際情況）兩種鄰居」，以及「cgroups 以時間切分、毫秒級才生效，護不住微秒級尾延遲」的論點。不能當 RAN 佔用的依據。
- 核對：✓全（1–1425 行全讀）

---

<!--src:s2_nsf10580065.txt-->
### D-STACK（IEEE TCC 2024；NSF PAR 10580065）

- 題名／作者（照檔）：D-STACK: High Throughput DNN Inference by Effective Multiplexing and Spatio-Temporal Scheduling of GPUs／Aditya Dhakal, Sameer G. Kulkarni, K. K. Ramakrishnan
- 年份與發表狀態：期刊已刊登。頁首 ⟦IEEE TRANSACTIONS ON CLOUD COMPUTING, VOL. 12, NO. 4, OCTOBER-DECEMBER 2024⟧（頁 1344–1358）；⟦Received 30 December 2023; revised 12 September 2024; accepted 22 September 2024. Date of publication 7 October 2024; date of current version 6 December 2024.⟧；DOI 10.1109/TCC.2024.3476210。
- 一句內容：用 CUDA MPS 的 GPU%（SM 份額）把多個 DNN 推論模型放在同一張 GPU 上，先找每個模型的「Knee」GPU% 與最佳 batch，再做不可搶占的時空排程（EDF＋公平的機會式補位）。
- 硬體：⟦We used a Dell Server with Intel(R) Xeon(R) Gold 6148 CPU with 20 cores, 256 GB of system memory, and one NVIDIA V100 GPU, and an Intel X 710 10 GbE NIC as our testbed.⟧（Sec. III；V100 80 SM、16 GB）；另有 4 張 T4 的叢集實驗（Sec. VII-A）、P100／T4 剖析。平台 ⟦We use OpenNetVM [55] to host our framework that runs multiple DNN models for inference.⟧，以 MoonGen 經 10 GbE 送影像請求（約 1920 張／秒）。無 Kubernetes。
- RAN 部分：**沒有 RAN**。全文無 RAN／5G 工作負載。
- AI 部分：只有推論、無訓練；模型為 Alexnet、Mobilenet、ResNet-18／50、VGG-19、Inception、ResNeXt-50、BERT（一般視覺／NLP 模型，非 RAN 用模型）。「鄰居」就是其他 DNN 推論模型（真模型，非壓力器）。
- 共用機制與對我們有用的逐字句（MPS 的性質）：
  - ⟦We use CUDA_MPS_ACTIVE_ THREAD_PERCENTAGE environmental variable to provide GPU%. Once set, the GPU% cannot be changed for a process.⟧（Sec. III）
  - ⟦Due to the limitation of CUDA MPS [14], any GPU resource readjustment requires us to spin up a new CPU process with an updated GPU%.⟧（Sec. III-C）
  - ⟦MPS enforces SM-level isolation so that SMs are not shared between applications, as long as all partitions add up to 100% or less.⟧（Sec. IV-B；作者依 Table III 的五模型各 20% 實驗下此結論）
  - ⟦However, MIGs require the GPU to be reset or VMs to be restarted to change the resource allocation.⟧（Sec. II）
  - ⟦The T4 GPU supports CUDA MPS with a GPU%, but the P100 only supports the default MPS without being able to define a GPU%.⟧（Sec. III-B）
  - ⟦From Fig. 2, we see that the inference latency remains unchanged above 30-50% of GPU for most models (Knee point).⟧（Sec. III-B，V100、batch 16）
  - ⟦Unlike [7], we realistically consider that a model’s execution cannot be preempted from GPU.⟧（Sec. VI-A）
- 自述限制：⟦We do recognize that estimating the performance when we go across GPU generations may be a challenge.⟧（Sec. VII-B）
- 為何不相關（就「RAN 佔用如何放進環境」而言）：無 RAN 元件、無 RAN 佔用；屬 G。它只能當「MPS 百分比切分推論工作」這一側機制（F 類的 AI 半邊）的依據，例如若我們用固定 MPS 份額把一部分 SM 留給代表 RAN 的行程、其餘給推論，本文可引「分額總和 ≤100% 時 SM 不共用」「GPU% 設定後行程內不可改、調整要重啟行程」。不能證明 RAN 基頻工作在 MPS 下的行為，也沒有訓練與推論共存的量測。
- 核對：✓全（1–1585 行全讀；Table I–VI 的數值在閱讀順序檔中只有表題，未讀到表內數字）

---

<!--src:s2_nsf10174807.txt-->
### UT Dallas（一）：Cloud-native Edge NFV Workloads 架構特性（NSF PAR 10174807）

- 題名／作者（照檔）：Characterizing and Understanding the Architectural Implications of Cloudnative Edge NFV Workloads／Jianda Wang, Yang Hu（The University of Texas at Dallas）
- 年份與發表狀態：檔上頁首的會議名是字型編碼亂碼（`,(((&RQIHUHQFHRQ1HWZRUN)XQFWLRQ9LUWXDOL]DWLRQDQG6RIWZDUH'HILQHG1HWZRUNV 1)96'1`，逐字元位移後可讀成 IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)；此為我解碼，非檔上明文），年份在檔上不可讀。頁尾註記：⟦Authorized licensed use limited to: University of Florida. Downloaded on July 23,2020 at 20:05:47 UTC from IEEE Xplore.⟧。致謝提到匿名審稿人與 NSF grant CCF-1822985。
- 硬體：⟦We use Intel Core machines (Core i7-8700 @ 3.20GHz 16GB RAM) for eNB DU and RU, Intel Xeon machine (E5405 @ 2.00GHz 4G RAM) for EPC and Huawei Honor 8 as our UE.⟧；另一台「beefy」伺服器 Xeon W2195 @ 2.30GHz、128GB（Sec. 4.5）。無 GPU。容器：⟦All the applications are implemented in the Docker container environment.⟧（Docker 18.09.1，無 Kubernetes）。Ubuntu 16.04。
- RAN 部分是什麼：**真跑的完整 LTE 堆疊**（不是 5G NR；以 LTE eNB 的功能切分「mimic」5G DU）。⟦We choose the OpenAirInterface (OAI) as the RAN framework and conduct necessary function split to mimic a real 5G RAN system.⟧；eNB 分支 2018_w25、EPC develop 分支；⟦The testbed is implemented with a real RF front-end (Ettus B210 USRP). All the experiments were conducted with the same eNodeB configuration, namely FDD with 5 MHz bandwidth in band 7.⟧（25 RB，1 個 cell）。純 CPU（turbo 編解碼在 CPU）。
- RAN 的負載怎麼產生：真實商用手機（1 或 2 支 Huawei Honor 8）空中傳輸，UDP／TCP 流量掃頻寬（下行 2／6／10／14 Mbps、上行 1／3／5／7 Mbps）與 UDP 封包大小（1024／512／256／128 B，固定下行 10 Mb/s、上行 5 MB/s）。**流量產生工具名稱檔上未寫**。上限：⟦Under Resource Block=25, the maximum bandwidth for TCP is around 7m for uplink and 15m for downlink.⟧（UDP 約 8m／16m）。
- RAN 佔多少資源（連條件，5 MHz、1 cell、i7-8700）：
  - 飽和流量時 eNodeB 約佔所給核心的 45%（Sec. 4.6：「the saturated traffic of eNodeB only consumes 45% of the CPU」，見下方逐字句）；Fig. 3／4 的整體 CPU 使用率縱軸約 0–45%（圖中數值在文字檔不可逐點讀）。
  - ⟦Meanwhile, the memory usage always stays around 0.928GB regardless of the trend of the UE’s pps⟧
  - ⟦Besides, the uplink per Mbps CPU utilization is 2 times to the downlink per Mbps CPU utilization.⟧
  - 上行以 turbo 解碼為主（Sec. 4.2：「For the Uplink, Turbo decoding consumes most of the CPU.」）；CPU 使用率隨 UE 的 pps 上升。
  - eNB 用幾顆核心、綁核方式：檔上未寫（只寫「on the same cores」「the given core」；Fig. 7 圖例有 Thread 1／Thread 4）。
- AI 部分：**無**。引言只在應用舉例提到 AI。
- 共置的鄰居工作負載用什麼代表：**PARSEC 基準程式（vips 影像處理、x264 視訊編碼）代表 MEC 應用**——不是真 MEC 服務，也不是 stress-ng 類壓力器。⟦We select PARSEC to mimic our video processing based MEC applications.⟧；⟦We choose vips and x264 from the PARSEC benchmark.⟧（Table 6：vips 影像 18K*18K 像素；x264 25fps 640*360）。
- 共用機制：同一台機器、**同一組核心**上的 Docker 容器，靠 CFS 的 cpu-shares（預設 1024；另做 1024：256：128 的三容器實驗）。無綁核隔離、無 GPU。
- 結果與作者逐字原句：
  - ⟦The prolonged processing time is between 24% (when the bandwidth is 2M) to 100% (when the bandwidth is 14M).⟧（MEC 應用被 eNB 拖慢）
  - ⟦To our surprise, the performance of eNodeB does not degrade even though it is sharing the same core with the edge computing applications.⟧
  - ⟦All containers’ default cpushares value is 1024, since the saturated traffic of eNodeB only consumes 45% of the CPU, it does not achieve its maximum available 50% CPU ratio when co-running with the edge computing application container.⟧
  - cpu-share 設 128 也壓不住 eNB：⟦For saturated traffic, the CPU utilization of eNodeB goes up to 45%, which is the same value when we leverage the eNodeB alone in the given core.⟧
  - 自述限制（推測未驗證）：⟦However, since we only have one USRPb210 card at the time, this experiment has to remain in the future.⟧
  - 結論：⟦However, the performance of the eNodeB is not affected by our chosen edge computing applications.⟧
- 公開 trace／資料集：檔上未寫。
- 類別：**G（最接近「A 的 CPU 版」）**。理由：RAN 是真跑的 OAI LTE 堆疊加真手機，與另一類工作負載同機同核；但另一類不是 AI 而是 PARSEC 基準程式，且無 GPU。就「鄰居怎麼代表」而言屬「基準程式套件」這一型。
- 能證明：(1) 有已刊登的量測是「真 RAN 堆疊＋基準程式當 MEC 鄰居」同核共置；(2) 5 MHz LTE 單 cell 在 i7-8700 上飽和約 45% 一核、記憶體約 0.93 GB、上行每 Mbps 的 CPU 是下行 2 倍。不能證明：5G NR、較大頻寬／多 cell、GPU、AI 鄰居；eNB 「不受影響」只以 VTune 的模組級 CPU／IPC 比較呈現，**檔上未見 RAN 端的延遲、BLER 或吞吐量比較數字**，而且作者自己把原因歸為「推測」（speculate／further speculation）。
- 與本機舊筆記不符之處：本次未對照舊筆記（指示未提供此篇的舊筆記內容）。
- 核對：✓全（1–1653 行全讀；圖 3–8 的數值與 Table 1–5 因版面重疊在文字檔中錯亂，只引內文句）

---

<!--src:s2_oai_mec_nsf10174802.txt-->
### UT Dallas（二）：5G Edge NFV 系統的架構與成本意涵（ICCD 2019；NSF PAR 10174802）

- 題名／作者（照檔）：Architectural and Cost Implications of the 5G Edge NFV Systems／Jianda Wang, Yang Hu（The University of Texas at Dallas）
- 年份與發表狀態：會議已刊登。頁首 ⟦2019 IEEE 37th International Conference on Computer Design (ICCD)⟧；頁尾 ©2019 IEEE、DOI 10.1109/ICCD46524.2019.00086，頁 594 起。
- 與上一篇（NFV-SDN 那篇）的關係：同作者、同測試床，單機特性與 RAN＋MEC 共置兩節文字幾乎相同（45%、0.928GB、24%～100% 等數字一致）；本篇**多出** (a) TCP 的模組剖析圖、(b) 5.2 節 RAN 與 RAN 共置、(c) 第 6 節成本估算。以下只寫不同與新增處，其餘見上一節。
- 硬體：⟦We use two sets of Intel Core machines (Core i7-8700 @ 3.20GHz 16GB RAM, and W2195 @ 2.30GHz, 128GB RAM) for eNodeB DU and RU, Intel Xeon machine (E5405 @ 2.00GHz 4G RAM) for EPC and Huawei Honor 8 as our UE.⟧；USRP B210；Docker 18.09.1；無 GPU、無 Kubernetes。
- RAN 部分是什麼：真跑的 OAI LTE eNB（分支 2018_w25，FDD 5 MHz band 7，25 RB，1 cell，CPU only）＋OAI EPC，真手機空中傳輸。RAN＋RAN 實驗中的「第二個 RAN」不是真射頻：⟦Since we only have one USRP B210 board, we set OAI simulators as our co-runner with real USRP B210 board.⟧
- RAN 的負載怎麼產生：同上一篇（真手機 UDP／TCP 掃頻寬與封包大小，工具名檔上未寫）。共置用的模擬 RAN：⟦In order to saturate the CPU, we create 2DUs with 2RUs under simulation mode as our co-runner.⟧（流量在 RU 端由模擬產生）
- 共置的鄰居工作負載用什麼代表（兩種）：
  1. MEC 鄰居＝PARSEC 基準程式：⟦We select video benchmarks from PARSEC [4] to mimic our video processing based MEC applications.⟧（vips、x264，容器）
  2. RAN 鄰居＝OAI 模擬模式的 2 DU＋2 RU（**用 RAN 軟體的模擬模式當佔用者／干擾者**，目的寫明是「saturate the CPU」）。
- 共用機制：Docker 容器同核共用（cpu-shares）＋綁核三種安排：⟦We bind RAN (eNodeB DU) with a real board in core 1 of the server.⟧；模擬器分別綁 (1) core 1（完全同核）、(2) core 0 與 1（部分共用）、(3) core 0 與 2（完全分開）。
- 結果（作者逐字原句；皆為質性描述，**檔上未給延遲或丟包數字**）：
  - 同核：⟦When the simulators come in, the real board RAN is completely stuck by the simulators.⟧
  - 部分共用：⟦However, the RAN and OAI simulator will be stuck when any of CPU cores is exhausted.⟧
  - 結論：⟦For real-time applications, it is essential to set up applications in separate cores.⟧；⟦The non-real-time applications do not compete resources with real-time applications.⟧
  - RAN＋MEC：MEC 處理時間延長 24%（2M）～100%（14M），eNB 的模組級 CPU／IPC 與單跑幾乎相同（同上一篇）。
- RAN 佔多少資源（連條件）：5 MHz、1 cell、i7-8700；飽和流量約 45% 一核、記憶體約 0.928GB、上行每 Mbps CPU 為下行兩倍（同上一篇）。成本節把它線性外推：⟦consumption for downlink is around 1.5% per Mbps.⟧；⟦to support 300Mbps bandwidth, the total CPU utilization will be 450%, which means that a 6 cores server is recommended.⟧——這是由 5 MHz（下行上限約 16 Mbps）量到的斜率直接外推到 300 Mbps，**不是量測**。含 MEC 的估算再加假設：⟦We assume that at most 50% of each core can be utilized by RAN workload.⟧（MEC 利用率取自 Google 雲端資料 30%～50%，加 20% 餘裕，得 12 核）。
- AI 部分：無（引言只列 AI 為 5G 應用例）。
- 公開 trace／資料集：檔上未寫。
- 類別：**G（RAN＋MEC 部分同上一篇，最接近「A 的 CPU 版」）；RAN＋RAN 部分帶 D 的味道**（用模擬模式的 RAN 行程把 CPU 佔滿當鄰居，但被代表的對象是「另一個 RAN」而不是把 RAN 換成壓力器）；成本節屬 E（用係數 1.5%/Mbps 做數值外推）。
- 能證明：(1) 有已刊登會議論文用「RAN 軟體的模擬模式」當 CPU 佔用者與真射頻 RAN 同核，並報告即時 RAN 在核心被耗盡時卡死；(2) 有先例把小頻寬量到的 CPU 斜率線性外推成容量規劃數字。不能證明：外推到 300 Mbps 的正確性（作者未驗證）；任何 GPU／AI 共置；RAN「不受 MEC 影響」缺 RAN 端服務品質數字，原因僅為作者推測（「Our speculation」「Our further speculation」）。
- 與本機舊筆記不符之處：本次未對照舊筆記。
- 核對：✓全（1–2320 行；其中約 1100 行以後的圖軸刻度短行以程式濾掉只看內文與圖表標題，Table 1–5 數值在文字檔錯位未引）

---

### 收尾（讀者 T4）

- verify.py 結果：PASS 167/167（rec_T4.quotes.json）。
- 未完整讀：s2_eurecom6780.txt（◐部：與 s2_2201.00673.txt 做逐句程式比對，只讀有差異的段落；結論＝兩版不相同，EURECOM 版為修訂版，數字相同）。其餘 12 個檔 ✓全；多篇的圖表內數值在閱讀順序文字檔中不可讀或錯位，各節已註明。
- 本批「鄰居／干擾者怎麼代表」一覽（只就本次讀到的範圍）：stress-ng（Sensors Cloud-RAN；SMEC 的動機量測，另加自寫 CUDA GPU 壓力器）、合成 100% CPU 佔用者 CPUBully（HarvestContainers，無 RAN）、基準程式 PARSEC vips／x264（UT Dallas 兩篇）、RAN 軟體模擬模式當佔用者（UT Dallas ICCD）、其他 PDU session 的 CBR／PCAP 重播（Noisy Neighbor，無 RAN）、真 AI 應用但與 RAN 不同機（SMEC）。本次讀到的範圍內未見「真 RAN 堆疊與 AI 訓練同一張 GPU」的量測。


---

# 附錄 I（原始紀錄 rec_T5.md）

## 研讀紀錄 T5（H2 組）——(甲) 數值模型／模擬類 5 篇＋(乙) trace／資料集出處 6 檔

讀者：T5。只做文件研讀；引文以 txt/ 為準，逐句列於 rec_T5.quotes.json。
注意：派工把 s2_1907.10110 歸在 (甲) 數值模型類，但該檔實際是 FALCON（LTE 控制通道監測工具），性質屬 (乙) trace 錄製工具，下面照實寫。

---

### FALCON（arXiv:1907.10110v3；檔名 s2_1907.10110.txt）
- 題名／作者（照檔）：FALCON: An Accurate Real-time Monitor for Client-based Mobile Network Data Analytics／Robert Falkenberg and Christian Wietfeld（Communication Networks Institute, TU Dortmund University）
- 年份與發表狀態（照檔上所印）：檔首印「Published in: 2019 IEEE Global Communications Conference (GLOBECOM)」「DOI: 10.1109/GLOBECOM38437.2019.9014096」；另印「arXiv:1907.10110v3 [cs.NI] 4 Mar 2020」與「c 2019 IEEE」版權註記。
- 硬體：無 GPU。x86 一般電腦＋SDR（測試用 USRP B210）。CPU 型號、RAM 檔上未寫。唯一的運算量數字：OWL 與 FALCON 分析一段 5 s 錄音約需 2 s；錄製緩衝每秒吃 88 MB RAM（10 MHz cell）。
- RAN 部分是什麼：**沒有自己跑 RAN**。它是被動監聽公眾 LTE 基地台 PDCCH 的解碼器（基於 srsLTE v18.12 函式庫），解出每個子訊框（1 ms）對各 RNTI 的資源區塊配置與 MCS。
- RAN 的負載怎麼產生：負載是公眾網路的真實用戶。量測：三台同步錄製器同時監看三家業者（MNO1–3）各一個 cell，800 MHz、10 MHz 頻寬；每 5 分鐘錄 5 秒；為期五天（含週末、國定假日、一個工作日，圖 6 標 Easter Holiday、Fri–Tue）；地點為德國 Dortmund 一處三家業者共站的 eNodeB，距離 430 m 視距、旁有高速公路。有效量測數 1389／1227／1150。
- RAN 佔多少資源、怎麼量或怎麼設定：**完全沒有 RAN 側 CPU／GPU 佔用**。它量到的是無線面排程資訊（RB 配置、MCS、活躍 RNTI 數）。應用例（圖 6）：MNO2 一個 cell 在假日白天約 15 個同時活躍 UE、夜間約 5 個、工作日尖峰超過 30 個（「活躍 UE」定義＝5 s 監測區間內至少被排程一次的 RNTI 集合大小，30 分鐘平均）。
- AI 部分是什麼：無（只在引言提到資料分析與機器學習是動機）。
- 共用機制：無。
- 作者描述實驗設定與其限制的逐字原句：
  - （Sec. I）"The control channel analysis is a way to monitor the resource allocations and the throughput of all active subscribers in a public mobile radio cell."（摘要）
  - （Sec. II）"The channel signalizes the resource allocation and the Modulation and Coding Scheme (MCS) with a resolution of 1 ms to individual participants."（Sec. I）
  - （Sec. III）"FALCON can be executed on an x86-based general purpose computer running a generic Linux kernel. Any software defined radio supported by SRSLTE can be used to perform over-the-air measurements. The software is tested with the USRP B210 by Ettus Research."
  - （Sec. IV-A）"Recordings are triggered in intervals of 5 min to capture 5 s from each cell and are directly processed by the decoders FALCON and OWL."
  - （Sec. IV-A）"The measurement covers a period of five days, including a weekend, a public holiday and a working day."
  - （Sec. IV-C）"We define the number of active UEs as the cardinality of the set of RNTIs which are scheduled at least once in the monitoring interval of 5 s."
  - （Sec. III-D）"The computational complexity of OWL and FALCON is almost identical. Both require approx. 2 s to analyze a record of 5 s."
  - （Sec. V）"It allows other researchers to derive realistic traffic models from public networks, independent from the network operators, and without the requirement of expensive hard- and software."
- 該篇用到的公開 trace／資料集：本文**沒有釋出資料集連結**；釋出的是工具。檔上所印："The code is available at https://github.com/falkenber9/falcon"；授權："it is released under Affero General Public License v3"。工具輸出欄位（檔上描述）：每個已驗證 DCI 的內容（RNTI、RB 配置、MCS、DCI 格式、上下行），解析度 1 ms 子訊框；另錄 RSRP、RSRQ 與探測數據機測得的吞吐量。逐欄位清單檔上未寫。
- 屬 A–F 哪一類：G（不屬 A–F）。無共用；這是「取得公眾 LTE cell 排程層負載 trace」的工具，是 Madrid LTE 這類資料集的上游工具。
- 能證明什麼／不能證明什麼：能證明「公眾 LTE cell 的每毫秒 RB／MCS／活躍 UE 數可以用開源工具被動錄到，且作者明說目的之一是讓他人導出真實負載樣態」。**不能**證明任何 RAN 運算資源佔用數字——它沒有 CPU／GPU 序列；從 RB／MCS 換算成基頻運算量需另找依據。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（971 行全讀）

---

### LARV（arXiv:2208.05282v3；檔名 s2_2208.05282.txt）
- 題名／作者（照檔）：Deep Reinforcement Learning for Orchestrating Cost-Aware Reconfigurations of vRANs／Fahri Wisnu Murti, Samad Ali, George Iosifidis, Matti Latva-aho
- 年份與發表狀態（照檔上所印）：檔首印「This article has been accepted for publication in IEEE Transactions on Network and Service Management.」；另印「arXiv:2208.05282v3 [cs.NI] 3 Jul 2023」。卷期頁碼檔上未印。
- 硬體：無 GPU。量測平台 A＝CSC cPouta hpc.5.16core（最多 16 vCPU）、平台 B＝PC AMD Ryzen 7 PRO 4750U（最多 16 CPU threads）；RAM 檔上未寫；Docker 容器，用 `--cpus` 限額。模擬中的容量：每個 far-edge 伺服器 Hl＝20 RC、每個 edge 伺服器 Ĥm＝100 RC（1 RC＝1 CPU thread＝1 vCPU）。
- RAN 部分是什麼：量測用 srsRAN 的 srsENB（LTE，當作 BBU），無線介面以 ZMQ 模擬（無射頻）。模擬中是 vDU／vCU（四種功能切分 S1–S4），全在 CPU。
- RAN 的負載怎麼產生：（量測）Poisson 產生的 UDP 流量，峰值 36.6 Mbps（SISO 10 MHz LTE）。（模擬）流量需求取自 Telecom Italia Milan 資料集的 internet 流量，每時槽 10 分鐘；8 個 RU、8 個 FS、4 個 ES、1 個 EPC；一回合 144 時槽（一天），線上運作 288 時槽（兩天）。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 模型參數：每個 BS-k 的 vDU／vCU「實際資源使用量」x̂、ŷ（單位 RC＝CPU 核），由函數 ψ:(λ, 切分 i)→(ŵ, x̂, ŷ) 給出；ψ 不是公式，而是**用 srsENB 量測資料訓練的一個深度神經網路**（輸入＋輸出＋三層隱藏層 128／64／16）把 Milan 流量映射成資源使用量。
  - 量測值（圖 7b／7c，單位 RC，下行 0–35 Mbps）：平台 A 縱軸刻度約 1.75–3.50 RC、平台 B 約 2–7 RC（讀自圖軸刻度，檔上無表列數字）；流量與使用量的 Pearson 係數 0.513（A）、0.654（B）。srsENB 初始保留 10 RC。
  - 各層佔比：不是自己量的，照前人研究把 BBU 總量按比例拆給各功能（檔上所印為「LP, HP, LM, HM, LR, HR, and PD functions to yield 48%, 17%, 7%, 7%, 0.5%, 0.5%, 10%, 10%」——列了 7 個功能名但 8 個百分比，照檔錄，不補正），來源標 [18]（Garcia-Saavedra et al., JSAC 2018）、[20]（PlaceRAN）。
  - 資源配額（flavor）集合 {0,1,…,15} RC。
- AI 部分是什麼：AI 是編排器本身（branching D3QN 的強化學習代理，設想為 Non-RT RIC 的 rApp），**不是與 RAN 共用運算資源的工作負載**。模擬中沒有任何共置工作負載實體；「其他工作負載」只以「過度配置成本」的機會成本形式出現。
- 共用機制：無實作。模型中只有容量約束（同一伺服器上各 vDU／vCU 配額總和不得超過 Hl／Ĥm）。
- 作者描述實驗設定與其限制的逐字原句：
  - （Sec. V-A）"We utilize the software-based srsRAN [12], where each entity is virtualized using container-based virtualization from Docker. The radio interfaces of the BS (e.g., RU) and user are emulated via ZMQ. The srsENB acts as a BBU of the BS."
  - （Sec. V-A）"To deal with functional split, we use prior studies that divide the computing consumptions of LP, HP, LM, HM, LR, HR, and PD functions to yield 48%, 17%, 7%, 7%, 0.5%, 0.5%, 10%, 10% of the total BBU, respectively, cf. [18], [20]."
  - （Sec. V-A）"We set an initial resource reservation for srsENB with 10 RCs. In our measurements, the traffic demand follows a Poissongenerated user datagram protocol with a peak data rate is 36.6 Mbps (SISO 10 MHz LTE)."
  - （Sec. V-A）"In our simulations, the traffic demands follow the Milan network datasets from Telecom Italia [38], where each time slot has 10 minutes time interval."
  - （Sec. V-A）"Considering the limitations of our testbed and the difficulty in capturing the computing behavior of the Milan traffic in a tractable model, we utilize a deep neural network9 to map the Milan traffic demands into the actual resource utilization, trained using our collected measurements."
  - （Sec. III-B）"This function represents the actual computing behavior in the vRAN system, and we characterize it through traces from the testbed measurements."
  - （Sec. V-B）"Figs. 7b and 7c also demonstrate that the relations between traffic demand and resource utilization have high variance, where we found a significant degree of spread on the resource utilization."
  - （註 3）"It also depends on platform load (e.g., when vRAN workload shares the same platform with other applications or workloads such as edge computing, data analytics, etc.); see Sec. V and [10], [13], [14] for details."
  - （Sec. III-B，過度配置成本的理由）"Such resources are instantiated and reserved for no purpose, which can be more profitable to be allocated for other workloads (e.g., video analytics) to increase the global system efficiency."
  - （Sec. VI，限制）"However, it has not been implemented in a real live network due to the limitation of the current testbed setup, i.e., it could not support several functional splits and the geographical location of the servers."
  - （Sec. V-A，Milan 用法）"We filtered the datasets and utilized internet traffic (mobile broadband). Although it was recorded in 2013 (dominated by 4G traffic), it is still relevant for 5G network evaluation since it captures users' demand behavior comprehensively (e.g., the day, night, weekend, city center, etc.)."
- 該篇用到的公開 trace／資料集：(1) Telecom Italia Milan：文獻 [38]「T. Italia, "Telecommunications - SMS, Call, Internet - MI," 2015. [Online]. Available: https://doi.org/10.7910/DVN/EGZHFV」；只取 internet 流量、10 分鐘一格。(2) 自家量測資料（流量↔CPU 使用量）：檔上印「The datasets in this work will be released online11」，註 11「https://github.com/fahriwm/larv datasets」（檔上 larv 與 datasets 間為空白，原字應為底線或連字，未能從檔確認）。(3) 拓樸：MEC-based Milan topology [39]（Data in Brief 2021）。
- 屬 A–F 哪一類：E（模擬器中以參數代表 RAN 需求）；其 RAN 需求曲線來自「先在實機 srsENB 量『流量→CPU』關係、再用神經網路回歸後套到公開流量 trace」——可視為 C 的變形（重播的不是錄下的佔用序列，而是「公開流量 trace×實測映射」合成的佔用序列）。
- 能證明什麼／不能證明什麼：能證明「以公開的流量 trace（Milan）經一個實測得到的『流量→CPU 使用量』映射來產生 RAN 佔用時間序列」是已被 TNSM 接受的做法；也能引用其「流量與資源使用量關係變異大、與平台有關」的說法。**不能**證明 GPU 佔用（全篇只有 CPU 核）、不能證明 5G NR（量測是 10 MHz SISO LTE、ZMQ 無射頻、峰值 36.6 Mbps，與模型表 I 的 100 MHz／4 Gbps 設定不同尺度，作者未說明如何外推）、不能證明有共置 AI 工作負載。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（2659 行全讀；圖 7b／7c 數值只能讀軸刻度）

---

### Bayesian BDDQN（arXiv:2312.16142v1；檔名 s2_2312.16142.txt）
- 題名／作者（照檔）：A Bayesian Framework of Deep Reinforcement Learning for Joint O-RAN/MEC Orchestration／Fahri Wisnu Murti, Samad Ali, Matti Latva-aho
- 年份與發表狀態（照檔上所印）：檔上只見「arXiv:2312.16142v1 [cs.NI] 26 Dec 2023」，無刊登註記。
- 硬體：無實機。純模擬。模擬中的伺服器容量：DU 候選伺服器 Hl＝20 RC、CU 候選伺服器 Hl＝100 RC（1 RC＝1 virtual CPU unit）；一個叢集＝1 EPC、6 台伺服器（4 台給 DU／MEC、2 台給 CU／MEC）、4 個 RU。GPU 只在註 3 以一句話帶過，模型裡沒有 GPU 變數。
- RAN 部分是什麼：O-RAN 的 DU／CU（四種切分 S1–S4），以「配額 x、y（RC）」與「實際使用量 x̂、ŷ」表示；無軟體堆疊。
- RAN 的負載怎麼產生：Telecom Italia Milan 流量（文獻 [40]），每回合 144 時槽；每個 BS 服務三類切片：legacy 流量、延遲彈性 MEC、延遲非彈性 MEC。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 參數：x̂（DU 實際使用量）、ŷ（CU 實際使用量）、ẑ（MEC 實際使用量），單位 RC。**沒有自己量**：沿用前一篇 LARV（文獻 [27]）用 srsRAN 在平台 A／B 量到的資料訓練的神經網路，把流量映射成運算使用量。
  - 各層佔比同 LARV 的句子（LP…PD「48%, 17%, 7%, 7%, 0.5%, 0.5%, 10%, 10%」），來源標 [9]（Garcia-Saavedra JSAC 2018）、[43]（PlaceRAN）。
  - 配額集合 {0,1,…,15} RC，RAN 與 MEC 同一組（作者自稱「For simplicity」）。
- AI 部分是什麼：(1) 編排器本身是 RL 代理（不佔模型內資源）。(2) 共置的工作負載是抽象的「MEC 服務」，不是 RAN 用的 AI 模型；其處理延遲模型取自 OpenFace（人臉辨識）在 C-RAN 的實驗研究 [9]，參數 ρl＝1、δ1＝δ2＝1 為假設值。無訓練工作負載。
- 共用機制：模型內只有「同一伺服器上 DU／CU／MEC 配額總和 ≤ 容量 Pl」的約束（式 6）；不同服務類型以 hard slicing 隔離。無實作機制。
- 作者描述實驗設定與其限制的逐字原句：
  - （Sec. V-A）"Since the difficulty capturing the actual computing behavior of the traffic in [40] in a tracable model, we utilize a deep neural network model that maps the traffic demands into the actual computing utilization following [27]6 ."
  - （註 6）"The model is trained using real collected measurements from two different platforms (e.g., Platform A and B) that run srsRAN [42]."
  - （Sec. V-A）"We use the term Reference Core (RC) to define a computing unit, i.e., 1 RC translates to 1 virtual CPU unit. Among the O-RAN functions, LP, HP, LM, HM, LR, HR and PD yield 48%, 17%, 7%, 7%, 0.5%, 0.5%, 10%, 10% of the total BBU computing utilization, respectively, c.f. [9], [43]."
  - （Sec. V-A）"We set the computing capacity of each server as Hl = 20 RCs, ∀l ∈ LD ⊆ L and Hl = 100 RCs, ∀l ∈ LC ⊆ L."
  - （Sec. V-A）"For simplicity, we set the available flavors homogeneously for each service with |Xc | := |X0 | := 16 that translates into {0, 1, ....13, 14, 15} RCs."
  - （註 3）"We use a different set of flavors between O-RAN and MEC as they may require a different type of resources, i.e., legacy traffic affects CPU resources [11] while mobile edge AI needs GPU resources for its processing [12]."
  - （Sec. III-B）"However, in practice, the actual resource utilization also depends on hosting platform, resource availability, and many unknown factors [11]. Hence, we characterize them using the collected measurement traces."
  - （Sec. III-A）"Each different type of service is isolated from others via hard slicing, but soft slicing (e.g., spatial multiplexing) is applied among same type of services when they are at the same location/server."
  - （Sec. V-A）"The computational processing at each server to process the MEC services is assumed ρl = 1 /Mbps/cycles, and we set MEC delay parameters δ1 =: δ2 = 1."
- 該篇用到的公開 trace／資料集：Telecom Italia Milan（[40]，https://doi.org/10.7910/DVN/EGZHFV，檔上所印）；Milan-based MEC topology [39]；LARV 的量測資料（間接）。
- 屬 A–F 哪一類：E（純數值模型；RAN 與 MEC 都是 RC 參數）。
- 能證明什麼／不能證明什麼：能證明「RAN（DU／CU）與邊緣服務共用同一伺服器容量」在模擬文獻中是以「每個功能的 CPU 核配額＋由流量驅動的實際使用量」表示，且流量來自 Milan。**不能**證明：RAN 與 AI 同卡共用（無 GPU 變數）、MEC 側參數有實測依據（作者明寫 assumed）、RAN 需求曲線的獨立校準（完全沿用 LARV 的 LTE 10 MHz 量測）。註 3 那句只能當「作者認為 RAN 吃 CPU、邊緣 AI 吃 GPU」的看法引用。
- 與本機舊筆記不符之處：未對照。附帶一提：檔上 Sec. III 把 xApp 寫在 Non-RT、rApp 寫在 Near-RT（與 O-RAN 慣用相反），照檔錄、不補正。
- 核對：✓全（2197 行全讀）

---

### Fair O-RAN（arXiv:2402.11285v1；檔名 s2_2402.11285.txt）
- 題名／作者（照檔）：Fair Resource Allocation in Virtualized O-RAN Platforms／Fatih Aslan, George Iosifidis（TU Delft）；Jose A. Ayala-Romero, Andres Garcia-Saavedra（NEC Labs Europe）；Xavier Costa-Perez（i2CAT, NEC Labs Europe and ICREA）
- 年份與發表狀態（照檔上所印）：「Proc. ACM Meas. Anal. Comput. Syst. 8, 1, Article 17 (March 2024), 34 pages. https://doi.org/10.1145/3639043」；另印「This is the author's version of the work.…The definitive Version of Record was published in Proceedings of the ACM on Measurement and Analysis of Computing Systems」；arXiv:2402.11285v1 [cs.NI] 17 Feb 2024。
- 硬體：2 張 NVIDIA V100 GPU（當硬體加速器 HA）；Intel Xeon Gold 6240R CPU 32 核，其中 16 核給訊號處理；RAM 檔上未寫；編排為 O-RAN AAL（以 Intel DPDK BBDev 實作，把運算資源抽象成 Logical Processing Unit，圖 5 有 LPU Broker）。無 Kubernetes 描述。
- RAN 部分是什麼：**不是完整 RAN 堆疊**。只處理上行 transport block 的解碼（FEC／LDPC）：GPU 側用「Custom NVIDIA GPU driver」＋「Commercial LDPC driver」（圖 5 文字），CPU 側用 Intel FlexRAN 軟體庫（圖 5 另有 SW Turbo Poll Mode driver）。圖 5 中 DU 送「Soft bits」進 O-Cloud。
- RAN 的負載怎麼產生：以**真實基地台錄到的 trace 樣態合成 TB**——用 FALCON [36] 從一個營運中的 RAN（德國 Frankfurt，2023 年 5 月，毫秒粒度）錄流量與 SNR，依此產生 TB、按 5G 規格調變、依 trace 的 SNR 加雜訊、再注入系統。實驗 6.1.3：5 個相同 vBS、各 100 個使用者。模擬另有純合成情境（均勻分布參數）。頻寬、天線數檔上未寫。
- RAN 佔多少資源、怎麼量或怎麼設定：
  - 量的是「每個 TB 的處理時間與能耗」，不是利用率。GPU：處理時間幾乎與 TB 大小無關；15 dB SNR 時 20 kb 與 100 kb TB 的能耗分別為 1.7 與 2.8 mJ（圖 9a）。SNR 14 dB 時 GPU 解一個 TB 約比 CPU 快 5×、但耗能多 2.5×（圖 2）。CPU：處理時間與能耗隨 TB 大小明顯上升（圖 7，軸刻度 0–1200 µs、0–2.0 mJ）。
  - 模擬參數：每台伺服器每槽容量 C_jt（cycles）；處理時間對 TB 大小的斜率 ζ 與截距 o、能耗的斜率 δ 與截距 γ，「由量測資料對每個 SNR 值做線性回歸」得到；HA 類伺服器 ζ≈0、δ≈0。合成情境中 C_jt∼U[0,10)、λ∼U[4·10^6, 6·10^6) 等為作者自設。
  - 能耗量法：CPU 用 RAPL、GPU 用 nvidia-smi。
  - 異質 HA 是人為製造：把第二張 GPU 速度減半（用 Nvidia 驅動）並在量測中把能耗人為加倍。
- AI 部分是什麼：無共置 AI 工作負載。兩張 GPU 全給基頻解碼。「學習」指 RIC 的線上學習演算法（OFTRL，執行時間 <10 ms）。
- 共用機制：無 GPU 共用機制描述（無 MIG／MPS）。是「多個 vBS 的負載分派到多個處理單元」的負載分派問題。
- 作者描述實驗設定與其限制的逐字原句：
  - （Sec. 6）"The platform uses two Nvidia GPU V100 as HAs and implements the ORAN Acceleration Abstraction Layer (AAL) using Intel DPDK BBDev10 according to specifications [3]."
  - （Sec. 6）"For the CPU, we use an Intel Xeon Gold 6240R CPU with 32 cores, where 16 of them are assigned to signal processing tasks."
  - （Sec. 6）"We generate the user traffic following the pattern from traces collected from a real BS using [36]. Based on this, we generate the TBs, modulate them according to 5G specifications, add noise based on the SNR of the traces, and finally inject them into the system. The platform processes the incoming signals using the open-access software library Intel FlexRAN [48]."
  - （Sec. 6）"We measure the energy consumption using the drivers of each PU, i.e., RAPL and nvidia-smi for the CPU and GPU, respectively."
  - （Sec. 6.1.3）"In order to emulate heterogeneous HAs, we half the speed of the second GPU (using the Nvidia drivers) and artificially double its energy cost in our measurements."
  - （Sec. 6.1.3）"We consider a setting with 5 identical vBSs with 100 users each."
  - （Sec. 6.2.1）"The processing time is practically independent of the TB size, an advantage stemming from the GPU's parallelization capability."
  - （Sec. 1.1）"This delay variance is critical, as the vBS workloads are subject to stringent processing deadlines (1-3 ms) which, if violated, lead to data loss and energy waste [38, 40]."
  - （Sec. 6.1.2）"These parameters are obtained by fitting measurements as those in Fig. 7(left)."
  - （Sec. 6，延遲計入）"This latency is accounted for in our experimental setup, as it is part of the GPU processing time."
  - （圖 1 圖說）"Cell load dynamics (msec granularity) over a few seconds, collected from an operational RAN in Frankfurt, Germany, May 2023."
- 該篇用到的公開 trace／資料集：自錄 trace（FALCON 工具，Frankfurt 營運網路，2023 年 5 月；欄位見圖 6：Radio resources (%)、MCS index、SNR），**檔上未給下載連結**。實驗平台引 [78]（Salvat et al., "Open Radio Access Networks (O-RAN) Experimentation Platform: Design and Datasets", IEEE Communications Magazine 2023）。
- 屬 A–F 哪一類：B（只跑基頻解碼核心〔LDPC／FEC〕於 GPU 與 CPU，TB 由真實 cell 的 trace 樣態合成後注入）＋E（模擬部分以回歸出的斜率／截距參數代表處理時間與能耗）。
- 能證明什麼／不能證明什麼：能證明「不跑完整 RAN、只跑 LDPC 解碼核心，並以公眾 cell 被動錄到的排程 trace（TB 大小、MCS、SNR）合成輸入」是已刊登於 POMACS 的做法——對我們「只跑基頻運算核心＋trace 驅動」的設計是直接先例；也給出 GPU 解碼的每 TB 能耗量級與「處理時間幾乎不隨 TB 大小變」的性質。**不能**證明：GPU 利用率或記憶體佔用序列（未報）、RAN 與 AI 同卡共用（無 AI）、A40 上的數字（用 V100）、cell 數／頻寬／天線條件（未寫）。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（4154 行全讀，含附錄 8.1–8.8；其中大段為 PDF 內嵌圖的 latexit 編碼字串與公式碎片，無可讀內容）

---

### PRINCIPIA（Ocampo et al., IEEE TNSM 20(3) 2023；檔名 s2_ocampo_tnsm.txt）
- 題名／作者（照檔）：Opportunistic CPU sharing in Mobile Edge Computing deploying the Cloud-RAN／Andres F. Ocampo, Mah-Rukh Fida, Juan F. Botero, Ahmed Elmokashfi, Haakon Bryhni
- 年份與發表狀態（照檔上所印）：檔首（機構典藏封面）印「This is a peer-reviewed, post-print (final draft post-refereeing) version of the following published document, © 2023 IEEE」「IEEE Transactions on Network and Service Management, 20 (3). pp. 2201-2217. doi:10.1109/TNSM.2023.3304067」；EPrint URI: https://eprints.glos.ac.uk/id/eprint/13912。
- 硬體（表 II）：無 GPU。CU（MEC 伺服器）＝「GPP equipped with eight Intel i7-8750H physical processors at 2.20 GHz, and 32 GiB of memory」；DU＝Intel NUC7i7BNB（四個 Intel Core i7-7567U、32 GiB）；RRU＝Ettus B210 USRP，SISO；UE＝OnePlus-5 手機；Midhaul／Backhaul＝Juniper EX4200 1 Gbit/s；vEPC 另一台。編排：LXC 容器＋Linux RT／low-latency kernel＋cgroups（cpuset、cpu shares）；無 Kubernetes。
- RAN 部分是什麼：OpenAirInterface LTE eNodeB，兩個 vBBU：vBBU1 用 split 7.1（low PHY 在 DU，其餘 L1＋L2＋L3 在 CU，在 CU 以 RT 容器執行、預先配 4 顆 CPU）；vBBU2 用 split 2（L1＋L2 在 DU，CU 只跑 L3，以「優先的非 RT」容器執行、需求 2 顆 CPU）。全部在 CPU。
- RAN 的負載怎麼產生：真 UE（每個 vBBU 各接一支手機）、真射頻（B210，25 PRB＝5 MHz，SISO）；每個 UE 一條 iperf3 TCP 下行流，目標 13 Mbps。六次實驗、每次 10 分鐘（每個情境）。
- RAN 佔多少資源、怎麼量或怎麼設定：**RAN 的 CPU 佔用是靜態切分設定，不是量出來的利用率**：vBBU1 固定綁 CPU {1,2,3,4}（C11＝4），非 RT 容器再「機會式」共用這 4 顆。檔上未報 vBBU 實際 CPU 利用率數字。報的是排程延遲（run-queue latency，以 BCC 量）：Baseline（隔離）96% 事件落在 0–1 µs；與非 RT 共用時 RT-Kernel 44%、PRINCIPIA 53% 落在 0–1 µs；下行 PRB 重傳數 RT-Kernel 比 Baseline 平均多 18%、PRINCIPIA 多 6%。
- AI 部分是什麼：**無 AI**。共置工作負載全是合成壓力器 stress-ng：容器 31 虛擬記憶體壓力（最多 5 GB）、容器 32 吃 200 MB cache、容器 33 硬碟負載（最多 2 GB）。第 V 節（不含 RAN 的前導實驗）連「RT 應用」也用 stress-ng 以 RT 優先權 99 的 stressor 代表，延遲以 cyclictest 量。
- 共用機制：CPU pinning（cgroups cpuset）＋相對 CPU 時間份額（cgroups cpu shares），由使用者空間 daemon 每 1 s 時槽調整（EMA 視窗 W＝10）；底層 Linux RT-Kernel 搶占。
- 作者描述實驗設定與其限制的逐字原句：
  - （Sec. II-C）"To avoid performance degradation of RT services due to resource provisioning among MEC servers, this paper assumes that RT applications (e.g., vBBU) are provisioned on a single MEC server at deployment time and can not be migrated among servers afterwards."
  - （Sec. I）"For instance, because of the bursty nature of mobile traffic, vBBUs processing often remains idle."
  - （Sec. V）"To emulate RT application workloads, each RT container runs a stressors of the synthetic benchmark tool stress-ng4 with RT priority 99 (i.e., by setting the Linux RT attribute chrt = 99)."
  - （Sec. VI-B）"Assuming that vBBU1 requires four CPUs" …（文字檔在此被分頁打斷，後半句排在前一頁）… "for guaranteeing stable performance (C11 = 4), the RT container 11 is pre-allocated a set of four CPUs as indicated by I11 = {1, 1, 1, 1}."
  - （Sec. VI-C）"To emulate UE's mobile traffic, two TCP downstream flows were generated during each experiment with a target rate of 13 Mbps per UE. Furthermore, to emulate non-RT application workload, each BE container ran an instance of the stress-ng synthetic benchmark tool which generated load on different MEC server resources."
  - （Sec. VI-A）"Moreover, this network scenario considers a single UE connected to each of the vBBUs."
  - （Sec. III）"Because this paper focuses on sharing and allocating CPUs among collocated containers, other physical resources such as memory or disk are considered part of the common resource pool, hence they are not part of this model."
  - （Sec. IV-D，模擬）"Each container generates CPU-usage according to an independent and identically distributed (i.i.d) Normal process."
  - （Sec. VI-D）"In the RT-Kernel scenario, the number of prbRetxDL increases by 18% on average compared to the Baseline scenario."
  - （表 II）"25 Physical Resource Blocks (PRB), which provides 5 MHz bandwidth."
- 該篇用到的公開 trace／資料集：無。
- 屬 A–F 哪一類：A（真 OAI LTE 堆疊＋真射頻＋真 UE，與共置負載同機——但只共用 CPU、無 GPU、共置的不是 AI）＋F（RAN 靜態綁 4 顆 CPU）＋D（共置負載、以及第 V 節的「RT 應用」都用 stress-ng 壓力器代表）＋E（Sec. IV-D 的演算法模擬中容器 CPU 用量為 i.i.d. 常態）。派工把它歸在「數值模型類」，實際以實機測試床為主。
- 能證明什麼／不能證明什麼：能證明 (1)「以 stress-ng 這類合成壓力器代表共置工作負載、甚至代表 RT 類（RAN 類）應用」在 TNSM 刊登論文中被採用；(2)「RAN 佔固定 CPU 集合、其他負載機會式共用」的靜態切分＋份額做法；(3) 共用對 RAN 的影響可用排程延遲與 HARQ 重傳數衡量。**不能**證明：GPU 共用、AI 工作負載、5G NR 或多 cell 規模（僅 5 MHz LTE SISO、每 vBBU 一個 UE、13 Mbps）、RAN 實際 CPU 利用率數值（未報）。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（2135 行全讀；圖 4–15 僅圖說、圖中數值取自正文）

---

## (乙) trace／資料集出處

### Madrid LTE dataset（WiNTECH'23；檔名 s2_madrid.txt）
- 題名／作者（照檔）：Characterizing and Modeling Mobile Networks User Traffic at Millisecond Level／Pablo Fernández Pérez, Claudio Fiandrino, Joerg Widmer（IMDEA Networks Institute, Madrid）
- 年份與發表狀態（照檔上所印）：「WiNTECH'23, October 6, 2023, Madrid, Spain」「© 2023 Copyright held by the owner/author(s). Publication rights licensed to ACM.」「ACM ISBN 978-1-4503-9990-6/23/10」「https://doi.org/10.1145/3570361.3613190」。
- 資料集名稱與下載連結（照檔所印）：內文稱 "the anonymized dataset"；連結印為「https://git2.networks.imdea.org/wng/madridlte-dataset」（文字檔在 madrid 與 lte 之間有斷行連字，原網址是否含連字號無法由此檔確定；Bonati 那篇把它稱為「Madrid LTE Dataset」並引 [10]）。
- 錄製方式與工具：FALCON（LTE 被動監測工具），跑在 Linux 筆電＋USRP B210，解 PDCCH 上未加密的排程資訊，TTI 等級。
- 地點與時間範圍：西班牙 Madrid；Zone I（M-30 環城公路內的市中心區）與 Zone II（環城公路外、郊區）；6 個基地台（BS1–BS6），三家業者 A／B／C；年份欄 2020（BS1–3）與 2021（BS4–6），內文稱「collected over the course of two years」；各站總時數 247／227／74／163／313／353 小時；資料集大小 11／3／0.24／12／27／11 GB。載波 796 MHz（10 MHz 頻寬）、1815 MHz（20 MHz）、2650 MHz（20 MHz）、816 MHz（10 MHz）、1835 MHz（20 MHz）、2650 MHz（20 MHz）。
- 時間解析度：毫秒（1 ms TTI）。圖 1 的目錄樹另有 granularity 維度（「cleaned and granularity-reduced data」）。
- 欄位：釋出資料記錄 timestamp（unix 格式）、traffic direction（uplink／downlink）、RNTI、Transport Block Size（TBS）。採集時另取得 frame ID、MCS、使用的 PRB，但「釋出檔」的欄位句只列前四項（MCS／PRB 是否在釋出檔中，本檔未明寫；Bonati 一文稱其含 PRB，見下）。
- 授權：檔上未寫（只寫 publicly release、anonymized）。
- **有沒有運算資源佔用（CPU／GPU）序列：沒有。** 只有無線面排程資訊（每 TTI 每 RNTI 的 TBS 等）與由此導出的流量、傳輸間隔、RRC 連線使用者數。
- 該文自己如何用它驅動 RAN 負載：**沒有**。本文只做統計刻畫（Hurst 參數 0.93–0.97；上行 0.78–0.92、下行 0.93–0.97；RRC 連線使用者數呈雙峰高斯，表 3 給六站參數），並說可供模擬與大型無線測試床（如 Colosseum）設定實驗。
- 硬體／RAN／AI／共用機制：不適用（量測論文，無 RAN 軟體、無 AI、無共用）。
- 作者逐字原句：
  - （Sec. 1）"First, we make publicly available a dataset with millisecond-level information of real LTE Base Stations (BSs) collected over the course of two years in both Madrid city center and submetropolitan areas."
  - （Sec. 2）"We run FALCON on a Linux laptop connected to a USRP B210 to decode the unencrypted information that BSs send to the UEs over the PDCCH channel regarding their traffic allocation at Transmission Time Interval (TTI)-level."
  - （Sec. 3）"The dataset records information at the millisecond level about: timestamp (in unix format), traffic direction (uplink or downlink), RNTI, and Tranport Block Size (TBS)."
  - （Sec. 1）"Overall, such knowledge is extremely useful to researchers for simulation and experimental (e.g., in large wireless testbeds like Colosseum [28]) evaluation settings."
  - （Sec. 4.2）"If observed with the microscopic lens at millisecond resolution, mobile traffic is highly sparse."
  - （Sec. 4.2）"Note that BSs prefer to assign all resources to a single user in one TTI, which explains the yellow dots [3]."
  - （Sec. 4.1）"We observe that the degree of self-similarity is very high and close to 1."
  - （Sec. 4.1，資料清理）"Specifically, in 5 out of 6 BSs, less than 10% of the users transmit 95% of the traffic."
  - （Sec. 5，限制）"To the present date, to the best of our knowledge, it does not exist tool able to perform DCI decoding for 5G NR as possible for LTE."
  - （Sec. 2）"For the sake of fair comparison, in this paper, we set the threshold to 10 s."
- 屬 A–F 哪一類：G（無共用；RAN 只是資料來源）。
- 能證明什麼／不能證明什麼：能證明「有一份公開、毫秒級、來自商用 LTE 基地台的排程 trace（每 TTI 每使用者 TBS）」可作為 RAN 負載形狀的來源，且作者明說其用途包括模擬與測試床實驗設定；也給出負載高度突發（自相似）、毫秒尺度稀疏的性質，可支持「RAN 佔用不是常數」的論點。**不能**證明任何運算佔用數值；是 LTE 不是 5G NR（作者自己列為限制）；從 TBS 換成 GPU／CPU 佔用需另有映射（如 Fair O-RAN 一文的每 TB 處理時間回歸）。
- 檔內小疑點（照檔錄）：Sec. 3 的業者／載波歸屬句（「796 MHz and 2650 MHz belong to operator A, carrier frequencies 796 MHz and 2650 MHz to operator B, …796 MHz to operator C」）與表 1（A：796／2650／2650；B：1815／816；C：1835）不一致，以表 1 為準較合理，但本檔無法裁定。
- 核對：✓全（1607 行全讀；圖中數值僅能讀軸）

---

### Telecom Italia Milan／Trentino dataset（Scientific Data 2:150055, 2015；檔名 s2_milan.txt）
- 題名／作者（照檔）：A multi-source dataset of urban life in the city of Milan and the Province of Trentino／Gianni Barlacchi, Marco De Nadai, Roberto Larcher, Antonio Casella, Cristiana Chitic, Giovanni Torrisi, Fabrizio Antonelli, Alessandro Vespignani, Alex Pentland & Bruno Lepri
- 年份與發表狀態（照檔上所印）：「Received: 27 May 2015／Accepted: 18 September 2015／Published: 27 October 2015」；「SCIENTIFIC DATA | 2:150055 | DOI: 10.1038/sdata.2015.55」；www.nature.com/scientificdata，OPEN。
- 資料集名稱與下載連結（照檔所印）：「Telecom Italia Big Data Challenge dataset」（2014 年那屆）；存於 Harvard Dataverse。Data Citations 逐條有 DOI，其中 Telecommunications activity 為 Data citations 4、5：http://dx.doi.org/10.7910/dvn/QLCABU 與 http://dx.doi.org/10.7910/dvn/EGZHFV（後者即 LARV／Bayesian BDDQN 兩篇引用的「Telecommunications - SMS, Call, Internet - MI」）；Grid 為 2、3（…/QJWLFU、…/FZRVSX）；程式碼為 1（http://dx.doi.org/10.7910/DVN/UTLAHU）。另可由 Dandelion 的公開 API（http://dandelion.eu）取得。
- 錄製方式與工具：業者（Telecom Italia）的通聯紀錄（Call Detail Records, CDR），由其 SKIL 實驗室提供；每次使用者與網路互動產生一筆 CDR，記錄時間與服務它的基地台（RBS）；再依各 RBS 覆蓋圖按面積比例分攤到方格。數值再乘上一個 Telecom Italia 自訂的常數 k 以隱藏真實筆數。
- 地點與時間範圍：義大利 Milan 市與 Trentino 省；「from November 1st, 2013 to January 1st, 2014」（兩個月）。Milan 方格約 235 × 235 公尺（方格數在文字檔印為「1,000( squares」，疑為轉檔缺字，照檔錄；Trentino 6,575 格）。
- 時間解析度：10 分鐘（Time Interval 欄為起始毫秒時戳，加 600,000 ms 得結束）。
- 欄位（Telecommunications activity）：Square id、Time Interval、SMS-in activity、SMS-out activity、Call-in activity、Call-out activity、Internet traffic activity、Country code。**注意 Internet traffic activity 的定義是「該格該時段內產生的 CDR 筆數」（且經常數 k 縮放），不是位元組或 Mbps。** Internet CDR 的產生規則：連線開始或結束時各一筆；同一連線超過 15 分鐘或傳輸超過 5 MB 時再產生一筆。
- 授權：資料集以 Open Database License（ODbL）釋出；論文本身為 Creative Commons Attribution 4.0；metadata 為 CC0。
- **有沒有運算資源佔用（CPU／GPU）序列：沒有。** 只有流量面的活動量（CDR 計數的比例值），連無線面排程資訊都沒有；另含與 RAN 無關的天氣、降水、推特、新聞、電力資料。
- 該文自己如何用它驅動 RAN 負載：沒有（資料描述論文；用途舉例為人流、熱點、社經指標）。
- 硬體／RAN／AI／共用機制：不適用。
- 作者逐字原句：
  - （Methods）"The shared datasets were created combining all this anonymous information, with a temporal aggregation of time slots of ten minutes."
  - （Methods）"where k is a constant defined by Telecom Italia, which hides the true number of calls, SMS and connections."
  - （Methods）"Internet a CDR is generated each time a user starts an Internet connection or ends an Internet connection. During the same connection a CDR is generated if the connection lasts for more than 15 min or the user transferred more than 5 MB."
  - （Data Records）"Internet traffic activity: number of CDRs generated inside a given Square id during a given Time interval."
  - （Data Records）"The data has been collected over two months, from November 1st, 2013 to January 1st, 2014 and the information is geo-referenced to the city of Milan and to the Province of Trentino."
  - （Code availability）"The datasets are released under the Open Database License (ODbL) and are publicly available in the Harvard Dataverse."
  - （Technical Validation，限制）"The technical quality validation of the datasets is limited due to the absence of similar datasets to compare our results with."
  - （Methods，限制）"This means that (at most) 34% of population's data is collected, due to Telecom Italia's market share"（此句講的是 interactions 資料集只含自家用戶間互動）
- 屬 A–F 哪一類：G（無共用；只是流量形狀的資料來源）。
- 能證明什麼／不能證明什麼：能證明 Milan 資料是公開、ODbL 授權、10 分鐘粒度、為期兩個月的格網活動量，可作為「日／週週期的負載形狀」來源（文中驗證了明顯的日週期與週週期）。**不能**證明絕對流量：欄位是經未公開常數 k 縮放的 CDR 計數，不是 Mbps——所以像 LARV 那樣把它當成「每個 BS 的 Gbps 需求」必然經過使用者自訂的縮放（LARV 檔中未說明縮放方式）。也不含任何運算佔用；2013 年資料；10 分鐘粒度看不到毫秒級突發。
- 核對：✓全（920 行全讀；圖 1–7 僅圖說）

---

### NG-Scope（arXiv 2201.05281v2；檔名 s2_2201.05281.txt）
- 題名／作者（照檔）：NG-Scope: Fine-Grained Telemetry for NextG Cellular Networks／Yaxiong Xie and Kyle Jamieson（Princeton University）
- 年份與發表狀態（照檔上所印）：「arXiv:2201.05281v2 [cs.NI] 18 Jan 2022」；ACM Reference Format 印「Proc. ACM Meas. Anal. Comput. Syst. 6, 1, Article 12 (March 2022), 26 pages. https://doi.org/10.1145/3508032」；文末「Received January 2021; revised October 2021; accepted December 2021」。
- 資料集名稱與下載連結（照檔所印）：**本文沒有釋出資料集**；只釋出工具原始碼，註腳 1 印「https://github.com/YaxiongXiePrinceton/NG-Scope」。文中用到的 trace 是作者自錄（30 秒控制訊息紀錄、72 小時基地台觀測、200 條使用者活動 trace），檔上未見下載連結。
- 錄製方式與工具：NG-Scope 本身＝被動解 LTE 實體下行控制通道（全 cell 所有使用者的控制訊息），多個 USRP＋一台主機 PC＋一支手機；每個 USRP 一個 worker 解一個 cell，可處理載波聚合；另與傳輸層封包到達時間融合。軟體 Viterbi 解碼，CPU 為 Intel i7-8700。
- 地點與時間範圍：AT&T 商用 LTE 網路的六個 cell（表 1：20 MHz 1.94 GHz 2 天線；10 MHz 739 MHz；10 MHz 723 MHz；10 MHz 2.36 GHz 4 天線；5 MHz 872 MHz 4 天線；5 MHz 1.95 GHz 4 天線），「a university area near a busy street」；日期檔上未寫；基地台觀測長度 72 小時。
- 時間解析度：1 ms（每子訊框）。
- 欄位：每則控制訊息的 C-RNTI、PRB 配置、MCS index、空間串流數、new-data indicator（重傳識別）；導出每子訊框的已配置／閒置 PRB、TB 大小、每使用者容量估計。記錄檔格式檔上未寫。
- 授權：檔上未寫（論文為 ACM 版權聲明；原始碼授權未寫）。
- **有沒有運算資源佔用（CPU／GPU）序列：沒有 RAN 端的。** 文中唯一的 CPU 數字是「NG-Scope 這個監測工具自己」的成本（Sec. 5.2：單次 Viterbi 解碼 99% 小於 4.51 μs；圖 16(b) 畫出工具的 CPU usage 對 2 分鐘內活躍使用者數，圖中縱軸刻度 0–12 %），不是基地台基頻運算的佔用。無 GPU。
- 該文自己如何用它驅動 RAN 負載：**沒有驅動 RAN**。作者把錄到的控制訊息換算成單一使用者可用容量的 trace，餵給鏈路模擬器 Mahimahi 做壅塞控制與影音串流的 trace-driven emulation（Sec. 5.4、5.5）——重播的是「鏈路容量」，不是基地台運算負載。
- 硬體／RAN／AI／共用機制：無 RAN 軟體（對象是商用基地台）；無 AI 共用（僅在比較對象中出現 Pensieve，直接用其已訓練模型）；無共用機制。
- 作者逐字原句：
  - （Sec. 3.2）"In this section, we introduce NG-Scope’s control message decoder, which is capable of decoding every control message inside one subframe, thus providing a full picture of the bandwidth usage of the cell tower at millisecond time granularity."
  - （Sec. 5，Experimental configuration）"We experiment with the six AT&T cell towers that provide LTE service for the testing area, a university area near a busy street."
  - （Sec. 5.2）"We clearly see that there are less than four active users and thus less than four control messages in 99.9% of the subframes for all three base stations."
  - （Sec. 5.2）"from which we see that a 20 MHz base stations talks to 100 different mobile devices within 2 minutes."
  - （Sec. 5.4）"We decode and record the control messages the base station transmits in a 30 second period, base on which we calculate the available capacity for one mobile user and then feed such a capacity trace to Mahimahi."
  - （Sec. 5.1，限制）"Without hacking the cell tower, we cannot get the exact ground truth of control messages the cell tower sends in the control channel of each subframe."
  - （Sec. 7，限制）"The current version of NG-Scope focuses on decoding the control channel of the cellular network that adopts FDD in its physical layer."
  - （Sec. 4，限制）"We, therefore, implement an open-source proof-of-concept prototype."
  - （Sec. 5.9）"a 20 MHz base station serves and thus allocates PRBs to more than one user in 47.5% of the active subframes."
- 屬 A–F 哪一類：G（無共用；是「如何取得商用基地台毫秒級排程 trace」的工具論文）。
- 能證明什麼／不能證明什麼：能證明商用 LTE cell 的每毫秒 PRB／MCS／TB 配置可被第三方被動錄得（開源工具），且負載在毫秒尺度劇烈變動、每子訊框活躍使用者極少（99.9% 子訊框少於 4 人）——可作為「RAN 負載形狀是突發的」之依據與 trace 取得管道。**不能**證明任何 RAN 運算佔用；本文無公開資料集；對象是 4G LTE FDD（題名的 NextG 與 5G 只在 Sec. 7 當展望：「with necessary customization」）。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（3007 行全讀；圖僅能讀軸與圖說）

---

### TGaming／NG-Scope5G（arXiv 2402.04454v2；檔名 s2_2402.04454.txt）
- 題名／作者（照檔）：Evolving Mobile Cloud Gaming with 5G Standalone Network Telemetry／Haoran Wan, Kyle Jamieson（Department of Computer Science, Princeton University）
- 年份與發表狀態（照檔上所印）：檔上只見「arXiv:2402.04454v2 [cs.NI] 18 Sep 2024」，無刊登註記。
- 資料集名稱與下載連結（照檔所印）：**沒有資料集，也沒有任何下載連結**。結論自稱「the first open-source 5G Standalone RAN passive network telemetry tool」，但全檔未印程式庫網址。
- 錄製方式與工具：NG-Scope5G——以 USRP 被動收 5G SA TDD 基地台訊號，解 MIB／SIB 1／RACH 的 MSG 4（取得 C-RNTI 與 CORESET 設定），再解每個 UE 的 DCI，算每 TTI 的 TBS、已配置位元率與「公平分攤的閒置容量」；重用 srsRAN 的實體層模組（3,839 行 C++）。
- 地點與時間範圍：兩個自建 5G SA 網路（非商用大網）：(1) srsRAN gNB＋USRP X310＋Open5GS（四核 CPU 筆電、8 GB），n41 TDD、下行中心 2524.95 MHz、SCS 30 kHz、20 MHz；(2) Sercomm Mosolabs small cell＋Aether Onramp 核網（10 核 CPU、16 GB），CBRS n48 TDD、3561.6 MHz、SCS 30 kHz、20 MHz。UE 為 Motorola Moto G 5G。室內場地見圖 8；日期檔上未寫。每次量測 2–5 分鐘、重複五次。
- 時間解析度：每 TTI（SCS 30 kHz 時 0.5 ms）；回饋串流間隔 0.5 ms。
- 欄位：每 UE 每 TTI 的 DCI（c-rnti、dci 格式、f_alloc、t_alloc、mcs、ndi、rv、harq_id…，樣本見附錄 C.3）、TBS、PRB 數、(b_alloc, b_spare) 兩個 32 位元整數。
- 授權：檔上未寫。
- **有沒有運算資源佔用（CPU／GPU）序列：沒有。** 唯一的運算數字是監測工具自己的單執行緒處理時間（表 2：一個 TTI 內 1／2／3／4 個 DCI 分別 54 ± 39／71 ± 34／97 ± 33／140 ± 39 μs）；gNB 的 CPU 佔用未量。無 GPU。
- 該文自己如何用它驅動 RAN 負載：不是驅動 RAN 負載，而是把遙測即時回饋給雲端遊戲伺服器調整解析度／幀率。RAN 的「擁擠」是用真 UE 製造：不擁擠＝另 3 支 UE 看 YouTube 直播；擁擠＝另 3 支 UE 以 UDP 下載大檔使閒置 PRB 趨近零。
- 硬體／RAN／AI／共用機制：RAN＝真的 srsRAN gNB 或商用 small cell，但與任何 AI 工作負載不共機；雲端遊戲伺服器在另一台 2 核 CPU、8 GB 筆電。無 AI、無 GPU、無共用機制。
- 作者逐字原句：
  - （Sec. 5.1）"In this open-source 5G Standalone network, we run Open5GS on a four-core CPU laptop with 8 GB of memory, and an srsRAN gNB [48] with a X310 USRP."
  - （Sec. 5.2.1）"For the less crowded RAN, we use other 3 UEs to watch Youtube live stream, where there are plenty of spare PRBs for the cloud gaming client."
  - （Sec. 5.2.1）"For the crowded RAN, we use the three other UEs to download big files from the Internet using UDP protocol to make the number of spare PRBs close to zero."
  - （Sec. 3.2.4）"We record the TBS for every UE in every TTI, maintain a sliding window to calculate the bit rate for each UE, and we update the data rate in every TTI."
  - （Sec. 4，限制）"srsRAN only supports processing for a 10 MHz FDD base station with 15 kHz subcarrier spacing, thus we modify their low level processing code extensively"
  - （Sec. 5.3.3，限制）"In the commercial small cell we do not have access to the physical layer ground truth as we did previously, and so for ground truth we instead run tcpdump [50] on the phone to capture network packets, calculate the bit rate and compare the results."
  - （Sec. 5.3.4）"In our evaluation, the maximum number of DCIs found in one TTI is four, including both downlink and uplink, and the processing time is shown in Table 2."
  - （Sec. 5.3.3）"The average downlink bit rate for all UEs is 3.35 Mbit/second in this evaluation"
- 屬 A–F 哪一類：G（無共用；RAN 是被量測對象與遊戲流量的最後一哩）。
- 能證明什麼／不能證明什麼：能證明 5G SA（TDD、30 kHz、20 MHz）的每 TTI 排程資訊也可被動解出（Madrid 一文所說「5G NR 尚無 DCI 解碼工具」在此文獲得補上，但僅在自建小網、最多 4 支 UE 上驗證）；也示範「以少數真 UE 的影音／下載流量製造輕載與滿載兩種 RAN 狀態」的做法。**不能**證明 RAN 運算佔用；無公開資料集可取用；非商用大網規模。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（2473 行全讀，含附錄 A–C；圖僅能讀軸與圖說）

---

### Twinning Commercial Network Traces（arXiv 2409.16217v1／NSF PAR 10642911；檔名 s2_2409.16217.txt 與 s2_nsf10642911.txt）
- **兩檔是否同一篇：是。** 題名、七位作者、摘要、正文、圖表、參考文獻、DOI（https://doi.org/10.1145/3636534.3697320）皆相同；差異只在頁首頁尾：
  - s2_2409.16217.txt 印 arXiv 編號與接受註記、ACM 版權聲明、頁眉「WiNTECH ’24, November 18, 2024, Washington, D.C., USA」。
  - s2_nsf10642911.txt 改印「This work is licensed under a Creative Commons Attribution‐NonCommercial‐ShareAlike International 4.0 License.」，頁眉為「ACM MobiCom ’24, November 18–22, 2024, Washington D.C., DC, USA」。
  本節以 s2_2409.16217.txt 全文為準（1508 行全讀）；nsf 檔僅以 diff 比對確認正文相同，未另行逐行重讀。
- 題名／作者（照檔）：Twinning Commercial Network Traces on Experimental Open RAN Platforms／Leonardo Bonati, Ravis Shirkhani, Claudio Fiandrino, Stefano Maxenti, Salvatore D’Oro, Michele Polese, Tommaso Melodia（Northeastern University；IMDEA Networks Institute）
- 年份與發表狀態（照檔上所印）：「This paper has been accepted for publication on the Proceedings of the 18th ACM Workshop on Wireless Network Testbeds, Experimental evaluation & Characterization (WiNTECH ’24).」「arXiv:2409.16217v1 [cs.NI] 24 Sep 2024」；ACM ISBN 979-8-4007-0489-5/24/11；8 pages。（兩檔頁眉一稱 WiNTECH ’24、一稱 ACM MobiCom ’24；WiNTECH 是否為 MobiCom 的附屬工作坊，檔上未寫。）
- 資料集名稱與下載連結（照檔所印）：節名「Colosseum Open RAN Dataset」；註腳 1 連結印為「https://github.com/wineslab/open-ran-commercial-traffic-twinning-dataset」（文字檔在「open-ran-」後斷行）。輸入端用的是 Madrid LTE 資料集（[11]，即本檔前一節那篇）。
- 錄製方式與工具：兩段。(a) 輸入 trace：Madrid 資料集（FALCON 解 LTE PDCCH）；取郊區 3 個 BS（816／1835／2650 MHz）。(b) 產出資料集：在 Colosseum（128 對運算節點＋USRP X310、通道模擬器）上用 OpenRAN Gym 起 srsRAN 的 BS 與 UE，以 MGEN 依孿生後的流量設定檔送下行流量，同時記錄協定堆疊 KPM 與 MGEN 紀錄。
- 孿生流程（Sec. 3）：原始毫秒資料以滾動平均聚合成 1 s → TICC 分群（例：3 群，供切片設定檔）→ 以視窗 W（例 1 分鐘）聚合 → 算每 UE 統計 → 對映成 MGEN 腳本（例：eMBB「PERIODIC [560.39 1250]」＝每秒 560.39 則、每則 1250 byte；URLLC「PERIODIC [10 125]」；腳本約 30 分鐘）→ 在平台上跑 → 以 K-S 檢定比對正規化後分布，不合則回頭調參。作者明說不是逐封包重播。
- 地點與時間範圍：輸入＝Madrid 郊區 3 站；產出＝Colosseum 模擬的義大利 Rome 某街區 RF 場景；一個 BS、最多 8 個 UE（eMBB 4＋URLLC 4）；LTE FDD 10 MHz（50 PRB）；超過 500 小時、450 GB。採集日期檔上未寫。
- 時間解析度：協定堆疊 KPM 的記錄視窗 250 ms；MGEN 為逐封包（送／收時戳、序號、酬載大小）。
- 欄位：超過 35 個帶時戳 KPM。表 3 列出 BS 端每 UE 樣本：dl_buffer [bytes]、dl_mcs、tx_brate downlink [Mbps]、tx_pkts downlink、dl_cqi、sum_requested_prbs、sum_granted_prbs；檔名 <ue_imsi>_metrics.csv、enb_metrics.csv（cell 級）、ue_metrics.csv、mgen.csv，另有 enb.log／ue.log。條件維度：切片 PRB 配置五種（eMBB／URLLC＝9/41、21/29、30/20、39/11、50/0）、排程器 RR 與 PF、UE 數、流量需求。
- 授權：資料集授權檔上未寫；論文本身在 nsf 檔印 CC BY-NC-SA 4.0。
- **有沒有運算資源佔用（CPU／GPU）序列：本文所述欄位中沒有。** 列出的 KPM 全是 PHY／MAC／App 層（吞吐、MCS、CQI、緩衝、PRB、延遲、丟包）；全檔未提 srsRAN 行程的 CPU 使用率或任何 GPU 量測。（「超過 35 個 KPM」未全數列出，故只能說「檔上所列者不含」。）
- 該文自己如何用它驅動 RAN 負載：**這正是本文主題**——把商用網路 trace 的統計特徵轉成流量產生器腳本，餵進真的軟體 RAN 堆疊（srsRAN BS＋UE，RF 經通道模擬器）。屬「trace → 統計設定檔 → 合成流量 → 真 RAN 軟體」的路線，驅動的是使用者面流量，RAN 的運算佔用是其（未被量測的）副產品。
- 硬體／AI／共用機制：Colosseum 節點規格檔上未寫；無 GPU；AI 只作為資料集的預期用途（訓練 xApp／rApp／dApp），文中沒有 AI 工作負載與 RAN 同機執行；無共用機制。
- 作者逐字原句：
  - （Sec. 3）"The goal of the pipeline is not to replicate transmissions on a packet-bypacket basis,2 but rather to identify traffic profiles that match those recorded in the wild and to statistically replicate them in Open RAN platforms."
  - （註腳 2，限制）"Note that this is generally not possible as traffic traces keep track of cell load and resource utilization only, but do not include transmitted packets."
  - （Sec. 3.1）"We use a public dataset of LTE network obtained with FALCON from multiple BSs located in different areas of Madrid, Spain [11]."
  - （Sec. 3.2）"we map the statistical traffic flow information into traffic profiles compatible with Multi-Generator (MGEN) [32]—a traffic generator developed by the U.S. Naval Research Laboratory—to generate data to be exchanged between BS and UEs."
  - （Sec. 4）"For each experiment, we deploy a BS and up to 8 UEs belonging to the eMBB and URLLC classes (4 UEs each), which are allocated to separate slices of the BS."
  - （Sec. 4）"To be in line with the twinned real-world LTE dataset, our BS leverages a frequency division duplexing configuration over 10 MHz of spectrum."
  - （Sec. 2，限制）"the landscape of open-source monitoring tools for 5G is yet to be shaped because of the complexity of decoding the 5G control channel, due to configuration flexibility and encryption of PDCCH."
  - （Sec. 6，限制）"However, starting from an LTE dataset did not allow us to capture some effects typical of 5G networks, such" …（文字檔在此被圖 10 的數字打斷）… "as multiple threads with distinct traffic patterns."
  - （Sec. 1，Related Work）"the generation of traffic that matches that of commercial networks is often overlooked."
- 屬 A–F 哪一類：G（無 AI 共用）；但其「RAN 負載產生法」可對應到 A 類實驗的負載來源做法（真 RAN 堆疊＋由商用 trace 導出的合成流量）。
- 能證明什麼／不能證明什麼：能證明「以公開商用 trace（Madrid）的統計設定檔＋流量產生器來驅動軟體 RAN」是已發表、有驗證步驟（K-S）的做法，且作者自陳文獻中符合商用網路的流量產生常被忽略；也提供一份可直接下載的 KPM 資料集。**不能**證明 RAN 的 CPU／GPU 佔用形狀（未量測）；規模只有 1 BS、8 UE、10 MHz LTE；聚合到 1 s 後毫秒級突發已被平均掉（MGEN 用定速率 PERIODIC 樣態），所以拿它當「毫秒級運算突發」的依據並不成立。
- 檔內小疑點：Sec. 2 稱 5G 的 PDCCH 有「encryption」，而 NG-Scope 與 TGaming 兩篇均稱 5G 控制訊息未加密（僅以 C-RNTI 擾碼）；三篇說法不一致，照錄不裁定。
- 與本機舊筆記不符之處：未對照（本機筆記無此篇）。
- 核對：✓全（s2_2409.16217.txt 1508 行全讀）；s2_nsf10642911.txt ◐部（僅 diff 比對，確認除頁首頁尾外相同）



---

# 附錄 J（原始紀錄 rec_T6.md）

## rec_T6：搜尋讀者 T6 研讀紀錄（H2 組）

日期：2026-11-19。只做文件研讀；全文 PDF 在 pdf/t6_*.pdf，文字檔在 txt/t6_*.txt。

### 搜尋詞（均不含個人或專案資訊）

- MegaStation GPU massive MIMO baseband multi-cell time sharing arXiv
- X5G open programmable multi-vendor 5G testbed NVIDIA ARC OpenAirInterface arXiv
- PACIFISTA conflict evaluation O-RAN arXiv
- EdgeRIC real-time RAN intelligent controller NSDI arXiv
- Foukas "Janus" RAN programmability eBPF codelets MobiCom 2023 pdf
- Agora real-time massive MIMO baseband processing in software CoNEXT 2020 pdf
- Savannah efficient mmWave baseband processing minimal heterogeneous resources MobiCom 2023 pdf
- "AI-RAN" GPU sharing RAN and AI workloads same GPU testbed evaluation arXiv 2025
- "AI-and-RAN" orchestration GPU multi-tenancy cuPHY LLM inference colocation arXiv 2026
- vRAN GPU "time slicing" OR "MPS" "RAN workload" AI inference co-located same GPU interference measurement
- AI-RAN testbed GH200 neural receiver co-located LLM GPU utilization measurement paper
- "YinYangRAN" cited GPU resource multiplexing vRAN machine learning edge follow-up 2025 2026
- Kundu "AI-RAN: Transforming RAN with AI-driven Computing Infrastructure" cited by GPU sharing RAN AI workload scheduling slot-level preemption
- GPU-accelerated vRAN idle GPU capacity harvesting edge AI inference "5G" PHY "CUDA" sharing paper MobiCom SIGCOMM NSDI 2025 2026
- AI-RAN multi-tenant GPU "Aerial" "MPS" OR "MIG" RAN PHY latency deadline co-running "inference" experimental arXiv 2606 OR 2608 OR 2609 OR 2611
- neural receiver real-time GPU co-located with RAN stack inference compute budget slot "site-specific" training on same GPU testbed
- GPU sharing between 5G vRAN baseband and edge AI applications "Green Contexts" OR "streaming multiprocessors" RAN slot arXiv
- AI-RAN Alliance testbed paper "AI-on-RAN" "AI-and-RAN" GPU utilization RAN traffic trace LLM requests concurrent experiment 2026
- edge server co-locating vRAN DU and AI inference CPU GPU contention "srsRAN" OR "OpenAirInterface" measurement study 2025 arXiv noisy neighbor
- online training xApp rApp colocated with DU compute contention GPU "continual learning" RAN testbed resource overhead measurement

搜尋結果中屬本組已有者（Weaver、Beaver、Eunoia、ScaleRAN、Kundu、CAORA、Shah、YinYangRAN、2602.23722、2604.23554、2607.04224、2512.06493、2605.05426、AtlasRAN 2603.14661、2201.00673、Sionna Research Kit 2505.15848 等）不重做。第 7 項新增讀的 5 篇：2609.07805、2608.04338、2511.17514、2602.14033、2605.26157；另 1 篇（KOALA，SSRN）取不到全文。

---

### MegaStation（USENIX NSDI 2025；取自 https://www.usenix.org/system/files/nsdi25-xie.pdf；txt/t6_megastation.txt）
- 題名／作者（照檔）：Building Massive MIMO Baseband Processing on a Single-Node Supercomputer／Xincheng Xie, Wentao Hou, Zerui Guo, and Ming Liu, University of Wisconsin-Madison
- 年份與發表狀態（照檔）："This paper is included in the Proceedings of the 22nd USENIX Symposium on Networked Systems Design and Implementation. April 28–30, 2025 • Philadelphia, PA, USA"
- 硬體：GigaIO FabreX SuperNODE（單一主機＋可組合 GPU 池）。主機 "2U Dell R740 box, consisting of two 32core Intel Xeon Gold 6248 processors (running at 2.5GHz), 192GB DRAM"；GPU 為 NVIDIA V100 與 A100（§5.2 端到端用一個機箱的 A100；§5.4 用 1–6 張；A100 108 SM、V100 80 SM）。無容器編排（檔上未寫 Kubernetes）。
- RAN 部分是什麼：只有 massive MIMO 基頻（PHY）運算管線，全在 GPU：PilotFFT／FFT、zero-forcing、equalization＋demodulation、LDPC decode；下行 encode、modulation、precode、iFFT。建於 Agora 與 NVIDIA Aerial SDK 之上；LDPC 用 Aerial SDK，FFT 用 cuFFT，其餘 CUDA 重寫。沒有 MAC 以上各層、沒有核心網、沒有射頻。
- RAN 的負載怎麼產生：Agora 的流量產生器模擬 RU，Rayleigh 衰落通道，送時域 IQ 樣本；2048 子載波；MIMO 64×32、128×32、128×64、256×64、256×128（附錄另有 32×8、64×16）；1 ms 上行與下行 frame；RU 數 1–8。無真 UE、無流量 trace。
- RAN 佔多少資源、怎麼量或怎麼設定：以「所需 SM 數」為單位，由 CUDA occupancy calculator 換算（每個 executor 用 ⟨CTA #, Warp #, Regs #, SMem Bytes⟩ 表示，表 1 給 128×32 的數值，例如 ZF 4864 CTA、Decode 32 CTA）。量測數字：1 RU、一個機箱 A100 下，P9999 延遲上行 1.2–3.6 ms、下行 1.2–3.5 ms（五種 MIMO）；128×64 MIMO 下 6 張 GPU 可支撐 8 個 RU；64×16 時單張 V100 對比 Agora CPU 版 60 核，GPU 平均快 10×。檔上沒有以 GPU 利用率百分比表示的 RAN 佔用。
- AI 部分是什麼：無。全篇沒有 AI 推論或訓練工作負載。
- 共用機制：無 MIG／MPS。同一行程內以 CUDA stream 優先權（低優先權 stream 放「delayed」指令）與 SM 佔用記帳做基頻工作彼此間的排程。§3 的特性化實驗用「合成背景工作」佔住 SM（忙碌輪詢執行緒；或連續送入大型 GEMM kernel）來製造 GPU 被別人佔用的情形——這是以合成佔用程式代表「其他共用者」，而非代表 RAN。
- 作者描述實驗設定與其限制的逐字原句：
  - "We use the Agora [65] traffic generator to emulate an RU (radio unit). It applies the Rayleigh fading channel and transmits time-domain IQ samples. Our experiments use 2048 subcarriers and consider different MIMO configurations."（§5.1 Workload）
  - "We configure the partial parallelism by co-locating the target baseband processing task with a persistently running background job (which spawns a number of busy polling threads to consume the SM resources)."（§3.2 Setup）
  - "They run large-scale GEMM (General Matrix Multiplication) tasks, where M ×N ×K = 1280×1024×512, consuming as many available SMs as possible."（§3.4 Setup）
  - "as shown in Figure 4, the baseband processing performance drops significantly if a GPU has less than 20.0% free SMs."（§3.2 Takeaways）
  - "when half of the SMs are occupied, we observe up to 7.3% performance drop in all three cases."（§3.2 Results）
  - "The key reason is that GPUs employ a strict FCFS scheduling policy with a limited amount of hardware execution queues [55,105,106], providing little fairness guarantees."（§3.4 Results）
  - "Since a GPU does not expose any internal resource usage primitives at run-time, an executor is not a physical computing entity but a logical representation that describes its required resources."（§4.3）
  - "For LDPC encoding and decoding, we use the NVIDIA Aerial SDK [30] and enhance it with inline data copy."（§4.8）
  - "The number of RUs cannot be scaled infinitely. It is bottlenecked by the fabric interconnect between the host and chassis."（§5.4，限制）
  - "we observe that the A100 GPUs outperform the V100 GPUs by 27.2%. This is due to higher FLOPS and a greater number of SMs in the A100 GPUs (108 SMs compared to 80 SMs in the V100, which is 25.9% higher)."（附錄 A.4）
- 公開 trace／資料集：無外部 trace。程式公開（檔上註腳：MegaStation is available at https://github.com/netlab-wisconsin/MegaStation，文字檔中網址被斷行）。負載來自 Agora 的流量產生器。
- 屬 A–F 哪一類：B（只跑基頻運算核心，RU 由流量產生器以合成通道模擬；無完整 RAN 堆疊、無 AI）。§3 另有 D 類手法的反向用法（合成佔用程式代表「GPU 上的其他工作」，受測者是基頻）。
- 能證明什麼／不能證明什麼：能證明（1）頂會系統論文可接受「只跑基頻核心＋流量產生器模擬 RU」作為 RAN 的 GPU 負載；（2）以忙碌輪詢執行緒或連續 GEMM kernel 佔住 SM，是被接受的「製造 GPU 共用干擾」手法，且有數字：A100／V100 上空閒 SM 低於 20% 時基頻效能明顯下降、佔一半時至多掉 7.3%；（3）GPU 預設 FCFS、公平性差的原句。不能證明：RAN 與 AI 共用時的任何行為（全篇無 AI）；數字是 massive MIMO（128×32）管線，不是 5G NR 4T4R cell；GPU 是 A100／V100 不是 A40；沒有 MPS。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（3103 行全讀，含附錄）

### X5G（arXiv 2406.15935v5；IEEE Transactions on Mobile Computing；txt/t6_x5g.txt）
- 題名／作者（照檔）：X5G: An Open, Programmable, Multi-vendor, End-to-end, Private 5G O-RAN Testbed with NVIDIA ARC and OpenAirInterface／Davide Villa, Imran Khan, Florian Kaltenberger, Nicholas Hedberg, Rúben Soares da Silva, Stefano Maxenti, Leonardo Bonati, Anupa Kelkar, Chris Dick, Eduardo Baena, Josep M. Jornet, Tommaso Melodia, Michele Polese, Dimitrios Koutsonikolas
- 年份與發表狀態（照檔）："This work has been accepted for publication on IEEE Transactions on Mobile Computing."；"arXiv:2406.15935v5 [cs.NI] 12 Sep 2025"；檔上另註 "This is a revised and substantially extended version of [1], which appeared in the Proceedings of the 2nd Workshop on Next-generation Open and Programmable Radio Access Networks (NG-OPERA) 2024."
- 硬體：8 台 Gigabyte E251-U70（"24-core Intel Xeon Gold 6240R CPU and 96 GB of RAM"，各一張 NVIDIA A100＋Mellanox ConnectX-6 Dx）；另有 7 台 Grace Hopper（72 核 Grace CPU、檔上寫 "NVIDIA H100 Tensor Core GPU"、480 GB RAM、BlueField-3、ConnectX-7）"currently being integrated"。RIC 與核心網在 Red Hat OpenShift 叢集（3 台 Dell R740 控制節點＋2 台 Microway worker）；另一台 Dell R750（56 核、256 GB）。CU/DU 以 Docker 容器跑在 RAN 伺服器。
- RAN 部分是什麼：完整 5G SA gNB。DU-low（L1／PHY）＝NVIDIA Aerial SDK，在 GPU 上；DU-high（MAC／RLC）與 CU＝OAI，在 CPU 上；兩者以 SCF FAPI 經 NVIPC 共享記憶體溝通；O-RAN 7.2 前傳接 Foxconn RPQN 4T4R RU（n78、3.75 GHz、100 MHz、30 kHz SCS）；OSC near-RT RIC（"E" release）經 E2；核心網 OAI／Open5GS／Keysight CoreSIM。
- RAN 的負載怎麼產生：真 COTS UE（OnePlus、Sierra EM9191、Samsung S23）over-the-air，iPerf TCP 背壓流量（上下行各 40 秒）、MPEG-DASH 影片串流；另用 Keysight RuSIM 模擬 RU 與最多 25 個 UE（ExcellentRadioConditions 通道模型）。設定一：Gigabyte／A100、2x2 MIMO、DDDSU、至 64-QAM；設定二：GH、4x4 MIMO、DDDDDDSUUU、至 256-QAM；皆 100 MHz。長時間實驗：單 UE 每 10 分鐘隨機在 DL 1 分鐘 UDP 50 Mbps／UL 1 分鐘 UDP 10 Mbps／斷線之間切換，超過 180 小時。單 cell（每 gNB 一 cell）。
- RAN 佔多少資源、怎麼量或怎麼設定：圖 19 與 §5.6——單 cell、GH200、4x4 MIMO、100 MHz、單 UE 的長時間實驗一小時視窗：GPU 利用率「無 UE 連線時約 10%」、「DL 資料流量時約 50%」、「idle 與 UL 期間 35%–40%」；功耗 129–132 W。檔上並寫多 cell 的資源需求不隨 cell 數線性成長、每台 GH 可支撐至 20 cell（引 Fujitsu 新聞稿 [17]，非本篇量測）。量測工具檔上未寫（只稱 "metrics available on the RAN server side"）。A100／Gigabyte 設定下的 GPU 利用率檔上未寫。CPU 面：§1 稱 PHY 的 DSP 在通用 CPU 上 "using about 90% of the available compute"（背景敘述，無量測條件）。
- AI 部分是什麼：實驗中沒有 AI 工作負載與 RAN 同卡。只有 KPM xApp（把指標寫入 InfluxDB）與 ORANSlice 切片 xApp 的任意策略切換示範（"the policy is applied arbitrarily as a proof-of-concept"），跑在另外的 OpenShift 叢集。AI/ML 與 dApp 為展望。
- 共用機制：無（GPU 整卡給 Aerial L1；檔上無 MIG／MPS）。
- 作者描述實驗設定與其限制的逐字原句：
  - "The DU-low is implemented using the NVIDIA Aerial Software Development Kit (SDK) [19] on in-line GPU accelerator cards, whereas DUhigh and CU are implemented by OAI on general-purpose Central Processing Units (CPUs)."（§2.1）
  - "We can see how the utilization (in blue) drops to nearly 10% when no UE is connected, and rises to approximately 50% during DL data traffic, reflecting the system’s computation demand. On the other hand, during idle periods and UL communication, GPU utilization remains stable between 35% and 40%, respectively."（§5.6，圖 19）
  - "It is important to note that these results apply to a single cell, but the resource requirements for multiple cells do not scale linearly. Each GH server can support up to 20 cells [17] while maintaining a high-level of energy efficiency for RAN communications [44]."（§5.6）
  - "showing the resource utilization required to run the NVIDIA ARC gNB with a single cell on a GH200 GPU."（§5.6）
  - "This configuration provides significantly higher computational capabilities compared to the Gigabyte servers, enabling the efficient support of concurrent RAN and AI/ML workloads."（§3，GH 伺服器；為能力敘述，本篇未做並行實驗）
  - "the Digital Signal Processing (DSP) at the Physical (PHY) layer of the stack is a computationally complex element, using about 90% of the available compute when run on general-purpose CPUs"（§1）
  - "Currently the special slot is unused due to limitations in Foxconn radios."（表 1 註，限制）
  - "This is due to a slow MCS selection loop in the OAI L2, which will be improved as part of our future work."（§5.4，限制）
  - "Unlike traditional platforms that rely on CPU-based architectures, which achieve performance parity for standard RAN tasks, it leverages GPUs not only for optimized PHY processing but also as a unified platform for AI/ML workloads."（§6）
- 公開 trace／資料集：本篇未釋出 trace。教學在 OpenRAN Gym 網站（https://openrangym.com/）；X5G 網站 https://x5g.org。
- 屬 A–F 哪一類：A 的「RAN 單獨」基準（真 Aerial＋OAI＋真射頻與真 UE），但沒有 AI 同卡，所以就「RAN 與 AI 共用」而言是 G（無共用；RAN 單獨量測）。
- 能證明什麼／不能證明什麼：能證明——真實 Aerial L1 單 cell（100 MHz、4T4R、GH200）在不同流量狀態下的 GPU 利用率量級（約 10%／35–40%／50%），且「沒有 UE 也有非零佔用、有 DL 流量時升高」這個形狀有同儕審查期刊依據；可作為 C 類（重播佔用）或 D 類（合成佔用）選擇佔用水位的出處。不能證明——A40 上的數字（GH200 的 GPU 與 A40 不同）；利用率是 nvidia 類工具的時間佔比還是 SM 佔比檔上未寫；多 cell 的比例（只有一句「不線性」與引用新聞稿的 20 cell）；RAN 與 AI 並行時的任何干擾。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（TMC 版 3073 行全讀，含參考文獻與作者簡介）。NG-OPERA 2024 前身版（arXiv 2310.17062）已下載為 t6_x5g_ngopera，未讀全文，不引用。

### PACIFISTA（arXiv 2405.04395v4；IEEE Transactions on Mobile Computing；txt/t6_pacifista.txt）——與主題無關，短記
- 題名／作者（照檔）：PACIFISTA: Conflict Evaluation and Management in Open RAN／Pietro Brach del Prever, Salvatore D’Oro, Leonardo Bonati, Michele Polese, Maria Tsampazi, Heiko Lehmann, Tommaso Melodia
- 年份與發表狀態（照檔）："This paper has been accepted for publication on IEEE Transactions on Mobile Computing."；"arXiv:2405.04395v4 [cs.NI] 13 May 2025"
- 一句內容：偵測、評估、緩解 xApp／rApp／dApp 之間「控制參數與 KPM」層面的衝突（direct／parameter／KPM conflict），以 ECDF 距離（K-S、INT）算嚴重度；在 Colosseum＋OpenRAN Gym（SCOPE／ColO-RAN）上，一個軟體基地台、6 個 UE、10 MHz（50 PRB）、Rome 情境、MGEN 產生流量（eMBB 4 Mbps CBR、URLLC 與 mMTC 為 Poisson）。
- 為何不相關：題目中的「衝突／資源」是指無線資源（PRB 配置、排程策略）上的控制決策衝突，不是運算資源佔用。全文沒有任何 CPU／GPU 佔用量測，沒有 RAN 與 AI 共用運算資源的實驗；xApp 內的 DRL agent 是預先訓練好的（取自 [27]），只做推論，且未報告其運算資源。屬 G。
- 可留用的一點（實驗方法，而非資源佔用）：
  - "We leveraged the Multi-Generator (MGEN) [26] tool to serve downlink traffic to the slice UEs as follows: (i) eMBB UEs are served constant bit rate traffic at a rate of 4 Mbps; (ii) URLLC are served Poisson-distributed traffic at an average rate of 89.29 kbps; and (iii) mMTC UEs are served Poissondistributed traffic at an average rate of 44.64 kbps."（§9.1）——這一系列研究（Colosseum／ColO-RAN）的 RAN 流量是合成樣態。
  - "A single benchmark on our prototype generates 1.66 Mbps/gNB of data when serving 6 UEs and storing more than 30 KPMs for each one of them."（§5.1 註 1）——是 KPM 資料量，不是運算佔用。
- 核對：✓全（正文 1–2559 行全讀；參考文獻 2559 行以後只看到第一條，未逐條讀）

### EdgeRIC（USENIX NSDI 2024；取自 https://www.usenix.org/system/files/nsdi24-ko.pdf；txt/t6_edgeric.txt）
- 題名／作者（照檔）：EdgeRIC: Empowering Real-time Intelligent Optimization and Control in NextG Cellular Networks／Woo-Hyun Ko, Ushasi Ghosh, Ujwal Dinesha, Raini Wu, Srinivas Shakkottai, Dinesh Bharadia
- 年份與發表狀態（照檔）："This paper is included in the Proceedings of the 21st USENIX Symposium on Networked Systems Design and Implementation. April 16–18, 2024 • Santa Clara, CA, USA"
- 硬體：兩台伺服器，"Intel Xeon Gold 5218R CPU @ 2.10GHz, 20 cores and Intel i9 CPU @ 2.4GHz, 12 cores, without using GPUs"。RAM、容器編排檔上未寫。射頻：USRP B210／X310。
- RAN 部分是什麼：srsRAN 21.10（全 CPU；PHY-MAC-RLC 在 DU，CU 堆疊內嵌 20 ms 延遲），加上與 DU 同機的即時 RIC（EdgeRIC），以 ZMQ（IPC）的 RT-E2 每 TTI 交換狀態與動作；µApp 做下行 RB 配置權重。
- RAN 的負載怎麼產生：三種——（1）模擬器（srsRAN＋srsUE，ZMQ 虛擬射頻＋GNU Radio 通道）搭配合成 CQI trace；（2）同一模擬器重播作者自己錄的真實 CQI trace（轉盤、車、無人機、室內機器人，各約 8 分鐘、每 TTI 取樣）；（3）over-the-air：X310 基地台＋2 個 B210 UE。流量為 iPerf（負載 30／35 Mbps）與 DASH 影片串流。10 MHz、2.5 GHz、2–4 個 UE（延展性測試另加模擬 UE 至 100）。單一基地台。
- RAN 佔多少資源、怎麼量或怎麼設定：圖 9（Computational Overhead with EdgeRIC）比較「不含／含 EdgeRIC」的 CPU%（縱軸 0–200%），正文只給差值：滿載流量下，含 EdgeRIC 比純 srsRAN 多約 20% CPU 利用率。srsRAN 本身的 CPU% 絕對值正文未寫（只在圖上）。另：10 MHz 下行滿載約 37.5 Mbps 時 RAN↔RIC 往返延遲中位數 100 µs；滿載 RAN 下 CPU 上策略網路前向一次平均 < 100 µs；5–20 UE 時推論 < 400 µs。
- AI 部分是什麼：是「RAN 用的 AI 模型」——PPO 排程策略。推論與 RAN 同機（CPU），每 TTI 一次。訓練在 EdgeRIC emulator module（檔上稱 "cloud-compute-based emulator"）離線進行：每迭代 5,000 個 TTI 樣本、約 100 次迭代（500,000 樣本）、總訓練約十分鐘。檔上沒有「線上訓練與真 RAN 佔用同時出現並量測互相影響」的實驗；near-RT 的 policy adaptation 只在架構圖（圖 4）描述。
- 共用機制：CPU 核心分開（"running on separate CPU cores"），無 GPU、無 MIG／MPS。具體 pinning 設定（哪幾核）檔上未寫。另有保護機制：RAN 以非阻塞方式讀 RIC 訊息，RIC 逾時（"Lazy RIC"）時 RAN 用預設機制。
- 作者描述實驗設定與其限制的逐字原句：
  - "The experimental results that we present in this section were collected on two servers: Intel Xeon Gold 5218R CPU @ 2.10GHz, 20 cores and Intel i9 CPU @ 2.4GHz, 12 cores, without using GPUs."（§5）
  - "EdgeRIC operates in real-time, running on separate CPU cores at the edge compute cluster to ensure low latency without interfering with the O-RAN PHY-MAC microservices."（§4.1）
  - "We see that the difference in CPU utilization is only about 20%, which means that EdgeRIC is fairly lightweight and does not need execessive additional compute resources. Hence, co-locating EdgeRIC at the O-DU level seems quite feasible."（§6.2，圖 9）
  - "Figure 6(d) shows the time taken by EdgeRIC to execute a forward pass of a trained policy network using only CPU, while running a fully loaded RAN. The mean value is less than 100 µs, which implies that TTI-scale execution is straightforward."（§5.1.3）
  - "Training such policies is often hard in a real-world system, where user satisfaction is paramount at all times. Hence, we endow EdgeRIC with a full-stack emulator module for training, which can support user applications over trace-based or synthetic channels."（§4.3）
  - "Factoring in data collection/transfer to the RL agent and time for actor-critic policy updates, total training completes in about ten minutes."（§6.1）
  - "By replaying the CQI traces with a desired number of UEs, algorithmic methods can be compared while maintaining the same endto-end applications and channel conditions."（§7.1.2）
  - "Our demonstrations are with four users, primarily due to the instability with our setup of srsRAN for a larger number of UEs."（§8 Limitations）
  - "Mutliple base-stations: Our work has demonstrated performance improvements for a single base-station."（§8 Limitations）
  - "srsRAN runs on the general-purpose Ubuntu OS, which does not provide real-time guarantees."（§5）
- 公開 trace／資料集：作者自錄的 CQI trace（轉盤／車／無人機／機器人；CQI 每 2 TTI 回報一次），檔上稱程式公開於 https://github.com/ushasigh/EdgeRIC-A-real-time-RIC.git；trace 是否隨程式釋出，檔上未明寫。trace 的內容是通道品質（CQI），不是運算佔用。
- 屬 A–F 哪一類：A（真 srsRAN 與 AI 推論同機，CPU 版）＋F（以分開的 CPU 核心隔離）。訓練不同機同時（離線模擬器），故「訓練與 RAN 共用」部分無。
- 能證明什麼／不能證明什麼：能證明——（1）「RAN 用的 AI 推論與 DU 同機」有 NSDI 論文先例，且作法是分核；（2）同機 RIC 的 CPU 增量約 20%（srsRAN、10 MHz、滿載、2–4 UE）；（3）以「重播自錄 trace＋同一套軟體堆疊」比較演算法是被接受的方法，但重播的是通道 trace 不是佔用 trace；（4）訓練放離線模擬器、理由是真實系統上訓練困難——可引為「線上再訓練與 RAN 同機」是未被處理問題的旁證。不能證明——GPU 上的任何事；RAN 佔用的絕對值；訓練與 RAN 同機時的干擾；多 cell。
- 與本機舊筆記不符之處：未對照。
- 核對：✓全（2353 行全讀，含參考文獻與附錄）

### Janus（ACM MobiCom 2023；取自 https://www.microsoft.com/en-us/research/wp-content/uploads/2022/12/mobicom23-final9.pdf；txt/t6_janus.txt）——與 GPU 共用無關，短記但留資源數字
- 題名／作者（照檔）：Taking 5G RAN Analytics and Control to a New Level／Xenofon Foukas, Bozidar Radunovic, Matthew Balkwill, Zhihua Lai（Microsoft）
- 年份與發表狀態（照檔）："In The 29th Annual International Conference on Mobile Computing and Networking (ACM MobiCom ’23), October 2–6, 2023, Madrid, Spain."
- 一句內容：以 eBPF 把第三方「codelet」（遙測／控制／推論）inline 載入 vCU／vDU，靜態驗證加上 bytecode patching 強制每個 codelet 的執行時間上限；18 個應用。
- 是否涉及資源佔用：有，但只在 CPU 時間預算層面，無 GPU、無 AI 訓練、無 MIG／MPS。
  - 硬體與 RAN："a server equipped with 48 physical cores (Intel Xeon Platinum 8168 @ 2.7GHz) and 196GB of RAM with hyperthreading disabled"；Linux v5.15＋PREEMPT_RT、關 P/C-states、1GB hugepages。RAN＝CapGemini 商用級 5G vRAN（基於 Intel FlexRAN PHY），除 LDPC 外全在 x86；100MHz 4×4 Foxconn RU、OnePlus Nord 手機、3 個 cell、每 cell 最多 1Gbps DL／45Mbps UL（iperf 飽和）。另有 4G OAI 與單執行緒 Janus emulator。
  - RAN 佔用怎麼表示：圖 4b 以「vDU 處理用 CPU 核數（2–4）」對「每 TTI 最大 PHY 處理時間與截止時間」；兩者之差即 codelet 可用的時間預算 200–600 µs；設計目標取 20 µs。Janus 自己佔一核，其餘給 vRAN。
  - 「AI」部分：codelet 內的小模型推論（ARIMA、quantile decision tree、random forest），皆預先訓練；無訓練。18 個 codelet 最差 < 8 µs，全部合計 < eMBB 時槽處理預算的 0.5%。
  - 干擾實驗：故意寫的低效 codelet（中位 51.4 µs、每 TTI 呼叫 14 次，合計 719.6 µs > 600 µs 預算）會讓 vRAN 當掉；打補丁設 5 µs 上限後不再違反截止時間。
- 逐字原句：
  - "Finally, note that Janus requires a single CPU core for all of its functionalities. The rest are allocated to the vRAN functions."（§7.1）
  - "The difference (orange), is the runtime budget for Janus codelets, and it varies from 200 𝜇s to 600 𝜇s."（§7.1，圖 4b）
  - "However, once this codelet is loaded to our end-to-end vRAN deployment unpatched, it crashes the vRAN."（§7.2）
  - "In all setups, the Janus hooks are invoked by affinitized threads and scheduled using the SCHED_FIFO policy, with a scheduling priority of 94."（§7.1）
  - "In the case of vRANs that rely on inline accelerators for the full processing of the physical layer (e.g., Nvidia Aerial [10], Qualcomm [14] and Marvell [12]), Janus cannot be integrated to the physical layer."（§8 限制）
  - "We do not investigate massive MIMO or mmWaves, due to lack of access to such an implementation."（§7.1 註 3，原文 "3We do not..." 之註號略）
- 屬哪一類：A（真 vRAN＋同行程 inline 推論，CPU）但共用的是「同一執行緒的時間預算」，以執行時間上限搶占保護 RAN；不屬 GPU 共用。對本題主要價值＝「同機共用者超時會讓 vRAN 當掉」的實測句，以及 FlexRAN 類 vRAN 的時間預算量級。
- 不能證明：GPU 上的任何事；RAN 的 CPU 利用率百分比（檔上未給）。
- 核對：✓正文全讀（1–1979 行）；參考文獻（1979 行後）未逐條讀。另下載的技術報告版 t6_janus_tr 未讀、不引用。

### Agora（ACM CoNEXT 2020；取自 https://par.nsf.gov/servlets/purl/10320275；txt/t6_agora.txt）——無與其他工作負載共用的實驗，短記
- 題名／作者（照檔）：Agora: Real-time massive MIMO baseband processing in software／Jian Ding, Rahman Doost-Mohammady, Anuj Kalia, Lin Zhong
- 年份與發表狀態（照檔）："In The 16th International Conference on emerging Networking EXperiments and Technologies (CoNEXT ’20), December 1–4, 2020, Barcelona, Spain."
- 一句內容：純 CPU 的 massive MIMO 基頻（FFT、ZF、等化／解調、LDPC；LDPC 用 Intel FlexRAN 函式庫），單台多核伺服器上以 data-parallel 的 manager-worker 排程達成 64×16 MIMO 即時處理。
- 為何只短記：全篇沒有 AI 工作負載、沒有 GPU、沒有與其他工作負載共用資源的實驗；Agora 的核心被隔離、以 real-time process 執行。屬 B（只跑基頻核心＋軟體 IQ 產生器模擬 RRU），無共用 → 就本題為 G。
- 仍可引用的設定與數字（連條件）：
  - 伺服器：四顆 Intel Xeon Gold 6130（各 16 核、2.1 GHz）；另以第二台伺服器跑 DPDK 的 IQ 樣本產生器模擬 RRU。
  - 負載形狀：固定尖峰負載——"Our experiments consider a constant peak load, i.e., all users are always active and all symbols in a frame are in use to carry either pilot or data."（§5）
  - 參數：20 MHz、64-QAM、2048 子載波（1200 個有效）、AWGN 25 dB SNR、LDPC 1/3 碼率 base graph 1、最多 5 次迭代；frame 1–5 ms。
  - 佔用：64×16 MIMO 上行需 26 個 worker 核、下行 21 核（另 2 核網路 I/O）；表 3：26 核、1 ms frame 下各區塊跨核累計時間 FFT 2.45 ms、ZF 1.59 ms、Demod 2.92 ms、Decoding 9.67 ms，合計 16.63 ms／26 ms 預算；資料搬移＋同步佔約 8.9 ms（34%）。真 RRU（Skylark 64 天線、5 MHz、8 個使用者）時只需 7 核。
  - 與「被別的程式干擾」有關的一句："It is worth noting that a proper server conﬁguration is also crucial. For example, as shown in Table 4, without running Agora as a real-time process, its tail latency can suffer signiﬁcantly due to OS context switches."（§6.3.2；表 4：關閉 real-time process 後 99.9th 延遲 4.78 ms，為基準 1.29 ms 的 3.71x）
  - "We ﬁnd that, not surprisingly, LDPC decoding contributes to almost half the total processing time."（§1）
  - "Figure 6 shows that Agora keeps up with the IQ sample rate for 64 × 16 MIMO with 26 worker cores for the uplink, and 21 worker cores for the downlink."（§6.1.1）
- 能證明／不能證明：能證明「基頻核心＋合成 IQ 產生器＋固定尖峰負載」是 B 類的經典做法（MegaStation 即沿用其流量產生器），以及 LDPC 佔基頻約一半運算。不能證明任何共用行為；CPU 數字是 massive MIMO、非 5G NR 完整堆疊。
- 核對：✓正文全讀（1–1937 行）；參考文獻未逐條讀。
- 附：Savannah（MobiCom 2024，"Savannah: Efficient mmWave Baseband Processing with Minimal and Heterogeneous Resources"，取自 https://par.nsf.gov/servlets/purl/10554446，另有 demo 短文 10572071）已下載為 t6_savannah_full／t6_savannah，任務為「Agora 或 Savannah」擇一，本次未讀、不引用（✗未讀）。

### （第 7 項新增 1）Real-Time dApps for AI-RAN（arXiv 2609.07805v1；txt/t6_dapps_rt.txt）
- 題名／作者（照檔）：Real-Time dApps for AI-RAN: Measured Interface Requirements for Inline PHY and Slot-Level Control／Timothy O’Shea, Matthew Pennybacker, Andriy Kharchenko（DeepSig Inc.）
- 年份與發表狀態（照檔）："arXiv:2609.07805v1 [cs.NI] 7 Sep 2026"；首頁註 "Preview version. This paper accompanies a preview release of the platform and its benchmark suite and will receive updates"——預印本／預覽版，檔上未印會議或期刊。
- 硬體："All rows were measured on one NVIDIA DGX Spark (GB10, 20-core Arm host, coherent CPU–GPU memory)"；USRP B210。
- RAN 部分：OCUDU DU（GPU 加速 PHY，PUSCH lane 用 CUDA stream）；真的 over-the-air n78 cell，51 PRB、30 kHz TDD、3 個真 UE。
- RAN 負載怎麼產生：不是 trace、不是合成器——直接讓「已發布的 OCUDU cell 上線」當作干擾條件（contention），與「主機閒置」（quiet）對照。量測程式 pin 在 DU 不用的 6 個核上。UE 流量型態檔上未描述。
- RAN 佔多少資源：檔上未給 GPU 利用率／記憶體／CPU 百分比；只給「DU 上線後各介面延遲尾端變化」。DU 用 20 核中的 14 核是由「六核 DU 不用」反推，檔上未直接寫 DU 核數（不引用為數字）。
- AI 部分：全部是推論類 dApp（neural receiver／equalizer／channel estimator、排程 intents、頻譜感測、SRS-ISAC）；無訓練。重點是介面成本，不是模型本身。
- 共用機制：Class A＝dApp 以 shared object 載入 DU 行程、把 kernel 排入 PHY 自己的 CUDA stream（同行程同 stream，逾時則退回傳統 stage）；Class C supervised＝另一行程經 CUDA-IPC pool；無 MPS／MIG／時間切片的討論或比較。
- 關鍵數字（表 II，µs，quiet → contention）：直接 ABI 呼叫 P99.9 0.29 → 5.22；同一請求走 SCTP loopback P99.9 16 → 181；ring producer 68 KB P99.9 2.34 → 167；consumer wake P99.9 99 → 1.62 ms；Class A GPU-resident inline 1.47 MB grid（floor）P50 58 → 13、P99.9 119 → 801（此列數值由 pdftotext 的錯位表格重組，建議對照 PDF 表 II 再引用）。ZeroMQ ipc 在 DU 上線時 P99.9 787 µs。
- 逐字原句：
  - "under two conditions: quiet, with the host otherwise idle, and contention, with the released OCUDU cell on the air on the same host and sharing its GPU."（§V-A）
  - "Benchmarks ran pinned to the six cores the DU does not use, with memory locked, a 10 % warmup, and raw nearest-rank percentiles with no tail trimming"（§V-A）
  - "It is that a bounded contract is defined by its tail under the load the DU itself creates, and the tail of any path with a wake in it is then set by the kernel and by whatever else the DU runs."（§V-D）
  - "because the bench cores then also carry DU worker threads and enter deep idle states between slots."（§V-C）
  - "The DU-on-air condition is one cell at 51 PRB with three UEs, and the benchmarks ran on six cores the DU does not use. That is a light load and a generous placement"（§VIII 限制）
  - "The contention figures are therefore a floor for the cost of a boundary, not an estimate of it."（§VIII 限制）
  - "All measurements come from one host, an NVIDIA DGX Spark with a GB10 GPU and coherent CPU–GPU memory."（§VIII 限制）
  - 引用他人："the CPU rather than the GPU saturates first, and about one core per dApp must be provisioned to keep a 10 ms loop."（§II，轉述 Boeira et al. [7]，非本文量測）
- 公開 trace："the suite, corpus, and raw traces are public in the study repository [10]"（檔上自述；本次未去核對 repository 是否可取得）。
- 屬哪一類：A（真 RAN 堆疊上線、與量測程式／dApp 同機同 GPU）；其中 benchmark 用 CPU pinning 與 DU 分核（F 的成分）。被量的是「RAN 對同機其他程式的延遲干擾」，方向為 RAN → 共存者，而非共存者 → RAN。
- 能證明：真 RAN 上線這個條件本身就足以把同機其他行程的尾端延遲拉高一到兩個數量級（中位數幾乎不動）；「閒置主機量到的數字不代表 RAN 運作時的數字」有實測支持。
- 不能證明：RAN 的 GPU 佔用量；AI 訓練與 RAN 共用；重負載（僅 1 cell、51 PRB、3 UE，作者自稱 light load）；PCIe 獨立 GPU（僅統一記憶體的 GB10）。
- 核對：✓正文全讀（1–1383 行）；參考文獻與 Appendix（1383 行後）未逐條讀。

（上一篇 2609.07805 的引文註：該 PDF 為雙欄且 pdftotext 把左右欄逐行交錯，§V-A、§V-C、§V-D 的五句在 quotes.json 內改以「單行片段」登錄以便機器比對；句子本身已人工由交錯行重組，引用前建議對照 PDF。）

### （第 7 項新增 2）GPU-Resident CUDA Acceleration for OCUDU 5G PHY（arXiv 2608.04338v1；txt/t6_ocudu_gpu.txt）
- 題名／作者（照檔）：GPU-Resident CUDA Acceleration for OCUDU 5G PHY and O-RAN Fronthaul: Architecture and Preliminary Performance／Matthew Pennybacker, Wan Liu, Andriy Kharchenko, Timothy O’Shea（DeepSig, Inc.）
- 年份與發表狀態（照檔）："arXiv:2608.04338v1 [eess.SP] 5 Aug 2026"；檔上未印會議或期刊 → 預印本。
- 硬體：NVIDIA DGX Spark，GB10 GPU（統一記憶體），aarch64 ARM（Cortex-X925＋Cortex-A725）。無離散 GPU 的實測。
- RAN 部分：OCUDU（srsRAN Project 血統）gNB，PDSCH／PUSCH／SRS／PRACH／split-8 低層 PHY／O-FH 壓縮搬上 CUDA；PUCCH 仍在 CPU。
- RAN 負載怎麼產生：(1) 各區塊 microbenchmark（產生的 transport block，qam256 MCS 27，200 次）；(2) 整個 gNB＋內建 dummy RU 的多 sector 壓測——合成 RU 提供時槽節拍，每 cell 一個連線 UE、full-buffer、MCS 27、test-mode auto-ACK；不含 RF、split-8 OFDM、O-FH。非 trace。
- RAN 佔多少資源（表 I，100 MHz、30 kHz SCS、GB10；CPU＝主機 busy、GPU＝device util，avg/max；表格由 pdftotext 直欄重組，下列各點均有正文句佐證者才列）：
  - 4T4R：6 個 sector（8.4 Gb/s DL 合計）GPU 平均 21%、峰值 30%，主機 CPU 平均 50%。（表列 1 sector：CPU 23.2/27.2%、GPU 5.0/6.0%、RSS 6.2 GB——此列僅由表重組，無正文佐證）
  - 1T1R：9 個 sector（3.63 Gb/s DL 合計）CPU 約 49%、GPU 峰值約 69%；12 個 sector 單次觀測 GPU 峰值 83%。（表列 1 sector：CPU 21.3/25.6%、GPU 10.4/12.0%、RSS 5.6 GB——僅由表重組）
  - 單一 PUSCH（100 MHz 4 層）GPU 平均 586.8 µs，其中 LDPC 解碼 377.6 µs。
  - 注意：這些是「滿載 full-buffer 單 UE」的佔用，且作者說 CPU/GPU 欄只能在同一配方區塊內比較。
- AI 部分：無。全篇沒有任何 AI 工作負載實際執行；AI-RAN 只出現在動機與展望（「讓模型在同一顆加速器上與基頻 kernel 並排」）。
- 共用機制：無（未做共用）。唯一的「共用」觀察是自家 benchmark 與 gNB 搶 CPU 核的後果（見下句）。
- 逐字原句：
  - "It holds the MCS-27 buffer ceiling of 1400 Mb/s DL and 102 Mb/s UL on every cell through six sectors (8.4 Gb/s aggregate DL) with RU DL-late at or below 0.004% on every row and device utilization peaking at only 30%."（§VI-B）
  - "The 50% host CPU average at six sectors—against a 21% GPU average—shows that this topology is bounded by host-side slot orchestration rather than by the accelerator."（§VI-B）
  - "Microbench latency runs and dummy-RU campaigns were never executed concurrently: the gNB main pool and the benchmark CPU set overlap, and sharing them produces dead cells and inflated RU-late counters that mimic a scaling limit."（Appendix A）
  - "This is an idealized resource-grid-boundary stress test: it excludes RF, split-8 OFDM, split-7.2 packet handling, and OFH compression"（§VI-B）
  - "because the campaign runner retries a point until it validates, a fault this intermittent makes a clean row partly a selection over attempts rather than evidence of a steady state"（§VI-B，作者自述限制）
  - "the tables characterize latency of the benchmark binaries rather than establishing performance limits or full system throughput."（§VI-A）
  - "The remaining work is to cut PUSCH LDPC and narrow-PDSCH fixed cost, close PUCCH and deeper fronthaul packet residency, and expose GPU-resident tensors to AI-RAN applications without compromising real-time L1 scheduling."（§IX）
- 公開 trace：無 trace；程式在 OCUDU hardware-acceleration working-group repository 的 wg/nvcuda_accel_01 分支（檔上自述，本次未核對）。
- 屬哪一類：G（無共用）；RAN 端為「完整 gNB＋合成 RU」的單獨量測，可當作 A 類工作的 RAN 佔用基線來源。
- 能證明：一顆整合式 GPU 上 GPU 化 gNB 的 device util 隨 sector 數的量級（4T4R 六 sector 仍只到 30% 峰值），且瓶頸在主機端 CPU 排程而非 GPU；同機另一個吃 CPU 的程式若與 gNB 主池重疊會造成 dead cell。
- 不能證明：與 AI 共用時的任何行為；離散 GPU（如 A40）上的佔用；真實流量下的佔用（full-buffer 單 UE）；數字的穩態代表性（作者自承有重試選擇偏差）。
- 核對：✓正文＋Appendix 全讀（1–1386 行）；參考文獻未逐條讀。

### （第 7 項新增 3）XAI-on-RAN（arXiv 2511.17514v1；txt/t6_xai_on_ran.txt）
- 題名／作者（照檔）：XAI-on-RAN: Explainable, AI-native, and GPU-Accelerated RAN Towards 6G／Osman Tugay Basaran, Falko Dressler（TU Berlin）
- 年份與發表狀態（照檔）："arXiv:2511.17514v1 [cs.NI] 7 Oct 2025"；頁尾 "39th Conference on Neural Information Processing Systems (NeurIPS 2025) Workshop: AI and ML for Next-Generation Wireless Communications and Networking (AI4NextG)."——workshop 論文（正文 6 頁）。與本組已有的 Basaran ICC 2025（其引用 [10] 的前作測試床）是不同篇。
- 硬體：圖 1 標示 "CU/DU NVIDIA COTS Gigabyte E251-U70 Servers with A100 GPUs"、O-RU Foxconn RPQN7801（4T4R）、Dell S5248F-ON 交換器；CPU 型號、GPU 張數、頻寬檔上未寫。
- RAN 部分：OAI gNB，DU 的 high-PHY／low-PHY 以 NVIDIA Aerial 跑在 GPU，split 7.2；O-RAN SC RIC（E-release）上跑 TP（流量預測 LSTM）、KPM、xAI-Native 三個 xApp。cell 數檔上未寫（圖上僅一個 RU）。
- RAN 負載怎麼產生：一支 COTS UE 放在遙控機器人上，OTA；"The traffic is a periodic burst pattern"——產生工具、速率、週期檔上均未寫。非 trace 重播。
- RAN 佔多少資源：檔上沒有 RAN 單獨的 GPU 佔用。只有表 2 的「GPU Utilization (%)」：Non-XAI 基線約 63、Attention only 約 70、Attention+IG 約 73、SHAP 約 86（SHAP 為離線計時後推估，未在線上跑）。63% 的構成（RAN L1 佔多少、LSTM 佔多少）、量測工具與取樣窗檔上未說明，只寫「during the inference window」。
- AI 部分：推論（LSTM 流量預測，單次約 5 ms）＋解釋計算（attention 0.6 ms、IG k=5 2.8 ms、SHAP m=16 約 15 ms）；訓練為離線："The TP model was trained on sample traces offline"。
- 共用機制：檔上只宣稱同一張 A100，未說明任何隔離／共用機制（無 MPS、MIG、時間切片、優先權的字樣）；也沒有量測 XAI 對 RAN（L1 時槽、BLER、吞吐）的影響。
- 逐字原句：
  - "Our xAI-Native runs on the same NVIDIA A100 GPU that handles L1/L2 processing and AI tasks, ensuring low-latency operation."（§1）
  - "GPU utilization during the inference window was around 63% (the rest is idle or waiting for next subframe)."（§4.2）
  - "GPU utilization ticked up slightly, reflecting that we fill some idle gap with XAI work."（§4.2）
  - "SHAP explainer, even with m = 16 samples, incurred an estimated 15 ms extra (we did not run it in the live loop, but timed it offline on similar inputs)."（§4.2）
  - "GPU utilization was projected 86%; the remainder 14% idle is mainly due to waiting for next subframe."（§4.2）
  - "The traffic is a periodic burst pattern, which the TP xApp tries to predict (somewhat akin to a moving average predictor)."（§4）
- 公開 trace：檔上未提供。
- 屬哪一類：A（自稱真 Aerial L1 與 AI xApp 同機同卡），但共用機制未述、RAN 側影響未量 → 證據強度低。
- 能證明：有人把「RAN L1＋xApp 推論同一張 A100」寫成實驗設定並報了一個合計 GPU 利用率量級（63–73%）。
- 不能證明：RAN 自己佔多少；AI 是否干擾 RAN；利用率數字的可重現性（工具、取樣、頻寬、cell 數均缺；SHAP 列為推估）；訓練共用。全篇無「限制」一節。
- 核對：✓全讀（1–642 行，含參考文獻）。

### （第 7 項新增 4）BRAIN（arXiv 2602.14033v1；txt/t6_brain.txt）——就資源共用而言無可用內容，短記
- 題名／作者（照檔）：BRAIN: Bayesian Reasoning via Active Inference for Agentic and Embodied Intelligence in Mobile Networks／Osman Tugay Basaran, Martin Maier, Falko Dressler
- 年份與發表狀態（照檔）："arXiv:2602.14033v1 [cs.IT] 15 Feb 2026"；文內自述 "This work is a detailed and expanded version of a workshop paper currently under review."；檔上未印期刊／會議 → 預印本。
- 一句內容：把 active inference 代理人做成 O-RAN near-RT RIC 的切片資源 xApp（PRB 比例＋排程器選擇，控制間隔 20 ms），與 DQN／A2C／REINFORCE／PPO／SAC 及啟發式比較。
- 測試床（照檔）：NVIDIA ARC＋Aerial SDK，O-DU Low（L1）在 NVIDIA GPU、O-DU High/CU 用 OAI 在 x86；Foxconn O-RU、n78、100 MHz（273 PRB、30 kHz）、DDDSU；單一 cell、兩個 UE（Sierra Wireless EM9191＋OAI nrUE）、三種切片。GPU 型號、CPU 型號檔上未寫。
- 為何不相關／只短記：全篇沒有任何 GPU／CPU 佔用數字，也沒有說 xApp（含線上訓練）跑在哪張卡、是否與 L1 同卡同機；無共用機制、無干擾量測。以關鍵字（gpu、utiliz、A100、same、co-locat）檢索全文，GPU 只出現在測試床描述。
- 對本題唯一可記的一點：AI 端是「線上訓練」而非只有推論——"We train each agent through direct interaction with our RAN testbed in an online learning fashion (agentic xApps continuously updates its policy as it receives new observations and rewards)."（§V-C）；規模小："a 5-layer fully-connected neural network with ∼30 neurons per layer"；每個代理人約 10^5 次互動、"several hours of network time at a 20 ms control interval"。流量："one UE carries a video stream on eMBB and a realtime control flow on URLLC via separate PDU sessions, while the other carries sporadic IoT telemetry on mMTC"——產生工具與速率未寫（圖 7a eMBB 吞吐橫軸僅約 3–4.4 Mbps）。
- 屬哪一類：無法判定是否共用（檔上未述）→ 就本題記為 G／未述；不可引為「RAN 與訓練同卡」的證據。
- 核對：✓正文全讀（1–1587 行）；參考文獻未逐條讀。

### （第 7 項新增 5）When Does a Neural Receiver Help?（下載自 arXiv 2605.26157；txt/t6_nrx_drift.txt）——與主題無關，短記
- 題名／作者（照檔）：When Does a Neural Receiver Help? Calibration-Drift Benchmarking and Detect-and-Rollback for 5G/6G NR Uplink／Ayman Elnashar
- 年份與發表狀態：文字檔上未印 arXiv 戳記、年份、會議或期刊（僅由下載網址知為 arXiv 2605.26157）→ 視為預印本，發表狀態檔上未載。
- 一句內容：以 MathWorks 公開的 DeepRx_2M 神經接收機對 MMSE 做 16 情境漂移基準，並提出「神經與傳統接收機並行、每時槽偵測後回退」的架構。
- 為何不相關：全為 MATLAB 鏈路層模擬（"All experiments use MATLAB R2025b with the 5G Toolbox and Deep Learning Toolbox."），沒有 RAN 堆疊、沒有與其他工作負載共用 GPU；GPU 只用來量單一元件延遲（Quadro RTX 6000）。屬 G。
- 唯一可留的數字（非共用）：26 PRB、SIMO 1×2、15 kHz；DeepRx_2M（1.23 M 參數）前向一次在 RTX 6000 上 24.10 ms、M3 Ultra CPU 上 72.10 ms，作者自述 "is still well above the 1 ms 5G slot budget at 15 kHz subcarrier spacing"；"Production AI-RAN deployment of the entire pipeline is left to future work."
- 核對：✓全讀（1–1367 行，含參考文獻與作者簡介）。

### 未完整讀／未讀清單
- ✗ KOALA（SSRN abstract 7642217）：試過 https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=7642217 ，回傳的是 HTML「Content Blocked」頁面而非 PDF（存成 pdf/t6_koala.pdf，實為 HTML）；未取得全文，未讀，本檔不對其內容作任何陳述。
- ✗ X5G 的另一版本（arXiv 2310.17062，pdf/t6_x5g_ngopera.pdf）：已下載、未讀、未引用。
- ✗ Janus 技術報告版（pdf/t6_janus_tr.pdf）：已下載、未讀、未引用；Janus 一節只依 MobiCom'23 版。
- ✗ Savannah（MobiCom 2024 全文 t6_savannah_full、demo 短文 t6_savannah）：已下載、未讀；任務第 6 項為「Agora 或 Savannah」，本次只讀 Agora。因此「Savannah 是否有與其他工作負載共用的實驗」本次未查。
- ◐ 參考文獻清單未逐條讀：Janus、Agora、dApps（2609.07805，另含 Appendix 用例表）、OCUDU（2608.04338）、BRAIN（2602.14033）；其餘各篇如各節「核對」所載。
- ◐ 由 pdftotext 重組的表格數字（2609.07805 表 II、2608.04338 表 I 的逐列值）已在各節標明，引用前應對 PDF。

### 跨篇小結（僅就本檔讀到的範圍）
- 把「真 RAN 堆疊」與其他運算放在同機同 GPU 並實際量到干擾方向的，本次只有 2609.07805（RAN 上線 → 同機其他行程尾端延遲放大；輕載 1 cell／51 PRB／3 UE；GB10 統一記憶體）。XAI-on-RAN 自稱同一張 A100 但未述機制、未量 RAN 側。
- 給得出「RAN 單獨佔多少 GPU」且附條件的：X5G（GH200，單 cell 100 MHz 4×4）與 2608.04338（GB10，full-buffer dummy RU，多 sector）。兩者都不是 A40 類離散資料中心 GPU 與 AI 並跑的數字。
- 以合成程式佔住 GPU 資源來模擬「別人的負載」的，本次只有 MegaStation（佔 SM 的背景工作，D 類手法用在基頻側）。
- AI 端為訓練且與 RAN 同卡的實驗，本次讀到的範圍內未見（BRAIN 有線上訓練但未述是否同卡；EdgeRIC 訓練在離線模擬器）。
- MPS／MIG 百分比作為 RAN 與 AI 切分手段的實測，本次這 11 篇讀到的範圍內未見。
