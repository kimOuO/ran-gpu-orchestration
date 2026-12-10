# 查證 1127：別篇有沒有報告原量結果、誰用 Aerial 滿載測試向量、Madrid 資料的錄製日期與防疫期間

時間：2026-11-27 20:25–20:40（CST，`date` 實測）。只讀文件與網路，沒有用 GPU、docker、sudo，沒有改任何既有檔案（只新增本檔）。CPU 計算都加了 `nice -n 19`，記憶體上限用 `ulimit -v 8000000`。CPU 時段：20:29:37–20:29:55 算各站日期；約 20:31 抽樣 parquet 列組。
標記：✓＝本次打開原文讀到，註明節次與讀了多少；◐＝出自本機筆記、只讀了部分，或是我的推論；✗＝找不到。
原文來源：Beaver（arXiv 2610.02522v1）、Weaver（arXiv 2609.35276v1）、Villa 等（arXiv 2512.06493v3）、CloudRIC（MobiCom'24）、Concordia（SIGCOMM'21）、Madrid 資料集論文（WiNTECH'23）。PDF 都是本 session 先前下載到暫存區的檔案，再用 `pdftotext` 轉成文字。本次先對全文做關鍵字檢索，再逐段讀命中的段落。
暫存程式：`/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/q1127b/dates.py`（只讀資料，沒有寫進專案）。

---

## 〇、總表

### Q1　各篇有沒有報告「原始量（不放大）」的結果

| 論文 | 放大或複製的做法（原文） | 有沒有原量的結果 | 標記 |
|---|---|---|---|
| Beaver | Madrid：單站 → "replicate the resulting workload across 16 cells"；TRACTOR："Assuming full PRB utilization … across four cells"（§6.2） | **沒有**。Madrid 和 TRACTOR 都只跑 16 個 cell、各 30 秒（Fig. 11）。沒有 c＝1，也沒有其他 c | ✓（全文檢索，加上逐段讀 §3.1、§5、§6.1–6.2、附錄 A–B） |
| Weaver | Madrid 六站："we replay a large-scale production traffic trace from six urban and suburban […] [52]"（§3.2）。**全文沒有任何放大流量的敘述** | **只有原量**。而且 Madrid 只用在 §3.2 的機會分析（Fig. 3）和 §4 的 Fig. 4a；§7 評估改用 TRACTOR，以及依 L40S SM 數縮放的 SM 保留量 trace | ✓（全文檢索 "[52]"、"scal"、"amplif"；§3.2 整段讀） |
| CloudRIC | "amplifying our traces by factors of 4, 8, and so forth"（§3） | **有，×1 有正式報告**：Fig. 11（"For “x1”-generated workloads, the HA utilization is below 12%"）、§3.2.1、Table 3 的 x1 欄、Fig. 20、Fig. 22 | ✓（§3、§3.2.1、§3.3、§6.1–6.2 相關段） |
| Concordia | 評估段的流量是 "scaled up … (i.e., > ×10 increase in the aggregate traffic of each cell)"（§6） | **評估段沒有**。原始 LTE trace 只出現在 §2.2 的特性描述（Fig. 3，劍橋 3 個 cell）。評估段只在放大後的量上掃描負載，從 "low cell traffic loads" 到 "max allowed average load"（§6.1、Fig. 8） | ✓（§2.2、§6 開頭、§6.1 整段）；Fig. 8 橫軸的確切刻度 ◐ |

**CloudRIC 談成長的原句（§3）✓**：
> "To emulate higher network demands, we generated additional profiles by amplifying our traces by factors of 4, 8, and so forth, denoted as "x4", "x8", etc. in Fig. 5. With the mobile traffic CAGR pegged between 25-30% [16], these multipliers enable us to project expected workloads up to 2030, all the while preserving the genuine dynamics of real users."

其中 [16] 是 "Ericsson. 2022. Mobility Report. White Paper (June 2022)."

### Q2　誰把 Aerial 滿載測試向量複製到 N 個 cell，當作壓力或上限負載

| 來源 | 做法 | 用途 | 標記 |
|---|---|---|---|
| **Beaver** | 上行 tv-21（運算最重）、tv-28（記憶體最重），都是 273 PRB、4 層；"The benchmark replays this slot and replicates it across cells"（附錄 A）。cell 數：§3.1 掃到 40；Fig. 8 用 14；Fig. 9 用 16；§6.2 端到端用 13；剖析時 C∈{6,…,26}；下行 TVnr_3942 複製到 52 個 cell | 明寫是壓力測試："they provide conservative stress tests for Beaver"（§5） | ✓ |
| **Villa 等（arXiv 2512.06493）** | "We connect up to 10 cells of 100 MHz with 4 Rx antennas to one E3 Agent, using an RU emulator with the Aerial test vectors of a fully loaded cell."（§4.3 Scalability） | 用來量 dApp／E3 代理隨 cell 數增加的延遲擴展性。**不是** GPU 共用的壓力測試 | ✓ |
| Eunoia | TestMAC＋RU emulator，"supporting up to 27 concurrent cells"；"scaled-up UE numbers and traffic load"（§4） | 多 cell 的排程評估。**沒有寫用的是滿載測試向量** | ✓（相關段）；是否滿載 ✗ |
| NVIDIA Aerial Multicell Capacity（廠商文件） | peak／average cell 樣式；"steady-state traffic mode" | 廠商標的容量 | ◐（前一份查證已讀 25-1 頁，本次沒有重開） |
| C2AIR | 引用 Aerial 產品簡介的 "12 average-load or 6 peak-load … cells on one A100X"，**沒有跑測試向量** | 容量換算 | ◐（筆記） |
| Weaver、CloudRIC、Concordia | 不用 Aerial 測試向量（分別用 OAI、FlexRAN、FlexRAN） | — | ✓ |

本次網路檢索沒有找到 Beaver 以外、把 Aerial 滿載測試向量複製到 N 個 cell 當 GPU 共用壓力上限的論文 ✗。

### Q3　Madrid 錄製日期與西班牙防疫期間（日期以 Europe/Madrid 當地時間計）

| 站（論文編號） | 本機毫秒檔實際日期（已濾掉壞時間戳） | 落在哪個期間 | 我們選的窗 |
|---|---|---|---|
| I-796（BS1，2020） | 06-13～06-15、06-17～06-19、06-21～06-25 | 06-13～06-20：第一次緊急狀態，馬德里第 2 階段；06-21 起緊急狀態結束 | 調整中位時 06-17（**第 2 階段**）；調整忙時 06-22、評估 06-23／06-25（緊急狀態之後） |
| I-1815（BS2，2020） | **03-12～03-27**、05-09～05-15、05-23～05-29 | 03-12、03-13 在緊急狀態之前；03-14～03-27 是**全面居家限制**；5 月 9–24 日馬德里還沒進第 1 階段；05-25 起第 1 階段 | 調整 05-11／05-12／05-13（第 1 階段之前）、05-25（第 1 階段）；評估 05-26～05-29（**第 1 階段**） |
| I-2650（BS3，2020） | **03-28～04-12**、04-18～04-19、05-16～05-23 | 3–4 月是全面居家限制；5 月是第 1 階段之前 | 調整 05-19、評估 05-20（第 1 階段之前） |
| II-816（BS4，2021） | 03-25～03-30、04-05～04-12 | 第二次緊急狀態（2020-10-25～2021-05-09）；**03-26～04-09 馬德里自治區對外封閉** | **Beaver 四個窗全部在封閉期內**：03-26、04-06、04-09（評估忙時與中位時） |
| II-1835（BS5，2021） | 04-06～04-09、04-12～04-22 | 第二次緊急狀態；04-06～04-09 在封閉期內 | 調整 04-07、04-08（封閉期）、04-13、04-14；評估 04-15～04-21（只在緊急狀態內） |
| II-2650（BS6，2021） | 03-17～04-06 | 第二次緊急狀態；03-17～03-21 與 03-26～04-06 在封閉期內 | 調整 03-18（封閉期）、03-22～03-25；評估 03-26、03-29、03-30、03-31、04-05（**全部在封閉期**） |

**一句話**：
- **本機資料沒有任何一天是「正常時期」**。2020 年的資料除了 I-1815 的 03-12、03-13 兩天，全部落在第一次緊急狀態內，或是剛結束的那幾天。2021 年的資料全部落在第二次緊急狀態內。
- **我們選的評估窗**：Zone I 的 I-1815、I-2650 落在緊急狀態內（第 1 階段或之前）；I-796 落在緊急狀態結束之後。Zone II 全部落在第二次緊急狀態內；**Beaver 站（II-816）的評估窗與調整窗都在 2021 年復活節的對外封閉期內**。
- 資料集論文與倉庫 README 都只寫年份（2020／2021），**沒有寫錄製日期，也沒有提到 COVID** ✓。

---

## 一、Q1 細節

### 1.1 Beaver ✓
- §6.2（整段讀）："We replay two public traces that capture complementary sources of variation. The Madrid dataset records millisecond-granularity traffic from a commercial base station [6]. We select the single base station trace and map its traffic intensity to vRAN demand, and replicate the resulting workload across 16 cells. The O-RAN TRACTOR dataset records the time-varying MCS observed by four user devices [9]. Assuming full PRB utilization, we replicate each device's MCS trace across four cells, yielding a 16-cell workload in which temporal variation is driven by the measured MCS changes."
- 結果只有 16 個 cell、30 秒："Across both 30-second trace replays, Beaver incurs no deadline misses, whereas GC only misses the deadline for 37%–51% of the slots."（§6.2）
- Fig. 2(a) 的說明："Slot-varying vRAN uplink demand from a public cellular trace and the corresponding SM allocation selected by Beaver." 沒有寫 cell 數，也沒有寫是不是原量 ◐。
- **結論**：Beaver 沒有報告 Madrid 單一 cell（c＝1）或不複製的結果；TRACTOR 段本來就假設 PRB 全用。全文檢索 "replicat"、"original"、"scal"，都沒有找到原量的對照 ✓。

### 1.2 Weaver ✓
- §3.2（整段讀）："we replay a large-scale production traffic trace from six urban and suburban […] [52] using a modified version of the OpenAirInterface (OAI) phy-test tool [34]."（[…] 是本檔省略的字，[52] 是 Fernández Pérez 等）
- 它看的是原量下的閒置空間："even at the busiest site during peak demand, roughly 85% of SM capacity remains available (Fig. 3b)"；"sites peak at different times of day, so simultaneous peak load across sites is rare (Fig. 3a)."
- Fig. 3a 的縱軸是 "Normalized Traffic (% of global peak)"。這是畫圖時的正規化，不是把負載放大 ◐。
- [52] 在全文只出現在 §3.1 開頭、§3.2、§4（Fig. 4a："Bursty RAN traffic [52] causes frequent fluctuations in SM demand"）。§7 評估用的是 TRACTOR（"We replay two four-UE TRACTOR 5G scenarios … in OAI RFSIM for 600 s"），以及 "SM-reservation traces from §7.1.1, rescaled to the L40S SM count"。縮放的是 SM 數，不是流量 ✓。
- 設定（附錄 D.1.1）：40 MHz、106 PRB、DDDDDDDSUU、DGX Spark 48 SM ✓。
- **結論**：Weaver 只用原量；沒有放大版本可以對照。

### 1.3 CloudRIC ✓
- 原量的特性（§3）："The “x1” curves in Fig. 5 … show a median and 99th percentile UE buffer of 2 Kb and 78 Kb, respectively. Moreover, Fig. 6 indicates that the median and 99th percentile of active UEs in one TTI is only 1 and 6, respectively."
- 資料來源（§3）："several (sub)urban cells in Madrid, Spain (Vodafone, April 2021), in Frankfurt, Germany (DT, Dec. 2022), and in Boston, US (T-Mobile, May 2023)"。**這是 CloudRIC 自己用 Falcon 錄的，不是 Fernández Pérez 的資料集** ◐。
- ×1 的結果：
  - Fig. 8（§3.1）："We evaluate both processors for different loads by varying the profile of the active UEs as explained before (“x1”, “x2”, and so on)."
  - §3.2.1："100% of the TBs observed in the “x1” UE profile fall within this range."
  - Fig. 11（§3.3）："For “x1”-generated workloads, the HA utilization is below 12% even with 10 concurrently active UEs. In fact, 10 “Max” UEs concurrently active every TTI—or 85 “x4” UEs … would be required to saturate the HA."
  - Table 3（§6.1）：99.999 百分位延遲，各欄是 "x1 x4 x8 x16 x32 x64 x128 Max"；D＝3 ms 時 x1 為 0.79 ms。
  - §6.2.2："100% of the workload is assigned to the CPU pool to save energy in the case of “x1” UEs"；"over 50% energy cost savings with just a single CPU core in presence of low-load “x1” UEs."
  - 但 §6.1 的訓練收斂（Fig. 18）只用 "x4", "x32", and "Max" UEs … to assess low, medium, and high workloads"，也就是說，它的「低負載」是從 x4 起算。
- **結論**：CloudRIC 是四篇裡唯一把 ×1 和放大版本並列報告的。它用 ×1 說明「真實負載下加速器使用率很低」，用 ×4 以上說明未來的需求。

### 1.4 Concordia ✓
- 原量只出現在 §2.2：「a 10s snippet of an 1 hour uplink traffic trace captured during rush hour (around 12pm) from three neighboring LTE cells in the area around the central train station of Cambridge UK … a single cell is completely idle 75% of the TTI slots. If a vRAN pool aggregates 3 cells, it is only idle 20% of the TTI slots, but still mostly processes short packets and a median transfer size per slot is 0.2KB, which is 10× less than the 95th percentile."
- 評估段（§6 開頭）："As real-world 5G deployments are still at an early stage, we do not have access to realistic traffic patterns from real 5G cells and therefore we rely on emulated traces. … The traces are based on the traffic fluctuation patterns of the LTE traces presented in Section 2.2, but with a volume of traffic that is scaled up to match that expected from 5G deployments (i.e., > ×10 increase in the aggregate traffic of each cell)."
- 低負載與最大負載（§6.1）："We vary the traffic load up to the peak traffic listed in Table 2 for different cell configurations … Concordia can reclaim more than 70% of the CPU cores for low cell traffic loads both for 20MHz and 100MHz cell configurations. The percentage drops to 0% and 38% correspondingly for cells operating at the max allowed average load."
- **結論**：Concordia 的「低負載」是放大 >×10 之後再調低的負載百分比，不是原始 LTE 的量。原始 LTE 只當動機。舊筆記寫的 Fig. 8 橫軸「5%–100%」，這次沒有從圖上核對 ◐。

### 1.5 對我們的意涵 ◐
- 「原量和放大版本並列」只有 CloudRIC 這個先例（×1 與 ×4…×128、Max 一起報告）。Beaver 和 Concordia 只報告放大後的結果；Weaver 只報告原量。
- 所以論文如果同時報告「Madrid 原量（很輕）」和「放大或滿載」兩種負載，可以寫成 "following CloudRIC, we report both the unscaled trace (×1) and amplified profiles"。Beaver 可以引用為「複製到多個 cell」的依據，但**不能**說 Beaver 也報告了原量。

---

## 二、Q2 細節

### 2.1 Beaver ✓
- §5："We consider a total of 28 cell configurations, or test vectors, summarized in Appendix A (Table 4) … we focus on a compute-heavy test vector (tv-21) with the highest per-slot processing cost and a memory-heavy test vector (tv-28) with the highest per-cell DRAM traffic. Both configurations use a 100 MHz channel with 273 physical resource blocks (PRBs) and four antennas, but differ in the MCS. Because tv-21 and tv-28 place the greatest observed pressure on the target GPU resources, they provide conservative stress tests for Beaver."
- 附錄 A："An Aerial test vector is a reproducible input for one execution of the radio pipeline. … The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."
- §3.1："the p99.9 uplink latency reaches the 1.5 ms deadline at 32 cells even though neither resource is saturated: compute utilization rises quickly but plateaus near 60% beyond 15 cells, while HBM bandwidth utilization remains below 10% even at 40 cells."
- 各實驗的 cell 數 ✓：Fig. 8 是 "14 compute-heavy cells … and 14 memory-heavy cells"；Fig. 9 是 "16 memory-heavy cells (tv-28) … 72:60 SM split"；端到端是 "13 memory-heavy cells (tv-28) … 56:76 SM split"；Fig. 3(b) 是 20 個 cell。剖析時 "C ∈ {6, 10, 14, 18, 22, 26}"（附錄）。下行（附錄 B）："The evaluation replicates this vector across 52 cells"。

### 2.2 Villa 等 ✓
- §4.3 Scalability（整段讀）："Cells. We connect up to 10 cells of 100 MHz with 4 Rx antennas to one E3 Agent, using an RU emulator with the Aerial test vectors of a fully loaded cell. … With 10 cells, the loop takes 399 µs at p50, 78% of which are the two copies."
- 讀法：這是把滿載 cell 當作「資料量最大」的情況，用來量 dApp 管線的擴展性。**不是**和 AI 工作共用 GPU 時的壓力測試。可以引用為「Aerial 滿載測試向量 × N cell 是常見的上限設定」的旁證，不能當作 GPU 共用的先例。

### 2.3 其他 ✓／◐
- Eunoia（§4 相關段 ✓）："The TestMAC and RU emulator … support emulating dynamic scenarios with multiple cells as well as scaled-up UE numbers and traffic load"；"supporting up to 27 concurrent cells"。沒有寫是不是滿載測試向量 ✗。
- NVIDIA 2021 年的部落格 "Performing the vRAN Benchmark with GPUs Using the NVIDIA Aerial SDK" ✓（整頁）："This testing was limited to a single cell."；"Multicell performance on GPU parallel processors cannot be estimated from single cell performance"。沒有寫 peak／average cell 或滿載。

---

## 三、Q3 細節

### 3.1 資料集論文與 README 寫了什麼 ✓
- 論文 Table 1（✓ 整表）只列年份：BS1–BS3（796／1815／2650 MHz，Zone I）是 2020；BS4–BS6（816／1835／2650 MHz，Zone II）是 2021。總時數 247／227／74／163／313／353 h。全文沒有錄製日期，沒有 "COVID"、"pandemic"、"lockdown" ✓（全文檢索）。
- 倉庫 README（✓ 整份，2,575 位元組，`git2.networks.imdea.org/wng/madrid-lte-dataset` 的 `Readme.md`）：只描述分區（"BS 1-3 (zone I) are located within the diameter of the orbital highway M-30 … BS 4-6 (zone II) are located in a suburbian area outside the orbital highway"）、檔名規則與下載連結，**沒有日期，也沒有提到疫情**。
- 旁證：CloudRIC 自己錄的 Madrid 資料是 "Vodafone, April 2021"，與 Zone II 同一個月，但不是同一份資料 ◐。

### 3.2 本機檔案的實際日期 ✓
- 檔案大小（先檢查）：毫秒檔 9 個 parquet 共約 41 GB（1.0–8.2 GB／檔），所以**沒有整檔讀取**。parquet 沒有欄位統計，所以做了兩件事：
  1. 每檔只抽 5 個列組（第一、1/4、1/2、3/4、最後；每組約 26 萬列，只讀 timestamp 欄），確認起訖。
  2. 逐日計數改用已經由毫秒檔算好的每秒彙總檔 `results/phyload_1119/madrid/*.npz`（只有上行）。另外用倉庫的秒級檔 `s_level/uplink_*_s.csv` 對照。
- 壞時間戳：只保留 2020-01-01 到 2022-01-01 之間的值。npz 的 I-796 有 6 個壞值（例如 1057212、15921592418937），II-816 有 1 個；抽樣列組中 I-796 第 0 組有 15／262,231 個、II-2650 有 2 個。
- 抽樣列組的起訖和 npz 一致，例如 I-1815 第 0 組是 2020-03-12 12:51，最後一組是 05-29 21:58；II-816 是 2021-03-25 11:53 到 04-12 14:41 ✓。
- **毫秒檔比倉庫秒級檔多**：
  - I-1815 的 3 月那一段（03-12～03-27）只出現在毫秒檔；倉庫秒級檔從 05-09 才開始。
  - I-2650 的 03-28～04-19 只在毫秒檔；秒級檔只有 05-16～05-23。
  - I-796 的毫秒檔是 06-13～06-25；秒級檔是 06-12～06-17。
  - II-816 的毫秒檔從 03-25 開始；秒級檔從 04-05 開始。
  - II-2650 的毫秒檔到 04-06；秒級檔到 04-01。
  - 所以「Zone I＝2020」雖然正確，但日期要以毫秒檔為準。

逐日有資料的時數（npz、上行、當地時間；單位 h）：
- I-796：06-13 12.8、06-14 14.0、06-15 6.6、06-17 13.9、06-18 8.7、06-19 8.7、06-21 2.4、06-22 23.3、06-23 20.7、06-24 13.7、06-25 13.5（共 138.4 h）
- I-1815：03-12～03-27 每天 4.8–15.5；05-09～05-15 3.7–21.1；05-23～05-29 14.8–23.7（共 366.0 h）
- I-2650：03-28～04-12 每天 2.7–8.1；04-18 2.1、04-19 14.2；05-16～05-23 1.8–14.7（共 192.5 h）
- II-816：03-25～03-30、04-05～04-12，多數日 23–24（共 271.9 h）
- II-1835：04-06～04-09、04-12～04-22，多數日 23–24（共 313.3 h）
- II-2650：03-17～04-06 連續，多數日 23–24（共 462.4 h）

### 3.3 官方的防疫日期 ✓（BOE 與馬德里自治區政府頁面）
**第一次緊急狀態（2020）**
- Real Decreto 463/2020（BOE núm. 67，2020-03-14，當天生效）：Art. 2 "La declaración de estado de alarma afecta a todo el territorio nacional."；Art. 3 "La duración … es de quince días naturales."；"El presente real decreto entrará en vigor en el momento de su publicación"。BOE 的合併版本註記：緊急狀態在 2020-06-21 00:00 結束。（https://www.boe.es/buscar/act.php?id=BOE-A-2020-3692）
- Real Decreto 555/2020（第六次、最後一次延長）Art. 2："desde las 00:00 horas del día 7 de junio de 2020 … hasta las 00:00 horas del día 21 de junio de 2020"；合併版本："el estado de alarma declarado por el Real Decreto 463/2020, de 14 de marzo, finalizó a las 00:00 horas" 21 de junio de 2020。（https://www.boe.es/buscar/act.php?id=BOE-A-2020-5767）
- 馬德里進第 1 階段：Orden SND/440/2020（2020-05-23）附件加入 "En la Comunidad de Madrid, la provincia de Madrid."，生效 "desde las 00:00 horas del día 25 de mayo de 2020"。（https://www.boe.es/buscar/act.php?id=BOE-A-2020-5265）
- 馬德里進第 2 階段：Orden SND/507/2020（2020-06-06）附件 "19. En la Comunidad de Madrid, la provincia de Madrid."，生效 "desde las 00.00 horas del día 8 de junio"。（https://www.boe.es/buscar/act.php?id=BOE-A-2020-5795）
- 馬德里沒有進第 3 階段，而是直接進入新常態：自治區政府頁面（2020-06-19）寫 "se mantenía en la Fase 2 desde el pasado 8 de junio"，新規定 "entrará en vigor a las 00:00 horas de este domingo, 21 de junio"，"tras la finalización del Estado de alarma"。（https://www.comunidad.madrid/node/57265）
- 所以馬德里 2020 年的分期是：03-14～05-24 第 1 階段之前（全面居家限制，加上之後的第 0 階段）；05-25～06-07 第 1 階段；06-08～06-20 第 2 階段；06-21 起新常態。
  - 第 0 階段從哪一天開始、3/30–4/9 非必要活動暫停（RDL 10/2020），這次都**沒有查官方原文** ◐。

**第二次緊急狀態（2020-10 到 2021-05）**
- Real Decreto 926/2020（BOE núm. 282，2020-10-25）Art. 5.1：夜間 "las 23:00 y las 6:00 horas" 之間只能為列舉的理由外出；Art. 6.1："Se restringe la entrada y salida de personas del territorio de cada comunidad autónoma"。Art. 5.2 在合併版本裡標為 "(Anulado)"。（https://www.boe.es/eli/es/rd/2020/10/25/926/con）
- Real Decreto 956/2020 Art. 2：延長 "desde las 00:00 horas del día 9 de noviembre de 2020 hasta las 00:00 horas del día 9 de mayo de 2021"。（https://www.boe.es/eli/es/rd/2020/11/03/956）
- 馬德里 2021 年聖若瑟節與復活節的對外封閉：自治區政府頁面（2021-03-12）寫 "aplicará el cierre perimetral impuesto por el Gobierno central para el puente de San José y Semana Santa"，日期 "entre el 17 y el 21 de marzo y entre el 26 de marzo y el 9 de abril"。（https://www.comunidad.madrid/node/59527）
  - 對應的自治區法令編號（新聞說是 Decreto 22/2021）沒有開 BOCM 原文核對 ◐。
  - 2021 年 3–4 月馬德里實際的宵禁起始時刻、各衛生區的局部限制，這次沒有查 ◐。

### 3.4 我們選的調整窗與評估窗（`results/slotgc_1121/madrid_1127/windows.json`）✓

| 窗 | 站 | 當地時間 | 窗內上行 PRB 使用率 | 期間 |
|---|---|---|---|---|
| Beaver 調整・忙時 | II-816 | 2021-04-06 19:22:30 | 24.4% | 第二次緊急狀態＋**對外封閉** |
| Beaver 調整・中位時 | II-816 | 2021-03-26 16:22:30 | 12.0% | 同上（封閉第一天） |
| Beaver 評估・忙時 | II-816 | 2021-04-09 19:22:30 | 10.8% | 同上（封閉最後一天） |
| Beaver 評估・中位時 | II-816 | 2021-04-09 16:22:30 | 7.8% | 同上 |
| Weaver 調整・忙時（19 時） | II-816／II-1835／I-796／II-2650／I-1815／I-2650 | 04-06／04-13／2020-06-22／03-22／2020-05-12／2020-05-19 | 24.4／5.3／6.9／5.0／0.8／0.3% | 封閉／緊急狀態／**緊急狀態之後**／緊急狀態／第 1 階段之前／第 1 階段之前 |
| Weaver 調整・中位時（13 時） | II-816／II-1835／I-796／II-2650／I-1815 | 03-26／04-07／2020-06-17／03-25／2020-05-11 | 9.8／3.4／11.3／0.9／1.0% | 封閉／封閉／第 2 階段／緊急狀態／第 1 階段之前 |
| Weaver 評估・忙時（19 時） | II-816／II-1835／I-796／II-2650／I-1815 | 04-09／04-15／2020-06-25／03-29／2020-05-27 | 10.8／4.0／6.9／0.9／1.1% | 封閉／緊急狀態／緊急狀態之後／封閉／第 1 階段 |
| Weaver 評估・中位時（13 時） | II-816／II-1835／I-796／II-2650／I-1815 | 04-09／04-20／2020-06-23／03-30／2020-05-29 | 8.0／4.2／15.9／1.4／1.5% | 封閉／緊急狀態／緊急狀態之後／封閉／第 1 階段 |

- 2021 年的窗都在 13–19 時，早於 23:00 的宵禁；這只是對照 RD 926/2020 的預設時刻，馬德里當時實際的宵禁時刻沒有核對 ◐。
- **合格日的影響**：I-1815 在 3 月有 12 個平日（03-12～03-27），但全部因為 08–22 時覆蓋率不足 90%（32–78%）被排除。I-2650 在 3–4 月的 10 個平日也一樣（30–51%）。所以**我們的選窗規則碰巧排除了全面居家限制那幾週**，也排除了僅有的兩個緊急狀態之前的日子（I-1815 的 03-12、03-13）◐。

### 3.5 對結論的影響 ◐（推論，未驗證）
1. 「Madrid 原量很輕」這個結論**可能部分來自疫情**：
   - Zone I 的 I-1815、I-2650 錄在第 1 階段或之前，上行 PRB 使用率只有 0.3–1.5%，是六站裡最低的。
   - 但 Zone II 在 2021 年的限制比較寬（有宵禁、對外封閉，但沒有居家限制），II-816 也只有 8–24%。
   - 沒有疫情之前的同站資料可以比較，所以影響的大小無法量化。
2. Weaver 說 "Zone-II (suburban) sites (4–6) carry noticeably higher load than Zone-I (urban) sites (1–3)"。這可能混入了「2020 年居家限制對 2021 年宵禁」的差異，Weaver 沒有討論這點 ◐。
3. **論文應聲明**："The Madrid traces were captured during Spain's COVID-19 states of alarm (Zone I: March–June 2020, mostly before or during Madrid's de-escalation phases 1–2; Zone II: March–April 2021, under the second state of alarm, partly during the Easter perimeter closure of the Madrid region). Traffic levels may therefore differ from pre-pandemic conditions."
4. 如果要減少偏差：可以只用 I-796 在緊急狀態結束後的評估日（06-23、06-25），或把 Zone II 中不在封閉期的日子（II-1835 的 04-13～04-21、II-2650 的 03-22～03-25）當評估日。但這些日子仍在第二次緊急狀態內。**沒有任何一個日子完全不受限制**。

---

## 四、缺口
1. Concordia Fig. 8 橫軸的確切負載刻度沒有從圖上核對 ◐。
2. Beaver 沒有公開 Madrid 的選站、選窗與映射規則（前一份查證已記）✗；它用的是哪一站、哪一天也不知道，所以無法判斷 Beaver 的 30 秒落在哪個防疫期間 ✗。
3. 馬德里第 0 階段的起始日、2020-03-30～04-09 非必要活動暫停、2021 年 3–4 月實際的宵禁時刻、Decreto 22/2021 原文：都沒有開官方原文 ◐。
4. 除了 Beaver（與不屬於 GPU 共用的 Villa 等），沒有找到其他用 Aerial 滿載測試向量 × N cell 當上限負載的論文 ✗。
5. 資料集作者沒有說明為什麼在這些日期錄製，也沒有評估疫情的影響 ✗。

## 五、本次打開的來源
- 論文全文（關鍵字檢索＋相關段逐段讀）：Beaver 2610.02522v1（§1、§3.1、§5、§6.1–6.2、附錄 A–B）；Weaver 2609.35276v1（§3.1–3.2、§4、§7.1–7.2、附錄 D.1.1）；Villa 等 2512.06493v3（§4.3）；CloudRIC（§3、§3.1、§3.2.1、§3.3、§6.1–6.2）；Concordia（§1、§2.2、§6、§6.1）；Eunoia（§4）；Madrid 資料集論文（§1–§3、Table 1、全文檢索）。
- 網路：倉庫 README（整份）；BOE-A-2020-3692（RD 463/2020）、BOE-A-2020-5767（RD 555/2020）、BOE-A-2020-5265（Orden SND/440/2020）、BOE-A-2020-5795（Orden SND/507/2020）、RD 926/2020 合併版本、RD 956/2020；comunidad.madrid node/57265（2020-06-19）、node/59527（2021-03-12）；NVIDIA 部落格（2021-06-23）。
- 本機：`results/phyload_1119/madrid/*.npz`（每秒彙總，上行）；`paper/dataseet/madrid_lte/s_level/uplink_*_s.csv`；`ms_raw/dataset/*.parquet`（每檔 5 個列組的 timestamp 欄）；`results/slotgc_1121/madrid_1127/windows.json`；筆記 `查證_1127_流量倍率的依據.md`、`查證_1127_4G轉5G的對應方式.md`、`查證_1127_仿照他篇的流量情境.md`、`實測_1127_Madrid依Beaver建流量.md`。
- 更正前一份實測檔 §6 第 3 點：
  - 那裡寫的緊急狀態日期（2020-03-14 至 06-21）本次已用 BOE 確認。
  - 但它漏了三件事：(a) I-1815 和 I-2650 的評估日、調整日都在第 1 階段或之前；(b) Zone II（2021）全部在第二次緊急狀態內；(c) Beaver 站的所有窗都在 2021 年復活節的對外封閉期內。
