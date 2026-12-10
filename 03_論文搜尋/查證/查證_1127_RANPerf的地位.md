# 查證 1127：NVIDIA RANPerf 的 cell 容量量法有多被承認

- 查證時間：2026-11-27 21:14–21:25（`date` 讀出）
- 方法：只讀文獻與網頁，不碰 GPU、docker、sudo。NVIDIA 文件頁用 `curl` 抓原始 HTML，在本機轉成純文字後逐段讀（**不再經過 WebFetch 摘要**）；論文 PDF 抓到暫存區用 `pdftotext`（nice -n 19）轉文字，再對全文做關鍵字檢索（RANPerf、cell capacity、on-time、cells per GPU、number of cells、multicell、docs.nvidia、test bench），逐段讀命中處。網路查詢只用通用詞或標題。
- 標記：✓＝親眼看到原文（附節次與讀取範圍）；◐＝只有筆記、摘要或推論；✗＝找過但沒找到。
- 前一份筆記 `查證_1127_cell數選法與重送.md` 中「期限值由 WebFetch 摘要讀出、需再核對」一項，本份已用原始 HTML 核對（見 2.4）。

---

## 一、總表

### 1A　RANPerf 官方文件本身

| 項目 | 結果 | 標記 |
|---|---|---|
| 頁面 | `docs.nvidia.com/aerial/cuda-accelerated-ran/latest/ranperf_testbench/ranperf_testbench.html`，頁尾「Last updated on Sep 16, 2026」 | ✓（整頁 1,777 行純文字全讀） |
| 版本 | **26-2 才首次出現**：26-2 release notes 末段列「RANPerf」為新項目；26-1、25-3、25-1、24-x 的 Previous Releases 全文沒有 RANPerf（只有側欄導覽）。版本化網址 `/26-2/…`、`/26-1/…`、`/25-x/…` 皆 404，只有 `latest` 有 | ✓（26-2 release notes 全頁、Previous Releases 全頁 395 行） |
| 容量定義 | 「maximum cell count where all enabled channels are 100% on-time」（Executive Summary）；High-Level Flow、Cell capacity test、Glossary 各有同義句 | ✓ |
| 程序 | 從 `--start` 掃到 `--cap`，每個 cell 數跑 `--slots` 個時槽；建議先 30 slots 粗掃、再 300 slots 量容量 | ✓ |
| 負載 | 「peak 5G NR traffic loading」；每通道一個 TV、所有 cell 同一 TV（round robin `tv_idx = cell_idx % len(list)`）；Appendix D：DDDSUUDDDD、30 kHz、100 MHz（273 PRB）、4T4R、PUSCH MCS 27、8 UE × 2 layer、LDPC 固定 10 次迭代 | ✓ |
| 每通道期限 | 表列：PUSCH1 **1200**、PUSCH2 **1219**、PUSCH 子時槽／UCI 650、PUCCH 650、PRACH 1196、PDSCH／PDCCH／SSB 300、MAC 500（µs）。**同一附錄的時間軸文字卻寫「1,250 µs for both PUSCH1 and PUSCH2」**，前後不一致；Appendix C 例子用 1,200／1,219 | ✓（Appendix B latency_budget 表＋Timeline example 整段） |
| 只量 GPU | 「GPU execution time of each channel workload as measured by CUDA events. The setup stage and CPU execution portions are not included」 | ✓（Introduction） |
| 期限怎麼用 | 只拿來判定通過／不通過，「does not impact how the workload runs on the GPU」 | ✓ |
| Multicell Capacity 頁和 RANPerf 的關係 | 25-3、26-1 的 Multicell Capacity 頁**沒有提 RANPerf**；它量的是「L1 in steady-state traffic mode」、含 500 µs L2 預算與 CPU 核心數，是 cuBB 端到端的另一套；`latest` 版該頁已 404 | ✓（25-3、26-1 整頁） |

### 1B　有沒有論文或產業文件用 RANPerf

| 來源 | 有沒有用 RANPerf | 它的「cells per GPU」從哪來 | 標記 |
|---|---|---|---|
| Beaver（arXiv 2610.02522） | **沒有**（全文 0 筆）。建在 Aerial **25-3**，早於 RANPerf 出現的 26-2 | 自己掃 cell 數：H200 上 p99.9 在 32 cell 碰到 1.5 ms | ✓ |
| Weaver（arXiv 2609.35276） | 沒有（0 筆） | 引 NVIDIA 2024 部落格：每 20 cell 一台 GH200 | ✓ |
| C2AIR／Stochastic AI Model Placement（arXiv 2611.08739） | 沒有（0 筆） | 引 Aerial SDK 23-1 product brief：A100X 上 12 個平均負載或 6 個尖峰 cell | ✓ |
| Eunoia（2610.15404）、Villa 等（2512.06493）、ScaleRAN（2610.23072）、InterfO-RAN（2507.23177）、Interplay of AI-and-RAN（2503.07420）、Techno-economic AI-RAN（2603.28680）、2601.19027 | 沒有（皆 0 筆） | Techno-economic 用 B＝L_DL×N_C×BW，數字取自公開規格，不是期限驗證 | ✓（全文關鍵字） |
| 其他 vRAN：Kalia 等 NSDI'25、Hydra/MegaStation、Beurdouche & Knopp（2605.22638）、PRO-RAN（2608.26498）、SIMD vRAN（2510.07843） | 沒有（皆 0 筆） | — | ✓（全文關鍵字） |
| SoftBank AI-RAN 白皮書（2024-12） | 沒有（0 筆） | 實地試驗組態：「GH200 … processes 20 5G cells on one server」 | ✓ |
| Hamamreh, RS Open Journal（2026-07，Aerial 綜述） | 能取得的只有摘要，沒有 RANPerf | — | ◐（只讀到摘要） |
| arXiv API 標題／摘要檢索 `all:RANPerf` | 0 筆 | — | ✓ |
| 一般網路檢索（三組查詢） | 只有 NVIDIA 文件頁本身 | — | ◐（搜尋引擎覆蓋有限，不等於全文索引） |
| AI-RAN Alliance、O-RAN、營運商白皮書 | 沒找到任何引用 RANPerf | — | ✗ |

**一句話：找到的論文與產業文件中，用 RANPerf 的是 0 篇。** RANPerf 在 2026-09（26-2）才公開，到今天約兩個半月；目前所有「cells per GPU」數字都是引 NVIDIA 的產品簡介、部落格或 release notes，或作者自己掃。

### 1C　可以改引或並引的容量量法

| 來源 | 量法 | 能不能拿來支撐「掃 N 取最大守期限者」 | 標記 |
|---|---|---|---|
| Beaver §3.1 | 未分割 H200，增加同時服務的 cell 數，看 p99.9 上行延遲何時碰到 1.5 ms | **最貼近**：同一 Aerial、同一「複製 TV 到 N 個 cell」作法；判準是 p99.9，不是 100% | ✓ |
| Concordia §6.1（SIGCOMM'21） | 固定 cell 數，找「the minimum number of cores required to meet the vRAN processing deadline」 | 同一件事的另一面（固定負載找最少資源） | ✓（前份筆記） |
| Beurdouche & Knopp（arXiv 2605.22638，OAI） | gNB 實例一個一個加，直到不再「functional」（以端到端吞吐門檻判） | CPU 上的同型程序；判準是吞吐，不是期限 | ✓（§4 開頭） |
| RFC 1242 §3.17／RFC 2544 §26.1 | 吞吐量＝「The maximum rate at which none of the offered frames are dropped」，逐步降低負載重測 | 跨領域的通用基準概念：「零失敗下的最大負載」 | ✓ |
| O-RAN WG6 CLOUD-REF v02.00 | 明寫 cell 數等容量「have not been systemized or validated」 | **不能**當容量量法出處，只能說標準尚未定義 | ✓ |
| O-RAN TIFG E2E Test Spec（R003-v06.00）的 Load and Capacity tests | 由 O-RAN 測試白皮書轉述；是端到端網路測試（緊急呼叫、過載等），不是單一 GPU 的 cell 容量 | 不適用 | ◐（規格本文未取得，只讀白皮書 §3.3、§3.6、§4.3） |
| ETSI | 沒有找到 GPU／vRAN L1 cell 容量的量法 | — | ✗（只做了通用檢索，未逐份查 ETSI NFV-TST 系列） |
| Nuberu、vrAIn | 不掃 cell 數；量的是解碼失敗、吞吐 | 不適用 | ✓（前份筆記） |

---

## 二、RANPerf 原文（✓，26-2，Last updated Sep 16, 2026；整頁讀完）

### 2.1 定義
- Executive Summary：
  > "In a first step, we focus on defining the framework for L1 (PHY layer) implementations, with a key benchmarking performance metric being the cell capacity which is defined as the maximum cell count where all enabled channels are 100% on-time, i.e., when they all meet the latency requirements."
  > "… benchmarks the cell capacity, latency, GPU power, GPU memory, and GPU temperature of the Aerial L1 GPU stack (cuPHY) under peak 5G NR traffic loading."
- High-Level Flow：
  > "Sweep cell count from --start to --cap with step size --step_size, running --slots slots (--slots / nSlotPerPattern repetitions) per cell count."
  > "Report the maximum cell count where all channels are 100% on-time – this is defined as the cell capacity."
  > "At the confirmed cell capacity, measure steady-state GPU power, memory, and temperature."
- Capacity Sweep：
  > "RANPerf testbench sweeps the cell count from --start up to --cap, running --slots slot repetitions per count. It reports per-channel latency statistics as well as the maximum cell count where all channels meet their deadlines 100% on-time."
- How to Run → Cell capacity test：
  > "The goal is to measure the cell capacity, which is the maximum number of cells that are 100% on-time (all slots of each channel's workload are completed within its configured latency budget)."
  > "it is recommended to use a smaller number of slots, e.g., 30, with a wider {X, Y} range to identify a narrower {X, Y} range for running the test with a larger number of slots, e.g., 300 slots, to measure the cell capacity."
- Glossary：
  > "On-time: Percentage of slots where a channel's workload completes within its configured latency budget; 100% on-time across channels defines cell capacity in RANPerf L1 benchmarking."

### 2.2 只量 GPU（Introduction）
> "The latency generated from RANPerf testbench refers to the GPU execution time of each channel workload as measured by CUDA events. The setup stage and CPU execution portions are not included in the measured latency."

另：參考檢查（ref_check）「should not use reference checks in cell capacity or latency measurements」；建議 Graph mode（`-m 1`）量容量。

### 2.3 負載與測試向量
- Appendix B：
  > "For cuPHY, each TV is only for a single cell and single channel. In L1 GPU benchmarking tests, TV selection is round robin-based: tv_idx = cell_idx % len(list). In most cases, one cuPHY TV per channel is sufficient, and all cells will use the same TV for all slots."
  - 預設 PUSCH TV：`TVnr_ULMIX_4548_PUSCH_gNB_CUPHY_s0p5.h5`。
- Benchmarking Procedure：
  > "For L1 implementations that generate peak traffic loading, Appendix D provides the details of the used system configuration parameters, which represent the most challenging system operation conditions."
- Appendix D：
  > "… a typical multichannel test example using TDD pattern DDDSUUDDDD, 30 kHz SCS (subcarrier spacing)/0.5 ms slot duration, 100 MHz channel bandwidth (273 PRBs), 4T4R, 24 cells, and channels PDCCH, PDSCH, CSI-RS, PUSCH, PUCCH, PRACH, and UCI-on-PUSCH."
  - PUSCH：MCS 27（256-QAM、948/1024）、8 UE、每 UE 2 layer、「LDPC decoder: Uses a fixed number of 10 iterations」。
  - 「24 cells」是例子的組態，原文沒有說它是哪個平台的容量。

### 2.4 每通道期限（Appendix B，latency_budget；已逐格核對）
> "The latency budget is used to determine whether a particular cell count passes or fails and is measured in µs; it does not impact how the workload runs on the GPU."

| 通道 | 期限（µs） |
|---|---|
| PUSCH1 | 1200 |
| PUSCH1_SUBSLOT_PROC | 650 |
| PUSCH1_UCI | 650 |
| PUSCH2 | 1219 |
| PUSCH2_SUBSLOT_PROC | 650 |
| PUSCH2_UCI | 650 |
| PUCCH1／PUCCH2 | 650 |
| PRACH | 1196 |
| PDSCH／PDCCH／PDCCH_CSIRS／PDSCH_DLBFW／SSB | 300 |
| MAC | 500 |

- 同一附錄的 Timeline example 卻寫：
  > "Then, the latency budget can be directly derived from the timeline diagram in Figure B.1: 1,250 µs for both PUSCH1 and PUSCH2"
  → **表與文字不一致（1200／1219 vs 1250）**，前份筆記的疑點確認屬實。Appendix C 的例子用「UL PUSCH1/PUSCH2 latency budget of 1,200/1,219 µs」，和表一致。引用時寫表值，並註明文件內另有 1,250 的說法。
- 時間軸：PUSCH1「starts with 796 µs offset from the beginning of the TDD pattern」；DL 以 PDSCH 為錨，從時槽邊界偏移 200 µs。也就是說，這些期限是**從該通道開始執行算起的 GPU 時間預算**，不是從空中介面收到資料算起。

### 2.5 例子不算 KPI（Appendix C）
> "the cell count that meets all latency requirements is N=17 … note that this cell count should not be treated as the cell capacity RANPerf benchmarking KPI of the particular platform."
> "The measurement results in this appendix should not be considered as RANPerf benchmarking KPIs of the particular platform."

### 2.6 版本（✓）
- 26-2 release notes（Latest Release (26-2)，Last updated Sep 16, 2026）最後一項：
  > "RANPerf
  > RANPerf testbench is a comprehensive framework that provides the methodology, documentation, and tools to Aerial developers for benchmarking their GPU-based RAN implementations."
- Previous Releases（26-1、25-3、25-1、24-3、24-2.1、24-2 …）全文：沒有 RANPerf ✓。
- 底層 C++ 程式 `cubb_gpu_test_bench`、Python `testBenches/perf/measure.py` 是否在 26-2 以前就存在、只是沒有「RANPerf」這個名字：**文件沒有說** ✗。

### 2.7 Multicell Capacity 頁（不是 RANPerf，✓）
- 25-3（Last updated Apr 03, 2026）與 26-1（Last updated Sep 16, 2026）：
  > "Supports 500us L2 processing budget and 7 beam peak and average patterns as defined below using 100MHz:"
  > "BFP9: 20 4T4R Peak cells / 20 4T4R average cells"
  > "Performance achievement is measured by running L1 in steady-state traffic mode (e.g. impact of workloads such as cell reconfiguration on other cells is not captured)"
- 兩版都沒有 RANPerf、沒有「100% on-time」字樣；`latest/release_notes/multicell_capacity.html` 目前 404。
- 判讀（◐）：NVIDIA 的「20 cells」是 cuBB 端到端（含前傳、L2 預算、CPU 核心）的數字，**不能說是由 RANPerf 量出來的**。

---

## 三、其他文件怎麼得到 cells per GPU（✓ 原文）

- **Weaver**（§1，引文 [42]）：
  > "deploying a GH200 server (each with about 1 PFLOP capacity) for every 20 cells, as per the benchmarking in [42]"
  > "[42] NVIDIA. Enhanced DU Performance and Workload Consolidation for 5G/6G with NVIDIA Aerial CUDA-Accelerated RAN. … 2025."
  - 該部落格（2024-04-22）只有「cuPHY peak cell density improvements over time」圖，沒有量法說明 ✓（整頁讀）。
- **C2AIR / Stochastic AI Model Placement**（§V-B RAN Demand）：
  > "NVIDIA Aerial SDK 23-1 runs 12 average-load or 6 peakload 100 MHz 4T4R cells on one A100X GPU [29], so over the 108 SMs of the GPU a cell needs about 9 SMs at average load and 18 SMs at peak load."
  - [29]＝Aerial SDK 23-1 product brief。
- **SoftBank AI-RAN 白皮書**（§6.1 Testbed Setup、§6.2）：
  > "The NVIDIA GH200 Grace Hopper Superchip processes 20 5G cells on one server equipped as DU, supporting up to 4-layer MIMO with a bandwidth of 100MHz."
  > "processing 20 cells consumed around 500W, or roughly 25W per cell."
  - 是試驗組態，不是掃出來的上限。
- **Techno-economic AI-RAN**（§III-A）：
  > "B = LDL × NC × BW, … NC is the number of simultaneously served cells"
  - 數字取自「publicly available benchmarks and vendor specifications」，引 Kelkar & Dick 5GWF'21。

判讀（◐）：這些全都是**引用 NVIDIA 公布的數字**，沒有一篇自己照 RANPerf 程序量。

---

## 四、可並引的容量量法原文

### 4.1 Beaver §3.1 ✓（再次逐字核對）
> "Fig. 3(a) reports the SM compute utilization, HBM bandwidth utilization, and p99.9 uplink latency on an unpartitioned H200 (i.e., using all 132 SMs) as the number of concurrently served cells increases. It can be seen that the p99.9 uplink latency reaches the 1.5 ms deadline at 32 cells even though neither resource is saturated"

版本（§5 Implementation）：
> "We build Beaver on NVIDIA Aerial CUDA-accelerated RAN [23] (release 25-3)"

測試向量（附錄 A）：
> "The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."

- 判準差異：Beaver 用 **p99.9 ≤ 1.5 ms**（每組 3,000 slots），RANPerf 用 **100% 準時**（建議 300 slots）。兩者不是同一個門檻。
- Beaver 建在 25-3，RANPerf 在 26-2 才出現，所以 Beaver 不可能「照 RANPerf」；它的引用 [23] 是 Aerial 文件首頁（accessed 2026-08-27）✓。

### 4.2 Concordia §6.1 ✓（前份筆記）
> "To make the comparison fair, we use the minimum number of cores required to meet the vRAN processing deadline."

### 4.3 Beurdouche & Knopp, arXiv 2605.22638 ✓（§4 開頭）
> "Starting from one deployed instance, we increase the number of instances one by one. For each number of instances tested we check the functionality of the gNB instance with a real RU connecting through end-to-end throughput tests."
> "Then, we replicated this gNB on each system up to the maximum number of instances achievable while keeping the gNB instances functional."

### 4.4 RFC 1242 §3.17、RFC 2544 §26.1 ✓
> RFC 1242："Throughput … Definition: The maximum rate at which none of the offered frames are dropped by the device."
> RFC 2544："If the count of offered frames is equal to the count of received frames, the fewer frames are received than were transmitted, the rate of the offered stream is reduced and the test is rerun. The throughput is the fastest rate at which the count of test frames transmitted by the DUT is equal to the number of test frames sent to it by the test equipment."（原文第一句即有文法缺字，照錄）

### 4.5 O-RAN ✓／◐
- WG6 CLOUD-REF v02.00（✓）：
  > "Support for mmWave and quantification of capacities of these example designs (such as the number of cells, data rates, and so forth) have not been systemized or validated and will be further studied in the next release of this document."
- O-RAN 測試白皮書（2025-04，v07.3，✓ §3.3、§3.6、§4.3）：E2E Test Spec 的「Performance Tests」從「maximum theoretical downlink and uplink throughput」開始，另有「a special set of Load and Capacity tests」（緊急呼叫等）；§4.3 說 TIFG 正在加入更高使用者密度等情境。**沒有 GPU／L1 cell 容量的程序**。E2E Test Spec 本文 ◐（未取得）。

---

## 五、結論與建議寫法

1. **RANPerf 的地位**：是 NVIDIA 官方、有文件、有工具的 L1 GPU 基準程序，定義寫得很清楚；但 2026-09（Aerial 26-2）才公開，**目前找不到任何論文、標準或營運商文件用過它（0 篇）**。它是「廠商定義的量法」，還不是「學界慣例」。
2. **「cells per GPU」的現有數字**（20／GH200、6 尖峰／A100X 等）全來自 NVIDIA 產品資料，而且 Multicell Capacity 是端到端 cuBB 的數字，不是 RANPerf。
3. **O-RAN、ETSI 沒有 GPU L1 cell 容量的標準量法**；O-RAN WG6 甚至明寫 cell 數容量「尚未系統化或驗證」。
4. **選 N 最好的引用組合**：RANPerf（定義與程序，廠商文件）＋ Beaver §3.1（同平台、同複製 TV 作法的同儕審查前論文先例）＋ RFC 2544（「零失敗下的最大負載」這種量法的通用基準出處）；Concordia 當「固定負載找最少資源」的對偶例子。

### 建議寫法

中文：
> 我們以 NVIDIA Aerial 26-2 RANPerf 測試平台定義的 cell 容量作為 N 的選法：將同一個尖峰上行測試向量複製到 N 個 cell，只量 GPU 執行時間，由小到大掃 N，取所有時槽都在期限內完成的最大 N。這和 Beaver 在 H200 上逐步增加 cell 數、看 p99.9 延遲何時碰到 1.5 ms 的作法相同（32 個 cell），也對應網路設備基準測試中「零損失下的最大負載」的吞吐定義（RFC 1242、RFC 2544）。

英文：
> We set N using the cell-capacity definition of NVIDIA's RANPerf testbench (Aerial 26-2), "the maximum cell count where all enabled channels are 100% on-time": we replicate one peak-load uplink test vector across N cells, measure GPU execution time only, and take the largest N for which every slot meets the deadline. Beaver applies the same sweep on an H200 (the p99.9 uplink latency reaches 1.5 ms at 32 cells), and the criterion mirrors the zero-loss throughput definition used in network-device benchmarking (RFC 1242, RFC 2544).

注意：
- 不要寫「widely adopted」「standard methodology」；RANPerf 目前 0 篇引用，也不是 O-RAN／ETSI 標準。寫「NVIDIA's RANPerf testbench defines …」即可。
- 不要寫 Beaver「follows RANPerf」；Beaver 建在 25-3，比 RANPerf 早。
- 判準要寫清楚：RANPerf 是 100% 準時，Beaver 是 p99.9。我們用哪一個就寫哪一個，時槽數也要寫（RANPerf 建議 300 slots；Beaver 3,000 slots）。
- 期限要寫自己用的值。RANPerf 的 PUSCH 預算 1200／1219 µs 是從 PUSCH 開始執行算起（PUSCH1 在 pattern 起點後 796 µs 開始），和 Beaver 的 1.5 ms 不是同一個起算點；文件內另有 1,250 µs 的說法，若引 RANPerf 的期限值要註明採表值。
- 不要把 Multicell Capacity 的「20 cells」說成 RANPerf 的結果。

---

## 六、未解與限制

1. 全文檢索只涵蓋本次下載的 21 份文件＋arXiv 標題／摘要 API＋一般網路檢索；Google Scholar、IEEE Xplore、ACM DL 的全文檢索沒有做 ◐。RANPerf 公開僅約兩個半月，之後可能出現引用。
2. RANPerf 底層程式在 26-2 前是否已存在（只是沒命名）：文件沒寫 ✗。
3. O-RAN TIFG E2E Test Spec 本文沒有取得，只讀白皮書轉述 ◐。
4. ETSI NFV-TST 系列沒有逐份查 ✗。
5. 24-1 Multicell Capacity 封存頁（含 A100 等多卡數字）目前回「Page Not Found」，未讀到 ✗。
6. Hamamreh（RS Open Journal）只取得摘要 ◐。

## 七、來源
- NVIDIA RANPerf Testbench（latest＝26-2）https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/ranperf_testbench/ranperf_testbench.html
- NVIDIA Aerial 26-2 release notes https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/latest_release.html
- NVIDIA Aerial Previous Releases https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/previous_releases.html
- Multicell Capacity 25-3 https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/release_notes/multicell_capacity.html
- Multicell Capacity 26-1 https://docs.nvidia.com/aerial/cuda-accelerated-ran/26-1/release_notes/multicell_capacity.html
- NVIDIA 部落格（2024-04-22）https://developer.nvidia.com/blog/enhanced-du-performance-and-workload-consolidation-for-5g-6g-with-aerial-cuda-accelerated-ran/
- Beaver https://arxiv.org/pdf/2610.02522
- Weaver https://arxiv.org/pdf/2609.35276
- C2AIR／Stochastic AI Model Placement https://arxiv.org/pdf/2611.08739
- Eunoia https://arxiv.org/pdf/2610.15404 ；Villa 等 https://arxiv.org/pdf/2512.06493 ；ScaleRAN https://arxiv.org/pdf/2610.23072 ；InterfO-RAN https://arxiv.org/pdf/2507.23177 ；Interplay https://arxiv.org/pdf/2503.07420 ；Techno-economic https://arxiv.org/pdf/2603.28680 ；2601.19027 https://arxiv.org/pdf/2601.19027
- Beurdouche & Knopp https://arxiv.org/pdf/2605.22638 ；PRO-RAN https://arxiv.org/pdf/2608.26498 ；SIMD vRAN https://arxiv.org/pdf/2510.07843
- Kalia 等 NSDI'25 https://www.usenix.org/system/files/nsdi25-kalia.pdf ；Hydra/MegaStation https://par.nsf.gov/servlets/purl/10626432
- SoftBank AI-RAN 白皮書 https://www.softbank.jp/corp/set/data/technology/research/story-event/Whitepaper_Download_Location/pdf/SoftBank_AI_RAN_Whitepaper_December2024.pdf
- Hamamreh（摘要）https://assets.pubpub.org/c03d8ffbd-bc68-45ce-b453-6f10b8ca3476/p63ddcc62-cb43-4148-9120-09e17a1b534b/exports/ce5c489d8bf4214a.pdf
- RFC 1242 https://www.rfc-editor.org/rfc/rfc1242.txt ；RFC 2544 https://www.rfc-editor.org/rfc/rfc2544.txt
- O-RAN WG6 CLOUD-REF v02.00 https://specifications.o-ran.org/download?id=55
- O-RAN 測試白皮書 https://mediastorage.o-ran.org/ecosystem-resources/O-RAN-Ecosystem-2025.04.02.WP.O-RAN_Testing-v07.3.pdf
- Concordia https://cs538.github.io/readings/foukas21.pdf（前份筆記）
