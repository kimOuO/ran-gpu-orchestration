# 查證 11-27：NVIDIA Aerial「peak cell／average cell」是否被當成實驗負載設定

- 查證時間：2026-11-27 18:02 起（`date` 取得）
- 問題：有沒有論文或產業文件把 Aerial cuBB「Multicell Capacity」裡的 peak／average cell 樣式（100 MHz、4T4R、TDD；peak＝270 PRB、DL 約 1469 Mbps；average＝132 PRB、DL 約 523 Mbps；A100＋CX6＝4 peak／8 average）拿來當 PHY 流量或負載設定，或引用「每 GPU 幾個 cell」來定負載大小？
- 標記：✓＝本次親眼看到原句；◐＝取自本機既有筆記（附錄甲／乙等，當時已讀原文）或只看到搜尋摘要；✗＝沒找到。

## 一、總表

| # | 來源 | 刊登／年份 | 怎麼用 peak／average 或每 GPU cell 數 | 用途分類 | 標記 |
|---|---|---|---|---|---|
| 1 | C2AIR：Stochastic AI Model Placement for AI-and-RAN Coexistence in 6G Networks（arXiv 2611.08739） | arXiv 預印本，2026-11 | 用 Aerial SDK 23-1「A100X 跑 12 個 average-load 或 6 個 peak-load cell」換算每 cell 9／18 SM；peak／average 比（2 倍）拿來定 CV_RAN；另引 SoftBank「每 GH200 20 cell」 | **數值模型的負載參數**（最接近「當作負載設定」；但沒有跑任何 RAN 軟體，只在最佳化模型裡用） | ✓ |
| 2 | Weaver（arXiv 2609.35276） | arXiv 預印本，2026-09 | 註腳 1：每 20 cell 一台 GH200，用來估全球 RAN 算力總量 | 背景估算（實驗用 Madrid trace＋TRACTOR） | ✓ |
| 3 | X5G（Villa 等，arXiv 2406.15935） | 檔上印已被 IEEE TMC 接受 | §5.6：單 cell 實測後補一句「每台 GH 最多 20 cell」，引 NVIDIA | 背景引用（實驗是單 cell 單 UE iPerf） | ◐ |
| 4 | Gemmi、Polese、Melodia：A Techno-Economic Framework for … AI-RAN（arXiv 2603.28680） | ICCCN 2026（檔上印已接受） | Table I：GH200＋Aerial 4/4 層 × 40 cell × 100 MHz（引 NVIDIA DOCOMO 部落格）、16/8 層 × 6 cell（引 Aerial 25-2）→ 每台伺服器 MHz 容量 | **容量／成本模型的定量依據**（換算整台 GPU 數，不是流量樣式） | ✓（Table I 與參考文獻 [21][22]） |
| 5 | Beaver（arXiv 2610.02522） | arXiv 預印本，2026-10 | 不用 peak／average；自己選 Aerial test vector（tv-28：273 PRB、4 層、MCS-27），複製成 6–40 cell | 不使用（自定滿載 test vector） | ◐ |
| 6 | Villa 等：Programmable GPU-Accelerated dApps …（arXiv 2512.06493） | arXiv 預印本（v3） | 多 cell 擴充實驗用「a fully loaded cell」的 Aerial test vector，最多 10 cell | 不使用 peak／average 名稱（用「滿載」test vector） | ✓ |
| 7 | Eunoia（arXiv 2610.15404） | arXiv 預印本，2026-10 | 背景句「tens of 5G cells on a single Hopper or Blackwell GPU」；實驗用 TestMAC 自建起伏情境，8–27 cell | 背景引用；流量不是 peak／average | ✓ |
| 8 | Kundu 等：AI-RAN（arXiv 2501.09007，NVIDIA 作者） | arXiv 預印本，2025 | GH200、單 gNB 4T4R 100 MHz；「RAN-only 最高 40% GPU」 | 未用 peak／average、未引 cell 數 | ◐ |
| 9 | InterfO-RAN（arXiv 2507.23177） | ACM MobiHoc 2025 | A100、1 cell、1 UE、iPerf | 未用 | ◐ |
| 10 | YinYangRAN、Concordia、CAORA、Basaran（ICC 2025）、ScalO-RAN、CloudRIC | 各見本機 RAN_*.md／附錄乙 | 流量來自馬德里 trace、自建模擬 trace、BS trace 或 iPerf；無一用 Aerial peak／average | 未用 | ◐ |
| 11 | Hamamreh：NVIDIA Aerial CUDA-Accelerated RAN: Architecture, Performance, …（RS Open Journal，2026-07） | 綜述 | 摘要只提「7× increased cell capacity」；正文 PDF 不在取得檔內 | 綜述背景（未能確認是否列 peak／average） | ✗（正文未讀到） |
| 12 | NVIDIA Aerial Multicell Capacity（24-1、25-3、26-1 等）／Aerial SDK 22-4、23-1、23-3、23-4 performance 頁 | 廠商技術文件 | 定義 peak／average 樣式本身；A100＋CX6 4／8、A100X 5／10（23-1 為 6／12）、AX800 8／16、GH200 20／20 | **原始出處**（不是使用者） | ✓（25-3 本次開頁）；◐（24-1、26-1 見附錄甲 Q40–Q55） |
| 13 | NVIDIA 部落格 NTT DOCOMO 文（"up to 20 / 40 peak cells of 4T4T … per 2U server"） | 廠商部落格，2023 | 每台伺服器 peak cell 數 | 廠商宣傳；被 #4 轉引 | ◐（搜尋摘要） |
| 14 | SoftBank 新聞稿 2024-11、技術頁 2026-07 | 營運商自述 | 單台 GH200 處理 20 個「100MHz 4T4R profile」cell | 試驗敘述；被 #1 轉引 | ◐ |
| 15 | SUSE 部落格（Intel FlexRAN on ATIP） | 廠商部落格，2025 | 「one peak cell and two average cells」當 FlexRAN 測試案例 | 類比：CPU 版 FlexRAN 的同名測試樣式，不是 NVIDIA | ◐ |

**計數（只算第三方論文 #1–#11，共 11 項／約 16 篇）**
- 把 NVIDIA peak／average 樣式**當成實驗中真正重播的 PHY 流量**：**0 篇**。
- 用 peak／average 的**每 GPU cell 數換算成負載參數**（純數值模型）：**1 篇**（C2AIR）。
- 引「每 GPU／每台伺服器幾個 cell」做**容量或成本估算**：1 篇（Gemmi 等，用 DOCOMO 部落格的 40 cell 與 25-2 的 6 個 64T64R cell，表中沒寫 "peak"）。
- 只當**背景句**引用每台 cell 數：3 篇（Weaver、X5G、Eunoia）。
- 有實機 Aerial 實驗、但負載用自選的「滿載」test vector 而非 peak／average：2 篇（Beaver、Villa dApps）。
- 完全不涉及：其餘（Kundu、InterfO-RAN、YinYangRAN、Concordia、CAORA、Basaran、ScalO-RAN、CloudRIC 等）。

## 二、逐項細節

### 1. C2AIR（arXiv 2611.08739）✓
- 讀法：本次用 WebFetch 讀 arXiv HTML 版前 100,000 字（約 80%，參考文獻段未讀到）；本機附錄乙第 927–972 行有前一輪全文（第 1–2592 行）摘錄，兩者引句一致。
- 用法：數值最佳化模型的 RAN 需求參數。沒有跑 Aerial，也沒有取樣。
- 原句：
  - (Sec. V-B) "NVIDIA Aerial SDK 23-1 runs 12 average-load or 6 peak-load 100 MHz 4T4R cells on one A100X GPU [29], so over the 108 SMs of the GPU a cell needs about 9 SMs at average load and 18 SMs at peak load."
  - (Sec. V-B) "If every cell ran at peak load, the RAN would occupy 64% to 83% of the GPU capacity of its site, a usual dimensioning margin for a RAN pool."
  - (Sec. V-B) "We use CVRAN=0.33, the value at which the 99th percentile of the lognormal model equals twice the mean, the ratio between a peak-load and an average-load cell."
  - (Sec. V-E) "S2 Operator is an operator RAN pool with 20 cells of 100 MHz per GH200, as in a commercial outdoor AI-RAN trial [34]."
- 注意：它用的是 23-1 的 A100X（6／12），不是 A100＋CX6（4／8）；「108 SM ÷ 12」的線性換算是作者假設；作者自己在限制段寫 RAN 需求尾巴 "must be measured rather than assumed"（附錄乙引句 14）。

### 2. Weaver（arXiv 2609.35276）✓
- 讀法：arXiv HTML 前 100,000 字（約 52%，含導論與評估設定）。
- 用法：背景估算。
- 原句（Introduction，Footnote 1）："deploying a GH200 server (each with about 1 PFLOP capacity) for every 20 cells, as per the benchmarking in [43], yields an estimated total of 1 ZFLOP across all RAN sites."
- "peak cell"、"average cell"、"Multicell" 在讀到的範圍內都沒出現。實驗流量是六個都會／郊區站的商用 trace（[52]）與 TRACTOR。附錄甲第 296 行已記：[43] 指 NVIDIA Enhanced DU 部落格，內文沒有印出 20 這個數字。

### 3. X5G（arXiv 2406.15935）◐
- 讀法：本機附錄甲 Q133（第 802 行、第 3176 行），前一輪已全文讀。
- 原句（§5.6）："It is important to note that these results apply to a single cell, but the resource requirements for multiple cells do not scale linearly. Each GH server can support up to 20 cells [17] while maintaining a high-level of energy efficiency for RAN communications [44]."
- 用法：單 cell 實測後的背景說明；沒有用 peak／average 樣式。

### 4. Gemmi 等 Techno-Economic（arXiv 2603.28680）✓
- 讀法：本次下載 PDF 轉文字，讀 §III-A、§III-B、Table I 與參考文獻 [21][22]；附錄乙第 1604 行起有前一輪全文摘錄。
- 用法：容量模型。B = L_DL × N_C × BW，GH200 微型 cell 組態 4/4 層 × 40 cell × 100 MHz＝16000 MHz（[21]＝NVIDIA DOCOMO 部落格）、巨型 cell 16/8 層 × 6 cell＝9600 MHz（[22]＝Aerial 25-2 release）。
- 原句（§III-B）："Table I summarizes the baseband processing capacity and economic efficiency of representative server platforms from publicly available benchmarks and vendor specifications." 以及 "The GPU-based ARS-111GL achieves 9600 MHz in the macro-cell configuration and up to 16 GHz in micro-cell mode, both at a platform cost of $45000 and 1200 W power draw."
- Table I 與正文都沒寫 "peak cell"／"average cell"；40 cell 對應 DOCOMO 部落格的「40 peak cells」（◐ 搜尋摘要），但論文沒有交代是 peak 還是 average。

### 5. Beaver（arXiv 2610.02522）◐
- 讀法：附錄乙第 393–457 行（前一輪全文）。
- 用法：不用 peak／average。自選 test vector，原句（§3.1）："We consider a set of homogeneous memory-heavy cells, each with 273 PRBs, four MIMO layers, and MCS-27 (test vector tv-28), running the NVIDIA Aerial [23] L1 processing on an H200 GPU"；（附錄 A）"A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."
- 時變負載由 Madrid／TRACTOR trace 映射而來，映射規則未公開。

### 6. Villa 等 GPU dApps（arXiv 2512.06493）✓
- 讀法：本次下載 PDF 轉文字，讀 §5 多 cell／多 dApp 段落與 Fig. 8（約第 640–690 行）；其餘只用關鍵詞掃過。
- 原句："We connect up to 10 cells of 100 MHz with 4 Rx antennas to one E3 Agent, using an RU emulator with the Aerial test vectors of a fully loaded cell."
- 用法：用「滿載」test vector，沒有用 peak／average 名稱，也不是要定 GPU 上的 RAN 佔用（量的是 dApp 資料路徑延遲）。

### 7. Eunoia（arXiv 2610.15404）✓
- 讀法：本次下載 PDF 轉文字，讀導論與 §4（Evaluation）全段。
- 背景原句（§1）："Aerial is capable of running the complete 5G physical layer, the O-DU-Low, for tens of 5G cells on a single Hopper or Blackwell GPU"
- 實驗原句（§4.2）："We use TestMAC and RU emulator to build scaled-up multi-cell unseen scenarios for the testing, supporting up to 27 concurrent cells"；"There are up to 138 UEs with DL traffic and up to 61 UEs with UL traffic in this fluctuated scenario."
- 用法：流量是 TestMAC 自建的起伏情境，沒有說用 Aerial 的 peak／average 樣式。

### 8–10. Kundu、InterfO-RAN、YinYangRAN、Concordia、CAORA、Basaran、ScalO-RAN、CloudRIC ◐
- 依本機 RAN_*.md 與附錄乙各節：負載來源分別是單 gNB 示範（Kundu）、單 cell iPerf（InterfO-RAN、Basaran）、馬德里商用 trace 模擬（YinYangRAN）、自建模擬 trace 並掃到 Table 2 尖峰（Concordia，CPU）、BS trace＋MIG（CAORA）。這些筆記裡都沒有出現 Aerial peak／average 或「每 GPU 幾個 cell」。
- Concordia 的 "peak cell traffic" 指的是自己 trace 的尖峰時段，不是 NVIDIA 樣式（附錄甲第 902 行）。

### 11. Hamamreh 綜述 ✗
- 讀法：本次下載 pubpub 匯出 PDF，只有封面、摘要與參考文獻；正文附件（NVIDIA_Aerial.pdf）沒有取得。
- 摘要原句："7× increased cell capacity, and 3.5× higher power efficiency per cell compared to traditional CPU-based vRAN architectures."
- 是否列出 peak／average：未確認。

### 12. NVIDIA Aerial 原始文件（定義本身）
- 25-3 Multicell Capacity（本次開頁，✓）："Supports 500us L2 processing budget and 7 beam peak and average patterns as defined below using 100MHz:"；4T4R 表：Max PxSCH PRB 270／132；層數 4DL/2UL；DL 1544.14／558.90 Mbps；UL 196.70／79.91 Mbps；"BFP9: 20 4T4R Peak cells / 20 4T4R average cells"；"Performance achievement is measured by running L1 in steady-state traffic mode"。
- 24-1（◐ 附錄甲 Q40–Q49）："BFP9: 4 4T4R peak / 8 4T4R avg cells"（A100＋CX6）；DL 1469.14／523.10 Mbps。
- 不同版本 DL 吞吐不同（24-1 為 1469／523，25-3 為 1544／559），引用時要寫版本。
- 搜尋摘要（◐）：24-2.1 的 features 頁有一行「Up to 10 peak cells / Up to 20 average cells (50%)」，似把 average 說成約 50% 負載；該頁本次回 404，未親見。
- 另，NVIDIA 論壇（◐ 搜尋摘要）有工作人員說 24-3 沒有在 A100X／A100 上做 benchmark；26-2 Software Manifest 已把 A100、A100X、AX800 列為 EOL（附錄丙第 109 行）。

## 三、結論

1. **沒有找到任何論文把 NVIDIA 的 peak／average cell 樣式當成實驗中重播的 PHY 流量。** 跑真 Aerial 的論文（Beaver、Villa dApps、Eunoia、X5G）都用自選的滿載 test vector、TestMAC 自建情境或單 cell iPerf。
2. 「每 GPU 幾個 cell」這類數字**有人引用，但主要是背景或容量估算**：Weaver、X5G、Eunoia 是背景句；Gemmi 等用來算每台伺服器的 MHz 容量。
3. 唯一把 peak／average 的**區分本身**拿來定負載參數的是 C2AIR（每 cell 9／18 SM、peak＝2×average），而且只在數值模型裡，沒有跑 RAN 軟體；它用的是 A100X 23-1 的 6／12，不是 A100＋CX6 的 4／8。
4. 所以**不能寫成「常見做法」**。可以寫的是：這組數字是廠商在穩態測試樣式下標的容量，有先例拿它當參考點或換算依據。
5. 與本機「查證_1127_流量倍率的依據.md」的結論一致：我們的 ×22 不能寫成「等於 NVIDIA 的 8 個 average cell」（NVIDIA 4T4R 上行是 2 層；以上行吞吐算 ×22 約 1.5 個 average cell）。若要拿 peak／average 當參考，只宜寫成「量級參照」。

## 四、建議論文用句（擇一）

- 中文：「NVIDIA Aerial 的發行說明在穩態測試樣式下，標示一張 A100 可承載 4 個 peak 或 8 個 average 的 100 MHz 4T4R cell [Aerial 24-1]；既有 AI-RAN 研究多只把這類每 GPU cell 數當作背景或容量換算的依據 [C2AIR, Weaver, X5G, Gemmi]，就我們所查，尚無研究將其作為實驗中的實體層流量，本文亦僅以之作為負載量級的參照。」
- English: "NVIDIA's Aerial release notes rate one A100 at four peak or eight average 100 MHz 4T4R cells under a steady-state test pattern [Aerial 24-1]; prior AI-RAN work cites such cells-per-GPU figures only as background or to size RAN demand in analytical models [C2AIR, Weaver, X5G, Gemmi], and, to our knowledge, none replays these profiles as experimental PHY traffic, so we use them only as an order-of-magnitude reference for our load level."

## 五、讀了什麼、讀多少

- 本機：`論文搜尋/RAN_01、02、03、04、12、15、16、20、21、24*.md`（關鍵詞掃）；`規範與產業文件_來源研讀紀錄/附錄甲`（第 21–80、230–300、520–550、640–700、800–810、3170–3180 行）；`附錄乙`（第 393–470、927–972、1604–1630 行及全檔 "peak" 掃描）；`查證_1127_流量倍率的依據.md`（全檔掃描）。本機沒有這些 RAN 論文的全文 PDF。
- 網路（本次打開）：
  - https://arxiv.org/html/2611.08739 （前 100,000 字）
  - https://arxiv.org/html/2609.35276v1 （前 100,000 字）
  - https://arxiv.org/pdf/2512.06493 （下載轉文字；§5 多 cell 段＋關鍵詞掃）
  - https://arxiv.org/pdf/2610.15404 （下載轉文字；§1、§4 全段）
  - https://arxiv.org/pdf/2603.28680 （下載轉文字；§III、Table I、參考文獻）
  - https://arxiv.org/pdf/2608.04338 （OCUDU GPU 論文；關鍵詞掃，無 peak／average、無每 GPU cell 數，未列入總表）
  - https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/release_notes/multicell_capacity.html （整頁）
  - pubpub 匯出的 Hamamreh 綜述（只有摘要與參考文獻）
- 只看到搜尋摘要（◐）：NVIDIA DOCOMO 部落格、Aerial 24-2.1 features 頁（404）、Aerial SDK 22-4／23-1／23-3／23-4 performance 頁、NVIDIA 開發者論壇。
- 搜尋用語：「"peak cells" "average cells" Aerial A100」「"4 peak cells" OR "8 average cells"」「"12 average" "6 peak" A100X」「"Multicell Capacity" … cited」「cells per GPU AI-RAN」等；結果幾乎全是 NVIDIA 文件本身，加上 C2AIR。
- 沒做的：Google Scholar 的「被引用」反查（無法自動化）；IEEE Xplore／ACM DL 付費全文；AI-RAN Alliance 與 O-RAN 白皮書只靠本機既有筆記，沒有新找到使用 peak／average 的段落。
