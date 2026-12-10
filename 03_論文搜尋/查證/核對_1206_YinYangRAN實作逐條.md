# 核對（12-06）：YinYangRAN 原文 vs 本文實作，逐條

> 建立：2026-12-06 01:54（主機時鐘，`date`）。子代理，只讀寫文件；沒有上 GPU、沒有跑實驗、沒有讀任何評估段（eval_busyB、eval_median2、madrid_1203e 評估窗）的結果。
> 用途：P217 規定「YinYangRAN 相關輪排在主曲線最後，待原文逐條核對完成」，本檔就是那份核對。
> 證據標記：✓＝逐字核過原文（本次以關鍵字在原文文字檔搜尋確認）／◐＝部分或二手／✗＝原文沒有。英文引句一律逐字照抄原文（pdftotext 轉出的字元，含 ϵ、δ、τ 等符號）；跨欄被切斷的句子，已用 `pdftotext -raw` 對同一份 PDF 再確認連續。

## 〇、先講結論（白話）

| 問題 | 答案 |
|---|---|
| 有沒有和原文矛盾、而且會改變正式結果的地方？ | **沒有。** 正式上機用的 YYR-Lite 決策規則（式 8）、可靠度約束（τ1＝0.005 分位 ≥ 1−ε）、估計器結構、損失函數、δ＝1 s、ε 在原文範圍內，都對得上。 |
| 有沒有程式與原文不一致的地方？ | 有 4 處，**都不影響正式輪**或影響很小：(1) Full 的終端成本預設為 0（原文是 Δ(s̃T, aT)）——Full 沒上機，r＝0 時也等於 0；(2) 估計器用全批次 Adam，原文寫 "stochastic gradient descent"；(3) 估計器的上段分位（0.7／0.8／0.9）互相交叉——決策只用最低分位，不受影響；(4) 原文 §VI 寫嚴格 ">"、式 (8) 寫 "≥"，我們的 Lite 用 "≥"，只有恰好相等時才不同。 |
| 有沒有「不是不一致、但會影響結果」的地方？ | 有 2 處，要寫進論文限制：(A) 估計器的訓練資料是在第二層 **all**（訓練全放行）下收的，正式比較的「YinYangRAN＋本文第二層」用的是同一個估計器，干擾比收資料時小，所以份額偏保守，**對它的訓練端不利**；(B) 在 τ1＝0.005 的規則下，本平台資料的 32 SM 幾乎不可能過關（見第三節），**所以 YinYangRAN 96% 的時間停在 48 SM，表現接近固定保留 48**。這是原文規則套在我們資料上的結果，不是實作錯誤。 |
| 評估段開跑前要補的 | 新評估窗（eval_busyB、eval_median2）還**沒有**用正式估計器 v3A 產生的 YinYangRAN 軌跡；`v2/traj/` 只有舊評估窗、舊估計器 v2E 的暫定軌跡（尾碼 `_estv2E`）。要先以同一個估計器、ε 0.05 產生新窗軌跡（CPU，讀評估段排程檔當輸入，不是讀結果）。 |

## 一、原文與我們的檔案

- 原文：會議作者版（Zenodo 10686545），`/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/longtrace/papers/yinyang.pdf`；文字副本 `…/scratchpad/yyr_conf_1201/yyr.txt`（兩份 PDF 的 md5 相同：475d8270f80595c5a6219b697f811fa3）。節號 I–VIII。
- 我們的程式（都在 `standalone/results/slotgc_1121/`，下表以 `S/` 表示；`S/v2/` 寫成 `V/`）：
  - `S/yyr.py`（11-26 18:15 最後修改）：直方圖、資料集、估計器 numpy 前向、Lite／Full、輸出排程檔與軌跡。
  - `S/yyr_train.py`、`S/yyr_train.sh`（11-26）：估計器訓練（pytorch 容器、只用 CPU）。
  - `V/yyr_dsall_v3.sh`、`V/yyr_auto_card2_1202.sh`：資料集 A3 的收集（GPU，12-02）；`V/yyr_retrain_v3b.sh`：建資料、訓練、比較、產生 Lite 軌跡。
  - 產物：`S/YYR/YYR_ds_v3A_d1.npz`（17,990 筆）、`S/YYR/YYR_qnet_v3A_d1.npz`、`S/YYR/YYR_qnet_v3A_d1_check.json`、`S/YYR/YYR_train_v3A_d1.log`、`S/YYR/cmpest_v3.txt`。
  - 正式軌跡：`V/traj/yyr_v3_tune_median_main_c16_lite_d1_e005.{npy,json}`（12-02 07:29）＋對應排程檔 `V/yyr/sched_yyr_v3_tune_median_main_c16_lite_d1_e005.txt`。
  - 上機：`V/tune_card1_p191_v1.sh:31`（P191，原樣＝all）、`V/tune_p206_lane_v1.sh:31`（P206，原樣＋chain A）、`V/tune_p208_v1.sh:27–38`（P208，＋ours3e）、`V/run_v3ec.sh:126–128、159`、`V/resv_v2.py:33–37`、`V/w_v2.py:122–127`。
- P191 設定（決策表）：ε 0.05、第二層 all、RCFG=0；P208：同一條軌跡＋ours3e；P214 凍結。

## 二、逐條對照表

「一致？」：同＝與原文相同；自訂＝原文沒給、本文自己定；偏離＝原文有規定、本文不同；被迫＝平台做不到。

### 2.1 決策結構與參數

| # | 項目 | 原文（節號＋逐字英文） | 我們程式（檔名:行號＋值） | 一致？ | 標記 | 自訂理由出處／影響 |
|---|---|---|---|---|---|---|
| 1 | 決策週期 δ | §IV "we operate in the Service and Management Orchestrator (SMO) with a time granularity δ = 1 second or higher"；§VI "the decision period duration δ = 1 s" | `S/yyr.py:279` `--delta` 預設 1.0；`V/yyr_retrain_v3b.sh:16` 帶 `--delta 1`；軌跡 json `delta: 1.0` | 同 | ✓ | — |
| 2 | 動作與份額 | §IV "The normalized SM allocation for the DU at t is denoted by at ∈ A ⊆ [0, 1], where A is a discrete set with all possible allocations" | `S/yyr.py:29` `SMS=[16,24,32,48,64]`、`MSM=84.0`（正規化＝SM 數÷84） | 自訂（原文沒列 A 的值） | ✓（原文沒列值） | 五階出自 P123（依 Weaver、Beaver 以 8 SM 為單位取五階）。影響：份額上限 64/84≈0.76，原文的 A 可到 1；本平台各方法同受此限 |
| 3 | A40 的 SM 總數 | 原文沒有（原文是 A100） | `S/yyr.py:29` `MSM=84.0` | 自訂 | ◐（84 是 A40 公開規格，03 檔 2882 行標 ◐） | 只影響成本式的比例尺；Lite 不用成本 |
| 4 | 狀態與流量特徵 | §IV "we let ϕt = Φ(Tt−1 , D) be a 2-dimensional histogram of the DU contexts (TBs per TTI: SNR and size) that characterize the observed traffic, where D is the number of histogram bins in each dimension. Consequently, we define the system state as st = (ϕt , at−1 ) ∈ S" | `S/yyr.py:35–39`（一維：每上行時槽碼塊數，5 格，邊界 `EDGES=[64,128,256,384]`，第 29 行）；`:172–174` `plan_phi`：決策 t 用第 t−1 週期的直方圖 | 偏離（被迫） | ✓ | 本平台 SNR 固定，只剩大小一維（`S/yyr.py:8`）。少一維，問題較簡單，對它有利（小）。時間關係（用上一週期）與原文相同 |
| 5 | 直方圖的數值尺度 | 原文沒有給 Φ 的正規化 | `S/yyr.py:31` `NREF=400`；`:39` 各格時槽數 ÷（400×δ） | 自訂 | ✗（原文沒有） | `S/yyr.py:9–11`；03 檔 1234 行：DDDSUUDDDD 每秒恰 400 個上行時槽，列和 ≤1 |
| 6 | D | §VI "We set the size of the traffic characterization histogram to D = 5" | `S/yyr.py:29` 4 個邊界＝5 格 | 同（每一維 5 格；我們只有一維） | ✓ | — |
| 7 | 可靠度 ζ | §IV "We now denote the ratio of TBs timely processed before their latency target at t by ζ(st , at ), also referred to as reliability." | `S/yyr.py:49–60`：每週期「1 ms 內解完的上行時槽比例」；暖機前 200 列與碼塊 0 的列不進標籤（`skip=200`）；少於 20 個時槽的週期不當樣本（`minn=20`） | 偏離（以時槽代 TB） | ✓ | P5（11-26 已記：「參考其定義、改以時槽計」）。本平台每時槽解一批碼塊、沒有 TB 層級的期限紀錄。影響中性 |
| 8 | 期限 | §I "keep the processing latency distribution well below 1 ms, a conventional target in 5G [8]"；§III-A "PHY processing latency targets that range from 0.5 to 3 ms" | `S/yyr.py:49` `ddl=1000.0`（µs） | 同（取 1 ms） | ✓ | 本文主引 CloudRIC §2 取最嚴端（03 檔 5.1）；YinYangRAN 為旁證 |
| 9 | 成本式（式 1、2） | §IV "∆(st , at ) = r/δ · (1 − at ) if at ̸= at−1, 0 otherwise"（式 1；文字檔排版為分數與大括號，本行依 12-01 A5.2 已核的寫法）；"C(st , at ) = at + ∆(st , at )"（式 2） | `S/yyr.py:131` `cost = A[i]/MSM + (rd*(1−A[i]/MSM) if i≠ip else 0)`，`rd=r/δ` | 同 | ✓ | 只有 Full 用得到；Lite 不用 |
| 10 | 約束形式 | §IV 式 (3) "γ τ [ζt (st , at )] > 1 − ϵ"；§V-C "we consider the lowest quantile τ1 = 0.005 to be higher than the reliability target, i.e., q̂τ1 > 1 − ϵ"；式 (7)(8) "ζ̂(st , at , τ ) ≥ 1 − ϵ" | `S/yyr.py:127–129` `feasible`：Lite／Full 線上用 `>=`，Full 離線用 `>`（`strict=True`，第 155、163、164 行）；`:88` 取第 0 個輸出＝τ1＝0.005 | 同（式 7、8 的 ≥） | ✓ | 原文自己 §VI 寫 ">"、式 (8) 寫 "≥"；我們照式子。兩者只在輸出恰好等於 1−ε 時不同，估計器輸出是連續值，影響可忽略 |
| 11 | ε（正式值） | §VI "Unless otherwise stated, we set ϵ = 0.1"；圖 9 刻度 "e = 0.01 e = 0.05 e = 0.1 e = 0.15 e = 0.2 e = 0.25"（✓ 12-01 A5.2，本次見文字檔第 140 行同列）；§VI-D "attains the reliability target (ϵ = 0.01)" | 軌跡 json `eps: 0.05`；`V/tune_card1_p191_v1.sh:31` 用 `…_e005` | 自訂值，但在原文掃描範圍內 | ✓ | P168 選參（原文值 0.1、前後 0.05／0.02，在調整段依規則選 0.05，標「未達限制」）；P191／P208／P217 沿用。原文值 0.1 只在選參表 |
| 12 | 重設時間 r | §VI "we conservatively set r = 0.5 s"；§III-D "re-configuring a MIG partition in the target GPU takes 6.9 seconds, against the 0.266 seconds of re-allocating SM resources using MPS" | 軌跡由 `yyr.py plan --r 0.5` 產生（`V/yyr_retrain_v3b.sh:30`），但 Lite 不用 r；上機 `RCFG=0`（`V/run_v3ec.sh:159` 預設 0；`V/tune_card1_p191_v1.sh:31`、`V/tune_p206_lane_v1.sh:31`、`V/tune_p208_v1.sh:27` 都明寫 0） | 被迫（致動不同，見 #14） | ✓ | P107 Q5＝乙（RCFG＝0，RCFG＝500 不跑不報）；P136／P160：Green Context 切換約 10 µs，r/δ→0 |
| 13 | 重設期間 | §III-D "It is worth noting that during the re-configuration process the GPU cannot run any task."；"we let the higher-priority DU fall back to software processing, e.g., using available CPU cores in the O-Cloud" | 沒有停頓、沒有 CPU 後備（`V/w_v2.py:122–127` 的停頓視窗只在 `--rcfg>0` 時啟用） | 被迫 | ✓ | 對它有利（實體層不必退回 CPU、AI 不停） |
| 14 | 份額的致動 | §III-D "we advocate for a dynamic MPS-based GPU resource allocation method"；§VI "we implement an interface between the GPU driver and the IMS, to control the allocation of SM resources" | Green Context 階：實體層讀軌跡 json 的 `plan`（排程檔第 3 欄＝該秒份額，`S/yyr.py:176–181`；`V/run_v3ec.sh:126–128` 把 PHYSCH 換成該檔，並檢查來源流量檔相同）；AI 端讀同一條 0.5 ms 格點軌跡（`S/yyr.py:180`、`V/resv_v2.py:33–37`），在步與步之間切換 | 被迫（機制替換） | ✓ | P59、P160：論文寫明「份額改以 Green Context 切換」。AI 端最慢晚一步才讓出（50–390 ms），對它不利；切換本身幾乎免費，對它有利 |
| 15 | 演算法版本 | §V "YinYangRAN-Lite, a simplified version of YinYangRAN-Full suitable when r/δ → 0 (§V-B)"；§V-B "the objective is to select greedily the minimum SM allocation for the DU at that satisfies the reliability constraint"；§VI-C "when we δ = 1 min, YYR-Lite provides the same performance as YYR-Full" | 正式只跑 Lite：`S/yyr.py:133–137`（`lite`）；`V/yyr_retrain_v3b.sh:30` `--alg lite` | 同（原文為 r/δ→0 指定的版本） | ✓ | P136（研究者：只稱 YinYangRAN、不提 Full／Lite）；r＝0 時 Full＝Lite 已在 3,600 週期上驗證 100% 相同（12-01 A1，04 檔 4435–4462 行）。論文仍要寫明原文主推的是 Full |
| 16 | 第 0 週期與無可行份額 | 原文沒有 | `S/yyr.py:129`（無可行→最大階 64）、`:135`（第 0 週期→64） | 自訂 | ✗（原文沒有） | `S/yyr.py:129` 註解「原文未述，本文設定」。偏保守、影響小 |
| 17 | 線上資訊 | §VI "receives DU load data ϕt through O1 interface" | 軌跡是離線算的，但每個決策只用上一週期的直方圖（`S/yyr.py:172–174`），等同線上 | 同 | ✓ | 03 檔 757、780 行已核：不用未來資訊 |

### 2.2 YYR-Full（有程式、正式輪沒有用）

| # | 項目 | 原文 | 我們程式 | 一致？ | 標記 | 影響 |
|---|---|---|---|---|---|---|
| 18 | 離線 DP（式 6） | §V-A "J˜t (s̃t ) := min E C(s̃t , at ) + J˜t+1 (s̃t+1 )"（文字檔排版拆行；12-01 A5.2 已核）；"ζ̃t (s̃t , at , τ ) > 1 − ϵ" | `S/yyr.py:139–145` `dp`；離線用嚴格 `>`（`:155`） | 同 | ✓ | — |
| 19 | 終端成本 | §V-A "where J˜T (s̃T ) := ∆(s̃T , aT )"；"The termination cost is defined as the re-configuration cost of a predefined termination action aT" | `S/yyr.py:139–142`：`i_term=None` 時 `J[T]=0`；`full()`（`:147`）預設 `i_term=None`，`plan` 指令沒有參數可改 | **偏離（未記載）** | ✓ | Full 沒上機（P136）；r＝0 時 Δ≡0，兩者相同。**對正式結果沒有影響**。若日後要跑 r＞0 的 Full，需給終止動作 |
| 20 | 線上一步前瞻（式 7） | §V-A "min C(st , at ) + J˜t+1 (ϕ̃t+1 , at ) s.t. ζ̂(st , at , τ ) ≥ 1 − ϵ"（12-01 A5.2 已核） | `S/yyr.py:160–165` | 同 | ✓ | — |
| 21 | 預期流量 ϕ̃ 的來源 | §V-A "We define ϕ̃ = {ϕ̃0 . . . ϕ̃T −1 } as the sequence of expected traffic demands"（來源沒寫；§VI-B 以 "a zero-mean Gaussian error with variance σ 2" 模擬誤差） | `S/yyr.py:147–166`：`ar:H`（自迴歸）、`persist:H`、`oracle:σ`、`file:`；自迴歸與 persist 改成每週期滾動重算 | 自訂 | ◐（原文沒交代預測器） | `S/yyr.py:14–18` 註記。Full 沒上機，無影響 |

### 2.3 可靠度估計器

| # | 項目 | 原文 | 我們程式 | 一致？ | 標記 | 自訂理由出處／影響 |
|---|---|---|---|---|---|---|
| 22 | 網路結構 | §VI "we use a neural network with two convolutional layers of 8 and 4 filters of dimension 3x3, respectively, and two fully connected layers of 256 units each. The convolutional layers receive as input the traffic characterization ϕ and the fully connected layers receive the output of the convolutional layers plus the selected action at ." | `S/yyr_train.py:20–24`：`Conv2d(1,8,3,padding=1)`、`Conv2d(8,4,3,padding=1)`、`Linear(4·D+1,256)`、`Linear(256,256)`、輸出 `Linear(256,10)`；全連接吃卷積輸出＋`a/84`；numpy 前向 `S/yyr.py:75–88` | 同（層數、濾波器數、單元數、輸入接法） | ✓ | 輸入是 1×5（原文圖 8 標 "(DxD)"），3×3 卷積只有中間一列起作用：名義相同、實質一維卷積（11-26 已記 Y6） |
| 23 | 激活函數 | 原文沒有 | ReLU（`S/yyr_train.py:24`） | 自訂 | ✗ | 影響小 |
| 24 | 分位數個數 N 與 τ1 | §VI "we learn N = 10 quantiles"；"we consider the lowest quantile τ1 = 0.005" | `S/yyr.py:29` `TAUS=[0.005,0.1,…,0.9]`（10 個） | 同（N、τ1）；其餘 9 個分位自訂 | ✓（N、τ1）／✗（其餘分位原文沒列） | `S/yyr.py:19`。決策只用 τ1 |
| 25 | 損失 | §V-C "we consider the quantile Huber loss [27]"；式 (12)(13)；"Finally, the quantile Huber loss can be derived by introducing ρκτ (u) in eq (9)" | `S/yyr_train.py:26–27`：`|τ−1{u<0}|·Huber_κ(u)/κ`，`u=z−q`，各分位相加取平均 | 同 | ✓ | — |
| 26 | κ | 原文沒有給值 | 從 0.002／0.01／0.05 以時間分塊留出資料的 τ1 pinball 挑最小（`S/yyr_train.py:46、55–60`）；v3A 選 **0.002**（`YYR_qnet_v3A_d1_check.json`） | 自訂 | ✗ | `S/yyr_train.py:7`。11-26 Y7 已記 |
| 27 | 最佳化 | §V-C "Thus, we train ζ̂(·) using stochastic gradient descent to minimize the following joint objective"（式 11） | `S/yyr_train.py:32–34`：Adam、學習率 1e-3、**全批次** 2,000 回合 | **偏離** | ✓（原文句子已以 `pdftotext -raw` 確認連續） | 11-26 Y7 寫成「原文未給」，不精確：原文有寫 SGD，只是沒給學習率與回合數。影響小，但論文要改寫為「以 Adam 全批次最小化同一個目標（式 11）」，不能寫「照原文」 |
| 28 | 輸入正規化、輸出偏置 | 原文沒有 | 逐格除以訓練資料標準差 `xs`（`S/yyr_train.py:30`）；輸出偏置設為平均可靠度（`:31`） | 自訂 | ✗ | `S/yyr_train.py:13` |
| 29 | 訓練資料 | §VI "We train ζ̂(·) offline considering diverse traffic loads and SNR patterns obtained from real-world traces introduced in §III-C." | 資料集 A3：第一層 static:16／24／32／48／64 × 第二層 **all** × 調整段 tune_median、tune_busy 各 1,800 s（`V/yyr_auto_card2_1202.sh:8、14、40`；`V/yyr_dsall_v3.sh:3–8`），新 TDD DDDSUUDDDD、Madrid II-816；17,990 筆 | 同（真實流量、離線、多種負載），少 SNR | ◐（"diverse traffic loads" 有、SNR 沒有） | P162／12-01 A4：改用 all 是為了去掉本文第二層對對照的影響。只用調整段 ✓ |
| 30 | 品質檢查 | 原文沒有 | 時間分塊留出（每 60 s 一塊、每 5 塊留 1，`S/yyr.py:98–100`）；閘門：τ1 pinball 不劣於「每階常數」基準、ε 0.1／0.01 錯放率 ≤ 5%（`S/yyr_train.py:71`） | 自訂 | ✗ | v3A 結果（`YYR_train_v3A_d1.log`）：留出 τ1 涵蓋率 0.0106（標稱 0.005）、pinball 0.002061 對基準 0.002918、錯放率 ε0.1 0.06%／ε0.01 0.95%，**通過**；錯擋率 51.6%／33.8% |
| 31 | 分位單調性 | 原文沒有要求（但分位數本來應單調） | 訓練資料上各分位涵蓋率：0.005→0.005、0.1→0.084、…、0.6→0.402、**0.7→0.785、0.8→0.761、0.9→0.670**（`YYR_qnet_v3A_d1_check.json` 的 `train_cover`） | **品質問題（未記載）** | ✓（數字讀自檢查檔） | 上段三個分位互相交叉、0.7 以上嚴重偏離。決策只用 τ1，**不影響份額**；但不可把估計器的其他分位拿來畫圖或當證據 |

### 2.4 上機與第二層

| # | 項目 | 原文 | 我們 | 一致？ | 標記 | 影響 |
|---|---|---|---|---|---|---|
| 32 | 共置的 ML | §III-A "we deploy the TES-RNN model [21]"；§VI "We also let the same ML model we introduced in §III to concurrently use the spare GPU resources of the O-Cloud." | 波束／QoE 推論（有期限）＋三種模型的定期重訓；原樣＝第二層 all（`V/tune_card1_p191_v1.sh:31`、`V/tune_p206_lane_v1.sh:31`）；＋本文第二層＝ours3e（`V/tune_p208_v1.sh:27–38`） | 被迫（情境不同） | ✓ | 原文沒有第二層、ML 沒有期限。P191：A 組原樣＝all；P208：＋ours3e |
| 33 | 估計器與第二層的搭配 | — | 估計器在 all 下收資料；「＋ours3e」那組沿用同一估計器 | 本文搭配 | ✓（資料來源讀自 npz 的 `files`） | 見第三節 (A)：對＋ours3e 偏保守 |
| 34 | 切小片 m | 原文沒有 | YinYangRAN 兩種都是 m＝1（`V/run_v3ec.sh:139`：MICRO 只支援 st1） | 本文平台限制 | ✓ | P208 已記：三者不完全只差第一層 |
| 35 | 第二層訓練接續（chain A） | 原文沒有訓練 | P206、P208 用 `run_v3ec.sh`＋`CHAINW=1`；P191 那一輪沒有 chain A | 本文設定 | ✓ | P206 已查：有無 chain A，達成率都是 0%（不是接續問題） |

## 三、兩個會影響結果的地方（不是不一致，但要寫進限制）

**(A) 估計器在 all 下訓練，用在＋ours3e 時偏保守。** 收資料時第二層全放行（平均十幾個訓練同跑），實體層受的干擾比 ours3e 大；同一個份額下，＋ours3e 的真實可靠度會比估計器以為的高。方向：份額偏大、留給 AI 的偏少，**對「YinYangRAN＋本文第二層」的訓練端不利、對實體層有利**。大小沒有量（要量得在 ours3e 下另收一組資料，即 A4 設計裡的 OURS=1 對照組，沒跑）。

**(B) 在 τ1＝0.005 的規則下，32 SM 幾乎過不了。** 資料集 A3 各固定份額的每秒可靠度（本次以 `nice -n 19`、`ulimit -v 8000000` 讀 npz 計算，✓）：

| 固定份額 | 樣本 | 平均可靠度 | 0.5% 分位 | 每秒 ≥0.95 的比例 |
|---|---|---|---|---|
| 16 | 3,598 | 0.742 | 0.010 | 6.5% |
| 24 | 3,598 | 0.880 | 0.340 | 31.0% |
| 32 | 3,598 | 0.946 | 0.517 | 70.3% |
| 48 | 3,598 | 0.998 | 0.957 | 99.7% |
| 64 | 3,598 | 1.000 | 0.993 | 100% |

ε＝0.05 要求「最低 0.5% 分位 ≥ 0.95」，32 SM 的 0.5% 分位只有 0.52，所以估計器在 tune_median 的每個週期都判 32 不達標（抽 360 個週期，估計器在 32 SM 的輸出最大 0.936）。結果軌跡 95.8% 的時間在 48、4.2% 在 64、平均 48.7 SM、換階 137 次（軌跡 json）。這是原文的分位規則套在本平台資料上的直接結果，不是估計器出錯；也解釋了為什麼選參表裡 YinYangRAN ε0.05（吞吐 0.762、實體層 0.040%）和固定保留 48（0.773、0.095%）幾乎一樣。論文可以寫：「在本平台上，YinYangRAN 的機率約束使它幾乎都選 48 SM」。

另：舊估計器 v2E（第二層 ours2、舊 TDD）在同一段流量、ε 0.05 下平均 42.4 SM，新估計器 v3A 為 48.7 SM，逐週期相同只有 67.9%（`S/YYR/cmpest_v3.txt`）。所以「估計器在什麼條件下收資料」對 YinYangRAN 的份額影響大約 6 SM，屬於 (A) 這類的敏感度。

## 四、既有筆記需要更正的一句

- 04 檔 3.2 差異表 Y7 與 C.3 (iii) Y-7 寫「最佳化器與回合數：原文未給，無從比」。原文 §V-C 有寫 "we train ζ̂(·) using stochastic gradient descent"；更精確的說法是「原文寫 SGD、未給學習率與回合數；本文用 Adam 全批次」。本次依規定不改該檔，只記在這裡。
- C.3 (vi) 寫「κ 最後挑了哪個值……這次讀的檔案沒有 ✗」：v3A 已挑 κ＝0.002（訓練 1,483 s），見 #26。

## 五、待辦（不屬本次範圍，只列出）

1. P217 的 YinYangRAN 評估輪開跑前：用 `yyr.py plan --est qnet:YYR/YYR_qnet_v3A_d1.npz --alg lite --eps 0.05 --delta 1` 在 `madrid_1203e` 的 eval_busyB、eval_median2 排程檔產生軌跡（CPU）；`run_v3ec.sh:128` 會檢查軌跡來源與本輪流量檔相同。現有 `…eval_busy…_estv2E`、`…eval_median…_estv2E` 是舊窗、舊估計器，不能用。
2. 若論文要引用「Full 的終端成本」或要跑 r＞0 的 Full：先補 `i_term`。
3. 論文文字：#27 的 SGD、#31 的分位交叉（只用 τ1）、第三節 (A)(B) 寫入限制或補充資料。

## 六、本次做了什麼、沒做什麼

- 讀：原文文字檔全文（846 行）；`yyr.py`、`yyr_train.py`、`yyr_train.sh` 全檔；`yyr_retrain_v3b.sh`、`tune_card1_p191_v1.sh` 全檔；`run_v3ec.sh`、`resv_v2.py`、`w_v2.py`、`tune_p206_lane_v1.sh`、`tune_p208_v1.sh`、`yyr_dsall_v3.sh`、`yyr_auto_card2_1202.sh` 的相關行；訓練紀錄、檢查檔、cmpest、正式軌跡 json；04 檔 YinYangRAN 各節、決策表 P59／P64／P107／P136／P160／P164／P191／P206／P208／P214／P217。
- 算：資料集 A3 各份額的可靠度分布、估計器在 tune_median 360 個週期的輸出（numpy，主機 CPU，nice 19，數秒）。
- 沒做：沒上 GPU、沒改任何程式、沒讀評估段任何結果；圖 9、11、12 的數值沒有從圖上讀。
