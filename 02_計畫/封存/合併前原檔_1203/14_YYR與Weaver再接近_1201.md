# 14　YinYangRAN 與 Weaver 再接近原文（P162；CPU 部分＋設計）

> [8a1fe1·c39cc8]　2026-12-01（主機時鐘）。依據 P162（研究者 12-01 同意）、P136、P147、P156、P159、P160（含 12-01 更正）、P161。
> 本次**只做 CPU 與設計**：沒有碰 GPU、docker、MPS、Kubernetes；兩張卡正在跑只用 stream 重量（sp_remeasure_card1/2_1201.sh），本次指令都用 `nice -n 19`＋`ulimit -v 8000000`＋`taskset -c 28-29`。
> 標記：✓＝這次親自從原文文字檔（空白正規化後搜尋）逐字抄出，或親自跑出的數字；◐＝推論或估計；✗＝找過沒有。
> 原文文字檔：YinYangRAN 會議版作者版＝scratchpad `yyr_conf_1201/yyr.pdf`（md5 475d8270…，＝11-24 從 Zenodo 10686545 取得的同一份）與 `yyr.txt`；Weaver＝scratchpad `pdfs/2609.35276.txt`（arXiv 2609.35276v1）。
> 程式路徑：`V/`＝`standalone/results/slotgc_1121/v2/`，`S/`＝`standalone/results/slotgc_1121/`。

---

## 〇、先講結論（白話）

| 項目 | 結果 | 一句話 |
|---|---|---|
| A1　r＝0 時 Full 與 Lite 是否相同 | **完全相同**：新調整段 3600 個週期 × ε 0.1／0.05／0.02 × 兩種預期方式，逐週期 100% 相同（0 個週期不同） | 公式上 r＝0 時重設成本消失，Full 的「未來成本」對每個動作都一樣，只剩「選最小可行份額」＝Lite。對照組：舊窗 r＝0.5 時兩者只有 78.6% 相同，所以這個比對不是空的 |
| ②　預知未來需求版本 | 4 個新窗的軌跡已產生（`traj/yyr_v3_<窗>_main_c16_oracle_d1`），run_v3e 的來源檢查模擬通過 | 每秒取尖峰需求 → 平均保留 54.9–63.2 SM，**約為平均需求的 3 倍**（Weaver 原文說它多保留 2.4–2.7 倍，方向一致） |
| 新資料的 Lite 軌跡 | 4 窗 × ε 3 個＝12 條**暫定**軌跡（`…_lite_d1_e*_estv2E`，用舊估計器） | 舊估計器是舊 TDD、兩者並用優先權、第二層 ours2 下量的資料訓練的，**必須重訓**；正式軌跡等 ③ |
| ③　估計器去偏 | 上機腳本 `V/yyr_dsall_v3.sh`（卡 1 或卡 2 由 CARD 指定）、CPU 腳本 `V/yyr_retrain_v3.sh` 已寫好、乾跑通過，**未執行** | 預設 5 輪（static:16…64 × 第二層 all、新調整段整段）約 **5.4 GPU 小時**；加對照組（第二層 ours3e）再 5.4 小時 |
| ④　會議原文 | **已有**：會議版作者版（Zenodo 10686545）11-24 就下載過，在 scratchpad；這次再搜尋確認來源，沒有新下載 | RAN_21 筆記仍寫「未讀到會議版」並以博士論文為準——要更新。逐項核對後**沒有實質矛盾**，有 6 處要補或改（見 A4 表） |
| B　Weaver 執行層校準 | 設計＋5 個新檔（前置已跑：三條軌跡已產生），GPU **約 1–1.5 小時**，限時 1 天 | **重要更正**：原文「2.91×」比的是**同一個執行層**下，Weaver 整形 vs NoCtrl 不整形的**決策層**差別，不是「有沒有執行層」。所以設計改成 3 條軌跡 × 2 種執行方式的矩陣：同時能驗證原文表 5 的趨勢，也能回答「執行層本身有沒有幫助」 |

---

## A1　r＝0 時 Full 與 Lite 是否相同（CPU 驗證）

### A1.1 做法
- 流量：新調整段 `S/madrid_1201b/sched_tune_median_main_c16.txt`（3600 s、TDD DDDSUUDDDD）。
- 估計器：現有 `S/YYR/YYR_qnet_v2E_d1.npz`（只是要比兩種演算法的決策結構，估計器相同即可）。
- 指令（`S/yyr.py plan`，輸出放 scratchpad `p162/traj/`，不進正式目錄）：Lite；Full `--r 0 --fc persist:10`；Full `--r 0 --fc ar:10:YYR/YYR_fc_ar_v2_d1.json`。ε＝0.1、0.05、0.02。

### A1.2 結果（✓ 這次跑的）

| ε | 週期數 | Full（persist）與 Lite 相同 | Full（自迴歸預期）與 Lite 相同 | 不同的週期數 | 平均份額（Lite＝Full） | 重設次數 |
|---|---|---|---|---|---|---|
| 0.1 | 3600 | 100% | 100% | 0 | 36.94 SM | 1296 |
| 0.05 | 3600 | 100% | 100% | 0 | 42.37 SM | 1107 |
| 0.02 | 3600 | 100% | 100% | 0 | 48.56 SM | 1041 |
| 對照：舊窗 madrid_1127b、ε 0.1、**r＝0.5**（既有 `traj/yyr_v2_…_lite_d1_e01` vs `…_full_d1_e01`） | 900 | — | 78.6% | 193 | Lite 38.0／Full 40.3 | Lite 352／Full 154 |

「不同時差多少與原因」：r＝0 時沒有不同；r＝0.5 時 Full 少換階（154 vs 352 次）、平均多給 2.3 SM，這是 Full 把重設成本算進去的正常行為。

### A1.3 為什麼相同（原文公式＋程式）
- 原文成本（✓ 會議版式 (1)(2)）："∆(st , at ) = r/δ · (1 − at ) if at ≠ at−1, 0 otherwise"；"C(st , at ) = at + ∆(st , at )"。r＝0 → Δ≡0 → C＝a_t，與上一個動作無關。
- Full 離線（✓ 式 (6)）："J˜t (s̃t ) := min E{ C(s̃t , at ) + J˜t+1 (s̃t+1 ) } … where J˜T (s̃T ) := ∆(s̃T , aT ), s̃t := (ϕ̃t , at−1 )"。Δ≡0 時 J̃_{t+1}(φ̃_{t+1}, a) 對每個 a 都一樣（a 只透過 Δ 影響後續），終端成本也是 0。
- Full 線上（✓ 式 (7)）："min C(st , at ) + J˜t+1 (ϕ̃t+1 , at ) s.t. ζ̂(st , at , τ ) ≥ 1 − ϵ"。第二項是常數 → 等於 "min at s.t. ζ̂(st , at , τ ) ≥ 1 − ϵ"＝Lite 的式 (8)。
- 原文自己的說法（✓）："YinYangRAN-Lite, a simplified version of YinYangRAN-Full suitable when r/δ → 0"。
- 程式（✓ `S/yyr.py`）：`cost()` 在 rd＝0 時回 A[i]/M；`dp()` 算出的 J[t+1][i] 對所有 i 的浮點值相同；`full()` 以 `(cost＋nxt, i)` 取最小 → 最小可行份額，與 `lite()` 的 `feasible()[0]` 相同；`selftest` 也有 `F0 == L` 的斷言（r＝0）。兩者的可行性都用 `≥ 1−ε`（式 7、8 相同）；離線段用的嚴格 `>`（式 6）只影響 J̃，r＝0 時 J̃ 不影響選擇。
- 結論：**P136／P162 的「◐ 依公式推論應相同」改為 ✓（實測 100%）**。論文可寫「本平台以 Green Context 換階（約 10 µs），r/δ→0，原文 Full 在此條件下與 Lite 逐週期相同（已驗證），故稱 YinYangRAN」。

---

## A2　② 預知未來需求版本（oracle）

### A2.1 依據與做法
- Weaver §7.1（✓）："YINYANGRAN [60] represents MPS-based GPU sharing: we grant it oracle knowledge of future RAN demand and size each one-second partition for the peak requirement within that interval. We emulate MPS for the RAN workload rather than enforcing MPS directly, since MPS reconfiguration requires CPU fallback and disrupts RAN operation on our testbed."
- 做法：每 δ＝1 s 取該秒內所有上行時槽的「所需 SM 階」最大值當份額。所需 SM 階＝排程檔第 3 欄（`S/mk1201b.py` → `mkplan2.need_eq`：等效碼塊數在預算內解得完的最小階，16／24／32／48／64）＝「碼塊數→所需 SM 階」的實體層查表。不用估計器、不用 ε。
- 新檔 `V/yyr_oracle_v3.py`（selftest 通過）：輸出格式與 `yyr.py plan` 相同（共用 `yyr.write_plan／summary`），side 檔有 `src`、`plan`、`mean_sm`、`reconfigs`、`under_need_ratio`，另記 `alg=oracle_peak`、`peak_need`、`basis`；拒絕覆寫。
- run_v3e 的來源檢查（`traj:yyr_*` 分支：`same "$SRC" "$V2_SCHED"`、`[ -s "$PHYSCH" ]`）以同樣的 `side()`／`same()` 模擬，對 `tune_median`（tune）與 `eval_busy`（eval）都 **SRCCHECK_OK** ✓。

### A2.2 產出（✓）

| 軌跡（`V/traj/`） | 平均份額 | 重設次數（3600 週期） | 64 SM 的時間 | 低於需求的時槽 |
|---|---|---|---|---|
| yyr_v3_tune_median_main_c16_oracle_d1 | 59.7 | 855 | 78.9% | 0% |
| yyr_v3_tune_busy_main_c16_oracle_d1 | 63.2 | 301 | 94.9% | 0% |
| yyr_v3_eval_median_main_c16_oracle_d1 | 58.4 | 1177 | 71.1% | 0% |
| yyr_v3_eval_busy_main_c16_oracle_d1 | 54.9 | 1515 | 62.2% | 0% |

- 上機：`SCEN=<窗>_main_c16_1201b STAGE=<tune|eval> … run_v3e.sh <名> traj:yyr_v3_<窗>_main_c16_oracle_d1 <策略> RCFG=0`（實體層排程 `V/yyr/sched_yyr_v3_<窗>_main_c16_oracle_d1.txt`）。
- 白話：新資料每 1 秒裡幾乎總有某個時槽要 64 SM，所以「每秒照尖峰」等於多數時間 64 SM。tune_median 的平均需求是 18.98 SM（`madrid_1201b/stats.json` 的 sm_new_mean），oracle 保留 59.7 SM＝3.1 倍；Weaver 原文（✓）："reserves 2.4–2.7× more SMs because each partition must accommodate the peak demand"。方向與量級相近。
- 與原文差異：(a) 原文 YYR 的機制是 MPS，Weaver 也只是「模擬 MPS」；我們用 Green Context 階（RCFG＝0，P160 更正）；(b) 份額集合 16–64（P136 的 A），不是 Weaver 的 8–48 階；(c) 用的是我們的查表，不是 OAI 的 SM 需求。

---

## A3　新資料的 Lite 軌跡＋估計器要不要重訓

### A3.1 暫定軌跡（✓ 已產生，用舊估計器 v2E_d1）

| 窗 | ε 0.1 平均／重設／低於需求 | ε 0.05 | ε 0.02 |
|---|---|---|---|
| tune_median | 36.9／1296／3.9% | 42.4／1107／2.4% | 48.6／1041／1.5% |
| tune_busy | 47.7／606／4.0% | 50.7／434／2.3% | 58.9／750／0.5% |
| eval_median | 35.9／1605／4.5% | 43.0／1228／2.5% | 49.2／866／1.2% |
| eval_busy | 31.3／1615／4.0% | 38.6／1575／2.3% | 47.2／1174／1.2% |

名稱 `V/traj/yyr_v3_<窗>_main_c16_lite_d1_e{01,005,002}_estv2E`（尾碼 `_estv2E`＝暫定）。可以先拿來做相容性測試，**不要當正式數據**。

### A3.2 為什麼要重訓（◐ 推論，未量）
- 估計器的輸入（每秒各碼塊數格的時槽數）在新舊資料是同一套內容：mk1201b 註明「每時槽碼塊、SM 決策…與舊版逐時槽相同（同一窗的前 900 s 與 madrid_1127b 逐列內容一致）」✓。
- 但標籤（每秒在 1 ms 內解完的比例）會變：(1) 新 TDD 每 5 ms 兩個上行時槽連在一起（2000、2500 µs），第二個要排在第一個後面，同一份額下延遲分布不同；(2) 優先權改成只用 stream（P159）；(3) 第二層從 ours2 換成 ours3e，AI 端干擾不同。所以舊估計器在新條件下的分位數是偏的。
- 需要的 GPU 資料＝③ 的資料集 A3（下一節），所以 **③ 同時解決「新 TDD 要重訓」與「第二層不是本文方法」兩件事**。

---

## A4　③ 估計器去偏（GPU 只寫腳本）

### A4.1 設計

| 項目 | 舊（資料集 E，差距 Y6） | 新（資料集 A3） |
|---|---|---|
| 第一層 | static:16／24／32／48／64 各一輪 | 相同 |
| 第二層 | ours2（本文方法）✓ `V/chainV2_s3b.sh` 第 183 行 | **all（全放行，非本文方法）** |
| 流量 | madrid_1127b tune_median（DDDSU，890 s） | madrid_1201b tune_median（DDDSUUDDDD，預設整段 3590 s）；可加 tune_busy |
| 執行程式 | run_v2.sh（兩者並用優先權） | run_v3e.sh（只用 stream，P159） |
| 對照組（選用 OURS=1） | — | static × ours3e 5 輪：與 A3 只差第二層，才能把「第二層」與「TDD／優先權」的影響分開 |
| 估計器代號 | v2E_d1 | v3A_d1（對照 v3O_d1） |

原文依據（✓）："We train ζ̂(·) offline considering diverse traffic loads and SNR patterns obtained from real-world traces introduced in §III-C."——原文沒有第二層，「第二層用非本文方法」是為了去除本文方法對對照的影響，不是原文要求。

### A4.2 腳本（新檔，未執行）
- `V/yyr_dsall_v3.sh`（GPU）：`CARD=1|2 JOBS=<作業檔> [WINS=…] [OURS=1] [DUR=…] [DRY=1]`。
  - 只准卡 1 或卡 2；上機條件照 smoke_v3e_card2.sh：閘門檔 `V/GO_P162_YYR`（研究者看過只用 stream 重量後再建，P162 (3)）、該卡 `MAIN_USES_CARD<n>` 不存在、（卡 2）`WEAVER_TRACK_ON_CARD2` 不存在、連續 90 秒只有 MPS server；noclobber 建旗標、trap 刪除；啟動當掉自動搬走重跑一次；ABORT／TIMEOUT 即停。
  - JOBS 必給（正式比較的 1201b c16 定期重訓作業檔，T 還沒定，本腳本不替你選）。
  - 乾跑 ✓：`CARD=2 … DRY=1 OURS=1` 印出 10 輪指令（例：`SCEN=tune_median_main_c16_1201b CTLARGS= run_v3e.sh Y3A_tune_median_all_s16 static:16 all`）。
- `V/yyr_retrain_v3.sh`（CPU，等資料）：`data`（yyr.py data → `YYR/YYR_ds_v3A_d1.npz`）→ `train`（yyr_train.sh，pytorch 容器只用 CPU、2 核）→ `cmpest`（在新 tune_median 上比 v2E_d1 vs v3A_d1，及 v3O_d1 vs v3A_d1；寫 `YYR/cmpest_v3.txt`）→ `lite`（以 v3A_d1 產生 4 窗 × ε 的正式軌跡 `yyr_v3_<窗>_main_c16_lite_d1_e<ε>`）。`PLAN=1` 乾跑 ✓。
- 判讀：cmpest 逐週期相同 ≥90% 且平均份額差 ≤2 SM →「第二層換掉影響小」；否則以 v3A 為正式估計器並寫進差異表。

### A4.3 GPU 時間（◐）
每輪＝DUR＋起容器前置（LEAD0 40 s＋4 s × 48 容器＝232 s）＋收尾約 1 分鐘。

| 選項 | 輪數 | 估計 |
|---|---|---|
| 預設（tune_median 整段） | 5 | 約 5.4 小時 |
| DUR=1800 | 5 | 約 2.9 小時 |
| WINS 加 tune_busy | 10 | 約 10.8 小時 |
| OURS=1 對照組 | ×2 | 再加同樣時間 |
| 之後 CPU（建資料、訓練、比較、產生軌跡） | — | 約 30 分鐘（訓練 3–6 分鐘 ◐） |

建議：先跑預設 5 輪；cmpest 若顯示差很多，再補 OURS=1 判斷原因。

---

## A5　④ YinYangRAN 會議原文

### A5.1 找的結果
- **會議版全文已有**：Zenodo 紀錄 10686545 的作者版 PDF（10 頁、雙欄、節號 I–VIII），11-24 已下載（`核對_1124_A_基地台類.md` [8]），11-26 稽核、`yyr.py` 檔頭都以它為依據。這次複製到 scratchpad 新目錄 `yyr_conf_1201/`（沒有重新下載）。
- 這次再搜尋一次（只用論文標題）確認公開來源：Zenodo `zenodo.org/records/10686545`（preprint，PDF 可下載）、IMDEA dspace `handle/20.500.12761/1784`（作者版）、第一作者博士論文（dspace 1898）。IEEE Xplore 最終排版版沒有讀（頁碼 721–730 來自 Crossref）。
- **問題在筆記沒更新**：`論文搜尋/RAN_21_2024_YinYangRAN.md` 的「核對程度」仍寫「會議論文 PDF 兩個來源都抓不到」、§7 仍寫「未讀到會議版原文」。下表是逐項核對。

### A5.2 RAN_21 筆記（依博士論文）vs 會議版（✓ 逐字）

| 項目 | 筆記目前寫的 | 會議版原文 | 判定 |
|---|---|---|---|
| 可靠度定義 | 期限內處理完的 TB 比例 | "We now denote the ratio of TBs timely processed before their latency target at t by ζ(st , at ), also referred to as reliability." | ✓ 相符 |
| 重設成本（筆記標「式 5.1 缺項、依上下文還原、待對原文」） | Δ＝(r/δ)(1−a_t)（換組態時） | 式 (1)："∆(st , at ) = r/δ · (1 − at ) if at ≠ at−1, 0 otherwise"；式 (2)："C(st , at ) = at + ∆(st , at )" | ✓ 相符；**刪掉「待對原文」** |
| Full 演算法 | CEC；離線 DP O(T×\|A\|²)；線上一步前瞻 O(\|A\|) | "relies on certainty equivalent control (CEC)"；"has a complexity of O(T × \|A\|2 )"；"its complexity is O(\|A\|)" | ✓ 相符；**要補**：終端成本 "J˜T (s̃T ) := ∆(s̃T , aT )"（預先定義的終止動作 a_T）、離線用預期流量的近似分位數 ζ̃ 且用嚴格 ">"、線上用 "≥" |
| Lite | r/δ→0 時貪心選滿足約束的最小 a | "select greedily the minimum SM allocation for the DU at that satisfies the reliability constraint"（式 8） | ✓ 相符 |
| ε | 預設 0.1；「ε=0.01 也只出現在容量敏感度實驗」 | "we set ϵ = 0.1"；圖 9 刻度 "e = 0.01 e = 0.05 e = 0.1 e = 0.15 e = 0.2 e = 0.25"；圖 13 "attains the reliability target (ϵ = 0.01)" | ◐ **要改**：ε 在圖 9 掃 0.01–0.25，不只容量實驗用 0.01 |
| δ | 1 秒或更長；δ＝1 分鐘時兩者相同 | "time granularity δ = 1 second or higher"；"when we δ = 1 min, YYR-Lite provides the same performance as YYR-Full"（r/δ＝1/120） | ✓ 相符 |
| r | 保守設 0.5 s | "we conservatively set r = 0.5 s" | ✓ 相符 |
| D、N、τ1、網路 | D＝5、N＝10、τ1＝0.005、卷積 8／4 個 3×3、全連接 2×256、quantile Huber | "D = 5 and we learn N = 10 quantiles"；"the lowest quantile τ1 = 0.005 to be higher than the reliability target, i.e., q̂τ1 > 1 − ϵ"；"two convolutional layers of 8 and 4 filters of dimension 3x3, respectively, and two fully connected layers of 256 units each" | ✓ 相符 |
| 流量特徵 | TB 的 SNR × 大小二維直方圖 | "a 2-dimensional histogram of the DU contexts (TBs per TTI: SNR and size)" | ✓ 相符 |
| 估計器訓練資料 | 離線以真實 trace 訓練 | "We train ζ̂(·) offline considering diverse traffic loads and SNR patterns obtained from real-world traces introduced in §III-C." | ✓ 相符 |
| 摘要的「50% 以上」（筆記標「沒有直接讀到摘要、引用前須核對」） | 搜尋結果轉述 | "YinYangRAN can achieve over 50% higher 5G processing reliability than conventional GPU sharing models with minimal impact on co-located ML workloads"；另 §I "a low 50% probability of meeting latency targets" | ✓ **改為已核對** |
| Full vs Lite 數字 | Full ML 吞吐較高；σ→0 約省 20%、σ＝100% 約省 10% | "Note that YYR-Full achieves higher ML throughput than YYR-Lite."；"around 20% cost savings"；"around 10% cost savings in average over YYR-Lite" | ✓ 相符 |
| 容量敏感度 | 20–50 SM | 圖 13 刻度 "20 SMs 30 SMs 40 SMs 50 SMs" | ✓ 相符 |
| MPS／MIG 重設 | 0.266 s／6.9 s | "re-configuring a MIG partition in the target GPU takes 6.9 seconds, against the 0.266 seconds of re-allocating SM resources using MPS." | ✓ 相符（筆記標「§5.1.3」，會議版在 §III-D） |
| CPU 後備 | FlexRAN | "instances of Intel FlexRAN [30] on a CPU pool for fallback DU operation, which is triggered by an LPU broker on top of the LPUs." | ✓ 相符 |
| 所需 SM 1%–80% | 有 | "ranges all the way from 1% to 80% depending on the DU context" | ✓ 相符 |
| 硬體 | Xeon Gold 6240R 16 核＋A100 40 GB | "an Intel Xeon Gold 6240R CPU at 2.4GHz with 16 cores and an NVIDIA A100 GPU"；"NVIDIA A100 GPU with 40 GB of RAM" | ✓ 相符 |
| 基線 | 無 SM 隔離的預設並行（time-sliced） | "deploys both DU and ML workloads on the same GPU using conventional software concurrency methods, i.e., with no SM isolation between them"；§II "time-sliced context switching" | ✓ 相符 |
| §7 引作者第 6 章的限制句 "traffic is predictable throughout the duration…" | 引自博士論文 | 會議版沒有這句（搜 "predictable" 只找到 §III-C "these patterns are predictable as demonstrated in [21]"） | ◐ **要註明**：這句只在博士論文，引用時寫論文出處 |

小結：**沒有和本文重寫版（yyr.py）相衝突的差異**；筆記要做 6 處更新（核對程度、式 (1) 已對、終端成本與嚴格／非嚴格約束、ε 範圍、摘要已核對、第 6 章引句出處）。本次依「不改既有檔」只列在這裡，請主 session 或研究者決定是否改 RAN_21。〔12-01，P164，[8a1fe1·c39cc8]：研究者「照推薦」→ 已依本表更新 `論文搜尋/RAN_21_2024_YinYangRAN.md` 6 處（各標〔更正（12-01，P164）：…〕），並在該筆記 §2 第 4 點補「✓ r＝0 時 Full＝Lite（3600 週期 100% 相同，見 A1）」；更新前備份為同目錄 `RAN_21_2024_YinYangRAN.md.preP164`。〕

---

## B　Weaver「原文條件」執行層校準（設計＋腳本，限時 1 天，未執行）

### B.1 先更正一個前提（✓ 原文）
- 原文表 5 的訓練端與目的："co-locating a synthetic training workload on the same GPU. The workload consists of repeated chains of 64 dependent GEMMs; … M = 20480, N = K = 1024. This allows us to evaluate the impact of RAN control on useful computation while keeping the training-side execution identical across methods."
- NoCtrl 的定義："NOCTRL uses the unmodified OAI MAC scheduler and exposes its raw SM demand without shaping. Both NOCTRL and WEAVER use CUDA Green Contexts to enable co-location with the training workload."
- 結果："WEAVER sustains approximately 1.4 TFLOPS in both scenarios, achieving 2.91× and 1.76× the useful throughput of NOCTRL, and 7.50–7.62× that of YINYANGRAN. This gain follows directly from the more stable reservations"；表 5：YinYangRAN 0.183／0.183、NoCtrl 0.481／0.779、Weaver 1.398／1.374 TFLOPS（"four UEs, 120 s per case"）。
- 隔離違反："An isolation violation occurs when a training kernel still occupies SMs required by the RAN at decoding start. WEAVER reduces the violation rate from 2.7% under NOCTRL to 0.6%"。
- **白話**：2.91× 是「訓練端執行方式完全一樣（都用 tile）」時，**RAN 端整形（決策層）**帶來的差別；NoCtrl 不是「沒有執行層」。所以任務原本寫的「NoCtrl（只有決策層／步邊界讓出）vs 加執行層」對不上原文的 2.91×。下面的設計把兩件事拆開都量。

### B.2 實驗矩陣

| 軌跡（RAN 保留） | 執行：tile（執行層，原文） | 執行：step（只在步邊界讓出＝Weaver 甲） |
|---|---|---|
| NoCtrl：`wv8_wvcal_busy130_cal_n1`（不整形） | ①（表 5 的 NoCtrl 列） | ④ |
| Weaver：`wv8_wvcal_busy130_cal_w`（整形） | ②（表 5 的 Weaver 列） | ⑤ |
| YinYangRAN：`yyr_wvcal_busy130_oracle_d1`（每秒尖峰） | ③（表 5 的 YYR 列） | ⑥ |

- 趨勢一（重現原文表 5）：②／①＞1 且 ②／③＞1（原文 1.76–2.91× 與 7.50–7.62×；我們只要求方向，數值照實報）。
- 趨勢二（原文隔離違反）：② 的違反率 ≤ ①（原文 2.7% → 0.6%）。
- 任務問的「執行層本身有沒有幫助」：②／⑤（以及 ①／④）。
- 每格 3 輪 × 120 s（原文 "120 s per case"）；沒有推論、沒有第二層控制器、只有一個訓練負載（原文表 5 的條件）。這也避開 Weaver 乙 11-30 的失敗原因（常駐 kernel 佔滿暫存器使推論擠不上，S1_設計與差距.md「S3b／S3c」）。
- 延伸（OPT=1）：訓練端換成「以矩陣乘法為主的小型 Transformer」代理：OPT-125M（12 層、d＝768、FFN 3072、序列 512）一步的全部 GEMM 形狀（前向與反向 dX、dW），非 GEMM 運算省略——原文（✓ 附錄 E）"offloads non-GEMM training operations—layer normalization, element-wise activation functions, and GEMV—to idle host CPU cores"，所以 GPU 上本來就只剩 GEMM tile。◐ 這是 GEMM 形狀代理、不是真的學習；原文真訓練的結果（L40S、OPT 系列、83% vs 67%）是另一組實驗，本校準不宣稱重現它。
- 為什麼不用真的 PyTorch Transformer 訓練：tile 准入要能在每個 GEMM 的中間切塊、每塊選 context；PyTorch autograd 一次發射整串 kernel，切不進去（w_v8.py 檔頭已記「PyTorch 的前向在一次呼叫內連續發射所有 kernel，中途換 context 須改模型程式」）。

### B.3 前置（CPU，✓ 已跑：`V/wvcal_prep_v1.sh`）
流量：新調整段 tune_busy_main_c16 切 [600,730) s（130 s，51,113 列）→ `V/wvcal/sched_wvcal_busy130.txt`。三條軌跡前 120 s 的統計：

| 軌跡 | 平均保留 | AI 平均可用 | 轉換次數（每秒） | 不變區段中位 |
|---|---|---|---|---|
| NoCtrl cal_n1（--noshape --decr 1） | 9.8 SM | 74.2 SM | 45,829（381.9/s） | 0.5 ms |
| NoCtrl cal_n30（--noshape --decr 30，敏感度用） | 26.0 SM | 58.0 SM | 7,668（63.9/s） | 15 ms |
| Weaver cal_w（thr 320／decr 30／hcap 32、lead 0） | 25.7 SM | 58.3 SM | 6,711（55.9/s） | 15 ms |
| YinYangRAN oracle（1 s 尖峰） | 62.9 SM | 21.1 SM | 14（0.1/s） | 2000 ms |

- 觀察（◐）：Weaver 比 NoCtrl（cal_n1）少 6.8 倍轉換（原文 4.0–4.9 倍），平均保留多 2.6 倍（原文「幾乎相同」：14.4 vs 14.2）——因為我們的 NoCtrl 每時槽都可以降階，原文 OAI 的原始需求本身比較平滑。若把 NoCtrl 換成有降階遲滯的 cal_n30，轉換只差 1.14 倍。這兩點報告要寫明：NoCtrl 選哪一條會影響趨勢一的大小。主矩陣用 cal_n1（最接近 "raw SM demand without shaping"）。
- 我們的轉換頻率（每秒幾十到幾百次）比原文（每秒 0.1–1.2 次）高兩個數量級（16 個同步 cell 疊加、0.5 ms 時槽），這正是「頻繁打斷」的條件。

### B.4 腳本（新檔；只有 prep 執行過）

| 檔案 | 作用 | 重用 |
|---|---|---|
| `V/wvcal_prep_v1.sh` | 切流量、三條軌跡（CPU，已跑） | `yyr.py mktraffic`、`weaver_shape_v8.py shape`（Weaver 甲同一工具、--noshape）、`yyr_oracle_v3.py` |
| `V/wvcal_gemm_v1.py` | 訓練端工作者（PyTorch）：`--work chain\|opt125m`、`--exec tile\|step`、`--role lut` 部署前查表；Green Context 8…80 共 10 個（84＝不發射）；記錄每塊 GPU 執行區間（每 context 錨點事件換算）、跨槽、有效吞吐；數值核對（切塊 vs 不切塊） | `gctx2.GC`＋`syncmode`（與 w_v8.py 相同的初始化順序）、`resv_v8.traj`（軌跡）；准入條件照 Weaver 乙的原文 E4 設計（S1_設計與差距.md 第二節）但改在 PyTorch 端做 |
| `V/wvcal_run_v1.sh` | 一輪：實體層容器（ldpc_slot_hp，MPS 0＋stream −5，指令照 run_v3e.sh）＋一個訓練容器（MPS 0、預設 stream）；或查表模式 | run_v3e.sh 的 docker 參數與 cut 做法 |
| `V/wvcal_ana_v1.py` | 一輪摘要（有效吞吐、實體層 >1 ms／p99、隔離違反、跨槽、保留統計）與彙整判定 WVCALVERDICT（selftest 通過） | run_v3e 摘要的實體層讀法（前 200 列暖機） |
| `V/wvcal_chain_v1.sh` | 上機鏈：等卡（CARD=1\|2、閘門檔 `V/GO_P162_WVCAL`、旗標與 90 秒條件照 smoke_v3e_card2.sh）→ S1 查表 → S2 煙霧 → S3 主矩陣 18 輪 →（OPT=1）S4 8 輪 → S5 彙整；乾跑 ✓（26 輪＋查表＋煙霧） | smoke_v3e_card2.sh 的閘門寫法 |

Weaver 乙既有程式（`standalone/results/weaver_b_1130/`：persist16–29n.cu 切塊伺服器、lq_aux*.cuh、lutc_build*.py、run_v9/v11.sh、jobhost_v9.py）是 CUTLASS 常駐 kernel 版、為波束／LSTM 模型寫的；這次訓練端換成純 GEMM，用 PyTorch＋Green Context 就能做到逐塊選 context（每塊幾十到幾百 µs，發射開銷約 10 µs），所以**沒有沿用常駐 kernel**（原文 "further uses persistent kernels" 這一項照實寫為簡化）。准入演算法、查表維度（塊大小 × 可用 SM）、時槽邊界生效（提前量 0）沿用乙的設計。

### B.5 通過條件與停損

| 代號 | 條件 | 結果處理 |
|---|---|---|
| L1（S1 查表後） | AI 可用 ≥40 SM 的 context（rem(8)…rem(40)）裡，最小塊（128 列 × 1024 × 1024）p99 ＞ 400 µs | 停：塊放不進 0.5 ms 時槽（與乙同因）。◐ 預估 128 列塊約 0.27 GFLOP，在 40 SM 上遠小於 0.1 ms，應能過 |
| L2（S2 煙霧 30 s） | 數值核對不過（相對誤差 ＞1e-2 或非有限值）、塊跨出時槽 ＞20%、實體層無輸出、TIMEOUT | 停 |
| L3 | 任兩輪 ABORT／TIMEOUT | 停 |
| L4 | 取得卡後牆鐘超過 MAXH（預設 6）小時 | 不起新輪，彙整已有的 |
| 通過（趨勢重現） | 趨勢一成立（② 對 ①、② 對 ③ 都 ＞1，取 3 輪中位）且 安全（tile 的實體層 >1 ms ≤ step＋0.05 個百分點） | 寫「在原文條件下重現原文表 5 的方向」；數值照實；趨勢二另報 |
| 不通過 | 趨勢一不成立 | 照實寫「原文條件下未重現」，主比較仍用決策層 Weaver 甲（P156／P162） |

### B.6 GPU 時間（◐）

| 步驟 | 估計 |
|---|---|
| S1 查表（chain；OPT=1 加 opt125m） | 約 2 分鐘 |
| S2 煙霧 | 約 2 分鐘 |
| S3 主矩陣 18 輪 ×（120 s＋約 60 s 前後置） | 約 55 分鐘 |
| S4（OPT=1）8 輪 | 約 25 分鐘 |
| 合計 | **約 1–1.5 小時**（不含等卡；1 天限時主要花在寫程式後的除錯，本 session 已寫完，無 GPU 實測） |

### B.7 風險（◐）
1. 工作者只做過語法檢查（主機沒有 torch）；第一次上機在 S2 才會發現執行期問題。
2. 主機端以 busy-wait 等時槽邊界，每塊准入在主機做（原文是 GPU 內佇列＋常駐 kernel）；主機時間抖動會讓跨槽比例偏高，L2 的 20% 門檻就是為這個設的。
3. 換階前同步舊 context（`_SM.sync()`），在 cal_n1 每秒 382 次轉換下同步開銷可能吃掉 NoCtrl 的吞吐——這恰好是原文「轉換多 → 有效吞吐低」的機制之一，但量級會和原文的常駐 kernel 不同。
4. 隔離違反以「主機換算的 GPU 時間」與實體層 CSV 的時槽開始時刻比對，兩邊時鐘誤差約數十 µs（乙 11-30 實測主機看到完成比 GPU 晚 17 µs p50）。

---

## 新檔清單（全部新建，未改既有檔）

| 路徑 | 種類 | 狀態 |
|---|---|---|
| `V/yyr_oracle_v3.py` | ② oracle 軌跡工具 | selftest 通過、已產生 4 窗＋校準段軌跡 |
| `V/traj/yyr_v3_<窗>_main_c16_oracle_d1.{npy,json}`、`V/yyr/sched_yyr_v3_…_oracle_d1.txt` | ② 軌跡（4 窗） | 已產生 |
| `V/traj/yyr_v3_<窗>_main_c16_lite_d1_e{01,005,002}_estv2E.{npy,json}`、`V/yyr/sched_…` | 暫定 Lite（12 條） | 已產生（暫定） |
| `V/yyr_dsall_v3.sh` | ③ GPU 上機腳本 | 乾跑通過，未執行 |
| `V/yyr_retrain_v3.sh` | ③ CPU 後續 | 乾跑通過，等資料 |
| `V/wvcal_prep_v1.sh`、`V/wvcal/sched_wvcal_busy130.txt`、`V/traj/wv8_wvcal_busy130_cal_{w,n1,n30}.*`、`V/wv/sched_wv8_wvcal_busy130_cal_*.txt`、`V/traj/yyr_wvcal_busy130_oracle_d1.*` | B 前置 | 已跑 |
| `V/wvcal_gemm_v1.py`、`V/wvcal_run_v1.sh`、`V/wvcal_ana_v1.py`、`V/wvcal_chain_v1.sh` | B 上機與分析 | 語法／selftest／乾跑通過，未執行 |
| scratchpad `yyr_conf_1201/`（yyr.pdf、yyr.txt）、`p162/`（A1 比對軌跡） | 原文副本、驗證中間檔 | — |

## 需要研究者決定
1. ③ 的 JOBS（1201b c16 正式作業檔）與要不要加 tune_busy／OURS=1 對照組；同意後建 `V/GO_P162_YYR`。
2. B 用卡 1 還是卡 2、要不要跑 OPT=1 延伸；同意後建 `V/GO_P162_WVCAL`。
3. NoCtrl 用 cal_n1（主）還是 cal_n30（見 B.3 觀察）。
4. 是否依 A5.2 更新 `論文搜尋/RAN_21_2024_YinYangRAN.md`。
