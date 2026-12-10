# INTEGRATION_1201：run_v3.sh 要怎麼接上 P150／P151／P153 的新排程（[8a1fe1·c39cc8] 11-30）

新 TDD＝DDDSUUDDDD：第 j 個 U 時槽在 `5000·(j//2) + 2000 + 500·(j%2)` µs（每 5 ms 的 2000、2500 µs），每秒仍 400 個；每窗 3600 s。
排程檔由 `mk1201b.py build --out madrid_1201b` 產生（P151：1 小時窗重新選日）。
本檔只寫「run_v3.sh 要用哪些變數、哪些路徑」。run_v3.sh／w_v3.py／ctl_v3.py／mkjobs_v3.py 由另一個子代理寫，我沒有建立也沒有修改。

## 1. 情境來源：scen_v3.py（取代 scen_v2.py 的呼叫）

| run_v2.sh 現在寫的 | run_v3.sh 要改成 |
|---|---|
| `python3 -B $V/scen_v2.py resolve "$SCEN" "$STAGE" "$C"` | `python3 -B $V/scen_v3.py resolve "$SCEN" "$STAGE" "$C"` |
| `python3 -B $V/scen_v2.py mkinf "$SCEN" "$V2_C"` | `python3 -B $V/scen_v3.py mkinf "$SCEN" "$V2_C"` |
| `DUR=${DUR:-890}` | `DUR=${DUR:-$((V2_DUR - 10))}`，並加檢查 `[ "$DUR" -le "$V2_DUR" ] \|\| ab "DUR 超過情境長度"` |

- resolve 印出的變數名稱和 scen_v2 一樣（V2_SCHED、V2_SCHED_REL、V2_SCHED_W、V2_SEG、V2_C、V2_INF、V2_JOBS、V2_NSRC），另外多兩個：
  **V2_DUR**（情境長度，秒；新情境 3600、舊情境 900）、**V2_TDD**（DDDSU 或 DDDSUUDDDD）。
- 舊情境名全部保留，結果和 scen_v2 一字不差：`scen_v3.py check` 會逐一比對 resolve 結果和推論計畫，既有的 inf/*.npz 的 sha 也相同。
- 新情境名（尾碼 `_1201b`）：
  - `{tune,eval}_{busy,median}_{main,real}_c{16,8,4}_1201b` → `madrid_1201b/sched_<同名去尾碼>.txt`，n 取自 `madrid_1201b/ue_*.npz` 的 ue80（45,000 個 80 ms 視窗）
    - 調整段：tune_busy＝2021-04-06 19:22:30；tune_median＝2021-04-06 16:22:30
    - 評估段：eval_busy＝2021-04-07 19:22:30；eval_median＝2021-04-09 16:22:30
    - 主情境：`SCEN=tune_median_main_c16_1201b STAGE=tune`；評估：`SCEN=eval_median_main_c16_1201b STAGE=eval`
  - `tv28x{2,3,4,8,10}_const_1201b`（段別 any，n＝10，推論計畫 45,000 個視窗）
  - `{tune,eval}_domino_n10_c16_3600s` → `v2/traffic/sched_<seg>_domino_n10_c16_3600s.txt`（mkuserload_v3.py）
- 推論計畫檔：`v2/inf/<SCEN>_c<C>.npz`。新情境的名字不同，不會蓋掉舊檔。
- V2_JOBS 仍然印 `v2/jobs/jobs_c<C>.json`。週期到達的作業檔由 mkjobs_v3.py 產生，run_v3.sh 用 `JOBS=` 覆寫，或自己改預設路徑。

## 2. 第一層各做法要讀的新檔

| 第一層 | run_v2.sh 現在 | run_v3.sh 要用 |
|---|---|---|
| holdz:H[:L]（本方法） | `mkplanz_v2.py check "$V2_SCHED" H L` → `v2/hz/<名>_h<H>.txt` | **`mkplanz_v3.py check "$V2_SCHED" H L`** → `v2/hz/<來源目錄名>/<名>_h<H>.txt`（例：`hz/madrid_1201b/sched_tune_median_main_c16_h20.txt`）。輸出格式一樣（`MKPLANZ_OK <檔>`），awk 取法不用改。**一定要換**：madrid_1201b 和 madrid_1127b 的檔名相同，用 v2 會讀到舊的 hz 檔 |
| eu:<標籤>（Eunoia） | `trajEu/<tag>.json` 的 src 必須等於 V2_SCHED | 不用改程式。標籤改用 `eu/eu_tags_1201b_tune.txt`（調整段）、`eu/eu_tags_1201b_eval.txt`（評估段）裡的名字，例：`eu:tune_median_main_c16_1201b_b600l05`。模型 `eu/model_1201b_tpc_b<bud>.npz`（eucal_1201b.sh） |
| traj:wv_*（Weaver） | weaver_shape_v2/v8 產生 | 程式不用改：`--ulpat` 會依檔案自動判定為 `10000:2000,2500,7000,7500`。但要對新排程重新產生軌跡（本次沒做） |
| traj:yyr_* | yyr.py plan | 要對新排程重新產生（本次沒做；沒找到 2.5 ms 的寫死值，◐ 沒有逐行驗證） |
| static:N、none | 只讀 V2_SCHED | 不用改 |

## 3. 只要把 DUR 傳進去、程式不用改的地方

- run_v2.sh:35 `DUR=${DUR:-890}`：給 3600 s 情境時傳 `DUR=3590`（或照上表從 V2_DUR 算）。實體層的排程檔本來就截到前 DUR 秒（`v2/cut/<名>_sched.txt`）。
- pick_v2.py `--dur 890`：評估 3600 s 的輪次時傳 `--dur 3590`。
- w_v2.py／ctl_v2.py／load_v2.py／resv_v2.py：沒有寫死 900、890 或 11250。推論計畫長度跟著 npz 走；保留軌跡在 500 µs 格點上算，和 TDD 無關。

## 4. 建表、鑑別（固定負載）的新入口

- 固定負載檔：`v2/traffic/sched_tabfix_f<cb>_l<L>_tdd2.txt`，由 `scen_tab_v3.py all` 產生（10 個檔已產生，`check` 全過）。
  - 長度和舊檔相同：五組 LOADS 240 s；40、72、80 階 150 s；89 塊的鑑別檔 600 s。
  - 尾碼放在最後，所以 run_fix_v2.sh 的 `PHYSCHED_FIX` 樣式 `sched_tabfix_f*_l*.txt` 照樣接受。
- 探測：`tabprobe_tdd2.sh`（複製自 tabprobe_v2.sh）。只差四點：
  1. 讀 `_tdd2` 檔；
  2. hold 讀 mkplanz_v3 的路徑；
  3. 會拒絕不是 DDDSUUDDDD 的 TRACE；
  4. `TP_WORKER=w_v8.py` 可選。
- 建表：`tabbuild_tdd2.py build --dir iso|none --c 16 --gpu <卡> --out tab/<新表>.json`（tabbuild_v2 的搜尋邏輯照用）。
  - 探測名加前綴 `TD2_`，不會蓋掉舊的 out/ 證據；表的 `_meta.tdd`＝DDDSUUDDDD。
- 40／72／80 階補量：`tabbuild_tdd2.py build8 --gpu <卡 2> --base <新 TDD 下量的 c16 表> --out …`。程式會拒絕用舊的 tab_W2_c16 當基底。
- 其他剖析：`tabbuild_tdd2.py wrap capbuild_v2.py|estbuild_v2.py|mudibuild_v2.py …`。
  - corunbuild_v2.py、estbuild_v2b.py 自己組 hz 路徑或寫死舊 TRACE，wrap 會拒跑；要用的話還得另寫新版（本次沒做）。
- GPUColo 鑑別：`gcid_fix_tdd2.py run iso|none|gc2 --gpu <卡>`（預設前綴 GT2，fit 輸出到 `tab/gcid_tdd2_<方向>.json`）。仍然經過 run_fix_v2.sh，實體層讀 `_tdd2` 檔。
  - ◐ 89 塊／槽與 iso 的 32 階是用舊調整段算的。新調整段的對應值見第 6 節。可以用 `GCID_PHY_CB`／`GCID_PHY_L_ISO` 改（要先 `scen_tab_v3.py sched <cb> <L> 600`）。

## 5. 產生結果（12-01）

- 正式排程由 **mk1201c.py** 產生：等於 mk1201b.py 再加上 mkmadrid_chunk.py，把 mkmadrid.extract 的 argmin 改成每 20 萬列算一次。
  - ulimit -v 8000000 不變。build 花 610 s，峰值記憶體 4.2 GB。
  - 第一次用 mk1201b 在 ulimit 下記憶體不足，日誌留在 `madrid_1201b_build_fail0004.log`。
  - 分塊前後結果相同的證明：
    - ✓ 20 s 窗：原版 extract 與分塊版逐位相同；
    - ✓ 900 s 的 tune_busy 窗：抽取快取與 madrid_1127/cache 相同，main_c16／real_c16 的排程逐列相同，npz 8 個陣列逐值相同。
- 驗證 159 項全過，包括：
  - 所有排程的 U 時槽只在每 5 ms 的 2000／2500 µs，每秒 ≤400 個，長度 <3600 s；
  - npz 的 time_us 共 1,440,000 個、ue80 共 45,000 列；
  - npz 的鍵和舊版相同；
  - 日期沒變的 tune_busy、eval_median：c16／c8／c4 各情境前 900 s 的排程列與 npz，和 madrid_1127b、v2/traffic 逐值相同。
- 已產生的新檔：
  - `scen_v3.py check` 全過；29 個 `_1201b` 情境＋2 個 domino 3600s 情境的推論計畫（`inf/*_1201b_c*.npz`，45,000 個視窗）都已產生。
  - hz 檔：`hz/madrid_1201b/`，8 個 c16 檔各做 h20，tune_median_main_c16 另做 h10／40／50／100／200，mkplanz 檢查全過。
  - Domino 3600 s 兩檔。
  - Eunoia（只用調整段 tune_median_main_c16_1201b 訓練）：
    - 5 個模型 `eu/model_1201b_tpc_b{600,500,450,400,700}.npz`，每個 CPU 約 10 分鐘。
    - 訓練擬合 under_active＝0，平均多給 0.35–0.58 個 SM。
    - 遮罩軌跡：調整段寫在 `eu/eu_tags_1201b_tune.txt`，評估段 eval_median 寫在 `eu/eu_tags_1201b_eval.txt`；評估段只是套用已訓練好的模型。
    - b600 在 eval_median 上：under_active＝0，實體層平均 16.5 個 SM。

## 6. 數字（main_c16；每時槽原始碼塊 p50/p90/p99、SM≥32 的時槽數／秒、每 cell 每 80 ms 的 UE 平均）

| 窗 | 日期時間 | 列數 | 原始碼塊 p50/p90/p99 | SM 16 占比 | ≥32 SM 時槽/s | ue80 平均 |
|---|---|---|---|---|---|---|
| tune_busy | 2021-04-06 19:22:30 | 1,376,445 | 96/304/576 | 64.7% | 89.3 | 16.1 |
| tune_median | 2021-04-06 16:22:30 | 1,254,696 | 48/192/512 | 85.3% | 36.7 | 12.5 |
| eval_busy | 2021-04-07 19:22:30 | 1,125,922 | 32/144/480 | 89.1% | 27.5 | 12.5 |
| eval_median | 2021-04-09 16:22:30 | 1,272,307 | 64/208/544 | 87.1% | 34.4 | 13.2 |

- ◐ eval_busy 比 tune_busy 輕很多，負載和兩個 median 窗差不多：P151 重選日期後，評估段的 busy 窗不太「忙」。
- 鑑別固定負載（gcid）：
  - 新 tune_median 每秒碼塊數的中位數是 33,758，每槽約 84.4 塊（舊值 35,740，每槽 89）；
  - holdz:20 在新 tune_median 的保留階中位數仍是 32；
  - gcid_fix_tdd2.py 預設照舊用 89／32。要改成 84 的話，先跑 `scen_tab_v3.py sched 84 16 600` 和 `sched 84 32 600`，再設 `GCID_PHY_CB=84`，待研究者決定。
