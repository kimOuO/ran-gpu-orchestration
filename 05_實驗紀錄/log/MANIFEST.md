# log/ 清單（MANIFEST）

> 12-11 整理。本目錄下的實驗系列**都是 symlink**，指回原位 `/home/mitlab/stress_test/kubeflow/standalone/results/<系列>`，沒有實際複製；原處檔案一個都沒改。
> 大小用 `nice -n 19 ionice -c3 du -sh` 量（12-11 02:5x，單項上限 2 分鐘，全部在時限內量完）；日期＝資料夾最後修改日（`date -r`）。
> 整理期間卡 1 在量實體層延遲（P232），所以**沒有算雜湊、沒有讀大檔**；`slotgc_1121/v2/out/` 約 31 萬個檔，只掃過一次檔名。
> 小檔（單檔 < 5 MB）有實際複製的放在 `摘要/`，見文末。

## 一、實驗系列（symlink）

| 連結 | 原路徑（results/ 底下） | 大小 | 日期 | 對應 P 編號／05 段落 | 內容 |
|---|---|---|---|---|---|
| `slotgc_1121` | `slotgc_1121/` | 40G | 2026-12-10 | 主系列：P1–P230 幾乎全部；05 B11 之後、A 段、12-03 之後各節 | 時槽級兩層實驗的主目錄。根目錄＝11-21～11-27 的 v1 實驗（chain*.sh、ctl*.py、w_dyn*.py、out/、madrid_* 流量表）；`v2/`＝11-27 之後全部（run_v3ec.sh、ctl_v3d.py、表 B、`v2/out/` 每輪輸出、`v2/ctl/` 控制紀錄與檢查點）。**論文主結果（P200、P206、P210–P230、E217／E227）都在 `v2/out/`** |
| `smocc_1121` | `smocc_1121/` | 1.6M | 2026-12-10 | 05 B5（§18）；P99；P229；12-09 實驗 C | 實體層 SM 佔用與**表 A 的量測**：`e1/`（11-21 原表，碼塊數 × SM 的單獨解碼 p99）、`e1_1209/`（12-09 重量）、`e1r_1210/`（P229 四種碼率）、`ana_p229.py` |
| `smocc_1127` | `smocc_1127/` | 13M | 2026-11-27 | 03 檔「等效碼塊與 SM 查表（mkplan2）」 | LDPC 36 組態 × SM {全卡,16,24,32,48,64} × 碼字數 11 點的正式量測（chainA.sh），等效碼塊換算與迭代次數敏感度（iter_sens） |
| `cuphy_a40_1119` | `cuphy_a40_1119/` | 1.6G | 2026-11-21 | 05 B1 測試二；B12 | NVIDIA Aerial cuPHY 25.3.2 在 A40 的建置（`src/a_25.3.2` 是每輪實體層容器掛載的原始碼樹）、LDPC 曲線 M1（`m1/`）、`ldpc_slot` 舊版備份 |
| `fullL1_1210` | `fullL1_1210/` | 16G | 2026-12-11 | P232 乙（P232 乙二進行中） | 完整 L1（PUSCH／PDSCH）最小可行版本：MATLAB Runtime、測試向量、sm_86 重編、單／多 cell SM 掃描；`報告_P232乙.md`。**仍在使用中（卡 1 量測）** |
| `weaver_b_1130` | `weaver_b_1130/` | 1.3G | 2026-11-30 | P128、P137、P141、P144、P147 | Weaver 乙（執行層切塊伺服器：persist16–28n.cu、lq_aux*.cuh、lutc_build*.py、jobhost_v9.py），`S1_設計與差距.md`；未進正式比較 |
| `persist_1128` | `persist_1128/` | 3.8G | 2026-11-30 | P93、P99（Weaver 研究線 M0–M5） | 常駐 kernel（persistent kernel）讓出原型 persist2–15.cu、m0–m5 階段腳本與輸出 |
| `persist_1127` | `persist_1127/` | 167M | 2026-11-27 | 「丙」試作第 0、1 階段 | 常駐 kernel 第一版（persist.cu、run.sh smoke／tput／yield） |
| `m4_1119` | `m4_1119/` | 351M | 2026-11-27 | 05 B7–B9；P8、P69、P74、P91 | 同一使用者下的保護方式比較（chain12–14）；**每輪 AI 容器都把它掛成 `/w`** |
| `m9_1121` | `m9_1121/` | 1.1M | 2026-11-21 | 05「C0 重大更正」（11-21） | LDPC 每 ms 512 碼塊＋不同內容共跑 kernel（hog3.cu、arith／gemm／spin） |
| `m23_1119` | `m23_1119/` | 971M | 2026-11-19 | 05 B2 量測二、三 | 微調時長、模型劣化（DeepMIMO 波束資料 beam_bs*.npz）；`結果_M2_M3.md` |
| `m5_1119` | `m5_1119/` | 24K | 2026-11-19 | 05 B3 量測五 | 流量預測 LSTM（h64／h256） |
| `greenctx_1119` | `greenctx_1119/` | 2.1M | 2026-11-20 | 05 B4 | Green Context 在 A40 的可行性與 MPS 交互（gc_test.cu、gc_x.cu）；`結果.md` |
| `gcswitch_1121` | `gcswitch_1121/` | 60K | 2026-11-21 | 05 B6、B10 | PyTorch 行程執行中切換 Green Context（t_kswitch*.py） |
| `mps_quota_1119` | `mps_quota_1119/` | 116K | 2026-11-19 | 05 B1 測試一 | MPS 百分比是上限不是保留；`結果.md` |
| `phyload_1119` | `phyload_1119/` | 249M | 2026-11-21 | P8、P13、P18、P74 | Madrid 流量 → 實體層負載換算（phy_load.py、TBS 表、273 PRB 4 層） |
| `aocl_1120` | `aocl_1120/` | 502M | 2026-11-20 | 對照決策 D3；P15、P43（AOCL 不做） | AOCL（RTCL）官方程式在 A40 上原樣執行；`說明.md` |
| `domino_1127` | `domino_1127/` | 55M | 2026-11-27 | P95（Domino 敏感度） | Domino-IMC 5G DCI 紀錄分析（exp0419／0423／0505–0507） |
| `domino_1120` | `domino_1120/` | 16K | 2026-11-20 | 資料集討論 | Domino 資料抽取程式（domino_cb.py、salvage_zip.py） |
| `old_ladder` | `old_ladder/` | 28K | 2026-10-22 | 10 月舊設計（論文前期，非本研究方法） | 舊排程器 SA_fifo_cal 校準輸出 |
| `smoke` | `smoke/` | 8.0K | 2026-10-13 | 同上 | 舊排程器煙霧測試 |
| `archive_invalid` | `archive_invalid/` | 136K | 2026-11-01 | 同上 | 判為無效的舊輪 |
| `archive_qoe_runner_missing` | `archive_qoe_runner_missing/` | 120K | 2026-10-29 | 同上 | QoE runner 缺失時的舊輪 |
| `archive_rho051` | `archive_rho051/` | 64K | 2026-10-28 | 同上 | ρ0.51 舊輪 |
| `archive_smoke` | `archive_smoke/` | 192K | 2026-11-02 | 同上 | 舊排程器煙霧 |
| `results_全部` | `results/`（整個） | 65G | — | 10 月舊設計（SA_*、PM_*，約 600 個頂層檔） | results/ 頂層散檔沒有資料夾可連，所以另連整個 results/；論文前期的舊排程器實驗，與本研究的兩層方法無關，查早期歷史用（早期部分另見 `../早期實測與查因/`） |

### `slotgc_1121/v2/` 內常用位置

| 位置 | 內容 |
|---|---|
| `v2/out/<輪名>_sum.json` | 每輪摘要（波束達成率、實體層超時、推論超時、暫停次數…）；論文數字的來源 |
| `v2/out/<輪名>_fresh.json` | 模型新鮮度（fresh_v1.py） |
| `v2/out/<輪名>_ldpc.csv` | 每時槽實體層延遲（約 125 萬列／輪，大檔，勿整批讀） |
| `v2/out/<輪名>.runlog` | 啟動腳本輸出；V3ERUN／RESV3E 行是設定與結果摘要 |
| `v2/ctl/<輪名>/` | 控制器紀錄；chain A 檢查點 .pt 多數已刪（清單 `v2/bak_1129/ckpt_list_*.txt`） |
| `v2/tab/` | 表 B、Corun 表、GPUColo 鑑別結果 |
| `v2/traj/`、`v2/st/` | 第一層軌跡（st1、wv8、yyr）與實體層排程檔 |
| `v2/jobs/` | 作業檔（mkjobs_v3d.py 產生） |
| `v2/dcgm/` | DCGM SM_ACTIVE 紀錄（P215 之後） |
| `madrid_1201b/`、`madrid_1203e/`、`madrid_1210/` | 調整段、評估段、P232 甲新版流量表（slotgc_1121 根目錄） |

## 二、摘要／（實際複製，共約 4 MB）

| 位置 | 內容 | 來源 |
|---|---|---|
| `摘要/slotgc_1121_v2_out/` | 358 個檔：P19x–P23x 與 E2xx 各輪的 `_sum.json`、`_fresh.json`（單檔最大 35 KB） | `slotgc_1121/v2/out/` |
| `摘要/slotgc_1121_v2_驅動log/` | P221–P230 的 `tune_p2*_card*.log`、P217 評估段 `run_p217_card1/2.log`、`run_p227_card1.log`、`mkeval_p217.log`（每輪開始／結束與 RESV3E 摘要行） | `slotgc_1121/v2/` |
| `摘要/各系列說明/` | 各系列原有的結果說明 md（檔名＝原路徑把 `/` 換成 `__`）：cuphy 結果、M1 LDPC 曲線、greenctx、M2/M3、mps_quota、AOCL 說明、P232 甲／乙報告、madrid_1203e README、INTEGRATION_1201、smacct README、Weaver 乙 S1 | 各系列 |

要找某一輪：先看 `../實驗紀錄.md` 的輪名，再到 `摘要/slotgc_1121_v2_out/<輪名>_sum.json`；逐時槽資料再到 `slotgc_1121/v2/out/<輪名>_ldpc.csv`（symlink，原位讀）。
