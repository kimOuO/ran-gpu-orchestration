# 04_演算法

> 12-11 整理。本目錄是 **P214 凍結版**（12-06 定案，之後 P217 評估段到 P230 消融都用它）實際執行的程式，**從原處複製**，內容與檔名都沒改（含寫死的路徑）。
> 「哪個檔是最新被用的」依據：P230 驅動 `tune_p230_v1.sh`、P217 評估段驅動 `run_p217_v1.sh` 實際呼叫的啟動腳本 `run_v3ec.sh`，再沿著它的非註解指令追出來（控制器、工作者、實體層程式、表、模組 import）；並與 `方法計畫討論/02_本文方法.md`、`09_論文寫作_對照方法.md`、`待解決與已解決問題.md`（P198、P200、P214、P215、P217）交叉核對。
> 原處主目錄：`S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121`，`V=$S/v2`。

## 一、P214 凍結設定 → 程式位置

| 設定（P214） | 值 | 程式位置 |
|---|---|---|
| 第一層 st1：逐時槽保留，階 16/24/32/48/64 | tail 1（多留一個時槽） | `本文方法/第一層_實體層保留/slottier_v1.py`（`slottier()`：R[i]＝max(need[i−tail…i])，`--tail` 預設 1）；need＝排程檔第 3 欄，由 `mkplan2.py`／`mkplan.py` 依表 A 決定（`mkplan.py`：`SMS=[16,24,32,48,64]`、`BUD=600.0` µs、表 A 資料 `smocc_1121/e1`） |
| 實體層依 R 逐時槽切 Green Context | 最高優先 stream −5 | `本文方法/實體層/ldpc_slot_hp.cpp`（`--mode trace --rate 0.67 --maxcw 640 --sched … --smset 16,24,32,48,64`）；啟動指令在 `run_v3ec.sh` 第 205–206 行 |
| 第二層 ours3e：EDF | 依絕對期限排序 | `ctl_v3d.py` 第 135 行 `okeyE()`；第 247 行排序 |
| w＝1/C（查表 B） | 表 `tab_W2_sp_tdd2_c16_m4.json` | `ctl_v3d.py` 第 244 行 `j["_w"] = 1.0 / TAB[model][階][推論鍵]`；表由 `--tab` 帶入（驅動的 `CTLARGS`） |
| Σw ≤ 1 | — | `ctl_v3d.py` 第 252 行 `load + j["_w"] <= scale`（scale＝1，--guard 0） |
| 不回填 | — | `ctl_v3d.py` 第 250–251 行（放不進就停，其後一律不放） |
| 記憶體閘 | `mem_v2.json` | `ctl_v3d.py` 第 50 行 `load_v2.MemGate`、第 253–254 行；參數由 `mkmem_v2.py` 產生；`run_v3ec.sh` 第 144 行一律帶 `--mem` |
| chain＝1（前一次做完才看得見下一次） | CHAIN=1、CHAINW=1 | `ctlwrap_v3c.py --wrap-chain 1`（所有控制器共用的包裝，`run_v3ec.sh` 第 226 行）；`jobhost_v3c.py --serial 1`；接續權重在 `w_v2_sp_mbc.py --chainw 1`（`run_v3ec.sh` 第 162–163 行換工作者） |
| 切小片 m＝4 | MICRO=4（只 beam） | `run_v3ec.sh` 第 138–139、145、216 行（beam 作業加 `--micro 4`，只限 traj:st1_*）；`w_v2_sp_mbc.py` 第 393 行 `MU = max(1, A.micro)` |
| rwin 1000 ms | `--rwin 1000` | `ctl_v3d.py` 第 44 行（預設 1000）、第 112 行 `resv.trailmax(F, A.rwin)` |
| 推論負載視窗 nwin 1000 ms | 預設值 | `ctl_v3d.py` 第 44 行 `--nwin`；`load_v2.py` `InfLoad.key()` |
| 決策間隔 50 ms | 寫死 | `ctl_v3d.py` 第 236 行 `if now - tk >= 0.05` |
| 重訓資料量 f＝5% | `--f 0.05` | `mkjobs_v3d.py` 第 22 行（基準作業檔 `jobs/jobs_c16_f05.json`） |
| 派送優先權只用 stream（P159） | 實體層 −5、推論 −2、訓練 0；MPS client priority 全 0 | `run_v3ec.sh` 第 196–201 行（`W_SP_INFPRIO=-2` 只給推論容器）；`w_v2_sp.py` 建 stream |

## 二、檔案說明

### 本文方法/

| 子資料夾／檔案 | 做什麼 | 原路徑 |
|---|---|---|
| **第一層_實體層保留/** | | |
| `slottier_v1.py` | 第一層 st1 軌跡產生器：讀實體層排程檔，產生 `traj/st1_*.npy/.json` 與 `st/sched_st1_*.txt` | `$V/` |
| `mkplan.py` | 表 A：由 `smocc_1121/e1` 量測建「碼塊數 → 實體層最少 SM」查表（預算 600 µs） | `$S/` |
| `mkplan2.py` | 等效碼塊換算（基圖／碼率／碼塊大小 → BG1／8448／R0.67 等效）後查表 A | `$S/` |
| `mkfix_v1.py` | 消融用：每時槽固定 R 的 st1 型軌跡（P225） | `$V/` |
| `mkbud_v1.py`、`slottier_bud_v1.py` | 敏感度用：以不同表 A 預算重建排程與軌跡（P222） | `$S/`、`$V/` |
| **第二層_訓練編排/** | | |
| `ctl_v3d.py` | 第二層控制器（ours3e；同檔也含 corunK、all 等策略），每 50 ms 決定放行／暫停 | `$V/` |
| `ctlwrap_v3c.py` | 控制器包裝：以 runpy 執行控制器，統一處理 chain（到達時刻＝max(原到達, 前一次完成)） | `$V/` |
| `load_v2.py` | 推論負載慢包絡（InfLoad）、表讀取、記憶體閘（MemGate） | `$V/` |
| `resv_v2.py` | 第一層軌跡讀取（hold／traj／eu／static／none）、trailmax | `$V/` |
| `mem_v2.json`、`mkmem_v2.py` | 記憶體准入參數與產生程式 | `$V/` |
| **表B/** | | |
| `tab_W2_sp_tdd2_c16_m4.json`（＋`_raw.json`） | **P214 用的表 B**：每種模型在（實體層階, 推論負載鍵）下可同跑的上限 C；beam 30 格在 m＝4 下重量（P199），lstm64／qoe 沿用 m＝1 原表 | `$V/tab/` |
| `tab_W2_sp_tdd2_c16.json` | m＝1 原表（上表的 base_table；Eunoia／static／holdz 消融與 yyro 用） | `$V/tab/` |
| `tabbuild_sp_tdd2.py`、`tabprobe_sp_tdd2.sh`、`tabprobe_sp_tdd2_mb.sh`、`probe_p199_v1.py`、`probe_p199d_v1.py` | 建表 B 的程式（m＝1 原表）與 m＝4 抽格重量（P199） | `$V/` |
| **工作者/** | | |
| `w_v2_sp.py` | 推論工作者（`--role infer`；每 cell 一條 stream −2；波束 B11M、QoE Q150） | `$V/` |
| `w_v2_sp_mbc.py` | 重訓工作者（`--role job`；切小片 `--micro`、chain A 接續權重 `--chainw 1`、依暫停檔讓出） | `$V/` |
| `jobhost_v3c.py` | 每個（cell, 模型）一個容器，容器內依序承載該組的各次重訓 | `$V/` |
| `syncmode.py`、`gctx2.py` | CUDA 同步方式、Green Context（driver API） | `$S/` |
| `模型/beam_cnn.py`、`qoe.py`、`common.py` | 模型定義（容器內 `/stage/families`）；lstm64 定義在工作者內 | `/home/mitlab/stress_test/kubeflow/standalone/stage/families/` |
| **實體層/** | | |
| `ldpc_slot_hp.cpp` | 實體層 LDPC 負載程式：依排程檔逐時槽送碼塊、依第 3 欄切 Green Context、最高優先 stream | `$V/hp/` |
| `build_ldpc_hp.sh` | 在 Aerial 容器內編譯（照 cuBB build.ninja 的 ldpc_slot 旗標） | `$V/hp/` |
| `ldpc_slot_hp`、`BUILD_INFO.txt` | 已編好的執行檔（170 KB，sm_86）與建置雜湊紀錄 | `$V/hp/bin/` |
| **作業與情境/** | | |
| `mkjobs_v3d.py` | 產生作業檔（每 cell 每模型每週期 T 一次觸發、期限＝到達＋T、f、種子、`--sync` 同時到達） | `$V/` |
| `scen_v3.py`、`scen_v2.py` | 情境單一來源（窗、cell 數、TDD DDDSUUDDDD、推論計畫 mkinf） | `$V/` |
| `mkinf_1203e_v1.py` | 評估段（madrid_1203e）推論計畫 | `$V/` |
| `mkplanz_v3.py`、`mkplanz_v2.py` | holdz（舊第一層，對照 Corun／GPUColo 用的 holdz:20） | `$V/` |
| `estbuild_v3_sp_tdd2.py` | 各模型單獨跑的每步時間估計（作業檔的 est，見 `mkeval_p217_v1.sh` 的 EST） | `$V/` |
| **啟動/** | | |
| `run_v3ec.sh` | **單輪啟動腳本**：起實體層容器、推論容器、每（cell, 模型）重訓容器、控制器，結束後算摘要（`out/<輪名>_sum.json`） | `$V/` |
| `run_p217_v1.sh` | 評估段驅動（方法 ours／wvo／wv60／gcg／cor／yyro／yyr × 窗 × ρ × 種子），含煙霧與卡旗標 | `$V/` |
| `mkeval_p217_v1.sh` | 評估段檔案產生（st1、Weaver、YYR 軌跡、holdz、推論計畫、作業檔；先做重現檢查） | `$V/` |
| `tune_p230_v1.sh`、`tune_p226_v1.sh` | 最新的調整段驅動範例（P230 tail 0；P226 第二層回填消融，含只跑實體層的 `phy1`） | `$V/` |
| `fresh_v1.py` | 模型新鮮度（AoI）摘要 | `$V/` |
| `runreg_v1.py` | 從 `out/*.runlog` 抽出全部輪次表（10_實驗輪次總表第二節） | `$V/` |

### 對照方法/

| 方法 | 檔案 | 說明 | 原路徑 |
|---|---|---|---|
| Weaver（甲：保留規則） | `run_v3ewc.sh`、`ctl_v8e.py`、`resv_v8.py`、`weaver_shape_v8.py`、`w_v8_sp.py`、`w_v8_sp_c.py`、`tab_W2v8_sp_tdd2_c16.json` | 原文演算法 1 套在排程紀錄上產生軌跡 `traj:wv8_*`（8 SM 一階）；wvo＝ctl_v8e.py（ctl_v3d＋Weaver 階）＋自己的表；wv60＝原樣（policy all，訓練不控制）。評估段 d200（＋ours3e）、d60（原樣），P215 原文值 d30 | `$V/`、`$V/tab/` |
| YinYangRAN | `yyr.py`、`yyr_train.py`、`yyr_post.py`、`yyr_retrain_v3b.sh`、`YYR_qnet_v3A_d1.npz` | `yyr.py plan … --est qnet:YYR/YYR_qnet_v3A_d1.npz --alg lite --eps 0.05 --r 0.5 --delta 1` 產生 `traj:yyr_v3_*`；估計器 v3A | `$S/`、`$V/`、`$S/YYR/` |
| GPUColo（gcG，隔離方向只用內層） | `ctl_fix_v3d.py`、`gcid_fix_sp_tdd2.py`、`gcid_sp_tdd2_iso.json`、`ffdemand_fix.json` | 策略 gpucoloF：每步後休息 s 的回授控制（Lref 75，原文值 80）＋first-fit；系統鑑別斜率 m、需求使用率 ffu 由驅動從兩個 json 讀出 | `$V/`、`$V/tab/` |
| Corun（改用於訓練） | `corunbuild_sp_tdd2.py`、`tab_Corun_orig_sp_tdd2_c16.json` | 控制器就是 `ctl_v3d.py` 的 corunK 策略（`--ckey hold:20 --cbatch 288`）；表依原文演算法 1 離線剖析，K 全為 1 | `$V/`、`$V/tab/` |
| Mudi（只在 P168 選參） | `ctlM_v3d.py`、`mudi_fit_v2.py` | MPS 百分比致動，只能放不隔離方向；未進主比較 | `$V/` |
| Eunoia（第一層消融 P216） | `euagent_v3c.py`、`eunoia_pred_v2.py`、`eucal_1201b.sh` | 預測下一時槽 SM 的 MLP 與逐時槽遮罩（libsmctrl）；b500 | `$S/`、`$V/` |
| Beaver 簡化版 | `beaver_sizer.py` | 只切運算單元的 SM sizer（不含 HBM 頻寬守衛）；Beaver 不當對照（P43），其逐時槽保留做法已被本文第一層 st1 採用 | `$S/` |

## 三、怎麼跑一輪

前提：主機兩張 A40、每張卡一個 MPS daemon（pipe 在 `/run/nvidia-mps/<GPU UUID>`）、docker（`--gpus`）、輸入檔已存在（`$V/traj`、`$V/st`、`$V/inf`、`$V/jobs`、`$S/madrid_1201b`、`$S/madrid_1203e`）。所有路徑寫死在原處，**請在原處 `$V` 執行**，不要在本 repo 的複本上跑。

調整段一輪（同 P224_base_s5／P230 的寫法；負載 1 作業檔）：

```bash
V=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2; cd $V
ulimit -v 8000000; export OPENBLAS_NUM_THREADS=1
export STAGE=tune SYNCMODE=block INFPICK=batch GPU_UUID=<卡的 UUID> CHAIN=1 CHAINW=1 MICRO=4 SCEN=tune_median_main_c16_1201b
JB=$V/jobs/jobs_c16_f05_p224_rho0.5_T648.2_D3590_s5.json
CTLARGS="--tab $V/tab/tab_W2_sp_tdd2_c16_m4.json --rwin 1000" JOBS=$JB DUR=3590 \
  nice -n 19 $V/run_v3ec.sh <輪名> traj:st1_tune_median_main_c16_t1 ours3e > $V/out/<輪名>.runlog 2>&1
nice -n 19 python3 -B $V/fresh_v1.py <輪名> $JB 3590 >> $V/out/<輪名>.runlog 2>&1
# 結果：$V/out/<輪名>_sum.json、_ldpc.csv、_infer.json、_ctl.json、_fresh.json；runlog 的 RESV3E 行是摘要
```

評估段（P217 驅動；參數 `方法:窗:ρ標籤:種子`，窗 bB／m2，ρ r05／r0625／r075／r1）：

```bash
nice -n 19 $V/run_p217_v1.sh card1 ours:bB:r05:s2 ours:m2:r05:s2
```

新軌跡／作業檔（範例，出自 `mkeval_p217_v1.sh`）：

```bash
python3 slottier_v1.py make <實體層排程檔> st1_<名稱>_t1 --tail 1
python3 mkjobs_v3d.py --T beam=648.2,lstm64=648.2,qoe=648.2 --c 16 --dur 3590 --seed 2 --steps qoe=60 \
  --est "beam=48.3719,lstm64=0.6733,qoe=0.4084" --estsrc "est_v3_sp_tdd2.json 2026-12-01 21:27:14" --name <作業檔名>.json
```

## 四、依賴

| 類別 | 內容 |
|---|---|
| 容器映像 | 實體層：`nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb`（掛載 cuBB 原始碼 `results/cuphy_a40_1119/src/a_25.3.2` 到 `/opt/nvidia/cuBB`）；AI：`pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`（以 `--user 1000` 執行） |
| 容器掛載 | `/g`＝`$S`（slotgc_1121）、`/s`＝`$S`（實體層容器）、`/w`＝`results/m4_1119`、`/stage`＝`standalone/stage`（唯讀）、`/mps`＝MPS pipe |
| 主機 Python | python3（3.12）＋numpy（控制器、產生器、摘要）；控制器不 import torch |
| 容器內 Python | torch 2.1.0（映像內建）、numpy；`syncmode.py`／`gctx2.py` 以 ctypes 呼叫 `libcuda.so.1`（Green Context 需 CUDA 12.4 以上 driver API，主機驅動 570） |
| 實體層建置 | Aerial cuBB 25.3.2、sm_86（A40）；Eunoia 另需 `external_1127/libsmctrl` |
| GPU 設定 | 每卡 MPS daemon；驅動 570.211.01；兩張 A40（84 SM） |

## 五、程式內寫死的路徑（未修改，列出供搬移時參考）

| 路徑 | 出現在 |
|---|---|
| `/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121`（含 `/v2`） | run_v3ec.sh、run_v3ewc.sh、run_p217_v1.sh、mkeval_p217_v1.sh、tune_p226／p230_v1.sh、tabprobe_*.sh、build_ldpc_hp.sh、mkplan2.py、mkbud_v1.py、scen_v2.py、estbuild_v3_sp_tdd2.py、yyr_retrain_v3b.sh、eucal_1201b.sh、eunoia_pred_v2.py、runreg_v1.py（yyr.py、beaver_sizer.py 等另有 standalone 底下其他絕對路徑） |
| `/home/mitlab/stress_test/kubeflow/standalone/results/smocc_1121/e1`（表 A 量測） | mkplan.py |
| `/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119`（cuBB 原始碼） | run_v3ec.sh、run_v3ewc.sh、tune_p2*_v1.sh、tabprobe_*.sh、build_ldpc_hp.sh |
| `/home/mitlab/stress_test/kubeflow/standalone/results/m4_1119`（掛成 `/w`） | run_v3ec.sh、run_v3ewc.sh、tabprobe_*.sh |
| `/home/mitlab/stress_test/kubeflow/standalone/stage`（掛成 `/stage`） | run_v3ec.sh、run_v3ewc.sh、tabprobe_*.sh |
| `/home/mitlab/stress_test/kubeflow/standalone/external_1127`（卡旗標檔、libsmctrl） | run_v3ec.sh、run_v3ewc.sh、驅動腳本、build_ldpc_hp.sh |
| `/home/mitlab/stress_test/kubeflow/hotpatch_gpu_allocator/方案B_進度.md`（進度紀錄） | run_p217_v1.sh、tune_p226／p230_v1.sh |
| 容器內路徑 `/g/v2/…`、`/s/v2/hp/bin/ldpc_slot_hp`、`/stage/families`、`/w` | 工作者、run_v3ec.sh |
| GPU UUID（卡 1 `GPU-29ffee3e…`、卡 2 `GPU-e9fe16dd…`） | 驅動腳本、run_v3ec.sh 預設值 |
| JSON 內的相對／絕對路徑 | `tab_*.json` 的 `_meta`、`gcid_sp_tdd2_iso.json`、`tab_Corun_orig_sp_tdd2_c16.json` |

## 六、待確認

1. **YinYangRAN 估計器的產生程式**：`YYR_qnet_v3A_d1.npz` 由 `yyr_retrain_v3.sh`／`yyr_retrain_v3b.sh`（呼叫 `yyr_train.py`）產生的可能性最高，但沒有找到明確寫出「v3A」產生指令的紀錄；`v2/yyr_oracle_v3.py`、`v2/yyr_dsall_v3.sh`（P162 估計器去偏）未複製。
2. **Corun 表的建表程式**：`tab_Corun_orig_sp_tdd2_c16.json` 的 `_meta.builder` 寫 `corunbuild_v2 1.4`，但只有 `corunbuild_sp_tdd2.py` 的程式內引用這個檔名；推定為 corunbuild_sp_tdd2.py（以 corunbuild_v2 邏輯為底），`corunbuild_orig_v2.py`／`corunbuild_v2.py` 未複製。
3. **Eunoia 一組不完整**：`run_v3ec.sh` 的 Eunoia 分支還需要 `$V/trajEu/*`、`$V/eu/sched_eu_*`、`$S/eu/bin/ldpc_slot_eu`、`external_1127/smc_build/*/libcuda.so.1`，這些是資料或建置產物，未複製。
4. **Weaver 甲的表建表程式**：`tab_W2v8_sp_tdd2_c16.json` 的 builder 也是 `tabbuild_sp_tdd2`（已放在本文方法/表B/），Weaver 階的探測腳本（`tabprobe_v8.sh`、`tabbuild_v8.py`）是舊版 v8，未複製。
5. **流量表產生程式**（`mkmadrid.py`、`mk1201b.py`、`mk1203e.py`、`mk1210.py`）屬資料集，預期放在 `01_資料集/程式/`，本目錄未放；`mkplan2.py`／`mkplan.py` 因屬第一層查表 A 所以放在這裡，兩邊可能重複。
6. **只跑實體層的指令**（P222_phyonly）在 `tune_p226_v1.sh`／`tune_p230_v1.sh` 的 `phy1()` 函式中有 `--smset 16,24,32,48,64`，但 `run_v3ec.sh` 第 206 行的實體層指令沒有帶 `--smset`（st1 下以排程檔第 3 欄切 SM）；兩者是否等效沒有另外查證。
7. `w_v2_sp_mbc.py` 由 `w_v2_sp_mb.py` 複製再加 chain A；`w_v2_sp_mb.py`（MICRO 無 chain）本身未複製，因正式輪 CHAINW=1 一律換成 _mbc 版。
