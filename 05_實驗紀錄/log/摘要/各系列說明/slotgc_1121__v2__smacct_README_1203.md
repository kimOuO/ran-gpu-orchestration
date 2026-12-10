# 分租戶 SM 用量紀錄（smacct）使用方式（12-03，[8a1fe1·c39cc8]；P182 程式、P183 指標延後）

狀態：程式與假 docker 乾跑已完成；**尚未在 GPU 上跑過**（CUPTI 測試、診斷輪皆未做，P183 決定延後）。

## 一、檔案（都在 v2/，皆為新檔，未改任何既有檔）
| 檔 | 用途 |
|---|---|
| `w_v2_sp_tr.py` | `w_v2_sp.py` 的複本＋紀錄。環境變數 `SMACCT=1` 開逐步紀錄；`SMTRACE=1` 開 kernel 追蹤。**兩者預設關，關著時行為與原檔相同**。 |
| `run_v3esa.sh` | `run_v3es.sh` 的複本，只把推論／訓練工作者換成 `w_v2_sp_tr.py`，並把 `SMACCT`、`SMTRACE`、`SMTRACE_AT`、`SMTRACE_S` 傳進容器。Weaver 甲（w_v8_sp.py）路徑不變（**Weaver 沒有紀錄**）。 |
| `smacct_v1.py` | 分析：逐 0.5 ms 格的分租戶 SM 占用、平均值、與 DCGM 對帳。 |
| `cupti_test_p182.py` | CUPTI 追蹤可否的 60 s 測試（正式容器條件下跑）。 |
| `p182_diag_v1.sh` | 卡 1 診斷鏈範本（CUPTI 測試＋6 方法×600 s）。**12-03 已停用未跑**；要用時先檢查取卡條件與時間。 |

## 二、紀錄格式與時間對齊
- 輸出：`ctl/<輪名>/smacct_<容器名>_g<gen>.npy`，每列 `(t, d_ms, ai_sm, kind, cell)`。
  - 訓練（kind 0）：每步在 forward 前、`opt.step` 後於目前 stream 記 CUDA event；`t`＝同步完成的 `time.time()−t0`；活躍窗 ≈ `[t−d, t]`。
  - 推論（kind 1＝beam、2＝qoe）：每批每 cell 在該 cell 的 stream 上、模型前後記 event；`t`＝發射時刻−t0；在飛窗 ≈ `[t, t+d]`（event 在空 stream 上記，GPU 時刻≈發射時刻）。
  - `d_ms＝−1`：event 取時間失敗（例如跨 context），分析時略過並計數（輸出的 `bad_event`）。
  - `ai_sm`：Green Context 階 L → `84−L`（gctx2 的 context＝切掉前 L 個 SM 後剩下的）；`none`／Eunoia → 84（整卡共用，無法分到 SM）。
- 對齊：工作者與實體層共用同一個 T0（run 的 `--t0`）。實體層 `out/<輪名>_ldpc.csv` 的時槽窗＝`[(sched_us+start_late_us)/1e6, +exec_us/1e6]` 秒，占用 `sm` 個 SM。
- 追蹤（SMTRACE）：`ctl/<輪名>/smtrace_<容器名>_g<gen>.npy`，欄 `(start_s, dur_ms, 0, 0)`；`start_s` 是 profiler 自己的時鐘，**未對齊到 t0**；torch 事件不含 grid／block。

## 三、怎麼開
```bash
cd v2
# 一輪診斷（例：卡 1、st1＋ours3e、600 s）；條件與正式輪相同，只是換啟動腳本並開 SMACCT
export STAGE=tune SYNCMODE=block INFPICK=batch CHAIN=1 SCEN=tune_median_main_c16_1201b GPU_UUID=<卡 UUID>
SMACCT=1 JOBS=$PWD/jobs/jobs_c16_f05_p167_rho1_T324.1_D3590_s1.json DUR=600 \
  CTLARGS="--tab $PWD/tab/tab_W2_sp_tdd2_c16.json --rwin 1000" \
  nice -n 19 ./run_v3esa.sh P18xD_st1 traj:st1_tune_median_main_c16_t1 ours3e > out/P18xD_st1.runlog 2>&1
# 加 kernel 追蹤（先確認 CUPTI 可用，見四）：再加 SMTRACE=1 SMTRACE_AT=120 SMTRACE_S=30
# 分析（兩張卡都沒在量實體層時才跑）
nice -n 19 python3 -B smacct_v1.py P18xD_st1 --dur 600 [--dcgm smutil/P18xD_st1.dcgm.csv] [--slots out/P18xD_st1_slots.npz]
```
- 取卡照常：旗標 `MAIN_USES_CARD1／2`（noclobber＋trap）、卡上只剩 MPS server、`setsid nohup … < /dev/null`、`ulimit -v 8000000`。
- 乾跑：`source dry/env.sh; PATH=$PWD/dry/v3e:$PATH`，用 `mkjobs_v3d.py` 產 D30 小作業檔、`DUR=30`（12-02 23:4x 以 P182DD_st1、P182DD_none 驗過）。

## 四、注意事項
1. **只用在「診斷輪」，不要混進正式數據**：event 紀錄（與更重的追蹤）會讓推論／訓練略慢；開銷尚未量。第一次上 GPU 時，請拿同方法未開紀錄的輪（例如正式輪前 600 s）比推論超時與吞吐，寫明開銷。
2. **數字的意義**：smacct 算的是「在飛時間 × 分到的 SM 數」＝占用上界，不是硬體 SM 活躍度；同租戶多窗重疊時每格截到 1；推論與訓練共用 AI 池時按覆蓋比例分。與 DCGM `SM_ACTIVE×84` 對帳時本值應 ≥ DCGM（輸出 `ours_ge_dcgm_frac`）。
3. **CUPTI 追蹤可否未知**：主機 `RmProfilingAdminOnly=1`；NVIDIA 文件對「計數器鎖住時追蹤是否可用」說法不一。開 SMTRACE 前先跑 `cupti_test_p182.py`（正式容器條件：`--user 1000`、MPS 掛載），看 `ok`。失敗時工作者只寫 rlog 錯誤，不會中斷。
4. **不支援的路徑**：Weaver 甲（w_v8_sp.py）、`INFPICK=layer`（serve_layers）沒有紀錄；`INFSERVE=seq` 本來就不支援。
5. 量測期間不做重分析：`smacct_v1.py` 對 3600 s 輪要建 720 萬格的陣列（數百 MB），只在兩卡都沒在量實體層時跑，並加 `ulimit -v 8000000`。
6. 合成資料驗算（推論 20 ms×2 cell、訓練 100 ms、AI 池 68 SM、30 s）：程式 0.0453／0.2267，與手算相符。
