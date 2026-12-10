# 程式：產生資料集用的程式（複製品）

這裡的檔案是從原位置**複製**過來的，內容沒改；程式裡寫死的路徑仍指向原位置（`/home/mitlab/stress_test/kubeflow/standalone/...`）。要在 repo 內直接執行，需先改路徑或建立對應目錄。

| 子資料夾 | 檔案 | 原位置 | 用途 |
|---|---|---|---|
| madrid_phy/ | mkmadrid.py | results/slotgc_1121/ | Madrid 授權 → U 時槽 → 碼塊（映射 A、×k、UE_CAP_BITS） |
| | mk1201.py、mk1201b.py | results/slotgc_1121/ | 產生 madrid_1201b（主實驗用 LDPC 排程檔） |
| | mk1210.py | results/slotgc_1121/ | 產生 madrid_1210（真實 MCS、PRB 吸收 ×8、4 層、延後） |
| | mkplan.py、mkplan2.py | results/slotgc_1121/ | mk1210 的依賴 |
| | slottier_v1.py、resv_v2.py | results/slotgc_1121/v2/ | SM 需求表（slot tier）與保留 |
| | madrid_cb.py、phy_load.py | results/phyload_1119/ | NR TBS（TS 38.214）、碼塊切分（TS 38.212） |
| fullL1_stage1/ | build86.sh | results/fullL1_1210/ | 在 25-3-cubb 容器內重編 sm_86 的 cuPHY |
| | mcr_env.sh | results/fullL1_1210/ | MATLAB Runtime＋aerial_mcore 環境變數（容器內 source） |
| | gentv.py、inspect_tv.py | results/fullL1_1210/scripts/ | 產生／檢查 TVnr_7304、TVnr_3942 |
| fullL1_stage2/ | gentv_yaml.py、mk_tv_yaml.py | results/fullL1_1210/stage2/scripts/ | 依 Beaver 表 4 規格產生 28 個上行向量 |
| | check28.py、cmp_tv.py | 同上 | 核對碼塊數、碼率與 Beaver 表 4 |
| | rules_madrid.py | 同上 | 流量→向量換算規則的分佈計算（規則一、規則二） |
| | mk_bench_yaml.py、bench_one.sh、parse_bench.py、tables.py | 同上 | cubb_gpu_test_bench 設定檔產生、執行與解析 |
| ai/ | gen_deepmimo.py | standalone/ | 產生 DeepMIMO 波束資料集（`--bs` 選基地台） |
| | prep_qoe.py | stage/qoe/ | O-RAN SC cells.csv → QoE 視窗資料 |

依賴：
- madrid_phy：Python 3、numpy；讀 Madrid ms_raw 需要 pyarrow（主機目前沒裝，產生時在有 pyarrow 的環境跑）。
- fullL1_*：必須在 `nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb` 容器內（Python 3.10），MATLAB Runtime R2023a、aerial_mcore 已裝在原位置 `results/fullL1_1210/mcr`、`pylib`。
- 量 GPU 的腳本（bench_one.sh 等）一律只用卡 1，**不准用 measure.py**（它會下 MPS 指令、改時脈）。

注意：fullL1_stage2 的原始碼目錄在 2026-12-11 仍被量測子代理使用中；之後若有更新，要重新複製。
