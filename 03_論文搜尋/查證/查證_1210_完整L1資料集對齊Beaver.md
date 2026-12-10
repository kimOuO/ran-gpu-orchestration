# 查證 1210：做一份「完整上行 L1（＋下行）」實體層負載資料集，完整對齊 Beaver

查證時間：2026-12-10 17:00–17:30（CST）。只做研究與規劃：沒有安裝任何東西、沒有用 sudo、沒有跑 GPU 程式、沒有改既有檔案。
做過的動作：
- 讀本機原始碼樹 `/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119/src/`（a_25.3.2、a_26.1.2、aerial-cuda-accelerated-ran＝26-2）。
- 把 Beaver PDF（arXiv 2610.02522v1，4.1 MB）下載到暫存區，用 pdftotext 逐字搜尋：`/tmp/claude-1000/s/525435210706/scratchpad/beaver/`。本機 `論文搜尋/` 和它的子目錄裡都沒有 Beaver PDF。
- 用 `docker run --rm` 不掛 GPU，進本機已有的 25-3-cubb 映像查套件（唯讀）。
- 對 MATLAB Runtime zip 和 GitHub LFS 只送 HEAD 請求查大小，沒有下載。
- 查 NVIDIA 官方文件。

標記：✓＝這次讀到原文或原始碼；◐＝推論或估算；✗＝查不到。

---

## 0. 結論先講

1. **測試向量（TV）一定要自己產生**。官方文件原句："the test vectors are not included in the release package"（✓ 自 cuBB 22-2.2 起）。這次沒有找到 NGC 上預先產生好的 TV 可下載 ✗。本機原始碼樹裡所有 `*.h5` 都只是 131 位元組的 git-lfs 指標檔，一個真的 TV 都沒有 ✓。
2. **不用買 MATLAB**。官方路線是 `aerial_mcore`（Python 包住、用 MATLAB Compiler 編好的 5GModel）加上免費的 MATLAB Runtime R2023a。官方原句："No Matlab license is required to generate TV files using the Aerial Python `mcore` module." ✓
   - 25.3.2 版的 wheel 本機只有指標檔，但 GitHub LFS 上取得到：用 tag `25.3.2` 送 HEAD，回 200、2,225,950 bytes ✓。
   - MATLAB Runtime zip 有 4,595,570,015 bytes（約 4.6 GB）✓。
   - 注意：官方文件說 "The cuBB container already has `aerial_mcore` installed"，**但本機的 25-3-cubb 映像實際上沒有裝**：`pip show` 找不到，`/usr/local/MATLAB` 也不存在 ✓。
3. **要追 Beaver，最關鍵的發現**：Beaver 的 TV 家族是「4 收天線、4 層、273 PRB、14 符元、1 個使用者、MCS 0–27」。這組在 25.3.2 原始碼的標準 PUSCH 測試表（7001–7999）裡**沒有現成對應** ✓。Beaver 寫的 Aerial 編號 8251／8214，在本機原始碼裡也對不上任何 PUSCH 案例 ✗。
   - 不過 5GModel 的 `runSim(cfg.yaml, tvName)` 可以吃自訂 yaml，裡面能設 `Nant_gNB`、`nrOfLayers`、`rbSize`、`NrOfSymbols`、`mcsTable`、`mcsIndex`，所以可以**照 Beaver 表 4 的規格一個一個產生出來** ✓（參數欄位在 `cfg_template.yaml` 讀到；能不能真的產生，要實跑才知道 ◐）。
   - 下行 TVnr_3942 **在原始碼裡有現成定義** ✓：`5GModel/nr_matlab/test/testCompGenTV_pdsch.m:380`，內容是 mcsTable=1、MCS 27、4 層、273 PRB、12 符元、4 天線。
4. **執行入口都已經編好了**（✓，`build.x86_64/` 裡都有）：
   - `cubb_gpu_test_bench`：多 cell、多通道。yaml 可以逐時槽、逐 cell 指定 TV。可用 MPS 子情境（`--M`）或 Green Context（`-n`）分 SM。
   - `cuphy_ex_pusch_rx_multi_pipe`：`--G` 開 Green Context；單 cell 吃 h5，多 cell 吃 yaml。
   - `cuphy_ex_pdsch_tx_multi_cell`：也有 `--G`。
   - pyAerial 的 `_pycuphy`。
   - **但是**：這次建置只編了 `80-real;90-real`，沒有 86 ✓。A40 是靠 sm_80 二進位相容在跑 ◐。正式量測前建議重編一份 86-real。
5. **A40 不在 25-3 官方支援清單內** ✓。25-3 的軟體清單只列 GH200，而且寫 A100 已經 EOL。**A40 跑完整 L1 估計能撐 8–14 個滿載（tv-28 等級）cell**（◐，算法見 §4），撐不到 Beaver H200 的 32 個。Madrid 不放大的時候負載很輕，16 cell 在平均情況下應該撐得住，但尖峰要實測。
6. **最小可行版本**：產生 1 個 TV（tv-28 等級的 PUSCH，4T4R4L、273 PRB、MCS 27）→ 在 A40 上用 `cuphy_ex_pusch_rx_multi_pipe` 跑單 cell，核對輸出正確 → 用 `--G` 掃 SM 數、用 `cubb_gpu_test_bench` 掃 cell 數，得到「每 cell 每時槽要幾個 SM」。需要使用者批准的是：下載約 4.6 GB 的 Runtime 加 2.2 MB 的 wheel，以及在容器裡安裝（見 §5）。

---

## 1. 測試向量怎麼取得

### 1a. 不需要 MATLAB 的途徑

| 途徑 | 結果 | 需要什麼／多大／授權 | 標記與來源 |
|---|---|---|---|
| NGC／官方預先產生的 TV 下載 | **沒有**。官方原句：「since cuBB 22-2.2 … the test vectors are not included in the release package」。NGC 資源頁與文件目錄裡沒有找到 TV 下載 | — | ✓ https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/quickstart_guide/generating_tv.html ；✗（NGC 沒有逐頁翻完） |
| GitHub 倉庫的 git-lfs | `testVectors/` 只有 `cuPhyChEstCoeffs.h5`（通道估計係數，TV 執行時要用），其他 TV 沒有放進倉庫。`.gitattributes` 雖然列了檔名（例如 `TV_cuphy_F14-US-33…h5`），但檔案本身不在 | LFS 免費取得 | ✓ 本機 `src/aerial-cuda-accelerated-ran/testVectors/`、`src/a_25.3.2/testVectors/.gitattributes` |
| **aerial_mcore**（官方推薦） | 不需要 MATLAB 授權，但需要**免費的 MATLAB Runtime**。所以不算「完全不用 MATLAB 的東西」，只是不用付費 | 見 1b | ✓ 官方原句："No Matlab license is required to generate TV files using the Aerial Python `mcore` module." 與 "We do not recommend using Matlab to generate TV files. Use the Aerial Python `mcore` module instead." |
| pyAerial 自己產生 | pyAerial 能用 `PdschTx` 模擬 PUSCH 發送端，再接 `PuschRx`（完整融合的 cuPHY PUSCH 接收管線），**在 Python 裡即時產生每個時槽的輸入、直接跑**。本機 `_pycuphy.cpython-310…so` 已經編好。但 pyAerial **沒有寫出 cuPHY TV 格式 h5 的功能**（src 裡沒有 h5py 寫 TV 的程式） | 不需下載。Sionna／TensorFlow 只有在要做通道模型時才需要；只加 AWGN 用 cupy 就夠（25-3-cubb 映像有 cupy 13.4.1、h5py 3.13.0 ✓，**沒有** `aerial` 套件 ✓）。授權 Apache-2.0 | ✓ `pyaerial/notebooks/example_pusch_simulation.ipynb`（原句 "PUSCH transmitter is emulated by PDSCH transmission with properly chosen parameters"）；`pyaerial/src/aerial/phy5g/pusch/pusch_rx.py` |
| pyAerial 產生資料後，自己轉成 TV h5 | 理論上可行：cuPHY 讀 TV 時要的欄位是 `gnb_pars`、`tb_pars`、`ue_pars`、`ueGrp_pars`、`cellStat_pars`、`DataRx`、`reference_*`…，數十個。要自己寫轉換器 | 工作量大，欄位漏一個就會丟 `cuphyHDF5_exception` | ◐ 從 cuPHY 原始碼 grep 出來的欄位名 |
| cuPHY 內建的 Python 產生器 | 沒有。`cuPHY/` 下沒有 TV 產生器，TV 一律來自 5GModel | — | ✓（grep 結果） |
| Sionna | 能做 5G NR PUSCH 的發送與接收，但它是 TF 實作，**不產生 Aerial TV**，也不跑 cuPHY kernel。不能拿來對齊 Beaver | — | ◐ |

### 1b. aerial_mcore 加 MATLAB Runtime 的完整步驟

官方步驟（✓，出自 generating_tv.html，25-3 版）：
```
# MATLAB Runtime R2023a Update 1
wget https://ssd.mathworks.com/supportfiles/downloads/R2023a/Release/1/deployment_files/installer/complete/glnxa64/MATLAB_Runtime_R2023a_Update_1_glnxa64.zip
unzip …; sudo ./install -mode silent -agreeToLicense yes
sudo apt install -y libxcomposite1 libnss3 libxrandr-dev …（一串 X11／音訊函式庫）
# aerial_mcore
sudo -H pip install ${cuBB_SDK}/5GModel/aerial_mcore/aerial_pkg/dist/aerial_mcore-*.whl
cd ${cuBB_SDK}/5GModel/aerial_mcore/examples; source ../scripts/setup.sh
python3 example_runSim.py <cfg.yaml> <tvName>               # 單一自訂組態
python3 example_testCompGenTV_pusch.py                      # 指定 TC 編號（範例 7201、7202）
REGRESSION_MODE=1 python3 example_5GModel_regression.py allChannels   # 全部（不要做，見下）
```
- **版本要對上** ✓：25.3.2 的 `setup.sh` 寫死 R2023a 路徑；最新 26-2 版改成 R2026a。所以 25.3.2 必須搭 R2023a。
- **空間** ✓／◐：
  - Runtime zip 4.6 GB（HEAD 實測），安裝後估計約 6–10 GB ◐。
  - **全部 TV 回歸測試**的官方需求是 "at least 64GB of memory and 430GB of available disk space"、"Hyperthreading must be enabled" ✓。本機根分割區只剩 227 GB ✓，**做不了全部回歸**，只能挑需要的組態產生。
  - 單一 TV 大小：參考官方範例 `TV_cuphy_F01-DS-01…MIMO4x4_PRB106…h5` 是 35 MB ✓。4T4R、273 PRB 的 PUSCH TV 估計每個 10–60 MB ◐。28 個（Beaver 上行家族）估計 0.3–1.7 GB ◐。
- **時間**：官方寫 E2E 那一小組 "completes in less than a minute"、全部 "less than one hour on a 24-core x86 host" ✓。單一 runSim 估計數十秒到數分鐘 ◐。
- **能不能不用 sudo、不改驅動、在容器內做**：
  - 驅動：完全不碰。TV 產生是純 CPU 的 MATLAB 程式 ✓（`nr_matlab` 是 .m 原始碼）。
  - 主機 sudo：不需要。
  - 容器內：25-3-cubb 映像的使用者是 `aerial`（uid 1000），**容器內有免密碼 sudo** ✓（實測 `sudo -n true` 成功）。所以照官方步驟用的是「容器內 sudo」，只影響容器，不碰主機 ◐。這仍算動到安裝，需要使用者批准。
  - **完全不用 sudo 的替代做法** ◐（沒實測）：
    - Runtime 安裝器加 `-destinationFolder <家目錄或掛載目錄>` 裝到使用者目錄。
    - wheel 用 `pip install --user`。
    - 把 `setup.sh` 複製一份，改 `LD_LIBRARY_PATH` 指到新路徑，原檔不改。
    - X11 那串函式庫：先在容器裡 `ldd` 看缺哪些；若真的缺，就要改用官方 Dockerfile 做衍生映像（`docker build`，不需要主機 sudo，但會多一個映像，約數 GB）。
  - 建議把 Runtime 裝在主機的一個資料夾，掛進容器（`-v`），之後重開容器不必重裝 ◐。
- **ARM 不支援**（"TV generation is NOT supported on ARM"）✓。本機是 x86，不受影響。

### 1c. 本機原始碼裡現成的 TV 與 TV 清單

| 項目 | 找到什麼 | 標記與位置 |
|---|---|---|
| 真的 `.h5` TV | **0 個**。39 個 `.h5` 全是 LFS 指標（131 bytes，ASCII）：`testVectors/cuPhyChEstCoeffs.h5`、`cuMAC/testVectors/4T4R_type*/…`；另外 3 個是 hdf5 單元測試的小範例 | ✓ |
| aerial_mcore wheel | 25.3.2：`5GModel/aerial_mcore/aerial_pkg/dist/aerial_mcore-0.20241.8888.8888-py3-none-any.whl` 是指標檔（oid sha256:768cec…，size 2225950）。26-2 版是 `aerial_mcore-0.20261.508652…whl` | ✓ |
| **PDSCH TVnr_3942 的定義** | `5GModel/nr_matlab/test/testCompGenTV_pdsch.m:380`：`3942, 1, 27, 4, 0, 273, 2, 12, …, 4, 0; % mcsTable=1, 256QAM`。欄位：mcsTable=1、mcs=27、nl=4、rb0=0、Nrb=273、sym0=2、Nsym=12、nAnt=4。同一組裡還有 3936–3949（4 層 2/3 DMRS，QPSK 到 256QAM）、3964–3971（4 符元） | ✓ |
| PUSCH 標準測試表 | `testCompGenTV_pusch.m`，TC 7001–7999。其中 4 層＋273 PRB＋4 天線只有 11 列：7207、7254、7302（table0 MCS28 max CB）、**7304（table1 MCS27 max CB）**、7306、7321–7323（MCS20）、7429、7438、7477。**沒有 MCS 0–27 的完整家族** | ✓ |
| PUSCH 效能 TV 家族 | `testBenches/perf/testcases_avg_F08.json`：`F08-US-*` 是 MIMO2x4／1x4、PRB 24–272、12 符元。`F14-US-*` 是 16 天線（mMIMO）。都**不是** Beaver 的 4T4R4L 273 PRB 家族 | ✓ |
| 參考名單 | 原始碼引用的 TVnr 編號有 835 個不同的值（例如 `TVnr_7xxx`、`TVnr_9xxx_gNB_FAPI_s0`）；pyAerial 單元測試的 PUSCH 名單在 `pyaerial/scripts/pusch_tvs.txt`（339 個，7018 起）；launch pattern 範例在 `testVectors/multi-cell/*.yaml/json` | ✓ |
| Beaver 的「8251／8214」 | 本機搜尋只對到 SRS（8214）和 DLMIX 迴圈（8232:8251），不是 PUSCH。編號出處不明 | ✗ |

**Beaver 上行家族怎麼補**：用 runSim 自訂 yaml，設 `carrier.Nant_gNB=4`、`pusch.nrOfLayers=4`、`rbStart=0`、`rbSize=273`、`StartSymbolIndex=0`、`NrOfSymbols=14`、`mcsTable=1`、`mcsIndex=0…27`，單一 UE，SNR 40 dB（照 perf TV 慣例 `snrdb40`）◐。
- 核對依據：Beaver 表 4 的 MCS 0 碼率 0.117＝120/1024，對上 38.214 表 5.1.3.1-2 ✓（Beaver 原句 "one row per MCS (3GPP MCS Table 2 [2])"）。
- 產生後可以核對每個 TV 的碼塊數是不是 11、17、13 … 152（表 4 的 "Code Blocks" 欄）。這是很好的自我檢查。

---

## 2. 完整 PUSCH／PDSCH 管線的執行入口（本機已建置，✓ 在 `build.x86_64/` 找到執行檔）

| 入口 | 吃什麼 | cell 數 | SM 控制 | 逐時槽換組態 | 標記與位置 |
|---|---|---|---|---|---|
| `testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench`（Python 包裝：`testBenches/perf/measure.py`） | yaml：`cells: k`、`slots: [{PUSCH: [cell0 的 TV, …], PDSCH: […]}, …]`，可同時放 PUSCH／PDSCH／PRACH／PUCCH／PDCCH／SSB／CSIRS | yaml 的 `cells` 指定；`measure.py --start/--cap` 可以掃 | `--M <各情境 SM 數>`（MPS 子情境）；`-n` 改用 Green Context；`run.py` 開 Green Context 時預設不啟 MPS | **可以**：`slots` 是一個清單，每個時槽、每個 cell 可以放不同 TV（`perf/measure/TDD/traffic.py` 的 `traffic_het` 就是隨機挑）。`-u 5` 是 DDDSUUDDDD 長樣式。量的是 CUDA event 的 GPU 執行時間，不含 setup 和 CPU | ✓ README 原句 "It repeatedly launches a pre-defined pattern on the GPU and measures latency per channel using CUDA events … channel objects are reset between patterns." |
| `cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe` | `-i` 單 cell 給 h5、多 cell 給 yaml；`--S` 指定 yaml 裡的時槽索引 | yaml 決定 | `--G <SM 數>` 用 Green Context；`--M` 用 MPS（兩者不能同時用） | 一次跑一個時槽組態 | ✓ usage 原句 "--G SM count  Use green contexts with specified SM count per context. Do not use in combination with --M (MPS)" |
| `cuPHY/examples/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell` | `-i` yaml（slot/cell config），`-k` 對參考輸出 | yaml | `--G` | 同上 | ✓ |
| pyAerial `PuschRx`／`PdschTx` | Python 陣列（每時槽的頻域樣本＋組態） | 每 cell 一個物件 | 繼承行程的 CUDA 情境（可在外部設 MPS） | **可以，逐時槽傳 `pusch_configs`**，但 Python 呼叫開銷不能算進時槽延遲 | ✓ `pusch_rx.py:203 def run(rx_slot, slot, pusch_configs)` |
| 已有的 `ldpc_slot` | 只有 LDPC | — | — | — | ✓（11-19） |

Green Context 在 Ampere 上的限制 ✓（CUDA Driver API 文件）：「Compute Architecture 7.X and 8.X … The smCount must be a multiple of 2」。所以 A40 可以 2 SM 一階，比 H200 的 8 SM 一階更細。

**相容風險** ✓／◐：
- 建置只編 `80-real;90-real`（`build_25-3.log`："cuPHY using CMAKE_CUDA_ARCHITECTURES=80-real;90-real"）✓。sm_80 的二進位可以在 8.6 上跑（11-19 的 LDPC 驗證過），但：
  - 原始碼有 `*_sm86.cu` 專用核心，目前沒有被編進去 ◐；
  - 沒有 PTX ◐。
- 建議另開一個建置目錄，用 `-DCMAKE_CUDA_ARCHITECTURES=86-real` 重編，不覆蓋原本的 `build.x86_64`。
- `measure.py` 預設會改 GPU 時脈與功率上限（`--freq`、`--power`），這需要特權。執行時要拿掉這兩個參數，或改用原生指令（`--test` 印出指令後手動跑）◐。

---

## 3. 「流量 → 每時槽每 cell 的 L1 組態」

### 3a. Beaver 原文怎麼寫（✓ 逐字，全文 grep "Madrid"／"intensity" 只有下面幾處）
> "The Madrid dataset records millisecond-granularity traffic from a commercial base station [6]. We select the single base station trace and map its traffic intensity to vRAN demand, and replicate the resulting workload across 16 cells. The O-RAN TRACTOR dataset records the time-varying MCS observed by four user devices [9]. Assuming full PRB utilization, we replicate each device's MCS trace across four cells, yielding a 16-cell workload in which temporal variation is driven by the measured MCS changes."（§6.2）

> "Under two real-world cellular traces [6, 9] capturing changes in cell configuration and traffic intensity, Beaver adapts the SM allocation every slot …"（§1）

> "Fig. 11(a) shows the rapidly varying vRAN workload based on the Madrid trace …"

附錄 A：
> "An Aerial test vector is a reproducible input for one execution of the radio pipeline. Each uplink vector represents one 0.5-ms slot and stores the received frequency-domain samples, the radio configuration—including its resource blocks, symbols, modulation and coding scheme (MCS), code rate, MIMO layers, and reference-signal configuration—and reference outputs for checking the decoded result. The benchmark replays this slot and replicates it across cells. A test vector therefore defines the work for one cell in one slot; it is not a multi-slot traffic trace."

> "We choose the four-receive-antenna, four-layer family because it is the only supplied family that covers every MCS value, 0–27, while also using the maximum carrier bandwidth and maximum single-user layer count. This family contains 35 vectors on a 100-MHz carrier with 273 resource blocks and one user. Each vector captures one complete 0.5-ms uplink slot. … these vectors assign all 14 to PUSCH. The 16-symbol configuration instead counts uplink symbols across a DDDSU pattern … Because our benchmark replays only the full uplink slot, each test vector contains 14 symbols."

> 表 4 註："Antenna count (4), user count (1) and transport-block count (1) are constant and omitted; every vector spans 273 PRBs. In Aerial's own numbering, vector 21 is 8251 and vector 28 is 8214."

附錄 B：
> "For the downlink evaluation, we use Aerial PDSCH test vector TVnr_3942 … Vector 3942 represents a 0.5 ms slot on a 100 MHz FR1 carrier with 273 physical resource blocks and 30 kHz subcarrier spacing. It contains one full-band UE, four transmit and four receive antennas, four MIMO layers, and an MCS-27, 256-QAM grant. The evaluation replicates this vector across 52 cells and assigns 72 of the H200's 132 SMs to the downlink …"

**結論**：Madrid 的「強度 → 需求」怎麼對應，原文**確實沒寫**：沒有 PRB 換算、MCS 換算、LTE→NR、倍率，都沒有 ✗。唯一的線索是：
- 所有 TV 都是 273 PRB 滿頻寬，而且只有 MCS 不同 ✓。
- §1 說兩個 trace 合起來「capturing changes in cell configuration and traffic intensity」✓。

由此推測，Beaver 對 Madrid 的做法**很可能是「依流量強度選 28 個 TV 之一」或「改變活躍 cell 數」**（◐ 純推測，論文裡要寫成「Beaver 沒有說明，我們採用 X」）。

### 3b. 我們可以怎麼設計（三案，都可以重現、都寫得清楚）

共同前提（沿用 11-27 已核可的映射 A）：
- 只取上行 II-816。
- 每 2.5 ms 收成一個 NR 上行時槽（每秒 400 個）。
- 複製 16 cell（同步或錯開）。

| 案 | 每時槽每 cell 的組態 | TV 庫大小 | 優點 | 缺點 |
|---|---|---|---|---|
| **A：Beaver 庫＋MCS 對應（最貼近 Beaver）** | 固定 273 PRB、4 層、14 符元。MCS＝該時槽 LTE 授權依 PRB 加權的頻譜效率，換到 NR 表 2 最接近的 MCS（0–27）。空時槽：該 cell 不送 PUSCH | 正好 28 個＝Beaver 家族 | TV 庫和 Beaver 一模一樣，SM sizer 的 28×36 掃描可以照做 | 只有 MCS 在變，**流量強度（PRB 使用量）不見了**。Madrid 平均 PRB 使用率很低，滿 PRB 會嚴重高估。比較接近 TRACTOR 的「Assuming full PRB utilization」 |
| **B：PRB 階×MCS 階（建議主案）** | PRB＝Σnof_prb/50×273，向上取到 8 階（例如 32、64、96、128、160、200、240、273）。MCS 同案 A，取 8 階（QPSK 2、16QAM 2、64QAM 2、256QAM 2；或直接用 0、4、9、13、17、20、24、27）。4 層 | 64 個 | 同時保留「強度」和「組態」兩種變化，對上 Beaver §1 那句。TV 數可控（估計 1–3 GB） | PRB 和 MCS 要量化，需要寫清楚 |
| **C：位元保留（接續現有 ×8 做法）** | 目標 TBS＝時槽總位元×k（k＝1 為主、8 為敏感度）。MCS 照案 A，PRB 取「NR TBS(4 層, PRB, MCS) ≥ 目標」的最小階 | 與 B 共用 | 和既有 LDPC-only 資料直接可比（同一份碼塊數） | 4 層之下 TBS 容量大，PRB 會很小，負載更輕 |

**4 天線 4 層**：照 Beaver 固定 4T4R、4 層、1 UE ✓（附錄 A 原句）。
- Madrid 是 LTE 10 MHz，原資料沒有層數；Domino 的 T-Mobile 段「全部 1 層」✓（`實測_1127_Domino其餘五段.md`）。
- 所以「4 層」是**對齊 Beaver 的假設**，不是資料本身的性質，論文要明講。
- 敏感度可以加一組 1 層的 TV（例如 1T4R 1 層），和 Domino 的實況對照。

**每時槽即時產生 vs. 預先產生 TV 庫**：
- 預先產生 TV 庫，再用 `cubb_gpu_test_bench` 的 `slots` 逐時槽指定：**建議用這個** ✓。GPU 上跑的就是 Aerial 的 TV 路徑，和 Beaver 同一套。
- pyAerial 每時槽即時產生：能做到任意 PRB／MCS，但 Python 開銷會混進時序，而且 kernel 走 pyAerial 包裝，不是 Beaver 的測試平台 ◐。適合當「TV 庫量化誤差」的對照組，不適合當主實驗。

**yaml 長度的風險** ◐：
- 30 秒＝12,000 個上行時槽 × 16 cell。`cubb_gpu_test_bench` 每個樣式都要 setup 通道物件，`slots` 清單太長可能吃光記憶體，或讓 setup 時間很長。
- 對策：
  - 把 trace 切成每段 N 個時槽，分批跑；或
  - 先把每個（cell 組合 → TV 組合）去重，只量各種組合的延遲分布，再依 trace 序列重組。
- Beaver 的 SM sizer 本來就是「離線量同質組合 → 組合出異質時槽」✓，所以後者和它的做法一致。

**TRACTOR**：KPI 每 250 ms 回報一次，含 `ul_mcs`（◐ 來自搜尋摘要，倉庫 https://github.com/genesys-neu/TRACTOR ，本次沒有打開）。照 Beaver「滿 PRB、每台裝置的 MCS 複製到 4 cell」→ 直接用 28 個 TV 的庫（案 A）。

**Domino 5G**：本機已有分析（`實測_1127_Domino其餘五段.md`），是 NR 100 MHz、有 PRB／MCS／層數，可以直接套用案 B，不必做 LTE→NR 換算（◐）。

### 3c. 補充設計（12-10 追加需求）：每筆授權用真實 MCS，並保留「每 UE 每時槽位元 ×8」

參考既有程式（只讀）：
- `results/slotgc_1121/mkmadrid.py`（映射 A：位元保留、2.5 ms 合成一個上行時槽、同 RNTI 合成一個 TB、碼率用 LTE 頻譜效率對 38.214 表 1，×k 有每 UE 上限 `UE_CAP_BITS`）。
- `results/phyload_1119/madrid_cb.py`（PRB＝nof_prb/50×273；MCS 用 tbs÷(nof_prb×144) 對 NR 表 2 最接近者）。
- `phyload_1119/phy_load.py` 的 `tbs()`／`code_blocks()`（NR TBS 依 38.214 §5.1.3.2，每 PRB 144 RE）。

**先釐清一個矛盾** ✓（用數字說明）：
- 舊的 `madrid_cb.py` 是每 1 ms 把 PRB 按比例放大（nof_prb/50×273）。但映射 A 是把 **2.5 ms 的授權塞進一個 NR 上行時槽**。
- 照比例放大 PRB 再合併 2.5 ms，PRB 總和最多會到 2.5×273，**超過一個時槽能給的量**。
- 頻寬時間比：LTE 10 MHz 在 2.5 ms 內有 50×144×2.5＝18,000 個 RE，NR 一個時槽有 273×144＝39,312 個 RE，比值約 0.46。
- 所以 **PRB 不能照比例放大，要從位元反推**。

**規則（建議定案版，每步標出依據）**：

1. **每筆授權的真實 MCS → 頻譜效率**（✓ 規格，◐ 實作細節）：
   - LTE 上行 I_MCS 0–28 依 36.213 Table 8.6.1-1 查出 (Qm, I_TBS)，再用 Table 7.1.7.2.1-1 查 TBS(I_TBS, nof_prb)。
   - 頻譜效率 SE_LTE＝TBS／(nof_prb×144)。
   - 每列用 `tbs_sum` 核對查表值（舊筆記：>99.9% 一致 ✓）；不一致的列以表值為準並計數。
   - I_MCS 29–31 照現行規則，沿用前一次新傳。
2. **LTE MCS → NR MCS**：在 38.214 **表 5.1.3.1-2**（mcsTable=1，Beaver 用的表）中取 SE 最接近、而且 **Qm 不超過 LTE 調變階數** 的 MCS。
   - 結果只會落在 NR MCS 0–19（QPSK／16QAM／64QAM）◐：LTE 上行最高 64QAM，I_TBS 26 的 SE 約 4.9–5.0，對到表 2 的 MCS 19（SE 5.12）上下。
   - **意思是：Madrid 真實 MCS 永遠到不了 Beaver 的 tv-21（MCS 20）和 tv-28（MCS 27）這兩個 256QAM 壓力組態**。論文要明講；壓力測試仍可另外用 tv-21／tv-28。
   - 換算的主要依據是 SE 而不是 MCS 編號，因為 LTE 和 NR 的 MCS 編號不對應 ✓（兩張表的格數、碼率都不同）。
3. **位元 ×8（cell 忙碌度）**：每 UE 每時槽的合併 TB 位元 A_u（2.5 ms 內同 RNTI 的授權總和）乘 k＝8。
   - **MCS 不跟著 ×8 改變**：放大代表「同樣無線條件下有更多資料要送」，使用者的 SINR 沒變，所以 MCS（SE）維持真實值 ◐（設計選擇）。
4. **PRB 從位元反推（吸收放大量）**：PRB_u＝滿足 NR_TBS(PRB, MCS_u, L) ≥ k·A_u 的最小 PRB（用 `phy_load.tbs` 逐格查表，L＝層數）。
   - 用一張 274×20 的表加二分搜尋就夠了。
5. **層數 L**：建議主案 **L＝4**（對齊 Beaver），並附 L＝1 的敏感度。理由是容量剛好對得上（◐，用上面的 RE 比算）：
   - 一個 LTE 時段滿載、×1、L＝1 時，約佔 NR 時槽 46% 的 PRB；×8、L＝1 時要 3.7 倍的 PRB，**必定溢出**。
   - ×8、L＝4 時，LTE 滿載約佔 **92%**；一般忙時（LTE 上行 PRB 使用率 13–25% 這一級 ◐）約佔 15–25%。也就是說，**「×8＋4 層」讓 cell 忙碌度在 0–約 90% PRB 之間變化，不會系統性溢出**，這是一個可以寫進論文的理由。
   - 錨點 ✓（`phy_load.tbs`，273 PRB）：L＝4 時 MCS 19 的 TBS＝803,304 位元（96 碼塊）、MCS 27 為 1,179,864 位元（141 碼塊）；L＝1 時 MCS 19 的 TBS＝200,808 位元（24 碼塊）。
6. **每 cell 每時槽的 PRB 上限 273**：ΣPRB_u > 273 時有三種處理，建議 (a)：
   - (a) 超出的 UE（依 PF 或 RNTI 順序）**延到下一個上行時槽**（先進先出積壓），並統計積壓時槽比例與最大延遲；
   - (b) 按比例截斷位元（等於丟資料）；
   - (c) 照算不截（超過實體上限，不合理）。
   - 每 UE 另有上限：PRB_u ≤ 273（相當於現行的 `UE_CAP_BITS`，但改用 L 層計算）。
7. **兩條量測軌由同一份資料驅動**（關鍵）：

| 量 | 由什麼決定 | 給哪個實驗 |
|---|---|---|
| LDPC 碼塊數、碼率、BG | 每 UE 的 k·A_u 與 NR TBS 的實際碼率（38.212 分段，同 `code_blocks`） | 既有 `ldpc_slot`（LDPC-only） |
| 前段工作量（通道估計、等化、軟解調） | ΣPRB_u × L × 天線數 4 | 完整 L1 TV |
| 每 cell 的 TV 選擇 | (PRB_tot＝ΣPRB_u, MCS_eq) | `cubb_gpu_test_bench` 的 slots |

- 同一份「每時槽每 UE 的 (k·A_u, MCS_u, PRB_u, L)」可以同時餵兩條軌。這樣 LDPC-only 和完整 L1 的負載**只差在有沒有前段**，可以直接對照 ✓（設計）。
- 碼率注意：NR TBS 是「向上取到可用 PRB」，實際碼率＝k·A_u／(PRB_u·144·Qm·L)，會略低於表上的 R。LDPC 軌要用 NR TBS 實際值（等於把 TB 填滿）還是用 k·A_u 原值（TB 不填滿），需要定案。建議用 NR TBS 實際值，和 TV 一致 ◐。

8. **多 UE 怎麼變成 TV**：Beaver 的 TV 都是 1 個 UE ✓，但 Madrid 每 cell 每時槽中位數 2 個 UE、最多 13 個 ✓（11-27 實測）。三種做法：
   - **(i) 等效單 UE（建議主案）**：PRB_tot＝ΣPRB_u；MCS_eq＝依 PRB 加權的平均 SE，在表 2 取最接近者；再把 (PRB_tot, MCS_eq) 量化到 TV 庫的格子：PRB 往上取，MCS 取最接近。
     - 前段工作量保留（PRB_tot 相同），位元近似保留。
     - 碼塊數會和逐 UE 分段略有不同：多個小 TB 合成一個大 TB，碼塊數變少、每塊變大。要報告兩者的差距 ◐。
   - (ii) 多 UE TV：runSim 的 yaml 可以設多個 UE（PUSCH UE group）◐，但組合數會爆量，只適合挑代表時槽做驗證。
   - (iii) pyAerial 即時產生：逐時槽給多 UE 組態，當量化誤差的對照組 ◐。
9. **TV 庫格點**（◐ 建議）：
   - MCS：NR 表 2 的 0–19，共 20 格（真實 MCS 只會用到這些），另加壓力用的 20、27。
   - PRB：{8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 273}，共 13 格。
   - 合計約 262 個 TV，每個 10–60 MB，約 3–15 GB ◐，本機磁碟夠用。
   - 實際用到的格子先用 CPU 從 trace 統計，只產生出現過的格子，數量可能少很多。
   - 量化誤差：PRB 往上取最多多一格，例如 128→160 是 +25%。要報告「量化前後 ΣPRB 與碼塊數的差」。

一句話：**MCS 用真實值（反映通道），×8 只放大位元，放大量全由 PRB 吸收；4 層讓「×8 後的 LTE 滿載」剛好約等於 NR 一個時槽的容量。同一份每 UE 表同時決定 LDPC 碼塊數（位元）和完整 L1 的 TV（PRB×層×MCS）。**

---

## 4. A40 的支援狀況與能撐幾個 cell

- **官方支援清單** ✓（https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/release_notes/software_manifest.html ）：
  - GPU 欄只有 "| GPU | GH200 |"；
  - "Aerial support of Gigabyte E251-U70, AX800, A100X, A100, CX6-DX has reached End of Life (EOL)."；
  - 驅動 "GPU Driver (OpenRM): 575.57.08"、"CUDA Toolkit: 12.9.1"。
  - **A40 沒有出現**；本機驅動 570.211.01 也低於官方的 575.57.08。
- **已知風險**：
  1. 驅動 570（CUDA 12.8）搭容器 CUDA 12.9：11-19 實測 LDPC 可以跑 ✓，但完整管線用到的 API（含 Green Context，需要 12.4 以上）沒有測過 ◐。
  2. 只編 sm_80（見 §2）◐。
  3. A40 是 GDDR6，約 696 GB/s（◐ 規格），L2 6 MB；tv-28 每 cell 每時槽 17.2 MB（✓ 表 4），記憶體壓力比例比 H200 大很多 ◐。
  4. `measure.py` 會鎖時脈、改功率（需要特權）◐。
  5. 官方建議的 MPS 模式要另起 MPS daemon，會和我們既有的四片 MPS 設定互相干擾。要排在主機安靜的時段，並且先停既有的 daemon（需要使用者批准）◐。
- **Beaver 的 A100 原句** ✓（§6.3）："The vRAN workload comprises seven cells on A100 and GB10 and 16 cells on GH200. We allocate 36 of the A100's 108 SMs, 24 of the GB10's 48 SMs, and 64 of the GH200's 132 SMs to the vRAN, leaving the remaining SMs to the co-tenant."
- 其他錨點 ✓：
  - H200 獨跑 "reaches the 1.5 ms deadline at 32 cells"；
  - 20 個同質 cell 時 "72 SMs is the smallest deadline-safe allocation"；
  - τ0 在 QPSK 最高到 244 μs，τ2 每 cell 21→49 μs（QPSK→256QAM），τ1 小於 11 μs。
- **A40 估算** ◐（只是數量級，要實測）：
  - 每 cell 需要的 SM：H200 是 72/20＝3.6；A100 是 36/7＝5.1（這是有共置負載、含安全餘量時的配置）。
  - A40 有 84 SM，時脈和記憶體都比 A100 差。用 Beaver 的模型 L＝τ0＋C·τ1＋(M/s)·C·τ2 估：把 τ2 依 SM 比例（132/84）和頻寬落差放大約 2×，得到每 cell 約 100 μs；τ0 約 0.25 ms，安全餘量約 0.15 ms。在 1.5 ms 期限內：
    - 全卡給 vRAN：**約 9–14 個 tv-28 cell**（取 tv-21 這種偏運算的組態約 8–12 個）。
    - 分一半 SM（42 SM）：**約 5–7 個**（和 A100 的 7 cell／36 SM 同一級）。
  - 對我們的 16 cell：
    - 照 Madrid 不放大（每 cell 平均 1.5–2 個碼塊，tv-28 是 152 個），平均負載是滿載的 1–2%；就算考慮 τ0 這種固定開銷，16 cell 應該也撐得住 ◐。
    - 但如果用案 A（滿 PRB）或 ×8 尖峰，16 cell 很可能超過 A40 的期限 ◐。
  - 這一點正是最小可行版本要先量的。

---

## 5. 分步驟實作計畫

| 步 | 做什麼 | 下載／安裝 | 要使用者批准？ | 預估時間 | 風險 |
|---|---|---|---|---|---|
| 0 | 另開建置目錄，用 `-DCMAKE_CUDA_ARCHITECTURES=86-real` 重編 cuPHY＋testBenches（不覆蓋舊的 build） | 無，用現有容器 | 要（會用 CPU 約 1 小時，佔數 GB） | 0.5–1.5 h | 低。86 的編譯路徑也可能出錯，那時退回 sm_80 二進位 |
| 1 | 用 LFS 媒體網址取回 25.3.2 的 `aerial_mcore-…whl`（2.2 MB）與 `cuPhyChEstCoeffs.h5`，放到新資料夾，不覆寫原始碼樹 | 約 2–3 MB | 要（對外下載） | 5 min | 低 |
| 2 | 下載 MATLAB Runtime R2023a Update 1（4.6 GB），裝到使用者目錄（`-destinationFolder`），掛進容器；wheel 用 `pip install --user`；複製一份 setup.sh 改路徑 | 4.6 GB 下載＋安裝後約 6–10 GB；**要同意 MathWorks 授權** | **要**（大檔下載、授權同意；缺 X11 函式庫時可能還要容器內 sudo 或衍生映像） | 0.5–1 h | 中：缺函式庫；Runtime 和容器的 glibc 版本不合 |
| 3 | 產生 1 個 TV：PUSCH 4T4R4L、273 PRB、14 符元、MCS 27（類 tv-28），用 runSim 自訂 yaml；同時用 `testCompGenTV_pdsch(3942)` 產生 TVnr_3942 | 無 | 不必（已在步 2 批准的範圍內） | 0.5 h | 中：yaml 欄位或 TC 參數不熟。先試 `example_testCompGenTV_pusch.py` 的 7201 確認環境沒問題 |
| 4（**最小可行版本**） | 單 cell、A40：`cuphy_ex_pusch_rx_multi_pipe -i <tv.h5> -r 1000`，核對 CRC／TB 正確。再 `--G 8,16,…,84` 掃 SM，量 p50／p99.9 | 無 | **要**（用 GPU；要排在主機安靜時段，並停掉／避開既有 MPS daemon） | 1–2 h | 中：Green Context 在驅動 570 上的行為；sm_86 相容性 |
| 5 | 多 cell：用 `cubb_gpu_test_bench` 的原生指令（`measure.py --test` 印出來後手動跑，不鎖時脈），掃 C＝1…16，得到 A40 的 τ0／τ1／τ2 | 無 | 要（GPU） | 半天 | 中：yaml 格式；MPS 與 Green Context 的切換 |
| 6 | 產生 TV 庫：Beaver 家族 28 個（案 A），再加案 B 的 PRB×MCS 64 個。逐一核對碼塊數是否等於 Beaver 表 4 | 磁碟約 1–5 GB | 不必（CPU） | 2–6 h（CPU 背景跑） | 低到中：檔案大小 |
| 7 | 寫 `madrid_to_l1.py`（新檔，依 §3c：真實 MCS→NR 表 2、位元×8、PRB 由位元反推、L＝4、溢出延到下一時槽；同時輸出 LDPC 碼塊排程檔與 TV 選擇）：映射 A 的時槽 → 每 cell 的（PRB 階、MCS 階）→ TV 名稱 → 產生 `cubb_gpu_test_bench` 的 slots yaml（分段）；另外寫 TRACTOR、Domino 的版本 | 無 | 不必 | 1–2 天 | 中：量化規則要和使用者定案 |
| 8 | 下行：TVnr_3942 單 cell → 多 cell，375 μs 期限 | 無 | 要（GPU） | 半天 | 中：A40 下行能撐的 cell 數可能遠少於 52 |
| 9 | 和現有 LDPC-only 負載對照：同一段 Madrid、同樣 16 cell，比較每時槽 SM 需求與延遲分布 | 無 | 要（GPU） | 1 天 | 低 |

**最小可行版本（步 1–4）**：
- 下載 4.6 GB＋2 MB；
- 產生 1 個上行 TV（類 tv-28）＋TVnr_3942；
- 在 A40 上以單 cell 跑通完整 PUSCH 並核對輸出；
- 用 Green Context 掃 SM，交出「單 cell 每時槽的 GPU 時間 vs SM 數」曲線，加上 2–3 個 cell 數的點。

預估總時間約 1 個工作天，前提是 Runtime 沒有缺函式庫。

**需要使用者批准的事項**：
1. 下載 MATLAB Runtime 4.6 GB，並同意 MathWorks 的 Runtime 授權；
2. 從 GitHub LFS 下載 aerial_mcore wheel（2.2 MB）；
3. 在容器內安裝（使用者目錄方式；如果缺函式庫，就要容器內 sudo 或 `docker build` 衍生映像）；
4. 重編 sm_86 版本（新建置目錄，佔數 GB）；
5. 使用 GPU 的時段，以及暫停／避開既有的 MPS daemon；
6. 選定 Madrid 映射案（建議 B 為主、A 和 C 為敏感度），以及「4 層」這個假設要寫進論文。

---

## 6. 來源

- Beaver PDF：https://arxiv.org/pdf/2610.02522 （本機暫存 `/tmp/claude-1000/s/525435210706/scratchpad/beaver/beaver.pdf`、`raw.txt`）
- 官方 TV 產生文件（25-3）：https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/quickstart_guide/generating_tv.html
- 25-3 軟體清單：https://docs.nvidia.com/aerial/cuda-accelerated-ran/25-3/release_notes/software_manifest.html
- CUDA Green Context API：https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html
- MATLAB Runtime：https://ssd.mathworks.com/supportfiles/downloads/R2023a/Release/1/deployment_files/installer/complete/glnxa64/MATLAB_Runtime_R2023a_Update_1_glnxa64.zip （只送 HEAD）
- aerial_mcore wheel（LFS）：https://media.githubusercontent.com/media/NVIDIA/aerial-cuda-accelerated-ran/25.3.2/5GModel/aerial_mcore/aerial_pkg/dist/aerial_mcore-0.20241.8888.8888-py3-none-any.whl （只送 HEAD）
- TRACTOR：https://github.com/genesys-neu/TRACTOR （◐ 只看到搜尋摘要）
- 本機原始碼：
  - `src/a_25.3.2/testBenches/README.md`
  - `testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench.cpp`（usage）
  - `testBenches/perf/measure/TDD/traffic.py`
  - `cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe.cpp`
  - `cuPHY/examples/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell.cpp`
  - `5GModel/aerial_mcore/QuickStart.md`、`examples/*.py`、`scripts/setup.sh`
  - `5GModel/nr_matlab/test/testCompGenTV_pdsch.m`、`testCompGenTV_pusch.m`、`cfg_template.yaml`
  - `build_25-3.log`
- 相關舊筆記：`RAN_03_2026_Beaver.md`、`查證_1128_Beaver的Madrid實驗硬體.md`、`實測_1127_Madrid依Beaver建流量.md`、`實測_1127_Domino其餘五段.md`
