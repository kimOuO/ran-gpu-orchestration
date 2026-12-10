# 評估（11-27）：Tally 與 Orion 能否當「不隔離方向」的對照演算法

> 性質：可行性評估，只讀論文、公開程式與本機既有腳本；**沒有上機、沒有啟動容器、沒有用 GPU、沒有安裝任何東西、沒有改任何既有檔案**。
> 要回答的審稿問題：「不隔離守不住，是不是因為 MPS 優先權太弱？換成 Tally／Orion 這種細粒度搶占或送出前把關，會不會就守得住？」
> 標示規則：原文事實附英文原句與節號；我自己的判斷一律標「推論」；沒讀到的寫「本次讀到的範圍內未見」。

---

## 0. 一頁結論

| | Tally（ASPLOS '25） | Orion（EuroSys '24） |
|---|---|---|
| 結論（四選一） | **(b) 要改不少但可行**，而且成功與否沒有把握 | **(c) 不可行**（當「守住實體層」的對照而言） |
| 最關鍵的理由 | 1. 它的搶占只為「經過它的高優先 client」啟動，所以**實體層也必須改走它的攔截層**；實體層的送出方式（`cudaGetFuncBySymbol`＋`cuLaunchKernel`）在它的 client 端沒有對應處理。2. AI 端不能直接用現成 PyTorch 映像：它的評測環境是**自己編的 PyTorch 2.2.0 分支（加 PTX、關掉 cuDNN）** | 1. 原文自己寫明**不能搶占已送出的 kernel**，只能在送出前節流；我們的 AI kernel 最長 1.8–2.7 ms，比 0.5 ms 時槽長。2. 原型是**所有 client 同一個行程的不同執行緒**，只攔 `cudaLaunchKernel`；實體層是獨立的 C++ 行程、走 driver API |
| 原文高優先工作的延遲量級 | 最短 1.37 ms（ResNet50 推論），其餘 3.93 ms～3.6 s；指標是 P99 相對單獨執行的增幅 | 推論請求約數十 ms（例：ResNet101 23 ms）；指標是 p99 相對單獨執行的增幅 |
| 估計工作量 | AI 端 4–6 個工作天；實體層納入再加 2–4 週；合計約 3–5 週，中途可能卡死 | 若硬做：3–5 週以上，且預期結果仍守不住 |
| 是否要動 MPS／驅動 | 不必（推論）；但原作者的評測流程是關掉 MPS、把 GPU 設成 EXCLUSIVE_PROCESS 跑的，在 MPS 常駐下的行為作者沒量過 | 不必（同行程版本）；跨行程版本原文說需要 MPS，但沒有評估數據 |
| 論文裡怎麼交代 | 引它的 Table 1 與 §5.5 說明「kernel 級優先權不夠、要 block 級」；說明它驗證的延遲量級與百分位都不涵蓋我們的 1 ms／99.9% | 引它 §5.1 的兩句「不能搶占」原文，說明這類方法在機制上擋不住已送出的長 kernel |

需要使用者決定的點見第 5 節（都標「建議，待確認」）。

---

## 1. 本次實際讀了什麼

| 來源 | 讀到的範圍 |
|---|---|
| Tally 論文（arXiv 2410.07381 v3，PDF 轉文字） | §3、§4.2 後半（組態搜尋）、§4.3、§5.1、§5.2、§5.5、§5.6、§5.7、§6、§7 後半、Artifact Appendix A.3。§1–§2、§4.1、§5.3–§5.4 本次沒有重讀，沿用既有筆記 `通用_08_2025_Tally.md` |
| Tally 程式 `github.com/tally-project/tally`（11-27 取得，最後提交 2025-03-28） | README 全文、LICENSE 開頭、Dockerfile、CMakeLists.txt 前 120 行、Makefile、`scripts/` 的啟動腳本、`config/roudi_config.toml`、`src/tally/env.cpp` 全文、`include/tally/consts.h` 前 60 行、`include/tally/cache_util.h`、`src/tally/cuda_util.cpp` 部分、`src/tally/scheduler/priority.cpp` 第 1–140 行與第 441–457、789–807、970–990 行；其餘以關鍵字搜尋（`tally_client.cpp`、`server.cpp`、`generated/server.cpp`）。**沒有逐行讀完** |
| Tally 評測庫 `github.com/tally-project/tally-bench`（最後提交 2024-12-06） | README 全文、`docker/Dockerfile.base`、`docker/Dockerfile.bench`、`scripts/run_bench.sh`、`python/bench_utils/bench_utils.py` 第 55–118 行、`mps.py`、`tally.py`／`tally_config.py` 的關鍵字搜尋結果 |
| Tally 的 PyTorch 分支 `github.com/tally-project/pytorch`，標籤 `v2.2.0-tally` | 只看最上面那一筆提交（"Include PTX code in compilation"，2024-02-03）的差異 |
| Orion 論文（作者頁 PDF，轉文字） | §5.1（5.1.1–5.1.3）、§5.2、§5.3、§6.1 開頭、§6.2.1、§6.4；其餘沿用既有筆記 `通用_12_2024_Orion.md` |
| Orion 程式 `github.com/eth-easl/orion`（11-27 取得，main 最後提交 2025-11-26） | README、INSTALL.md、ARCHITECTURE.md、PROFILE.md、DEBUGGING.md 全文、`setup/Dockerfile`、`compile.sh`、`benchmarking/launch_jobs.py` 前 80 行、`benchmarking/config.json`、`src/` 目錄結構與行數、`src/cuda_capture/intercept_temp.cpp` 的函式清單、`src/scheduler/scheduler_eval.cpp` 的關鍵字搜尋結果；分支只看了清單與 `mps_orion` 的檔案變更統計，**沒有讀該分支的程式** |
| 本機 | `results/slotgc_1121/runW.sh`、`w_dynW.py` 全文；`cuPHY/examples/ldpc_slot/ldpc_slot.cpp` 與 `cuPHY/src/cuphy/error_correction/`、`cuPHY/src/cuphy/ldpc/` 用到哪些 CUDA 呼叫（只做文字搜尋）；`nvidia-smi` 查詢 GPU 型號、驅動、compute mode；`systemctl` 查 MPS 服務名稱 |

GitHub 的星數、issue 數等是 11-27 用公開 API 查到的當下數值。

---

## 2. 我們平台的相關事實（本機讀檔所得）

- 兩張 A40，驅動 570.211.01，compute mode 都是 `Default`；每張卡一個 systemd 常駐 MPS（`nvidia-mps@GPU-….service`）。
- `runW.sh`：實體層與 AI 都是 docker 容器，共同參數 `--ipc=host --gpus device=… -v /run/nvidia-mps/<UUID>:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps`。
  - 實體層：映像 `nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb`（映像環境變數 `CUDA_VERSION=12.9.1`），執行 `ldpc_slot`。
  - AI：映像 `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`，`--user 1000`，`CUDA_MPS_CLIENT_PRIORITY=${AIPRIO:-0}`；一個推論容器＋每個訓練作業一個容器。
- 實體層的 kernel 怎麼送：`error_correction/ldpc2_*.cu` 用 `cudaGetFuncBySymbol` 取得函式；`ldpc/ldpc_api.hpp` 用 driver API `cuLaunchKernel` 送出（帶 `kernelNodeParams.extra` 參數）；目錄 `error_correction/ldpc_cubin_wrappers/` 有 `…_sm80／sm86／sm90.cu`（依檔名判斷是各架構預先編好的 kernel；**推論**，沒有打開內容確認）。
- 不隔離方向（`--mode none`）下，AI 端不建立 Green Context；`ldpc_slot.cpp` 本身有 `cuGreenCtxCreate` 等呼叫（隔離方向用）。
- AI 模型：波束 CNN（卷積，走 cuDNN）、2–3 層 LSTM（走 cuDNN RNN）。
- 我們先前量到的 AI kernel 長度（來自 `方法計畫討論/04_論文理解.md` 第 4.2 節）：B11M 訓練最長 kernel 1.8 ms、推論 2.7 ms。

---

## 3. Tally

### 3.1 公開程式

| 項目 | 內容 | 來源 |
|---|---|---|
| 網址 | 本體 https://github.com/tally-project/tally ；評測 https://github.com/tally-project/tally-bench ；PyTorch 分支 https://github.com/tally-project/pytorch （標籤 `v2.2.0-tally`） | README、Dockerfile.base |
| 授權 | 本體 MIT（LICENSE，2024）。tally-bench 的 GitHub 頁沒有標授權檔；論文附錄寫 "Code licenses (if publicly available)?: MIT License." | LICENSE、Artifact Appendix |
| 最後更新 | 本體最後提交 2025-03-28（改 README）；最後一筆程式變更 2024-05-27（"fix error"）。tally-bench 2024-12-06。PyTorch 分支 2024-02 | git log |
| 維護狀況 | 本體 296 筆提交；2025-06 與 2026-06 各有一則外人開的 issue，都沒有回覆 | GitHub API |
| CUDA／PyTorch | 映像基底 `nvidia/cuda:12.2.x-…-ubuntu20.04`；論文 §5.1："The server runs on Ubuntu 20.04, and is configured with CUDA 12.2, PyTorch 2.2.0, ONNX Runtime GPU 1.17.0, and Hidet 0.3.0." 攔截的函式庫版本寫死在 `consts.h`：`libcudart.so.12`、`libcublas.so.12`、`libcudnn.so.8` 等 | Dockerfile、論文、consts.h |
| GPU 型號 | 論文與 README 只列 A100 40 GB。程式裡的候選架構清單是 `{"90", "86", "80"}`（`cuda_util.cpp` 第 16 行），86 就是 A40 這一代；但 `Dockerfile.base` 寫死 `CUDA_ARCH_LIST="80"`、`TORCH_CUDA_ARCH_LIST="8.0"`、NCCL 也只編 `compute_80`，要改成 86 重編 | 程式 |
| 驅動版本 | 本次讀到的範圍內未見任何驅動版本要求 | — |
| 是否需要 root | 評測流程要在主機下 `sudo nvidia-smi -i 0 -c DEFAULT`／`-c EXCLUSIVE_PROCESS`（README："These settings require sudo permissions."）。Tally 本體（`iox-roudi`、`tally_server`、`LD_PRELOAD`）本次讀到的範圍內未見需要主機 root；容器內是以容器的 root 執行 | README、scripts |
| 是否要改應用程式 | 論文主張不用改。但評測環境**不是**拿官方 PyTorch 直接跑：`Dockerfile.base` 從原始碼編 `tally-project/pytorch` 的 `v2.2.0-tally`，而且設 `USE_CUDNN=0`；另外也用自己分支的 triton 與 hidet。那一筆 PyTorch 提交的內容是在編譯參數多加一行 `-gencode arch=compute_X,code=compute_X`（把 PTX 一起編進去），並把執行期編譯強制成 PTX（`compile_to_sass = false`） | Dockerfile.base、PyTorch 分支提交 |
| 和 MPS 的關係 | 它自己取代 MPS 的角色：所有 client 的 kernel 都由 `tally_server` 這一個行程送進 GPU。評測腳本在跑 Tally 那一組時先把 MPS 關掉（`tear_down_env()` 裡呼叫 `shut_down_mps()`），並要求 GPU 是 `Exclusive_Process`（`init_env()`：`elif use_tally or use_tgs: required_mode = "Exclusive_Process"`，不符就丟例外）。Tally 本體的程式裡，以關鍵字搜尋沒看到檢查 compute mode 或 MPS 的地方 | bench_utils.py、搜尋結果 |

**推論**：`tally_server` 只是一個一般的 CUDA 行程，所以它可以當成我們常駐 MPS 的一個 client 來跑，也可以不設 `CUDA_MPS_PIPE_DIRECTORY` 直接上 GPU，兩種都不需要改 MPS 或驅動設定。但作者沒有在「MPS 常駐、別的行程也同時在同一張卡」的情況下量過，行為未知。

### 3.2 機制要攔什麼；兩邊各要做什麼

原文（§4.3）：
- "On the application-side, Tally utilizes the LD_PRELOAD mechanism in Linux to intercept device API calls, redirecting them to a surrogate function that mirrors the API's original signature. These intercepted API calls are sent to the server, which handles the actual device execution."
- "By intercepting this process, the server gains access to the device code, including kernel binaries and PTX code, which we use at the server-side to apply kernel transformations and recompile to executable GPU kernels."
- §5.1："Some kernels in the workloads are sourced from proprietary libraries such as cuBLAS [43], which restrict device code interception. To enable block-level transformations, Tally automatically replaces these kernels at runtime with CUTLASS [32] alternatives that offer similar performance."

程式面看到的做法：
- client 端是一個 `libtally_client.so`，以 `LD_PRELOAD` 掛上；攔 `__cudaRegisterFatBinary`、`cudaLaunchKernel`、`cuLaunchKernel`、`cuModuleLoadData`、記憶體與串流相關呼叫，以及 cuBLAS／cuDNN 的函式。
- client 與 server 之間用 iceoryx 共享記憶體通訊，需要另外常駐一個 `iox-roudi` 行程（`scripts/start_iox.sh`）；評測容器用 `--shm-size=64g`。
- server 端拿到 kernel 的二進位後，用 `cuobjdump -xptx` 把 PTX 抽出來、改寫、再用 `nvcc` 編回去（`cuda_util.cpp`）。所以 server 所在環境要有 `cuobjdump` 與 `nvcc`（devel 映像才有，我們的 AI 映像是 runtime 版）。
- 抽不到 PTX 時，`server.cpp` 第 612 行 `bool has_transform = transform_ptx_str != "";`。**推論**：沒有 PTX 的 kernel 只能原樣送出，不能切片也不能搶占。

**對我們兩邊的意義**

| 哪一方 | 要做的事 | 依據 |
|---|---|---|
| AI（PyTorch 容器） | 不能沿用 `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`。官方 PyTorch 的 kernel 沒有帶 PTX（**推論**：這正是作者要另外編一個 PyTorch 分支的原因），cuDNN 是封閉函式庫也沒有 PTX。要照 `Dockerfile.base` 用原始碼編 PyTorch 2.2.0 分支（改 `TORCH_CUDA_ARCH_LIST="8.6"`、`USE_CUDNN=0`），Tally 本體也以 86 重編。我們的卷積與 LSTM 就不再走 cuDNN，速度會和現在不同，原本的對照基準要重量 | Dockerfile.base、PyTorch 分支提交 |
| 實體層（`ldpc_slot`） | **必須也掛 `LD_PRELOAD` 走 Tally**。排程器只在「它自己的高優先 client 有 kernel 進來」時才去搶占盡力而為的 kernel（Figure 4 的流程；`priority.cpp` 依 client 優先序處理）。若實體層留在 Tally 外面，Tally 根本不知道實體層何時要用 GPU，不會為它讓路（**推論**，由機制直接得出） | 論文 §4.2、priority.cpp |
| 實體層的相容性 | 實體層用 `cudaGetFuncBySymbol` 取函式、用 `cuLaunchKernel` 送出。Tally 的 `tally_client.cpp` 裡沒有 `cudaGetFuncBySymbol` 的攔截函式（搜尋為 0 筆）；它的 `cuLaunchKernel` 是用 `_jit_kernel_addr_to_args[f]` 查參數大小，這張表是給執行期載入的模組用的；而且 `extra` 參數不是空的就直接丟例外（"extra is not yet supported for cuLaunchKernel."）。**推論**：實體層照現在的寫法掛上去很可能跑不起來，要補 Tally 的攔截層或改實體層的送出方式 | tally_client.cpp 第 714–731 行 |
| 實體層的版本 | 實體層映像是 CUDA 12.9，Tally 的包裝函式是照 CUDA 12.2 的標頭產生的。**推論**：12.9 新增或改名的入口點可能沒有對應的替身函式 | 映像環境變數、Dockerfile |
| Green Context | Tally 的 client 與 server 程式裡搜尋不到任何 `cuGreenCtx…`。不隔離方向本來就不用 Green Context，所以不衝突；但 `ldpc_slot` 啟動時若仍呼叫這些函式，行為未知 | 搜尋結果 |
| 三層優先權 | 論文 §4："The objective of the Tally server is to facilitate priority-enforced concurrent execution of one high-priority task alongside multiple best-effort tasks."（一個高優先＋多個盡力而為）。我們是實體層＞推論＞訓練三層。程式裡 client 有數值優先權（環境變數 `PRIORITY`，預設 1），排程器依優先序走訪；但註解寫 "For non-highest-priority client, we only launch at most 1 kernel at any time"。**推論**：推論會被當成「非最高優先」，一次只送一顆 kernel 而且會被改寫，推論自己的延遲會變差多少未知 | 論文、client.h、priority.cpp |

### 3.3 粒度、反應時間、對高優先延遲的影響

原文數字（都是 A100 上量的）：

- 粒度階梯（§3，Table 1）："both iteration-level and kernel-level scheduling can only achieve turnaround latencies of 3 s and 10 ms, respectively. … In contrast, block-level and thread-level scheduling achieve microsecond-scale turnaround latencies of 304 µs and 38 µs, respectively, resulting in only mere 1 − 7% overhead on the latency."（對象：BERT 推論 3.93 ms＋Whisper 訓練）
- 預設門檻（§4.2）："Empirically, we find that a default value of 0.0316 ms can effectively render robust performance isolation while producing competitive system throughput"。§5.6 掃的範圍："six distinct threshold values, ranging from 0.01 ms to 10 ms"。
- 這個門檻是**估計值**不是保證（§4.2）："we employ a heuristic approach that approximates the turnaround latency by dividing the total execution time of the kernel by the number of blocks allocated to each worker"。
- 端到端（§5.2）："Tally consistently maintains tail latencies nearly identical to the ideal latencies of the high-priority workloads, with an average percentage increase of mere 7.2%."；"effectively limiting the performance degradation of inference tasks to under 10% across 70% of the workload combinations (worst-case 23% on ResNet50)."
- 對照組（§5.2）："Time-Slicing, MPS, MPS-Priority, and TGS exhibit significantly higher overhead compared to the ideal latency, with an average increase of 252.3%, 345.0%, 195.5%, and 188.9%, respectively."
- 只做 kernel 級優先權、不改寫 kernel 時（§5.5）："For ResNet50 and GPT2, this approach yields latencies close to ideal performance, with 8.0% and 9.8% slowdown respectively. However, for workloads such as Whisper and BERT, the latency slowdown can still reach up to 10×."；加上改寫後："an average of 4.0% slowdown (6.2% in the worst case)"。
- 代價（§5.7）："Our analysis reveals an average overhead of 25%. Notably, this overhead is exclusive to best-effort kernels."；"virtualization incurs an average overhead of only 1%"。
- 高優先工作的延遲量級（Table 2）：ResNet50／Hidet 1.37 ms、BERT 3.93 ms、YOLOv6m 17.5 ms，其餘是秒級。

程式裡另外看到的預設值（`env.cpp`）：`PRIORITY_MAX_ALLOWED_PREEMPTION_LATENCY_MS` 預設 0.1（評測設成 0.0316）；`PRIORITY_MIN_WAIT_TIME_MS` 預設 0.1——高優先 client 閒置未滿這段時間，不送盡力而為的 kernel（`priority.cpp` 第 792–799 行）；`PRIORITY_MIN_WORKER_BLOCKS` 預設 24。

**和我們 0.5 ms 時槽、1 ms 期限比，夠不夠？（以下皆為推論）**

1. 單看「讓出 GPU 的時間」：31.6 µs 的門檻遠小於 1 ms，量級上是夠的。這是 Tally 比 MPS 優先權、Orion 都更有機會守住的原因。
2. 但原文沒有任何一項證據落在我們的條件上：
   - 最短的高優先工作是 1.37 ms，而且那一個剛好是最差的（+23%）。我們的實體層一個時槽的工作比它更短，固定成本（搶占旗標、等 block 收尾、IPC）佔的比例只會更大。
   - 指標是 P99 相對單獨執行的增幅，沒有報 P99.9，也沒有絕對期限。我們要的是 99.9% 在 1 ms 內。
   - 高優先負載是突發型的請求（MAF2 trace、50% load），不是每 0.5 ms 一次的週期性負載。週期這麼短時，`PRIORITY_MIN_WAIT_TIME_MS`（預設 0.1 ms）加上每次搶占的開銷，AI 能撿到的空檔可能很少，訓練吞吐會掉多少未知。
3. 「高優先不受影響」這句話的範圍：§5.7 的 "The performance of high-priority jobs remain unaffected." 講的是 kernel 改寫的開銷不落在高優先工作上。高優先工作仍然要經過攔截與轉送（平均 1% 是吞吐上的平均，不是次毫秒尾端延遲）。實體層每個時槽的每個 CUDA 呼叫都多一次跨行程往返，對 1 ms 期限的尾端影響未知。
4. 31.6 µs 是估計式算出來的；沒有 PTX 的 kernel（封閉函式庫、沒被 CUTLASS 取代的部分）不受這個門檻約束。

### 3.4 在我們平台上要做的工作

| 步驟 | 內容 | 估計 |
|---|---|---|
| T1 | 建映像：以 A40（86）重編 Tally 本體、NCCL、folly；從原始碼編 PyTorch 2.2.0 分支（`USE_CUDNN=0`）。全部在容器內做，不裝東西到主機 | 1.5–2 天（含編譯等待與排錯） |
| T2 | 單一 AI 行程經 Tally 跑通：`iox-roudi`＋`tally_server`＋`LD_PRELOAD`，確認波束 CNN、LSTM 的訓練與推論結果正確（作者的 issue 清單裡有 "Training result is wrong on certain models" 這一類已關閉的問題） | 1–2 天 |
| T3 | 把 `w_dynW.py` 的推論＋多個訓練容器都接上 Tally；量 AI 自己的基準（沒有 cuDNN 之後的步時間、推論延遲） | 1–2 天 |
| T4 | **實體層接上 Tally**：解決 `cudaGetFuncBySymbol`／`cuLaunchKernel(extra)`／CUDA 12.9 對 12.2 的落差；先用它的 NAIVE 排程（不搶占）單獨跑實體層，量攔截層本身讓時槽延遲多多少 | 1–3 週，**可能做不出來** |
| T5 | 三方同跑、調門檻（0.01–0.1 ms）、照既有流程量五輪 | 3–5 天 |
| 合計 | | 約 3–5 週；T4 是停損點 |

主要風險：

- **實體層接不上**（T4）：這是整件事的關鍵，也是最沒把握的一步。接不上的話，T1–T3 的成果只能回答「Tally 能不能保護推論」，回答不了審稿人的問題。
- **A40**：作者只驗證 A100（程式提交紀錄另有 H100）；A40 本次讀到的範圍內未見任何實測紀錄。
- **VM**：本次讀到的範圍內未見與虛擬化有關的限制或說明。
- **容器與權限**：我們的 AI 容器用 `--user 1000`，Tally 的腳本以 `$HOME/.cache/tally` 存快取、iceoryx 用共享記憶體；不同使用者、不同容器之間的權限要自己處理。我們已有 `--ipc=host`，共享記憶體這一點有基礎。
- **MPS 常駐**：不必動 MPS。但 Tally 在 MPS 之下、與其他行程同卡的行為作者沒量過。作者的評測要把 GPU 切成 EXCLUSIVE_PROCESS——這屬於 GPU 設定變更，**若要照做需使用者決定**；我的判斷是 Tally 本體不檢查這個設定，可以不切（推論，未驗證）。
- **AI 基準變了**：換成沒有 cuDNN 的自編 PyTorch 2.2.0 後，AI 的速度與 kernel 組成都和現有量測不同，等於要多量一組「同一個 PyTorch、不掛 Tally」的對照才公平。
- **程式久未維護**：最後一筆程式變更是 2024-05，對 CUDA 12.8／12.9 與驅動 570 沒有任何驗證紀錄。

### 3.5 結論：(b) 要改不少但可行（沒有把握）

- AI 端可行，約一週。
- 要回答審稿人的問題，實體層一定得納入，這一步要改 Tally 的攔截層或改實體層的送出方式，再加 2–4 週，而且可能做不出來。
- 就算做出來，原文的證據也不足以預期一定守得住 99.9%：它驗證的最短高優先工作是 1.37 ms、看的是 P99。

**若不做，論文可以怎麼交代（建議寫法的要點）**

1. 承認方向：Tally 代表「把 AI 的 kernel 切小、可在 block 邊界讓出」這條路，機制上比 MPS 優先權強。可引 §5.2 的數字：MPS-Priority 讓高優先 P99 平均增加 195.5%，Tally 7.2%。這同時佐證「MPS 優先權不夠」不是我們量錯。
2. 說明為什麼不能直接拿來比：(i) 它要求高優先工作也走它的攔截與轉送層，且盡力而為的工作要有 PTX——實務上是重編框架、不用封閉的 cuDNN；(ii) 它的評估對象是 1.37 ms 以上的推論、看 P99 相對增幅（"worst-case 23% on ResNet50"），沒有涵蓋 1 ms 絕對期限與 99.9%；(iii) 改寫後的 kernel 平均慢 25%。
3. 定位：我們的隔離方向（Green Context）不需要改寫任何一方的 kernel、不需要攔截層，實體層不必等任何人；Tally 屬於互補的另一條路，留作後續工作。
4. 用語要保守：寫「未在本平台驗證」而不是「Tally 守不住」。我們沒有數據支持後者。

---

## 4. Orion

### 4.1 公開程式

| 項目 | 內容 | 來源 |
|---|---|---|
| 網址 | https://github.com/eth-easl/orion | README |
| 授權 | MIT | LICENSE、GitHub API |
| 最後更新 | main 最後提交 2025-11-26（"H100 updates"、"Configs"）；之前一筆是 2025-01。論文評測用的版本在分支 `cuda1011_version`（README："If you are looking for the artifact for the EuroSys'24 paper, please go to the 'cuda1011_version' branch"） | git log、README |
| CUDA／PyTorch | main：README "The current version of Orion has been tested on NVIDIA H100 and RTX-3090, with CUDA 12.6."；`setup/Dockerfile` 基底 `nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04`，`pip install torch torchvision`（沒有指定版本）；README 範例的 `LD_PRELOAD` 路徑是 `libcudnn.so.9`、`libcublas.so.12`。論文版：V100／CUDA 10.2、A100／CUDA 11.3、PyTorch 1.12 | README、Dockerfile、論文 §6.1 |
| GPU 型號 | H100、RTX-3090（main）；V100、A100（論文）。A40 本次讀到的範圍內未見。RTX-3090 與 A40 同一代架構（86） | README |
| 驅動版本 | 本次讀到的範圍內未見 | — |
| 是否需要 root | 本體（兩個 `.so`＋Python 啟動腳本）本次讀到的範圍內未見需要主機 root。事前剖析要用 Nsight Compute／Nsight Systems，在我們的 VM 與常駐 MPS 下能不能取到硬體計數器，本次讀到的範圍內未見說明 | INSTALL.md、PROFILE.md |
| 是否要改應用程式 | 論文 §5："Orion is transparent to end users and requires no API changes."。但實際用法是把每個工作寫成一個函式，由 `benchmarking/launch_jobs.py` 在**同一個 Python 行程**裡各開一條執行緒（`threading.Thread(target=func, …)`），並在設定檔裡指定每個工作的剖析檔與 `num_kernels`（每一輪的 kernel 數） | launch_jobs.py、config.json |
| 和 MPS 的關係 | 原型不用 MPS，靠同一行程內的多條 CUDA stream。§5.3："In our current prototype and evaluation, client applications and the Orion scheduler run as different threads of the same process, enabling in-process memory sharing and fast communication. Orion can also be used for applications executing as different processes. In this case, Orion executes as a separate process and clients submit kernels to queues in shared memory regions. This requires the GPU to support concurrent access from multiple processes, such as NVIDIA's MPS feature [25]."。庫裡有一個 `mps_orion` 分支（最後提交 2023-05），本次只看了檔案變更統計，沒有讀程式，是否可用未知 | 論文 §5.3、git branch |

### 4.2 機制要攔什麼；兩邊各要做什麼

原文（§5.3）："Orion intercepts CUDA kernel launches by overriding them with wrapper functions, which submit the necessary information (kernel identifier and arguments) to the per-client software queues. Orion currently implements wrappers for memory management operations (cudaMalloc, cudaMemcpy, cudaMemset, cudaFree, etc) and kernel launch operations (cudaLaunchKernel) from the CUDA runtime API, as well as CUDNN and CUBLAS functions for convolution, batch normalization, and matrix-matrix multiplication. These wrappers are sufficient to support all the DNN workloads in our evaluation, though more can be added."

- 不改寫 kernel、不需要 PTX 或原始碼；只在 CPU 端決定「這顆盡力而為的 kernel 現在送不送」。
- 需要**事前離線剖析**（§5.2）："Before execution, Orion profiles each DNN workload offline and generates a file containing profile information for each kernel in the model."
- 高優先那一方也要經過它（§5.1.1）："If a kernel from the high-priority job is present (line 7), Orion submits it directly to the GPU hardware on a dedicated GPU stream"——高優先的 kernel 也是先進軟體佇列，再由排程器執行緒送出。

| 哪一方 | 要做的事 | 依據 |
|---|---|---|
| AI（PyTorch） | (1) 把現在「一個推論容器＋多個訓練容器」改成**一個行程裡的多條執行緒**；(2) 每個模型、每種批次大小在 A40 上用 Nsight 剖析，產生 kernel 檔；(3) 攔截層對 cuDNN 的包裝要對得上我們用的 cuDNN 版本（main 對的是 cuDNN 9，我們的映像是 cuDNN 8）；LSTM 的包裝函式有（`cudnn_rnn_func`），但是否涵蓋我們用到的入口點未確認 | launch_jobs.py、intercept_*.cpp |
| 實體層 | 兩個都對不上：(1) 實體層是獨立的 C++ 行程，Orion 的原型要求同一行程；(2) Orion 只攔 runtime API 的 `cudaLaunchKernel`，實體層用 driver API 的 `cuLaunchKernel`，不會被攔到。要納入就得把 LDPC 解碼包成函式庫載進那個 Python 行程當一條執行緒，並補 `cuLaunchKernel` 的包裝與剖析檔；或者自己完成跨行程版本 | intercept_temp.cpp 函式清單、本機搜尋 |
| 一個行程的副作用 | 原文自己提到多執行緒的代價（§6.2.1，講的是 Streams 基線，但 Orion 原型同樣是多執行緒）："Clients in the Streams baseline run as different threads, hence they contend for the Python global interpreter lock [10]."。**推論**：把 0.5 ms 一拍的實體層和 Python 訓練迴圈放在同一個行程，實體層的 CPU 端時間抖動會變大，這對 1 ms 期限是新的風險來源 | 論文 §6.2.1 |
| 排程器 | `scheduler_eval.cpp` 以每個 client「這一輪的第幾顆 kernel」去查剖析表。**推論**：每一輪送出的 kernel 序列必須固定；實體層每個時槽的碼塊數會變，序列是否固定需確認 | scheduler_eval.cpp（關鍵字搜尋，未逐行讀） |

### 4.3 粒度、反應時間、對高優先延遲的影響

原文：

- **不能搶占**（§5.1）："Orion's policy is developed and evaluated with closed-source GPUs in mind, which do not allow users to control the physical placement of the kernels in the SMs, or preempt kernels after submission."
- §5.1.1："Throttling long-running sequences of best-effort kernels is necessary since as soon as they start executing on the GPU, they cannot be preempted even if high-priority kernels get submitted."
- §5.1.2（stream 優先權也不搶占）："However, there is no guarantee that thread blocks from a high-priority stream will preempt the execution of a kernel running on a stream with a lower priority [7]. The lack of preemption is why we throttle best-effort kernels with the DUR_THRESHOLD check."
- 節流門檻（§5.1.1）："DUR_THRESHOLD is a tunable percentage of the high-priority job request latency. … empirically set the default percentage to 2.5%."
- 門檻放寬的後果（§6.4）："We find that Orion has stable performance for DUR_THRESHOLD values below 3%. … when collocating ResNet101 inference with best-effort training, inference latency is 23ms, 26ms, and 30ms for DUR_THRESHOLD values of 10%, 15%, and 20%, respectively"
- 效果（§6.2.1）："Orion keeps p99 latency of the high-priority inference job within 14% of the ideal latency"
- 開銷（§5.3）："The overhead of using Orion's wrappers is less than 1%"

粒度是「一顆 kernel」；沒有「反應時間」這個量，因為它不打斷任何東西——高優先最長要等「已經送出的那些盡力而為 kernel 跑完」。

**和我們 0.5 ms 時槽、1 ms 期限比（推論）**

1. 原文的高優先工作是推論請求，量級是數十 ms（上面的例子 23 ms）。門檻 2.5% 換算是幾百 µs 的在途盡力而為工作量——這對數十 ms 的請求只多幾個百分點，對 1 ms 期限卻是期限的一大半。
2. 套到我們：若把門檻設成實體層一個時槽工作時間的 2.5%，只有十幾 µs，幾乎任何 AI kernel 都超過。依 Listing 1 的邏輯，門檻擋的是「在途的還沒跑完就再送下一顆」，擋不住「GPU 上沒有在途工作時送出的那一顆長 kernel」。我們的 AI kernel 最長 1.8 ms（訓練）、2.7 ms（推論），一顆就跨過好幾個時槽。
3. 實體層每 0.5 ms 來一次，「高優先沒在跑」的空檔一直出現，盡力而為的 kernel 就會在空檔被送出去；下一個時槽到的時候它還在跑，而它不能被打斷。這和我們現在 MPS 低優先權的情況在機制上是同一類（優先權只管「還沒開始的」，不管「已經在跑的」）。
4. 因此即使花力氣移植，預期也守不住 99.9%。這不是實作問題，是機制本身的邊界，原文自己已經寫明。

### 4.4 若硬要做的工作量與風險

| 步驟 | 內容 | 估計 |
|---|---|---|
| O1 | 建容器（CUDA 12.6 devel＋新版 PyTorch），在 A40 上跑通它自帶的範例 | 2–3 天 |
| O2 | 我們的模型在 A40 上做 Nsight 剖析、產生 kernel 檔；補 cuDNN／LSTM 缺的包裝 | 4–6 天 |
| O3 | 把推論＋多個訓練改寫成同一行程的多執行緒版本 | 2–3 天 |
| O4 | 實體層納入（包成函式庫進同一行程，或自己做跨行程版） | 2–3 週以上，沒有把握 |
| 合計 | | 3–5 週以上 |

風險：Nsight Compute 在 VM 與常駐 MPS 下能否使用未知（若需要停掉 MPS 才能剖析，就碰到硬限制，**需使用者決定**）；單行程多執行緒改變了我們「一個工作一個容器」的部署前提；剖析檔綁定 GPU 型號與模型，換批次大小要重做。

### 4.5 結論：(c) 不可行

卡在兩點：

1. **機制**：它不搶占，只在送出前節流；我們要保護的工作週期（0.5 ms）比 AI 的單顆 kernel（最長 1.8–2.7 ms）還短，節流擋不住。
2. **工程**：原型是單行程多執行緒＋只攔 runtime API，實體層（獨立 C++ 行程、driver API）納不進來；跨行程版本原文只有一段描述，沒有評估數據。

花 3–5 週得到一個預期「守不住」的對照，價值低。

**論文可以怎麼交代（建議寫法的要點）**

1. 把 Orion 歸在「送出前把關」這一類，直接引它自己的話說明邊界：§5.1.1 的 "as soon as they start executing on the GPU, they cannot be preempted even if high-priority kernels get submitted"，以及 §5.1.2 的 "there is no guarantee that thread blocks from a high-priority stream will preempt the execution of a kernel running on a stream with a lower priority"。
2. 說明量級差距：它的節流門檻是高優先請求延遲的 2.5%，驗證對象是數十 ms 的推論請求（"within 14% of the ideal latency"）；我們的期限是 1 ms，而 AI 單顆 kernel 可達毫秒級（引我們自己的 kernel 長度量測）。
3. 連回我們的量測：不隔離方向五輪 0.3–0.5% 超時，與這個機制邊界一致——優先權與把關都只能管還沒送出的工作。
4. 用語：寫「依其設計不處理已送出的 kernel，故不適用於次毫秒期限」而不是「我們測過 Orion 守不住」。

---

## 5. 需要使用者決定的點（都是建議，待確認）

1. **Tally 要不要上機**（建議，待確認）：建議**先不做完整對照**，論文以第 3.5 節的方式交代。若使用者希望有實測支撐，建議只做一個有停損點的小試驗：T1＋T4 的前半（只把實體層單獨掛上 Tally 的 NAIVE 排程，看跑不跑得起來、時槽延遲多多少），約 3–5 個工作天、需要佔用一張 A40。跑不起來就停，並把「實體層無法納入」寫成具體理由；跑得起來再決定要不要投入後面 2–4 週。
2. **Orion 不做**（建議，待確認）：以第 4.5 節的方式交代即可。
3. **GPU compute mode**（需使用者決定）：Tally 作者的評測流程要 `sudo nvidia-smi -c EXCLUSIVE_PROCESS`。我的判斷是可以不切、照現有 Default＋常駐 MPS 跑，但未驗證。若試驗時發現非切不可，那是 GPU 設定變更，要由使用者決定，我不會自行處理。
4. **AI 基準是否接受換 PyTorch**（建議，待確認）：做 Tally 就得換成自編、沒有 cuDNN 的 PyTorch 2.2.0，AI 的速度與現有量測不可直接比，要多量一組同版本、不掛 Tally 的基準。這會讓 Tally 那一欄和其他對照不在同一個軟體基礎上，論文要加註。
5. **論文用語**（建議，待確認）：兩者都寫成「依原文機制與其驗證範圍推論」，不寫成我們的實測結論。若審稿人堅持要實測，再回到第 1 點。

---

## 6. 還不知道的事（誠實列出）

- Tally 在 A40、驅動 570、CUDA 12.8／12.9 上能不能編過、跑過：沒試。
- Tally 的 `tally_server` 當成常駐 MPS 的一個 client 時是否正常：沒試，作者也沒量。
- 實體層 `ldpc_cubin_wrappers/` 的 kernel 載入方式細節：只看了檔名與搜尋結果，沒有逐檔讀。
- Tally 攔截層對次毫秒工作的尾端延遲影響：原文沒有這個量級的數字。
- Orion `mps_orion` 分支的完成度：沒讀程式。
- Orion 的 Nsight 剖析在我們的 VM＋MPS 環境能否執行：未知。
- 兩篇論文裡以圖呈現的逐組合數值（Tally Figure 5、Orion Figure 6／7）：文字版讀不到。
