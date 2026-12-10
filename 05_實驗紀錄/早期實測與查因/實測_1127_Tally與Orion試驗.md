# 實測（11-27）：Tally 與 Orion 上機試驗

> 接續 `評估_1127_Tally與Orion可行性.md`。這份是**實際動手**的紀錄。
> 標示：✓＝本次實際量到／看到的；◐＝由程式或現象推論，沒有直接量。
> 工作目錄：`/home/mitlab/stress_test/kubeflow/standalone/external_1127/tally/`（下稱 `$T`）、`…/external_1127/orion/`。
> 沒有動 GPU 驅動、MPS 設定、compute mode、Kubernetes；沒有用 sudo；沒有改 `slotgc_1121/`、實體層原始碼與既有映像。
> GPU 只用第二張卡（UUID `GPU-e9fe16dd-…`），且在 `LIBSMCTRL_GPU_DONE` 出現後才用。

> 第二張卡使用時段：14:09:47–15:29:30；結束後已建立 `external_1127/TALLY_GPU_DONE`（15:29:34），之後沒有再用。

## 一頁結論

| 步驟 | 結果 |
|---|---|
| A1 取得與建置 | ✓ 過。有預建映像，Tally 以架構 86 重編，原始碼不必改 |
| A2 最小驗證（A40＋Default compute mode＋常駐 MPS） | ✓ 過。`tally_server` 當成 MPS 的一個 client（`M+C`）就能跑，**不需要 EXCLUSIVE_PROCESS、不需要關 MPS** |
| A3 實體層掛上 Tally | ✓ 過，但**不是小改**：實體層函式庫要重新連結一份副本，Tally 要改六處（其中兩處在伺服端）。解碼輸出與不掛 Tally 逐位元相同 |
| A4 量測 | ✓ 做了。見下表 |
| A5 AI 端 | ✓ 不必自己編 PyTorch（預建映像有）。但只有全連接網路（MLP）跑通；卷積網路（CNN）首次轉譯 15 分鐘沒跑完，放棄 |
| B Orion | 不能（讀程式確認，沒有上 GPU） |

**核心數字（✓，同一份實體層時槽排程、同一個訓練負載 MLP batch 256，訓練單獨跑 27.5 步/秒）：**

| 組態 | 實體層 >1 ms 比例 | 實體層延遲 p99.9／最大（µs） | 訓練同跑時速度 |
|---|---|---|---|
| 實體層單獨，直接 MPS | 0%（0/11646） | 373／441 | — |
| 實體層單獨，經 Tally | 0%（0/11646） | 388／445 | — |
| **MPS 低優先權**（訓練 `CUDA_MPS_CLIENT_PRIORITY=1`） | **3.54%**（412/11646）、**3.83%**（901/23534） | 1906／2478、1913／2480 | 27.2 步/秒（約 99%） |
| MPS 同優先權（參考） | 76.4% | 10246／13419 | 27.3 步/秒 |
| **Tally 細粒度搶占**（實體層優先 2、訓練優先 1） | **0%**（0/11646）、**0.008%**（2/23534）、**0.004%**（1/23534） | 447／593、452／2445、449／1238 | **約 6.4 步/秒（約 23%）** |
| Tally，但訓練的矩陣乘法留給 cuBLAS（不可切） | 3.81% | 7222／35278 | 26.8 步/秒 |
| Tally，關閉 kernel 改寫（只做 kernel 邊界的優先權） | 24.9% | 2660／28183 | 25.2 步/秒 |

白話：
- Tally 的細粒度搶占**確實把實體層守住了**：超時比例從 MPS 低優先權的 3.5–3.8% 降到 0–0.008%，達到 99.9% 的要求（三輪合計 3/58,714 ＝ 0.005%）。
- 代價是訓練：同跑時訓練只剩單獨跑的大約四分之一；MPS 低優先權下訓練幾乎不受影響。兩者不是同一個取捨點。
- 這個效果**完全靠「訓練的 kernel 被改寫成可中斷」**。只要訓練有一類 kernel 沒被改寫（上表第六列：cuBLAS 矩陣乘法），結果就退回和 MPS 低優先權一樣；只做 kernel 邊界的優先權（第七列）比 MPS 低優先權還差。
- Tally 那三筆超時是孤立的單一時槽（2.4 ms、後一個時槽被連帶拖晚；另一輪 1.2 ms），原因沒有查（◐ 可能是伺服端排程執行緒被主機排程打斷，或某個沒被切到的 kernel）。
- 注意：這裡 MPS 低優先權的 3.5–3.8% 比先前紀錄的 0.3–0.5% 高，因為這次的訓練負載（大批次全連接網路，單一 kernel 較長）和先前不同，也換了 PyTorch 版本（2.2.0、無 cuDNN）。**兩邊數字不能直接混用**；本檔內的比較是同負載、同映像的。

**能不能當「不隔離」方向的對照：能，但還差幾件事（建議，待確認）**
1. 實體層要用重新連結的 `libcuphy.so` 副本（CUDA runtime 由靜態改動態，並相依 Tally client）。實體層原始碼沒改，但執行檔載入的函式庫不是原廠那份。是否可接受要使用者決定。
2. Tally 的六處修改有兩處在伺服端（P4 補 texture 轉送、P6 排程器放行沒有改寫版本的 kernel）。論文裡要說明「Tally 原版掛不上實體層，本文做了哪些補丁」。
3. AI 端只有 MLP 跑通，而且要開 `REPLACE_CUBLAS`（Tally 用自己的 CUTLASS 矩陣乘法取代 cuBLAS）。既有實驗的 AI 負載（推論＋訓練，PyTorch 2.1＋cuDNN）要搬到 Tally 的 PyTorch 2.2.0（無 cuDNN）才能比；CNN 類模型首次轉譯很久，還沒確認能跑完。
4. 只量了「實體層＋一個訓練」，沒有加推論；各 60–120 秒、每組 1–3 輪，不是正式數據。
5. Tally 伺服端常駐吃 2–3.6 顆 CPU（每個 client 一條忙等執行緒），每個 client 自己也忙等一顆。主機要安靜的量測會受影響。


---

## A-1 取得程式與建置（不需 GPU）

### 做了什麼

| 項目 | 結果 |
|---|---|
| ✓ 取得 Tally 本體 | `git clone --recursive https://github.com/tally-project/tally` → `$T/src`（提交 `86feb12`，2025-03-28） |
| ✓ 取得評測庫 | `git clone https://github.com/tally-project/tally-bench` → `$T/bench`（它的 `tally` 子模組指向提交 `de153ca`，和本體主線不同版） |
| ✓ 找到預建映像 | Docker Hub `wzhao18/tally:base`（壓縮 16.5 GB、解開 51.2 GB，2024-10-22）。內含：作者自編的 PyTorch `2.2.0a0+git0fee841`（CUDA 12.2、無 cuDNN、帶 PTX）、torchvision 0.17.2、folly、boost、Tally 原始碼與已編好的執行檔（架構 80）。另有 `wzhao18/tally:bench`（87.8 GB，含評測模型與資料），沒有拉 |
| ✓ **不必自己編 PyTorch** | 預建映像裡的 PyTorch 是以 `TORCH_CUDA_ARCH_LIST="8.0"` 編的；架構 80 的機器碼與 PTX 在 A40（架構 86）可直接用（是否真的能跑見 A-2） |
| ✓ 以架構 86 重編 Tally 本體 | 把映像裡的 Tally 原始碼（就是評測庫用的那一版，比 GitHub 主線多一個 TGS 排程器、且 CMake 支援用環境變數指定架構）複製到 `$T/tally_img`，在容器內 `CUDA_ARCH_LIST=86 cmake .. && make -j4`（`nice -n 19`、`--cpuset-cpus 28-31`、`--user 1000`）。產出 `tally_server`、`libtally_client.so`、`libtally_client_local.so`、`libtally_cutlass.so`、`iox-roudi` 與數個測試程式。**原始碼一行都沒改就編過** |

建置腳本：`$T/tly_build.sh`；建置紀錄：`$T/work/TLY_build1.log`。

### 為了 A40／我們的 CUDA 做的調整（逐項）

1. 架構：只設環境變數 `CUDA_ARCH_LIST=86`（映像預設是 80）。沒有改 CMake。GitHub 主線版的 CMake 是在建置時偵測 GPU，沒有 GPU 就會選錯架構；映像裡這一版已支援環境變數，所以採用映像裡的版本。
2. NCCL：沿用映像裡已編好的（架構 80）`third_party/nccl/build`，沒有重編。NCCL 是多 GPU 通訊用，我們用不到。
3. CUDA 版本：Tally 伺服端與 AI 端都留在映像的 CUDA 12.2 使用者空間，主機驅動是 570.211.01（支援到 CUDA 12.8），向下相容，不必調整。實體層維持自己映像的 CUDA 12.9。
4. iceoryx 共享記憶體池：原設定 `config/roudi_config.toml` 含 2×1 GiB＋2×3 GiB 的大塊（合計約 8.6 GiB）。主機沒有 swap，我另寫縮小版 `$T/work/roudi_small.toml`（最大塊 2×256 MiB，合計約 0.9 GiB），以 `iox-roudi -c` 指定。原檔沒動。

### 實體層這邊的準備

- ✓ `ldpc_slot` 與 `libcuphy.so` 的 CUDA 進入點（`nm -D`）：`libcuphy.so` **靜態連結了 CUDA runtime**（建置選項 `--cudart static`、連結參數 `-lcudart_static`）。`nm -D libcuphy.so` 裡沒有任何未定義的 `cuda*` runtime 符號，只從 `libcuda.so.1` 匯入 9 個 driver 函式（`cuLaunchKernel`、`cuModuleLoadData`、`cuModuleGetFunction`、`cuFuncSetAttribute`、`cuGraph*`、`cuMemcpyBatchAsync` 等）。這是評估檔沒列到的第三個障礙：`LD_PRELOAD` 攔不到包在 `libcuphy.so` 裡面的 `cudaMalloc`／`cudaGetFuncBySymbol`／`__cudaRegisterFatBinary`。
- ✓ 做了一份**重新連結的副本**（沒有重編任何 `.o`，只重跑連結那一行，把 `-lcudart_static` 換成 `-lcudart`）：`$T/phy/lib/libcuphy.so`，腳本 `$T/phy/tly_relink_cuphy.sh`。原本的 `libcuphy.so` 與 `ldpc_slot` 都沒動；執行時用 `LD_LIBRARY_PATH` 讓 `ldpc_slot` 載入副本。
- ✓ 靜態比對（`$T/work/out/TLY_phy_cuda_syms.txt`）：`ldpc_slot`＋重新連結後的 `libcuphy.so` 共匯入 71 個 CUDA 進入點；對照 Tally client：有實作 38、空殼直接回成功 2（`cuInit`、`cuCtxSetCurrent`）、有函式但內容是「丟 Unimplemented 例外」23（含 `cudaGetFuncBySymbol`、`cuGraph*`、`cudaGetErrorString`）、完全沒有 8（`cuGreenCtxCreate` 等 Green Context 五個、`cuMemcpyBatchAsync`、`__cudaRegisterVar`、`__cudaUnregisterFatBinary`）。
- 評估檔兩個預期障礙的更正：
  - ✓ `cudaGetFuncBySymbol`：評估檔寫「搜尋為 0 筆」不對。它在自動產生的 `src/tally/preload/generated/tally_client.cpp` 第 13297 行有定義，內容是 `throw std::runtime_error("…: Unimplemented.")`。結論不變（掛上去會死在這裡），但死法是丟例外。
  - ✓ `cuLaunchKernel` 的 `extra`：實體層 LDPC 解碼送出時 `extra` 是 `nullptr`（`error_correction/ldpc2_*_desc_dyn.cu`：`launchConfig.kernel_node_params_driver.extra = nullptr;`）。所以**這一項不是障礙**。真正的問題是 `cuLaunchKernel` 收到的函式把手來自 `cudaGetFuncBySymbol`，Tally 的 `_jit_kernel_addr_to_args` 查不到。

### 對 Tally 程式的修改（都在副本 `$T/tally_p`，原版在 `$T/tally_img` 保留對照）

**P1（client，兩處）**——讓「`cudaGetFuncBySymbol` 取把手＋`cuLaunchKernel` 送出」走得通：
- `src/tally/preload/generated/tally_client.cpp` 的 `cudaGetFuncBySymbol`：原本丟 Unimplemented；改成把主機端函式位址原樣當成把手交回（該位址已由 `__cudaRegisterFunction` 登記過才接受）。
- `src/tally/preload/tally_client.cpp` 的 `cuLaunchKernel`：把手若是上面那種主機端函式位址，就改呼叫 Tally 自己的 `cudaLaunchKernel` 轉送路徑（伺服端本來就用主機端函式位址查表），`extra` 非空仍丟例外。
- 伺服端沒改。

（其餘修改見 A-3。◐ A40 上 LDPC 實際走預編機器碼路徑，P1 是否被執行到沒有個別確認。）

---
## A-2 最小驗證（A40、Default compute mode、常駐 MPS）

啟動方式（腳本 `$T/work/tly_srv_up.sh <排程策略> [環境變數…]`、`tly_srv_down.sh`）：
- 容器 `tly_srv`（映像 `wzhao18/tally:base`，`--user 1000:0`、`--ipc=host`、掛 `/run/nvidia-mps/<UUID>` 當 MPS 管道目錄）先起 `iox-roudi -c /work/roudi_small.toml`，再 `docker exec` 起 `SCHEDULER_POLICY=… ./build/tally_server`。
- client 一律和 `tly_srv` 共用 PID 命名空間（`--pid=container:tly_srv` 或直接在裡面 `docker exec`）、共用 `/tmp` 與 `HOME`。

踩到的問題與處理（都沒有動系統設定）：

| 現象（原文） | 原因 | 處理 |
|---|---|---|
| `filesystem error: cannot create directory … [/tmp/home/.cache/tally]` | 快取目錄不存在 | 先建目錄 |
| `Error: Could not find user with id'1000'`、`POSH__RUNTIME_NO_WRITABLE_SHM_SEGMENT` | iceoryx 要求 uid 有 passwd 條目，且 client 與 roudi 同群組 | 掛自訂 `/etc/passwd`（`tly:x:1000:0`），容器 `--user 1000:0` |
| 不同容器的 client 互撞 | Tally 以 `getpid()` 當 client 編號 | 共用 PID 命名空間 |
| 容器結束後 `/dev/shm/iceoryx_mgmt`、`/dev/shm/root` 殘留 | roudi 沒清 | 停機腳本刪除（只刪自己擁有的） |

結果：
- ✓ `tally_server` 在 `nvidia-smi` 顯示為 `M+C`（258–1008 MiB），也就是它本身是常駐 MPS 的一個 client；compute mode 維持 Default。
- ✓ NAIVE 策略下，Tally 自帶的測試程式 `elementwise`（0.37 ms）、`elementwise_no_ptx`、`matmul`（0.98 ms）、`add_driver_api` 全部 rc=0，伺服端印 `Compute capability: 8.6`。
- ✓ PyTorch 經 Tally：第一次執行先對約 396 個內嵌 GPU 程式逐一跑 `cuobjdump`（數分鐘），接著當掉：
  `[warning] cuGetExportTable is a internal CUDA call. Must override from higher-level API.`（堆疊：`cuGetExportTable ← libnvidia-ml.so.1 ← nvmlInitWithFlags`，rc=139）。原因是驅動 570 的 `libnvidia-ml` 在初始化時自己載入 libcuda 並呼叫內部介面。修改 P3 後通過。
- ✓ PRIORITY 策略下一高一低同跑：以「實體層（高）＋MLP 訓練（低）」完成（A-4）。沒有另外做兩個玩具程式的版本。
- ✓ 注意一個副作用：某次 client 異常結束後，伺服端連續出現 `CUDA Error at: server.cpp:158 an illegal memory access was encountered cudaStreamCreateWithFlags(...)`，同一時間另一個**直接連 MPS** 的行程收到 `MPS server is not ready to accept new MPS client requests`。把我自己的 `tally_server` 停掉後 MPS 立即恢復可連（沒有重啟 MPS、也沒有動它）。◐ 意思是 Tally 伺服端出錯時，會短暫連累同一個 MPS 伺服器上的其他 client。

## A-3 實體層 `ldpc_slot` 掛上 Tally

依序遇到的障礙（每一個都是掛上去就死，修掉才看到下一個）：

| # | 現象（原文） | 原因 | 處理 |
|---|---|---|---|
| 1 | `terminate called after throwing an instance of 'std::runtime_error' what(): Fail to load libcudnn.so` | Tally client 啟動時強制載入 cuDNN，實體層映像沒有 | P2 |
| 2 | `cuphyCreateContext() returned CUPHY_STATUS_INTERNAL_ERROR`（rc=134） | `libcuphy.so` 靜態連結 CUDA runtime，內部呼叫攔不到，只有 driver 層被攔，兩邊狀態對不上 | 重新連結副本（動態 runtime） |
| 3 | Segmentation fault 於 `__cudaRegisterFatBinary () from libtally_client.so` | `libcuphy.so` 的靜態初始化比 Tally client 的全域物件早執行 | 副本再加一條對 `libtally_client.so` 的相依（`$T/phy/tly_relink_cuphy2.sh` → `$T/phy/lib2/libcuphy.so`） |
| 4 | `cuphyCreateContext() returned CUPHY_STATUS_INTERNAL_ERROR`（gdb：`cudaMallocMipmappedArray` 丟 Unimplemented） | 建立 context 時會建 soft demapper，用到 texture；Tally 沒實作 | P4（client＋伺服端） |
| 5 | 伺服端 `cuobjdump info : File '/tmp/tmp_77.cubin' does not contain device code`、`Caching fatbin data of size 1920`、`CUDA Error at: server.cpp:742 out of memory cuModuleLoadData(...)`；client 端 `cuphyCreateLDPCDecoder() returned CUPHY_STATUS_INTERNAL_ERROR` | Tally 算 ELF 大小的公式把實體層預編的 LDPC 機器碼截成 1920 位元組 | P5 |
| 6 | PRIORITY 策略下：`what(): Fail to find config: Preemptive PTB: Blocks per SM: 2 for kernel: ldpc2_BG1_reg_index_fp_desc_dyn_row_dep_sm86`，伺服端整個結束 | 實體層 LDPC 是預編機器碼、沒有 PTX，Tally 無法改寫；排程器在「單獨跑＝量測階段」硬要用改寫版本 | P6（伺服端） |

評估檔預期的兩個障礙：`cudaGetFuncBySymbol` 在 A40 上**實際沒有成為主要障礙**——A40 的 LDPC 走預編機器碼（`cuModuleLoadData`＋`cuModuleGetFunction`＋`cuLaunchKernel`），這條路 Tally 本來就有；`extra` 是空指標。◐ P1 有沒有被執行到沒有個別確認。

✓ 修完後：`ldpc_slot --mode trace` 10、60、120 秒排程都跑完（rc=0），伺服端沒有 `CUDA Error`。

✓ **解碼正確性**：另編一個檢查用副本 `$T/phy/chk/tly_ldpc_check`（`ldpc_slot.cpp` 複製後加一個 `--mode check`：輸出緩衝先清零、解碼、把輸出抓回主機算雜湊；原檔沒動）。碼塊數 64／640／128 三組，直接跑與經 Tally 跑的雜湊與非零位元組數完全相同（例：640 碼塊 `hash=ea79c789fc7d5583`，兩邊一致，Tally 重跑一次也一致）。
- 原本想用原廠範例 `cuphy_ex_ldpc` 比位元錯誤率，直接跑得到 BER 0、BLER 0；經 Tally 則死在 `tally_client.cpp:13320: Unimplemented`（`cudaGetErrorString`），沒有再補。

### 對 Tally 的修改 P2–P6（都在 `$T/tally_p`；與原版的差異共 221 行，`diff -r $T/orig $T/tally_p`）

- **P2**（client）`src/tally/generated/cuda_api.cpp` `register_cuda_handles()`：`libcudnn.so` 找不到時不丟例外。
- **P3**（client）`src/tally/preload/tally_client.cpp` 的 `dlopen` 鉤子：呼叫者是 `libnvidia-ml` 時直接放行到真正的 `dlopen`。
- **P4**（client＋**伺服端**）新檔 `include/tally/tly_tex.h`；client `generated/tally_client.cpp` 與伺服端 `generated/server.cpp` 補上七個函式的轉送：`cudaMallocMipmappedArray`、`cudaFreeMipmappedArray`、`cudaGetMipmappedArrayLevel`、`cudaArrayGetInfo`、`cudaMemcpy2DToArrayAsync`、`cudaCreateTextureObject`、`cudaDestroyTextureObject`。
- **P5**（client）`tally_client.cpp` 三處（`cuModuleLoadData`、`cuModuleLoadFatBinary`、`cuModuleLoadDataEx`）ELF 大小計算改為納入每個 section 與 segment 的結尾。
- **P6**（**伺服端**）`src/tally/scheduler/priority.cpp`：kernel 沒有改寫版本時，不進入搶占組態的量測與選擇，原樣送出。

## A-4 量測

條件：第二張卡、Default compute mode、常駐 MPS、容器 `--user 1000`。實體層指令與 `slotgc_1121/runW.sh` 相同（`ldpc_slot --mode trace --rate 0.67 --maxcw 640 --sched …`），排程檔是 `sched_fixed_dyn2x3.txt` 截前 60／120 秒（`$T/work/tly_sched_60.txt`、`tly_sched_120.txt`）。統計丟掉前 200 個時槽（`$T/work/tly_stat.py`）。訓練是合成資料的小程式 `$T/work/tly_train.py`，直接跑與經 Tally 都用同一個映像（PyTorch 2.2.0）。Tally 伺服端：`SCHEDULER_POLICY=PRIORITY`、`PRIORITY_MAX_ALLOWED_PREEMPTION_LATENCY_MS=0.0316`（作者評測用的值）；實體層 `PRIORITY=2`、訓練 `PRIORITY=1`、訓練加 `REPLACE_CUBLAS=TRUE`。訓練先單獨在 PRIORITY 下跑過 60 秒，讓 Tally 建好改寫快取與量測資料。同跑時 `nvidia-smi` 確認：MPS 對照組兩個行程都是 `M+C`；Tally 組只有 `tally_server` 一個 `M+C`（兩個 client 都在它裡面）。

全部輸出在 `$T/work/out/TLY_<名稱>_ldpc.csv`、`_train.log`、`_smi.txt`。單位 µs。

| 名稱 | 組態 | 時槽數 | 執行 p50／p99 | 延遲 p99／p99.9／最大 | >1 ms |
|---|---|---|---|---|---|
| `s_direct` | 實體層單獨，直接 MPS | 11646 | 108.9／264.9 | 265.0／373.2／440.5 | 0% |
| `s_naive` | 實體層單獨，Tally NAIVE | 11646 | 122.1／277.6 | 278.4／399.5／459.1 | 0% |
| `s_prio` | 實體層單獨，Tally PRIORITY | 11646 | 120.3／276.3 | 276.4／387.9／445.0 | 0% |
| `m1_cnn` | ＋CNN 訓練，MPS 低優先權 | 23534 | 116.8／273.6 | 273.8／391.8／443.7 | 0% |
| `m1_mlp` | ＋MLP（預設批次），MPS 低優先權 | 11646 | 280.8／546.7 | 556.4／709.1／776.0 | 0% |
| `m1_mlp256` | ＋MLP batch 256，MPS 低優先權 | 11646 | 430.5／1043.4 | 1406.4／1905.6／2478.0 | 3.538%（412） |
| `m1_mlp256_120` | 同上，120 秒 | 23534 | 444.1／1056.6 | 1435.8／1913.2／2479.7 | 3.829%（901） |
| `m0_mlp256` | ＋MLP batch 256，MPS 同優先權 | 11646 | 358.9／7119.3 | 7555.6／10245.5／13418.8 | 76.430%（8901） |
| `t_mlp256` | ＋MLP batch 256，**Tally PRIORITY** | 11646 | 131.6／332.8 | 333.0／446.5／593.2 | 0%（0） |
| `t_mlp256_120` | 同上，120 秒 | 23534 | 129.4／330.8 | 330.9／451.5／2445.1 | 0.008%（2） |
| `t_mlp256_120b` | 同上，重跑 | 23534 | 126.5／329.8 | 329.9／449.1／1238.0 | 0.004%（1） |
| `t_mlp256_cublas` | Tally PRIORITY，訓練不開 `REPLACE_CUBLAS` | 11646 | 438.4／1037.2 | 1438.6／7222.2／35278.0 | 3.812%（444） |
| `t_mlp256_notrans` | Tally PRIORITY，`PRIORITY_DISABLE_TRANSFORMATION=TRUE` | 11646 | 724.4／1228.6 | 1967.7／2659.5／28183.1 | 24.927%（2903） |

讀法：
- ✓ 掛 Tally 的固定開銷：實體層單獨時，每個時槽的執行時間中位數多約 11–13 µs（109 → 120–122），尾端多約 15–25 µs。對 1 ms 期限沒有影響。
- ✓ Tally 細粒度搶占同跑時，實體層執行時間只比單獨跑多約 10 µs（中位）、p99 多約 55 µs。
- ✓ 訓練速度：單獨直接跑 27.5 步/秒；單獨經 Tally（含量測階段）25.2 步/秒；MPS 低優先權同跑 27.2 步/秒；Tally 同跑期間每 200 步約 31.2 秒＝約 6.4 步/秒，實體層結束後回到每 200 步約 8 秒（25 步/秒）。
- ✓ `t_mlp256_cublas`：伺服端連續印 `[warning] Found library call from low priority job`——訓練的矩陣乘法在 cuBLAS 裡，Tally 不切，結果和 MPS 低優先權同一水準，最大值還更差（35 ms）。
- ✓ CNN 與小批次 MLP 這兩種負載在 MPS 低優先權下本來就 0% 超時，所以沒有拿來比；要看出差別得用「單一 kernel 夠長」的負載。
- ◐ Tally 三筆超時（2445、接續的 2077、另一輪 1238 µs）是孤立事件，原因未查。
- 限制：每組 1–3 輪、60–120 秒；沒有推論負載；主機當時還有別人在第一張卡量測，且 Tally 伺服端自己吃 2–3.6 顆 CPU。不是正式數據。

## A-5 AI 端

- ✓ 不需要自己編 PyTorch：`wzhao18/tally:base` 已內含帶 PTX 的 PyTorch 2.2.0（無 cuDNN）。
- ✓ MLP 訓練經 Tally 跑通（NAIVE 與 PRIORITY）。首次執行成本：約 400 個內嵌 GPU 程式逐一 `cuobjdump`（約 3–8 分鐘），再對用到的 PTX 做改寫與重編（每個大的約 1 分鐘以上）；之後有快取（`~/.cache/tally`）就快。
- ✗ CNN 訓練經 Tally：兩次嘗試（14:27–14:41、14:52–15:07）都還停在首次轉譯（第二次 15 分鐘做完 12 個）就被我中止，沒有得到結果。◐ 沒有 cuDNN 時卷積走 PyTorch 自帶的實作，牽涉的 kernel 多；多等應該能完成，但沒驗證。
- 既有實驗用的 `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime` 不能直接掛 Tally（官方 wheel 沒有 PTX，Tally 無法改寫，等同上表 `t_mlp256_notrans`／`t_mlp256_cublas` 的情形）。

## B Orion

取得：`git clone https://github.com/eth-easl/orion` → `external_1127/orion/src`（main `20f9469`；`mps_orion` 分支最後提交 `a5d2603`，2023-05-01）。只讀程式，沒有建置、沒有用 GPU。

結論：**不能**把實體層納入 Orion，卡在設計，不是卡在某個小錯誤。

| 檢查 | 看到的（✓ 讀程式） |
|---|---|
| main 分支的 client 形態 | 單一行程、每個工作一條執行緒（`benchmarking/launch_jobs.py:79` `threading.Thread`）。實體層是獨立 C++ 行程，進不去 |
| main 分支攔哪一層 | 只攔 runtime 的 `cudaLaunchKernel`（`src/cuda_capture/intercept_temp.cpp:427`），並依 kernel 名稱查離線量測表。實體層解碼走 driver 層 `cuLaunchKernel`，且 CUDA runtime 靜態連結，攔不到 |
| `mps_orion` 分支 | `mps_backend/launch_jobs_mps.py` 用 `multiprocessing.Process` 起 client（路徑寫死 `/home/image-varuna/...`）；client 攔 `cudaLaunchKernel`（`mps_backend/cuda_capture/intercept_temp.cu:387`），把請求寫進 boost 共享記憶體 `client<pid>` 後忙等排程器放行 |
| `mps_orion` 的排程器 | `mps_backend/scheduler/scheduler.cpp` 寫死兩個 client（第 233–246 行）；`busy_wait_profile`（第 110–135 行）只做「client 0 有請求就放，否則放 client 1」，**沒有 Orion 論文的核心：依 kernel 時間長短決定低優先工作能不能送出** |
| 建置 | Makefile 寫死 CUDA 10.2 與 `$HOME/pytorch` 原始碼路徑 |

◐ 若硬要做：得把實體層改成走 runtime 送出並動態連結、替每個 LDPC kernel 做離線量測表、再把 main 分支的排程邏輯移植到多行程版本——等於重寫，不是試驗。超出「不改實體層原始碼」的範圍，所以停在這裡。

## 沒做到的與原因

- CNN 類訓練經 Tally：首次轉譯太久，中止（A-5）。
- 推論負載沒有加入同跑：時間與 A-5 的限制。
- Tally 三筆超時的原因、P1 是否被用到：沒查。
- `cuphy_ex_ldpc` 的位元錯誤率比對：經 Tally 死在 `cudaGetErrorString` 未實作，改用雜湊比對代替。
- Orion 沒有上機：讀程式已確定不可行。
- A2 的「兩個玩具程式一高一低」：由實體層＋訓練的同跑取代。

## CPU 使用時段（11-27）

| 時段 | 內容 | 大約用量 |
|---|---|---|
| 10:30:50–10:42 | `docker pull wzhao18/tally:base`（解壓） | 約 2.5 核 |
| 10:36:05–10:36:14 | 重新連結 `libcuphy.so` | 1 核 |
| 10:43–10:48 | Tally 建置（`-j4`，限 CPU 28–31） | 4 核 |
| 10:49:42–10:50:32 | 修改版重編 | 4 核 |
| 14:09:47–15:29:30 | GPU 試驗全程：`tally_server` 常駐 2–3.6 核（忙等）、每個 client 1 核、`cuobjdump`／`ptxas` 單核 | 3–6 核 |
| 其中 14:11–14:19、14:27:39–14:41、14:52–15:07 | PyTorch 首次轉譯（`cuobjdump`、`ptxas`） | 另加 1–2 核 |
| 其中 14:17–14:26、14:47:31–14:47:45、14:50:50–14:51:04、14:53 | 小型重編（限 CPU 28–31） | 至多 4 核 |

10:51–14:09 在等 `LIBSMCTRL_GPU_DONE`，只有輪詢，沒有用 CPU。

---

## 我們的模型在 Tally 上（11-27 晚）——第一次（19:13–19:20）中途被叫回；**19:57–20:15 無人值守補完 ✓，結果見本節末「11-27 20:26 補完」**

> 第一張卡（`GPU-29ffee3e-…`），`SB_GPU_DONE` 於 19:13:32 出現後才用；開跑前 `nvidia-smi` 確認該卡只有 `nvidia-cuda-mps-server`。GPU 使用時段 **19:13:44–19:19:59**（約 6 分鐘），結束時已停 `tally_server` 與全部 `tly2_*` 容器，`nvidia-smi` 兩卡都只剩 MPS server；已建立 `external_1127/TALLY2_GPU_DONE`。第二張卡沒碰。沒有 sudo、沒有動 MPS／驅動／compute mode。
> 腳本與輸出：`external_1127/tally/work2/`（`tly2_*.sh`、`tly2_model.py`、`tly2_cmp.py`；輸出 `work2/out/TLY2_*`，時間軸 `TLY2_timeline.txt`）。既有檔案沒改（Tally 快取由 `work/tmp` 複製一份到 `work2/tmp`）。

模型（✓ 由 `slotgc_1121/finey_models.py`→`stage/families` 建出、參數量實數）：波束 `B11M` 10,590,592（4 個 conv 區塊＋BN）；QoE `Q150` 3 層 LSTM；流量 `lstm64` 2 層 LSTM 50,753。合成資料、與 `w_dynWv.py` 同形狀；初值與資料在 CPU 固定種子產生。

### 不經 Tally 的基準（Tally 映像 PyTorch 2.2.0a0、無 cuDNN，直接當 MPS client）✓

| 模型 | 能跑 | 首次推論／首步訓練（s，含載入） | 訓練步時間 p50（ms，批次 64，AdamW） | 正確性：固定批次 30 步（lr 1e-3）損失 |
|---|---|---|---|---|
| lstm64 | ✓ | 1.4／3.5 | 12.4（78.6 步/秒） | 1.443 → 1.282 |
| qoe | ✓ | 1.5／3.8 | 7.1（138 步/秒） | 1.062 → 0.965 |
| beam | ✓ | 1.6／3.7 | **107.3**（9.3 步/秒） | 4.190 → 0.0015 |

◐ beam 107 ms/步遠慢於既有 PyTorch 2.1＋cuDNN 的量測（沒有 cuDNN，卷積走 im2col＋矩陣乘法），這組基準不能和既有實驗混用。推論延遲數字在 `TLY2_d_*.json`。

### 經 Tally（PRIORITY 策略、門檻 0.0316 ms、client PRIORITY=1、REPLACE_CUBLAS=TRUE）

| 模型 | 結果 |
|---|---|
| lstm64 | ◐ **進行中被中止**：19:18:21 起跑，首次推論 25.3 s 完成（直接跑 1.4 s），之後在首次轉譯訓練用 kernel 時（伺服端已改寫 3 個 PTX 模組）於 19:19:59 被我停掉。沒有步時間、沒有正確性比對 |
| qoe | ✗ 未跑 |
| beam | ✗ 未跑 |
| 實體層同跑 | ✗ 未做（前提「beam 能在 Tally 上跑」尚未驗證） |

### 遇到的問題

1. ✓ 第一次起 `tally_server`（19:16:56）時伺服端容器的工作目錄是唯讀掛載的 `tally_p`；Tally 用 `cuobjdump -xptx` 把 PTX 抽到**目前目錄**，寫不出來 → `Fail to compile PTX`，`tally_server` 自行結束（`TLY2_server_try1_rocwd.log`）。改成在可寫的 `/tmp` 下啟動後正常（19:18:17）。這次沒有看到 `CUDA Error`，MPS 沒被干擾。
2. ✓ `tally_server` 為 `M+C`（386 MiB），compute mode 維持 Default。
3. ✓ `tally_server` CPU：6 次取樣 2.0–2.9 核（中位 2.15），client 再各忙等約 1 核——與下午一致。

### 對 D14 的建議（目前證據不足以改判）——〔已被下方 20:26 補完取代，以下保留原文〕
維持「放相關工作」：本晚只證實三個模型在 Tally 的 PyTorch（無 cuDNN）上能跑、而 beam 在此軟體基礎上比既有基準慢很多；Tally 上的訓練、正確性與實體層同跑都還沒有結果。若要改成正式不隔離對照，需先補完 lstm64／qoe／beam 經 Tally 的三項（首次轉譯時間、步時間、損失比對）與 5 分鐘同跑，腳本已備好（`work2/tly2_drive.sh tally` → `corun`），約需 40–60 分鐘 GPU。

### 11-27 20:26 補完：三個模型經 Tally＋beam 與實體層同跑（`queueTally3.sh` 無人值守）

> 第一張卡（`GPU-29ffee3e-…`），等 `SB2_GPU_DONE` 並兩次確認該卡只有 MPS 後才開始。GPU 使用 **19:57:30–20:15:08**（約 18 分鐘）；結束時已停 `tally_server` 與容器，建立 `TALLY3_GPU_DONE`。設定同上（PRIORITY、門檻 0.0316 ms、訓練 PRIORITY=1、`REPLACE_CUBLAS=TRUE`；實體層 PRIORITY=2、重新連結的 `libcuphy.so`＋P1–P6）。伺服端日誌 `TLY2_server.log` 全程 **0 筆 `CUDA Error`**、沒有 `Found library call from low priority job`；三個 client 與實體層都 rc=0。`tally_server` 為 `M+C`（430／608／1236／1936 MiB）。
> 分析在主機 Python（只用 numpy；`tly2_cmp.py` 需 torch，主機沒有）：`/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/tally3/ana.py`（暫存區；比較邏輯同 `tly2_cmp.py`，但沒比推論輸出 `_out.pt`，因主機無 torch）。

**三個模型（✓；「直接」＝同映像 PyTorch 2.2.0a0 無 cuDNN、直接當 MPS client，19:13–19:16 量）**

| 模型 | 經 Tally 能跑 | 首次轉譯（首步訓練完成時刻，含載入；直接跑 3.5–3.8 s） | 訓練步時 p50（直接 → Tally） | 步/秒比 | 推論 p50（批次 200） | 正確性：固定批次 30 步損失 |
|---|---|---|---|---|---|---|
| lstm64 | ✓ | **421 s**（首次推論 4.4 s 就好；卡在訓練用 kernel 的 `ptxas`，約 405 s） | 12.37 → 13.48 ms | 0.92 | 2.34 → 2.49 ms（+6%） | 1.4431→1.2822，兩邊最大差 1.2e-7 |
| qoe | ✓ | 4.9 s（快取已由 lstm64 建好） | 7.05 → 7.93 ms | 0.89 | 1.30 → 1.73 ms（+33%） | 1.0623→0.9650，最大差 2.4e-7 |
| beam | ✓ | **89 s**（首次推論 86.5 s；卷積相關 kernel 轉譯約 75 s） | 107.3 → 128.7 ms（p99 107.7 → 147.5） | 0.83 | 105.7 → 134.6 ms（+27%；p99 +55%） | 4.190→0.00154，最大差 6.5e-4（相對末值 1.2e-3） |

- ✓ 正確性：兩個 LSTM 的損失軌跡與直接跑在 float32 捨入範圍內一致；beam 的差異隨步數累積到 1e-3 相對量（◐ 推測是 Tally 以 CUTLASS 取代 cuBLAS 後累加順序不同），趨勢相同。計時段（lr 1e-5）最後損失 lstm64 0.32 vs 0.43、qoe 2.5e-8 vs 1.1e-6、beam 1.9e-4 vs 2.2e-4（步數不同，不可直接比）。
- ✓ 單獨經 Tally 的固定代價：訓練慢 9–20%（模型越大越多）、推論慢 6–33%。
- ✓ 首次轉譯是一次性的（有 `~/.cache/tally`，第二個起就快）；但 lstm64 那 405 s 是在已有下午 MLP 快取的情況下（`work/tmp` 複製來），冷啟動會更久。下午 CNN 15 分鐘沒轉完、這次 beam 75 s 就完成，◐ 差在下午快取已累積大部分共用 kernel。
- 第一次（19:18 那輪）lstm64 首次推論 25.3 s、這次 4.4 s，也是快取差異。

**beam 訓練＋實體層同跑（✓；300 秒排程＝下午 60／120 秒排程的延長版，前 120 秒逐行相同）**

| 項目 | 數值 |
|---|---|
| 實體層時槽（丟前 200） | 59,041 |
| 執行 p50／p99 | 131.2／290.1 µs |
| 延遲 p50／p99／**p99.9**／最大 | 131.3／290.6／**430.0**／**25,735** µs |
| **>1 ms** | **0.019%（11/59,041）**——**全部是同一次事件**：排程第 29.33 秒一個時槽執行 25.7 ms，後面 10 個時槽被連帶延後（start_late 25.2 → 1.8 ms）；其餘 9 個 30 秒區間 0 筆，各區 p99.9 339–446 µs |
| beam 訓練速度 | 實體層開始前 7.86 步/秒、**同跑期間 5.14 步/秒**（p50 194 ms）、結束後 7.83 步/秒 → 同跑時為 Tally 單獨的 **65.6%**、直接跑（9.33）的 **55%** |

與前面的比較（**不同負載，不能當同條件對照**）：
- 下午 MLP batch 256 經 Tally：0–0.008% 超時、p99.9 446–452 µs、訓練約 23%。這次 beam：p99.9 相同水準（430 µs），超時 0.019% 由單一 25.7 ms 停頓造成，訓練保留 66%（beam 單步約 128 ms，Tally 可在 kernel 內切，訓練吃到更多空檔；◐）。
- 下午 MPS 低優先權（MLP batch 256）3.5–3.8%、p99.9 約 1.9 ms、訓練 99%。**這次沒有跑「beam＋MPS 低優先權」的同映像對照**，所以無法說 Tally 在我們的模型上比 MPS 低優先權好多少。既有實驗（PyTorch 2.1＋cuDNN）的 MPS 低優先權數字（0.3–0.5%）軟體基礎不同，也不能直接比。
- ◐ 25.7 ms 停頓原因未查：伺服端該時段沒有任何日誌（沒有重新量測、沒有警告）。下午也出現過孤立的 1.2／2.4 ms。可能是伺服端排程執行緒被主機打斷（同跑時 `tally_server` 吃滿 4 核）或某個未被切到的 kernel。99.9% 達標，但最大值比 MPS 低優先權還差一個量級。

**CPU（✓ `TLY2_cpu.txt`，每 10 秒取樣，單位：核）**

| 時段 | `tally_server` 中位（最大） | 其他 |
|---|---|---|
| lstm64 首次轉譯 | 2.0（3.0） | `ptxas` 1、client 1 |
| 單一 client 計時（lstm64／qoe／beam） | 3.0（3.0） | client 1 |
| beam 轉譯 | 2.0（3.0） | `ptxas` 1、client 1 |
| **同跑（訓練＋實體層）** | **4.0（4.0）**，29 次取樣都是 4 | 訓練 1、`ldpc_slot` 1 → 合計約 **6 核常駐忙等** |

（比下午記的 2–3.6 核高：下午取樣少，且這次每個 client 都在跑。）

**有沒有錯誤**：✓ 無。19:17 那次 cwd 唯讀失敗（上面「遇到的問題」1）與 19:18 被叫回的 try2（`TLY2_try2_*`，rc=143）都是第一次的；這次全程正常。NNPACK `Unsupported hardware`、cuDNN 未編入、`Fall back to use PTX code for compute capability 80`（8 次）都是警告。

### 對 D14 的建議（11-27 20:26，待使用者拍板）

**建議：Tally 不當正式「不隔離」對照組；維持放相關工作，另以一段補充實驗（附錄／討論）報告「細粒度搶占可守住實體層，但代價是什麼」。** 理由：
1. ✓ **可行性已證實**：三個模型都能跑、損失一致，beam＋實體層同跑 5 分鐘無錯誤、99.9% 達標。所以不是「做不到」，而是「做了也不能公平比」。
2. ✗ **數字不可比**：Tally 只能用作者自編的 PyTorch 2.2（帶 PTX、無 cuDNN）；在這上面 beam 單跑就要 107 ms/步，與我們 PyTorch 2.1＋cuDNN 的全部既有實驗不同軟體基礎。要當正式對照，就得把本方法與 MPS 各組全部在無 cuDNN 的映像上重跑一遍——那就不再是我們實際部署的系統。
3. ✗ **實體層要改造才掛得上**：重新連結的 `libcuphy.so`（靜態→動態 runtime＋相依 Tally client）與 6 處 Tally 補丁（P1–P6，其中 P4、P6 在伺服端，P6 改了排程器行為）。正式對照等於「我們改過的 Tally」，審查時要逐項交代，且 P6 讓實體層 kernel 完全不被 Tally 量測／切分，結果依賴這個補丁。
4. ✗ **CPU 代價**：同跑時 `tally_server` 常駐 4 核＋每個 client 1 核忙等，約 6 核；與「量實體層時主機要安靜」的原則衝突，也是部署成本。
5. ◐ **效果不乾淨**：單獨經 Tally 就慢 9–20%（訓練）、6–33%（推論）；首次轉譯數分鐘；這次唯一一次超時事件長達 25.7 ms 且原因不明。
6. 若使用者仍要列為正式對照，最少還缺：同映像同排程的「beam＋MPS 低優先權」對照（約 6 分鐘 GPU）、每組 ≥3 輪、加推論負載的同跑；以及上述 25.7 ms 停頓的原因。
