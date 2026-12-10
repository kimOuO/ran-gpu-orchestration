# 查證：MPS active thread percentage 與 CUDA Green Context 的交互作用

查證日期：2026-11-27
性質：純文件查證，未在 GPU 上執行任何程式。
標記：✓ 來源明文寫出／◐ 由來源推論／✗ 查無。引文一律保留英文原文。

## 0. 一句話結論

NVIDIA 文件**有一句**直接談到兩者的交互作用（Driver API「Green Contexts」模組）：green context 在 MPS 百分比下實際使用的 SM 數「只會多、不會少」於佈建量，且可放大到該 MPS client 的 SM 數。這句話能解釋「百分比壓不住 green context」的**一半**（低百分比無法把 green context 壓到佈建量以下），但**不能**完整解釋「10% 與 90% 速度相同」；而且 NVIDIA 員工在論壇的說法方向相反（百分比會蓋過 green context 的 SM 指定）。文件沒有寫出優先順序的確切規則，也沒有寫 `cuDeviceGetDevResource` 在 MPS 百分比下回傳的是整張卡還是 client 的份額。因此「為什麼」目前**無法只靠文件定案**，需要第 5 節的小實驗判別。

## 1. 讀了哪些來源、讀了多少

| # | 來源 | 讀取範圍 |
|---|---|---|
| A | MPS 文件 `docs.nvidia.com/deploy/mps/`（現行版，已含 MPS v3） | 首頁全文；`when-to-use-mps.html`、`appendix-environment-variables.html`、`mpsv2-interface.html`、`common-tasks.html` 以關鍵字（thread percentage／SM／partition／green／primary）定位後讀完相關段落全文；`architecture`、`quick-start`、`troubleshooting`、`mpsv3-*` 只做關鍵字搜尋，未通讀 |
| B | 本機 man page `nvidia-cuda-mps-control(1)`（驅動 570.211.01，即實驗機實際版本） | 百分比相關指令與環境變數段落全文 |
| C | CUDA Driver API「Green Contexts」模組，現行 v13.5 與封存版 12.4.0／12.8.0／12.9.1／13.0.0 | 現行版：總覽全文＋`cuCtxFromGreenCtx`、`cuCtxGetDevResource`、`cuDeviceGetDevResource`、`cuGreenCtxCreate`、`cuGreenCtxGetDevResource` 說明全文；封存版只比對 MPS 那一段 |
| D | CUDA Programming Guide §4.7 Green Contexts（現行版） | 「Green Contexts versus MIG or MPS」小節全文；其餘以關鍵字搜尋 |
| E | CUDA Programming Guide §3.5.2.1（feature survey） | 只讀 green context 那兩段 |
| F | CUDA Toolkit Release Notes（現行版與 12.9.1 封存版） | 只搜尋 "green"，未通讀 |
| G | NVIDIA 開發者論壇 4 則討論串（次級證據） | 316336、340569 全文；377440 首三則；335100 全文（無人回覆） |

未讀：CUDA 12.4–12.8 各版 release notes 的逐版封存頁（只看了 12.9.1 與現行累積版）、MPS 文件 PDF 版、GitHub issue。

## 2. 問題一：百分比到底限制什麼

### 2.1 限制的對象是「client context 可用的執行緒／SM 份額」，是上限、不是保留

來源 A，`when-to-use-mps.html`，「Dynamic Execution Resource Provisioning」：

> "MPS supports limited execution resource provisioning. The client contexts can be set to only use a portion of the available threads."

> "Reducing the portion of available threads will also concentrate the work submitted by a client to a set of SMs, reducing destructive interference with other clients' submitted work."

> "Setting the limit does not reserve dedicated resources for any MPS client context. It simply limits how much resources can be used by a client context. Kernels launched from different MPS client contexts may execute on the same SM, depending on load-balancing."

> "If the active thread percentage is used for partitioning, the limit will be internally rounded down to the nearest hardware supported thread count limit. If the programmatic interface is used for partitioning, the limit will be internally rounded up to the nearest hardware supported SM count limit."

來源 D，§4.7「Green Contexts versus MIG or MPS」：

> "MPS can support dynamic partitioning of SM resources, using the active thread percentage option, which places an upper limit on the percentage of SMs an MPS client process can use."

> "The MPS active thread percentage signifies that a given client application cannot use more than x% of a GPU's SMs, let that be N SMs. However, these SMs can be any N SMs of the GPU, which can also vary over time."

- ✓ 百分比限制的是 SM 數量的上限（文件用語是 threads，但明確對應到 SM 數）。
- ✓ 是上限、不保留、不指定是哪幾個 SM，且 SM 集合會隨時間變動。
- ✓ 百分比換算後向下取整。

### 2.2 何時讀取、套用到哪些 context

來源 A，同一節：

> "The limit constrained by the uniform active thread percentage is configured for a client process when it starts and cannot be changed for the client process afterwards. The executed limit is reflected through device attribute cudaDevAttrMultiProcessorCount whose value remains unchanged throughout the client process."

來源 A，`appendix-environment-variables.html`，「CUDA_MPS_ACTIVE_THREAD_PERCENTAGE」：

> "Setting this environment variable in an MPS client's environment will configure the active thread percentage when the client process starts. The new limit will only further constrain the limit set by the control daemon (via set_default_active_thread_percentage or set_active_thread_percentage control daemon commands or this environment variable at the MPS control daemon level). If the control daemon has a lower setting, the control daemon setting will be obeyed by the client process instead."

> "All the client CUDA contexts created within the client process will observe the new limit. Once the client process has started, changing the value of this environment variable cannot affect the client CUDA contexts."

> "By default, configuring the active thread percentage at the client CUDA context level is disabled. User must explicitly opt-in via environment variable CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING."

> "Setting this environment variable within a client process will configure the active thread percentage when creating a new client CUDA context. [...] All the client CUDA contexts created afterwards will observe the new limit. Existing client CUDA contexts are not affected."

來源 A，同頁「CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING」：

> "client CUDA contexts can have different active thread percentages within the same client process via setting CUDA_MPS_ACTIVE_THREAD_PERCENTAGE before context creations. The device attribute cudaDevAttrMultiProcessorCount will reflect the active thread percentage and return the portion of available SMs that can be used by the client CUDA context current to the calling thread."

來源 A `mpsv2-interface.html` 與來源 B man page（兩者文字一致）：

> "set_default_active_thread_percentage <percentage> – overrides the default active thread percentage for MPS servers. If there is already a server spawned, this command will only affect the next server. The set value is lost if a quit command is executed. The default is 100."

> "set_active_thread_percentage <PID> <percentage> – overrides the active thread percentage for the MPS server instance of the given PID. All clients created with that server afterwards will observe the new limit. Existing clients are not affected."

- ✓ 預設（uniform）模式：行程啟動時讀一次，之後不可改；套用到該行程內**所有** client CUDA context。
- ✓ 開了 per-ctx 分割後：在**建立 context 當下**讀取，只影響之後建立的 context。
- ✓ client 端設定只能比 daemon 端更嚴；daemon 端較低時以 daemon 為準。
- ✓ `set_default_…` 只影響下一個 server；`set_…` 只影響之後連上的 client。
- ✓ 實際生效的上限可由 `cudaDevAttrMultiProcessorCount` 讀回。
- ✗ MPS 文件全部頁面搜尋 "green" 零筆：**MPS 文件完全沒有提到 green context**，也沒說 green context 算不算一個「client CUDA context」。

## 3. 問題二：green context 的 SM 資源，以及文件對它與 MPS 百分比的說法

### 3.1 green context 的 SM 資源是什麼

來源 C，總覽：

> "Green contexts are a lightweight alternative to traditional contexts, that can be used to select a subset of device resources. This allows the developer to, for example, select SMs from distinct spatial partitions of the GPU and target them via CUDA stream operations, kernel launches, etc."

來源 C，`cuGreenCtxCreate`：

> "This API will retain the primary context on device dev, which will is released when the green context is destroyed."

來源 C，`cuCtxFromGreenCtx`：

> "This call does not create a new independent context and does not change the underlying context lifetime."

> "For APIs whose behavior depends on green context resources (for example, kernel launch), the operation is performed using the resources and configuration of the specified green context hCtx."

來源 D，§4.7：

> "On the other hand, a green context provisioned with N SMs during its creation can only use these specific N SMs."

> "Please note that creating a green context is much more lightweight in comparison to an MPS context, as many underlying structures are owned by the primary context and thus shared."

- ✓ green context 是一組**特定的** SM（空間分割），在建立時佈建。
- ✓ green context 不是獨立 context，它掛在 primary context 之下並共用其底層結構。

### 3.2 文件唯一一句直接談交互作用的話（本次查證的核心證據）

來源 C，Driver API「Green Contexts」總覽「On Concurrency」。現行 v13.5 文字：

> "Additionally, there are two known scenarios, where its possible for the workload to run on more SMs than was provisioned (but never less).
> On Volta+ MPS: When CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is used, the set of SMs that are used for running kernels can be scaled up to the value of SMs used for the MPS client."

實驗機對應的 12.8.0 封存版文字（12.4.0、12.9.1、13.0.0 相同）：

> "Additionally, in certain scenarios, it is possible for the workload to run on more SMs than was provisioned (but never less). The following are two scenarios which can exhibit this behavior:
> On Volta+ MPS: When CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is used, the set of SMs that are used for running kernels can be scaled up to the value of SMs used for the MPS client."

網址：`https://docs.nvidia.com/cuda/archive/12.8.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html`（現行版去掉 `archive/12.8.0/`）

- ✓ 文件承認：在 MPS 且有設百分比時，green context 的 SM 佈建量**不被嚴格遵守**。
- ✓ 實際使用的 SM 數**絕不少於**佈建量（"but never less"）。
- ✓ 實際使用的 SM 數**可以放大到** MPS client 的 SM 數。
- ✗ 文件沒說「放大」是必然還是視情況，也沒說放大的條件。
- ✗ 文件沒說當佈建量**大於**百分比換算出的 client SM 數時，哪一個勝出（"never less" 字面上暗示佈建量勝出，但未明文）。

### 3.3 次級證據：NVIDIA 員工在論壇的說法

來源 G-1，論壇 316336「How to use CUDA Green Context with MPS」（2024-12）。提問者描述的現象是百分比**蓋過** green context：

> "when I enable MPS, I encounter a limitation: it seems that the ability to specify the number of SMs via Green Context is no longer available. Instead, MPS takes over, and the CUDA_MPS_ACTIVE_THREAD_PERCENTAGE environment variable appears to override the SM allocation."

回覆者 kperelygin（論壇標示為 Employee）：

> "Yes this is expected behavior - you have to specify the SM affinity through either MPS's dynamic active thread percentage or through the static partitioning of green contexts. If you want to maintain the static SM allocation while still taking advantage of not having the context switch between multiple processes, you can still use MPS + Green Contexts but you need to either unset or set to 100 the CUDA_MPS_ACTIVE_THREAD_PERCENTAGE variable."

網址：`https://forums.developer.nvidia.com/t/how-to-use-cuda-green-context-with-mps/316336`

來源 G-2，論壇 340569「Unaccurate # SMs when using MPS」（2025-08），回覆者 veraj（Moderator／Employee）：

> "When using the env variable CUDA_MPS_ACTIVE_THREAD_PERCENTAGE , it gets rounded down
> When using cuCtxCreate_v3 (or green contexts), it will get rounded up."

- ✓（次級）NVIDIA 員工明說：SM 親和性只能二選一——MPS 百分比**或** green context；兩者不是設計來疊加使用的。
- ✓（次級）要讓 green context 的 SM 配置生效，百分比必須不設或設 100。
- ⚠ 注意方向：該討論串的現象是「百分比蓋過 green context」，與我們量到的「green context 讓百分比失效」**方向相反**。兩者共同點只有「兩個機制同時用時，其中一個不照預期生效」。

來源 G-3，論壇 335100（2025-06，問 green context 與 MPS 的交互）：無任何回覆，無資訊。
來源 G-4，論壇 377440（2026-07）：與 MPS 無關，談的是 primary context 的 kernel 會跑到 green context 的 SM 上；回覆者非 NVIDIA 員工，不採用為證據。

### 3.4 Release notes

來源 F：只找到兩筆與 green context 相關的函式庫問題（cuBLAS 偵測不到 green context 的 SM 數；cuSOLVER 在 green context 內 hang），**沒有**任何提到 green context 與 MPS 百分比的條目。

- ✗ Release notes 未提兩者交互（僅搜尋現行累積版與 12.9.1，未逐版讀 12.4–12.8）。

## 4. 問題三：百分比是否只套用 primary context、SM 分割的優先順序

- ✗ **查無**任何來源說百分比「只套用於 primary context」。MPS 文件的用語是 "All the client CUDA contexts created within the client process will observe the new limit."（對所有 client CUDA context），但沒有定義 green context 是否屬於此類。
- ◐ green context 不是獨立 context（3.1），而百分比是在行程啟動或 context 建立時定下的；因此 green context 沒有自己的「百分比讀取時點」，它繼承的是 primary context 所屬 client 的狀態。這是由 3.1 與 2.2 兩段拼出的推論，文件沒有這樣寫。
- ◐ 優先順序：依 3.2 的 "but never less"，佈建量是**下限**；依同一句 "can be scaled up to the value of SMs used for the MPS client"，client 的 SM 數是放大的**目標**。字面上讀起來是「實際 SM 數 ≥ green context 佈建量，且可能等於 client 的 SM 數」。文件沒有把它寫成一條優先規則。
- ✗ `cuDeviceGetDevResource` 在 MPS 百分比下回傳整張卡的 SM 還是 client 份額：文件只寫 "Get the type resources available to the device."，未說明。（對照：Programming Guide 對 MIG 有明文 "the SM resources available for partitioning would be the resources of the given MIG instance"，對 MPS 百分比則沒有對應句子。）
- ✓ 靜態分割模式下百分比整個被忽略（來源 A，「Limitations of Static SM Partitioning」："When static partitioning mode is enabled, dynamic resource provisioning will be ignored, this includes but not limited to MPS active thread percentage and per-context device multiprocessor partitioning."）。此模式依 Programming Guide 為 CUDA 13.1 起才有，與 570／12.8 的實驗機應無關，但若 daemon 以 `-S` 啟動就會落入此情況，值得排除。

## 5. 對我們量測結果的解讀（哪些有文件支持、哪些沒有）

量測：green context 內執行時，10% 與 90% 速度相同；不用 green context 時百分比有效。

| 候選解釋 | 內容 | 文件支持程度 |
|---|---|---|
| H1 佈建量是下限 | green context 佈建了 N 個 SM，10%（A40 約 8 個 SM）無法把它壓到 N 以下，所以 10% 不變慢 | ◐ 與 "but never less" 一致；但只解釋低百分比這一側 |
| H2 高百分比未放大，或放大了但工作負載吃不到 | 90% 時文件說「can be scaled up」到 client 的 SM 數；若真的放大，90% 應比 10% 快，除非負載在 N 個 SM 以上已不受 SM 數限制 | ✗ 文件未說放大是否必然；需實測 |
| H3 green context 完全繞過百分比 | kernel 一律只在佈建的 N 個 SM 上跑，百分比不參與 | ✗ 無文件支持；且與 3.2 的 "scaled up" 及論壇 316336 的現象相反 |
| H4 百分比其實生效在別處 | 例如只影響 primary context 的排程配額，green context 的 kernel 走另一條路徑 | ✗ 查無 |

誠實的結論：**文件能支持的只有 H1 這一半**。10% 與 90% 完全同速這件事，文件給不出明文答案；H2 與 H3 要靠實驗區分。論文若要寫原因，目前只能寫到「NVIDIA 文件載明 green context 在 MPS 百分比下實際 SM 數不少於佈建量，且 NVIDIA 人員表示兩種機制應擇一使用」，不能寫成「green context 會繞過 MPS 百分比」這種機制性斷言。

## 6. 建議的判別實驗（僅提案，未執行）

共同前提：主機安靜；確認 daemon 不是以 `-S` 啟動；確認 daemon 端百分比為 100（`get_default_active_thread_percentage`），避免 daemon 端較低值蓋過 client 端；每個條件都同時做「無 green context」對照組以證明百分比當下確實生效。

### 實驗一：讀回 SM 數（不需跑負載，最便宜）

在 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` = 10／50／90／未設 四種條件下，同一支程式印出：

1. `cudaDevAttrMultiProcessorCount`（或 `cuDeviceGetAttribute` 的 `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`）
2. `cuDeviceGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM)` 的 `sm.smCount`
3. `cuCtxGetDevResource`（primary context）的 `sm.smCount`
4. `cuDevSmResourceSplitByCount` 切出來的各組 `smCount`
5. `cuGreenCtxGetDevResource` 的 `sm.smCount`

判讀：
- 若 2 隨百分比縮小（例如 10% 時為 8）→ green context 是從 client 份額裡切的，百分比其實有參與，速度相同另有原因（負載不受 SM 數限制）。
- 若 1 隨百分比變、但 2／5 恆為整張卡的 84 或固定佈建量 → green context 的資源描述與百分比無關，支持 H1／H3。

### 實驗二：以實際落點的 SM 編號判別 H1／H2／H3

用一個 SM 數敏感的 kernel（block 數遠大於 SM 數、純計算、每個 block 以內嵌組語 `%smid` 讀取所在 SM 編號並用 `atomicOr` 寫入位元圖），統計「實際用到幾個不同的 SM」並量 wall-clock。矩陣：

| green context 佈建量 | 百分比 10%（約 8 SM） | 百分比 50%（約 42 SM） | 百分比 90%（約 75 SM） | 未設 |
|---|---|---|---|---|
| 小（例如 8 SM） | | | | |
| 中（例如 40 SM） | | | | |
| 無 green context（對照） | | | | |

判讀：
- 實際 SM 數恆等於佈建量、不隨百分比變 → H3（完全繞過；與文件 "scaled up" 不符，值得回報 NVIDIA）。
- 實際 SM 數 = max(佈建量, client SM 數) → 與文件 3.2 完全一致（H1＋放大成立）；此時原量測中 10% 與 90% 同速代表原負載對 SM 數不敏感。
- 實際 SM 數 = client SM 數（連佈建量較大時也被壓低）→ 與論壇 316336 一致、與文件 "never less" 矛盾。

補充變體（選做）：開啟 `CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING=1`，分別在「primary context 建立之前」與「primary context 建立之後、`cuGreenCtxCreate` 之前」於行程內改設百分比。依 2.2 的文件，後者不應影響已存在的 primary context；若 green context 的實際 SM 數仍跟著變，表示 green context 建立時另有一次讀取。

## 7. 來源網址

- A. https://docs.nvidia.com/deploy/mps/when-to-use-mps.html （Dynamic Execution Resource Provisioning；Static SM Partitioning）
- A. https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html （CUDA_MPS_ACTIVE_THREAD_PERCENTAGE；CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING）
- A. https://docs.nvidia.com/deploy/mps/mpsv2-interface.html （nvidia-cuda-mps-control 指令）
- B. 本機 `/usr/share/man/man1/nvidia-cuda-mps-control.1.gz`
- C. https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html
- C. https://docs.nvidia.com/cuda/archive/12.8.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html
- D. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html （Green Contexts versus MIG or MPS）
- E. https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/feature-survey.html （§3.5.2.1）
- F. https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html ；https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html
- G. https://forums.developer.nvidia.com/t/how-to-use-cuda-green-context-with-mps/316336
- G. https://forums.developer.nvidia.com/t/unaccurate-sms-when-using-mps/340569
- G. https://forums.developer.nvidia.com/t/interaction-between-green-contexts-mps-and-gpu-resource-allocation-for-parallel-kernel-execution/335100 （無回覆）
- G. https://forums.developer.nvidia.com/t/green-context-sm-provisioning-vs-the-primary-context/377440 （未採用）

---

## 8. 實測（Opus 接手分析，11-27 16:55 記錄）

> 量測：`external_1127/mpspct/run_pct.sh`（第二張卡，16:48:38–16:54:31，10 個行程各一個條件；百分比只用客戶端環境變數，未下任何 daemon 指令）。原始輸出 `external_1127/mpspct/out/PCT_*.json`、`run_pct.log`；彙整腳本 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/opus_card2/an_pct.py`。
> 探針：同一行程先讀各 API 的 SM 數，再在 primary 與 green context（`SplitByCount` 切出的前 8／16／40／64 個 SM）內各量兩種工作：4096² 矩陣乘法（mm，對 SM 數敏感）與逐元素運算（el，頻寬受限）。每格 2 次×2 秒；r1、r2 為兩個獨立行程。

### 8.1 讀回的 SM 數（✓，r1、r2 完全相同）

| 百分比 | 裝置屬性 SM 數 | `cuDeviceGetDevResource` | green context 能否建立（8／16／40／64） | green context 內的裝置屬性 |
|---|---|---|---|---|
| 未設 | 84 | 84 | 全部可以 | 84 |
| 10% | 8 | **8** | 8 可以；16、40、64 → `split` 回 **915** | 8 |
| 50% | 42 | **42** | 8、16、40 可以；64 → 915 | 42 |
| 90% | 74 | **74** | 全部可以 | 74 |
| 10%＋PER_CTX（啟動時設） | 8 | 8 | 同 10% | 8 |
| PER_CTX，primary 建好後才在行程內設 10% | 84 | 84 | 全部可以 | 84 |

- ✓ 百分比會讓 `cuDeviceGetDevResource` 只回傳 client 的份額。所以 green context 是從「client 份額」裡切的，佈建量大於份額時根本建不出來（915）。第 4 節的 ✗（「整張卡還是 client 份額」）在本機（驅動 570.211.01）已有答案：是 client 份額。
- ✓ 行程啟動後才改環境變數無效（最後一列）：與 2.2 的文件一致；green context 建立時沒有另外讀一次。

### 8.2 吞吐量（mm，每秒次數；括號＝同一 context 在「未設」時的倍數）

| 條件 | primary | gc8 | gc16 | gc40 | gc64 |
|---|---|---|---|---|---|
| 未設（兩次平均） | 157 | 20.2 | 40.2 | 96.6 | 141 |
| 10%（r1／r2） | 16.9／16.9 | 16.9／16.8 | 建不出 | 建不出 | 建不出 |
| 50% | 81.9／80.0 | **81.6／79.7（×4.0）** | 81.3／79.5（×2.0） | 81.0／79.4（×0.83） | 建不出 |
| 90% | 153.3／151.7 | **152.7／151.3（×7.5）** | 152.7／151.3（×3.8） | 152.3／151.1（×1.6） | 152.2／151.0（×1.08） |

- ✓ 有設百分比時，**不論 green context 佈建多少，吞吐都等於 primary 在該百分比下的吞吐**（50%：79–82；90%：151–153），佈建 8 個 SM 的 green context 跑得和 74 個 SM 一樣快。el 工作同樣如此（gc8 從 400 升到 702–706）。
- ✓ 沒設百分比時，green context 嚴格照佈建量（mm 20→40→97→141，大致與 8:16:40:64 成比例）。

### 8.3 三種解釋的判定

| 解釋 | 判定 |
|---|---|
| 「green context 的 SM 數是下限、百分比往上放大」 | **成立，而且更強**：只要設了百分比，green context 實際用的 SM 就**放大到 client 的份額**（文件 3.2 的 "can be scaled up to the value of SMs used for the MPS client" ✓），佈建量本身也不得超過份額（超過即 915）。「下限」這半句在這裡測不到：佈建量 > 份額的情形根本建不出來 |
| 「green context 繞過百分比」 | **否定** ✓：green context 內的速度完全跟著百分比走（10%＝16.9、50%＝81、90%＝152） |
| 「百分比勝出」 | 就 SM **數量**而言成立 ✓：實際可用量＝百分比的份額，與佈建量無關；這也和論壇 316336 的現象（百分比蓋過 green context）一致 |

- ◐ 推論：設了百分比之後，green context 已經**不再是空間隔離**（它會用到佈建範圍以外的 SM）。是哪幾個 SM 沒有量（✗，未做 `%smid` 探針）；若會跑進實體層的前 48 個 SM，就表示「百分比＋green context」的組合會破壞實體層的隔離。
- 結論的寫法建議：「在 MPS 下設定 active-thread percentage 時，green context 的可建立大小以該 client 的份額為上限，且其 kernel 實際使用的 SM 數擴大到該份額；兩者無法疊加使用」——數量面 ✓，空間面 ◐。

### 8.4 兩筆舊紀錄互相矛盾的原因（✓，可解開）

舊量測 `chainMudiMps`（11-26，static:32＝每個工作者先切前 32 個再用剩下的 52 個）的工作者重啟紀錄 `results/slotgc_1121/ctl/MPS0_static_d*/rlog_*`：

- 訓練拿 10%（MPS0_static_d90）：`spawn gen 0 pct 10` 之後就沒有任何紀錄，0 步。✓
- 推論拿 10%（MPS0_static_d10）：`spawn gen 1 pct 10` → **`shadow gen 1 ended rc 1 before handover`**，於是原本 100% 的舊行程（gen 0）繼續服務，延遲 p50 24.4 ms；不切 green context 時推論拿 10% 是 p50 146.7 ms。✓
- 機制（✓ 本次量到＋◐ 套到舊程式）：10% 時可切的資源只有 8 個 SM，「切 32 個」失敗（915），新行程直接結束。推論有舊行程可退回，所以看起來像是「百分比沒效果、10% 與 90% 一樣」；訓練沒有舊行程可退回，所以是「0 步」。**兩筆紀錄講的是同一個現象**：在 green context 下設低百分比時，行程起不來。「10% 與 90% 相同」若是指推論延遲，它反映的是退回 100% 的舊行程，不是 10% 的效果。
- 因此 07_對照說明 D-11 那句可改成：「green context 的大小受 MPS 百分比的份額限制，份額小於佈建量時無法建立；份額大時 green context 會被放大到整個份額」——待使用者確認。

### 8.5 當時的主機與另一張卡（是否受 CPU 擠壓）

- 第一張卡：`chainGPUColoCmpN` 的 GEn_S_r1（16:41:58 開始、890 秒、24 個作業）在跑 ✓。主機 sar：16:50:01 runq-sz 4、ldavg-1 5.6 ✓（16:40:06 為 11／20.7）。
- 判定：本實驗量的是 GPU 吞吐的**比例**；r1、r2 兩次的差 ≤3%（primary 未設 160.5 對 153.8 是最大的差），所有結論都靠 5–7 倍的差異，不受這種程度的干擾影響。SM 數讀回值是 API 回傳值，與負載無關。全部可信 ✓。
