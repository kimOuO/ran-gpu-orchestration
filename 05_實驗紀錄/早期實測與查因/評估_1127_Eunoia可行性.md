# 評估：Eunoia 能否當第一層（保留多少運算單元給實體層）的對照

> 建立：2026-11-27。對應決策 P53。**只做研究與判斷：沒有上機、沒有啟動容器、沒有用 GPU、沒有安裝任何東西、沒有改任何既有檔案。**
> 標記：「原文」＝論文或程式庫裡讀到的事實（附英文原句與節號）；「推論」＝我的判斷；「本次讀到的範圍內未見」＝我讀的部分沒有寫，不代表不存在。

## 〇、結論（先講）

**結論選 (c)：不建議把 Eunoia 做成第一層的一列對照；放相關研究並用原文數字與我們 Weaver 的發現交代。**
另附一個**建議、待確認**的小型補測（不冠 Eunoia 名稱）：用 libsmctrl 量「AI 不配合時，讓出運算單元要多久」，半天到一天，有明確的停損點。

最關鍵的三個理由：

1. **它獨有的兩樣東西，在我們平台上一樣會消失、另一樣換掉就不是它。**
   - 預測器：原文用無線量測預測「下一個時槽要幾個運算單元」。我們的實體層是照排程檔重播，需求＝碼塊數查表，事先就知道；預測器在我們這裡退化成既有的查表（`mkplan.py`）。（推論）
   - 手段：原文賣點是「AI 程式不用改、不用配合」的 TPC 遮罩。如果像 Weaver 那樣換成 Green Context，就變成「每個時槽跟著需求走、沒有遲滯」——這一列我們昨晚已經有了（「不整形＋遲滯 15 ms」，實體層超時 0.47%），再做一次只會得到相同或更差的數字。（推論）
2. **原文太薄，撐不起一個冠名對照。** 4 頁、自稱 "early prototype"、沒有公開程式、AI 端的結果只有圖沒有數字、預測低估時怎麼辦沒寫、遮罩改了之後已送出的 kernel 怎麼處理沒寫。依 P42 的標準（核心機制都在、原情境下行為正確、有調過參數、差異交代清楚），「原情境下行為正確」這一項無從校準。
3. **它的達標標準比我們寬很多。** 原文是上行 P99 在 3 ms 內；我們是 99.9% 在 1 ms 內。照它的標準，我們 Weaver 原文參數那一輪（超時 0.51%）也算達標。數字不能互比。

但 libsmctrl 這個手段本身**值得知道**：它公開、純使用者空間、不改驅動也不改 MPS 設定、支援到 CUDA 12.8，而且正好對著我們昨晚的發現（超時 91–98% 發生在保留量調高後 50 ms 內，因為 AI 要等一步做完才讓出）。審稿人很可能問「用不需要 AI 配合的遮罩會不會就沒事」，所以建議用一個小補測回答，見第六節。

---

## 一、Eunoia 的核心機制（問題 1）

讀取範圍：arXiv 2610.15404v1 全文（PDF 轉文字，含參考文獻）；圖 2–4 只讀得到圖說與正文描述，讀不到曲線數值。

| 項目 | 內容 | 英文原句（節號） |
|---|---|---|
| 預測什麼 | 實體層**下一個時槽**要用幾個運算單元，取第 99.8 百分位而不是平均 | "The networks are trained to predict the 99.8th percentile of the next slot SM usage instead of the mean as a conservative measure for RAN safety."（§3.2） |
| 用什麼預測 | 跨基地台加總的上下行負載（PRB×層數、傳輸塊位元組與個數、活躍基地台數、上行另加 MCS 加權負載與最大單站負載），取目標時槽附近的短視窗、20 個時槽的移動平均、TDD 時槽位置、基地台組態 | "Each slot's inputs are normalized cell-aggregated DL and UL load metrics: PRB×layers, transport-block bytes and count, the number of active cells, and for UL also the MCS-weighted load and the largest per-cell load. They are taken over a short window of slots around the target slot, together with their 20-slot running means, the TDD slot position, and the cell configuration"（§3.2） |
| 為什麼能預測 | 這些量在 GPU kernel 送出之前就看得到 | "All of these are observable at slot-level granularity from the O-DU through standard interfaces such as FAPI [21], and they are known before the corresponding GPU kernels launch."（§1） |
| 預測器長相 | 4 個多層感知器取平均，各 3 層隱藏層、每層 128 個 ReLU；用 C 寫、跑在 CPU；訓練一次套到所有情境 | "It is an ensemble of four multi-layer perceptrons (3 hidden layers of 128 ReLU units each), whose predictions are averaged."；"Inference is implemented in C on the CPU"（§3.2） |
| 訓練標籤 | 用 Nsight Systems 離線量每個時槽的運算單元用量 | "The training labels are per-slot SM usage measured with Nsight Systems on emulated, but fully realistic, workloads."（§3.2） |
| 多久決定一次 | 每個時槽 | "dynamically manages the hardware SM partition between the latency-sensitive RAN process and the AI application, with per-slot time granularity and per-TPC GPU spatial granularity."（§3.3） |
| 用什麼手段 | libsmctrl 的 TPC 遮罩，在 kernel 送出時限制它能用哪些運算單元；1 個 TPC＝2 個運算單元 | "The SM Allocator converts the SM prediction into TPC mask indexes, and then applies these indexes accessibility through libsmctrl [2]. The TPC mask limits the accessible GPU SMs of a kernel launch at run time."（§3.3） |
| 切換對象 | 實體層行程與 AI 行程**各一個遮罩**，兩邊都由分配器設定 | "The SM Allocator controls the GPU SM accessibility for both the RAN process and the AI application, through their individual TPC masks."（§3.3） |
| 控制開銷 | 三個模組合計不到 27 µs | "The total latency of Eunoia is less than 27 µs in different multi-cell cases"（§4.3，表 2） |

**「application-transparent」具體指什麼：**

- 定義（原文）："Transparency: it should not require modifications to RAN or AI application code, and should instead infer GPU resource demands and priorities through existing or lightweight interfaces."（§1）
- 實體層這一側（原文）："Eunoia is transparent to the RAN: it reads real-time RAN metrics through the RIC and uses them to infer the DU's SM demand without modifying RAN code."（§1）
- AI 這一側：遮罩由外部套上，AI 程式碼不用改（§3.3："The SM Allocator should be transparent to both the RAN stack and AI applications for practicality."）。但原文自己承認 AI 側的透明還沒做完："Extending transparency to the AI side remains an open challenge: when multiple AI models share the GPU, with varying levels of priority with respect to the RAN, the framework must decide how to prioritize among them and through what interface those models should express their requirements."（§1）
- 所以答案是：**AI 行程不必改程式、也不必主動配合切換**；遮罩是在它送出每個 kernel 時由函式庫改掉的。這和我們的做法（AI 行程自己在步與步之間切 Green Context）是最大的差別。
- 原文對 Green Context 的評語："However, they require modifications to each application code, which makes them difficult to use in a heterogeneous AI-RAN application environment."（§1）；對 Weaver："it uses Green Context as GPU sharing mechanism, only considers RAN LDPC decoding (look-aside RAN acceleration) on the GPU and does not generalize to many concurrent cells."（§1）；對 YinYangRAN："reconfiguring MPS settings is not real-time (>100 ms) and requires workload fallback on CPU during the reconfiguration."（§1）

**原文沒寫的（本次讀到的範圍內未見）：**

- 遮罩改了之後，AI 已經送出、還沒跑完的 kernel 怎麼辦。
- 預測低估時的後備做法。
- libsmctrl 怎麼掛進 Aerial 與 TimelyLLM、是否同時開 MPS。
- AI 側的具體數字（圖 4(d) 的 TTFA 只有曲線）。

## 二、libsmctrl／TPC 遮罩在我們平台能不能用（問題 2）

讀取範圍：libsmctrl 公開程式庫 `master` 與 `ecrts25-ae` 兩個分支的 `README.md`、`libsmctrl.h`、`libsmctrl.c`（部分）、`nvtaskset.c`（部分）、`Makefile`；ECRTS 2025 論文摘要、§4 的小節標題與各 Pitfall、§5 全文、§6 開頭；RTAS 2023 論文只用關鍵字查過。**沒有在我們的機器上編譯或執行。**

| 問題 | 答案 | 依據 |
|---|---|---|
| 要改驅動嗎 | **不用** | ECRTS 2025 摘要："Our tool, called nvtaskset, supports composable systems by not requiring task, driver, or hardware modifications." |
| 要核心模組嗎 | 用 TPC 清單指定遮罩**不用**；只有想用 GPC 當單位、或查 TPC 與 GPC 的對應時才要 `nvdebug` | ECRTS 2025 §5.1："Partitions can also be specified in terms of GPCs instead of TPCs (if nvdebug is loaded)"；`libsmctrl.h`："Note that the `nvdebug` module must be loaded to use this function."（指 `libsmctrl_get_gpc_info`） |
| 要 root 嗎 | 不裝到系統目錄就不用：用 `LD_LIBRARY_PATH` 指到自己編出來的那份即可。`make install` 才會用 `sudo` | README："Or, if you do not want to modify any system-wide state, and only want `libsmctrl` loaded as part of anything run from this console: `make libcuda.so.1`／`export LD_LIBRARY_PATH=$(pwd)`" |
| 怎麼做到不改程式 | 編一個假的 `libcuda.so.1` 包住真的，載入時註冊一個回呼，在每個 kernel 上傳到 GPU 前改它的 TPC 遮罩欄位 | ECRTS 2025 §5.2："we make nvtaskset fully transparent to a task by tricking the loader into loading the libsmctrl library before loading CUDA."；"libsmctrl implements partitioning by modifying the TMD for each kernel immediately before it is uploaded to the GPU." |
| 能從別的行程即時改嗎 | 能。每個行程開一塊共享記憶體放遮罩，外部寫入後，下一次送 kernel 就生效 | ECRTS 2025 §5.2："nvtaskset supports dynamic partition changes by exposing a shared-memory region from each CUDA-using task that contains the current partition setting. Changes to this setting … are automatically detected and applied to subsequent kernel launches by our callback" |
| 能和 MPS 並用嗎 | 能，而且**跨行程共用時必須有 MPS**。沿用現有的 MPS，不需要改它的設定 | ECRTS 2025 §5.2："nvtaskset uses MPS to allow tasks to co-run, uses parts of libsmctrl to enforce partitioning"；"Tasks dispatch kernels the same with and without MPS – by inserting launch commands into their channel queues. This allows libsmctrl to be used with MPS."；"subsequently launched CUDA tasks will automatically connect to this MPS server" |
| 會動到 MPS 設定嗎 | MPS 常駐程式不動。包裝函式庫會在**用戶端行程自己的環境變數**設 `CUDA_DEVICE_MAX_CONNECTIONS=8`（已有值就不蓋）；若 MPS 沒在跑，`nvtaskset` 會自己啟動一個——我們的 MPS 由 systemd 常駐，不會走到這一步（推論） | `libsmctrl.c` 的 `setup()`：`setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", 0)`；ECRTS 2025 註 21 |
| 支援的 CUDA／驅動 | CUDA 6.5–12.8；12.8 是在驅動 570.124.06 上測的。我們是 CUDA 12.8＋570.211.01，同一個 CUDA 版號、驅動小版本較新，**原作者沒測過這個小版本** | `ecrts25-ae` 分支 README："CUDA 6.5 through 12.8"；`libsmctrl.c` 註解："12.8 tested on 570.124.06" |
| 支援的 GPU | 運算能力 3.5–8.9；A40 是 Ampere（8.6），在範圍內。A40 有 42 個 TPC，不到 64，用 64 位元遮罩即可（推論） | README："NVIDIA GPUs from compute capability 3.5 through 8.9" |
| 虛擬機／vGPU | **本次讀到的範圍內未見**任何說明。我們的 Green Context 在這台 vGPU 上能用，但不能由此推定 TPC 遮罩也能用（推論） | — |
| 和 Green Context 的關係 | **本次讀到的範圍內未見**（兩篇 libsmctrl 論文全文檢索 "green context" 都是 0 筆）。兩者同時用在一個行程、或一邊用 Green Context 一邊用遮罩時，運算單元編號是否對得上，沒有文件可依 | — |

要直接指出的幾件事：

- **不需要改 GPU 驅動，也不需要改 MPS 設定。** 硬限制沒有被踩到。但它**需要新增一個使用者空間的函式庫**（要編譯，需 gcc 與 CUDA 標頭檔），並讓 AI 容器載入它；這算「安裝東西」，本次沒有做。
- 它靠的是 CUDA 函式庫裡**沒有公開文件的除錯回呼**（`libsmctrl.h`："Co-opts preexisting debug logic in the CUDA driver library"；RTAS 2023："an undocumented CUDA debugging callback API"）。驅動小版本一換可能失效，也可能和 PyTorch profiler 這類同樣用回呼的工具衝突（後半句是推論）。
- 已知問題（README）："Tests fail when NVIDIA MPS is enabled on Volta-generation and newer GPUs, as non-physical SM IDs are returned by `%%smid` register in this configuration"。意思是開了 MPS 之後，程式讀到的運算單元編號是假的，**很難直接驗證遮罩有沒有真的把兩邊分開**；原作者是用間接方法驗的（ECRTS 2025 註 19）。
- 明文限制（ECRTS 2025 §5.3）："Cannot affect partition changes on already-launched kernels."；"Only supports up to 15 co-running tasks."；"Is still subject to Pitfalls 1–3 of MPS."

## 三、有沒有公開程式（問題 3）

| 對象 | 有沒有 | 網址 | 授權 | 支援版本 |
|---|---|---|---|---|
| Eunoia 本身 | 原文沒有給連結；arXiv 頁面的程式欄位沒有連結；以完整標題搜尋一次沒有找到程式庫（**本次查到的範圍內未見**） | — | — | — |
| Eunoia 的預測器權重、訓練資料 | 本次讀到的範圍內未見 | — | — | — |
| libsmctrl（含 `nvtaskset`、Python 包裝 `pysmctrl`） | 有 | http://rtsrv.cs.unc.edu/cgit/cgit.cgi/libsmctrl.git （`master` 最後提交 2025-05-05；跨行程功能在 `ecrts25-ae` 分支） | 程式庫根目錄**沒有授權檔**，原始碼檔頭只有 "Copyright 2022-2025 Joshua Bakita"；README 要求引用論文（"Please cite this paper in any work which leverages our library."）。授權條款本次讀到的範圍內未見 | CUDA 6.5–12.8、x86_64 與 Jetson aarch64、運算能力 3.5–8.9 |
| nvdebug（核心模組，我們用不到） | 有 | http://rtsrv.cs.unc.edu/cgit/cgit.cgi/nvdebug.git | 未查 | 未查 |
| ECRTS 2025 的重現說明 | 有 | https://www.cs.unc.edu/~jbakita/ecrts25-ae/ | — | 原實驗：A100、CUDA 12.4、驅動 550.78 |

注意：授權不明這一點，如果要把 libsmctrl 的程式放進我們的公開程式，需要先問作者；只是拿來量測並在論文引用則沒有問題（推論）。

## 四、換成 Green Context 還剩什麼（問題 4）

### 4.1 逐項拆開

| Eunoia 的組成 | 在我們平台上 | 還是它獨有的嗎 |
|---|---|---|
| 讀無線量測（dApp＋共享記憶體） | 我們沒有 MAC 與 FAPI；實體層照排程檔重播，每個時槽的碼塊數事先寫在檔裡 | 否。等於我們既有的「已知前瞻」（`resv.py` 的 `look`） |
| 預測下一時槽的運算單元需求（第 99.8 百分位） | 我們的需求＝碼塊數→保留級距的查表（`mkplan.py`，單獨解碼 p99 ≤ 600 µs）。輸入已知、對應是確定的，**沒有東西需要預測** | 否。可以離線照做一個 4×(128,128,128) 的集成（見 4.2），但輸出會貼著查表，多出來的只是「取高百分位」的安全邊際 |
| 分配器：預測值換成遮罩 | 換成五個級距 16／24／32／48／64 的其中一個 | 否。原文沒有目標函數，也沒有遲滯——就是「預測多少給多少，剩下全給 AI」 |
| 每個時槽重新決定、沒有遲滯 | 等於 `hold` 的維持時間設成一個時槽 | 否。比 Weaver 的 15 ms 更短；我們已知越短越糟 |
| 手段：TPC 遮罩，AI 不用配合 | 換成 Green Context 就變成 AI 要在步與步之間自己切 | **是，但換掉就沒了** |
| 粒度 2 個運算單元 | 我們五個級距（8 或 16 一階） | 是，但影響小 |

結論（推論）：**換成 Green Context 之後，Eunoia 剩下的是「每時槽跟著查表走、沒有遲滯、加一點安全邊際」。這一列在機制上落在我們已有的兩列之間：**

- 「不整形＋遲滯 15 ms」：實體層超時 0.47%（評估負載）、0.222%（調整段）。
- 既有的 `hold:15`：平均保留 20.55、每秒變動 24.5 次（離線）。

把遲滯再縮到一個時槽，升階次數只會更多，而我們量到的是「超時幾乎都發生在升階後 50 ms 內」，所以預期超時 ≥ 0.47%。這個結果用現有數據就能預告，不需要再跑。

### 4.2 預測器能不能用既有資料離線做

能，但意義有限：

- 資料：排程檔（逐時槽碼塊數）＋ `out/*_ldpc.csv`（逐時槽解碼時間）＋ `smocc_1121/e1`（各級距的單獨解碼量測）。
- 做法：特徵＝目標時槽前後短視窗的碼塊數、20 個時槽移動平均、時槽在 TDD 週期裡的位置；標籤＝該時槽達標所需的最小級距；損失用分位數損失取 0.998；4 個模型取平均。約半天，只用 CPU（要照 `host-oom-guard` 的規矩加 `ulimit -v`）。
- 問題：原文的標籤是 Nsight 量到的**實際用了幾個運算單元**，輸入是多基地台、多使用者的無線量測；我們的標籤是查表、輸入只有一維碼塊數。學出來的東西就是查表本身。這樣的預測器掛 Eunoia 的名字，審稿人會說是稻草人。
- 防過擬合規則（P21）要求預測器在不同於評估流量的資料上建立——這點做得到（用調整段），但不改變上面的結論。

### 4.3 和 YinYangRAN、Weaver 相比多回答了什麼

| | 決策週期 | 依據 | 遲滯 | AI 端怎麼讓出 | 它回答的問題 |
|---|---|---|---|---|---|
| YinYangRAN | ≥ 1 秒 | 上一週期的流量直方圖→可靠度分位數估計器 | 有（換組態的代價寫進成本） | 重設 MPS（我們換成 Green Context） | 慢速、保守地選份額夠不夠 |
| Weaver | 每時槽，但降階要等 30 個時槽 | 積壓超過門檻才升；不預測 | 有 | Green Context，原文訓練端每時槽換手 | 把需求削平＋階梯遲滯夠不夠 |
| Eunoia | 每時槽，無遲滯 | 預測下一時槽需求的高百分位 | 無 | TPC 遮罩，AI 不配合 | (i) 緊跟需求、不留遲滯行不行；(ii) AI 不配合也能讓出嗎 |

- (i) 在我們平台上，Weaver 的量測已經回答了：不行，越緊跟越糟。
- (ii) 是**真正新的問題**，但只有用 libsmctrl 本身才答得出來；換成 Green Context 就答不了。

## 五、AI 一步 50–390 ms 對 Eunoia 做法的影響（問題 5）

**原文的 AI 是什麼：** 只有大型語言模型推論，沒有訓練。"We apply TimelyLLM [13] as the AI application on the AI-RAN for both the OTA and multi-cell network scenarios. TimelyLLM provides low-latency LLM service for mobile robot controlling"（§4）；空中介面情境 "uses a 70B parameter Llama model"，27 站情境 "runs the Llama-3.1-8B (AWQ-INT4) model"（§4.2）。指標是 TTFA 的中位數。

**切換時 AI 端發生什麼：** Eunoia 原文沒寫。依 libsmctrl 的文件：新遮罩只對**之後送出**的 kernel 生效（"automatically detected and applied to subsequent kernel launches"），已送出的不受影響（"Cannot affect partition changes on already-launched kernels."）。AI 行程不會停、不會被搶，只是之後的 kernel 被限制在較少的運算單元上，變慢。

**放到我們的 AI 上會怎樣（以下都是推論，依據是我們既有的量測）：**

1. **讓出的單位從「一步」變成「已送出的 kernel」**，不必等 50–390 ms。這是 libsmctrl 相對於我們現行做法的實質好處。
2. **但到不了一個時槽。** 兩個原因，都有我們自己的數據：
   - PyTorch 會把一整步的 kernel 先送進佇列（`05_實驗結果.md`：「不強制同步時掛鉤沒有用：PyTorch 把整步的 kernel 一口氣送進佇列」）。遮罩改了，佇列裡那些已經定案。同一份補測在「每層之前切換、不強制同步」時量到的反應時間是推論 3.5／36.5／42.1 ms、訓練 7.4／13.7／13.8 ms（p50／p99／最大）——這是目前最接近「只管之後送出的 kernel」的數據。libsmctrl 是逐 kernel 而不是逐層、反向傳播也管得到，可能好一些，但量級預期仍是幾毫秒到幾十毫秒。
   - 單一 kernel 就比時槽長：B11M 訓練最長 1.77 ms、推論最長 2.7 ms；B117M 有 20 ms 與 82 ms 的 kernel。就算佇列是空的，正在跑的那一個也要跑完。
3. **讓出前的那一段，實體層和 AI 是重疊的，不是隔離的。** 實體層的遮罩一放大就立刻用新的運算單元，AI 舊的 kernel 還在上面。和我們 Weaver 量到的情形是同一種，只是時間長度從「一步」縮到「佇列裡剩下的 kernel」。
4. **原文沒遇到這個問題的可能原因（推論，原文未說明）：** 它的期限是 3 ms、看的是 P99，容得下幾毫秒的重疊；我們是 1 ms、99.9%。另外預測取第 99.8 百分位，平時就多留。大型語言模型逐字產生時每個 token 都要回到 CPU，佇列不深——這一點原文沒有寫，是我的猜測。

所以對問題的直接回答：**Eunoia 的做法不要求 AI 在時槽級讓出，它靠的是遮罩對新 kernel 立即生效；但它沒有處理、也沒有討論「已送出的 kernel」這一段。我們的 AI（kernel 長、佇列深）正好落在它沒討論的地方。**

## 六、工作量與風險（問題 6）

### 方案甲：冠名對照，手段換成 Green Context（不建議）

| 項目 | 估計 |
|---|---|
| 離線預測器（4 個多層感知器、分位數損失）＋軌跡產生 | 0.5–1 天，只用 CPU |
| 沿用 `resvWv.py`／`w_dynWv.py`／`runWv.sh` 的 `traj:` 模式上機 | 校準＋正式各 1 次約 2–2.5 小時 GPU；補到 3 次再加約 4 小時 |
| 差異表與判定 | 0.5 天 |
| 合計 | 約 1.5–2 天 |

風險：結果可預告（≥ 0.47%）、與既有列重複；頂多到第 (3) 級「受啟發的對照」；容易被說成稻草人。

### 方案乙：libsmctrl 讓出時間補測（建議，待確認；不冠 Eunoia 名稱）

目的：直接量「AI 不配合、由外部改遮罩」時，從要求到 AI 真的讓出要多久；並看保留量調高後 50 ms 內的實體層超時有沒有變少。

| 步驟 | 內容 | 估計 | 停損點 |
|---|---|---|---|
| 1 | 在使用者目錄編 `libsmctrl`（`ecrts25-ae` 分支），跑它自帶的測試；確認在 A40 vGPU＋570.211.01＋MPS 下遮罩有效（開 MPS 時自帶測試會失敗，要改用間接法：兩個行程各限一半，看互相有沒有拖慢） | 2–4 小時 | 遮罩無效或回呼註冊失敗→停，寫成「此平台不可用」 |
| 2 | 確認實體層（Green Context）與 AI（TPC 遮罩）的運算單元編號對得上；對不上就改成兩邊都用遮罩（`ldpc_slot` 是我們自己的程式，可以連結 libsmctrl） | 2–4 小時 | 兩種都分不開→停 |
| 3 | 重做 11-23 那個反應時間補測（每 13.7 ms 要求切換一次），AI 端不加任何掛鉤，由外部執行緒改遮罩 | 半天 | 反應時間和「一步」同量級→停，結論是「不配合的遮罩也沒有比較快」 |
| 4（看 3 的結果再決定） | 用同一條 Weaver 軌跡（原文參數、遲滯 15 ms）跑一輪，比實體層超時 | 半天＋約 1 小時 GPU | — |

合計：前三步約 1 天；做到第 4 步約 1.5–2 天。若結果好到值得做成正式的一列（每時槽查表＋TPC 遮罩，名稱例如「逐時槽 TPC 遮罩（Eunoia 的致動方式）」），再加 2 天，總計 3–4 天，可到第 (2) 級（致動部分）＋第 (3) 級（預測部分）。

主要風險：

1. vGPU 下 TPC 遮罩是否有效，沒有任何文件可依。
2. 原作者只測到 570.124.06；回呼是未公開介面。
3. 開了 MPS 之後運算單元編號是假的，驗證要靠間接法，容易重演「以為有重疊其實沒有」那類錯誤（參考我們 11-21 的更正）。
4. AI 容器要載入包裝函式庫；`nvtaskset -p` 靠 `/proc/<pid>/fd` 找共享記憶體，跨容器要能看到對方的行程。可改成在工作者行程裡自己開一條執行緒呼叫 `libsmctrl_set_global_mask`（但那樣就不算「不改程式」，要在差異表寫明）。
5. 需要新增函式庫——**不改驅動、不改 MPS 設定**，但屬於「安裝東西」，要使用者同意。
6. 授權條款不明。

## 七、結論與論文裡怎麼交代（問題 7）

**(c) 不值得做成冠名對照。** 理由見開頭三點。

論文裡可以這樣寫（建議，待確認）：

1. **相關研究**：Eunoia 以無線量測預測下一時槽的運算單元需求，用 TPC 遮罩逐時槽重新劃分，不需修改應用程式；評估對象是實體層與大型語言模型推論共用，達標標準是上行 P99 低於 3 ms。可引的原文數字：靜態切分 108／24 與 52／80（132 個運算單元）；不管理時 "the RAN simply stalls at 120 seconds"；控制開銷 "less than 27 µs"；自述 "it remains an early prototype"。
2. **為什麼沒有列入比較**（三句話）：
   - 沒有公開程式與預測器；預測器的輸入（多基地台無線量測）與標籤（Nsight 量測）在我們的平台上不存在，我們的實體層需求由排程檔查表即可得知。
   - 它的決策規則（每時槽跟隨需求、無遲滯）是我們已量測的階梯遲滯規則在遲滯趨近零時的特例；我們量到遲滯 15 ms 時實體層超時 0.47–0.51%，超時的 91–98% 發生在保留量調高後 50 ms 內，拉長到 500 ms 才降到 0.07%。
   - 它的達標標準（P99、3 ms）與本文（99.9%、1 ms）不同。
3. **它自己列為未來工作的，正是本文的情境**（可直接引）："In AI-for-RAN, AI models directly drive RAN decisions in real time … the framework must therefore allocate resources to these models at the same priority as RAN processing"（§5）；以及 AI 側多模型的優先權 "remains an open challenge"（§1）。
4. 若方案乙有做：加一句「以公開的 libsmctrl 量測不需應用配合的 TPC 遮罩，AI 端讓出時間為 X ms」，把「讓出延遲是主導因素」這個發現從 Green Context 推廣到遮罩式手段（或者界定它的適用範圍）。

## 八、需要使用者決定的點（都是「建議，待確認」）

| # | 問題 | 建議 |
|---|---|---|
| E1 | Eunoia 要不要進第一層比較表 | 不進，放相關研究，照第七節交代 |
| E2 | 要不要做 libsmctrl 讓出時間補測（方案乙前三步，約 1 天，需在使用者目錄新增一個函式庫，不動驅動與 MPS） | 建議做。它回答的是審稿人最可能問的問題；而且若結果是「遮罩式手段讓得很快」，我們「讓出延遲是平台性質」的說法就要改寫，早知道比較好 |
| E3 | 若 E2 結果好，要不要擴成正式的一列（再加 2–3 天） | 看 E2 的反應時間再定；門檻建議設在「p99 反應時間 < 10 ms」 |
| E4 | 可否新增使用者空間函式庫並讓 AI 容器載入 | 需要使用者明確同意；授權不明，只做量測、不放進公開程式 |

## 九、本次實際讀了什麼

| 來源 | 讀到的範圍 |
|---|---|
| Eunoia，arXiv 2610.15404v1 | 全文與參考文獻（PDF 轉文字）；圖內曲線數值讀不到 |
| arXiv 摘要頁 | 版本（只有 v1，2026-10-11）、程式連結欄 |
| libsmctrl 程式庫 `master`、`ecrts25-ae` | 兩個分支的 `README.md`、`libsmctrl.h` 全文；`libsmctrl.c` 的檔頭、回呼函式、版本對照註解、`setup()`、MPS 偵測；`nvtaskset.c` 開頭與取得共享記憶體的函式；`Makefile` 的安裝段；提交紀錄前 15 筆 |
| Bakita & Anderson，ECRTS 2025 | 摘要、貢獻清單、§4 各 Pitfall 的標題句、§5 全文、§6 開頭；其餘未讀 |
| Bakita & Anderson，RTAS 2023 | 只用關鍵字檢索，未通讀 |
| ECRTS 2025 重現說明頁 | 由工具摘要，未逐字核對 |
| 本機 | `論文搜尋/RAN_02_2026_Eunoia.md`；`方法計畫討論/04_論文理解.md` 第 225–262 行；`06_對照演算法重現.md` 現況總表、決策表、第三部分；`05_實驗結果.md` 的 kernel 長度、反應時間補測、Weaver 量測與原因分析幾段；`results/slotgc_1121/` 的 `gctx2.py`、`resv.py`、`w_dynW.py`、`mkplan.py` 與 `yyr.py` 開頭 |

沒有做的：沒有編譯或執行 libsmctrl；沒有查 Eunoia 作者的個人頁面或向作者詢問；沒有查 TimelyLLM 原文（「大型語言模型佇列不深」是猜測）。
