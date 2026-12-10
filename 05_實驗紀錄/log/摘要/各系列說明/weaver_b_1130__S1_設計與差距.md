# Weaver 乙（執行層照原文）S1：設計、差距表、計畫

> 11-30（主機時鐘）。[8a1fe1·c39cc8]。只用 CPU，沒有碰 GPU。依 P132／P135：演算法流程與原文一致，參數從原文值換算起、S4 之後才依本環境調。
> 標記：✓＝原文原句或已實測；◐＝推論或估計；✗＝沒做或做不到。原文＝arXiv 2609.35276v1（PDF 轉文字、空白正規化）。

## 〇、結論（先講）

1. 原文執行層有 **8 個流程元素**（第一節）。現有 M0–M5 的執行器已經具備其中 4 個（✓）。另有 2 個要新做：**逐時槽切塊准入（含查表）**，以及**時槽邊界生效、提前量 0**。剩下 2 個在我們的測試床上**沒有對應物**：RAN 資料複製完成事件、HBM／主機兩層記憶體。這 2 個照實寫「不適用」。
2. **有一項需要研究者決定**：原文把非 GEMM 運算（正規化、逐元素啟動函數、GEMV）"offloads … to idle host CPU cores"，並以 "adaptive routing policy" 在 CPU 與 GPU 之間選負載較輕的一邊。我們目前全放在 GPU。第五節給三個選項，建議乙案：照原文做路由器，CPU 池限 2 核，並記錄分流比例。
3. **單一切塊伺服器＋48 個不碰 CUDA 的作業**的架構有證據支持：
   - M5d：伺服器最後才起時，9 輪 0 卡住；預設順序 12/26 卡住 ✓。
   - M5e／M5f：只有「新 client 中途加入」會凍結（27 次中 1 次，9.5 s）；不加入的對照 9 輪 0 次 ✓。
   - 乙在執行期間沒有任何新 client。剩下的風險是推論行程執行中的延遲初始化（第七節 R2）。
4. **吞吐有一個必須改的地方**：M5 的決定是「伺服器一次只做一個作業的一整步」。照這個做，lstm64 光是 16 個作業依序跑就約 16×20250×~2 ms ≈ 650 s ◐，890 s 跑不完。乙改成：ours2 放行的作業全部同時把塊送進同一個佇列，先到先准入。記憶體限制改用「預先配好的活化槽位」，這正好就是原文的准入條件 (ii)。
5. 工時估計 ◐：S2 1–1.5 天，S3 1–1.5 天，S4 0.5 天。若選乙案做 CPU 路由，再加 0.5–1 天。GPU 合計約 1.5–2 小時，全部在卡 2，等甲鏈結束才開始。

## 一、原文的執行層（逐字，附位置）

| # | 原文 | 位置 |
|---|---|---|
| E1 | "each worker pre-creates Green Context streams for all valid SM partitions during initialization. WEAVER maintains up to 16 such streams, each corresponding to a configurable fraction of the GPU's SMs and consuming approximately 20 MB of GPU memory" | 附錄 E |
| E2 | "At each slot boundary, the runtime only rebinds the next GEMM tile to the appropriate pre-created context, thereby enforcing the slot-level SM cap while reserving the remaining SMs for training … reducing context-switching overhead to below 10 µs" | 附錄 E |
| E3 | "Each Green Context is paired with a persistent kernel whose lifetime matches the context, backed by a task queue in GPU global memory. The host enqueues task descriptors (GEMM-tile coordinates, data pointers, output addresses) via mapped zerocopy memory, bypassing the kernel-launch path; a dedicated warp polls the queue head with atomic reads while the remaining warps execute the current tile." | 附錄 E |
| E4 | "WEAVER decomposes GEMMs into GEMM tiles, and admits them only when they satisfy two constraints under the current RAN-slot spare-SM budget: (i) predicted completion before the end of the current RAN slot, and (ii) required memory fits within the remaining memory/interconnect headroom." | 正文（PDF 轉文字後落在 §7.1 旁，先前筆記記為 §5）；§6.2 "admits them against each RAN slot's spare SM and bandwidth budgets" |
| E5 | "WEAVER pre-allocates GPU GEMM-tile buffers and stream state during initialization, eliminating online allocator overhead (100–300 µs under load) from the GEMM-tile admission path. Before deployment, WEAVER profiles GEMM performance across tile sizes and spare-SM budgets to build a lookup table that maps tile size × spare-SM budget to predicted completion time" | 附錄 C（GEMM-tile admission and profiling） |
| E6 | "WEAVER offloads non-GEMM training operations—layer normalization, element-wise activation functions, and GEMV—to idle host CPU cores … An adaptive routing policy tracks per-pool queue depth and a sliding-window average of completion times, and assigns each operation to the less-loaded resource at submission time." | 附錄 E |
| E7 | "WEAVER intercepts memory-copy completion events on the RAN data path and signals training dispatch via CUDA IPC events, so training GEMMs issue only after RAN decoding data is resident in"（PDF 在此換頁斷句） | 附錄 E |
| E8 | "manages GPU HBM and host DRAM as a unified dual-tier pool … RAN-priority eviction policy: when PHY memory demand spikes, it demotes training tensors to host memory immediately" | 附錄 E |
| 另 | 開銷："training control plane requires only ∼120 µs of CPU scheduling per training step"；§6.2 "the intra-site scheduler queues the GEMM tiles … and admits them" | §7.3、§6.2 |

## 二、差距表（流程；參數另列第六節）

| # | 原文流程 | 現況（M0–M5／甲） | 乙怎麼做 | 標記 |
|---|---|---|---|---|
| E1 | 每個有效 SM 分區預建一個 Green Context，最多 16 個 | M1.5a：每個實體層大小 n 一個 rem(n) context（5 階） | 改成 rem(8),rem(16),…,rem(80) 共 10 個（＝甲的 10 階；84 階＝AI 0 SM，沒有 context） | ✓ 結構已有，只改階數 |
| E2 | 時槽邊界把下一塊綁到對應的 context，切換 <10 µs | follow 模式提前 LEAD µs 換 context，舊 context 的 block 做完手上的塊就退出 | **提前量 0**：時槽邊界才換；新准入的塊送到新 context 的佇列。S3 量「換 context 到第一塊開始」的時間 | ◐ 要改 |
| E3a | 每個 context 配一個常駐 kernel，**生命期＝context** | 只有目前的 context 有常駐 kernel；換 context＝舊的退出、新的啟動 | **S3 做 A/B**。A（字面）：10 個常駐 kernel 全程都在，閒置的只輪詢。B（現況）：換 context 時重啟。M0b ✓ 量過：閒置常駐 block 若與實體層 SM 重疊，實體層 >1 ms 由 0.4% → 6.23%；rem(8) 的 block 會落在實體層升到 16 以上時要用的 SM。所以預期 A 會傷實體層 ◐，用數據決定 | ◐ 待量 |
| E3b | 任務佇列在 GPU 全域記憶體；主機用映射零複製記憶體寫入任務描述 | ✓ 已有（Ctrl／tail，在映射記憶體） | 描述改成照原文欄位：（作業槽、任務、塊範圍、context）。一次准入寫一筆 | ✓ 小改 |
| E3c | 每個 block 有一個專用 warp 以原子讀輪詢佇列頭，其餘 warp 做塊 | 另有一個常駐的觀察者 kernel，把映射記憶體轉抄到裝置記憶體；block 做完一塊才看一次 | 先保留觀察者。理由：CUTLASS 塊用滿全部 warp，抽一個 warp 出來要改 kernel 與暫存器預算 ◐。語意相同（不經 kernel 發射、不必 CPU 同步）。論文照實寫「以獨立觀察者取代專用 warp」 | ◐ 照實寫 |
| E4(i) | 准入條件：預測完成時刻早於本時槽結束 | ✗ 沒有。block 自由取塊，只在遮罩改變時於塊邊界讓出（讓出 p99 0.25–0.4 ms，可能跨進下一時槽） | **新做**：主機准入執行緒。每次准入都用查表預測「佇列中已准入的工作做完的時刻＋這批塊的時間」，早於本時槽結束才寫描述，否則等下一時槽。裝置端只做已准入的塊 | ✗→要做（核心） |
| E4(ii) | 准入條件：所需記憶體放得下（記憶體／傳輸餘裕） | 伺服器預配全部記憶體，沒有逐塊檢查 | 預配 K 個活化槽位（每種模型各自的槽位大小）。作業的一步要拿到空槽位才准入它的第一塊；傳輸餘裕只在 CPU 路由（E6）時才有意義，記 PCIe 位元組 | ✗→要做（簡單） |
| E5 | 啟動時預配塊緩衝與串流狀態；部署前量「塊大小 × 可用 SM → 完成時間」查表 | 預配 ✓；查表 ✗ | **S3 建表**：每種模型的每個任務（＝固定 CTA 塊形）× 一次准入的塊數（2 的冪分桶）× 10 個 SM 階，執行器單獨量（無實體層、無推論，符合 "Before deployment"）。查表取量測的 p99；兩維都向上取整（沿用甲對原文 "ceiling interpolation in both dimensions" 的做法） | ✗→要做 |
| E6 | 非 GEMM 運算可分流到主機 CPU，路由看兩邊的佇列深度與完成時間滑動平均 | ✗ 全在 GPU（BN、ReLU、AdamW、LSTM 閘） | **待研究者決定**（第五節） | ✗ |
| E7 | 攔截 RAN 資料路徑的複製完成事件，以 CUDA IPC 事件通知訓練派送 | 我們的實體層每時槽**沒有主機到裝置的複製**：LLR 在啟動時生成在裝置上，切片也預先建好（`ldpc_slot_hp.cpp` 的 `tv.generate()`、`get()` 快取 ✓） | 沒有可攔截的事件。等價條件＝時槽起點（排程已知），已由 E2／E4 的時槽邊界涵蓋。論文寫「測試床無每時槽複製，不適用」 | ✗ 不適用（照實寫） |
| E8 | HBM／主機兩層記憶體，實體層記憶體需求突增時把訓練張量降到主機 | 實體層記憶體固定、啟動時配完（同上 ✓），不會突增 | 不做；論文寫「實體層記憶體固定，驅逐條件不會觸發」◐ | ✗ 不適用 |
| 另 1 | 一個站點一個 FM 訓練作業 | 我們有 48 個作業，ours2 決定放行誰（P32／P132） | **本文延伸**：所有放行作業的就緒塊進同一個先到先准入的佇列（原文 §6.2 "queues the GEMM tiles … and admits them"）；ours2 原樣用 go／pause 檔 | 延伸（寫明） |
| 另 2 | 站點間（AIR、MLR、微批延後、PP+DP） | 單卡不適用（甲已註明） | 不變 | 不適用 |
| 另 3 | 原文沒有推論 | 推論是 PyTorch MPS client（優先序 0），用 rem context，發射當下選階（甲） | 不變；論文寫明「推論不經 Weaver 執行層」。查表沒有考慮推論搶 SM ◐（R3） | 寫明 |

## 三、架構

```
啟動順序（解決 M5d 的「啟動卡住」）：
 1 實體層容器（ldpc_slot_hp --smset 8..84，MPS 0）→ 等 .prio 檔出現（context 與串流已建）
 2 推論容器（w_v9.py --role infer，PyTorch，MPS 0）→ 暖機涵蓋所有 context 與所有批量 → 寫 ready 檔
 3 切塊伺服器容器（persist16，MPS 1，--user 1000）→ 10 個 rem context、預配全部記憶體、觀察者起來 → 寫 ready 檔
 4 作業主機行程（jobhost_v9.py，不 import torch、不碰 CUDA；48 個作業狀態機）
 5 ctl_v8.py（原檔原樣，ours2）
 T0 之前四個 ready 都要到，否則整輪中止（不強制停止任何容器）
執行期間沒有新的 CUDA client（M5e／M5f 的凍結條件不會出現）。

伺服器（persist16.cu，由 persist15 複製）
 ├ 10 個 rem(n) context（E1）＋各自的常駐 kernel（E3a：A／B 兩模式）＋觀察者
 ├ 任務佇列：映射記憶體的描述環（E3b）
 ├ 主機准入執行緒（固定一個核）：
 │    每 0.5 ms 時槽：可用 SM＝84 − 軌跡[時槽]（提前量 0）；context＝rem(軌跡[時槽])
 │    依序拿就緒任務的塊 → 查表預測完成時刻 → 早於時槽結束且活化槽位有空 → 寫描述；否則等下一時槽（E4）
 │    相依：任務 k 的塊要等它依賴的任務做完才算就緒（沿用 M3 的 dep 機制）
 ├ 每個作業一份：參數、梯度、AdamW m/v（lr 1e-5、wd 0.01＝w_v8 的設定）、BN 統計量
 ├ 活化槽位：beam K_b 個、lstm64 K_l 個、qoe K_q 個（E4(ii)），合計 ≤ 甲的記憶體上限 36,394 MiB − 推論高水位
 └ 紀錄：每塊的（准入時刻、開始、結束、SM 階、預測時間）→ 跨進下一時槽的比例、預測誤差、換 context 時間

作業主機（jobhost_v9.py）：每個作業照 w_v8.py 的檔案協定（go_／pause_／prog_／done_），
 放行後把「做一步」請求寫進 /dev/shm；暫停只在步與步之間（與甲相同）；寫出與 w_v8 同欄位的 job_*.json
 （steps、start、end、ms_per_step、pauses…），讓 RESV2 摘要與 pick 工具不用改。
```

- 執行期間仍然存在、會碰 GPU 的只有三個行程：實體層、推論、伺服器 ✓（與 M5d 9/9 不卡的順序相同）。
- ours2 的對應：控制器一行都不改。go＝作業主機開始送它的步；pause＝送完手上這步就停；記憶體閘照舊運作，只是作業不再自己配記憶體。表 `tab_W2v8_c16.json` 是在甲的步間讓出條件下量的，S4 先照用（參數起點），重量排在 S4 之後由研究者決定。
- 軌跡：用 `weaver_shape_v8.py shape … --lutsrc e8 --lead 0 --tag e8_oL0` 產生新檔（CPU，工具本身拒絕覆寫）。實體層排程應與 e8_o 相同，S3 會比對。

## 四、lstm64／QoE 執行器任務（S2）

**模型（照 w_v8.py `build()` ✓）**
- lstm64：`nn.LSTM(2, 64, 2, batch_first=True)`＋`Linear(64,1)`。輸入 (64,30,2)，MSE。
- qoe：Q150＝`nn.LSTM(2,150,3)`＋`Linear(150,2)`。輸入 (64,10,2)，MSE。
- 兩者都用 AdamW lr 1e-5，批次 64。每步用同一批常駐資料（與甲相同，每步不做主機到裝置的複製）。

**做法**：一層 LSTM 的整段時間做成一個任務，**依批次切塊**。
- LSTM 的不同樣本列彼此獨立，所以每塊負責 8 列、跑完全部時間步，塊與塊之間不用同步（不需要塊間屏障，也沒有常駐 block 互等的死結風險）。
- 每個時間步：閘 GEMM（8 × 4H × (in+H)，FP32 SIMT）＋逐元素閘運算，融合在同一塊裡。lstm64 的 W_hh（64 KB）放共享記憶體；Q150 的 W_hh（360 KB）放不進，改從 L2 讀。
- 前向存下每步的閘與 c，供反向使用。
- 反向＝每塊各自做 BPTT，dW 寫到每塊自己的部分和，再接一個固定順序的加總任務（結果可重現）。層與層依序（上層反向全部做完，才做下層）。
- 頭（Linear＋MSE 前向反向）一個任務；AdamW 沿用 m3_aux 的任務。

**每步任務數與估計 ◐**

| | 任務數 | 一塊長度 | 一步時間 | PyTorch 基準 |
|---|---|---|---|---|
| lstm64 | 約 2 層 × (前向 1＋反向 1＋加總 1)＋頭 2＋AdamW 1 ≈ 9 | 前向約 0.1 ms，反向約 0.2 ms | 約 1–2 ms | L0 1.35 ms/步（68 SM）✓ |
| qoe | 約 3 × 3＋3 ≈ 12 | 前向約 0.1 ms | 約 1–2 ms | — |

- 所有塊都應 < 0.4 ms，放得進 0.5 ms 時槽 ◐。
- 這樣切算不算原文的 "GEMM tile"：它是每個時間步 GEMM 在 M（批次）維的切塊，再沿時間融合 ◐。論文照實寫。

**數值等價測試（同 M2／M3 的判準）**
- `lq_ref.py gen`（CPU）：`torch.manual_seed(0)` 建模型（類別定義從 w_v8 原樣複製）；資料用 Generator seed 1；存初始參數、x、y 與 FP64 真值梯度。`gpu` 模式在 GPU 上取 PyTorch 原版（預設 cuDNN、預設 TF32 旗標）的梯度。
- 判準：每個參數張量的梯度都要滿足「執行器對 FP64 的最大相對誤差 ≤ 2 × PyTorch GPU 的誤差 + 1e-6」。另外檢查損失。lstm64 有 10 個張量，qoe 有 14 個。
- 資訊項（不判定）：一步 AdamW 之後的參數、連續 50 步的損失軌跡對 PyTorch GPU 的相對差。
- 隔離：2 個作業同種子，損失要逐步相同；不同種子要不同（同 M5a）。

**速度**：同 SM 數的 Green Context 下，執行器每步時間 ÷ PyTorch L0（`l0_time.py` 的作法），在 16／40／64（＝68／44／20 SM）三階量。建議門檻 ≥ 0.75（同 M3），未達則照實報告，由研究者決定。每塊最長 ≤ 0.4 ms。

## 五、需要研究者決定：非 GEMM 運算分流到 CPU（E6）

| 選項 | 內容 | 流程一致性 | 風險／代價 |
|---|---|---|---|
| 甲 | 全放 GPU（現況） | ✗ 少一個原文元素 | 最簡單；論文寫差距 |
| **乙（建議）** | 照原文做路由器：每個非 GEMM 任務（BN、ReLU、LSTM 逐元素閘無法拆出時除外、AdamW、GEMV）在送出時比較「CPU 池：佇列深度 ×完成時間滑動平均」與「GPU 池：同樣算法」，選較小的一邊。CPU 路徑：裝置到主機複製 → 計算 → 主機到裝置複製（用複製引擎，不佔 SM）。CPU 池固定 2 核 | ✓ 流程照原文；佇列深度、滑動視窗長度是參數 | 預期大多走 GPU ◐（beam BN 一次 100 MB，CPU 約 10 ms 以上）。只有 84 階（AI 0 SM）時 GPU 佇列卡住，才可能分到 CPU。**主機忙會抬高實體層延遲**（記憶檔：11-19 的 0.14% 超時就是主機忙造成的）→ 要 S3 A/B 驗。+0.5–1 天 |
| 丙 | 做路由器但預設關，只做消融 | ◐ | 介於兩者之間 |

LSTM 的閘運算已融合在 GEMM 塊裡。若要分流，就得把它拆成「GEMM 塊＋CPU 逐元素」，每個時間步來回一次 PCIe（lstm64 一步 30×2×2 次）◐。所以 LSTM 的融合閘不列入分流（照實寫）。

## 六、參數起點（原文值換算；S4 後才調）

| 參數 | 起點 | 出處 |
|---|---|---|
| SM 階／預建 context 數 | rem(8)…rem(80)，10 個（≤16） | 原文 "up to 16"；甲的階 |
| 時槽長 | 0.5 ms（軌跡格點，30 kHz SCS） | 甲 ✓ |
| 提前量 | 0 | P132／P135（原文在時槽邊界生效） |
| 准入條件 (i) 的餘裕 | 0（預測完成 ≤ 時槽結束） | 原文字面 |
| 查表的值 | 單獨量測的 p99 | 本文選擇（比照原文實體層表用 p99）◐ |
| 查表維度 | 任務 × 塊數（2 的冪）× 10 階；兩維向上取整 | 原文 "tile size × spare-SM budget"；甲的取整法 |
| 活化槽位 K | beam 依記憶體上限算（◐ 約 8–12）；lstm64／qoe 各 16 | E4(ii)；甲的記憶體上限 |
| 精度 | TF32 卷積、LSTM 用 FP32 | P93；PyTorch 原版判準 |
| 批次切塊列數 | 8 | 本文選擇 |
| CPU 池（若選乙） | 2 核，滑動視窗 32 次 | 本文選擇 |

## 七、風險

| # | 風險 | 處理 |
|---|---|---|
| R1 | 常駐模式 A 傷實體層（M0b ✓ 前例） | S3 先做 60 s A/B；A 不過就用 B，照實寫 |
| R2 | 推論行程在執行中做延遲初始化（新批量的 cuDNN 演算法、記憶池成長、local memory 重配），可能觸發和 M5e 一樣的凍結 | 推論暖機涵蓋全部 context 與全部批量（1…NMAX）；伺服器有 WV_TIMEOUT 傾印；S3 短跑先看。若仍凍結，就是「常駐 kernel＋MPS」在本平台的限制（P128 已寫） |
| R3 | 常駐 block 即使閒置也佔住 AI 的 SM 資源，推論（另一個 client）可能變慢 | S3 量推論超時，與甲比較；必要時讓每個 context 的常駐 block 數少於 SM 數（參數） |
| R4 | 准入條件 (i) 讓時槽尾端閒置（塊 0.3 ms、時槽 0.5 ms），beam 變慢 ◐ 20–40% | 這是原文流程的代價，照實報告；塊大小屬參數，S4 之後再調 |
| R5 | 主機准入執行緒的負擔（48 作業 × 每步 10–90 個任務） | 一個任務寫一筆描述（不是一塊一筆）；量每步的 CPU 微秒數，對照原文 ∼120 µs |
| R6 | 伺服器是單點，一掛 48 作業全停 | 優雅結束＋逾時傾印；絕不 docker stop／kill（R3：MPS 會 2–9 分鐘不收新 client） |
| R7 | 預測沒算到推論的干擾 → 塊跨進下一時槽 | 量跨槽比例；餘裕屬參數，S4 後調 |

## 八、階段計畫與估計（◐）

| 階段 | 內容 | 驗收 | 工時 | GPU |
|---|---|---|---|---|
| S2 | persist16 加 lstm64／qoe 任務；lq_ref.py；單作業與多作業測試 | 數值全過；每塊 ≤0.4 ms；速度報告（建議 ≥0.75×L0） | 1–1.5 天 | 約 20–30 分 |
| S3 | 准入執行緒＋描述環＋查表建表；10 個 rem context；提前量 0 軌跡；w_v9（推論 ready＋完整暖機）、jobhost_v9、run_v9.sh（啟動順序、ready 檢查、乾跑）；A/B：常駐 A 與 B（＋CPU 路由開／關，若選乙） | 60–120 s 短跑：48 作業連上、不凍結；跨槽比例；換 context 時間；實體層 >1 ms | 1–1.5 天（＋0.5–1） | 約 45–60 分 |
| S4 | 卡 2 完整 890 s 一輪（原文參數起點） | 48 作業都活著、不凍結；報實體層 >1 ms、推論超時、J、完成作業數，與甲 V2S3W8_wv_o 並列 | 0.5 天 | 約 20–40 分 |

上 GPU 的條件照規則：甲鏈最後的 PICK／done 行已出現；`WEAVER_TRACK_ON_CARD2` 與 `MAIN_USES_CARD2` 都不存在；卡 2 連續 90 秒只有 MPS 伺服器。之後自己建 `WEAVER_TRACK_ON_CARD2`（trap 刪除）。新檔都放在 `results/weaver_b_1130/`，執行名稱前綴用 `WB`。

---
## S2 結果（11-30 16:10–18:00，卡 2 GPU 合計約 5 分鐘）

- 程式：`lq_aux.cuh`→`lq_aux5.cuh`（LSTM 任務，依批次切塊）、`persist16`→`persist21`、`lq_ref.py`（參考與比對）、`s2*.sh`。
- CPU 驗證 ✓：以 numpy 照同一演算法重做一步，對 FP64 真值的梯度誤差 ≤3e-15。
- **數值 ✓**（m2_ref 同一判準）：
  - lstm64 的 10 個張量、qoe 的 14 個張量全過；最差比值 0.040／0.007（≤1 為過）。
  - 50 步損失軌跡對真值 ≤1.1e-7（PyTorch 原版 1.5e-6）。
  - 2 作業逐步相同。
- **速度 ✗**：

  | | PyTorch L0 | 執行器 persist21 | 比值 |
  |---|---|---|---|
  | lstm64 | 1.33–1.34 ms | RB4：3.19／2.65／2.79 ms | 0.42–0.50 |
  | qoe | 2.59–2.62 ms | RB4：6.75／7.00／7.30 ms | 0.36–0.38 |

  - 欄位依序為 rem16／40／64，也就是 68／44／20 SM。
  - 塊最長：lstm64 0.70–0.81 ms，qoe 1.24–1.37 ms，都超過 0.5 ms 時槽。
- 事故：
  - 第一次 `s2.sh` 把主機路徑傳進容器，存檔失敗、主機端崩潰。之後卡 2 的 MPS 約 1 分鐘不收新 client，其餘量測全失敗。
  - 當時甲鏈已結束、卡 2 只有本線在用；修正後重跑。
- 已排除的原因：
  - 時脈：P0 1740 MHz ✓。
  - 未暖機：先暖機 3 s，結果不變。
- 已做的改法：
  - 搬權重的串行延遲改用 cp.async：反向 2.9→0.8 ms。
  - 512 執行緒專用 kernel（kind 13）。
  - 閒置輪詢放慢：輕任務隨閒置 block 數變慢，例如轉置 68 SM 0.16 ms、20 SM 0.02 ms。
- 仍未解：權重常駐共享記憶體後，前向每個時間步仍約 16–20 µs，比估計慢 4–5 倍，原因未明 ◐。

## S2 切小塊（研究者 P141，11-30 17:55–18:10，卡 2 約 1 分鐘）

- 程式：`persist22.cu`＝`lq_aux6.cuh`＋`lq_host6.cuh`。
  - 前向每 LQTF、反向每 LQTB 個時間步一個任務：前向的 h、c 從全域記憶體讀回；反向的 dh、dc 經 DHN／DCN 傳到下一段。
  - dW 的列分 LQP 段，寫部分和，再由加總任務（T_LQDWR）依固定順序相加。
  - 預設：lstm64 為 12／10／4，qoe 為 3／2／2。
- **數值 ✓**：lstm64 最差比值 0.015，qoe 0.007；50 步損失對真值 ≤1.1e-7；2 作業逐步相同。
- **塊長（RB 4）**：

  | | rem40（44 SM） | rem16（68 SM） |
  |---|---|---|
  | lstm64 | 0.27 ms | 0.34 ms |
  | qoe | 0.31 ms | 0.37 ms |

  - rem64（20 SM）：lstm64 0.26 ms、qoe 0.26 ms。
  - RB 8 較長（0.42–0.56 ms），不採用。
- **每步時間（RB 4）**：

  | | rem16 | rem40 | rem64 | 對 PyTorch L0 |
  |---|---|---|---|---|
  | lstm64 | 4.57 ms | 3.26 ms | 3.09 ms | 0.29–0.43× |
  | qoe | 10.3 ms | 8.25 ms | 8.02 ms | 0.25–0.33× |

  - 研究者 P141 接受目前速度，論文寫「AI 速度是本文實作的上限」。
- **S3 建議參數**：RB 4、lstm64 TF 10／TB 8、qoe TF 2／TB 1。
  - 由上表的每時間步時間推得：lstm64 前向約 25 µs、反向約 34 µs；qoe 前向約 120 µs、反向約 180 µs。
  - 預期 68 SM 時每塊 ≤0.3 ◐，S3 建表時順便實測。

---
## S3 進度與交接（11-30 18:10–18:55，[8a1fe1·c39cc8]；卡 2 GPU 合計約 20 分鐘，已釋放）

### 程式（全部新檔）
- `persist23.cu`（LSTM 512 執行緒，對照用）、`persist23n.cu`（`#define LQNT 256`＋include persist23.cu，**正式用**）。
  - Task 加 `tlo`（塊範圍起點）：一筆描述＝某任務的 c 個塊（原文准入單位＝塊）。
  - kind 14＝波束前向∪反向的聯集常駐 kernel（255 暫存器，溢出 192 B）。
  - 兩條佇列：波束→訓練佇列（kind 14）；LSTM→第二佇列（persistlq，虛擬組 g+16，`Dev.tq`）。MAXG 32、MAXGEN 16384（世代槽會重用並清旗標）、MAXTI 1<<20、ARENA_MB 32。
- `lq_aux7.cuh`／`lq_host7.cuh`：LNT＝LQNT、LQ_MI＝⌈5120/LNT⌉；256 執行緒時暫存器上限 128；qoe 頭任務 B×H 放不進 32 KB 時讀全域（hglob，乘加順序不變）。塊長預設改為 lstm64 RB4 TF6 TB4 P16、qoe RB2 TF1 TB1 P8（可用 LQTF64／LQTFQ／LQP64／LQPQ／LQRB64／LQRBQ 改）。
- `wsrv23.cuh`：三個模式。
  - `cores`：共駐測試。
  - `lutb`：建查表。
  - `wsrv`：多作業切塊伺服器。
    - 每 0.5 ms 時槽；軌跡 FOLLOW，提前量 0；時槽邊界換 context＝模式 B（先發 LSTM、再發波束）。
    - 主機檢查相依。准入時用查表＋虛擬 block 模型預測完成時刻，早於時槽結束才寫描述。單塊大於時槽時，在時槽開頭、佇列空時單獨放行（記 forced）。
    - 作業之間先到先准入。佇列過半且排空時重置。
    - 輸出：entries.tsv（每筆的預測／實際／時槽）、每步的 json 統計。
    - 環境變數：WS_DUMP（存數值）、ADMIT=0（不看時槽的對照）。
- `jobhost_v9.py`（48 作業狀態機，不碰 CUDA，檔案協定同 w_v8，job json 同欄位）：**已寫、已編譯檢查，未上機**。
- `w_v9.py`（w_v8 複製；推論暖機加「每個 context × 批量 1…NMAX」，暖機完寫 ctl/ready_infer）：**已寫、未上機**。
- `wsdrv.py`：測試驅動。
- 腳本：`s3a.sh`、`s3a2.sh`、`s3a3.sh`、`s3a4.sh`、`s3b.sh`、`s3c.sh`。
- 輸出在 `out/s3/`；查表在 `out/s3/lut/lut.tsv`，共 12,460 列。

### 結果
1. **共駐（交接第 1 項）✓ 實測決定**：
   - 原 LSTM kernel（512 執行緒 × 123 暫存器）會佔滿整個 SM 的暫存器，所以不能和波束 kernel（128 × 255）同駐。原因不只共享記憶體，降 LQSMEM 也沒用（cores：LSTM 起 0 個）。
   - 改成 256 執行緒、暫存器 ≤128、LQSMEM 32 KB 後可以同駐。條件是**先發 LSTM、再發波束**：68 SM 的 context 有 64 個 SM 兩者同駐。
   - 反過來先發波束的話，68 SM 的 context 只放得下 66 個波束 block，剩下沒位置的 block 會擋住後發的 LSTM kernel，LSTM 一個都起不來。
   - 代價（單獨量測，50 步 p50）：
     - lstm64：7.26／5.23／4.80 ms（rem16／40／64）。512 執行緒／96 KB 獨佔版是 4.93／3.01／2.97 ms。
     - qoe：14.4／12.3／18.1 ms。獨佔版是 10.3／8.6／8.3 ms。
     - 換算成 PyTorch L0 約 0.14–0.28×，比 S2 的 0.29–0.50× 更低 ◐。
   - 不選分時（LSTM 與波束輪流佔用 context）的理由：分時下兩種模型永遠不能同時執行，而且每次換家族都要重啟常駐 kernel。分時版沒有實作、沒有量 ◐。
2. **塊長（交接第 2 項）✓**：
   - 新預設下三階（68／44／20 SM）每塊 p99 最長：lstm64 0.26／0.19／0.16 ms，qoe 0.26／0.21／0.18 ms，**全部 ≤0.30 ms**。
   - 數值全過：lstm64 最差比值 0.015、qoe 0.007；50 步損失對真值 ≤1.1e-7。
   - 過程中修掉一個自己引入的錯：LQP 那一行曾被註解吃掉。
3. **wsrv 數值 ✓**：1 波束＋1 lstm64＋1 qoe 同時跑，走聯集 kernel、塊範圍、主機相依。
   - 波束梯度全過：最差比值 0.63，損失相對誤差 8.6e-7。
   - lstm64 0.015、qoe 0.007 全過。
4. **查表 ✓**：10 個 context × 3 模型。整步時間（任務一筆一筆送）：
   - 波束 59 ms（76 SM）到 559 ms（4 SM）。
   - lstm64 6.4–16.9 ms；qoe 17.7–70 ms。
   - ✗ 波束有 55 個（任務 × context）的**單塊** p99 超過 0.5 ms，最長 4.4 ms，都是輔助任務（type 10／20／22 等，例如 BN 統計一塊 2048 元素列）。這些塊照原文條件 (i) 永遠放不進時槽，目前走 forced。要縮 ELT／ELS／BNT 等塊大小（參數，待研究者決定是否在 S4 前做）。
5. **48 作業短跑（無實體層、無推論，只驗伺服器）**：
   - ADMIT=1（原文准入），120 s：
     - ✓ 不凍結，48 作業全都有進度：波束每作業 27–28 步，lstm64 約 212 步，qoe 約 194 步。
     - 換 context 4313 次；換 context 到第一個 block 起來 p50 44 µs、p99 180 µs。
     - ✗ 跨槽比例 47%：筆數比例，波束佇列 46%、LSTM 佇列 48%。跨過時槽結束的量 p50 0.12 ms、p99 0.59 ms。預測誤差 p50 +0.08 ms、p99 +0.52 ms。forced 45,263 筆。
     - 原因 ◐：查表是單獨量的，同駐兩家族加 48 作業互相干擾沒算進去；另外主機迴圈輪詢有延遲。
   - ADMIT=0 對照（不看時槽），60 s：
     - 總步數 243 步/s，是准入版 58 步/s 的 4.2 倍。
     - 幾乎每筆都跨槽，跨過量 p50 2.9 ms、p99 48 ms。
     - 准入讓吞吐掉約 4 倍。這就是 R4 預期的原文流程代價，而且比預期（20–40%）嚴重得多 ◐。
   - ✗ 記憶體：每個波束作業預配 2,384 MiB（活化＋工作區），48 作業共 39,046 MiB，只剩 5 GB 可用。加上實體層與推論後一定放不下，而且超過甲的上限 36,394 MiB。
     - 必須改成「波束共用 K 份活化槽位」，這也就是條件 (ii) 的實作；作業拿到槽位才准入第一塊。**未做**。
   - 主機 CPU：每步 p50 8.5 ms。但這是「准入嘗試」的總時間（含 9,153 萬次放不進的嘗試），不能和原文 ∼120 µs 比；量法要改 ◐。

### 未做（下一位接手）
- ✗ 條件 (ii) 活化槽位（見上），S4 之前必做。
- ✗ 波束長輔助塊縮小（參數）。
- ✗ 常駐模式 A（字面）：A40 每 SM 只放得下一個波束 block，而 rem(8)…rem(80) 互相包含：SM 80–83 屬於全部 10 個 context，要同時常駐 10 個 block，算術上不可能 ◐（依 kattr 的暫存器數算的，沒有上機）。所以 A/B 只能寫「A 在本硬體不可行，用 B」；若研究者要實測，可在 cores 加「兩個重疊 context 同時常駐」看第二個起不來。
- ✗ CPU 分流路由（E6，限 30–31 核、記分流比例、實體層 A/B）：沒做。
- ✗ run_v9.sh：要由 slotgc_1121/v2/run_v8.sh 改寫。
  - 啟動順序：實體層 → w_v9 推論（等 ctl/ready_infer）→ persist23n wsrv 容器（等 WSRV_READY）→ jobhost_v9.py → ctl_v8.py。
  - jobhost_v9 要 `--ipc=host` 才看得到 /dev/shm 的 shm 檔，容器內路徑一律用 /w、/g。
  - wsrv 參數：FOLLOW＝`/g/wv/sched_wv8_tune_median_main_c16_e8_oL0.txt`（容器路徑），T0E＝run 的 T0，CTXMODE＝rem:8,…,80，LQSMEM＝32768，LUT＝out/s3/lut/lut.tsv，LR_E6＝10。
  - 之後做 ≤120 s 短跑，看實體層 >1 ms 與推論超時。
- jobhost_v9 的 load_s 只有排隊時間，沒有 PyTorch 載入時間，與甲不同，要照實寫。

---
## S3b（研究者 P144 三項＋其餘 S3；11-30 19:00–，[8a1fe1·c39cc8]；卡 2）

### 程式（全部新檔）
- `persist24n`（wsrv24.cuh）：波束共用 K 份活化槽位（條件 (ii)）、取消 forced（FORCED=1 才恢復）、事件驅動准入、entries 記准入當下的 context、主機 CPU 分三項量、CPU 分流路由（ROUTE）、coresA。
- `persist25n`（wsrv25）：CPU 工作者不碰預設串流、量 D2H／計算／H2D、結束不無限等工作者。
- `persist26n`（wsrv26＋lq_aux8）：完成旗標改寫 GPU globaltimer → 主機以 ping/pong 對時，判「GPU 上做完」是否跨槽（overrun_dev）。
- `persist27n`（wsrv27）：每 0.25 s 重新對時（GPU 與主機時鐘漂移約 −7.5 ppm，120 s 差 0.9 ms；沒修正前 s3g 的 GPU 端跨槽 0.74% 是錯的，作廢）。**之後一律用 persist27n。**
- `lutc_build.py`／`lutc_build2.py`／`lutc_build3.py`：由 entries 重建同駐查表（2＝GPU 端時間、樣本不足的鍵用單獨 p50×倍率；3＝可選百分位）。
- `run_v9.sh`（啟動順序：實體層 → 推論 ready → 伺服器 ready → jobhost ready → ctl_v8 ours2）、`s3d/s3e/s3f/s3g/s3h/s3i.sh`。輸出 `out/s3b/`、`out/run/`。

### 結果
1. **條件 (ii) 共用活化槽位 ✓**：每份槽位 2,212 MiB；每個波束作業只剩參數等 172 MiB；lstm64 16、qoe 40 MiB／作業。伺服器底（context、佇列、arena 96 MB）1,419 MiB。
   - K＝⌊(36,394 − 1,419 − 16×(172+16+40)) / 2,212⌋＝**14**；伺服器實測合計 36,041 MiB ≤ 36,394 ✓。K 由上限算出，不是另調的參數。
   - 數值：BEAM_K=1、2 個波束輪流用同一份槽位，梯度與 20 步損失和「每作業一份」**逐位元相同** ✓。
   - 代價：16 個波束作業搶 14 份，排隊等槽位 p50 0.37 s（校正輪）。
2. **舊查表 55 個「單塊 p99>0.5 ms」不是塊太大 ✓**：同一批鍵的 p50 都 ≤0.50 ms，連只有 24 塊的 BNFIN、卷積也在內；p99 是 3–4 ms 的零星尖峰（每鍵樣本少，p99≈最大值），集中在最先量的 context 0–2。縮 ELT／BNT 解決不了。
3. **同駐查表（P144 第 3 項）**：校正輪 WBS3H_cal3（48 作業、K=14、單獨查表、forced 只為取樣），以「GPU 上做完 − 預測開始」的 p99 建 `out/s3b/lut_c2.tsv`。
   - 同駐單塊 p99 ≈ 單獨 p50 的 **2.0–2.6 倍**。大 context 幾乎所有單塊都超過 0.5 ms：波束 80/85（76 SM）、84/85（68 SM），lstm64 33/33，qoe 69/69。
   - **照原文條件 (i) 在軌跡實際出現的 context（0–5，PHY 8–48 SM）裡永遠放不進的塊：波束 15 個任務**——14 個 CUTLASS 卷積任務（type 3，任務 12,16,20,24,28,39,41,47,52,53,59,65,71,77）＋1 個 DIRW（type 11，任務 82）。是 **GEMM 塊本身（一個 CTA 塊）**，不是 BN 等輔助塊；要再縮就得換 CUTLASS 塊形或 split-K（未做，待研究者決定）。p90 版仍有 8 個卷積任務放不進。
4. **跨槽與吞吐（沒有實體層與推論，120 s；跨槽＝GPU 上做完晚於時槽結束）**：

   | 輪 | 查表 | forced | GPU 端跨槽 | 主機端跨槽 | 步/s | 對不准入 | 波束步數 |
   |---|---|---|---|---|---|---|---|
   | WBS3G_noadm | — | — | 99.98% | 100% | 231.3 | 1 | 882（60 s） |
   | WBS3H_cal3 | 單獨 | 有 | 36.0% | 42.2% | 36.1 | 0.16 | 264 |
   | WBS3H_c2p90 | 同駐 p90 | 無 | 19.5% | 25.6% | 8.0 | 0.035 | **0** |
   | WBS3H_c2 | 同駐 p99 | 無 | **11.0%** | 14.1% | **3.1** | **0.013** | **0** |

   - 原文規則的代價：吞吐剩不准入的 1.3%，波束 16 個作業 120 s 一步都沒做完（卡在上面 15 個卷積任務）。
   - 跨槽沒有降到 1% 以下 ◐：查表是在「單獨查表＋forced」的負載下量的，換表後負載型態不同；超出量 p50 0.08 ms、p99 0.39 ms。
   - 舊 47% 主要是主機看到完成的延遲：舊版主機 p50 晚 0.64 ms 才看到；事件驅動＋對時修正後只晚 17 µs。
5. **常駐模式 A ✓ 實測不可行**：10 個 context 各發一個波束常駐 kernel，要 400 個 block，只起得來 74 個（≤ rem(8) 的 76 SM）。所以用模式 B。
6. **主機 CPU 量法 ✓**：每步拆三項，並另記迴圈執行緒總 CPU。
   - 「成功准入的決策」：p50 79–130 µs/步（不准入對照 35 µs）→ 可對照原文 ∼120 µs。
   - 「失敗嘗試」：p50 2.7–4.7 ms/步，是放不進時槽的重試。
   - 「完成處理」：p50 0.1–0.2 ms/步。
   - 迴圈是忙輪詢，佔滿 1 核（核 30）。
7. **CPU 分流（E6）◐**：
   - 數值：全走 CPU 時波束梯度最差比值 0.63（與 GPU 版相同）；lstm64／qoe 參數相同。
   - 速度：CPU 每筆（≤8 塊）約 9.5 ms，複製只有 0.08 ms，所以慢在計算。路由照原文規則，只分到 0.3% 的塊。
   - 事故：ROUTE=2 結束時工作者卡住，以確切 PID 砍掉。之後卡 2 的 MPS 約 1 分鐘不收新 client。persist25 起已改。
8. **run_v9.sh 全套短跑（有實體層與推論，DUR 120 s，lut_c2，K=14；WBV9_r0＝ROUTE 0、WBV9_r1＝ROUTE 1）**：
   - ✓ 啟動順序照設計走完：實體層 1 s → 推論暖機 35 s → 伺服器 1 s → jobhost 1 s。
   - ✓ 不凍結：沒有 TIMEOUT，伺服器乾淨結束。
   - ✓ 記憶體：卡 2 峰值 43,332 MiB，其中伺服器 36,070、推論 6,838、實體層 396 MiB。
   - ✓ 實體層 >1 ms：兩輪都是 0.00%，p99 852／854 µs。
   - ✗ **推論全部超時**：miss 100%，p99 4.2 s，只做了 3,424／24,000 批。
     - 原因 ◐：同駐的兩個常駐 kernel 把 AI context 每個 SM 的暫存器用滿（波束 128×255＋LSTM 256×128 ≈ 65k），推論 kernel 擠不上去，只能等換 context 時的空檔。
     - 這就是第七節 R3，比預期嚴重。
   - ✗ 作業：48 個都在 t=0 到達，但 ours2 只放行 7 個。原因是推論延遲回饋極差，控制器暫停了 100 次。
     - 結果只有 qoe 有進度（812 步）；波束、lstm64 都是 0 步。
     - 所以「48 作業都有進度」這一項沒達成。
   - GPU 端跨槽：r0 0.0%（99,707 筆），r1 0.002%。這是在只有 qoe 小塊、負載很輕的情況下量到的，不代表滿載。
   - CPU 分流 A/B ◐：
     - r1 分到 18.3% 的可分流塊；CPU 每筆 0.2 ms，複製 0.13＋0.08 ms，PCIe 共 1.9 GB。
     - 實體層 >1 ms 兩輪都是 0%，看不出差別；但負載輕，不能當結論。
   - 主機時鐘漂移：512 s 差 6.4 ms，已由每 0.25 s 重新對時處理。

### 需要研究者決定（S4 之前）
- **D1 推論被常駐 kernel 擠掉**（最急）。選項：
  - (a) 每個 context 的常駐 block 數少於 SM 數，留 SM 給推論（R3 原案）。
  - (b) 佇列空了一段時間就讓常駐 kernel 退出、有工作再發（介於模式 B 與一般 kernel 之間）。
  - (c) 不同駐兩家族，改成只留一個家族。
  - (d) 推論也走切塊伺服器（原文沒有推論）。
- **D2 15 個卷積任務照 p99 永遠放不進**：
  - (a) 換 CUTLASS 塊形或 split-K，把單 CTA 塊縮小（工程量大）。
  - (b) 查表改用較低百分位：p90 仍有 8 個放不進。
  - (c) 保留 forced（放不進的塊在時槽開頭、佇列空時單獨放行），照實寫「不照原文的例外」。
- **D3 吞吐代價**：照原文規則、同駐 p99 時，吞吐剩不准入的 1.3%（3.1 對 231 步/s）。要接受，還是放寬餘裕或百分位？
- CPU 分流：機制與數值都過；滿載下的實體層 A/B 要等 D1 解決後再量。

### 未做
- S4（890 s）未跑（依指示停在 S3 結尾）。
- 跨槽沒降到 1% 以下：同駐查表是在「單獨查表＋forced」的負載下量的，要在定案設定下再校正一次（建議 D1／D2 定案後再做）。
- 卡 2 已釋放（無容器、無旗標）。

---
## S3c（研究者 P147 一輪定時；11-30 20:20–，[8a1fe1·c39cc8]）交接

### 程式（全部新檔）
- `wsrv28.cuh`／`persist28.cu`／`persist28n`（D1 做法一「少發 block」）：`RESV_SM=k` 或 `RESV_PCT=p` 時，每家族常駐 kernel 只發 max(1, SM 數−k) 個 block；准入的虛擬 block 模型同步（fam_nb 是唯一來源）。不保證兩家族避開同一批 SM。
- `wsrv29.cuh`／`lq_aux9.cuh`／`persist29.cu`／`persist29n`（D1 做法二「保留 SM 編號」，`RESV_MODE=smid`）：啟動時在每個 context 發 SM 數個探針 block（60 KB 共享記憶體→每 SM 一個），量出 context 的 SM 編號，取最大的 k 個為保留 SM；兩家族照舊發滿 SM 數個 block，落在保留 SM 的立刻退出（計數 `resv_skip`），所以保留 SM 整顆空給推論。
- D2：`FORCED=1` 沿用 wsrv27 語意（只放行「單塊查表 > 一個時槽」的塊，在空時槽開頭單獨放），新增輸出 `{"mode":"forced"}`：筆數、GPU 時間總和、forced 的跨槽數、不含 forced 的跨槽比例 `ratio_nf`。
- `run_v11.sh`（run_v9 複製；BIN、RESV_SM、RESV_PCT、RESV_MODE、FORCED 預設 1；摘要行 RESV11）、`s3k.sh`（三輪 120 s：c25＝少發 block 25%、s25／s50＝保留 SM 編號 25%／50%）、`s4.sh`（890 s 一輪＋ana_v11）、`ana_v11.py`（import 甲的 pick_v8.metrics 算 P／B／B_all／Q／J／U／訓練產出，對照 V2S3W8_wv_o）。
- 編譯：persist28n、persist29n 都通過（LSTM 128 暫存器、波束 255）。s3j.sh 寫了但沒上機（被 s3k 取代，以確切 PID 撤掉）。

### 狀態
- ✗ 尚無 GPU 數據：卡 2 一直被主 session 的 Tally 對照佔用（MAIN_USES_CARD2 20:22 起），s3k 在 gate 排隊（PID 1662558，等 MAIN_USES_CARD2 撤掉＋90 s 只剩 MPS，才建 WEAVER_TRACK_ON_CARD2，trap 撤）。輸出：`out/run/s3k.log`（RESV11 行）、`out/run/WBV11_*`。
- 接手判讀：推論 miss ≤ 約 1% 且實體層 >1 ms ≈ 0 的變體 → 用 `N=WBS4_1 RESV_PCT=<p> RESV_MODE=<count|smid> BIN=<persist28n|persist29n> ./s4.sh`（nohup setsid）跑一輪 890 s；結果在 `out/run/s4.log`、`WBS4_1_sum.json`、`WBS4_1_ana.json`。若三輪推論都還壞 → 依 P147 停，寫結論（正式比較用 Weaver 甲）。
- 偏離原文（要寫進論文）：原文常駐 kernel 佔滿 context 全部 SM、原文沒有推論；乙 D1 每 context 留 k 個 SM 不給訓練；D2 forced 是「不照原文 (i) 的例外」，筆數與 GPU 時間照實報。

### S3c 結果（s3k，卡 2 21:03–21:22，旗標已撤；120 s，lut_c2，K=14，FORCED=1）
| 輪 | D1 做法 | 推論 miss | 推論 p99 ms | 實體層 >1 ms | 實體層 p99 µs | 有進度作業 | 各模型步數 | forced 筆數 | 不含 forced 跨槽 |
|---|---|---|---|---|---|---|---|---|---|
| WBV9_r0（S3b 對照） | 無 | 100% | 4,211 | 0.00% | 852 | 7 | qoe 812，其餘 0 | 0 | — |
| WBV11_c25 | 少發 block 25% | 99.93% | 2,156 | 0.03% | 881 | 7 | qoe 841，其餘 0 | 84,885 | 7.2% |
| WBV11_s25 | 保留 SM 編號 25% | 92.20% | 319 | 1.25% | 1,032 | 7 | qoe 843，其餘 0 | 84,651 | 4.5% |
| WBV11_s50 | 保留 SM 編號 50% | 27.87% | 202 | 1.30% | 1,044 | 6 | qoe 817，其餘 0 | 84,333 | 5.8% |

- ✗ **D1 不成立**：留一半 AI 的 SM 給推論，推論 miss 仍 27.9%（遠超 ~1%），而且實體層 >1 ms 由 0% 升到 1.3%（p99 超過 1 ms）◐ 推測是保留 SM 上推論 kernel 變多、搶到實體層用的資源；只少發 block（不指定 SM）幾乎沒用（99.9%）。
- ✗ 作業：三輪都只有 ours2 放行的 6–7 個作業、只有 qoe 有進度；波束、lstm64 仍 0 步（推論延遲回饋差 → 控制器暫停）。
- ◐ D2：forced 每 120 s 約 8.4 萬筆、GPU 約 24–28 s；同駐 p99 查表在大 context 下 qoe 的單塊也全部 > 0.5 ms，所以 forced 不只落在 15 個卷積任務，實際上 qoe 幾乎全靠 forced 才有進度。
- D3：本輪沒有可比的吞吐（只有 qoe 在跑）；仍以 S3b 的「同駐 p99、無 forced＝不准入的 1.3%」為原文規則代價。
- **依 P147 停止**：S4（890 s）未跑；正式比較用 Weaver 甲。乙可寫的結論：原文執行層（常駐 kernel 佔滿 context＋時槽准入）在 A40 單卡、推論與訓練共存時，推論拿不到 SM；留 SM 給推論會開始傷實體層，且仍達不到推論期限。
