# Vitamin-E（原名 DetShare）（2026 arXiv）

> 名稱說明：arXiv 2603.15042 的 v1（2026-03-16）標題為 "Guaranteeing Semantic and Performance Determinism in Flexible GPU Sharing"，摘要中系統名為 **DetShare**；本筆記讀的 v4（2026-08-05）標題改為 "Determinism-Preserving GPU Spatial Sharing with Vitamin-E"，內文系統名一律為 **Vitamin-E**，全文沒有出現「DetShare」。v4 的圖例（圖 4、8、9、10、11、13）則仍標示 **PROTEUS**。三個名字指同一個 arXiv 編號下的同一系統之不同版本／殘留命名。以下內容與數字全部依 v4。

## 0. 基本資料
- 完整標題：Determinism-Preserving GPU Spatial Sharing with Vitamin-E（v4）；v1 標題：Guaranteeing Semantic and Performance Determinism in Flexible GPU Sharing
- 作者／單位：Zhenyuan Yang*、Wenxin Zheng*（共同一作）、Mingyu Li、Haibo Chen／Key Laboratory of System Software (Chinese Academy of Sciences)、Institute of Software, Chinese Academy of Sciences、University of Chinese Academy of Sciences、Shanghai Jiao Tong University
- 發表：arXiv:2603.15042 [cs.DC]；v1 2026-03-16、v2 2026-03-17、v3 2026-04-03、v4 2026-08-05；https://arxiv.org/abs/2603.15042 。正式會議或期刊：原文未述。
- 程式碼是否公開：未見（原文無程式碼連結；arXiv 頁面也沒有指向 repo 的連結）。
- 核對程度：✓ 讀過全文（v4 的摘要至第 10 節結論，參考文獻略過；圖 11 的數字另對照保留版面的文字檔）。v1–v3 沒有讀，只從 arXiv 摘要頁確認 v1 的標題與系統名。讀取來源：本機 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/llm/raw/2603.15042.txt` 與 `txt/2603.15042.txt`（由 `pdf/2603.15042.pdf` 轉出）

## 1. 提出的問題
- ML 負載的 GPU 需求在各階段（計算、通訊、傳輸、LLM 的 prefill／decode）、請求到達、批次大小之間快速變化；為了 SLO 以尖峰配置資源，就會在較不平行的階段留下閒置算力。空間共用可以回收，但前提是資源配置能跟上「每次 kernel launch」這個粒度的變化。
- 現有空間共用機制落在兩端：MPS、MIG、Green Contexts 保留 kernel 的結構，但資源綁在行程、GPU instance 或 context 上，跨許多次 launch 都不變，需求一變就有容量被困住；kernel 級系統（原文點名 μShare 改 block size、LithOS 把 kernel 拆成 atom）調整得更細，但作法是依當下資源狀態去改 kernel 的 block 大小、launch 幾何或工作分解。
- 後者會改變浮點累加順序（LayerNorm、GEMV、reduction、Split-K GEMM 等），同樣的輸入在不同共置狀況下可能得到不同的輸出位元；在 LLM 溫度 0 的 greedy decoding 下，微小的 logit 擾動可能翻轉 argmax，之後的 token 全部分歧。作者認為這妨礙重現、除錯、回歸測試與穩定的評估。
- 作者把這稱為「determinism–utilization tradeoff」。
- 引文（§1）：「Existing spatial-sharing mechanisms fail to provide both launch-granular adaptation and determinism.」
- 引文（§1）：「Resource adaptation should therefore not introduce output variation into an otherwise deterministic execution.」

## 2. 方法
- 核心想法：GPU 硬體排程本來就把「邏輯結構」（kernel binary、launch 的 grid／block 幾何、工作分解、必要的先後順序）與「實體寬度」（用幾個 SM）分開——同一個未修改的 launch 可以在不同數量的 SM 上執行，只會改變 block 放置與 wave 數。作者稱之為 parallel-structure invariant：只要每個 launch 原封不動，輸出位元就與實體寬度無關。Vitamin-E 據此把每個「不可變的 launch」晚綁定（late-bind）到一個預先建好的實體 context 上，逐 launch 換配置而不改 kernel。
- 決策變數（由可抽換的 policy 決定，runtime 負責驗證）：
  - 下一個要送出的就緒 operation（Pick）。
  - 這個 operation 綁到哪個 pCtx，也就是用哪一組、多少個 SM（Select）。
  - 要不要為即將到來的工作預先保留或回收資源（Prepare：保留一個 pCtx，或關閉衝突 pCtx 的 dispatch gate 讓它排空）。
  - 給延遲敏感工作的保留量大小（依負載需求、後端配置粒度與離線效能剖析）。
- 決策訊號：
  - **離線剖析**：對每個重複出現的 launch 組態，在 pCtx pool 提供的每個配置大小上量執行時間，得到 scaling profile。
  - pCtx 的即時狀態（idle／leased／draining／reserved、lease、gate）。
  - lookahead hint：來自 vCtx 中已記錄的前驅 operation（例如 decode 前的記憶體傳輸），或來自外部 advisory／設定（資源需求、就緒時間、deadline）。
  - TPOT-First policy 另用上一個 token 完成時間推出下一個 token 的 deadline，並預測在保留量上的完成時間。
- GPU 共用的底層手段：**自家 runtime（LD_PRELOAD 攔截 CUDA）＋ NVIDIA Green Contexts 做 SM 粒度的空間切分**；不切割、不改寫 kernel。
  - 實體配置：§4.3 說 pCtx 在 CUDA 後端由一個 NVIDIA Green Context 加上後端 stream 與 work-queue 狀態構成（引用 NVIDIA CUDA Driver API 的 Green Contexts 文件）；§6：「each client realizes the corresponding entries locally using NVIDIA Green Contexts and nonblocking streams」。具體 API 函式名與參數：原文未述。
  - 原文另提 AMD 的 CU-masked queues 可當對應的硬體原語（§3.4），但未見 AMD 上的實作或實驗。
  - 攔截：§6 的 LD_PRELOAD 函式庫攔截 CUDA launch、stream 與 event 操作、記憶體操作、同步呼叫。
  - 不使用 MIG；MPS 只作為基線，以及開銷比較用的「MPS-Pool」（每個支援的資源份額各維持一個獨立配置的 MPS context）。
  - Vitamin-E 本身在多行程下是否仍需要 MPS：原文未述。
  - 限制：目前**停用 CUDA Graph replay**，只支援 eager submission（§8）。
- 演算法要點：
  - **Virtual context（vCtx，§4.2）**：擁有應用可見的 stream、event、同步狀態，以及每個 operation 的不可變 descriptor（kernel 進入點、launch 當下的引數值、grid 與 block 維度、動態 shared memory 大小、launch 屬性；指標引數只複製指標值）。memcpy、memset 等非同步操作同樣記錄。
  - **Token 依賴**：每個 operation 完成時滿足一個 token；每個 stream 記住尾端 token，新 operation 依賴它（保住 stream 內順序）；event 的每次 record 產生一個不可變的 generation，wait 依賴發出當下可見的那個 generation（保住跨 stream 順序）；加上 default-stream 語意，構成 happens-before DAG。所有前驅 token 都滿足後才進 ready queue。
  - **Physical context（pCtx）與階層式 pool（§4.3）**：初始化時預先建立有上限的階層式 pCtx pool（靈感來自 buddy allocation）：葉節點是最小配置單位，內部節點涵蓋子孫聯集，每個節點另指向一個預建的「餘數」pCtx（例：132 個 SM 的 GPU 上，8-SM 節點對應一個 124-SM 的 pCtx）。租用某節點即排除其祖先與子孫，衝突判斷靠走訪階層而非兩兩比對。執行期不建立也不合併 context。
  - **pCtx 生命週期**：idle → leased（gate 開、可收新工作）→ draining（gate 關、已送出的做完）→ idle 或 reserved。
  - **保留（reservation）**：為延遲敏感 operation 保留一個 pCtx，其 SM 與所有重疊的 pCtx 都不給無關工作租用，使其不必等重疊的 best-effort 工作排空。
  - **Lookahead 回收**：預期將要有需要更寬配置的 operation 時，先關掉重疊 pCtx 的 gate 讓其排空，與前驅工作的執行重疊以隱藏延遲；來不及就改用當下可行的配置或延後。
  - **晚綁定派送（§4.4）**：就緒後才由 policy 提議 pCtx；dispatcher 檢查 descriptor 相容性、依賴就緒、lease 狀態，通過才啟用 lease、選後端 stream、送出原始 descriptor；送出失敗則留在 ready 等重排。完成時滿足 token、遞減該 pCtx 的未完成數。
  - **Throughput-Oriented policy（預設，Algorithm 1）**：先以 age-aware round-robin 給最多的就緒 operation 各配一個最小、不重疊的 pCtx（最大化併行度）；再反覆做「每多一個 SM 的正規化進度增益 G 最大」的可行擴張，直到沒有正增益。
  - **TPOT-First policy**：常駐一個獨占的 M_TPOT-SM pCtx（大小由離線剖析決定）給 decode；某個 decode 有錯過 deadline 的風險時，在它就緒前排空重疊的 best-effort pCtx 並保留能趕上 deadline 的最小更寬 pCtx；Pick 優先最早 deadline 的高風險 decode；其餘照 Throughput-Oriented。
  - **實作結構（§6）**：client 端函式庫＋一個 coordination daemon；兩者以預先配置的 lock-free 共享記憶體 ring 交換紀錄；daemon 維護配置與 lease 狀態並仲裁，client 端的 submission thread 驗證 lease 後在本地 pCtx 送出；CUDA event 以批次輪詢。

## 3. 實驗環境
- 硬體：
  - 端到端共置實驗：NVIDIA H20。Dense 訓練、參數高效微調、訓練＋推論混合用 1 張 H20；分散式訓練用 8 張 H20。
  - 確定性驗證、機制與 policy 評估、開銷量測：1 張 H200。
  - 主機規格、主機數：原文未述。
- 軟體：服務堆疊為 SGLang＋Llama-3.1（H200），所有比較組態都停用 CUDA Graph replay；SGLang 設為 deterministic execution。CUDA／驅動版本、訓練框架、編排（Kubernetes 等）：原文未述。無 RAN 堆疊。
- 推論工作負載：
  - 混合共置：Llama 3 與 GPT-J 的推論（請求率、批次、SLO 數值：原文未述；指標為 p99 延遲，單位秒）。
  - Policy 評估：三個 LLM 服務負載，分別基於 Azure LLM Trace 2024、LongBench、BurstGPT；prefill／decode 分離部署；TPOT 預算「configured experimentally」，數值未給。
- 訓練工作負載：
  - 訓練共置（8 組，圖 10）：Qwen3.5-0.8B×2、Qwen3-0.6B×2、Qwen3-1.7B×2、Qwen3.5-0.8B＋Qwen3-0.6B、Qwen3-8B LoRA×2、Qwen3-32B QLoRA（CPU offload）×2（以上 H20×1）；Qwen3.5-122B-A10B QLoRA（CPU offload）×2、Qwen3-32B×2（以上 H20×8）。
  - 混合共置的背景訓練：ResNet 與 BERT 訓練。
  - 資料集、批次大小、何時觸發：原文未述（訓練為持續執行的背景工作）。
- 負載如何隨時間變化：共置實驗未說明到達過程；policy 評估為 trace 驅動（Azure、LongBench、BurstGPT，其中 BurstGPT 為突發到達）。無日週期實驗。
- 對照基線：
  - 訓練共置：temporal sharing、MPS、MIG、Orion、Salus。
  - 混合共置：temporal、MIG、MPS、Orion，再加作者自行重現的 LithOS——§7.1：「we implement LithOS's atomization logic based on its paper description. While this may not capture all optimizations in the original implementation, our goal is to compare against the structure-altering approach.」
  - 確定性：「Kernel Reshaping」處理（以工作重新分割模擬依資源改結構）；圖 1 另列 Exclusive、MPS、MIG、Orion、LithOS、μShare。
  - 開銷：Native、pCtx 無 pool、pCtx＋flat pool、pCtx＋階層式 pool、MPS-Pool。
- 指標與主要結果（數字照原文）：
  - **確定性**：reduction kernel 與 Split-K GEMM 各 1,000 次相同輸入試驗，reshaping 產生非零漂移，Vitamin-E 全部逐位元相同；LLM decoding 重放同一自回歸狀態 100 次（溫度 0），reshaping 有 5 次改變被選中的 token，Vitamin-E 無 argmax 翻轉。
  - **訓練共置（圖 10）**：8 組全部最高；對各基線的幾何平均總正規化吞吐為 1.38–1.63×；對最強基線，dense 單卡組為 1.08–1.11×，有 offload 或分散式時達 1.84×；對最低的基線最多 3.50×。最大的分散式組合總吞吐仍低於 1.0。
  - **訓練＋推論混合共置（圖 11，4 組）**：以幾何平均計，推論 p99 延遲降低 8.1–58.4%、背景訓練吞吐為基線的 1.05–1.36×；最多降低 62.5%、最多 1.43×。圖 11(b) 的推論 p99（秒），依保留版面的文字檔對應到各欄，Vitamin-E／作者重現的 LithOS 分別為：ResNet＋Llama 3 4.5／5.3；ResNet＋GPT-J 5.9／6.5；BERT＋Llama 3 7.2／7.6；BERT＋GPT-J 8.0／8.2。圖 11(a) 背景訓練正規化吞吐 Vitamin-E 為 0.55–0.60（各欄對應未能從文字檔確定）。
  - **Policy（圖 12）**：TPOT-First 相對 Throughput-Oriented 的 TPOT SLO 違反降低 21.2%（Azure）、23.4%（LongBench）、46.1%（BurstGPT）；BurstGPT 的 p90 TPOT 由 847.7 ms 降到 262.9 ms、p99 由 3893.0 ms 降到 2844.0 ms；代價是 BurstGPT 的 TTFT SLO 違反率由 4.33% 升到 6.37%。
  - **開銷（圖 13，H200，BF16 GEMM (M,K,N)=(512,8192,28672)）**：原生 p95 為 404 µs；即時建立 pCtx 為 2.069 ms（+412.1%）；flat pool 432 µs（+6.9%）；階層式 pool 407 µs（+0.7%）。最大組態下階層式 pool 用 1,163 MiB GPU 記憶體、318 MiB 主機 RSS；MPS-Pool 為 2,533 MiB 與 552 MiB。
- 實測或模擬：實機實測（H20、H200）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（模型、訓練程式、kernel 都不改）＋【改訓練框架或 runtime】（以 LD_PRELOAD 攔截層＋daemon 接管 CUDA 的提交與 context）＋【控制訓練執行（暫停／休眠／逐步排程）】（背景訓練的 kernel 可能被延後派送、其 pCtx 被排空）
- 程度說明：
  - 改在 CUDA 呼叫攔截層，不動框架原始碼、不動驅動、不改 kernel binary 與 launch 幾何（這正是本文賣點）。
  - 實作量，§6：「The Vitamin-E prototype comprises approximately 6K lines of C++ and 1K lines of CUDA.」
  - 使用上的要求：需停用 CUDA Graph replay；需對重複出現的 launch 組態做離線剖析；TPOT-First 需要 TPOT 預算與（可選的）lookahead advisory。服務堆疊（SGLang）是否需修改：原文未述。
  - 訓練與延遲敏感推論共置：有，§7.3.2 Mixed Training–Inference Colocation（ResNet／BERT 訓練＋Llama 3／GPT-J 推論）；但延遲尺度是秒級的 LLM 推論。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高；若 A40 與我們的驅動不支援 Green Contexts 則為不可行（須先實測）。
- 需要而我們有的：
  - 單機單卡即可做混合共置與確定性實驗（原文這部分是 1 張 H20／H200）；2 張 A40 無法對應其 8 卡分散式訓練組。
  - 不需要 MIG（只是基線）。MPS 可用，可做其 MPS 基線與「MPS-Pool」式的替代。
  - ResNet、BERT、GPT-J、Llama 3、Qwen3 小模型（0.6B、1.7B）皆可公開下載；Azure LLM trace、LongBench、BurstGPT 為公開資料。
- 需要而我們沒有的：
  - Vitamin-E 程式碼（未見公開）。
  - NVIDIA Green Contexts 支援：原文只在 H20／H200 上驗證，沒有說明支援的 GPU 世代、CUDA 與驅動版本下限；A40 是否可用，原文未述。
  - H20／H200 等級的 GPU（原文例子為 132 個 SM 的 GPU）；Qwen3-32B、Qwen3.5-122B 等大模型的 QLoRA 與 8 卡實驗超出我們 2×46 GB 的規模。
  - MIG 基線在 A40 上做不出來；Orion、Salus、LithOS 基線需自行架設或重寫。
- 可行的替代方式與會損失什麼：
  - 先做可行性探測：寫一個小程式在 A40 上建立 Green Context 並指定 SM 數，確認驅動是否支援（約半天）。
  - 若支援：自寫 LD_PRELOAD 攔截＋pCtx pool＋token 依賴追蹤，工程量接近原型（約 7K 行）。
  - 若不支援或不想重寫：用 MPS 做粗粒度近似——為推論行程與訓練行程各設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（等同原文的 MPS 基線），或做「MPS-Pool」（每個份額一個 MPS context）。損失：無法逐 launch 改配置（份額在行程／context 生命週期內固定）、沒有 reservation 與 lookahead 回收，也就重現不了本文主要的吞吐與延遲增益；但「固定結構所以逐位元一致」這一點 MPS 本來就滿足（原文 §1 把 MPS 歸為保留 kernel 結構的機制，圖 1 圖說：「Fixed-structure mechanisms are bitwise identical.」）。
  - 只重現確定性論點：在 A40 上寫一個 reduction kernel，比較不同 grid 分割的 FP16／BF16 輸出差異（原文圖 3 的作法），不需要 Vitamin-E。
- 粗估工作量：可行性探測半天；MPS 近似版＋ResNet／BERT 訓練與小型 LLM 推論的共置量測約 1 週；完整重寫 Vitamin-E 約 1–2 個月以上，且受 Green Contexts 在 A40 上是否可用所限。

## 6. 對我們有用的地方
- 提供一個評估「kernel 切割／改形」類做法（LithOS、μShare）時要留意的面向：數值是否逐位元一致。若我們的實驗要比較訓練結果或推論輸出的可重現性，共用機制本身是否改變浮點順序是需要交代的變因。
- 可借的機制形狀（不需要 Green Contexts 也能套用在較粗的粒度）：(1) 給延遲敏感推論一個常駐的小保留量，其餘給訓練；(2) 依前驅事件做 lookahead，提早排空重疊的訓練工作；(3) 先讓最多工作併行、再把剩餘 SM 給「還能從更多 SM 得到加速」的 kernel 的貪婪配置；(4) 機制與 policy 分離的三個 callback 介面。
- 可引的數字與觀點：引用前人結果稱小批次推論只用少量 GPU 算力就接近最低延遲（§4.3，原文引 [13, 78]）；即時建立 context 會讓 p95 延遲 +412.1%，所以要預建 pool；MPS、MIG 屬於「保留結構但綁定粗」的一類。
- 與我們場景的差異：推論是 LLM 服務（p99 以秒計、指標為 TTFT／TPOT），不是毫秒級週期推論；硬體是 H20／H200；訓練是 LLM 微調或 ResNet／BERT 背景訓練，沒有「線上重訓何時觸發」的設計。

## 7. 疑點與待確認
- **名稱與版本**：指派時稱「DetShare」，但本機 PDF（v4）標題與內文為 Vitamin-E、圖例為 PROTEUS；DetShare 是 v1 的系統名（由 arXiv v1 摘要頁確認，v1 標題為 "Guaranteeing Semantic and Performance Determinism in Flexible GPU Sharing"）。arXiv 編號與內容主題相符（同一組作者、同一方向），不是抓錯論文，但 v1 與 v4 的標題、命名、摘要數字都不同（v1 摘要的機制稱為 GPU coroutines，數字為訓練吞吐最多 +79.2%、P99 −15.1% 等，與 v4 的 3.50×、62.5% 不同）。引用時必須註明版本；本筆記不含 v1–v3 的內容。
- v4 圖例殘留 PROTEUS，且 PDF 首頁在標題區混入圖 1 的表格數字，顯示這一版仍在改稿中；尚未見正式發表場合。
- 圖 1 的轉出文字中，數值列的標籤對應不清楚（Orion 一列出現非零值、LithOS 與 μShare 的列疑似相鄰錯位）；正文說的是「LithOS and μShare show drift」。確切的每列數值須看原 PDF 圖 1 才能確定，本筆記未引用該圖的個別數字。
- LithOS 基線是作者依論文描述自行重現的 atomization，原文自承未必包含原實作的所有最佳化；因此「p99 比 LithOS 低」與「LithOS 有輸出漂移」兩個結論都是針對這個重現版，而非 LithOS 原系統。
- 確定性實驗中的「Kernel Reshaping」處理是作者用工作重新分割去「emulate」的，並非直接執行 μShare 或 LithOS 原系統。
- 混合共置實驗沒有給推論的請求率、SLO 數值與訓練設定；p99 延遲是 4.5–8.0 秒等級，對毫秒級推論是否成立無法由本文判斷。
- 保證範圍有限：只對「原本就固定結構且確定」的負載、在相同軟硬體環境下成立；應用本身的非確定性與跨環境重現不在保證內（§2.2、§4.2）。
- Green Contexts 的 GPU 世代／驅動需求、最小配置單位（pool 葉節點是幾個 SM）、pool 的層數上限、多行程下是否仍需 MPS，原文均未述。
- 需要離線剖析每個重複出現的 launch 組態在每個配置大小上的時間；剖析成本與組態數量多時的可行性，原文未量化。
- 停用 CUDA Graph replay 對各系統基準效能的影響未單獨報告。
