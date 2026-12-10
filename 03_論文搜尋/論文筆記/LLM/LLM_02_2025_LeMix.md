# LeMix（2025 RTSS）

## 0. 基本資料
- 完整標題：LeMix: Unified Scheduling for LLM Training and Inference on Multi-GPU Systems
- 作者／單位：Yufei Li、Zexin Li、Yinglun Zhu、Cong Liu／University of California, Riverside
- 發表：IEEE Real-Time Systems Symposium (RTSS) 2025（2025-12）。arXiv:2507.21276v1 [cs.AI]，首版 2025-07-28；arXiv 頁 Comments 欄載「Accepted by RTSS 2025」（我讀的 arXiv 版 PDF 內文本身沒有寫會議名稱）。連結：https://arxiv.org/abs/2507.21276 。DOI：未查。
- 程式碼是否公開：未見（原文無連結；arXiv 頁無程式碼連結；一次網路搜尋未找到 repo）
- 核對程度：✓ 讀過全文（§I–§VIII；本文無附錄；參考文獻略過）。讀取來源：本機 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/llm/raw/2507.21276.txt`（表 II、表 III 對照同層 `txt/2507.21276.txt`）。讀的是 arXiv v1，不是 IEEE 正式版，兩者可能有差異。圖中數值在純文字中是散的，本筆記只引正文句子寫明的數字。

## 1. 提出的問題
- LLM 部署後要持續重訓以跟上新資料與使用者回饋，業界常見做法是把訓練與推論放在不同伺服器、分階段進行（文中稱 SEPARATE）。
- SEPARATE 有兩種閒置：推論端在離峰時段請求少，GPU 閒著（serving idleness）；訓練端用 pipeline parallelism 時，因輸入長度不一造成前向／反向互相卡住，出現「泡泡」（pipeline idleness）。
- SEPARATE 還要定期把訓練節點的權重同步到推論節點，同步前推論用的是舊模型，且同步時間隨模型大小與節點數增加。
- 單純把兩種工作用 round-robin 混在同一批節點上（NAIVEMIX）能提高利用率，但未完成的反向傳播會延遲後到的推論請求，高流量時還有記憶體爭用，造成 SLO 違反。
- 引文：
  - "Common practices separate these workloads onto distinct servers in isolated phases, causing substantial inefficiencies (e.g., GPU idleness) and delayed adaptation to new data in distributed settings."（Abstract）
  - "For example, unfinished training backward passes can race and delay subsequent inference requests, especially under high traffic."（§I Introduction）

## 2. 方法
- 核心想法：每個節點（一台多 GPU 伺服器）放一份切成多個 stage 的模型，訓練任務（前向＋反向）與推論任務（只有前向）共用這份模型。新任務到來時，對每個節點預演「若放這裡，會多出多少不可用閒置、回應時間多少」，據此選節點；高流量時把會害後續推論違反 SLO 的訓練任務往後排；執行時再做記憶體檢查，必要時等待或把 KV cache 卸到 CPU。
- 決策變數：
  - 放置：每個任務派給哪個節點（task-level）；負載輕時會把工作集中到較少節點（圖 8：4 個節點中實際啟用幾個）。
  - 順序：全域佇列中訓練任務是否降優先（queue-level deprioritization）。
  - 執行期：每個 stage 前向之前是否等待、等待逾時是否卸載 KV cache／中間 activation 到 CPU。
  - 文中另建議依離線剖析調整訓練率（訓練任務占比），但這是給實務者的建議，不是排程器自動決定。
- 決策訊號：
  - 離線剖析的延遲係數：stage 級執行時間 `Δ_F = η_F^n · C · ℓ²`、`Δ_B = η_B^n · C · ℓ²`（C 批次大小、ℓ 查詢長度、η 為硬體相關係數）。
  - 離線剖析的記憶體門檻 `M_threshold = κ · M_peak`（κ 為安全係數）與最大等待時間 `T_max`。
  - 線上：任務到達時間 a、長度 ℓ、批次 C；各節點佇列中已規劃任務的起訖時間（執行後以實際軌跡校正）。
  - 節點歷史查詢長度的平均與標準差（長度一致性 LC）。
- GPU 共用的底層手段：**同一行程內的多執行緒、stage 級先後排程**。§V-A：建在 vLLM 與 DeepSpeed 之上（model parallelism 與 pipeline parallelism），加 FlashAttention；"We realize asynchronous execution of stages using Python concurrent library."；每個節點是一個多執行緒執行環境，"each thread is assigned to manage a stage of the instance pipeline"，由該執行緒依前向／反向相依關係執行該 stage 的工作。原文未提 MPS、MIG、time-slicing 或任何 CUDA 層隔離；訓練與推論共用同一份模型權重，不是兩個獨立行程分一張卡。同一張 GPU 上前向與反向是否真的同時在跑，從演算法 1 看是以時間區間錯開（forward 開始時間被推到干擾它的 backward 結束之後）。
- 演算法要點：
  1. 執行預演（Algorithm 1 ComputeIdleness，§IV-B）：對節點 n 的每個 stage s，新任務的前向起點＝max（自己在 s−1 的前向終點，前一任務在 s 的前向終點）；再檢查佇列中待做的訓練反向：若新前向能在該反向開始前做完就插進空檔，否則把前向起點推到該反向結束。累計得到「閒置增加量」II（把原本可用的閒置變成不可用的量）與回應時間 R（到達到前向完成）。
  2. 節點評分（§IV-C）：閒置收益 `IP = −max(II/S − (a − a[−1]), τ)`（S＝每節點 GPU 數，a − a[−1]＝與前一任務的到達間隔，τ＝門檻）；長度一致性 LC＝新任務長度 ℓ 在該節點歷史長度常態分布（μ、σ）下的密度；節點優先分數 `f = (IP + λ2·LC) / (λ1·R)`，任務派給 f 最高的節點。
  3. 佇列級降優先（式 4）：若某訓練任務會使其後一個推論任務在所有節點上的最小預估回應時間超過 SLO 目標 τ_R（例："5× inference latency"），就把該訓練任務降優先。
  4. 執行期記憶體感知（Algorithm 2）：每個 stage 前向前檢查記憶體是否低於 M_threshold，不足就每 Δt 等一次；等超過 T_max 就把該任務的 KV cache（及中間 activation）卸到 CPU；執行後用實際起訖時間校正佇列中的預測路徑。
  5. 推論批次（Algorithm 3）：FCFS continuous batching，最大批次 C、最大等待 T_w（預設 0.5× inference latency）；遇到需要反向的請求就截斷批次。自迴歸生成採 iteration-level 混批：prefill 可跨節點分派，decode 留在其 prefill 所在節點。
  6. 模型更新：共置方法下各節點只用本地訓練任務更新本地模型（"a decentralized strategy similar to federated learning"），節點間不同步權重；SEPARATE 基線則每 100 個訓練任務 checkpoint 一次並載入推論節點。
  - λ1、λ2、τ、κ、T_max、Δt 的採用值：原文未列（§VI-G 只有參數掃描圖）。

## 3. 實驗環境
- 硬體：兩組測試床，各 4 台伺服器（節點）。
  - GPT 系列模型：4 台伺服器，每台 2 張 NVIDIA RTX 6000 Ada（48 GB）、64 AMD EPYC-7543 CPU cores、2 TB memory。（§I 稱之為 "A6000 GPUs"。）
  - Llama 系列模型：4 台 AWS EC2 伺服器，每台 2 張 NVIDIA A100（80 GB），以 NVLINK 兩兩相連。
  - 合計每組 8 張 GPU、4 節點。
- 軟體：vLLM、DeepSpeed、FlashAttention、Python concurrent。編排（Kubernetes／Ray）：原文未述。
- 推論工作負載：GPT-400M／GPT-1.4B／GPT-2.5B（RTX 6000 Ada 上）、Llama-8B／Llama-13B／Llama-70B（A100 上）。表 II（大小、層數、hidden、前向、反向）：GPT-400M 1.0GB／12／768／0.03s／0.04s；GPT-1.4B 2.3GB／24／1024／0.08s／0.09s；GPT-2.5B 4.5GB／36／1280／0.12s／0.14s；Llama-8B 13GB／32／4096／0.11s／0.15s；Llama-13B 26GB／40／5120／0.24s／0.36s；Llama-70B 132GB／80／8192／0.73s／1.05s。請求率掃到 150 rps。SLO：TTFT 不超過 5× forward latency（"proportion of inference tasks whose TTFT meet a SLO deadline of 5× forward latency"，§VI-A）。§VI-E 的生成實驗用 GPT-2.5B、KV cache 記憶體池 1000 tokens、訓練率 50%。
- 訓練工作負載：同一模型的持續重訓（alignment fine-tuning），資料集 HH-RLHF 與 SHP；每次線上測試取 1,000 個 query-reference pairs；訓練率（佇列中訓練任務比例）掃 10%–90%。是全參數微調還是 LoRA、損失函數、最佳化器、學習率：原文未述。品質指標是「average inference decoding loss」。
- 負載如何隨時間變化：
  - 合成：Poisson 過程，到達間隔取指數分布（平均為請求率倒數）。
  - 真實：由 LMSYS Chatbot Arena trace 取樣，"re-scale the real-time stamps to a time window"，期間混入訓練樣本湊成共 1,000 個樣本。
  - 無日週期實驗。
- 對照基線：SEPARATE（依訓練率把節點切成訓練節點與推論節點，`N_train = ⌊N·α + 0.5⌋`，各自 RR）；MIX-RR（即 NAIVEMIX，所有任務 RR 分派）；MIX-LUF（Lowest Utilization First，量 GPU 利用率後派給最低者）。動機章另有 SEPARATE (2-2)／(1-3)／(dynamic)。
- 指標與主要結果（數字照原文）：
  - 動機（圖 1，Llama-8B、8 張 A100、LMSYS 負載）：SEPARATE (2-2) 推論平均利用率 13.62%、訓練 29.16%；(1-3) 為 14.28% 與 27.78%；dynamic 平均 26.43%；NAIVEMIX 平均 31.88%；LeMix 平均 53.91%（圖 1e 標示；正文說比 NAIVEMIX 高約 22%）。
  - 總結：相對 SEPARATE 吞吐最多 3.53×、inference loss 最多 0.61×、SLO 達成最多 2.12×（Llama-70B、高訓練率）。
  - 真實負載：累計 E2E 延遲相對 SEPARATE 最多降到 0.43×；低訓練率（如 10%）跑兩個較小模型時 LeMix 只配置 2 個節點；Llama-8B 的 Node 1 平均回應時間最多降到 0.22×。
  - 長度異質性（GPT-2.5B、150 rps）：LeMix 的 inference loss 最多增 1.03×、延遲最多增 1.13×。
  - 生成效率（GPT-2.5B）：TTFT 最多 0.43×、TBT 最多 0.50×（相對 SEPARATE）。
  - 消融（Llama-70B）：去掉離線剖析吞吐最多降到 0.82×，75% 訓練率下 loss 由 3.3 升到 3.6；去掉降優先，SLO 達成在 100 rps 由 95% 掉到 30% 以下、150 rps 為 0%；去掉記憶體感知，100 rps 的 SLO 達成由 95% 掉到 55%，80 rps 吞吐由 8 降到 6。
  - 排程開銷（表 III，50 rps、訓練率 50%）：Latency (ms) Separate 1.4e-2、RR 1.5e-2、LUF 76、LeMix 的 EP／RA／MS 為 1.4e-1／1.4e-2／5.6e-2；Memory (MB) 1.6、1.8、727.5、9.6／1.9／1.8。
- 實測或模擬：實測（兩組真實 4 節點叢集）；負載為合成 Poisson 與重新縮放的真實 trace。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】【改推論端（解析度、批次、提早退出…）】
- 程度說明：
  - 改 runtime：訓練不是獨立工作，而是被拆成逐 stage 的前向／反向，與推論前向在同一個模型實例、同一組 stage 執行緒中由 LeMix 排程。要在 vLLM＋DeepSpeed 之上自建執行層；使用者原本的訓練程式無法直接沿用。改動行數：原文未述。
  - 控制訓練執行：訓練任務以「一個任務（一次前向＋反向）」為單位排程，可被降優先、其反向的時間區間被用來決定推論前向何時開始。
  - 改推論端：continuous batching 的批次大小與等待時間、KV cache 卸載到 CPU。
  - 模型結構不改；但各節點各自更新、不同步，等於各節點的模型會分岔。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高（完整多節點版不可行；只能做縮小或模擬版）。
- 需要而我們有的：2 張 A40（46 GB）可組成「一個節點、2 個 stage」，與原文每節點 2 GPU 的形狀相同；GPT-400M／1.4B／2.5B 等級的模型（1.0–4.5 GB）與 Llama-8B（13 GB）、Llama-13B（26 GB）在記憶體上放得下；HH-RLHF、SHP、LMSYS-Chat-1M 為公開資料（LMSYS 資料集需在來源處同意條款）。不需要 MPS 或 MIG。
- 需要而我們沒有的：
  - 4 台伺服器、共 8 張 GPU 的多節點叢集——LeMix 的主要貢獻（節點選擇、把負載集中到較少節點）需要多個節點才有意義，我們只有一台主機。
  - A100 80 GB 與 NVLINK；Llama-70B（132 GB）超過我們 2×46 GB。
  - 程式碼未見公開；η、κ、T_max、λ、τ 的值與訓練設定未述。
- 可行的替代方式與會損失什麼：
  - 把 2 張 A40 當成「2 個節點、各 1 個 stage」：可重現節點選擇與降優先邏輯，但 S=1 時沒有 pipeline、沒有 far dependency，「pipeline idleness」這半個動機消失。
  - 把 2 張 A40 當成「1 個節點、2 個 stage」：可重現 stage 級的前向／反向交錯與記憶體 wait-or-drop，但沒有節點選擇可做。
  - 用離散事件模擬器（以我們量到的前向／反向時間當 η）重現 4 節點排程結果：能比較排程政策，但不是實機數字。
  - 用 MPS 把一張 A40 切成多個份額假裝多節點：原文不是這種共用方式，結果不能與原文直接對照。
- 粗估工作量：實機縮小版約 3–5 週（自寫 stage 級執行層與三個基線 2–3 週、剖析與實驗 1–2 週）；純模擬版約 1–2 週。

## 6. 對我們有用的地方
- 可借的機制：(a) 佇列級降優先的判準——「若這個訓練任務會使下一個推論任務的最小預估回應時間超過 SLO，就往後排」，是一個不需改模型的准入規則，可直接套到我們「訓練 pod 何時可以開跑」的決策；(b) wait-or-drop：記憶體不足先等，逾時才卸載；(c) 預測路徑執行後用實測校正。
- 可當基線：SEPARATE（靜態分節點）、MIX-RR、MIX-LUF 三個對照組的定義清楚，容易在我們 2 張卡上重做（例如「一張訓練一張推論」對「兩張都混」）。
- 可引的數字：靜態分離下推論節點平均 GPU 利用率 13.62%、訓練 29.16%；動態切換分割也只到 26.43%；LUF 因查詢 GPU 利用率每次排程 76 ms、727.5 MB，反而拖慢高流量——這支持「排程器不要在關鍵路徑上輪詢 GPU 指標」。
- 與我們場景的差異：LeMix 的訓練與推論是同一個模型（訓練完推論立即受益），且是資料中心多節點、模型切 stage；我們是不同模型、單主機、pod 級共用。它的 SLO 是相對值（5× forward latency、TTFT），不是固定毫秒期限；也沒有日週期負載。

## 7. 疑點與待確認
- 模型名稱：文中稱「Llama-8B／13B／70B」並引用 Llama 2 論文 [26]，而 Llama 2 公開的規模是 7B／13B／70B；「Llama-8B」確切是哪個權重未述。「GPT-400M／1.4B／2.5B」引用的是 DialoGPT [49]，實際來源權重也未述。
- GPU 名稱前後不一：§I 與圖 2 寫 "A6000"／"RTX A6000"，§VI-A 測試床寫 "NVIDIA RTX 6000 Ada GPUs (48 GB)"。
- 圖 4、圖 7 的示意圖每節點畫 3 個 stage（S1–S3），實際測試床每節點只有 2 張 GPU；Llama-70B（132 GB）如何放進每節點 2×80 GB＝160 GB 並同時做反向傳播（需要 activation 與梯度的記憶體），原文未說明（是否量化、是否只訓練部分參數）。
- 訓練細節幾乎沒寫：全參數或 LoRA、損失、最佳化器、每個「訓練任務」含幾個樣本都未述；"inference loss" 的絕對值（如 2.5、3.3、3.6）對應什麼損失也未述。
- 各節點獨立更新、互不同步，卻以整體「average inference loss」評比；各節點模型分岔對服務一致性的影響未討論。
- 請求率掃到 150 rps，但圖 11 的吞吐單位是 task/s 且數值為個位數到數十（正文舉例 4.5 task/s、"from 8 to 6 at 80 rps"）；到達率遠高於完成率時佇列如何處理（是否固定 1,000 個任務跑完為止）需回頭對圖確認。
- 式 (1) 的 IP 定義 `−max(II/S − (a − a[−1]), τ)` 與 τ 的語意（"idleness tolerance threshold"）在正文只有一句說明，τ 的單位與採用值未述。
- "To our knowledge, this is the first work to uncover and exploit the opportunities of joint LLM inference and training" 為作者自述，筆記不採為事實判斷。
- 我讀的是 arXiv v1；RTSS 正式版是否補了上述細節未核對。
