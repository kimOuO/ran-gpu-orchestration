# MACE（2025 arXiv）

## 0. 基本資料
- 完整標題：MACE: A Hybrid LLM Serving System with Colocated SLO-aware Continuous Retraining Alignment
- 作者／單位：Yufei Li、Yu Fu、Yue Dong、Cong Liu／University of California, Riverside
- 發表：arXiv 預印本，arXiv:2510.03283v1 [cs.LG]，首版日期 2025-09-28（原文頁首與 arXiv 頁均載「28 Sep 2025」；編號前四碼雖為 2510，但首版提交日在 9 月，故檔名用 2025-09）。arXiv 頁 Comments 欄只寫「14 pages, 15 figures」，未載任何會議或期刊。連結：https://arxiv.org/abs/2510.03283
- 程式碼是否公開：未見（原文無連結；arXiv 頁無程式碼連結；一次網路搜尋未找到 repo）
- 核對程度：✓ 讀過全文（正文 §1–§9＋附錄 A、B；參考文獻略過）。讀取來源：本機 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/llm/raw/2510.03283.txt`（表格數字另對照同層 `txt/2510.03283.txt`）。注意：圖中的數值（長條上的倍率）在純文字中是散的，本筆記只引正文句子裡寫明的數字。

## 1. 提出的問題
- 邊緣伺服器上的 LLM 要服務延遲敏感的請求，同時使用者資料不斷變化（偏好、安全容忍度），模型需要頻繁重訓（文中說 every 30–60 seconds）來維持「對齊」（alignment）。邊緣 GPU 容量有限，推論與微調擠在同一張卡上會互相拖累。
- 作者把既有做法歸為兩類：週期式重訓（Periodic，推論優先，模型更新被延後、請求用舊模型回答）與連續同步重訓（Continuous/Sync，微調一來就搶占推論，造成推論停滯與 SLO 違反）。
- 即使用 LoRA 這類參數高效微調，反向傳播仍與自迴歸解碼衝突；加上輸入長度不一、到達率變動造成的記憶體／時間「碎片」，使 GPU 利用率低。
- 作者主張要在「iteration（一次 token 步）」這個粒度上把 prefill、decode、fine-tune 三種工作一起排進同一個 iteration。
- 引文：
  - "Existing retraining strategies either delay model updates, over-commit resources to retraining, or overlook iteration-level retraining granularity."（Abstract）
  - "However, co-running fine-tuning and inference on a resource-constrained GPU introduces a fundamental scheduling dilemma."（§1 Introduction）

## 2. 方法
- 核心想法：延伸 continuous batching（Orca 式的 iteration-level 排程），把微調（LoRA＋DPO 損失）當成與 prefill、decode 並列的第三種工作，每個 iteration 用「記憶體為箱、延遲為寬」的 best-fit 裝箱，把三種工作混裝；再用 prefix sharing 與 KV cache 剪枝替推論省記憶體／時間，騰出空間給微調。
- 決策變數：
  - 每個 iteration 的批次組成（哪些 prefill／decode／fine-tune 任務進入下一個 bin）。
  - 每個任務的動態優先權（決定出隊順序）。
  - 快取管理：哪些 prefix KV 要 LRU 卸載、每個 attention head 分到多少 KV 容量、哪些位置被剪。
  - 微調任務是否繼續（CheckEnd：DPO loss 是否仍高於門檻）。
- 決策訊號：
  - 離線剖析的每類工作記憶體／延遲（§7："we rely on offline profiling to characterize prefill/decode latencies under different batch sizes and context lengths"）。
  - 任務類型、入隊時間（等待越久優先權越高）、微調樣本的 DPO loss（對齊獎勵）。
  - bin 的剩餘記憶體與 bin 內最大延遲。
- GPU 共用的底層手段：**同一行程內、應用層的 iteration 級排程**。原文未提 MPS、MIG、time-slicing 或任何 CUDA 層隔離 API。§5 描述為 thread pool：一個 producer thread 收請求、一個 scheduler thread 算優先權並組批、"a bin allocator maps scheduled jobs to physical GPU sessions"、多個 executor thread 非同步執行。推論引擎是 vLLM（PagedAttention、FlashAttention）；微調用每使用者／每領域一個 LoRA adapter，共用凍結的基底模型。「GPU sessions」具體是什麼（同一 CUDA context 的多執行緒、或多個 stream）原文未述。
- 演算法要點：
  1. 優先權（§4.1）：`P_w(t) = π_w + δ_w · (t − t_arr)`，w ∈ {prefill, decode, ft}。基底優先權 π_decode > π_prefill > π_ft（推論優先），成長率 δ_ft > δ_prefill > δ_decode（避免微調餓死）。微調另加對齊獎勵：`P_ft^total(t) = P_ft(t) + γ · L_DPO(x, y+, y−)`，損失越大（越不對齊）越優先。
  2. 裝箱（§4.2，Algorithm 1）：依優先權出隊；估任務的 (記憶體 m, 延遲 ℓ)；在現有 bin 中找放得下且分數最小者，分數 `f = λ1·|B_i.free_memory − m| + λ2·|B_i.max_latency − ℓ|`；放不下就開新 bin。當第一個 bin 的記憶體 ≥ τ_mem·P 或任務數 ≥ τ_task 就停止。只執行第一個 bin（B1），其餘 bin 的任務更新優先權後推回佇列。
  3. 執行後 CheckEnd：推論看是否產生 [EOS] 或達最大步數；重訓看 DPO loss 是否仍高於預設門檻；未完成者帶新優先權重新入隊。
  4. Prefix sharing（§4.3）：對進行中的推論請求建 Trie，DFS 走訪共同執行共享前綴，內部節點快取 KV；併發高時 LRU 卸載。
  5. Decode KV 剪枝（§4.3）：每步算各 head 輸出的 L2 範數，維護滾動平均 ā_h，按 `w_h = ā_h / Σ_j ā_j`、`C_h = ⌊w_h · C_total⌋` 分配每個 head 的 KV 容量；剪除條件 `t − t_last_used > W ∨ ‖a_t,h‖₂ < τ`。
  6. 重訓目標：DPO（Direct Preference Optimization），資料為 (x, y+, y−) 偏好對；對齊指標為 win rate 與 CLPD（對數機率差）。
  - 各超參數（π、δ、γ、λ1、λ2、τ_mem、τ_task、W、τ、DPO 門檻、LoRA rank、學習率）的實際數值：原文未述。

## 3. 實驗環境
- 硬體：一台伺服器配 NVIDIA A6000 Ada GPU（48 GB VRAM）；一台邊緣裝置 NVIDIA AGX Orin（32GB LPDDR5）。皆為單 GPU、單節點（§7 自述 "Our current design and evaluation focus on a single edge server"）。CPU、主機記憶體：原文未述。
- 軟體：vLLM 為推論引擎＋FlashAttention；LoRA 微調；多執行緒 thread pool。編排（Kubernetes／Ray）：原文未述。作業系統、PyTorch／JetPack 版本：原文未述。
- 推論工作負載：A6000 上跑 Mistral-7B；AGX Orin 上跑「Mistral-3B」（圖 5b、圖 10b 標題如此寫）。§1 另說用了 "Mistral-7B and LLaMA3-8B"，但我在評估章節未見 LLaMA3-8B 的結果。請求為 Poisson 到達；消融圖 12 橫軸請求率 50–150 rps。SLO：TTFT 不超過 5× forward latency（"proportion of inference tasks whose TTFT meet a SLO deadline of 5× forward latency"，§6.3）。
- 訓練工作負載：同一模型的 LoRA 微調，DPO 損失；資料集 Anthropic HH-RLHF（無害性）與 StanfordNLP SHP（有用性，385k comparisons across 18 topics）。重訓任務是請求流中的一個比例（retrain rate，10%–50%；"typically less than 50%"）。圖 13 的併發限制舉例：inference batch size ≤ 50、train ≤ 2。每次微調的步數、樣本數、LoRA 設定：原文未述。
- 負載如何隨時間變化：合成。"Inference requests are generated as a Poisson arrival process ... and additional fraction of them (i.e., retrain rate ...) are retraining jobs."（§6.1）。摘要與 §1 稱 "trace-driven evaluation"／"real-world traces from personalized chat datasets"，但 §6.1 描述的是 Poisson 合成到達＋兩個資料集的內容；無日週期。
- 對照基線：
  - Ekya（週期式：固定間隔搶占推論做重訓，重訓期間推論排隊）。
  - AdaInf（連續式：重訓任務在 FIFO 佇列中最高優先，可搶占或延後推論）。
  - 兩者皆是作者依其策略重現在 LLM 場景的排程政策（原系統為影像場景）；動機章另有 No retrain／Periodic／Continuous／Hybrid 比較。
  - 消融：MACE/Bin（關閉記憶體感知裝箱，固定最大批次＋FIFO）、MACE/Prefix（關 prefix sharing）、MACE/Prune（關 KV 剪枝）。
- 指標與主要結果（數字照原文）：
  - 動機（§3.1，圖 2）：RLHF 上週期重訓 win rate 最多 1.19×、連續重訓 1.24×（相對不重訓）；CLPD 分別 2.47× 與 3.17×。
  - 動機（§3.2，圖 5）：A6000 平均 GPU 利用率 Periodic 17.8%／Continuous 21.1%／Hybrid 27.7%；Hybrid 延遲 TTFT 0.62×–0.86×、TBT 0.59×–0.85×、FT 0.68×–0.86×。AGX Orin 平均利用率 Periodic 82.7%／Continuous 80.6%／Hybrid 85.2%；相對 Periodic 只有邊際改善（TTFT 0.92×–0.98×、TBT ∼1.01×、FT 0.97×–0.98×）。
  - 對齊精度（§6.2）：SHP 上相對 AdaInf win rate 最多 1.03×、CLPD 1.21×；RLHF 上 win rate 最多 1.02×、CLPD 1.34×。
  - 吞吐（§6.2）：A6000 上於 10% retrain rate 相對 AdaInf 最多 1.46×；AGX Orin 上平均 1.12×。
  - 延遲（§6.2）：相對 AdaInf，A6000 上 prefill 延遲降 63%，邊緣裝置上 decode 延遲降 30%。
  - 消融（§6.3）：MACE/Bin 在高負載 SLO 達成率跌到 20% 以下；MACE/Prefix 在 150 rps 比完整版低 35–40%；CLPD 完整版比 MACE/Prefix 高最多 8%、比 MACE/Bin 高 15%；MACE/Prune 的 CLPD 反而最高（剪 KV 會犧牲精度）；吞吐完整版 over 225 tok/sec，MACE/Prune 與 MACE/Prefix 低 7–11%，MACE/Bin 低 17.6%。
  - 排程開銷（表 1）：Latency (ms) Ekya 3e-2、AdaInf 8e-2、MACE 的 PA／IB／CM 分別 1.1e-1／1.2e-1／1.5e-1；Memory (MB) 0.6、2、3.5／4.5／4。
- 實測或模擬：實測（兩種真實硬體）；負載為合成 Poisson。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】【改模型結構或換模型】【改推論端（解析度、批次、提早退出…）】
- 程度說明：
  - 改 runtime：微調不是獨立的訓練行程，而是被嵌進推論服務的 iteration 迴圈，由同一個排程器逐 iteration 決定是否執行一步微調。這等於要在 vLLM 之上加入反向傳播路徑與 LoRA 更新，使用者無法沿用原本獨立的訓練程式碼。改動行數：原文未述。
  - 控制訓練執行：微調任務以「一個 iteration」為單位排程、可被延後、依 DPO loss 門檻決定是否續排。
  - 改模型：訓練端限定為 LoRA adapter（基底凍結），訓練目標限定為 DPO。
  - 改推論端：KV cache 依 head 範數剪枝（消融顯示會犧牲 CLPD）、prefix sharing、動態批次大小。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中（A6000 伺服器那一半）；AGX Orin 那一半不可行。
- 需要而我們有的：單張 46 GB 的 A40（與 A6000 Ada 48 GB 記憶體量接近，可跑 Mistral-7B 推論＋LoRA）；可下載的公開模型（Mistral-7B）與公開資料集（HH-RLHF、SHP）；vLLM 可自行安裝；可改訓練程式與框架。本方法不需要 MPS 或 MIG。
- 需要而我們沒有的：
  - NVIDIA AGX Orin（我們沒有 Jetson／SoC），邊緣那組結果（利用率 82–85%、吞吐 1.12×）無法重現。
  - MACE 的程式碼未見公開；超參數數值、LoRA 設定、DPO 門檻、「Mistral-3B」是哪個模型都未述。
  - A6000 Ada 與 A40 算力不同（世代不同），絕對數字不可比。
- 可行的替代方式與會損失什麼：
  - 只做 A40 單卡版：自寫一個「iteration 迴圈＋優先權佇列＋記憶體 best-fit」排程器，推論用 HuggingFace／vLLM、微調用 PEFT LoRA＋DPO。損失：無法對照原文邊緣裝置的「算力飽和」結論，只能得到類似 A6000 的「碎片主導」情境。
  - Orin 的「算力受限」情境可用 MPS 的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 把 A40 壓到小份額來近似，但 Orin 是統一記憶體的 SoC，記憶體行為不同，這只是近似。
  - 若把概念搬到我們的小模型（波束預測 CNN、通道估測 Transformer），prefix sharing 與 KV 剪枝不適用，只剩「優先權＋裝箱」那部分可借。
- 粗估工作量：約 2–4 週（下載模型與資料 1–2 天；自寫 hybrid 排程器並把 LoRA 反向步嵌入推論迴圈 1–2 週；Ekya／AdaInf 式基線政策與實驗 1 週）。若只重現「優先權＋裝箱」而不做 prefix／KV 剪枝，約 1–2 週。

## 6. 對我們有用的地方
- 可借的機制：三類工作的動態優先權公式（基底優先權推論高、時間成長率訓練高）是一個很簡單的防餓死設計；把「訓練樣本的損失」加進訓練任務優先權（γ·L_DPO）可對應我們「精度下降越多越該重訓」的訊號。
- 可引的數字：同一方法在伺服器 GPU 與邊緣 SoC 上效果差很多——A6000 利用率只有 17.8–27.7%，排程有空間；Orin 已 80% 以上，排程只有邊際改善。原句："In short, on compute-constrained edge platforms, scheduling refinements mainly ensure that continuous training does not worsen inference latency, while the overall improvement remains bounded by hardware ceilings."（§3.2）。這與我們「併發買不到算力」的量測方向一致，可作為旁證。
- 可當基線的分類法：Periodic（推論優先）／Sync（訓練搶占）／Hybrid（同 iteration 混裝）三分法，可對應我們的排程對照組。
- 與我們場景的差異：MACE 是「同一個模型、同一行程」內的共置，訓練與推論共享權重，微調完下一個 iteration 推論就受益；我們是不同 pod、不同模型在同一張卡上（MPS／分時）。MACE 的 SLO 是相對值（5× forward latency）且為 TTFT，不是固定毫秒期限。

## 7. 疑點與待確認
- 表 1 與正文的開銷數字不一致：表 1 的 MACE 延遲為 1.1e-1～1.5e-1 ms，正文卻寫 "introduces ∼15 ms/request overhead, about 5× higher than Ekya" 且 "adds ∼7 ms/request additional overhead" 相對 AdaInf；又說這 "negligible (<0.1%) compared to typical request execution time (which ranges from tens to hundreds of milliseconds)"——15 ms 相對數十至數百 ms 不會小於 0.1%。單位或數量級待確認。
- 表 1 標題寫 "PA, IB, CM mean without prioritization ..., iteration-level batching ..., and cache management"，「without」的意思（是各元件單獨的開銷，還是移除該元件後的開銷）不清楚。
- 「Mistral-3B」（AGX Orin 上使用）是什麼模型原文未說明；§1 提到的 LLaMA3-8B 在評估章節未見對應結果。
- 摘要說 "trace-driven evaluation"、§1 說 "real-world traces"，但 §6.1 的到達過程是 Poisson 合成；沒有說明用了哪個真實到達 trace。
- 附錄 Algorithm 2（Continuous Batching）第 6 行遇到 `r.require_backward` 的請求就 break、不加入批次，這與正文「把 fine-tune 與 decode 裝進同一個 iteration」的說法如何銜接未說明；附錄並寫 "backward-pass requests are scheduled with higher priority"，與 §4.1 的 π_ft 最低似乎相反。
- §5 有一句不完整："Preemption-aware iteration batching: schedules batches with least ."（原文即斷在此）。
- 「同一 iteration 內共置」在 GPU 上到底是同一個前向批次、還是多執行緒同時發 CUDA 工作（"physical GPU sessions"），原文未述；這決定了它算「同行程排程」還是「同行程併發」。
- Ekya、AdaInf 基線是作者簡化重現的政策（Ekya＝固定間隔阻塞式重訓、AdaInf＝重訓最高優先 FIFO），與原系統的完整設計不同，比較結果應以此理解。
- 請求率到 150 rps 對單張 GPU 上的 7B 模型很高，輸出長度上限等設定原文未述。
- 未載會議／期刊；arXiv 編號為 2510 但首版日期為 2025-09-28，檔名採 2025-09，主持人若要依編號統一可改 2025-10。
