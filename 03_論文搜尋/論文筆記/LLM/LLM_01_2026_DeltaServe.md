# DeltaServe（2026 arXiv）

## 0. 基本資料
- 完整標題：DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning for LLMs
- 作者／單位：Jiaxuan Chen、Ye Yuan、Xue Liu、Oana Balmau（McGill University）；Jianshu She、Qirong Ho（MBZUAI）；Rajat Ghosh、Karan Gupta（Nutanix, Inc.）。
- 發表：arXiv 2607.28848v1 [cs.DC]，2026-07-30；https://arxiv.org/abs/2607.28848 。原文未載會議資訊。
- 程式碼是否公開：原文自稱已開源（Sec. 1："we release it as open source"），但全文沒有附 repo 連結；做了一次網路搜尋（2026-11）未找到。記為「原文稱開源，連結未見」。
- 核對程度：✓ 讀過全文（§1–§5，無附錄；參考文獻略過）。讀取來源：本機 PDF 轉文字 `scratchpad/llm/raw/2607.28848.txt`、版面版 `txt/2607.28848.txt`。Figure 5–8 讀到圖上的文字標註（平均延遲、FT 吞吐、SLO 達成率）與內文，曲線本身沒看。

## 1. 提出的問題
LLM 服務照尖峰配置，離峰時 GPU 大量閒置；作者給的 Nutanix 生產 trace（coding co-pilot 類服務）20 分鐘視窗平均負載約為配置容量的 60%。既有的兩條路都補不了這個洞：改善推論管線本身（Splitwise、Orca）不會回收「請求流低於尖峰」時的閒置；用分時或 MIG／MPS 共置另一個工作，粒度太粗，跟不上次秒級的推論波動。LoRA 微調與推論共用凍結骨幹，是合適的填充工作，已有 LLMStation 與 FlexLLM 兩個系統，但作者認為各有不足，而且都是「另起一套服務系統」，難以加到已在線上跑的引擎裡。
- 引文（Sec. 1）："these mechanisms operate at granularities far too coarse to track the sub-second fluctuations of inference demand without violating latency targets."（指 temporal time-slicing 與 NVIDIA MIG、MPS）
- 引文（Sec. 1）："A co-serving technique that is tied to one engine’s internals, or that requires substantial re-engineering to adopt, is unlikely to be used in practice."
- 引文（Sec. 1，對前作的批評）："LLMStation’s decode fusion is constrained by tight per-step time-per-output-token (TPOT) budgets and a latency cache that does not distinguish CUDA-graph from eager execution, while FlexLLM’s chunked training pays substantial per-chunk data-movement overhead."

## 2. 方法
- 核心想法：LoRA 微調的前向與推論 prefill 是同一種計算，所以把每個微調樣本偽裝成「只做一步 prefill、不產生輸出」的請求，掛在一個保留的訓練用 adapter 上，塞進宿主引擎本來就要送出的推論 batch 裡一起算；前向時用 hook 把各層輸入的 activation 存到共享顯存。反向傳播交給另一個 GPU 子行程（在 CUDA MPS 下）去做，並在每個 transformer 層邊界讓位給推論。塞多少微調樣本，由一個解析式延遲模型對照 TTFT／TPOT 餘裕決定。
- 決策變數：每個排程步驟要併入哪些微調樣本（多少 token）；反向子行程此刻可不可以用 GPU（grant flag）；純微調的前向步驟要不要中止。
- 決策訊號：解析式延遲模型的預測（離線剖析初始化、線上以宿主回報的步驟時間持續重新擬合）；最早到達請求的剩餘 TTFT 預算；進行中 decode 的 TPOT 預算；activation 緩衝區剩餘容量；反向子行程是否在跑。
- GPU 共用的底層手段：兩種並用。
  - 前向：**同一行程、同一個 forward batch 內共批**，走宿主引擎既有的 multi-LoRA batching 路徑與 kernel（Sec. 3.2 "The sample executes through the host’s existing multi-LoRA forward path, using the same pipeline as inference requests."）。這是 batch 級（整個樣本序列），不是 FlexLLM 的 token 視窗級。
  - 反向：**獨立 GPU 子行程＋CUDA MPS**。Sec. 3.1 "an add-on process launched alongside the inference engine under a CUDA MPS control daemon"；Sec. 3.2 "We use a subprocess rather than an additional CUDA stream so that inference and backward execution maintain distinct CUDA contexts [31], reducing launch-path contention and interference with latency-critical inference while allowing backward kernels to execute concurrently with inference."
  - 行程間共享顯存：骨幹、微調 adapter、activation 緩衝區以 "Zero-copy CUDA IPC"（Figure 2）映射進子行程，Sec. 3.2 "using inter-process shared GPU memory. It can therefore access all tensors required for training without interprocess copies."
  - MPS 的參數（是否設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 等份額）原文未述；隔離靠的是應用層的 grant flag，不是 MPS 份額。
- 演算法要點：
  - 延遲模型（Sec. 3.3）：含 prefill 的步驟 T ≈ α·Σ_i (n_i + B_d)² + β·(T_in + B_d) + γ·T_ft + ε·K + c（式 I；n_i＝各 prefill 請求的 prompt 長度、B_d＝進行中 decode 請求數、T_in＝Σ n_i、T_ft＝併入的微調 token 數、K＝KV cache 總量）；純 decode 步驟 T ≈ β′·B_d + ε′·K + c′（式 II）。
  - CUDA graph 感知：推論步驟可從宿主擷取好的 CUDA graph 重放，但帶微調 token 的步驟因 activation hook 無法在重放的 graph 內執行而被迫 eager；兩種模式在小 batch 下延遲差近一個量級，所以式 I 擬合兩組係數，預測時依宿主自己的 graph／eager 決定選用。
  - TTFT 預算（式 III）：Δ_budget = T_SLO − (t_now − t_arrival)，取最早到達的請求。TPOT 餘裕＝T_tpot − 被這一步延後的 decode 工作的預測成本。Δ 取兩者較小者。
  - 准入（Algorithm 1）：反向在跑、緩衝區滿、微調池空，或宿主不做 prefill-decode 混批而這一步只有 decode → 不併入。純推論 batch 的預測已超過 Δ → 不併入。否則依 token 長度由短到長貪婪加入微調樣本，直到預測超過 Δ 或緩衝區不夠；被選中的樣本立即 claim（保留緩衝、移出池）。
  - activation 擷取（Sec. 3.2）：預設只存每層的 residual-stream 輸入，反向時由此重算該層；8B 模型（32 層、hidden 4096、fp16）約每個微調 token 0.25 MB。顯存夠可多存層內中間值，不夠可卸到主機記憶體。
  - 反向子行程（Sec. 3.2）：阻塞等待任務 → 讀共享 activation、由存下的 hidden state 重建 logits、算 loss 與 LoRA 梯度、直接更新共享的 adapter 權重 → 釋放緩衝。反向進行中不再併入新的微調樣本，避免 activation 被覆寫。
  - 反向搶占（Sec. 3.4）：共享的 GPU-grant flag，子行程在每個 transformer 層邊界檢查；推論行程在任何含 prefill token 的前向步驟之前清掉、之後恢復。結果是 prefill 最多等一層的反向 kernel；decode 步驟則允許與反向同時跑（理由：decode 受記憶體頻寬限制，留有運算餘裕）。
  - 純微調前向的中止（Sec. 3.4）：沒有推論工作時可發只含微調樣本的前向步驟；途中有推論請求到達就設 abort，hook 在層邊界停下、丟棄部分 activation、把樣本放回池。
  - 校正（Sec. 3.4）：宿主初始化完成、開始收請求前，用合成 batch 走同一條排程與前向路徑做剖析（掃 prefill 總長、固定總長下改變切分以分離二次項與一次項、decode batch×KV 長度的格點、加不同數量微調 token）；服務期間定期重新擬合。

## 3. 實驗環境
- 硬體：兩組。(1) 單張 NVIDIA RTX 5090（32 GB）＋16 核 AMD Ryzen 9 9950X＋64 GB DRAM；(2) 一台 4×NVIDIA A100（40 GB）伺服器＋24 核 Intel Skylake Xeon 2.20 GHz＋340 GB DRAM。單主機，無多機。
- 軟體：vLLM 0.21.0（主要實作）、SGLang、S-LoRA；分離基線的微調用 torchtune 0.6.1。編排系統原文未述。四卡時是每張卡各自 co-serve（Sec. 4.2 "co-serves inference and fine-tuning on all four GPUs"；Sec. 4.4 稱單卡實驗是為了去掉 "the averaging effect of multi-GPU replication"），四卡之間如何分派請求與微調樣本，原文未述。
- 推論工作負載：Llama 3-8B。三種負載：burst-light（1 分鐘合成，2 秒長、80 RPS 的尖峰）、burst-dense（1 分鐘合成，4 秒長、120 RPS 的尖峰）、Nutanix 20 分鐘生產 trace（不規則、多尺度突發、尖峰超過 100 RPS、有長段近零）。這些是四卡的負載，單卡實驗把請求率等比例縮小。SLO：A100 上 TTFT 400 ms、最大 TPOT 120 ms；RTX 5090 上 TTFT 200 ms、最大 TPOT 100 ms。prompt／輸出長度分佈原文未述。
- 訓練工作負載：在同一個 Llama 3-8B 上訓練一個專用 LoRA adapter；rank r=16、α=32、dropout 0.05、掛在所有 attention projection 矩陣；資料 Alpaca；AdamW、學習率 1×10⁻³、weight decay 0.01；反向批次 256 tokens（累積滿 256 個微調 token 的 activation 才觸發一次反向）。常駐的背景工作，非事件觸發。
- 負載如何隨時間變化：合成突發＋生產 trace 重放。Sec. 1 說同樣型態在六個月的 trace 中都存在，但實驗只用 20 分鐘視窗。無日週期。
- 對照基線：LLMStation（USENIX ATC 2025 的 co-serving 系統，建在 vLLM 上）；vLLM+torchtune 分離配置（3 張卡做推論、1 張卡做微調，兩者不協調）；消融用 bare vLLM、DeltaServe-Temp（只在沒有推論工作的步驟做微調）、DeltaServe-No-INTR（關掉前向中止）。沒有拿 FlexLLM 當實驗基線。
- 指標與主要結果（照原文；四卡 A100，Sec. 4.2／Figure 5）：

  | 負載 | 系統 | 微調吞吐 (tok/s) | 總吞吐 (tok/s) | SLO 達成率 | 平均端到端延遲 |
  |---|---|---|---|---|---|
  | burst-light | DeltaServe-vLLM | 1797 | 3088 | 100.0% | 2.025 s |
  | | LLMStation | 519 | 1810 | 100.0% | 2.775 s |
  | | vLLM+torchtune | 1014 | 2305 | 100.0% | 1.653 s |
  | burst-dense | DeltaServe-vLLM | 1233 | 4593 | 100.0% | 2.268 s |
  | | LLMStation | 483 | 3843 | 83.3% | 4.704 s |
  | | vLLM+torchtune | 1014 | 4374 | 100.0% | 2.832 s |
  | Nutanix | DeltaServe-vLLM | 1418 | 2724 | 100.0% | 2.731 s |
  | | LLMStation | 489 | 1795 | 85.5% | 3.708 s |
  | | vLLM+torchtune | 1014 | 2320 | 100.0% | 1.879 s |

  - 內文的相對說法：burst-light 微調吞吐為 LLMStation 的 3.5×、比分離基線高 77%，延遲比分離基線高 22%（LLMStation 高 68%）；burst-dense 為 2.6×、高 21%，平均延遲反而比分離基線低 20%（因分離基線只有三張卡做推論）；Nutanix 為 2.9×、高 39%（Sec. 1 寫 39.84%），延遲比分離基線高 45%（LLMStation 高 97%）。
  - 可攜性（單張 RTX 5090、縮小的 Nutanix trace，Sec. 4.3）：SGLang 上 972 tok/s、S-LoRA 上 484 tok/s，皆稱 SLO 全數達成；對照組是未修改的純推論引擎。
  - 消融（單張 RTX 5090，Sec. 4.4）：DeltaServe-Temp 507 tok/s、平均延遲僅比 bare vLLM 高 2%；開啟 forward batch co-serving 後 934 tok/s（+84%），延遲較高。前向中止：開啟時平均延遲 +0.7%、5% 尾延遲 +8%（圖註 0.686 s，+8.1%）；關閉時尾延遲 +27%（圖註 0.811 s，+27.8%），而微調吞吐只多 2%（869 tok/s）。
- 實測或模擬：實測。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】【改推論端（解析度、批次、提早退出…）】
- 程度說明：
  - 改動量（Sec. 4.1）："The core is a self-contained module of roughly 4,000 lines that implements the four components described in Section 3. Integrating it with vLLM requires only a compact set of in-tree hooks, confined to about a dozen host files, that expose the host’s scheduling loop, forward path, and worker startup interface to DeltaServe." 行數的語言別、三個宿主各自的 hook 行數，原文未述。
  - 推論引擎：不換，但要改原始碼插 hook（排程迴圈、前向路徑、worker 啟動）。宿主唯一要具備的能力是 multi-LoRA batching。帶微調 token 的步驟會讓宿主離開 CUDA graph 重放改走 eager——這是對推論執行路徑的實質影響。
  - 訓練端：**不使用任何既有訓練框架**。訓練的前向寄生在推論引擎的前向裡，反向由自寫子行程從存下的 residual 重算、算梯度、更新 adapter。使用者既有的訓練腳本不能沿用，只能交資料集與 LoRA 組態。
  - 模型結構不改。只支援 LoRA（原文通篇只談 LoRA；其他 PEFT 是否支援原文未述）。
  - 微調結果的品質（loss、收斂）沒有任何實驗數字。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：
  - 硬體足夠：原文的最小配置是單張 32 GB 的 RTX 5090，四卡配置是每張 40 GB 的 A100 各自 co-serve；A40 的 46 GB 高於兩者。單主機即可。
  - MPS：方法只需要 MPS control daemon 與 CUDA IPC 共享顯存，不需要 MIG。這兩樣我們都有條件提供。
  - 公開的 Llama 3-8B、Alpaca、vLLM／SGLang／S-LoRA、torchtune。
- 需要而我們沒有的：
  - 程式碼：原文稱開源但沒有連結，搜尋未見；找不到就要自己寫約 4,000 行核心＋宿主 hook。
  - Nutanix 生產 trace：原文沒有說有公開。
  - LLMStation 基線：其程式碼是否可得，本篇未述。
  - 運算力不同：A40 與 A100／RTX 5090 的速度不同，原文的 SLO 數值（400／120 ms、200／100 ms）與請求率不能照搬，需要重新定標。
  - 四卡規模：我們只有兩張，只能做 2 個複本。
- 可行的替代方式與會損失什麼：
  - trace：用原文給了參數的合成 burst-light／burst-dense（尖峰長度與 RPS 有寫，但尖峰間隔與基底請求率、長度分佈沒寫，得自己設），或換成公開的 BurstGPT／Azure LLM trace。損失：對不上 Nutanix 那一列的數字。
  - 基線：vLLM+torchtune 分離（一張卡推論、一張卡微調）可做，正好用掉兩張 A40；LLMStation 可能做不了。
  - 分階段：先做 DeltaServe-Temp（只在無推論步驟做微調＋層邊界中止），再做 forward batch co-serving；原文消融顯示前者已拿到 507／934 的吞吐。
- 粗估工作量：若找得到原始碼——建置＋定標 SLO＋跑兩張卡，約 1–2 週。若找不到——在 vLLM 上自寫（准入排程、延遲模型與校正、activation hook、MPS 反向子行程與 CUDA IPC、層邊界 grant flag）約 1–2 個月。

## 6. 對我們有用的地方
- 三篇之中資源面最貼近我們的一篇：單主機、單卡即可、32–40 GB 級顯存、用到的底層手段是我們已有的 MPS；而且它把 MPS 用在「讓反向在另一個 CUDA context 併行」而非靠 MPS 份額隔離，隔離改由應用層的層邊界 grant flag 做。這可與我們的合作式搶占（訓練端在約定點讓出）直接對照：它的讓出點是「每個 transformer 層邊界」，讓出後不需要 checkpoint／重啟。
- 可借的機制：
  - 把 SLO 換成每步的時間預算（式 III：SLO 減去已等待時間），再用解析式模型把預算換成「可併入的訓練量」；准入條件與貪婪填充（Algorithm 1）很短，可當我們方法的一個基線或組件。
  - 「依推論階段決定訓練能不能併行」：prefill（運算密集）到來就搶占反向，decode（頻寬受限）則允許併行。對我們而言是「依推論負載型態切換共存模式」的一個現成例子。
  - 純訓練步驟的層邊界中止：消融給了乾淨的數字（5% 尾延遲 +8% 對 +27%，吞吐只差 2%），可引來說明「可中止粒度」的價值。
- 可引的論點：分時與 MIG／MPS 的粒度跟不上次秒級波動（Sec. 1 引文）；分離配置在重負載下反而延遲較高，因為少一張卡做推論（burst-dense 那一列）。
- 「同模型共用骨幹」能否套到非 LLM 小模型（**以下是我依原文陳述所作的推論，原文只做了 Llama 3-8B＋LoRA**）：
  - 原文的三個前提：(1) 骨幹凍結、只訓練 adapter，兩個工作共用同一份權重（Sec. 1 "inference and fine-tuning share frozen weights, kernels, and memory"）；(2) 微調前向與推論前向結構相同（Sec. 1 "The forward pass of a LoRA fine-tuning step is structurally the same as inference prefill"）；(3) 宿主引擎支援 multi-LoRA batching，使同一個 batch 內不同列可套不同 adapter。
  - 前提 (2) 對一般前饋模型（CNN、非自迴歸 Transformer）更容易成立——它們沒有 prefill／decode 之分，訓練前向就是推論前向。所以「把訓練樣本併進推論 batch、存下中間 activation、反向交給另一個行程」這個骨架，概念上不限 LLM。
  - 卡關的是前提 (1) 與 (3)：我們的波束預測 CNN、通道估測 Transformer 目前不是「凍結骨幹＋adapter」的訓練方式，要先改成那樣（改模型／訓練方式，且小模型用 adapter 是否還有精度意義要另外驗證）；也沒有現成的支援 per-row adapter 批次的推論引擎，要自己在 PyTorch 裡做。若骨幹權重會被訓練更新，推論與訓練就不能共用同一份權重，併批也失去意義。
  - 延遲模型不能照搬：式 I 的二次項是針對自注意力與 prompt 長度；CNN 要換成對 batch size 線性之類的形式，重新擬合。
  - 時間尺度差距：原文 SLO 是 TTFT 200–400 ms、TPOT 100–120 ms，餘裕以百毫秒計；若我們的推論期限是數毫秒到 20 ms，單次前向本身就接近期限，「併入訓練樣本」能用的餘裕是否存在，原文沒有可參考的資料。
  - 收益來源也不同：LLM 上省的是一份 16 GB 級骨幹與一次大前向；小模型骨幹只有數 MB 到數百 MB，共用骨幹省下的記憶體與運算有限。

## 7. 疑點與待確認
- 程式碼連結：原文只有一句「release it as open source」，待找 repo（作者頁、後續版本）。
- 節號小出入：Backward preemption 與 Fine-tuning forward interruption 兩段在版面上位於 Sec. 3.4 之下，但 Sec. 4.4 稱後者 "as described in Section 3.3"。本筆記依版面記為 Sec. 3.4。
- 摘要有一句重複（"DeltaServe encapsulates its co-serving mechanisms behind a compact hook interface that requires only multi-LoRA batching support" 與前文重複），39% 與 39.84% 兩種寫法並存；屬 v1 稿件的粗糙處。
- 「100% SLO」的定義：Figure 5 圖說是 "rolling fraction of requests meeting the TTFT/TPOT SLO"，內文又稱 "rolling TTFT-SLO satisfaction"；TPOT 用的是「最大 TPOT」。逐請求如何判定未詳述。
- 推論延遲的代價不小：Nutanix 上平均端到端延遲比分離基線高 45%（2.731 s 對 1.879 s）。作者的立場是只要在 SLO 內就算可接受（"designed to harvest the gap between execution time and SLO requirement"）。
- 與分離基線的資源口徑：分離基線微調吞吐固定 1014 tok/s（一張 A100 上的 torchtune）；DeltaServe 用四張卡的餘裕拿到 1233–1797 tok/s。torchtune 的 batch size、序列長度等設定原文未述，1014 是否已調到最佳無法判斷。
- MPS 細節未述：是否設 active thread percentage、MPS 對推論本身（非共存時）有無開銷、子行程崩潰對推論行程的影響（MPS 下同一 server 的 client 故障傳播）都沒有討論。
- co-serving 步驟被迫離開 CUDA graph 的代價只在模型裡定價，沒有單獨的量測。
- 「反向批次 256 tokens」很小（Alpaca 樣本短）；較長序列或較大批次時 activation 緩衝（0.25 MB／token）與反向一層的不可搶占時間會放大，原文未評估。
- 微調品質（loss、下游準確度）完全沒有報告；adapter 權重被原地更新，但訓練中的 adapter 是否同時拿來服務推論、權重同步怎麼做，只在 Sec. 2.4 提到 "adapter-weight synchronization" 是需要處理的事項，沒有細節。
- 對 FlexLLM 的批評（每個 chunk 重新載入整個模型）沒有實驗佐證，也沒有把 FlexLLM 列為基線。
- 只有 20 分鐘 trace 與 1 分鐘合成負載；沒有長時間（小時級以上）或持續高負載下的行為。
