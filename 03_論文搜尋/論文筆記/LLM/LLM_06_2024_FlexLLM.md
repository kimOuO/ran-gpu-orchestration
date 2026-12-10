# FlexLLM（2024 arXiv 首版；手上為 2025-10 的 v3）

## 0. 基本資料
- 完整標題：FlexLLM: Token-Level Co-Serving of LLM Inference and Finetuning with SLO Guarantees
- 作者／單位：Xinhao Cheng、Gabriele Oliaro、Xupeng Miao、Vineeth Kada、Mengdi Wu、Ruohan Gao、Yingyi Huang、Remi Delacourt、April Yang、Yingcheng Wang、Colin Unger、Zhihao Jia。單位列有 Carnegie Mellon University、Stanford University、Purdue University、Anthropic PBC、Mistral AI、Amazon Web Services（轉文字後作者與單位的對應順序已亂，逐人對應未能確認；Oliaro 與 Miao 標為 equal contribution，標 † 者為 "Work done at CMU"）。
- 發表：arXiv 2402.18789v3 [cs.DC]，v3 日期 2025-10-23；首版依編號為 2024-02；https://arxiv.org/abs/2402.18789 。**原文本身沒有印出會議名稱**，故依指示當 arXiv 記。旁證兩則：(1) 原文致謝寫 "We would like to thank the anonymous reviewers and our shepherd, Hitesh Ballani"，表示已走過有 shepherd 的會議審稿；(2) 同批另一篇 DeltaServe（arXiv 2607.28848）的參考文獻 [25] 把本篇列為 "In The 23rd USENIX Symposium on Networked Systems Design and Implementation"（2026）。此會議資訊出自他篇引用，未在本篇原文或官方頁面核對。
- 程式碼是否公開：是（原文所載）。摘要："FlexLLM is publicly available at https://flexllm.github.io"；附錄 F："The artifact is available at https://github.com/FlexLLM/artifact"。連結本身未實際開啟驗證。
- 核對程度：✓ 讀過全文（正文 §1–§11＋附錄 A–F；參考文獻略過）。讀取來源：本機 PDF 轉文字 `scratchpad/llm/raw/2402.18789.txt`、版面版 `txt/2402.18789.txt`，Figure 14 另看了 PDF 第 21 頁。Figure 10–12 的曲線只讀到圖說與內文數字。

## 1. 提出的問題
LLM 服務商同時提供推論與微調 API，但目前多半各用一個專屬叢集。推論負載突發且不可預測，必須照尖峰配置，平時閒置；微調可容忍分鐘到小時級延遲，卻用不到這些閒置資源。作者檢視三種既有共用方式：資源隔離（切兩群 GPU）利用率低；時間共用因微調一個 iteration 要數秒、推論一個 iteration 只有數十毫秒，預排的微調會擋住突發請求；空間共用（多 stream／MPS／MIG）的切分比例調整不夠快，尖峰時仍違反 SLO。另一個障礙是記憶體：微調要保留所有中間 activation 供反向傳播，和推論放同一張卡會放不下。
- 引文（Sec. 1）："Currently, the most popular way to offer both inference and finetuning services is to run each task on separate, dedicated clusters"
- 引文（Sec. 1）："The key insight behind co-serving is that inference and finetuning tasks, when using the same base LLMs, can be merged at fine granularity—at the level of individual tokens rather than entire requests or kernels."
- 引文（Sec. 8.2，說明時間共用為何不行）："each inference iteration is expected to complete within tens of milliseconds, whereas a finetuning iteration requires several seconds."

## 2. 方法
- 核心想法：推論與 PEFT 微調用同一個凍結的 backbone，就把兩者放進同一個 runtime、同一份權重。把微調序列切成 token 視窗，前向時這些微調 token 與推論 token 排進同一個 iteration、用同一批（fused）GPU kernel 算；每個 iteration 先排推論 token，再用延遲估計函數算出「還能塞多少微調 token 而不超過 SLO」。另以編譯期的圖剪枝把微調的 activation 記憶體壓下來，讓兩者放得進同一張卡。
- 決策變數：每個 co-serving iteration 內的微調 token 視窗大小 s（前向與反向各自決定）；推論請求本身的批次由 Orca 式 iteration-level scheduling 決定。沒有准入拒絕微調工作的機制，微調是 best-effort；推論端有一條准入規則（見記憶體管理）。
- 決策訊號：離線剖析得到的延遲估計函數 f(c, s)（c＝本 iteration 的推論 token 數）。Sec. 6.2："s = arg max f (c, s) ≤SLO, where f (·, ·) is the latency estimation function and c is the number of inference tokens scheduled in the current iteration. Here f (·, ·) is derived via offline profiling of the LLM’s execution"。沒有線上延遲回饋或負載預測。
- GPU 共用的底層手段：**同一行程、同一 runtime（FlexFlow Serve）內的 token 級共批**，不是 MPS／MIG／行程間分時。
  - 前向：Sec. 6.2 "During the forward pass, FlexLLM leverages fused GPU kernels to jointly process both inference and finetuning tokens. This approach avoids additional kernel launch overhead"；成立的條件是微調 token 在前向時與推論 prefill 走同樣的執行順序與 causal mask。
  - 反向：Sec. 6.2 "For the backward pass, FlexLLM adapts a space-sharing approach, using two separate GPU streams: one for inference tokens and another for finetuning tokens."（同一行程內兩條 CUDA stream；SM 如何在兩條 stream 間分配、是否有比例控制，原文未述。）
  - 多卡：用 tensor-model parallelism，PEFT 旁路網路的平行化策略必須與 backbone 相容（dependent parallelization）。
- 演算法要點：
  - PEFT-as-a-Service 介面（Sec. 4.1）：任何 PEFT 模型表示成掛在 backbone 上的旁路網路 Y = f_B(X) + f_A(X)；LoRA、Adapter、(IA)^3 都可寫成此式，所以各 PEFT 模型保有相同 backbone 結構、計算圖可融合。
  - 靜態編譯（Sec. 5）：(1) dependent parallelization——backbone 的平行化固定，為旁路網路列舉 partition／combine／replicate／reduce 四種運算子的組合，沿用 Unity 的剖析式成本模型選最便宜的 PCG；(2) graph pruning（Algorithm 1）——做反向自動微分後，刪掉「對凍結權重的梯度」及因此不再被用到的張量，得到必須保留的最小 activation 集合；(3) rematerialization（輸入都還在且重算便宜者，前向丟掉、反向重算）與無損壓縮（ReLU 只存 bitmask）。
  - Token-level finetuning（Algorithm 2，Sec. 6.1）：前向把長度 L 的序列切成大小 s_i 的視窗逐窗送入，逐層計算並快取 Q／K／V（類似推論的 incremental decoding，另多存 Q 供反向用），每窗算 generative loss。反向由最後一層往前逐層做，每層內再由序列尾往前切視窗；因自迴歸注意力，s_j 個 token 的梯度中 ΔQ 形狀是 [s_j, h]、ΔK／ΔV 是 [l_j, h]，所以要累加 KV 梯度，整層走完才套用。
  - Hybrid token scheduler（Sec. 6.2）：第一階段照 Orca 的 iteration-level scheduling（固定最大 batch size，完成一個請求就補一個）＋chunked prefill 排推論；第二階段用上式補進微調 token。
  - 記憶體管理（Sec. 7）：backbone 權重與推論 KV cache 靜態配置；梯度、activation、optimizer 狀態動態配置；KV 梯度累加器靜態預留。推論用 paged attention＋chunked prefill；"New inference requests are only admitted if the entire prompt can fit within available KV cache pages"。
  - 附錄 C：可與 Virtual Token Counter（VTC）結合做多租戶公平（Algorithm 4），屬延伸，主要實驗未用。

## 3. 實驗環境
- 硬體：Perlmutter 節點，AMD EPYC 7763、256 GB DRAM、每節點 4 張 NVIDIA A100-SXM4-80GB，HPE Slingshot 200 Gb/s 互連（Sec. 8）。端到端實驗三個模型分別配 4、8、16 張 A100（Sec. 8.1），tensor parallelism 度數 1／2／4，各 4 條 pipeline；即 14B 與 32B 的實驗跨多節點。
- 軟體：自家 runtime，Sec. 7 "FlexLLM is built on FlexFlow Serve [59] with 9K lines of C++ and CUDA code"，提供 C++／Python binding，相容 HuggingFace PEFT 與 transformers。編排系統（Kubernetes／Slurm）原文未述。無 RAN 堆疊。
- 推論工作負載：LLaMA-3.1-8B、Qwen-2.5-14B、Qwen-2.5-32B（圖上標 -Instruct）。prompt／輸出長度取自 ShareGPT；到達型態取自 "Azure ChatGPT production traces [87]"（[87] 的書目是 BurstGPT），取 20 分鐘片段、縮放到平均 4–20 req/s。SLO：TPOT 50 ms（8B）、75 ms（14B／32B），TTFT 上限 5 s。
- 訓練工作負載：LoRA rank 16，掛在 MLP down projection 層，可訓練參數 9.4M／14.5M／25.16M；資料 Sky-T1_data_17k，序列截到 8192 tokens；Adam。微調請求一次全部提交、持續佔用（best-effort 背景負載），不是事件觸發。Sec. 10 說明目前是 "offline finetuning scenarios where sequences are processed individually (batch size 1)"。
- 負載如何隨時間變化：trace 重放＋強度縮放。Sec. 8.3 另用 BurstGPT 的 10 分鐘片段配 Qwen-2.5-14B 做案例（到達率約 90 秒升到尖峰後帶幾個峰下降）。無日週期。
- 對照基線：
  - 分離叢集：vLLM（推論）＋LlamaFactory（微調），資源比 25／75、50／50、75／25（以 pipeline 數計）。
  - 在 FlexLLM 上改掉 co-serving 機制做的：Temporal Sharing（每 n 個推論 iteration 插 1 個微調 iteration，n＝64／128／512）、Dynamic Temporal Sharing（附錄 A，依佇列長度／到達率／完成率算壓力值，在 64–512 間調 n）、Spatial Sharing（"simultaneously launches inference and finetuning computations using separate CUDA resources"）。這三者都開著全部記憶體最佳化。
- 指標與主要結果（照原文）：
  - 與分離叢集比（Sec. 8.1）：SLO 達成率與推論吞吐追平 75% vLLM–25% LlamaFactory（"at or above 90% even at 20 req/s"）。20 req/s 下微調吞吐 7.2K／2.2K／2.2K tokens/s（8B／14B／32B），對照組 3.8K／1.0K／0.5K，即 1.9×–4.8×；4.0 req/s 下 9.4K／3.7K／3.2K tokens/s，即 2.5×–6.8×。摘要另稱 "preserving over 76% of peak finetuning progress even at peak demand"。
  - 與時間／空間共用比（Sec. 8.2）：freq=128 的時間共用可追平 co-serving 的推論吞吐與 SLO，但微調吞吐為 co-serving 的 0.57×–0.86×。動態時間共用多數情況 SLO 達成率 90% 以上，但 co-serving 的微調吞吐是它的 1.0–1.7×，且 32B 最重負載下 SLO 明顯掉。空間共用的微調吞吐與 co-serving 相當，但重負載下 SLO 達成率較差。
  - 記憶體（Sec. 8.4，70B 模型、序列長 1024）：activation 記憶體省 85%–87%；單靠 graph pruning 省 71%–74%，rematerialization 再省 0–8%，token-level finetuning 再省 4%–10%。摘要寫端到端 GPU 記憶體省 "up to 80%"，Sec. 2.3 寫 "reduce finetuning memory overhead by up to 8×"。
  - KV cache eviction（附錄 B）：只有 32B 在 16 req/s 時 0.29%、20 req/s 時 1.20%，其餘 0%。
  - 記憶體拆解（附錄 D、Figure 14，LLaMA-3.1-8B＋LoRA rank 16 的 co-serving）：Activation 32.34 GB、Gradient 7.60 GB、Weights 16.06 GB。
- 實測或模擬：實測（真 GPU、trace 重放）。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】【改推論端（解析度、批次、提早退出…）】
- 程度說明：
  - 推論引擎與訓練引擎**兩邊都換成同一個自家 runtime**：不是在 vLLM／PyTorch 上加外掛，而是 FlexFlow Serve 上 "9K lines of C++ and CUDA code"（Sec. 7；附錄 E 重述 "approximately 9K lines of code distributed across compilation, scheduling, memory management, and kernel integration components"）。
  - 訓練的執行方式改了：反向傳播不走框架 autograd 的一次到底，而是編譯期產生剪枝後的反向圖、執行期以 token 視窗＋逐層方式跑，並自行累加 KV 梯度。
  - 模型結構不改：PEFT 模型以 HuggingFace PEFT 格式註冊即可；數學上與整序列微調等價（Sec. 5.2 "this pruning process preserves model quality since gradients with respect to frozen parameters are mathematically unnecessary"；Sec. 6.1 "To preserve the semantic of full sequence-level finetuning"）。但原文沒有提供微調後模型品質（loss／準確度）的實驗數字。
  - 使用者的訓練程式碼：不能沿用既有 PyTorch 訓練腳本，須改用其 PaaS 介面提交 PEFT 模型與資料集。
  - 限制：只支援 PEFT（backbone 凍結）；全參數微調不在範圍內。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中（只重現 LLaMA-3.1-8B 單卡一條 pipeline、縮小序列長度）；照原文規模（4–16 張 A100-80GB）為不可行
- 需要而我們有的：公開程式碼與 artifact（原文所載）；公開模型（LLaMA-3.1-8B、Qwen2.5）；公開資料（ShareGPT、BurstGPT、Sky-T1_data_17k）；2 張 A40 可當 2 條 TP=1 pipeline，或 1 條 TP=2 pipeline。方法不需要 MIG 也不需要 MPS。
- 需要而我們沒有的：
  - 顯存：原文單卡是 80 GB。Figure 14 的 8B co-serving 三項（32.34＋16.06＋7.60 GB）相加約 56 GB——這個總和是我算的，原圖沒有標總量，也沒說是否含 KV cache；若成立，就超過 A40 的 46 GB。
  - 張數：Qwen-2.5-14B（TP=2×4 條＝8 張）、32B（TP=4×4 條＝16 張）與多節點互連我們沒有。
  - artifact 在非 A100／非 Perlmutter 環境能否直接建置，原文未述。
- 可行的替代方式與會損失什麼：
  - 只跑 8B：把微調序列截短（原文 8192 tokens；Sec. 8.4 的消融用 1024）以降低 activation 記憶體，或用 TP=2 把一條 pipeline 攤到兩張 A40。損失：只剩 1–2 條 pipeline，到達率要等比例下修，無法對原文 4–20 req/s 的絕對數字；14B／32B 結果不能重現。
  - 基線：vLLM＋LlamaFactory 分離（一張卡推論、一張卡微調）可以做；時間／空間共用基線是在 FlexLLM 內部改的，artifact 是否附帶原文未述。
  - 不採用其 runtime、只借概念：見第 6 節；那就不算重現。
- 粗估工作量：建置 artifact＋下載模型與資料＋調到 A40 放得下，約 1–2 週（含排除建置問題的不確定性）；若要把 token 級共批搬到別的引擎或別的模型，是數月等級（原文 9K 行 C++／CUDA）。

## 6. 對我們有用的地方
- 分類框架可直接借：Figure 1 把「資源隔離／時間共用／空間共用／co-serving」四種畫在同一張時間軸上，Sec. 3 逐一說明各自在突發推論下失敗的方式；我們用 MPS 份額與分時做的實驗正好落在它的「空間共用」「時間共用」兩格。
- 可引的數字與論點：時間共用的粒度問題（推論 iteration 數十毫秒 vs 微調 iteration 數秒，Sec. 8.2）；空間共用「微調吞吐與 co-serving 相當，但重負載下 SLO 較差」（Sec. 8.2）；動態時間共用基線的壓力公式（附錄 A）可當一個不需學習的對照。
- 適用邊界（原文自己寫的，附錄 E Table 2）："Strict SLOs (<25ms TPOT)" 那一列勾的是 Separate Clusters，"Moderate SLOs (50-100ms TPOT)" 才勾 FlexLLM；並說明 "co-serving introduces service time variance that can affect tail latencies"。若我們的推論期限落在 20 ms 以下，依作者自己的決策表，這個做法不在適用區。
- 「同模型共用骨幹」能否套到非 LLM 小模型（**以下是我依原文陳述所作的推論，原文沒有做這類實驗**）：
  - 可套的部分：graph pruning 只依賴「backbone 凍結＋旁路可訓練」這個前提，原文的示意例（Figure 5）就是一個掛 LoRA 的 MLP，不限 LLM。若我們把波束預測 CNN 或通道估測 Transformer 改成「凍結骨幹＋小 adapter／輸出頭」的線上微調，凍結部分的前向可以與推論請求同批算一次、權重只存一份。
  - 不可直接套的部分：token 級切片與 KV／Q 快取、KV 梯度累加都建立在「自迴歸、causal mask」上（Sec. 6.2 "finetuning tokens follow the same execution pattern and causal masking rules as inference tokens during the prefill phase"）。CNN 沒有 token 序列；通道估測 Transformer 若是雙向注意力，前面 token 的表示會依賴後面 token，逐視窗前向就不等價。
  - 前提本身是否成立也要先確認：小模型通常整個重訓，一旦骨幹權重會更新，「推論與訓練共用同一份凍結權重」就不成立。
  - 記憶體動機在小模型上較弱：原文的收益一大部分來自省下數十 GB 的 backbone／activation，小模型沒有這個壓力。

## 7. 疑點與待確認
- 正式會議：原文未印；NSDI 2026 的說法只來自 DeltaServe 的參考文獻，待到 USENIX 頁面核對（若屬實，檔名年月應改為會議年月）。
- 端到端比較的資源口徑：分離叢集基線有 4 條 pipeline 按比例分；FlexLLM 是否 4 條 pipeline 全部同時做 co-serving，原文沒有明寫（從「取代分離叢集」的敘述推測是，但屬推測）。
- 微調吞吐以 tokens/s 計；token 級微調後的模型品質沒有實驗驗證，只有數學等價的論述。
- 微調批次大小為 1（Sec. 10 自述），更大 batch 下 activation 記憶體與視窗排程是否仍成立，原文未述。
- 反向傳播用另一條 GPU stream「space-sharing」，原文稱 "This design allows concurrent execution without interference"，但沒有量測反向階段對推論 TPOT 的影響；同一節又說空間共用基線有干擾，兩者如何區分沒有細講。
- 延遲估計函數 f(c, s) 的形式、剖析成本、估計誤差，原文未述。
- 第三方說法（DeltaServe Sec. 2.4，非本篇自述）：FlexLLM 的分塊訓練 "each chunk reloads the full model from GPU memory"，資料搬移開銷大；DeltaServe 沒有拿 FlexLLM 當實驗基線，此說法沒有數字佐證。
- 摘要「up to 80%」、Sec. 2.3「up to 8×」、Sec. 8.4「85%-87%」三個省記憶體的數字口徑不同（端到端 GPU 記憶體／微調記憶體開銷／activation 記憶體），引用時要標清楚。
- Figure 14 三項合計約 56 GB 是否就是 8B 單卡 co-serving 的常態佔用，需跑 artifact 才能確認。
