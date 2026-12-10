# Harli（2025 arXiv）

## 0. 基本資料
- 完整標題：Harli: SLO-Aware Co-location of LLM Inference and PEFT-based Finetuning on Model-as-a-Service Platforms
- 作者／單位：Ao Xu、Han Zhao（兩人 equal contribution）、Weihao Cui、Quan Chen（通訊作者）、Yukang Chen、Shulai Zhang、Shuang Chen、Minyi Guo（Shanghai Jiao Tong University）；Jiemin Jiang（Zhejiang University）；Zhibin Yu（Chinese Academy of Science）。
- 發表：arXiv 2511.11729v2 [cs.DC]，v2 日期 2025-11-19；首版依編號為 2025-11；https://arxiv.org/abs/2511.11729 。原文未載會議資訊（文中兩處寫 "We plan to open-source Harli after publication"，看起來尚在投稿）。
- 程式碼是否公開：未見。原文只說發表後才開源；做了一次網路搜尋（2026-11）也沒找到 repo。搜尋結果另顯示 v1 的標題似為 "Harli: Harvest Underutilized Resources in LLM Serving with Finetuning Tasks"（出自第三方索引頁，未到 arXiv 版本紀錄核對）。
- 核對程度：✓ 讀過全文（§1–§10，無附錄；參考文獻略過）。讀取來源：本機 PDF 轉文字 `scratchpad/llm/raw/2511.11729.txt`、版面版 `txt/2511.11729.txt`。Figure 11–14 只讀到圖說與內文數字，圖上各組態的個別數值讀不到。

## 1. 提出的問題
為了滿足 TTFT 與 TPOT 兩種不同的 QoS，現行 LLM 服務把 prefill 與 decode 拆到不同實例。作者指出拆開後 decode 實例的 GPU 很容易閒著：decode 在小 batch 時是記憶體頻寬受限，SM（運算單元）用不滿，要靠大 batch 才能把硬體用起來，但線上負載波動使 batch 常常不夠大。他們想把閒置的 SM 切一部分給運算密集的工作，並認為 PEFT 微調是合適對象（只更新少量參數、記憶體需求低；batch 固定、行為穩定，干擾可用線性迴歸建模）。困難有兩個：一張卡的記憶體放不下兩個工作（服務系統會把顯存全預先配給 KV cache），以及共置後的干擾難以預測。
- 引文（Sec. 2.2.1）："the decode phase exhibits an average DRAM bandwidth utilization of 85%, while the average SM utilization remains as low as 40%."
- 引文（Sec. 2.3）："our measurements show that co-execution with finetuning can cause up to 40% degradation, risking QoS violations."

## 2. 方法
- 核心想法：在同一張 GPU、同一個行程內，同時跑一個推論 decode 實例和一個 PEFT 微調工作；用 CUDA GreenContext 把 SM 切給兩者，用自寫的統一記憶體配置器讓微調借用「已預留但還沒用到」的 KV cache 空間，再用兩階段線性迴歸預測 decode 延遲，由排程器每個 decode 步驟前決定 SM 怎麼切。
- 決策變數：推論與微調各拿多少比例的 SM（以 10% 為步進，兩者組合最多 45 種）；微調的權重常駐視窗大小（多少層的凍結權重留在 GPU）；微調是否暫停。
- 決策訊號：目前 decode 的 batch size 與序列長度 → 預測下一個 token 的延遲；離線剖析擬合的線性迴歸係數。沒有負載預測，也沒有用實測延遲做回饋修正（原文未述有線上修正）。
- GPU 共用的底層手段：**單一行程內的 SM 空間切分＋自管記憶體**，不是 MPS，也不是 MIG。
  - 運算：CUDA Green Context（原文寫作 GreenContext，參考文獻指向 CUDA driver API 的 `CUDA_GREEN_CONTEXTS` 群組）。Sec. 7："GreenContext is a low-level compute resource management mechanism that provides intra-process, fine-grained compute partitioning across different CUDA streams"；"Harli initializes separate model instances within a single process and allocates distinct SM partitions to them via GreenContext."
  - 記憶體：CUDA 虛擬記憶體管理 API（參考文獻 [4] 為 NVIDIA 的 low-level GPU virtual memory management）。把全部顯存先配成一個池，實體區塊可映射到多個虛擬位址；最小可配置區塊 2 MB。此配置器取代 PyTorch 預設配置器。
  - 兩個工作**各有自己的模型實例，不共用骨幹權重**。Sec. 8.7 明寫："Unlike Harli, which requires maintaining multiple copies of model weights, Harli-TP only needs a single copy of weights"。這一點與 FlexLLM／DeltaServe 不同。
- 演算法要點：
  - 統一記憶體配置器（Sec. 4.2）：記憶體池排成二維區塊格（每格＝某一層某一 token 的 KV cache）；因 KV 每 token 每層只要約 2 KB（Llama3-8B）而最小區塊 2 MB，採兩層管理——池切成 chunk（每個 layerNum×2 個區塊），KV 請求一次拿一個 chunk 供數千 token 用；一般張量也以 chunk 為單位配置。
  - 小張量池（Sec. 4.5）：微調 batch size 2、序列長 1024 時，一個 iteration 有超過 5k 個小於 2 MB 的配置；另設小張量池，粒度 2 KB、buddy allocation，大小在啟動時依剖析靜態設定。
  - 視窗式換入換出（Sec. 4.3）：只換「凍結權重」，activation 與可訓練權重留在 GPU（因為 PyTorch 動態計算圖在前向時不能把需要梯度的張量換走）。算完一層就把該層凍結權重踢到主機記憶體、把視窗外下一層預取進來；用兩條 CUDA stream 讓計算與傳輸重疊。
  - 跨工作協調（Sec. 4.4）：推論要記憶體時微調不能立刻還（要先把一層換出），所以永遠預留一塊：Memory_reserved = (T/50) × max_bs × Mem_kv，T＝換出一層所需時間、50 ms＝decode QoS 目標。
  - 兩階段延遲預測（Sec. 5）：第一階段，單獨執行的 decode 延遲 Latency_Decode = bs·b0 + c0 + bs·k0·seqlen（式 2），每個 SM 比例各擬合一個模型（共 10 個）；第二階段，共置延遲 Latency_colo = (SM_infer·b1 + SM_ft·k1) × Latency_Decode-sm（式 3）。Sec. 5.2.2 以「兩工作搶固定記憶體頻寬、依需求比例分配」的模型解釋為何是線性。
  - 選點規則（Sec. 5.2.3）：不另外建微調吞吐模型，直接選「使推論延遲最貼近但不超過 QoS 目標」的 SM 配置；並指出兩者不一定要把 SM 用滿，因為頻寬成瓶頸後多給運算沒有用。
  - 排程單位（Sec. 6.1）：PyTorch 的 `loss.backward()` 一呼叫就在 C++ 後端跑到底，無法中途插入；作者把模型拆成「一個 transformer 層一個子模型」，反向時顯式把上一個子模型的輸出張量傳給下一個，並把 mini-batch 再切成 micro-batch，使每個前向／反向子模型的執行時間約 10 ms。
  - 執行期（Sec. 6.2）：每個 decode 階段開始、或有新請求到達時，預測下一 token 延遲；預測會違反就暫停微調、在當前 token 完成後重新切 SM。微調在等資料換入而無事可做時，下一個 decode 階段把全部 SM 收回給推論。Sec. 8.6 稱資源調整大約每 100 ms 發生一次。

## 3. 實驗環境
- 硬體（Table 1）：CPU Intel Xeon Gold 6530 64-core；GPU NVIDIA Ada6000 48GB 與 NVIDIA A100 40GB；NVIDIA Driver 570.124.06；CUDA 12.8。主機數與 GPU 總張數原文未述（基線描述用到「兩張 GPU」，另提到 "we allocate one GPU instance to the prefill phase"）。
- 軟體：PyTorch 2.5.1、SGLang 0.4.0（推論）、LlamaFactory（微調）。編排系統原文未述。無 RAN 堆疊。
- 推論工作負載：LLaMA3-8B、Qwen2.5-7B；prefill／decode 拆分部署，實驗只針對 decode 實例。QoS：TPOT 40 ms（Sec. 8.1："While the QoS target for the decode phase typically ranges from 40 ms to 80 ms, we adopt a more stringent target of 40 ms TPOT"）。
- 訓練工作負載：同樣兩個模型的 PEFT 微調（Sec. 2.1 以 LoRA 為例）；四種配對（推論模型 X–微調模型 Y）。Harli 與 StaticMode 的微調 batch size 為 2（micro-batch），SeparateMode 為 16。微調資料集、LoRA rank、序列長度：原文未述。微調是常駐的背景工作，不是事件觸發。
- 負載如何隨時間變化：trace 驅動，"a one-hour trace containing over 19000 requests [21]"（[21] 為 Splitwise；Sec. 2.2.1 稱 "an open-source LLM request trace released by Microsoft"）。Sec. 8.5／8.6 另用人為三段負載（輕 batch size=8 → 重 42 → 中 24）。無日週期。
- 對照基線：SeparateMode（一張卡專做 decode、另一張卡專做微調）；StaticMode（兩張卡都共置，推論固定拿 60% SM 與 60% 顯存，其餘給微調）。沒有與 FlexLLM、MPS 份額、分時比較。
- 指標與主要結果（照原文）：
  - 微調吞吐（iterations/s × batch size），在所有推論請求都滿足 QoS 的前提下：Ada6000 上相對 SeparateMode 平均 +46.2%（最高 +92.0%），相對 StaticMode 平均 +75.1%（最高 +120.5%）。A100 上的數字內文未給，只說 Ada6000 較高（142 個 SM 對 108 個；48 GB 對 40 GB），並指出 A100 上 StaticMode 的微調吞吐比 SeparateMode 還低。
  - QoS：Figure 11(a) 的 CDF，原文稱 Harli 在所有配對下都達標；沒有給違反率數字。
  - 預測誤差（Sec. 8.4）：單獨執行最大不超過 6%、平均小於 2%；共置平均低於 5%。
  - Harli-TP（Sec. 8.7，推論與微調經 tensor parallelism 只留一份權重）：比 Harli 平均 +10.2%，比 SeparateMode +33%。
  - 開銷（Sec. 8.8）：單獨執行模型剖析約 6 分鐘（LLaMA 與 Qwen 合計）；共置模型剖析約 58 分鐘（batch size 4／16／64、序列長至 512、45 種 SM 配對）；每次預測 5 us；碎片通常低於 100 MB。
  - 動機實驗（Sec. 2.2.2）：單層前向／反向的簡化微調工作與 decode 共置，手調 SM 比例、TPOT 40 ms 下，微調吞吐最高 +101.2%。
- 實測或模擬：實測。

## 4. 是否改模型／訓練（標記）
- 標記：【改訓練框架或 runtime】【控制訓練執行（暫停／休眠／逐步排程）】
- 程度說明：
  - 改動量（Sec. 7）："with 4,000 lines of code: 2,500 lines of C++ for the unified memory allocator, 200 lines of C++ for integrating GreenContext[5] into PyTorch[20] to enable spatial co-location, and 1,300 lines of Python for the latency predictor and task scheduler."
  - 框架層：換掉 PyTorch 的記憶體配置器；在 PyTorch 內接上 GreenContext。推論引擎（SGLang）被擴充成同一行程內同時承載推論與微調（Sec. 4.2 "Harli extends the LLM serving framework to simultaneously support both the LLM inference service and the LLM finetune task"）。
  - 訓練程式：要動。模型被拆成逐層子模型、反向改成顯式逐層、mini-batch 改 micro-batch、凍結權重逐層換入換出。這是在 LlamaFactory 上做的；一般使用者的訓練腳本是否要改，原文未明說，但逐層拆分顯然不是透明的。
  - 模型結構與推論端的批次／輸出不改。微調後模型品質有無受 micro-batch 影響，原文未述。
  - 作者主張可推廣（Sec. 3.2）："While we focus on finetune tasks in this work, the approach generalizes to any PyTorch-based workload."（沒有對應實驗。）

## 5. 在我們環境重現的難度（只看資源）
- 評級：高（要照原機制重做）；若退成「用 MPS 份額近似 SM 切分」則為中，但那已不是 Harli
- 需要而我們有的：
  - 顯存等級相近：Ada6000 是 48 GB，A40 是 46 GB；原文也稱 "Harli does not rely on any hardware-specific features of Ada6000 or A100 and can be deployed on other GPUs without modification"（Sec. 8.1）。
  - 不需要 MIG；公開模型（LLaMA3-8B、Qwen2.5-7B）、SGLang、LlamaFactory、Microsoft 的公開請求 trace 都拿得到。
  - 兩張 A40 對得上原文「兩張卡」的基線佈局（但見下一點的 prefill 實例）。
- 需要而我們沒有的：
  - 程式碼未公開：4,000 行（其中 2,500 行 C++ 配置器）要自己寫。
  - GreenContext 的執行環境：原文用 Driver 570.124.06＋CUDA 12.8。我們的驅動／CUDA 版本，以及在我們的 GPU 配置下 green context 是否可用，需實機確認（這是我方環境的待查項，原文沒有相關資訊）。
  - prefill 實例要另佔 GPU：原文是 PD 拆分，prefill 另放一個 GPU 實例；若也要重現這個佈局，兩張卡不夠分（原文未說總共用幾張）。
  - 微調資料集與超參數原文未述，無法對數字。
- 可行的替代方式與會損失什麼：
  - 用 MPS 的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 近似 SM 切分：兩個工作各一個行程。損失——(1) Harli 每個 decode 步驟前就能重切（約每 100 ms 一次），MPS 的百分比在 client 啟動時決定，做不到這個粒度；(2) 跨行程後統一記憶體配置器的「借用未使用 KV cache」做不到，只能靜態切顯存，等於退回原文的 StaticMode 基線；(3) 原文沒有拿 MPS 做對照，無從比對數字。
  - 只借預測模型：式 2、式 3 的兩階段線性迴歸可以在我們的 MPS 份額網格上重新擬合（剖析成本原文約 1 小時），不需要其程式碼。
  - 不做 PD 拆分，單一實例同時 prefill＋decode：原文的延遲模型只對 decode 建模，prefill 混入後是否仍線性，原文未述。
- 粗估工作量：照原機制重做（配置器＋GreenContext 接入 PyTorch＋逐層拆分訓練＋排程器）約 1–2 個月，且需先確認 green context 在我們機器上可用；只做「MPS 份額＋兩階段線性迴歸預測＋選最貼近 QoS 的份額」的簡化版約 1–2 週。

## 6. 對我們有用的地方
- 最接近我們現有手段的一篇：它做的是「SM 空間切分＋延遲預測選份額」，和我們用 MPS 份額做的事同一類，只是切分 API 換成行程內的 GreenContext、可在 100 ms 級重切。可當「如果份額可以快速重調，能多拿多少」的對照點。
- 可借的機制：
  - 兩階段預測的結構（先預測各份額下的單獨延遲，再乘上一個對「對手份額」線性的放大係數），以及只用 3 個 batch size 剖析就夠的說法（Sec. 5.1、8.8）。
  - 選點規則「選讓推論最貼近但不超過 QoS 的份額」（Sec. 5.2.3），不必替訓練吞吐建模。
  - 把訓練切成約 10 ms 的可讓出單位（逐層＋micro-batch），讓訓練能在推論的排程視窗內被暫停；這和我們的合作式搶占是同一類做法，粒度更細。
- 可引的數字：decode 的 DRAM 頻寬利用率平均 85%、SM 利用率平均 40%（Sec. 2.2.1）；與微調共置最多使推論退化 40%（Sec. 2.3）；頻寬成瓶頸後多給 SM 沒有用（Sec. 5.2.3）。最後一點與「切片買不到吞吐」這類觀察可互相對照。
- 與「同模型共用骨幹」的關係：Harli 主體**不是**共用骨幹，兩個工作甚至可以是不同模型（Llama 推論配 Qwen 微調）。所以它對模型種類的假設比 FlexLLM／DeltaServe 少。
- 能否套到非 LLM 小模型（**以下除標明引文者外，是我依原文陳述所作的推論**）：
  - 作者自己的主張是可以推廣到任何 PyTorch 工作（上引 Sec. 3.2），但沒有實驗。
  - SM 切分＋預測這一半與模型無關，原則上可用在 CNN／小 Transformer；但線性模型的物理依據是「decode 受記憶體頻寬限制、SM 用不滿」（小 batch 的大矩陣乘法）。我們的波束預測 CNN、通道估測 Transformer 是否也呈現「頻寬滿、SM 閒」的型態，原文沒有資訊，要自己量；若它們是運算受限，放大係數未必仍對對手份額線性。
  - 記憶體那一半（借用 KV cache 預留區、逐層換出凍結權重）是為「8B 模型塞不下兩份」設計的；小模型在 46 GB 上沒有這個問題，這部分用不到。
  - 逐層換出只適用凍結權重（PEFT）；全參數訓練時這個機制不成立，但小模型也不需要它。

## 7. 疑點與待確認
- QoS 數字前後不一：實驗用 TPOT 40 ms（Sec. 8.1、2.2.2），但預留記憶體公式寫死 50 ms（Sec. 4.4 "50 ms is the decode phase QoS target"），Sec. 6.1 也舉 50 ms。
- Harli-TP 的數字對不上：Sec. 8.7 說比 Harli +10.2%、比 SeparateMode +33%，但 Sec. 8.2 的 Harli 已比 SeparateMode 平均 +46.2%。兩處的組態或硬體可能不同，原文沒有說明。Harli-TP 如何讓推論與微調共用一份權重，也只有一段描述。
- 吞吐比較的公平性：SeparateMode 的微調獨佔一整張卡、batch size 16；Harli 是「兩張卡都共置」還是「一張卡共置」沒有寫清楚（StaticMode 明寫兩張卡都共置，Sec. 2.2.2 的動機實驗也是兩張卡都切）。若 Harli 是兩張卡各跑一個微調，+46.2% 是「兩個半卡微調」對「一個整卡微調」。
- 推論吞吐／延遲的代價沒有量化：只說都達標，且 "the decode latency under Harli stays closer to the QoS target"，也就是推論延遲被推高到貼近 40 ms；尾延遲與違反率沒有數字。
- 沒有線上修正：預測器是離線擬合，負載分佈漂移（序列長度超過剖析上限 512）時的誤差原文未述。
- 微調資料集、LoRA rank、序列長度、每個 iteration 的時間都沒寫；micro-batch 對收斂的影響未評估。
- 比較對象沒有 FlexLLM 或 MPS／MIG；相關工作只說採用 GreenContext 是因為 "its precise SM partitioning"。
- GPU 總張數、prefill 實例佔哪張卡未述。
- 尚未見正式發表與程式碼；v1／v2 標題是否不同待到 arXiv 核對。
