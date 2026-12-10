# HyGen（2025 NeurIPS）

## 0. 基本資料
- 完整標題：HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location
- 作者／單位：Ting Sun*、Fan Lai／Siebel School of Computing and Data Science, University of Illinois Urbana-Champaign；Penghan Wang*／Department of Computer Science, Purdue University（* Equal contribution）
- 發表：39th Conference on Neural Information Processing Systems (NeurIPS 2025)（原文頁尾與 arXiv 頁 Comments 欄均載；檔名取會議月份 2025-12，會議月份非原文所載）。arXiv:2501.14808，首版 2025-01-15，我讀的是 v4（2025-10-30）。連結：https://arxiv.org/abs/2501.14808
- 程式碼是否公開：是，原文摘要載 https://github.com/UIUC-MLSys/HyGen（我沒有打開 repo 檢查內容與可用性）
- 核對程度：✓ 讀過全文（§1–§6、Limitations、Broader Impact、授權說明、附錄 A.1–A.4、B、C；參考文獻略過）。讀取來源：本機 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/llm/raw/2501.14808.txt`。圖中曲線的數值在純文字中讀不出來，本筆記只引正文句子寫明的數字。
- 重要提醒：**本文沒有訓練工作負載**。共置的是同一個 LLM 推論引擎上的「線上（延遲敏感）請求」與「離線（吞吐導向）請求」，兩者都是推論。

## 1. 提出的問題
- LLM 服務同時有兩種請求：線上互動（聊天機器人，要求 TTFT 與 TBT 低且穩定）與離線批次（文件摘要、資料合成、benchmark，只要吞吐）。目前多數部署把兩者放在不同叢集，避免互相干擾。
- 線上請求率變化很大：除了日週期，作者分析 Microsoft Azure 的 trace 發現幾分鐘內可變動到 3 倍。為了守住延遲只能按尖峰配置 GPU，分鐘級擴縮又不實際，所以離峰時大量閒置。
- 把離線請求塞進線上引擎的空檔可以回收這些閒置，但有三個難點：不同應用的 SLO 指標不同（P99 或平均、TTFT 或 TBT）；到達與輸出長度都不可預測；離線請求會造成 head-of-line blocking，長輸入與短互動請求同批會把整批延遲拉長。
- 引文：
  - "The existing deployment model, which dedicates machines to each workload, simplifies SLO management but often leads to poor resource utilization."（Abstract）
  - "Large batches of offline requests can cause severe head-of-line blocking, delaying the processing of time-sensitive online requests."（§3.2 Motivation and Challenges）

## 2. 方法
- 核心想法：在單一推論引擎實例內用雙佇列（線上／離線）＋兩階段排程。每個 iteration 先照既有政策排線上請求，再用一個延遲預測器估「這一批還剩多少延遲預算」，把離線請求（decode 步或一段 chunked prefill）填到預算用完為止。每批的延遲預算上限由一個 SLO 感知的離線剖析器用二分搜尋找出。
- 決策變數：
  - 每個 iteration 的批次組成：哪些離線 decode 請求可加入、離線 prefill 這一步可處理多少 token（chunk 長度）。
  - 搶占：線上階段排不進去時搶占較低優先的（離線）請求；記憶體低於離線保留量時搶占離線請求。目前實作保留被搶占請求的執行狀態。
  - 離線請求的順序：FCFS、或依前綴樹 DFS 順序（PSM）、或 PSM 與「最久未服務」之間依 utility ratio 隨機選。
  - 每批延遲預算 L（剖析期決定，部署期固定使用）。
- 決策訊號：
  - 延遲預測器：線性迴歸，`T_batch = f(S_p, S_d, S_p², S_d², N_p, N_d)`（S＝prefill／decode token 總數，N＝請求數；§4.2 式 1）。訓練資料來自在目標硬體上系統性剖析不同批次組成。
  - SLO 感知剖析器：對給定的「負載＋SLO」組合試跑不同延遲預算，以二分搜尋找出滿足線上整體 SLO 的上限。
  - 執行期：剩餘延遲預算 t、剩餘 chunk 額度 c、剩餘記憶體 m（以 KV block 數計）。
  - 沒有用負載預測；沒有線上延遲回饋閉環（預算是離線剖析出來的）。
- GPU 共用的底層手段：**同一行程、同一模型、同一批次內的請求級共置**（continuous batching＋chunked prefill）。線上與離線請求被組進同一個前向批次，由引擎一次執行；不是兩個行程分一張卡。原文未使用 MPS、MIG、time-slicing、SM 切分或 kernel 攔截。實作建在 vLLM 與 Sarathi(-Serve) 之上。
- 演算法要點：
  1. 兩階段排程（附錄 A.1 Algorithm 2）：每步重設延遲預算 t ← L、chunk c ← C、記憶體 m ← 空閒記憶體＋離線保留量 M_off；先對線上佇列呼叫 SLO_AWARE_SCHEDULE；若 m < M_off 就搶占離線請求；再對離線佇列呼叫一次 SLO_AWARE_SCHEDULE。
  2. SLO_AWARE_SCHEDULE（Algorithm 1）：先處理 decode 中的請求——預測其延遲 t_req，線上階段一律排入，離線階段只有 t_req ≤ t 才排入並扣預算；再處理 prefill 中與等待中的請求——用 `PREDICTOR.get_max_tokens(t, c, m, r)` 算在延遲、chunk、記憶體三個預算下最多可處理多少 token，>0 就排入並扣三個預算；排不進時，線上階段會搶占低優先請求後重試，離線階段直接停止。
  3. 非同步：主行程與離線排程器之間用 message queue 傳遞批次中繼資料，離線排程器根據上一批的決策推算各請求狀態、做排程模擬，結果給下一步使用；支援 pipeline parallelism 時保留 K 步的排程歷史。
  4. Prefix Sharing Maximization（§4.3、附錄 A.2）：離線請求建成 Trie，依 DFS 順序取下一個請求，使共享前綴的請求相鄰以重用 KV cache。
  5. 防餓死版（附錄 A.3）：另維護一棵依新鮮度排序的自平衡 BST；每次以 utility ratio u 的機率從前綴樹取、否則取最久未服務者。
  6. 複雜度：預測 O(1)；整體排程 O(n)（n＝請求數）。預測器訓練約 15 ms（80,000 多筆樣本、CPU），每 iteration 推論約 18 µs。

## 3. 實驗環境
- 硬體：三種伺服器——一台 4 張 NVIDIA A100（各 40GB VRAM）、一台 4 張 NVIDIA A40（各 48GB VRAM）、一台 1 張 NVIDIA A5000（24GB VRAM）。"All servers have 64 CPU cores, 256GB DDR4 RAM, and a 1.5TB NVMe SSD."（§5.1）。致謝提到使用 NCSA 的 Delta 系統。
- 軟體：vLLM＋Sarathi，外加 1,300 行程式（"with 1,300 lines of additional code"）。編排（Kubernetes／Ray）：原文未述；HyGen 定位為 instance-level 排程器，上游假設另有系統級 router（例 Preble）。
- 推論工作負載（線上）：
  - 模型：端到端評估用 Llama2-7B（A100）與 Qwen-14B（A40）；消融另有 Sheared-LLaMA-2.7B（A5000）、Mistral-7B、Yi-34B（4×A40，TP=2、PP=2）。每個實例用幾張 GPU（除 Yi-34B 外）：原文未述。
  - 線上 trace：Azure LLM inference trace 2023 的 conversation trace（一小時生產 trace，含真實時間戳），隨機取樣到適合硬體的 QPS（T 秒內取 T×Q 筆）；消融另用 Mooncake trace。圖 10、17 的線上 QPS 橫軸為 0.5–2.5。
  - SLO：以四個指標（mean TBT、P99 TBT、mean TTFT、P99 TTFT）分別設定「interference tolerance ratio」（例 5%、8%、10%–50%），即共置後該指標允許的干擾幅度。
- 訓練工作負載：無（本文沒有訓練）。對應的「低優先工作」是離線推論請求：arXiv summarization 資料集（長文件摘要）；消融用 CNN/DailyMail 與 MMLU。
- 負載如何隨時間變化：真實生產 trace（Azure 一小時、Mooncake 一小時），含分鐘級突發；圖 1 顯示 Azure 一小時與兩分鐘內的變化，圖 13 顯示 Mooncake 一小時與十分鐘。沒有跑完整的日週期。
- 對照基線：
  - Sarathi：純線上。
  - Sarathi-offline：純離線，另外為離線負載搜尋最佳 chunk size（比預設高約 12% 吞吐）。
  - Sarathi++：作者在 Sarathi 上加入線上優先與搶占的混合服務，但不感知 SLO。
  - HyGen*：Sarathi++ 再加上以固定離線 QPS 限流（該 QPS 也經剖析以守住 SLO）。
- 指標與主要結果（數字照原文）：
  - 整體吞吐相對純線上最多 3.87×；同 SLO 下離線吞吐相對 HyGen* 最多 5.84×；總吞吐最多達 Sarathi-offline 的 84.3%。
  - 延遲預測器 MAPE：Llama2-7B 1.78%、Qwen-14B 1.07%；預測誤差超過 20% 時系統仍能守 SLO（附錄 B 引圖 16）。
  - PSM：離線吞吐最多 4×（模擬實驗）。
  - Yi-34B（TP=2、PP=2）：離線吞吐最多 1.89×。
  - A5000＋Sheared-LLaMA-2.7B：離線吞吐最多 2.18×、整體 1.30×。
  - 多 SLO 同時：固定 P99 TTFT 干擾 8%、mean TBT 干擾 10%–50%，兩者可同時受控。
- 實測或模擬：主要結果為實測（真實 GPU＋重播 trace）；prefix sharing 那一項是模擬（"In our simulation, we deducted the shared prompt prefix length between consecutive offline requests to simulate prefix sharing."，§5.3）。

## 4. 是否改模型／訓練（標記）
- 標記：【改推論端（解析度、批次、提早退出…）】（另：改推論引擎的排程器；不涉及訓練）
- 程度說明：
  - 改在推論引擎的排程層：在 vLLM／Sarathi 的排程器上加雙佇列、延遲預測器、兩階段組批、搶占與前綴樹，共 1,300 行。模型結構與輸出不變（Broader Impact："without modification to the structure or the outputs of the model"）。
  - 使用者端只需在送請求時標示線上或離線；不需動使用者程式碼。
  - 沒有訓練程式；若要把「離線請求」換成「訓練步」，本文沒有提供任何對應機制（反向傳播的記憶體與延遲模型都不在預測器的特徵裡）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低（單卡 7B／14B 的主結果）；中（若要 4 卡 TP=2、PP=2 的 Yi-34B 那組）。
- 需要而我們有的：A40——原文的 Qwen-14B 與 Yi-34B 實驗就是在 A40 上做的（原文寫 48GB，我們的規格記為 46 GB）；程式碼公開；vLLM／Sarathi 為 Apache-2.0；模型（Llama2-7B、Qwen-14B、Mistral-7B、Sheared-LLaMA-2.7B）與資料（Azure LLM inference trace 2023、arXiv summarization、CNN/DailyMail、MMLU）均為公開可下載（Llama2 需在來源處申請存取）。不需要 MPS、MIG、Jetson 或多主機。
- 需要而我們沒有的：
  - 4 張 A40（我們只有 2 張）——Yi-34B 的 TP=2、PP=2 配置需要 4 張，無法照原樣重現。
  - A100 40GB（Llama2-7B 的主結果在 A100 上）與 A5000；換成 A40 跑則絕對數字不同。
  - Mooncake trace 的取得方式原文只給引用，未核對是否可直接下載。
  - 主機規格略小於原文（我們 32 核／125 GB，原文 64 核／256GB），對單卡實驗應無礙（此為推測）。
- 可行的替代方式與會損失什麼：
  - 單張 A40 跑 Llama2-7B 或 Qwen-14B＋Azure trace＋arXiv summarization：可重現「守 SLO 下的離線吞吐增益」趨勢；Llama2-7B 的數字無法與原文 A100 結果逐點對照。
  - Yi-34B 改成 2 張 A40 只開 TP=2 或只開 PP=2：損失「TP 與 PP 同時存在時仍有效」這個消融點。
  - 若想讓它貼近我們的題目（訓練與推論共存），需把離線佇列的內容換成訓練步並重做延遲預測器的特徵——這已是新方法，不是重現。
- 粗估工作量：約 3–5 天（建環境與下載模型／trace 1–2 天；跑延遲預測器剖析與 SLO 剖析 1 天；主實驗與基線 1–2 天）。前提是公開的 repo 可直接執行；若要自行補 Sarathi++／HyGen* 基線則再加數天。

## 6. 對我們有用的地方
- 可借的機制：「每批延遲預算」的兩層設計——離線用二分搜尋把整體 SLO（P99 或平均）換算成單批延遲上限，線上再用 O(1) 的線性模型決定還能塞多少低優先工作。這個結構可以對應到我們的問題：把「低優先工作」從離線請求換成訓練步，把「批延遲」換成推論週期內的可用時間。
- 可當基線的概念：Sarathi++（高優先先排、可搶占、但不感知 SLO）對 HyGen（感知 SLO）的對比，正好對應我們「單純優先權」對「有預測／預算的准入」兩種做法；HyGen*（固定速率限流）對應「固定份額」做法。
- 可引的數字與觀察：線上請求率幾分鐘內可變動 3×（Azure trace）；固定離線 QPS 的限流（HyGen*）比逐批依預算填充差最多 5.84×——支持「靜態配額不如逐步依餘裕填充」的論點；線性迴歸延遲預測 MAPE 約 1–2%，且誤差到 20% 仍可靠外層預算守住 SLO。
- 與我們場景的差異：(a) 沒有訓練，低優先工作是推論，沒有反向傳播、沒有模型更新；(b) 高低優先工作是同一模型、同一批次，干擾可以用 token 數精確建模，我們是不同模型、不同行程；(c) SLO 以「相對純線上的干擾容忍比例」定義，不是固定毫秒期限；(d) 評估只有一小時 trace，沒有日週期。

## 7. 疑點與待確認
- 「interference tolerance ratio」的正式定義（相對於哪個基準、如何計算）正文沒有給公式；從圖 3、圖 10 的敘述推測是相對純線上 Sarathi 的延遲增幅上限，需看程式碼或圖確認。
- 式 (1) 的特徵含 S_d²，附錄 B 式 (2) 則為 `f(S_p, S_d, S_p², N_p, N_d)`，沒有 S_d²；實作用哪一組需看程式碼。
- 附錄 Algorithm 3、4 的 decode 分支寫 "if t > t_req then break"，與 Algorithm 1 的「t_req ≤ t 才排入」方向相反，疑為筆誤。
- 授權說明把 Azure LLM Inference trace 標為 [56]，正文則引 [41]（Splitwise）；文獻編號不一致。
- 摘要寫 "3.9-5.8× throughput gains over online and hybrid serving baselines"，實際是兩個不同比較：3.87× 是整體吞吐對純線上，5.84× 是離線吞吐對 HyGen*；引用時要分開講。
- PSM 的 4× 增益是模擬（以扣除相鄰離線請求的共享前綴長度估算），不是實機 KV 重用。
- Llama2-7B、Qwen-14B 各用幾張 GPU（單卡或多卡）原文未述；線上取樣後的 QPS 值、chunk size、各 SLO 的絕對延遲值在正文也未以文字列出（只在圖中）。
- 延遲預算是針對「給定負載＋SLO」離線剖析出來的固定值；負載分布改變時何時重新剖析、剖析要跑多久，原文未述（Limitations 只說預測器在高度動態或對抗性輸入下可能退化）。
- 檔名月份：NeurIPS 2025 的舉辦月份非原文所載，我依一般認知填 12；若主持人改用 arXiv 首版則為 2025-01。
- 公開 repo 我沒有打開核對內容是否包含論文全部實驗腳本。
