# GPUColo（2024 IEEE ICDCS）

## 0. 基本資料
- 完整標題：Latency-guaranteed Co-location of Inference and Training for Reducing Data Center Expenses
- 作者／單位：Guoyu Chen、Srinivasan Subramaniyan、Xiaorui Wang／The Ohio State University
- 發表：IEEE 會議論文，2024-07。NSF PAR 紀錄頁（https://par.nsf.gov/biblio/10560010）記載：Publisher IEEE、Date Published 2024-07-23、Location "Jersey City, NJ, USA"、ISBN 979-8-3503-8605-9、ISSN 2575-8411、DOI 欄為「not currently available」、**會議名稱欄為空**。全文 PDF 首頁與頁尾也沒有會議名稱。會議名稱「2024 IEEE 44th International Conference on Distributed Computing Systems (ICDCS)」、頁 473–484、DOI 10.1109/ICDCS60910.2024.00051 來自網路搜尋結果摘要（引述作者個人頁的 BibTeX），屬二手資訊，未對 IEEE Xplore 核對。
- 程式碼是否公開：未見（原文無連結；2026-11-19 做一次網路搜尋未找到程式碼庫）。
- 核對程度：✓ 讀過全文（§I–§IX，12 頁；參考文獻清單略過）。讀取來源：https://par.nsf.gov/servlets/purl/10560010 （作者接受稿 PDF 轉文字；Fig. 8、9、11、12、13 的圖內數值只能讀到內文敘述）。

## 1. 提出的問題
資料中心為了守住推論延遲 SLO，習慣把推論與訓練分在不同的伺服器群，並依最壞情況超額配置推論伺服器；結果 GPU 利用率低、資本支出高。作者引述的例子是某大型線上服務商訓練用 1 萬多張 GPU、推論用至少 5 倍，以及某生產叢集 6000 張 GPU 兩個月的分析顯示推論伺服器平均利用率不到 18%。若訓練與推論能在同一張 GPU 上共置且有明確的 SLO 保證，推論突發時就少跑訓練、之後再多跑。難處在 MPS 本身不認得 SLO，而且用 MPS 動態調整份額要重啟行程。
- 引文（§I）："However, though MPS has facilitated GPU spatial sharing, co-locating inference and training processes remains challenging due to the risk of inference SLO violation, because MPS itself is not designed to be aware of any SLO for any latency guarantees."
- 引文（§IV-B）："Due to required data copying when a process restarts, dynamically adjusting MPS can introduce an overhead of 5-15 seconds based on our testbed measurements."

## 2. 方法
- 核心想法：每張共置的 GPU 上放一個兩層回饋控制器，把量到的推論延遲控制到 SLO 設定點。內層（快、便宜）調訓練工作的「週期性休眠時間」；外層（慢、貴）調訓練工作的 MPS thread percentage。推論行程的 MPS 固定在 100% 且永不重啟，只有訓練被調。延遲高於 SLO 就壓訓練，低於 SLO 就把資源還給訓練——目標是「剛好壓在 SLO 上」以最大化訓練吞吐。
- 決策變數：(1) 訓練工作每個 iteration 之後的休眠時間 s(k)（測試床上限 1 秒）；(2) 訓練工作的 MPS active thread percentage（1%–100%）。工作派到哪張卡用 first-fit bin packing（依工作要求的 GPU 利用率與記憶體），原文明說派工不是重點。
- 決策訊號：延遲回饋——每個控制週期量到的「推論每 batch 平均延遲」與 SLO 的差。系統模型（延遲 vs 休眠時間的線性關係）由離線系統鑑別得到。沒有負載預測。
- GPU 共用的底層手段：
  - **NVIDIA MPS**，以環境變數 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 設定："To implement the MPS Actuator, we can configure an environment variable CUDA MPS ACTIVE THREAD PERCENTAGE, based on the value calculated by the GPU resource optimizer, which is limited between 1% and 100%. The training workload is then restarted to enforce the new MPS percentage."（§VI）
  - 推論固定 100%、訓練 1–100%，允許總和超過 100%（超賣）："MPS caps are relative among processes"（§IV-B）。
  - **週期性休眠**（等同粗粒度分時）：兩種實作——在訓練程式中插入 sleep 函式；或不改程式，用 `SIGSTOP`／`SIGCONT` 暫停與恢復訓練行程（"takes less than 5ms to pause/resume a GPU process based on our testbed measurements"，§IV-B）。
  - 原文提到同法可套用 AMD 的 CU Masking，但未實作。
- 演算法要點：
  - 內層：控制週期 T＝4 秒（要夠長以平均多個推論、夠短以反應突發、且致動開銷 2 ms 可接受）。系統模型 l(k) = m·s(k) + n，動態式 l(k+1) = l(k) + m·u(k)。比例控制器 u(k) = (1/m)(Lref − l(k))，s(k+1) = s(k) + u(k)（增量式，等效帶積分）。不用 PID 的理由：增量已含積分、微分項會放大延遲雜訊。
  - 外層：週期 100 秒（每 25 個內層週期一次），等內層收斂後讀同一個延遲量，算新的訓練 MPS 百分比；與 SLO 的差超過門檻（例如 2%）才動作；新值靠重啟訓練行程生效。外層控制器的設計細節原文省略（"The design of the outer loop is similar and so omitted due to space limitation"，§IV-C）。
  - SLO 的切法：把工作的 SLO 除以 batch 數得到每 batch 的目標延遲（例：SLO 5 秒、100 個 batch → 每 batch 50 ms）。
  - 系統鑑別：以不同 s(k) 與不同訓練 MPS 值（20%、50%、90%）量延遲，線性模型 R² > 79%。
  - MPS vs 休眠的對照量測（§IV-B，RTX 3090，推論 ResNet-50）：
    - 只調 MPS：訓練從 80% 降到 20%，訓練 SM 佔比 38.15% → 1.128%，推論延遲 15.1 ms → 5.62 ms，但重啟訓練行程花 7 秒。
    - 只調休眠（無 MPS）：休眠 0.2 秒 → 0.8 秒，訓練 SM 佔比 32.8% → 15.8%，推論延遲 6.68 ms → 5.52 ms，開銷約 2 ms。
    - MPS 開著、只調休眠：SM 佔比 26.3% → 2.89%，延遲 7.95 ms → 6.2 ms。
    - 結論：MPS 調整範圍大但開銷大；休眠開銷可忽略但範圍小。

## 3. 實驗環境
- 硬體：兩台伺服器，各一顆 Intel Xeon Gold 5215 與一張 NVIDIA RTX 3090（24 GB）；CPU 頻率設 3.7 GHz，GPU 2.1 GHz（功率上限 350 W）。
- 軟體：Ubuntu 20.04 LTS、CUDA Toolkit 11.6、PyTorch 1.12.1。無 Kubernetes（派工器為自寫）。大規模部分用自寫的 Python 模擬器。
- 推論工作負載：ResNet50，batch size 在 105–115 之間變動；SLO 90 ms（每 batch 平均延遲；另掃 75–95 ms、步距 5 ms）。資料集：原文未述。請求到達率：原文未述（推論是連續跑 batch 的工作，沒有逐請求的到達過程）。
- 訓練工作負載：Wide ResNet101，依 PyTorch transfer learning tutorial 設定，每個訓練工作 100 個 iteration；常駐共置，無觸發條件。
- 負載如何隨時間變化：
  - 測試床 A：把推論 batch size 在 90 秒時由 105 調到 115、290 秒調回，模擬突發（幅度依 PAI trace 觀察到的變動設定）。
  - 測試床 B：從 Alibaba PAI trace 取樣 12 個工作（6 推論、6 訓練），分三個階段到達（0 秒、1800 秒、3400 秒）。
  - 模擬：Alibaba PAI trace（2020 年 7–8 月、6500 多張 GPU、57 天）；trace 中推論：訓練工作比 3:1；第 20–40 天把推論工作複製一倍模擬突發。
- 對照基線：No Co-location（推論與訓練分群、每卡一次一個工作）、Separate Co-location（分群、各自群內 MPS 均分；模擬時推論：訓練 GPU 為 5:1）、Simple Co-location（混放、均分）、Conservative Co-location（混放、推論各 40%、訓練各 10%）、GSLICE（只共置推論、只調 MPS；作者把它擴充成也控訓練工作，控制週期取 25 秒）、Open（無控制）。
- 指標與主要結果（照原文）：
  - 測試床 A：GPUColo 的推論吞吐比擴充版 GSLICE 高 36.1%、訓練吞吐高 51.5%；SLO 80 ms 時訓練吞吐為 GSLICE 的 2.8 倍；SLO 75 ms 時 GPUColo 延遲高出 1 ms（休眠與 MPS 都已到界限，控制器飽和）。外層在 100 秒時把訓練 MPS 由 80% 降到 30%。
  - 測試床 B：No Co-location、Separate、GSLICE 都要 2 張 GPU；Simple、Conservative、GPUColo 用 1 張；Simple 違反 SLO，Conservative 訓練吞吐低很多（Fig. 11，數值正規化到 GPUColo，內文無具體數字）。
  - 模擬：GPUColo 平均用 766 張 GPU；No Co-location 3059 張；Separate 5:1 3625 張；GSLICE 1538 張。相對 No Co-location 省 74.9%（2293 張）、相對 GSLICE 省 50.2%（772 張）；以 A100 每張約 10,000 美元估，省 2,290 萬美元。SLO 違反率 GPUColo 平均 1.1%，GSLICE 27.2%（突發期間 28.4%）；模擬中每個工作的 SLO 設為其 trace 中長度的 0.96。
  - 動機例（數值分析，非實測）：兩推論＋兩訓練；SLO-aware 理想解讓推論剛好 56 秒、61 秒完成，訓練 96 秒；GPUColo 實測為 55 秒、60 秒、訓練 106 秒。
- 實測或模擬：兩者皆有。控制行為與 GSLICE 比較為實測（單張 RTX 3090 上一推論一訓練；12 工作例子）；74.9% 省卡與 1.1% 違反率為 trace 驅動模擬（模擬器每圈代表 1 秒，工作速度由分到的 GPU 利用率決定）。

## 4. 是否改模型／訓練（標記）
- 標記：【控制訓練執行（暫停／休眠／逐步排程）】；採 SIGSTOP／SIGCONT 路徑時對訓練程式為【不改】
- 程度說明：不改模型、不改框架、不改訓練超參數。內層休眠可以完全在行程外用訊號做（不動使用者程式），或在訓練迴圈每個 iteration 後插一個 sleep。外層改 MPS 百分比需要**停掉並重啟訓練行程**（5–15 秒；原文歸因於重啟時的資料複製），重啟後訓練進度如何保留（checkpoint 與否）：原文未述。推論行程不重啟。改動行數：原文未述。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低
- 需要而我們有的：MPS 與 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（我們已有四片 MPS daemon 上線）；單卡即可（原文控制實驗就是一張卡上一推論一訓練）；PyTorch；ResNet50 與 Wide ResNet101 為 torchvision 公開模型；可對訓練行程送訊號或改訓練迴圈；Alibaba PAI trace 公開；模擬器只需 CPU。
- 需要而我們沒有的：程式碼未公開（控制器、延遲監測、MPS 致動器、模擬器要自己寫）；RTX 3090（我們是 A40，數字不可直接比，系統模型的 m、n 要重新鑑別）；外層控制器的設計細節原文省略，要自己補。
- 可行的替代方式與會損失什麼：
  - 在一張 A40 上：推論行程 MPS 100% 常駐；訓練行程由外部控制器管理。內層每 4 秒讀平均 batch 延遲、算新的休眠時間，用 SIGSTOP／SIGCONT 或訓練迴圈內 sleep 執行；外層每 100 秒視誤差重啟訓練 pod／行程換 MPS 百分比。
  - 在 Kubernetes 上，「重啟訓練行程換 MPS 百分比」會變成重建 pod（我們的 MPS 份額是 YAML 注入），開銷會比原文的 5–15 秒大，需重新選外層週期；訓練要靠我們既有的 checkpoint 約定續跑。
  - 可把推論負載換成我們的波束／通道模型與 UE 週期性請求，但原文的「延遲」是連續跑大 batch（105–115）的平均 batch 延遲，不是逐請求的尾端延遲；換成我們的負載後這已是延伸實驗而非重現。
  - 大規模模擬可照原文敘述重寫，但模擬器的速度模型（工作速度＝分到的利用率比例）細節不足，數字未必對得上。
- 粗估工作量：單卡控制實驗 3–5 天（系統鑑別 1 天、內外層控制器與致動 2–3 天、與固定份額基線比較 1 天）；PAI trace 模擬另加 3–4 天。

## 6. 對我們有用的地方
- 幾乎是我們環境的直接基線：只用 MPS thread percentage＋行程暫停，不需要 MIG、不改框架。可當「回饋式份額調整」對照組，與我們的預測式／地板保留方法比較。
- 可引的量測：改 MPS 百分比＝重啟行程，5–15 秒（該次 7 秒）；SIGSTOP／SIGCONT 暫停恢復 <5 ms；同樣把訓練壓低，MPS 讓推論延遲 15.1 → 5.62 ms，休眠只有 6.68 → 5.52 ms。這組數字支持「份額調整慢而有效、暫停快而幅度小」的兩層分工，也可對照我們量到的重啟 3–4 秒。
- 「推論 MPS 固定 100%、只動訓練」的設計選擇（避免重啟推論）可直接採用；原文也示範了 MPS 上限總和超過 100% 的超賣用法。
- 與我們場景的差異：它把延遲「控制到 SLO 上」（平均值追設定點），不是守尾端延遲或違反率；突發只是 batch size 增加約 10%；沒有逐請求到達過程。我們的推論是週期性、看違反比例，設定點要另外留餘裕。

## 7. 疑點與待確認
- 會議名稱不在 PDF 與 NSF 紀錄頁上，ICDCS 2024／頁碼／DOI 為二手資訊，引用前需對 IEEE Xplore 核對。
- 「SLO guarantee」實際是「每 batch 平均延遲收斂到設定點」，不是尾端延遲保證；SLO 75 ms 時控制器飽和、延遲超出 1 ms，原文自己承認。
- §IV-B 量 SM 佔比的實驗不是用 PyTorch 訓練："we emulate DNN training using some matrix computations in CUDA and any needed data copying is emulated too"——MPS 與休眠的對照數字來自模擬的訓練負載，真實訓練是否相同未驗證。
- 線性模型 R² 只有 >79%；穩定性分析與證明以篇幅為由省略，外層控制器設計也省略。
- 重啟訓練行程後的訓練狀態如何保留、重啟期間損失多少進度，原文未述；訓練只有 100 個 iteration，重啟成本佔比可能被低估或高估，無從判斷。
- GSLICE 基線是作者擴充後的版本（原 GSLICE 不共置訓練），且控制週期 25 秒是作者選的；原文自己說明 GSLICE 並非為此設計。
- 模擬中「SLO 設為工作在 trace 中長度的 0.96」語意不清（比原長度還短的 SLO？），且 trace 的工作長度是批次工作時長而非請求延遲；74.9% 省卡數字建立在「工作速度與分到的利用率成正比」的模擬假設上。
- 動機例 Table I 寫推論單獨執行 30 秒、35 秒，內文寫 31 秒、36 秒，兩處不一致。
- 原文只討論休眠時算力（thread）的釋放，未討論被暫停的訓練行程所佔 GPU 記憶體如何處理（筆記者推測不會釋放，需實測）。
- 分散式訓練只在 §IV-A 以一段話帶過（被拖慢時其他 GPU 上的同步夥伴暫停），未實驗。
