# Zeng-DAG-Retraining（SRS／MRS）（2025 INFOCOM）

## 0. 基本資料
- 完整標題：Online Scheduling of Edge Multiple-Model Inference with DAG Structure and Retraining
- 作者／單位：Yifan Zeng、Ruiting Zhou、Lei Jiao、Renli Zhang／武漢大學、東南大學、University of Oregon
- 發表：IEEE INFOCOM 2025（2025-05）；DOI 原文 PDF 未載；無 arXiv 版（未查到）
- 程式碼是否公開：未見（原文未提供連結）
- 核對程度：✓ 讀過全文（含附錄證明、參考文獻）；讀取來源：本機 PDF `/home/mitlab/stress_test/kubeflow/standalone/paper/10_26問題背景探索/pdf_10_31/Zeng_INFOCOM2025_DAG_retraining.pdf`

## 1. 提出的問題
邊緣應用常由多個模型組成 DAG（例：lifelogging＝物件偵測→人臉→年齡／性別、車輛分類）。資料漂移讓小模型精度下降，需要重訓；但重訓與推論搶同一批邊緣 GPU，重訓會拉長請求完成時間。作者認為既有工作（Ekya、AdaInf）沒有把「重訓任務」與「DAG 內推論任務」一起做線上排程：Ekya 只處理單模型且每個模型都重訓；AdaInf 只用 SLO 剩餘時間重訓、精度提升有限；兩者都是離線（預知請求）設定。

引文（Sec. I）：
- "Allocating more resources for retraining may lead to insufficient resources for inference tasks, thus extending request completion times. Conversely, retraining models with limited resources may result in lower inference accuracy after training."
- "Noted that both Ekya and AdaInf are tailored for offline requests and unable to manage online requests."

## 2. 方法
- 核心想法：把每個模型的「重訓任務」當成一個節點插進該請求的 DAG，成為該模型推論節點的前驅（重訓完才用新模型推論）。然後用 list scheduling 把擴充後的 DAG 的所有節點（推論＋重訓）一起放到多台異質邊緣伺服器上。是否重訓、用哪個重訓組態，取決於「精度提升」是否大於「多出的完成時間」。
- 決策變數：
  - x：每個任務（推論或重訓）放到哪一台邊緣伺服器。
  - y：每個模型是否重訓、選哪一個重訓組態 u_h=(b_h 重訓樣本資料量, n_h 重訓工作量〔GPU time〕, o_h 重訓所需計算資源〔GPU 份額〕)。
- 決策訊號：離線剖析得到的函數 f(u_h, m)（重訓組態→訓練後精度）；模型目前精度 a；任務工作量、各伺服器運算速度 S_j、頻寬。作者說 f() 需定期重新剖析（Sec. V-A "Offline Profiling"）。
- GPU 共用的底層手段：MPS。原文只有一句 "we use the Multi-Process Service (MPS) to partition GPU resources for tasks in requests"（Sec. V-A），**未述** 是否用 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`、份額粒度多少。資源限制在模型中只是 Σc ≤ C_j（式 8）。
- 演算法要點：
  - 目標函數（式 9）：min Σ_k [ 請求完成時間 + θ·Σ_i(1−A_i) ]，θ 表示使用者願意用多少時間換一單位精度；另有每個模型精度 ≥ A_min 的限制。問題 NP-hard。
  - Alg. 1 List Scheduling：以 φ(i)=max_{後繼}{平均執行時間＋最大傳輸時間＋φ(後繼)} 算優先權（即 HEFT 式 upward rank），依序把任務指派到「完成時間最早」的伺服器。
  - Alg. 2 SRS（單一請求）：先只排推論 DAG（估推論資源與延遲）→把 DAG 攤成單鏈→對每個模型挑使 ΔP(i,h)=重訓執行時間＋模型與樣本傳輸時間＋θ(a_i − f(u_h,m_i)) 最小的組態，加上重訓節點→再跑一次 Alg. 1 排擴充 DAG。（原文 Alg. 2 第 4–5 行寫成一律加入重訓節點；本文 Sec. I 則說「否則不重訓」，推測 ΔP≥0 時不加，見第 7 節疑點。）
  - Alg. 3 MRS（多請求線上）：每個新請求先呼叫 SRS 得 Y，各請求維護一個依優先權排序的任務清單；每次取各清單首項組成候選集，挑「最早可開始」的任務，放到完成時間最早的伺服器。
  - 理論：SRS 的解 M_alg ≤ (s_max/s_min)·M_opt + Σt_trans_max + θΣ(1−a_i)（Theorem 1）。
  - 排程器本身開銷：每個 2 秒時槽 0.013 秒（0.65%）。

## 3. 實驗環境
- 硬體：原文稱「以容器建構的邊緣環境」：5 台邊緣伺服器＋1 個儲存叢集＋1 個 controller；"Each edge server is equipped with two NVIDIA A100 GPUs, each with 80GB of memory"；儲存叢集 2 台 OSS，各 256 GB、各一張 "Nvidia GTX 2060"（原文如此）。GPU 運算速度設為 [9.7, 19.5] teraflops；伺服器間 [3,5] Gbps、到儲存叢集 [7,10] Gbps。
- 軟體：容器；框架、編排系統原文未述。無 RAN。
- 推論工作負載：5 個應用（life logging、image processing、video monitoring、social media、TF cascade）。lifelogging 用 TinyYolo、InceptionV3、MobileNetV3、ShuffleNet、EfficientNet，資料集 Adience（26580 張、2284 人），40% 用於預訓練。其餘四個應用的模型與資料集取自 InferLine；增加應用數的實驗取自 AdaInf。推論任務資料量 [0.8,1.6] MB、工作量 0.1–0.5 GPU times。**沒有明確的延遲 SLO**（目標是最小化完成時間）。
- 訓練工作負載：對上述模型做重訓；組態維度含訓練集大小、epoch 數、batch size、凍結層、資源比例。動機實驗：InceptionV3 用 144 個樣本、2 個 epoch 即可達高精度；多數重訓在有限 GPU 份額下可於短時間完成（圖 5，具體秒數需看圖，文字未給）。標籤由儲存叢集上的 golden model 產生；漂移樣本由邊緣伺服器偵測後送到樣本池，重訓後清空樣本池。
- 負載如何隨時間變化：請求到達依 Alibaba cluster trace，依比例縮放到實驗總時長；資料漂移的製造方式原文只說「dynamic environment」，重訓樣本是「從測試集隨機抽樣」。
- 對照基線：AdaInf、Ekya、PASS（優先權 DAG 排程，另加「週期性重訓所有模型」）。
- 指標與主要結果：平均推論精度、正規化請求完成時間。MRS 精度維持約 85%，AdaInf 約 60%，Ekya 比 MRS 低約 15%；完成時間比 Ekya、AdaInf 快 45% 以上。摘要："MRS can enhance the inference accuracy by 25% while reducing the request completion time by 45%"。θ 取 3 為其系統的折衷點。
- 實測或模擬：原文稱 testbed（容器），但運算速度、頻寬都以區間給定，並以「GPU times」「teraflops」描述工作量，實際是真實執行還是參數化模擬**無法從原文確定**（見第 7 節）。

## 4. 是否改模型／訓練（標記）
- 標記：【選訓練組態】【控制訓練執行（決定是否重訓、何時排入）】
- 程度說明：不改模型結構，也不改訓練框架。重訓是標準微調，排程器只從離線剖析好的組態集合 U 中挑一組（樣本數、epoch、batch size、凍結層、GPU 份額）。重訓一旦排入就是 DAG 內的一個不可搶占任務，沒有暫停／切片機制。使用者訓練程式需能接受這些超參數，改動量原文未述。重訓後參數需同步到所有邊緣伺服器（計入傳輸時間）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：GPU＋MPS（2 張 A40 可用 MPS 份額切出多個「虛擬邊緣伺服器」）；容器／Kubernetes；公開模型（TinyYolo、InceptionV3、MobileNetV3、ShuffleNet、EfficientNet）；Alibaba trace 公開。
- 需要而我們沒有的：5 台各 2 張 A100 80GB 的多主機（共 10 張 GPU）；作者的程式碼（未公開）；Adience 資料集需另外申請下載；InferLine 四個應用的模型與資料需自行拼湊；資料漂移的具體製造方式原文未述，無法照做。
- 可行的替代方式與會損失什麼：用 2 張 A40、每張以 MPS 切成數個份額當作異質「伺服器」，伺服器間傳輸時間用人工延遲模擬。損失：異質速度與網路傳輸不是真的，10 張 GPU 的規模縮成 2 張；結果數字不可直接比較。
- 粗估工作量：約 1–2 週：重寫 list scheduling＋SRS／MRS（演算法本身簡單，數百行）、做每個模型的重訓組態離線剖析（最耗時）、準備 Adience 與漂移切分。

## 6. 對我們有用的地方
- 「把重訓當成推論請求 DAG 的前驅節點」是一個清楚的建模方式：重訓不是背景工作，而是會直接延後使用它的那個請求。可拿來對比我們「訓練是獨立工作、推論是常駐」的設定。
- 目標函數「完成時間＋θ×精度損失」與「ΔP<0 才重訓」的准入規則很簡單，可當作「是否值得現在重訓」的基線判準。
- 可引的現象：短重訓（少量樣本、2 個 epoch）就能明顯回升精度（Sec. II-B）；Ekya「每個模型都重訓」造成資源浪費的批評。
- 與我們的差異：沒有週期性／硬性延遲 SLO，只最小化完成時間；多主機放置問題為主，單卡內 GPU 干擾沒有量測；MPS 只是切份額的工具，未研究其隔離性。

## 7. 疑點與待確認
- "NVIDIA A100 80GB"、"GTX 2060" 為原文寫法（對應產品應是 A100 與 RTX 2060，照原文記錄）。
- 「容器建構的五台邊緣伺服器」是否真的各有實體 GPU，還是在少數 GPU 上以容器＋MPS 模擬，原文不清楚；運算速度以 teraflops 區間設定，偏向參數化。
- Alg. 2 虛擬碼對每個任務都加入重訓節點，沒有寫出「ΔP≥0 則不重訓」的分支；與 Sec. I 的文字敘述不一致。
- MPS 的具體參數、是否每個任務一個行程、份額如何對應 c_i，原文未述。
- 資料漂移如何產生（Adience 上的時間序）未述；圖 2 的時間軸單位是秒（100–400 秒），漂移尺度很短。
- 精度數字（85% vs 60%）是多個模型的平均，各模型任務不同，平均的意義需留意。
