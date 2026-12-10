# Fulcrum（2025 arXiv）

> 場景說明：本篇不限影像（工作負載含影像分類、物件偵測、BERT 問答、LSTM 文字預測），對象是 Jetson 邊緣加速器，故檔名場景欄用「通用」；主持人可視需要改歸類。

## 0. 基本資料
- 完整標題：Fulcrum: Optimizing Concurrent DNN Training and Inferencing on Edge Accelerators
- 作者／單位：Prashanthi S. K.、Saisamarth Taluri、Pranav Gupta、Amartya Ranjan Saikia、Kunal Kumar Sahoo、Atharva Vinay Joshi、Lakshya Karwa、Kedar Dhule、Yogesh Simmhan／Indian Institute of Science（IISc）, Bangalore
- 發表：arXiv 2509.20205v1（2025-09-24，cs.DC）；正式期刊／會議原文未載（文中自稱 "article"，並說擴充自先前 2 頁 poster）；https://arxiv.org/abs/2509.20205
- 程式碼是否公開：未見（原文未提供連結）
- 核對程度：✓ 讀過正文全文（§1–§9）；附錄的虛擬碼（Algorithm 1、2）與圖 15 未細讀；表 4 以 PDF 轉文字後欄位錯亂，模型清單為盡力還原；讀取來源：https://arxiv.org/pdf/2509.20205

## 1. 提出的問題
Jetson 這類邊緣加速器已強到可以在裝置上訓練（聯邦學習、持續學習），因此會同時跑訓練與推論。但 Jetson 不支援 MPS 與 MIG：兩個行程同時跑時由 GPU 驅動以微秒級時間片交錯（native interleaving），推論延遲變異很大；改用同一行程內的 CUDA streams（空間共用）訓練吞吐較好，但推論延遲仍因不可預期的資源阻塞而抖動，即使給推論高優先權 stream 也一樣。另外 Jetson 有上萬種電源模式（CPU 核數、CPU／GPU／記憶體頻率），現場部署又有功率上限，逐一剖析太貴。作者要在「延遲預算＋功率預算」下最大化訓練吞吐，並把剖析成本壓低。

引文：
- §1："Contemporary edge accelerators like Nvidia Jetson do not support native GPU sharing using CUDA Multi Process Service (MPS) or Multi-Instance GPU (MIG), present in server-grade GPUs."
- §1："E.g., in Cfg 8 of Figure 2, 65%ile of inference requests violate the budget and the training throughput is 10.8% below a nominal optimal."

## 2. 方法
- 核心想法：**managed interleaving**——應用層排程器（Fulcrum）一次只讓一個 DNN 用 GPU，以「minibatch」為粒度交錯：跑 τ_tr 個訓練 minibatch→跑一個推論 minibatch（批次大小 β_in）→再跑訓練…。因為切換點在 minibatch 邊界，推論延遲分布很緊、可預測。再搭配搜尋（GMD）或主動學習取樣（ALS）找電源模式與推論批次大小。
- 決策變數：電源模式 pm（CPU 核數、CPU 頻率、GPU 頻率、記憶體頻率）；推論 minibatch 大小 β_in（1、4、16、32、64）；每個推論 minibatch 之間插入幾個訓練 minibatch τ_tr。**訓練的 minibatch 大小不動**（固定 16）。
- 決策訊號：線上／離線剖析（每個電源模式跑約 40 個 minibatch 量時間與功率）；推論到達率 α_in；使用者給的延遲預算 λ̂ 與功率預算 p̂。模型：峰值延遲 λ_in = (β_in − 1)/α_in + t_in（排隊等滿一批＋執行時間）；交錯後 minibatch 時間＝訓練與推論各自時間相加、功率＝兩者取大（作者實測確認），所以問題由 m×n 組合降為 m+n。
- GPU 共用的底層手段：應用層分時（minibatch 級互斥），不靠 MPS／MIG／streams。對照了 (N) 驅動原生時間片、(S) 單行程多 CUDA stream＋高低優先權、(M) managed interleaving。
- 演算法要點：
  - 併發問題：max θ_tr（訓練吞吐，minibatch/s）s.t. λ_in ≤ λ̂、p ≤ p̂；次要目標 min λ_in。β_in 越大→等待湊批的閒置時間越長→可塞更多訓練 minibatch（推論時間隨批次次線性成長），所以取「滿足延遲的最大 β_in」，平手取小者。
  - GMD（Gradient-descent based Multi-Dimensional search）：先剖析各維度中點的電源模式；依功率是否超標，各維度各取最低（或最高）值再剖析 4 點；算各維度的「時間斜率／功率斜率」比 ρ，挑 ρ 最大的維度做二分並剪枝（功率對各維度單調），更新斜率後重複。剖析預算：訓練 10、推論 11、併發 15 個模式，5–10 分鐘得解。併發時先 branch-and-bound：用最快模式 MAXN 檢查某 β_in 能否滿足延遲，不行就降 β_in；搜尋中以「功率較高的那個工作負載」的斜率為準；無解則回溯到較小 β_in。每換一個問題設定要重跑。
  - ALS（Active Learning-based Sampling）：用小 NN（256-128-64-1）預測時間與功率，但 NN **只用來挑下一批要剖析的模式**（Greedy Sampling on output，使預測功率值分散），最終決策只查「實測點構成的部分 Pareto 前緣」，因此不會有預測誤差造成的違規。訓練 50 個模式、推論／併發最多 145 個（分延遲×到達率四象限取樣），約 1.5 小時，可重用於同一工作負載的各種預算與到達率。
  - 動態到達率：ALS 的樣本直接重用；GMD 重用歷史剖析，延遲違規時回溯換批次大小。
  - 也延伸到「急迫推論＋非急迫推論」兩個併發推論。

## 3. 實驗環境
- 硬體：1 台 NVIDIA Jetson AGX Orin 開發套件（12 核 ARM A78AE、Ampere GPU 2048 CUDA cores、32 GB LPDDR5 統一記憶體、最大 60 W）；約 18,096 種電源模式，實驗取 441 種（3 種核數×7 CPU 頻率×7 GPU 頻率×3 記憶體頻率）當 ground truth。風扇全速、關閉 DVFS；用板上 INA3221 量功率（jtop 每 1 秒取樣）。
- 軟體：Ubuntu 20.04、JetPack 5.0.1、CUDA 11.4、PyTorch 1.12、torchvision 0.13；DataLoader 4 個 worker。無 Kubernetes。
- 推論工作負載：MobileNetV3、ResNet50、YOLOv8n、BERT（large，340M 參數）、LSTM（表 4 轉文字錯亂，資料集可辨識者：GLD23k、ImageNet Val）。到達率 30–90 RPS（併發 30–120 RPS；BERT 1–15 RPS），延遲預算 50–1000 ms（併發 500 ms–2 s；BERT 1–10 s），功率預算 10–50 W（BERT 到 60 W）。延遲定義為每個 minibatch 的排隊＋執行時間的峰值。
- 訓練工作負載：MobileNetV3、ResNet-18、YOLOv8n、BERT base（110M）、LSTM；訓練 minibatch 大小固定 16。併發配對 5 組 {訓練, 推論}：{YOLO, ResNet}、{ResNet, MobileNet}、{MobileNet, MobileNet}、{ResNet, BERT}、{MobileNet, LSTM}。訓練是「持續跑、以吞吐為指標」，沒有觸發時機或精度目標。
- 負載如何隨時間變化：主體為靜態到達率的參數掃描（共 273k+ 問題設定：訓練 215、推論約 240k、併發約 33k）。動態到達率實驗：Poisson（均值 60 RPS）、Alibaba GPU cluster trace、Azure LLM trace，縮放到 30–90 RPS（Azure 最高 115 RPS），每條 2 小時、每 5 分鐘變一次；固定功率 40 W、延遲 100 ms。
- 對照基線：RND50／RND150／RND250（隨機剖析後查實測 Pareto）、NN250（PowerTrain 的 NN 預測）、Optimal（441 模式×5 批次大小全剖析下的名義最佳）。另在 §3 對照 native interleaving 與 CUDA streams。
- 指標與主要結果：
  - 摘要："Their solutions satisfy the latency and power budget for > 97% of our runs, and on average are within 7% of the optimal throughput."
  - §3.2：native interleaving 的第三四分位常超過延遲預算、有時連中位數都超過；streams 中位數略低但變異仍大；managed interleaving 分布緊、都在期限內，但訓練吞吐有時較低（因為只能塞整數個訓練 minibatch，視窗內有閒置）。
  - 併發：ALS145 對 >95% 問題有解，{MobileNet, ResNet}、{MobileNet, MobileNet} 吞吐損失中位數 0%；{ResNet, MobileNet} 7.1%（RND150／RND250／NN250 為 14.3／14.3／18.2%）；{YOLO, ResNet} 最差 25%。GMD15 對 >93% 問題有解。
  - 動態到達率：GMD 剖析時間 < 總 trace 時間的 2%，剖析期間有請求被丟棄。
  - 剖析成本：一個模式訓練 2.4–102 秒、推論 120 ms–6.4 秒；ResNet 訓練剖析約 4400 個模式要 >16 小時。
- 實測或模擬：混合。441 個模式×5 批次大小為實機剖析；27 萬個問題設定的求解主要是在這些剖析資料上查表評估；交錯執行另做「較小規模」實跑以確認時間相加、功率取大的假設。§3.2 的 10 組設定為實跑（各 200 個訓練 minibatch、1–3 分鐘）。

## 4. 是否改模型／訓練（標記）
- 標記：【控制訓練執行（暫停／休眠／逐步排程）】【改推論端（解析度、批次、提早退出…）】
- 程度說明：
  - 模型不改、訓練超參數不改（註腳 1："its minibatch size is a user-defined hyper-parameter that affects training accuracy. We do not change it."）。
  - 但訓練的「執行」被排程器接管到 minibatch 粒度：每跑完 τ_tr 個 minibatch 就要讓出 GPU 給推論。這表示訓練迴圈必須由 Fulcrum 驅動（或至少在每個 minibatch 邊界呼叫排程器），訓練與推論看來在同一個排程器控制下輪流執行；原文未述需要改多少使用者程式碼、是否同一行程。
  - 推論端改批次大小（1–64）與湊批等待。
  - 硬體層改 Jetson 電源模式（我們的環境沒有對應旋鈕）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高（原樣）；其中「minibatch 級 managed interleaving 對比原生分時／streams」這一小部分＝低
- 需要而我們有的：GPU、PyTorch、公開模型與資料集（MobileNetV3、ResNet-18/50、YOLOv8n、BERT、LSTM；ImageNet val、GLD23k 可下載）；Alibaba／Azure 公開 trace。
- 需要而我們沒有的：Jetson AGX Orin；Jetson 的電源模式介面（nvpmodel 式的核數與 CPU／GPU／記憶體頻率控制）與板上功率感測器——論文一半以上的貢獻（GMD、ALS 搜電源模式）建立在這上面；程式碼未公開。
- 可行的替代方式與會損失什麼：在 A40 上只重做 §3 的三方比較：(N) 兩個行程用驅動預設分時、(S) 單行程多 stream、(M) minibatch 級應用層交錯，再加上我們有而他們沒有的 (MPS)。功率維度可用 `nvidia-smi -pl` 功率上限勉強代替，但那是單一旋鈕、不是 4 維電源模式，GMD／ALS 的搜尋問題基本消失。損失：功率預算與電源模式最佳化無法重現；A40 算力遠大於 Orin，延遲與吞吐數字不可比。
- 粗估工作量：只做交錯比較約 3–5 天（寫一個 minibatch 級互斥排程器＋到達率產生器＋量測）；若要連功率上限一起掃，再加數天。

## 6. 對我們有用的地方
- 清楚的三方對照與結論：驅動原生分時與 CUDA streams 都讓推論延遲抖動，只有 minibatch 邊界的應用層交錯給出穩定延遲，代價是訓練吞吐（整數個 minibatch 造成視窗內閒置）。這正好對應我們「時間切片 vs. MPS vs. 合作式讓出」的比較，可作為「合作式、minibatch 粒度」這一類的代表文獻與基線。
- 簡單可用的容量模型：λ_in = (β−1)/α + t_in；每個推論週期能塞的訓練 minibatch 數＝⌊可用閒置時間 / t_tr⌋。可直接套到我們「週期性推論＋訓練填空」的設定（我們的推論是每站 UE 數×週期）。
- 「用模型挑要量哪些點、但決策只信實測點」（ALS）是避免預測誤差導致違規的實用手法，可借到我們的離線剖析流程。
- 差異：他們的旋鈕是電源模式（我們沒有）、延遲預算是數百毫秒到秒級（我們的波束／通道推論是毫秒級週期）、只處理 1 訓練＋1 推論；沒有 MPS 可用是他們的前提，而我們有。

## 7. 疑點與待確認
- Fulcrum 排程器的實作形式（單一行程內輪流呼叫？兩個行程用鎖／訊號協調？）與程式碼量原文未述。
- 訓練 minibatch 很長時（例如 BERT、YOLO 在低功率模式下每個 minibatch 以秒計）推論最壞等待＝一個訓練 minibatch 時間；延遲預算因此設得很寬（500 ms–2 s）。在毫秒級 SLO 下這個方法是否還成立，原文未討論。
- 27 萬組結果多數是查表評估而非逐一實跑；作者說有「smaller set of runs」驗證交錯假設，但規模未述。
- 表 4 的資料集欄位在轉文字後錯亂（YOLO、BERT、LSTM 用的資料集我無法從文字確認），需看 PDF 原表。
- 正式發表處未知（arXiv 版自稱 article）。
