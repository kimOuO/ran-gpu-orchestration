# Shoggoth（2023 arXiv；補搜加寫）

> 清單外補搜。收錄理由：微調訓練與即時推論在**同一台邊緣裝置的同一顆 GPU**上執行，原文量到了訓練對推論影格率的影響。

## 0. 基本資料
- 完整標題：Shoggoth: Towards Efficient Edge-Cloud Collaborative Real-Time Video Inference via Adaptive Online Learning
- 作者／單位：Liang Wang、Kai Lu、Jiguang Wan、Guokuan Li（華中科技大學）；Nan Zhang、Xiaoyang Qu、Jianzong Wang、Jing Xiao（平安科技）
- 發表：arXiv 2306.15333（v1，2023-06-27）；https://arxiv.org/abs/2306.15333 。正式會議：搜尋時見到「DAC 2023」的說法，但 PDF 內未標示、未能核對，檔名以 arXiv 年月為準
- 程式碼是否公開：未見
- 核對程度：✓ 讀過全文（6 頁；表 I–III 的逐格數值因 PDF 轉文字未抄錄）。讀取來源：https://arxiv.org/pdf/2306.15333

## 1. 提出的問題
邊緣裝置上的輕量模型只在有限場景表現好，場景一變（白天變夜晚、晴變雨、車流密度變化）精度就掉。用知識蒸餾持續調整學生模型是可行的，但整套蒸餾（老師標註＋學生訓練）裝置算不動。Ekya 與 AMS 把標註與訓練都放在遠端伺服器，再把更新後的模型串流回裝置，下行頻寬耗用大，而且伺服器的 GPU 時間被訓練占掉，一張 GPU 能支援的裝置數變少。

引文：
- 相關工作一節（談 Ekya 與 AMS）：「They perform both labeling and training processes on the remote server, and streaming model updates to edge devices aggravates the bandwidth consumption. In addition, allocating additional GPU time to training reduces the number of scalable edge devices supported by a single GPU.」
- §I：「The first is the retraining efficiency on the device with limited computing resources.」

## 2. 方法
- 核心想法：把蒸餾拆開——老師模型的標註放雲端，學生模型的微調留在邊緣裝置本機（與推論同一台）。為了讓裝置訓得動，只訓後段層、前段層凍結，並用「存中間層 activation 的 replay memory」避免遺忘；另由雲端依場景變化速度、估計精度與裝置資源使用率，動態調整裝置上傳影格的取樣率（間接決定多久訓一次）。
- 決策變數：每台裝置的影格取樣率 r（0.1–2 fps）；取樣率決定多久湊滿一個訓練批次、也就是訓練頻率。訓練本身的超參數固定。
- 決策訊號：φ（老師模型在相鄰取樣影格上的標籤變化率，沿用 AMS）；α（估計推論精度：信心分數超過門檻 0.5 的預測比例）；λ（裝置每秒的 GPU 或 CPU 使用率，由裝置回報）。控制器把 φ、α 往目標值拉。
- GPU 共用的底層手段：無特別機制。訓練與推論在 Jetson TX2 的同一顆 GPU 上直接並行，原文沒有提到 MPS、分時設定或優先權。
- 演算法要點
  1. 裝置持續推論，並按取樣率緩衝影格，以 H.264 壓縮後上傳（壓縮花 1–3 秒）。
  2. 雲端老師模型線上標註，回傳帶標籤的樣本。
  3. 裝置做 adaptive training：replay layer 之前的層在第一個批次後學習率設 0（凍結），BN 的統計量仍隨輸入更新，並把 BN 換成 Batch Renormalization；replay memory 存的是 replay layer 的 activation 而非原圖；前向時在 replay layer 把新影像的特徵與 replay activation 串接，反向只到 replay layer 為止。
  4. Replay memory 管理（Algorithm 1）：每次訓練後，從該批隨機取 h 張替換 memory 中隨機 h 張；未滿時全收。
  5. 取樣率控制器在雲端週期性更新各裝置的 r。

## 3. 實驗環境
- 硬體：邊緣裝置 NVIDIA Jetson TX2；雲端伺服器一張 NVIDIA V100。
- 軟體：原文未述框架與版本。
- 推論工作負載：物件偵測，YOLOv4＋ResNet18 backbone；影片以 30 fps 回放；輸入縮到 512×512。
- 訓練工作負載：同一個學生模型的微調。每個訓練批次 300 張新影像＋1500 張 replay 影像，mini-batch 64，replay 放在倒數第二層（pool），每次訓練 8 個 epoch。老師：Mask R-CNN＋ResNeXt-101。
- 資料集：UA-DETRAC（100 段、超過 14 萬影格，挑數段串成長影片）、KITTI（只取 Car）、Waymo Open；後兩者把同一攝影機影像依時間串接。
- 負載如何隨時間變化：影片內容漂移（晴／陰／雨、日／夜）；影格率固定 30 fps。
- 對照基線：Edge-Only（不調整）、Cloud-Only（全部上傳由大模型推論）、Prompt（固定 2 fps 取樣的 Shoggoth）、AMS（蒸餾全在雲端）。
- 指標與主要結果（照原文）：
  - mAP@0.5 比 Edge-Only 高 15%–20%；比 Cloud-Only 低不到 5%，但 Cloud-Only 需約 24× 上行、350× 下行頻寬。
  - 訓練對推論的影響：相對 Edge-Only 平均損失 2.7 fps；訓練進行時推論影格率「from 30 to 15」。
- 實測或模擬：實測。

## 4. 是否改模型／訓練（標記）
- 標記：【選訓練組態】【改訓練框架或 runtime】【改模型結構或換模型】
- 程度說明：
  - 訓練程式改動大：凍結前段層、在中間層插入 replay 串接、自管 replay memory（存 activation）、BN 換 BRN。這是重寫訓練迴圈與動到模型定義的程度，不是調參。
  - 排程面介入小：只透過影格取樣率間接控制訓練頻率；訓練一旦開始就跑完 8 個 epoch，不暫停、不讓路給推論（所以推論掉到 15 fps）。
  - 推論端不改。
  - 改動量：原文未給行數。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：GPU（可用 A40 充當裝置端與雲端兩個角色）；可改訓練程式；UA-DETRAC、KITTI、Waymo 可下載（後兩者需註冊）。
- 需要而我們沒有的：Jetson TX2（原文的資源受限裝置，推論 30→15 fps 的現象是在它上面量的）；程式碼未見公開；YOLOv4-ResNet18 的預訓練權重需自己準備。
- 可行的替代方式與會損失什麼：在 A40 上用 MPS 執行緒百分比把一對推論／訓練行程壓到很小的份額來模擬受限裝置。損失：TX2 是整合式 SoC（CPU／GPU 共用記憶體、無 MPS），干擾型態與 A40 不同，影格率下降幅度不可直接比較。只取「凍結前段＋activation replay」的訓練省算力手法套到我們的 CNN／Transformer 則沒有硬體缺口。
- 粗估工作量：手法移植到自家模型約 1 週；完整重現（含偵測模型與三個資料集）2–3 週。

## 6. 對我們有用的地方
- 可引的實測：沒有任何隔離時，同卡訓練讓即時推論影格率從 30 掉到 15；作者靠「訓得快、訓得少」把平均損失壓到 2.7 fps，而不是靠排程。
- 省訓練算力的具體手法（凍結前段層、只回傳到中間層、replay 存 activation）在「可改訓練程式」的前提下可借，能直接縮短每次重訓占卡的時間。
- 把裝置的 GPU／CPU 使用率 λ 當作調整訓練頻率的輸入之一，是「依資源狀態調訓練節奏」的簡單例子。
- 差異：單裝置單模型；推論沒有逐請求期限，只看影格率。

## 7. 疑點與待確認
- 正式發表會議與年月未核對。
- 取樣率更新公式中 λ 的實際作用在轉出的文字中看不到（公式缺漏），需回 PDF 確認 λ 是否真的進入控制律。
- 訓練一次的實際秒數在表 II，未抄錄。
- 30→15 fps 是瞬時值，持續多久原文只說「the adaptive training process is fast」。
