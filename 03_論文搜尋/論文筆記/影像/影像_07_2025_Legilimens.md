# Legilimens（2025 arXiv）

## 0. 基本資料
- 完整標題：Legilimens: Performant Video Analytics on the System-on-Chip Edge
- 作者／單位：Murali Ramanujam、Yinwei Dai、Kyle Jamieson、Ravi Netravali／Princeton University
- 發表：arXiv 2504.21136（2025-04）；正式會議版本原文未載；https://arxiv.org/abs/2504.21136
- 程式碼是否公開：未見（原文無連結；只說核心 3.1k 行 Python）
- 核對程度：✓ 讀過全文（正文 §1–§7＋附錄 A；參考文獻未逐條看）；讀取來源：https://arxiv.org/pdf/2504.21136v1 （arXiv HTML 版不存在，以 PDF 轉文字閱讀，圖內數字讀不到）

## 1. 提出的問題
既有的持續學習影像分析系統（Ekya 週期性重訓、RECL 維護模型動物園）都假設邊緣「伺服器」有多餘算力，而且有 MPS／MIG 可以讓重訓與推論並行。但無人機、行車紀錄器這類行動邊緣裝置用的是 SoC：算力弱（比獨立 GPU 少 10 倍以上）、但 CPU／GPU 共用的統一記憶體相對充裕，而且沒有 MPS／MIG，所有 GPU 工作只能序列化執行——重訓時推論必須停。作者量到把 Ekya／RECL 搬到 Jetson Nano 後，71–84% 的 GPU 時間花在處理漂移（重訓或維護模型動物園），推論被餓死，精度掉 54–60%。因此問：能否改靠「記憶體」而不是「算力」來對付漂移。

引文：
- §1："The effect is 71-84% of time being spent on taming drift rather than live inference."
- §2.1："These components are absent on SoCs due to area and power constraints, preventing concurrent kernel execution and isolated execution streams. As a result, all GPU workloads must serialize through a single queue."

## 2. 方法
- 核心想法：觀察到雖然畫面外觀一直漂移，模型的嵌入空間卻相當穩定（相鄰場景嵌入的 cosine 相似度中位數 0.65、75 百分位 0.78）。所以在記憶體中放兩份同架構模型：**base model**（累積跨場景共同結構）與 **specialized model**（針對目前場景，用來推論）。每次重訓都從 base 出發做 few-shot 微調（元學習／Reptile 思路），所需樣本與 epoch 少很多；重訓完再用便宜的權重內插更新 base。
- 決策變數：(1) 哪些樣本拿來重訓（取樣）；(2) 重訓每個 epoch 結束後要「繼續訓練」還是「停止並切回推論」（提早停止）；(3) base model 更新時的內插權重 ε。**何時觸發重訓不是決策變數**：固定每 30 秒暫停推論重訓一次（註腳 1 說漂移偵測觸發是正交的政策）。
- 決策訊號：推論時順便得到的中間層嵌入（免額外前向）；base model 輸出的熵（分類）或信心度（偵測）；每 epoch 的邊際精度增益 ΔA_t；CPU 上的漂移監測器算出的特徵層級漂移 D_t；前後場景嵌入的 cosine 相似度。
- GPU 共用的底層手段：**純分時、應用層序列化**。SoC 無 MPS／MIG；作者以「shared flags across CPU threads」協調 GPU 存取，推論與重訓互斥，切換點在 epoch 邊界。取樣、漂移監測、base 更新都放在 CPU。
- 演算法要點：
  - 取樣（§4.1）兩階段：
    1. 去冗餘：用 specialized model 推論時產生的嵌入（快取在共享記憶體），以線上版 spatially correlated Poisson sampling（SCPS）——與近期已選點距離越近，入選機率越低；門檻依成對距離分布動態調整。全程在 CPU。可重用 specialized 的嵌入而不必用 base 重算，是因為兩者前段層的 CCA 相似度很高（圖 11），否則要多 1.3× 重訓開銷。
    2. 排優先：用 base model 對去冗餘後的小池子算熵，取前 5% 交給 golden model（ResNeXt101／YOLOv4）標註。這一步會在重訓前短暫搶占 GPU。
    - 結果：訓練集比均勻隨機取樣小 8–14×，精度相當。
  - 提早停止（§4.2）：每個 epoch 後算 S_t = w1·ΔA_t/ΔA_max − w2·D_t/D_max；S_t ≤ τ（τ=0.1）就停止，以目前 checkpoint 恢復推論。重訓時間最多縮 3×。
  - base 更新（§4.3，附錄 Alg. 1）：φ ← (1−ε)·φ + ε·ζ（ζ＝新 specialized 權重）。場景相似度 s ≥ 0.9（持續性場景）用 ε=0.3；否則（瞬時事件）用 ε=0.05。在 CPU 上做一次向量內插，不做反向傳播。比 MAML 式更新省 3–5× 算力（消融實驗稱 CPU 需求差 6×），精度差在 0.5% 內。

## 3. 實驗環境
- 硬體：
  - Jetson Nano（無人機 SoC；128-core Maxwell GPU、4 核 Cortex-A57、4 GB LPDDR4＋4 GB swap）——預設平台。
  - Qualcomm Snapdragon 450（行車紀錄器 SoC；Adreno 506 GPU、8 核 A53、4 GB RAM），比 Nano 弱最多 8×。
  - 動機實驗另用 V100（完整算力，以及人為封頂到 Nano 算力）。
- 軟體：Jetson 上 PyTorch 1.8.1、JetPack 4.6（CUDA 10.2、cuDNN 8.2.1）；Snapdragon 上 ExecuTorch。無 Kubernetes，裝置上單機執行。
- 推論工作負載：分類（Nano：ResNet18、MobileNetV2；行車紀錄器：ResNet8、MobileNetV2-lite）與偵測（Nano：YOLOv4-tiny、SSD-MobileNetV2；行車紀錄器：YOLOv2-tiny、SSD-MobileNetV2-lite）。影格 15 FPS；模型選擇準則＝該裝置上能即時（15+ FPS）的最大變體。沒有以毫秒表示的延遲 SLO。
- 訓練工作負載：同上模型的場景特化微調，每 30 秒一次；標註來自 golden model。base 收斂後每場景重訓 < 5 秒（Nano）。
- 負載如何隨時間變化：50 小時以上的 YouTube 公開無人機／行車紀錄器影片（市區、郊區、越野、自然景觀）；漂移來自影片內容本身。§5.3 另以 30 秒片段拼接合成影片（S1→S2→S1→S3→S3→S3）測瞬時／永久漂移，共 50 支。
- 對照基線：Ekya（序列化執行，並給「最佳時間切分的 oracle」與重播漏掉影格的優待）、RECL（給裝置外記憶體放模型庫、oracle 閘控網路）、Oracle 上界。
- 指標與主要結果：
  - 分類精度中位數 64.2–74.2%，偵測 35.8–40.2 mAP；距 oracle 7–16%、11–14 mAP。
  - 比 Ekya 高 42.7–45.1%、比 RECL 高 18.1–26.8%（中位數）；重訓成本低 2.8–10×。
  - 算力從無人機降到行車紀錄器，既有系統再掉最多 13.8%，Legilimens 掉 4%。
  - 消融（ResNet18、Nano，中位數精度）：完整 69.3%；去掉取樣 39.7%；去掉推論感知重訓 47.6%；去掉高效 base 更新 61.5%。
  - base 收斂時間中位數 260 秒；跨相似環境重用 190 秒（快 26.9%）；跨不相似環境 355 秒。
- 實測或模擬：實測（實體 Jetson Nano 與 Snapdragon 450 裝置；影片為離線重播）。

## 4. 是否改模型／訓練（標記）
- 標記：【控制訓練執行（暫停／休眠／逐步排程）】【改訓練框架或 runtime】【選訓練組態】
- 程度說明：
  - 模型**結構不變**，但訓練「方式」大改：從「持續微調同一個模型」改成元學習式「base＋specialized 雙模型」，每次重訓的初始權重、樣本挑選、停止條件、以及訓練後的 base 內插更新都由系統接管。這是訓練迴圈層級的改動，使用者原本的重訓腳本不能原封不動使用。
  - 推論端需掛勾輸出中間層嵌入並快取（對推論程式有小改動）。
  - 實作量：核心 3.1k 行 Python（§5.1 "Legilimens's core components are written in 3.1k lines of Python code"）。
  - 記憶體代價：常駐兩份模型（特意以記憶體換算力）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中（原樣重現＝不可行，因無 SoC；在 A40 上以「強制序列化」模擬＝中）
- 需要而我們有的：GPU 與 PyTorch；公開模型（ResNet18、MobileNetV2、YOLOv4-tiny、ResNeXt101、YOLOv4）；可自由改訓練迴圈。
- 需要而我們沒有的：Jetson Nano、Snapdragon 450（Adreno 506）等 SoC 裝置；作者的 50 小時影片資料集（來源是 YouTube，但清單未公開）；程式碼未公開。
- 可行的替代方式與會損失什麼：在 A40 上不開 MPS、以應用層互斥讓推論與重訓序列化，並用 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 或刻意放大模型來模擬算力受限；影片改用公開行車／無人機資料集。損失：論文的核心前提（SoC 算力弱、統一記憶體充裕、無 MPS）在 A40 上不成立，「以記憶體換算力」的動機只能人為製造；與 Ekya／RECL 的差距數字無法對應。機制本身（base＋specialized、Reptile 內插、epoch 級提早停止）可完整移植到我們自己的模型。
- 粗估工作量：約 1–2 週：實作雙模型＋Reptile 更新＋提早停止（幾百行）、嵌入取樣（需掛 hook）、準備有漂移的資料流。若套在我們的波束預測 CNN／通道估測 Transformer，則另需定義「場景」與標註來源。

## 6. 對我們有用的地方
- 「重訓與推論只能互斥時，該在哪個邊界切回推論」：以 epoch 為單位、用「邊際精度增益 vs. 訓練期間新漂移」的分數決定提早停止——與我們的合作式搶占（checkpoint 為容器約定）同類，可直接借用停止判準。
- 「從 base 出發重訓」把每次重訓縮到 5 秒內，是縮短 GPU 佔用時間的另一條路（不靠排程、靠改訓練方式）。在不考慮「不改訓練程式」限制的前提下，這是可評估的方向。
- 可引的數字：既有系統在無 MPS 的 SoC 上 71–84% 時間花在漂移處理；提早停止讓重訓時間最多縮 3×；資料挑選讓訓練集縮 8–14×。
- 差異：他們沒有延遲 SLO，以「精度」為唯一指標（推論被暫停＝漏影格＝精度掉）；單一資料流、單一模型，沒有多工作排程；我們的 A40 有 MPS，可以並行，前提不同。

## 7. 疑點與待確認
- w1、w2、ΔA_max、D_max 的取值與 D_t 的具體算法原文未述。
- 每 epoch 的 ΔA_t 用什麼資料評估（驗證集從哪來、是否佔 GPU）未述。
- 「推論暫停期間的影格」如何計入精度（漏掉算錯？還是事後補跑？）對 Legilimens 自己未明述；對 Ekya 基線是「replaying missed frames without skipping」。
- golden model（ResNeXt101／YOLOv4）在 Jetson Nano 上標註的時間成本是否計入，未明述（只說取前 5% 標註、可短暫搶占 GPU）。
- 影片資料集未公開清單，無法取得同一份資料。
- 圖表內數值（如圖 2、3、16）以 PDF 轉文字讀不到，本筆記只引用正文文字中出現的數字。
