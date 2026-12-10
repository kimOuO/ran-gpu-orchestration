# xSlice（2025 arXiv／IEEE Transactions on Networking）

## 0. 基本資料
- 完整標題：Near-Real-Time Resource Slicing for QoS Optimization in 5G O-RAN using Deep Reinforcement Learning
- 作者／單位：Peihao Yan、Jie Lu、Huacheng Zeng（Michigan State University）；Y. Thomas Hou（Virginia Tech）
- 發表：arXiv 2509.14343（首版 2025-09；讀到的是 v2，2026-01-12，頁首註記 "PUBLISHED IN IEEE TRANSACTIONS ON NETWORKING"，卷期原文未載）；https://arxiv.org/abs/2509.14343
- 程式碼是否公開：是，https://github.com/xslice-5G/code （原文摘要）
- 核對程度：◐ 讀了摘要與導論前段全文，並以關鍵字抽段方式讀了相關工作中關於線上訓練的段落、兩階段訓練說明、測試床與實作段落的一部分、推論時間小節全文、結論全文。問題建模（regret 定義）、GCN 結構、多數實驗圖表未讀。讀取來源 https://arxiv.org/pdf/2509.14343 （PDF 轉文字，測試床硬體段落因版面錯位只讀到片段）
- 來源：指派清單外，依規格第 5 條補搜加寫（搜尋關鍵字：O-RAN xApp online learning retraining resource）。收錄理由：與清單第 10 項 REAL 同類（xApp 線上訓練），但在真實空口測試床上做，且量了 xApp 推論時間。

## 1. 提出的問題
蜂巢網路本質上是動態的，線上學習對資源管理有吸引力。O-RAN 的資源切片既有做法不是只在模擬中做線上學習，就是用真實資料集離線訓練；在真實 5G RAN 上設計並驗證線上學習式切片的工作很少。
- 引文（Sec. I）："existing approaches to resource slicing are either limited to simulation-based online learning (e.g., [6]–[9]) or offline training using realistic ORAN datasets (e.g., [10], [11]). Design and validation of online-learning-based resource slicing solutions remain limited for real-world 5G RANs"
- 引文（Sec. II）："However, to date, most existing learning-based xApps rely on offline training, and little progress has been made on online training for xApps in Near-RT RIC."

## 2. 方法
- 核心想法：xSlice 是 Near-RT RIC 上的 xApp，以線上深度強化學習調整 MAC 層各切片的 PRB 比例。把各流量 session 的吞吐、延遲、可靠度需求加權成「performance regret」，以 actor-critic（整合在 PPO 框架）最小化；用 GCN 把數量會變動的 session 嵌入成固定大小的切片表示。
- 決策變數：各網路切片的 PRB 配置比例（切片層級，非逐 UE）；轉成 BWP 參數下發。屬無線資源決策，非運算資源決策。
- 決策訊號：RAN 經 E2 回報的 KPM（各切片吞吐、延遲、BLER）。
- GPU 共用的底層手段：無。已讀部分未出現 GPU；xApp 以獨立模組跑在 O-Cloud 平台上（"It functions as an independent module on the O-Cloud platform"）。
- 演算法要點：
  - 兩階段訓練：Step 1 暖身（預訓練，使動作的均值與變異落在 0–1 的合理範圍）；Step 2 線上學習（"As the agent continuously interacts with the environment, it updates its policy in real-time"）。
  - 預訓練的理由與 Near-RT 時限有關："Since our approach is designed for NearRT RIC, which requires scheduling decisions within a time window of 10 milliseconds to 1 second, pre-training plays a crucial role in stabilizing the DRL model."
  - 隱藏層 32 個神經元收斂最快；原文指出加大網路 "will also increase computational load"、加深則 "may lead to slow convergence, resulting in increased response times in near-real-time slicing"。

## 3. 實驗環境
- 硬體：O-RAN 測試床——5G Core、O-CU、O-DU、Near-RT RIC 分佈在 4 台伺服器（型號未讀到）；O-RU 為 USRP N310（4x4 MIMO，外接 GPSDO）；10 支商用智慧型手機；Netgear GS308v3 交換器。GPU：未見。
- 軟體：OpenAirInterface 系（核網為擴充的 OAI CN；RIC 相關引用 FlexRIC）；xApp 的 DRL 環境以 Python 實作。
- 推論工作負載：xSlice 策略推論，每個控制週期一次；量測其推論時間對照 Near-RT 的 10 ms–1 s 要求。
- 訓練工作負載：同一 xApp 的線上 PPO 更新（批次等參數見原文 Table IV；更新耗時與所用運算資源未讀到）。
- RAN 負載：核網對 10 支手機產生下行流量——輕載 20–80 Mbps、中載 80–160 Mbps、重載 160–220 Mbps 每支；另有單機 100 Mbps、延遲需求 30 ms、BLER 需求 0.2 的案例。
- 負載如何隨時間變化：合成流量分三級；含使用者移動（細節未讀）。
- 對照基線：Single Slice、NVS、Zipper、IQRA、GNN+TD3。
- 指標與主要結果（照原文）：performance regret 比最先進方案（Zipper）低 67%；切片決策的推論在幾乎所有情況下於 4 ms 內完成（"the resource slicing decision is completed within 4 ms in nearly all cases"），比 Zipper、IQRA、GNN+TD3 略短、比模型式的 Single Slice 與 NVS 長。吞吐（Fig. 22 旁的表）各法 105.4–108.1 Mbps，xSlice 108.1。
- 實測或模擬：實測（真實空口，OTA）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（就資源共用而言無任何機制）
- 程度說明：訓練與推論同在一個 xApp 內；為了守住 Near-RT 時限，作者的對策是把模型做小（32 個隱藏神經元、切片層級動作、GCN 一次前向），屬模型設計選擇而非資源排程。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（原樣，需 USRP 與手機）；純軟體替代為中
- 需要而我們有的：CPU 與記憶體足以跑 OAI 軟體堆疊（RF 模擬器模式）與 xApp；程式碼公開。
- 需要而我們沒有的：USRP N310、商用手機、已架好的 OAI／RIC 堆疊。
- 可行的替代方式與會損失什麼：用 OAI rfsimulator 或直接以其開源碼的 DRL 環境離線重放 KPM，重現「線上 PPO 更新＋每週期推論」的運算特徵，再把訓練與推論搬到共用 GPU 上量干擾。損失：真實通道與 OTA 結果、regret 數字不可比。
- 粗估工作量：離線重放版約 1 週；含 OAI 軟體堆疊約 3 週以上。

## 6. 對我們有用的地方
- 提供一個實測的 xApp 推論時間數字（約 4 ms 內）與其對照的時限（10 ms–1 s），可作為「RAN 用 AI 模型推論是有期限負載」的實機佐證，也顯示這類模型很小、推論很快——與我們的波束／通道估測模型量級可比。
- 與 REAL 一起構成「xApp 線上訓練已有人在真實／半真實堆疊上做，但都沒有處理訓練與推論的運算資源共用」的兩個例證；本篇的相關工作段明說線上訓練的 xApp 很少。
- 「加大模型會增加計算負擔並拖慢 near-RT 回應」是作者自己點出的張力，可引用。
- 差異：無 GPU、無共用機制；線上訓練成本未量化。

## 7. 疑點與待確認
- (a) 共存的負載＝xApp 內的線上訓練與策略推論（同一行程），與 RIC／CU／DU／核網分散在 4 台伺服器。訓練沒有被排程、准入或延後。
- (b) xApp 推論有對照 Near-RT 時限做量測（4 ms vs 10 ms–1 s），算是把推論當有期限負載來驗證，但沒有違反率定義，也沒有在訓練更新同時進行時量推論時間（至少已讀部分未見）。
- (c) 運算資源模型：無。是否用 GPU：已讀部分未提；伺服器規格段落因 PDF 版面錯位未能讀到，需回原文 Sec. VI-A 確認。決策方法＝PPO＋GCN。
- (d) 評估＝真實測試床實測，合成流量三級。
- (e) 已讀部分未見把「線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題的句子。相關句子只有對模型大小與回應時間的權衡（見第 2 節引文）。結論沒有未來工作段。因未讀完全文，不能排除漏看。
- 線上訓練階段的 regret 表現（探索期對真實使用者的影響）與所需時間，未讀到。
