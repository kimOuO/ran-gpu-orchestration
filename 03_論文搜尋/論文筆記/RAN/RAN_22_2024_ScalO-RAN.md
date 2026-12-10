# ScalO-RAN（2024 INFOCOM）

> 更正註記（11-26）：本篇的 LSTM（49,987 參數，雙向）只量推論時間、在 CPU 上、完全沒有訓練；只能用來支持「O-RAN 應用裡的預測 LSTM 大約是這個大小」，不能支持再訓練的任何設定。依據 `核對_1124_A_基地台類.md` [46]。本註記以下的筆記內文沒有改。

## 0. 基本資料
- 完整標題：ScalO-RAN: Energy-aware Network Intelligence Scaling in Open RAN
- 作者／單位：Stefano Maxenti、Salvatore D'Oro、Leonardo Bonati、Michele Polese、Tommaso Melodia（Northeastern University, Institute for the Wireless Internet of Things）；Antonio Capone（Politecnico di Milano；單位依首頁標記推定，未完整讀到）
- 發表：IEEE INFOCOM 2024（Vancouver，2024-05）；arXiv 2312.05096；https://arxiv.org/abs/2312.05096
- 程式碼是否公開：未見（未在已讀部分看到連結）
- 核對程度：◐ 讀了摘要全文，並以關鍵字抽句方式讀了導論、貢獻、系統模型（請求與延遲定義）、第 IV 節推論時間剖析、最佳化問題的性質說明、數值與實驗結果中含數字的句子、結論全文。未逐段讀完整篇；最佳化式子的完整形式與所有圖表未讀。讀取來源 https://arxiv.org/pdf/2312.05096 （PDF 轉文字）
- 來源：指派清單外，依規格第 5 條補搜加寫（搜尋關鍵字：O-RAN AI/ML workflow model training host inference host resource allocation xApp rApp placement）。收錄理由：它把 xApp／rApp／dApp 的模型推論明確當成有期限的負載並在共用伺服器上做准入與放置，正對應主持人要求的檢查點 (b)。

## 1. 提出的問題
O-RAN 的 RIC 與基地台用 Kubernetes／OpenShift 部署後可以共用基礎設施省成本，但也更難滿足控制延遲要求，尤其在資源使用尖峰時。Near-RT RIC 的 xApp 必須在 1 秒內做出控制決策，作者實測顯示現成的容器平台無法保證這個時限：在他們的 OpenShift 叢集上，xApp 數超過 50 個後就守不住控制延遲。
- 引文（Abstract）："the Near-real-time RIC is in charge of executing applications (xApps) that must take control decisions within one second, and we show that container platforms available today fail in guaranteeing such timing constraints."
- 引文（Sec. I）："Indeed, poorly-managed O-Cloud environments for rApps, xApps, and dApps can easily lead to control deadline violations"

## 2. 方法
- 核心想法：ScalO-RAN 是一個以最佳化為基礎、實作成 rApp 的控制框架，決定要接受哪些租戶請求、各 AI 型 O-RAN 應用（xApp／rApp／dApp）的實例放在哪台伺服器、開幾台伺服器，使每種應用的期望推論時間不超過租戶指定的上限，同時兼顧收益與能耗。
- 決策變數：請求准入（接受與否）、每個請求各應用實例在各伺服器上的數量 y_{r,a,s}、伺服器啟用與否。
- 決策訊號：離線量測建立的推論時間模型——推論時間＝排隊時間＋執行時間，是同一伺服器上共存實例數的遞增「肘形」函數，以分段線性迴歸擬合（平均擬合與保守上界擬合兩種）。
- GPU 共用的底層手段：無。已讀部分全文未出現 GPU；資源是伺服器 CPU／RAM，剖析時 "20 xApps already consume 100% of the CPU"。
- 演算法要點：
  - 租戶請求形式：例如 4 個 RAN slicing xApp、最大可容忍推論時間 100 ms，加 1 個換手管理 rApp、推論時間 10 s；也可不要求（L=+∞）。O-RAN 規格未對 rApp 規定上限，故設 +∞。
  - 單伺服器子問題對應到 quadratically constrained knapsack（容量＝推論時間、物品＝請求），目標為收益減成本最大化。
  - 另有提早停止的求解變體以縮短求解時間（S=40 時 2.16× 增益）。
  - 剖析發現：CPU 使用率在 20 個 xApp 時就飽和，無法用來預測推論時間；RAM 也不行；所以直接對「實例數→排隊＋執行時間」建模。

## 3. 實驗環境
- 硬體：Red Hat OpenShift 叢集，8 台 Dell PowerEdge（3 控制節點＋5 工作節點，其中 2 台保留給 ScalO-RAN 負載）。GPU：已讀部分未見。
- 軟體：OpenShift、OSC near-RT RIC、Open5GS、srsRAN 與 OpenAirInterface 基地台；xApp 經 NeutRAN 的 CI/CD 管線部署。
- 推論工作負載：AI 型 xApp，模型類別為 CNN、LSTM、DRL（均勻混合）；推論時間上限依應用而定（例：350 ms、1000 ms 兩個租戶需求；數值實驗中 RT／Near-RT／Non-RT 請求比例 10%／60%／30%）。
- 訓練工作負載：無。原文明說只看推論："we only focus on evaluating their inference time, which is the same whether the AI has been trained or not"（Sec. IV）。
- 負載如何隨時間變化：請求到達的動態方式未讀到細節；實驗以實例數 I=300、1500 等規模呈現。
- 對照基線：OpenShift 內建擴縮機制、load balancing、no scaling。
- 指標與主要結果（照已讀句子）：
  - OpenShift 在 xApp 數超過 50 時無法滿足控制延遲。
  - ScalO-RAN 在 I=300 時接受約 98% 請求、I=1500 時 52%；load balancing 與 no scaling 一律全收（但不保延遲）。ScalO-RAN 平均啟用 90% 伺服器。
  - 最佳解滿足 90% 以上請求、S=40 時啟用 65% 伺服器。
  - 實機：兩個租戶分別要求 350 ms 與 1000 ms，ScalO-RAN 把 xApp 分配到兩個工作節點使兩者平均都達標。
  - 能耗節省的具體百分比未讀到。
- 實測或模擬：兩者皆有（數值求解＋OpenShift 原型實測）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：只決定准入、放置與擴縮；應用當黑盒，用離線剖析的推論時間模型。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：Kubernetes；32 核單機可重做「同一節點上共存 xApp 數→推論時間」的剖析；CNN／LSTM／DRL 類小模型可自備（也可用我們的波束預測 CNN、QoE 預測）；最佳化可用開源求解器。
- 需要而我們沒有的：多工作節點叢集（放置問題在單機上退化）、OSC RIC 與 E2 連接的基地台、NeutRAN 管線；程式碼未見公開。
- 可行的替代方式與會損失什麼：只重現剖析與單節點准入（一個節點能在期限內容納幾個推論實例），並把它從 CPU 搬到 GPU＋MPS：量「共存實例數（或加入一個訓練作業）→推論時間」的肘形曲線。損失：多伺服器放置與能耗結果；xApp 不經 RIC 訊息匯流排，排隊行為與原文不同。
- 粗估工作量：單節點剖析＋准入規則約 1 週；完整最佳化器再加 1 週。

## 6. 對我們有用的地方
- 關鍵論點可直接引用：O-RAN 應用的擴縮主要受時間（推論期限）約束而不是資源量約束——"scaling O-RAN applications is primarily a time-constrained problem rather than a resource-constrained one"（Abstract）。這與我們「共用 GPU 時要守的是推論延遲地板，不是利用率」的立場一致。
- 提供 xApp／rApp／dApp 推論期限的具體設定範例（100 ms、350 ms、1 s、10 s、無上限），可作為我們設定推論 SLO 的文獻依據。
- 「利用率（CPU%）預測不了推論時間，要直接對共存數建模」的發現，可與我們在 GPU 上「利用率不等於可用餘裕」的量測相呼應。
- 准入控制的角色：寧可拒絕請求也不破壞已接受者的期限（52% 接受率 vs 全收但超時），可類比為訓練作業的准入。
- 差異：CPU 上、只有推論、無訓練作業；共用的是節點而非 GPU。

## 7. 疑點與待確認
- (a) 共存的負載＝多租戶的 xApp／rApp／dApp 推論實例（加上同叢集的 RIC、核網、基地台）。訓練／重訓不在模型內；被准入或拒絕的是推論應用的部署請求。
- (b) 是：RAN 用 AI 模型（xApp／rApp／dApp）的推論被明確當成有期限的負載，期限以「期望推論時間（排隊＋執行）≤ L」表示——是期望值約束，不是逐次或尾延遲約束。
- (c) 資源模型＝伺服器（CPU／RAM）上的實例數；無 GPU／MIG。決策方法＝數學最佳化（背包類）＋分段線性延遲模型。
- (d) 數值評估＋OpenShift 原型實測；工作負載為合成的 xApp 群，非營運 trace。
- (e) 已讀部分未見把「線上訓練與推論在共用邊緣 GPU 上共存」寫成未解問題或未來工作的句子（全文不涉及訓練與 GPU）。因未逐段讀完，不能排除漏看。
- 「期望推論時間」達標不代表尾端達標；原文另有保守擬合版本，但其違反率數據未讀到。
- arXiv 搜尋結果中曾出現另一編號 2305.07117 指向同名論文，以 2312.05096 的 PDF 首頁（載明 INFOCOM 2024 accepted version）為準。
