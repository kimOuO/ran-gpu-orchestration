# MIGRator（2024 arXiv）

## 0. 基本資料
- 完整標題：Improving GPU Multi-Tenancy Through Dynamic Multi-Instance GPU Reconfiguration
- 作者／單位：Tianyu Wang、Sheng Li、Bingyao Li、Yue Dai、Youtao Zhang、Xulong Tang（University of Pittsburgh）；Ao Li（University of Arizona）；Geng Yuan（University of Georgia）；Yufei Ding（University of California, San Diego）
- 發表：arXiv 2407.13126v1 [cs.DC]，2024-07-18；https://arxiv.org/abs/2407.13126 。正式會議／期刊：原文未述。
- 程式碼是否公開：未見（原文無連結；2026-11-19 做一次網路搜尋未找到程式碼庫）。
- 核對程度：✓ 讀過全文（§1–§7；參考文獻清單略過）。讀取來源：https://arxiv.org/pdf/2407.13126 的 PDF 轉文字。注意：ILP 公式與 Table 2 在轉文字後排版破碎，公式細節以內文敘述為準；Figure 2、Figure 4 的表格數字版面錯位，本筆記只引內文明寫的數字。

## 1. 提出的問題
持續學習（continuous learning, CL）的模型要定期重訓以跟上資料漂移，同時持續服務推論；重訓與推論放同一張 GPU 可省掉模型搬移並提高利用率，雲端上還會有多個 CL 工作共用一張卡。作者認為既有 GPU 共用方法對這種負載沒有最佳化：MPS 系（Gpulet、INFless、Astraea）不隔離記憶體、也不看「重訓帶來多少精度提升」；Ekya 看重訓效益但不看推論到達的動態，而且只在重訓開始與結束時調整；PARIS 用 MIG 但靜態切分。作者用量測說明兩件事：推論與重訓之間的最佳分法每個重訓視窗不同，而最利於 SLO 的分法每秒都在變。
- 引文（Abstract）："Specifically, they do not coherently consider the accuracy of the retraining model and the inference service level objective (SLO) attainment. Moreover, they cannot accommodate the overtime dynamics (e.g., inference arrival intensity) in CL execution."
- 引文（§3）："Therefore, static MIG partitioning will not work for multi-tenant CL inferences."
- 引文（§3，量測）："compared to the allocation ‘3-4’, the GPC allocation ‘6-1’, which allocates more resources to inference tasks, achieves 18% higher SLO attainment on average across four retraining windows but delivers an 8% lower inference accuracy."

## 2. 方法
- 核心想法：在每個重訓視窗（200 秒）開頭解一次整數線性規劃（ILP），一次排出視窗內「每一秒」的 MIG 配置與各 instance 給誰。目標函數是 Goodput——既在 SLO 內回覆、又預測正確的推論請求數——所以重訓早點做完（之後的請求用新模型、精度高）與推論多拿資源（SLO 達標高）被放在同一個量尺上比較。重配置本身的開銷寫進模型，並用「預先初始化」把開銷藏到切換之前。
- 決策變數：每秒選 12 種 MIG 配置中的哪一種（F）；每個 instance 分給哪個模型的推論或重訓（X）；隱含決定每個重訓工作何時開始、拿幾個 GPC。不改訓練超參數、不決定是否重訓（每個視窗一定重訓且必須在視窗內完成）。
- 決策訊號：
  - 推論到達預測：用 Informer（Transformer 長序列預測模型）依歷史到達資料預測整個視窗每秒的請求數（Recv）。
  - 離線剖析：每個模型在每種大小的 instance 上的推論延遲 → 每秒可處理請求數（capability）。
  - 重訓時間估計：以「同資料量、同資源下訓練延遲約為推論延遲的三倍」近似，再乘重訓資料量。
  - 重訓後精度估計：沿用 Ekya 的做法，取一小部分重訓資料訓練幾個 epoch 得到精度曲線，外推收斂精度。
  - 重配置開銷 Ψ：上一個視窗量到的平均重配置時間。
  - 沒有執行期延遲回饋；視窗內照計畫走。
- GPU 共用的底層手段：**NVIDIA MIG**。A100 上 7 個 GPC（Graphic Processing Cluster）組合成 instance，共 12 種合法配置（原文 Figure 1）；instance 不在工作之間共享（"MIGRator is built upon MIG and does not share MIG instances among tasks"，§4.1.1）。原文以「k-GPC instance」稱呼，**沒有寫出 MIG profile 名稱（如 1g.5gb）或用來重配置的指令／API**。推論工作可同時拿多個 instance；重訓工作至多一個 instance。
- 演算法要點：
  - 一般限制（§4.1.1）：每秒只能選一種合法 MIG 配置；一個 instance 至多給一個工作。
  - 工作限制（§4.1.2）：重訓一旦開始不中斷（拿到的 GPC 數從開始到結束每秒相同）——"does not interrupt retraining tasks once they start executing, due to the high interruption overhead (including checkpointing and reloading)"；每個重訓必須被啟動且在視窗內完成；每個推論工作任何時刻至少有能無錯部署（如不 OOM）的最小 instance（L）。
  - 目標（§4.1.3）：Goodput_Φ＝Σ（每模型每秒）Throughput × [未完成重訓用舊精度；已完成用新精度]；Throughput＝min(Recv, capability)，capability 再扣掉重配置造成的停擺（R × Ψ）。
  - 重配置偵測：某推論工作的 instance 數或 GPC 數改變即視為受影響。
  - 求解器：Gurobi。原文稱求解時間在重訓視窗的 1% 以內（"completes within 1% of the retraining window time"，§4.1）。
  - 預先初始化（§4.2）：解出整個視窗的配置序列後掃一遍，若下一個配置要用的 instance 可以由目前「沒人用」的 instance 先行合併／建立並載好模型，就提前做，使重配置與現行計算重疊。只動未被佔用的 instance。
  - 重配置開銷量測（Figure 5）：包含 instance 銷毀、instance 初始化、函式庫載入、模型載入；"the reconfiguration overheads can take more than 6,000 milliseconds, which is significantly longer — more than 1,000 times — than the latency of responding to a single inference request"（§4.1.4）。

## 3. 實驗環境
- 硬體：NVIDIA A100 40 GB（張數原文未明寫，敘述為單張 GPU 上的雙租戶）；主機規格原文未述。
- 軟體：CUDA 12.1、GPU 驅動 550.54.15、AlmaLinux 8.7；Gurobi；Informer。深度學習框架：原文未述。編排（Kubernetes 等）：原文未述。
- 推論工作負載：六個模型（Table 3，GFLOPs）——Bert-base 22.2G、ViT-b_16 17.56G、ConvNeXt-base 15.36G（High）；Inception-v3 5.71G、ResNet50 4.09G、MobileNet-v2 0.32G（Low）。推論 batch size 1（另測 4）。**SLO 目標值：原文未述**（只定義 SLO attainment 為在 SLO 目標內回覆的比例）。
- 訓練工作負載：類別遞增的持續學習資料集——NC-CIFAR-10（5 個情境，每個新增 2 類；第 1 個預訓練，後 4 個對應 4 個重訓視窗）、NC-CORe50（50 類，前 5 類預訓練，每視窗加 5 類，共 9 個視窗）、NC-20-Newsgroups（20 類，前 2 類預訓練，每視窗加 2 類，共 9 個視窗；給 Bert 用）。每個重訓視窗 200 秒，重訓資料在視窗開頭到齊，每視窗重訓一次。重訓的 epoch 數、batch size、學習率：原文未述。
- 負載如何隨時間變化：兩條真實 trace——Alibaba Cluster trace 與 Microsoft Azure trace（各配給雙租戶中的一個模型）。Figure 3 顯示 200 秒視窗內每秒請求數在 0–300 之間變動。trace 如何縮放／對應到請求：原文未述。
- 工作負載組合：16 組（W1–W16），每組兩個 CL 模型共用 GPU（Table 4）。
- 對照基線：Astraea（MPS，動態分配 SM）、PARIS（及 ELSA；MIG，依計算強度靜態切分）、Ekya（原文歸為 MPS 系的持續學習方法，只在重訓開始與結束時調整）。基線如何在 A100 上實作：原文未述。
- 指標與主要結果（照原文）：
  - Goodput（正規化為佔全部請求的百分比）：比 Ekya、Astraea、PARIS 平均高 17%、21%、20%。
  - 推論精度：比 Astraea、PARIS 平均高 19%、12%；與 Ekya 相近。W1 下比 Astraea、PARIS 高 27%、17%（新類別出現時 Bert 與 ViT 精度平均掉 32.5%，重訓可補回約 30%）。
  - SLO 達標：比 Ekya、Astraea、PARIS 平均高 17%、6%、13%；W3 比 Astraea 高 8%。
  - 預先初始化使 MIG 重配置開銷減少 83%。
  - 重配置粒度：0.5 秒最高、10 秒明顯變差、1 秒與 0.5 秒相近但求解開銷較低（Figure 10，內文無數字）。
  - 動機實驗（§3）：每秒最利於 SLO 的 GPC 分法在 '6-1' 到 '1-6' 之間都出現過（200 秒內分別出現 16、42、55、40、28、19 次）。
- 實測或模擬：敘述為在 A100 上的實驗（實測）；原文未提模擬器。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（模型與訓練程式）；另有執行期管理：推論行程會隨 MIG 重配置被搬到新 instance（重新載入函式庫與模型）
- 程度說明：MIGRator 是訓練程式之外的一層 runtime——解 ILP、下 MIG 重配置、把推論／重訓工作放到 instance 上。重訓工作一旦開始就不動，不需要 checkpoint。推論端在每次重配置要付「instance 銷毀＋初始化＋函式庫載入＋模型載入」的代價（Figure 5），以預先初始化減輕。實作行數、是否改框架：原文未述。訓練前另需一段「小樣本試訓」來估計重訓後精度（沿用 Ekya 的做法）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（照原文以 MIG 重現）；以 MPS 份額近似的改寫版為「高」
- 需要而我們有的：公開資料集（CIFAR-10、CORe50、20 Newsgroups）與公開模型；公開 trace（Alibaba、Azure）；CPU 可解 ILP；可自由起行程／pod。
- 需要而我們沒有的：
  - **MIG**：A40 不支援 MIG，整套方法的資源單位（GPC／instance）與「instance 之間互不干擾」的前提都不存在。
  - 程式碼未公開：ILP、預先初始化、基線全部要自己寫。
  - Gurobi 授權（需另行取得；可用開源求解器替代，但 200 秒×每秒×12 配置的問題規模能否在 2 秒內解完需實測）。
  - 原文沒給的參數：SLO 目標、重訓超參數、trace 縮放方式——無法對到原文數字。
- 可行的替代方式與會損失什麼（無 MIG、改用 MPS 份額）：
  - 可保留的部分：
    1. Goodput 目標與整個 ILP 骨架。把「instance (λ,γ)」換成「MPS thread percentage 的離散檔位」（例如每檔 1/7≈14%，對應 1 個 GPC），「12 種合法配置」換成「各工作檔位和 ≤ 100%」。capability 與重訓時間改成各檔位下的實測值。
    2. 重配置開銷項 Ψ。MPS 的 thread percentage 在行程啟動時固定，改檔位＝重啟行程（GPUColo 論文在 RTX 3090 上量到 5–15 秒，與本文量到的 MIG 重配置 >6,000 ms 同量級），ILP 中的懲罰項可原樣沿用。
    3. 預先初始化。在切換前先用新檔位起好一個已載入模型的推論行程，切換時只換流量；代價是多佔一份模型記憶體（A40 46 GB 對小模型可負擔）。
    4. Informer 到達預測、小樣本試訓估精度、「重訓不中斷」限制——都與 MIG 無關。
    5. 我們有兩張 A40，可把「一張卡內切 7 個 GPC」部分改成「兩張卡之間的放置＋卡內 MPS 檔位」。
  - 會損失的部分：
    1. 記憶體與記憶體頻寬隔離。這正是原文主張 MIG 優於 MPS 的理由（"Astraea is an MPS-based approach that only partitions the computing resources (i.e., SMs), leaving the memory bandwidth under contention"，§5.2）。改用 MPS 後我們的系統在分類上等同原文的 Astraea／Ekya 那一側，原文對 Astraea 多出的 6% SLO 達標無法重現，capability 也不再只取決於自己的檔位，ILP 的「各 instance 獨立相加」假設會失準（需加干擾修正或以實測表取代）。
    2. 「每秒重配置」的可行性。MIG 下靠預先初始化降 83% 開銷；MPS 下每次都是行程重啟，若不做預先初始化則 1 秒粒度沒有意義，實際粒度會落在數十秒。
    3. 硬體強制的資源上限。MPS thread percentage 是上限而非保留，超賣時所有行程一起變慢；原文「instance 不共享」的保證消失。
    4. 與原文數字的可比性（A100 40 GB、7 GPC 的離散結構 vs A40 的連續百分比）。
- 粗估工作量：MPS 近似版約 2–3 週——剖析各模型在各 MPS 檔位的推論延遲與重訓時間（3–4 天）、寫 ILP 與驗證求解時間（3–4 天）、行程重啟／預先初始化機制（4–5 天）、持續學習資料管線與基線（1 週）。結果只能稱為「受 MIGRator 啟發的 MPS 版」，不是重現。

## 6. 對我們有用的地方
- Goodput 的定義（同時滿足 SLO 與預測正確的請求數）把「重訓快一點」與「推論多拿一點」放進同一個目標，和我們報告主軸「有效產能」的說法相容；可借來定義推論＋線上訓練共存時的單一指標。
- 「重配置有成本，必須寫進決策」的數字佐證：MIG 重配置含模型載入 >6,000 ms（Figure 5）；可與我們量到的行程重啟時間並列。
- 動機實驗的設計可照抄：固定幾種靜態分法（'6-1' 到 '3-4'），逐視窗量 SLO 達標與精度，顯示沒有一種分法每個視窗都最好——在 A40 上用 MPS 檔位就能做。
- 與我們場景的差異：它的訓練是每 200 秒必做一次、必須在視窗內完成的短重訓，訓練不可中斷；我們的訓練較長且已有合作式搶占。它完全依賴預測（視窗開頭一次排定），沒有回饋修正。

## 7. 疑點與待確認
- SLO 目標值全文未給，SLO 達標率的數字無法判讀嚴苛程度。
- 「每秒重配置」與「重配置含模型載入 >6,000 ms」之間的落差只靠預先初始化（降 83%）解釋；剩餘約 1 秒的開銷下，每秒切換是否真的發生、實際切換頻率多少，原文沒有報告。
- 摘要與貢獻條列寫 "MIGRator achieves 17%, 21%, and 20% Goodput compare to Ekya, Astraea, and PARIS"，從 §5.2 看是「改善幅度」；是百分點還是相對比例未明說（Goodput 以百分比呈現，較像百分點）。
- 重訓時間以「推論延遲的三倍」近似、重訓後精度以小樣本外推——兩者的估計誤差，以及 Informer 預測誤差對結果的影響，沒有敏感度分析。小樣本試訓本身佔用的 GPU 時間算在哪裡，原文未述。
- 基線（Ekya、Astraea、PARIS）是作者重做還是用原作者程式、如何搬到 A100，原文未述。Table 1 把 Ekya 歸為 MPS 系。
- 只有雙租戶、單張 A100 40 GB；更多租戶時 7 個 GPC 是否夠分（每個推論至少一個 instance、每個重訓一個 instance）未討論。
- 只有 arXiv v1，未見同儕審查後的版本；無實作細節（行數、框架、MIG 指令）。
- ILP 公式在本次讀取的文字版中排版破碎（例如式 11 的重配置偵測不等式），若要照式實作需回頭看 PDF 原版面逐式核對。
