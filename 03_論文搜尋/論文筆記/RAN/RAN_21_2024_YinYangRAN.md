# YinYangRAN（2024 IEEE INFOCOM）

> 更正註記（11-26）：引用本篇時注意三點——(1) 原文的可靠度是「期限內處理完的傳輸區塊（TB）比例」，不是時槽比例；(2)「每週期選滿足可靠度的最小份額」是 YYR-Lite，主方法 YYR-Full 還把重設成本算進去；(3) 評估時重設時間取 0.5 秒（保守值），重設期間 DU 退回 CPU。DOI 10.1109/INFOCOM52122.2024.10621380 已向 Crossref 查得。依據 `核對_1124_A_基地台類.md` [8]、`核對_1126_對照重現程度稽核_第一層.md` 第四節。本註記以下的筆記內文沒有改。

> 更正註記（12-01，P164）：依 `方法計畫討論/14_YYR與Weaver再接近_1201.md` A5.2（會議版作者版 Zenodo 10686545 逐字核對；副本在 scratchpad `yyr_conf_1201/yyr.txt`，本次再以關鍵句搜尋確認）更新 6 處，每處標〔更正（12-01，P164）：…〕；另補「r＝0 時 Full＝Lite 已驗證」一處。更新前原檔備份為同目錄 `RAN_21_2024_YinYangRAN.md.preP164`。核對結論：會議版與本筆記（依博士論文第 5 章）沒有實質矛盾，也沒有和本文重寫版 `yyr.py` 衝突的差異。

> 更正註記（12-06）：本文實作與會議原文的逐條核對（35 項，含正式上機設定 ε 0.05、all／ours3e、RCFG=0）見同目錄 `核對_1206_YinYangRAN實作逐條.md`。要點：正式用的 Lite 規則、約束、估計器結構與原文一致；原文 §V-C 有寫估計器以 "stochastic gradient descent" 訓練（本文用 Adam 全批次），本筆記 §2 第 5 點未提；Full 的終端成本程式預設為 0（Full 未上機，無影響）。本註記以下內文沒有改；更新前備份為 `results/slotgc_1121/v2/bak_1129/RAN_21_2024_YinYangRAN.md.pre1206yyr`。

## 0. 基本資料
- 完整標題：YinYangRAN: Resource Multiplexing in GPU-Accelerated Virtualized RANs
- 作者／單位：Leonardo Lo Schiavo, Jose A. Ayala-Romero, Andres Garcia-Saavedra, Marco Fiore, Xavier Costa-Perez／IMDEA Networks、Universidad Carlos III de Madrid、NEC Laboratories Europe 等（單位取自博士論文與後續論文的引用資訊，會議版作者單位欄未讀到）
- 發表：IEEE INFOCOM 2024（2024-05，Vancouver），頁 721–730（頁碼取自 Eunoia、Weaver 的參考文獻）；DOI 待確認（搜尋結果給出 10.1109/INFOCOM52122.2024.10621380，未在 IEEE Xplore 核對）；作者版：https://dspace.networks.imdea.org/handle/20.500.12761/1784 、Zenodo 10.5281/zenodo.10686544
- 程式碼是否公開：未見（博士論文 Table 1.2 列出的公開材料是 ECORAN 的程式與資料集，未見 YinYangRAN 的程式）
- 核對程度：〔更正（12-01，P164）：會議版作者版 PDF 已讀——Zenodo 紀錄 10686545 的 preprint（10 頁、雙欄、節號 I–VIII），11-24 就已下載（`核對_1124_A_基地台類.md` [8]），11-26 稽核與 `yyr.py` 檔頭都以它為依據；12-01 依 14 檔 A5.2 與本筆記逐項核對，沒有實質矛盾。IEEE Xplore 最終排版版沒有讀（頁碼 721–730 來自 Crossref）。下面原句是 11-24 以前的狀態，保留作紀錄。〕◐ **會議論文 PDF 兩個來源都抓不到**（Zenodo 直連 403；IMDEA dspace 的 bitstream 標 isAllowed=n，回傳登入頁）。改讀第一作者的博士論文 *Thesis_Leonardo_LoSchiavo.pdf* 第 5 章 "Multiplexing GPU resources in GPU-accelerated vRANs"（該章明言以此 INFOCOM 論文為本）全文，以及第 1、2 章相關段落的關鍵字抽讀。來源：https://dspace.networks.imdea.org/bitstream/handle/20.500.12761/1898/Thesis_Leonardo_LoSchiavo.pdf 。**以下內容出自論文第 5 章，與會議版可能有文字與數字出入；圖 5.7–5.11 的數值只讀得到正文描述。** 另參考 Beaver、Weaver、Eunoia 三篇對它的轉述（已標明）。

## 1. 提出的問題
- GPU 被提出來當 vRAN 的硬體加速器，一個理由是它也能跑 ML 模型。但 DU 的實體層處理吃不滿一張現代 GPU，獨佔很浪費；把閒置的 GPU 資源拿去和 ML 服務多工，可以攤平成本。
- 直接把 DU 工作與 ML 推論放在同一張卡上、用預設的軟體並行（無 SM 隔離），DU 處理延遲變得很不穩，只有約 50% 機率達標。
- 要多少 SM 才夠，隨 DU 的情境（MCS、RB、SNR、同時使用者數）變化極大：滿足 1 ms 目標所需的最小 SM 比例從 1% 到 80% 都有。
- 重新切分也有代價：重設期間 GPU 不能跑任何工作。
- 引文（論文 §5.1.1）："co-locating a realistic ML inference task with the DU workloads in an A100 GPU using the conventional software concurrency scheme presented in Section 2.3 results in a substantial disruption of the 5G pipeline."
- 引文（論文 §5.1.3）："re-configuring a MIG partition in the target GPU takes 6.9 seconds, against the 0.266 seconds of re-allocating SM resources using MPS."

## 2. 方法
- 核心想法：在 O-RAN 的 Non-RT RIC／SMO 層，每個決策週期（1 秒或更長）選一個給 DU 的 SM 比例，剩下的給 ML。目標是在 DU 可靠度（期限內處理完的 TB 比例）達標的前提下，把給 DU 的份額壓到最小，同時把「重設造成的 ML 中斷」算進成本，避免過度頻繁調整。
- 決策變數：每個週期 t 的 DU SM 配置 a_t ∈ A（離散集合，正規化到 [0,1]）；ML 得到 1 − a_t。
- 決策訊號：上一週期 DU 流量的二維直方圖 φ_t（每 TTI 的 TB 的 SNR × 大小，D=5 格）＋上一個動作；另有對未來流量的預期序列 φ̃（**負載預測**）。可靠度由神經網路估計器 ζ̂ 給出（離線以真實 trace 訓練）。
- GPU 共用的底層手段：**NVIDIA MPS**，以 MPS 設定每個服務可用的 SM 份額；記憶體與快取不隔離。改份額要拆掉再重建設定，中位約 0.266 s，期間 GPU 不能跑工作，DU 由 LPU broker 退回 CPU（Intel FlexRAN 軟體 LDPC）處理。作者比較後捨棄 MIG（重設 6.9 s、可選組態少）。
- 演算法要點：
  1. 成本 C(s_t, a_t) = a_t + Δ，其中換組態時 Δ = (r/δ)·(1 − a_t)（r＝重設時間、δ＝週期長）。〔更正（12-01，P164）：已對會議版原文，相符，刪除「待對原文」。式 (1)："∆(st , at ) = r/δ · (1 − at ) if at ≠ at−1, 0 otherwise"；式 (2)："C(st , at ) = at + ∆(st , at )"。原句寫「式 5.1 轉文字後有缺漏，此為依上下文還原」是博士論文轉文字的問題。〕
  2. 形式化為帶機率約束的有限期 MDP：可靠度分布的 τ 分位數 > 1 − ε。
  3. **YYR-Full**：Certainty Equivalent Control。離線階段把未來流量換成預期值，用動態規劃算出各（t, a）的近似最佳後續成本 J̃（複雜度 O(T×|A|²)）；線上每週期解一步前瞻：min_a C(s_t, a) + J̃_{t+1}(φ̃_{t+1}, a)，受 ζ̂ ≥ 1 − ε 約束（O(|A|)）。〔更正（12-01，P164）：補三點（會議版式 (6)(7)）——(a) 離線 DP 有終端成本 "J˜T (s̃T ) := ∆(s̃T , aT )"（預先定義的終止動作 a_T），狀態 "s̃t := (ϕ̃t , at−1 )"；(b) 離線段的約束用預期流量下的近似分位數 ζ̃，且是嚴格不等式 "ζ̃t (s̃t , at , τ ) > 1 − ϵ"；(c) 線上一步前瞻用估計器 ζ̂ 且是非嚴格 "ζ̂(st , at , τ ) ≥ 1 − ϵ"（Lite 的式 (8) 也是 ≥）。r＝0 時 J̃ 對每個動作相同，所以 (b) 的嚴格／非嚴格差別不影響選擇。〕
  4. **YYR-Lite**：r/δ → 0 時（例如週期為分鐘級），略去未來成本，每週期貪心選滿足約束的最小 a。
     - ✓ r＝0 時 Full＝Lite（12-01，P162／P164 已驗證）：以本文重寫版 `S/yyr.py plan` 在新調整段 3,600 個週期 × ε 0.1／0.05／0.02 × 兩種預期方式（persist、自迴歸）比對，Full（--r 0）與 Lite 逐週期 100% 相同（0 個週期不同）；對照組舊窗 r＝0.5 只有 78.6% 相同，表示比對不是空的。公式上 r＝0 → Δ≡0 → C＝a_t，J̃_{t+1} 對每個 a 都一樣，式 (7) 退化成式 (8)。依據 `方法計畫討論/14_YYR與Weaver再接近_1201.md` A1。本平台以 Green Context 換階（約 10 µs），r/δ→0，所以論文可只稱 YinYangRAN（P136／P160）。
  5. 可靠度估計器：兩層卷積（8、4 個 3×3 濾波器）＋兩層 256 單元全連接；輸出 N=10 個分位數，用 quantile Huber loss 訓練；取最低分位 τ1=0.005 必須高於目標，偏保守。

## 3. 實驗環境
- 硬體：一台 O-Cloud 伺服器，Intel Xeon Gold 6240R（2.4 GHz，16 核）＋一張 NVIDIA A100（40 GB）。**沒有真的 RU 與 UE**。
- 軟體：以 Intel DPDK BBdev 實作 O-RAN 的 AAL，兩個 LPU：(i) GPU 上的 DU 處理（自訂 NVIDIA GPU driver；§5.1.4 稱為 "a commercial solution for GPU-accelerated 5G processing"，未指名是哪一套），(ii) CPU pool 上的 Intel FlexRAN（重設期間的後備）。YinYangRAN 本體用 Python＋PyTorch，經 O2 下動作、經 O1 收負載資料。GPU 上卸載的是 **FEC（LDPC）解碼**，不是全 PHY。編排層為 O-RAN SMO／IMS 的自製介面，未提 Kubernetes。
- 流量來源：RU 與 UE 為模擬——依真實無線負載樣態，把使用者資料照 5G 規格編碼調變並加雜訊（"RUs and UEs are simulated following real-world wireless load patterns"）。樣態來自作者用 Falcon 與 5GSniffer 在馬德里等地商用 cell 側錄的 trace（論文第 3 章）。
- 推論工作負載（共置的 ML）：TES-RNN，行動流量預測模型（論文稱 "a state-of-the-art predictor in mobile traffic forecasting"）；指標是每秒推論次數。**它是彈性的盡力而為負載，沒有期限、沒有 SLO**。
- 訓練工作負載：**無**（共置的是推論；可靠度估計器的訓練是離線的）。
- 負載如何隨時間變化：真實 trace 的負載與 SNR 樣態；流量估計誤差以加零均值高斯雜訊模擬。
- 對照基線：DU 與 ML 同卡、無 SM 隔離的預設軟體並行（time-sliced context switching）。
- 指標與主要結果（數字照論文第 5 章與摘要頁）：
  - 預設並行下 DU 只有約 50% 機率達到延遲目標。
  - YYR-Full 與 YYR-Lite 都能隨 ε 調整並達到可靠度目標。「比傳統 GPU 共用模式高 50% 以上的 5G 處理可靠度、對共置 ML 影響很小」〔更正（12-01，P164）：已對會議版摘要原文核對，可直接引用——"YinYangRAN can achieve over 50% higher 5G processing reliability than conventional GPU sharing models with minimal impact on co-located ML workloads"；§I 另有 "a low 50% probability of meeting latency targets"（無隔離並行下的達標機率）。原句「搜尋結果轉述、沒有直接讀到摘要原文、引用前須核對」已不適用。〕
  - r/δ = 0.5（δ=1 s、r 保守設 0.5 s）時 YYR-Full 的 ML 吞吐高於 YYR-Lite，因為後者重設次數多很多；流量估計很準時 YYR-Full 成本約低 20%，誤差 σ 等於平均負載時仍低約 10%。δ = 1 分鐘時兩者相同。
  - GPU 容量 20–50 SM 的敏感度：兩版在 ε=0.01 下都達標，代價是 ML 吞吐；基線則兩邊都犧牲。
- 實測或模擬：GPU 上的解碼與 ML 推論是實測；無線電與 UE 是模擬（合成 TB 灌入）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：ML 模型與其程式不動，只改它在 MPS 下拿到的 SM 份額；重設時 ML 服務中斷約 r 秒（這是成本函數的一部分）。DU 側需要 AAL／LPU broker 支援退回 CPU。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中
- 需要而我們有的：
  - MPS 與 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE（A40 支援）——YinYangRAN 的共用手段我們完全具備。
  - 單機、單卡的實驗規模；Python＋PyTorch 的控制器好重寫。
  - 我們的流量預測類模型（QoE 預測等）可當共置 ML；米蘭流量日曲線可當負載樣態。
- 需要而我們沒有的：
  - GPU 上的 5G LDPC 解碼器與 DPDK BBdev／AAL 整合（原文用的 "commercial solution" 未指名、未公開）。
  - 馬德里商用 cell 的 TTI 級 trace（論文稱部分資料集放在 Zenodo，是否涵蓋本章所用者未查證）。
  - 重設期間的 CPU 後備路徑（FlexRAN）。
  - YinYangRAN 程式碼。
- 可行的替代方式與會損失什麼：
  - 用開源 GPU LDPC 解碼器（例如 Sionna Research Kit 的 CUDA LDPC，或 Sionna 內的解碼器離線跑）＋合成 TB（指定 MCS／SNR／TB 大小）取代 DU；因為原文的 RU／UE 本來就是模擬的，這個替代在「實驗型態」上與原文相近。損失：不是商用級解碼器，延遲分布不同；沒有 AAL 與 CPU 後備。
  - 更貼近我們方向的改造：把「DU」換成我們的 RAN AI 模型推論（有期限），把「ML」換成再訓練作業，沿用它的 MDP 形式（份額＋重設成本＋分位數約束）。這不算重現，但等於把 YinYangRAN 當成一個可移植的基線演算法。
  - MPS 改份額在我們環境等於重啟 pod／行程，重設成本 r 要自己量（我們已量過訓練重啟 3–4 s，量級比原文的 0.27 s 大一個數量級，會讓 YYR-Lite 更不利）。
- 粗估工作量：演算法（YYR-Full／Lite＋分位數估計器）重寫約 1 週；找替代的 GPU LDPC 負載並建立剖析資料約 2–3 週；若改以推論／訓練為兩方，約 1–2 週即可得到一個「YinYangRAN 式基線」。

## 6. 對我們有用的地方
1. **共存類型**：RAN 實體層（GPU 上的 FEC 解碼）vs ML **推論**。受保護的是 DU 的處理期限（inelastic），ML 推論是彈性的、只看吞吐。**沒有訓練**；值得注意的是它共置的 ML 剛好是「RAN 用的模型」（流量預測），卻被當成盡力而為負載——與我們「RAN 模型推論應受保護」的立場正好相反，可在相關工作中點出。
2. **手段與我們相同（MPS 份額、不改 runtime）、時間尺度也接近（秒級、Non-RT）**，是所有 RAN 共卡論文裡最適合拿來當「可實作基線」的一篇。Beaver、Weaver、Eunoia 都拿它當最接近的前作。
3. **可借的建模**：把「重設成本」明寫進目標函數（Δ = r/δ × 被中斷方的份額），並用分位數迴歸估計約束是否滿足。我們的准入決策同樣有「改動代價」，可借這個寫法。
4. **可引的數字**：MPS 重設 0.266 s、MIG 6.9 s（A100）；無隔離並行下 DU 約 50% 達標；所需 SM 比例 1%–80%。
5. **後續論文對它的批評（可引）**：Beaver 的 Table 3 指出同樣的 MPS 切分，換成記憶體頻寬密集的共置負載後違反率達 72.6%／99.98%；Weaver 指出它依賴預測、重設期間需 CPU 後備；Eunoia 指出重設非即時（>100 ms）。

## 7. 疑點與待確認
- ~~未讀到會議版原文~~〔更正（12-01，P164）：已讀會議版作者版（Zenodo 10686545），逐項核對與本筆記一致，見本檔「核對程度」與 14 檔 A5.2。尚未讀的只有 IEEE Xplore 最終排版版。〕
- GPU 上的 DU 處理是哪一套軟體未指名（只說 commercial solution 與 custom NVIDIA GPU driver）。Weaver 把它描述為 "5G DU PHY processing"，但論文章節的量測集中在 FEC 解碼。
- 評估用的預設可靠度目標 ε=0.1（90%）遠低於電信級的 99.999%。〔更正（12-01，P164）：原句「ε=0.01 也只出現在容量敏感度實驗」不正確——會議版預設 "we set ϵ = 0.1"，但圖 9 掃 ε＝0.01／0.05／0.1／0.15／0.2／0.25（刻度 "e = 0.01 e = 0.05 e = 0.1 e = 0.15 e = 0.2 e = 0.25"）；圖 13 的容量敏感度用 ε＝0.01（"attains the reliability target (ϵ = 0.01)"）。所以 ε 的評估範圍是 0.01–0.25。〕
- ~~式 5.1 轉文字後缺項，重設成本的確切形式待對原文。~~〔更正（12-01，P164）：已對會議版式 (1)(2)，相符，見 §2 第 1 點。〕
- 作者自己在論文第 6 章指出它的限制："YinYangRAN on the assumption that traffic is predictable throughout the duration of the Non-Real-Time-RIC decision interval"，因此必須照區間內尖峰配置，造成過度配置。〔更正（12-01，P164）：這句只出現在第一作者的**博士論文第 6 章**（*Thesis_Leonardo_LoSchiavo.pdf*，IMDEA dspace handle 20.500.12761/1898），會議版沒有（會議版搜 "predictable" 只有 §III-C "these patterns are predictable as demonstrated in [21]"）。論文引用時出處要寫博士論文，不可寫成 INFOCOM 版。〕
- 共置 ML 的推論負載如何產生（請求率、批次）原文未述。
