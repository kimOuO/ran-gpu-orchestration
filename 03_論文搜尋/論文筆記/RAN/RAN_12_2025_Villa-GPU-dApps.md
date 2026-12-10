# Villa 等：Aerial 測試床上的 GPU 加速 dApp 框架與 cuSense（2025 arXiv）

> 清單外補搜加寫。與 InterfO-RAN 同組的後續工作；相關處在於它**實測了 RAN 實體層與 dApp 推論在 MIG／MPS／時間切片三種共卡模式下的推論延遲**。

## 0. 基本資料
- 完整標題：Programmable GPU-Accelerated dApps for Real-Time Edge Inference and ISAC on NVIDIA Aerial Testbed
- 作者／單位：Davide Villa, Mauro Belgiovine, Nicholas Hedberg, Michele Polese, Chris Dick, Tommaso Melodia／Northeastern University、NVIDIA（單位依作者過往論文推定，本次未讀到單位欄）
- 發表：arXiv 2512.06493（首版 2025-12；讀到的是 v3，2026-11-10）；"submitted to IEEE for possible publication"；https://arxiv.org/abs/2512.06493
- 程式碼是否公開：是。文中註腳 https://github.com/NVIDIA/aerial-sample-apps ；並稱釋出 cuSense 資料集
- 核對程度：◐ 讀過摘要、導論前段、§4 的實驗設定段落（測試床、共卡模式、測試方法）、時間切片結果段與 cuSense 共跑段；其餘（框架設計 §3、各延遲表、cuSense 的模型與訓練 §5、討論）只做關鍵字抽讀。讀取來源 https://arxiv.org/pdf/2512.06493 （v3）。

## 1. 提出的問題
- 行動網路正轉向「通用加速器上的軟體堆疊」並要提供連線以外的服務（感測、AI）。要在 RAN 邊緣基礎設施上對實體層訊號做即時、GPU 加速的 AI 處理，缺一個可程式化、開源的框架。
- dApp 需要：低延遲取得實體層資料、與 gNB 同機但鬆耦合、第三方 dApp 與 RAN 之間的隔離與可擴充性。
- 引文（Abstract）："we present a programmable, open-source framework for processing PHY signals through real-time, GPU-accelerated Artificial Intelligence (AI) applications on the edge Radio Access Network (RAN) infrastructure."
- 引文（設計挑戰 C4，抽讀，句子後半未讀全）："Third-party dApps must be isolated from the RAN, with controlled access to shared-memory…"

## 2. 方法
- 核心想法：在 NVIDIA Aerial Testbed（ATB）的 gNB 旁加一層 dApp 框架——實體層資料從 GPU 記憶體匯出到主機共享記憶體（Aerial Data Lake＋E3 Agent），dApp 以指標方式零複製讀取；提供四種推論引擎；並比較三種 GPU 共卡模式。再以室內定位 dApp「cuSense」示範。
- 決策變數：無排程器；給開發者的選項是推論引擎與共卡模式。
- 決策訊號：不適用。
- GPU 共用的底層手段（GH200 上實測三種）：
  - **MIG**：切成 4g.48gb 給 L1、3g.48gb 給 dApp，記憶體與運算都隔離。
  - **MPS**：dApp 加入 L1 本來就在用的 MPS server，kernel 與 L1 在整張卡上並行（未設百分比上限的描述：「run concurrently with L1 on the full GPU」）。
  - **時間切片**：dApp 用自己的 CUDA context，GPU 在兩個 context 間輪替。
  - DGX Spark 不支援 MIG，只測 MPS 與時間切片。
  - 都不改 runtime，是標準的 NVIDIA 共用模式。
- 內容要點：
  - 資料路徑：L1 把訂閱的資料流（I/Q、通道估計 Ĥ 等）從 GPU 複製到主機 SHM 的 ping-pong buffer；E3 Agent 以 ZMQ（同機用 IPC）送 indication。
  - 推論引擎：原生 TensorRT、Triton（C API／gRPC）、Python 等。
  - cuSense：用上行 DMRS 通道估計、去除靜態多徑後以神經網路推人的位置。

## 3. 實驗環境
- 硬體：
  - 標準 ATB 節點：一台 NVIDIA GH200（72 核 Grace CPU、H100 GPU、兩張 BlueField-3 DPU、兩張 ConnectX-7）；VIAVI Qulsar QG-2 主時鐘；NVIDIA Spectrum-2 SN3750-SX 前傳交換器；WNC 4T4R CBRS O-RU（3.625 GHz、100 MHz）；Pixel 8 手機當 UE。
  - 另在 NVIDIA DGX Spark（GB10、20 核 Arm、128 GB 統一記憶體）上驗證。
- 軟體：NVIDIA Aerial L1＋OAI L2 以上＋dApp 框架＋OAI 核心網，GH200 上全部同機。也驗證過 ODC、OCUDU 等 L2+ 堆疊。
- 推論工作負載：參考 dApp「PRB Power」（輕量 TensorRT 模型）與 cuSense。到達型態：TDD DDDDDDSUUU，每半訊框三個上行 slot，即每秒 600 個上行 slot／indication，以三個連續 slot（間隔 0.5 ms）為一叢到達。文中有一個 0.5 ms 的處理預算（§4.2，未細讀其定義）。
- 訓練工作負載：cuSense 的模型訓練為離線（摘要提到 "runs unseen during training"）；訓練是否在同一張卡上、是否與 RAN 並行，**未讀到**。
- 負載如何隨時間變化：單一 UE 固定 100 Mbps 上行 UDP；每組設定跑 60 秒、捨棄前 2 秒。
- 對照基線：三種共卡模式互比；四種引擎互比；CPU 後端。
- 指標與主要結果（數字照原文，已讀到的部分）：
  - 框架延遲約 84 μs／slot；輕量 TensorRT 模型含推論的控制迴路約 123 μs（摘要）。
  - 原生 TRT 引擎處理一個 I/Q slot：MIG 41 μs、MPS 36 μs。MPS 與 MIG 在 p50 相差約 10% 以內；MIG 在匯出步驟多 15 μs。
  - **時間切片**：所有 GPU 組合 p50 約 500 μs、p99 720–860 μs；原生引擎 502 μs（MPS 下是 36 μs）。原因：dApp 的 kernel 本身時間不變，但要等 GPU——dApp 處理 slot N 時 cuPHY 正在處理 slot N+1；一叢三個上行 slot 分別花 703、502、323 μs，只有最後一個遇到空閒的 GPU。p99 全部超過 0.5 ms 預算。
  - 作者的取捨評語："MPS gives the lowest latency but no guaranteed isolation, as the dApp joins the MPS server of L1, although L1 reported no errors during subscriptions in our runs."
  - 兩個 dApp 同卡（cuSense＋PRB Power，MPS）：cuSense p50 由 275 μs 增到 316 μs，PRB Power 不受影響。
  - cuSense：平均定位誤差 73 cm、79% 在 1 m 內、線上執行 241 μs（摘要）。
- 實測或模擬：實測（空中介面、商用手機）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：dApp 的模型不因共用而改；改的是 RAN 側加資料匯出與 E3 介面。共卡用現成的 MIG／MPS／時間切片。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（照原樣）；中（只取「週期性小推論在 MPS vs 時間切片下，與另一個週期性 GPU 負載同卡的延遲」）
- 需要而我們有的：MPS 與時間切片（A40 兩者皆可；**A40 沒有 MIG**，三種模式只能做兩種）；TensorRT／Triton 可安裝；框架程式碼開源。
- 需要而我們沒有的：NVIDIA Aerial Testbed 整套（GH200、DPU、主時鐘、前傳交換器、O-RU、手機）；Aerial L1。
- 可行的替代方式與會損失什麼：
  - 用一個「每 0.5 ms 一叢、佔用 GPU 數百微秒」的合成週期負載扮演 cuPHY，另一個行程跑 TensorRT 小模型，各自在 MPS 與時間切片下量 p50／p99。可檢驗「時間切片下推論要等對方 context、延遲由 36 μs 變 500 μs」這個現象在 A40 上是否重現。損失：不是真的實體層，叢發樣態是我們假設的。
  - 我們先前「時間切片 vs MPS」的量測（推論 vs 訓練）與此同構，可以直接對照它的數字，不一定要重做。
- 粗估工作量：合成版 3–5 天。

## 6. 對我們有用的地方
1. **共存類型**：RAN 實體層（Aerial L1）vs RAN 邊緣的 AI 推論（dApp）；也測了兩個 dApp 互相共卡。訓練在線外。
2. **目前看到唯一把「RAN AI 推論的延遲」在 MIG／MPS／時間切片三種標準模式下並排實測的論文**，而且結論具體：時間切片讓次毫秒推論慢一個量級並超出預算；MPS 最快但無隔離保證；MIG 有隔離但切分固定。這三句可直接放進我們的相關工作，說明「標準共卡模式各有缺口」是 RAN 社群自己量到的。
3. **推論被當成有時間預算的負載**（0.5 ms／slot 級），但保護手段只有「選對共卡模式」，沒有動態編排；多 dApp 時 cuSense 變慢 15%（275→316 μs）也沒有處理。
4. **與我們的差異**：對手是實體層而不是訓練；推論是微秒級的小模型。若把它的「L1」換成「訓練作業」，就是我們量過的情境——可用來論證我們的量測是把同一類問題延伸到訓練共置。
5. 框架與資料集開源，是日後若取得 Aerial 環境時最直接可用的 dApp 起點。

## 7. 疑點與待確認
- 只抽讀：§3 框架細節、Table 1 各步驟延遲、多 cell／多 dApp 擴充性曲線、cuSense 訓練細節、DGX Spark 結果，引用前須回原文。
- MPS 模式下是否設了 active thread percentage 未讀到（描述看起來是不設上限的共享）。
- 「L1 reported no errors」只是該次實驗的觀察，負載為單 UE 100 Mbps，沒有壓到 L1 的極限。
- 0.5 ms 預算的來源（§4.2）未讀。
- 作者單位為推定。
