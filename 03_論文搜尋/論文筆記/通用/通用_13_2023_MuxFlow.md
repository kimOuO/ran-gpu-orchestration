# MuxFlow（2023 arXiv）

## 0. 基本資料
- 完整標題：MuxFlow: Efficient and Safe GPU Sharing in Large-Scale Production Deep Learning Clusters
- 作者／單位：Yihao Zhao、Xin Liu（共同一作）、Shufan Liu、Xiang Li、Yibo Zhu、Gang Huang、Xuanzhe Liu、Xin Jin／Peking University、ByteDance Inc.（內文一律以「CompanyX」稱呼部署單位）
- 發表：arXiv:2303.13803v1 [cs.DC]，2023-03-24；https://arxiv.org/abs/2303.13803 。是否另有正式會議版本：原文未述。
- 程式碼是否公開：未見（原文無任何程式碼連結；一次網路搜尋也未找到官方 repo）。xCUDA、SysMonitor 為公司內部元件。
- 核對程度：✓ 讀過全文（摘要至第 10 節結論，參考文獻略過）；讀取來源：本機 `/tmp/claude-1000/-home-mitlab-stress-test-kubeflow/a3d747df-b095-4f69-bbf0-b6a75ddf83d4/scratchpad/llm/raw/2303.13803.txt`（由 `pdf/2303.13803.pdf` 轉出）

## 1. 提出的問題
- 生產叢集通常把整張 GPU 專門留給線上（延遲敏感）推論，但線上請求量有日夜起伏、為了延遲又只能用小批次，所以 GPU 長期閒置：他們一週的統計顯示 99% 以上的 GPU 其 GPU utilization 與 SM activity 都低於 60%，約 90% 的 GPU 記憶體用量低於 60%（§2.2）。
- 分時共用（含優先權分時）救不了「空間上」的浪費，因為單一線上負載本來就填不滿所有 SM；MIG 分割不能在執行中動態調整、且只有 A100／H100 這類新世代才有；CUDA 多 stream 要把多個負載併進同一行程，生產上難管理（§2.3）。
- MPS 是他們認為的最佳折衷，但直接用有兩個問題：(1) 不保證線上負載效能；(2) 錯誤會傳染——一個負載出錯，同卡的其他負載也受影響。
- 另外兩個效率問題：給離線負載的 SM 百分比選得好不好，雙方速度可差 5 倍以上；線上／離線怎麼配對，離線正規化效能可差到 50%（§2.3）。
- 引文（§1）：「However, MPS cannot guarantee the performance of online workloads.」
- 引文（§4.2）：「MPS has a serious error propagation problem, i.e., one workload's error may impact other workloads sharing the same GPU.」

## 2. 方法
- 核心想法：以 NVIDIA MPS 讓「一個線上推論＋一個離線負載（訓練等）」在同一張 GPU 上空間共用；離線容器內嵌一個攔截層 xCUDA 限制離線負載的 GPU 記憶體與 kernel 發射節奏（負載層保護），再用 SysMonitor 依 GPU 指標跑狀態機、必要時驅逐離線負載（GPU 層保護）。錯誤傳染用「攔截訊號優雅退出＋重設 context」處理。離線效率靠「動態 SM 百分比」與「二分圖最大權匹配排程」。
- 決策變數：
  - 每個離線負載的 SM 百分比（MPS active thread percentage）。
  - 每個離線 kernel 是立即發射還是延後（xCUDA）。
  - 是否驅逐離線負載、該 GPU 是否可再排入離線負載（SysMonitor 狀態）。
  - 哪個離線負載與哪個線上負載共用同一張 GPU（排程器；線上負載的放置沿用既有專屬推論叢集的策略，不在本文範圍）。
- 決策訊號：
  - 毫秒級收集的 GPU 指標：GPU utilization、SM activity、GPU 記憶體用量、SM clock、功耗、溫度（透過 DCGM 與 NVML；只保留數分鐘）。
  - 離線負載提交時的離線剖析（在少數專用 GPU 上乾跑幾個 iteration，每個離線負載 <10 分鐘）。
  - 速度預測器（MLP）預測共用時離線負載的正規化吞吐。
  - 線上負載的 SM activity（決定互補的 SM 百分比）。原文沒有用線上延遲回饋當控制訊號。
- GPU 共用的底層手段：**NVIDIA MPS（空間共用）**＋自家 CUDA 攔截層。
  - SM 百分比：用 MPS 提供的環境變數 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（§4.1 註腳與 §6 明寫），在 client process 層級限制 SM 百分比。
  - xCUDA：放在離線容器中，位於 CUDA runtime（cudart）與 CUDA driver（libcuda）之間（圖 6(a)）；§6：「xCUDA intercepts nearly 800 CUDA driver APIs for GPU memory allocation and kernel launch.」
  - 記憶體：框架每次呼叫 CUDA API 申請 GPU 記憶體時先經 xCUDA 檢查是否超過配額；離線負載的 GPU 記憶體配額固定 40%（§6）。
  - 算力：延後離線負載的 kernel launch（非 MPS 參數，而是攔截後自行節流）。
  - 不使用 MIG、不使用分時。CPU 隔離用 cgroup cpuset；主機記憶體超過門檻或 kswapd 長時間忙碌時驅逐離線負載。
- 演算法要點：
  - **xCUDA 算力控制（§4.1）**：定義 GPU 負載 U_GPU = U_SM × a_C，U_SM 為 SM activity，a_C 為與 SM clock 負相關的係數。設一個 SM clock 門檻 T_SM：C_SM < T_SM 時 a_C = 1 + a_L·(T_SM − C_SM)/T_SM；C_SM ≥ T_SM 時 a_C = 1 − a_H·(C_SM − T_SM)/(C_H − T_SM)（C_H 為最高 SM clock；a_L 遠大於 a_H，表示 SM clock 低於門檻時優先把它拉回來）。U_GPU 高就延後離線 kernel、低就放行；並用 PID 演算法讓控制更穩定。參數「empirically selected through trial-and-error」。
  - **SysMonitor 狀態機（§4.1）**：五個狀態 Init／Healthy／Unhealthy／Overlimit／Disabled，每個狀態對 GPU utilization、SM activity、SM clock、GPU 記憶體各有一組經驗門檻。離線負載只能排到 Healthy 的 GPU；任一指標過 Unhealthy 門檻 → Unhealthy（禁止新排入離線負載）；任一指標過 Overlimit 門檻 → Overlimit（驅逐離線負載）；全部指標回到 Overlimit 門檻以下並維持一段時間才回 Unhealthy，這段時間為「過去兩小時進入 Overlimit 次數」的指數，以避免頻繁驅逐。
  - **錯誤處理（§4.2）**：他們統計生產叢集的傳染型錯誤，99% 是 SIGINT／SIGTERM 造成的 MPS hang（Kubernetes 停容器常用這兩個訊號）；其餘為 MPS server crash 0.28%、XID31 0.15%、其他 MPS hang 0.08%、其他 0.49%（圖 7）。作法：xCUDA 攔截 SIGINT／SIGTERM，凍結所有 kernel launch 並主動釋放 CUDA context；其餘錯誤以人工歸納的錯誤樣態偵測，觸發後重設 CUDA context 與 MPS server。
  - **動態 SM 配置（§4.3）**：把離線負載的 SM 百分比設成與線上負載實際使用的 SM 百分比「互補」（例：線上 A 用 20% → 離線 C 給 80%；線上 B 用 80% → 離線 D 給 20%）。
  - **匹配排程（§5，Algorithm 1）**：線上負載集合與離線負載集合構成二分圖；每條邊先用 DynamicSM 算出 SM 百分比，再用速度預測器算離線負載的正規化吞吐（共用吞吐÷獨占吞吐）當邊權；用 Kuhn–Munkres（KM）演算法求最大權匹配，複雜度 O(|V|³)。速度預測器是 4 層、hidden size 64×64 的 MLP，輸入含 GPU utilization、SM activity、SM occupancy、獨占執行時間、指派的 SM 百分比；每種 GPU 型號各訓練一個，每型約 2,000 筆資料。排程器每隔固定週期全域重排（testbed 設 15 分鐘）；搬移離線負載時存 checkpoint 再重啟。
  - 限制：每個線上負載最多只配一個離線負載（§8）。

## 3. 實驗環境
- 硬體：
  - Testbed：125 台機器、1,000 張 GPU；每台 8 張 NVIDIA Tesla T4、2 顆 Intel Xeon Platinum、128G 記憶體、100+25G NIC。
  - 生產部署：超過 20,000 張 GPU，異質，含 NVIDIA T4 與 A10。
  - 動機小實驗（圖 4）：NVIDIA T4。
- 軟體：離線負載用 PyTorch v1.8.0＋CUDA 11.1；線上負載為生產服務，使用各種框架與 CUDA driver。編排為 Kubernetes：排程器是 Kubernetes scheduler 的第三方 plugin，另加 Best-Effort GPU DevicePlugin 與 Kubelet／SysMonitor 的控制路徑；容器為 Docker。指標收集用 DCGM、NVML。無 RAN 堆疊。
- 推論工作負載：CompanyX 的真實線上服務與即時請求，模型涵蓋 CNN、GNN、LLM、推薦模型（未列出具體模型名）。模擬時挑三個各部署在數百張 GPU 上的線上服務，依實際 QPS（20 到 190）產生請求。SLO：沒有明訂數值 SLO；只說大多數線上負載的延遲需求超過 100 ms，並以「線上延遲變慢不到 20%（約 10 ms）」為可接受標準。動機小實驗用 VGG16、DenseNet201 的推論。
- 訓練工作負載（離線）：提交時間與長度取自 Microsoft 公開 trace（Jeon et al., ATC 2019），依 virtual cluster ID 切分；模型從 ResNet50、VGG16、DenseNet201、Inception-V3 隨機挑；重複 trace 以填滿 1,000 張 GPU，testbed 版 12 小時內跑完、模擬版 24 小時；離線負載數 1,410 到 7,287 個；批次大小依 xCUDA 的記憶體配額設定。訓練資料集：原文未述（只說資料集放在遠端檔案系統）。
- 負載如何隨時間變化：線上為真實生產請求（testbed）或依實際 QPS 重放（模擬），原文指出線上負載以日為週期、分鐘尺度平滑；離線為 trace 的提交時間。
- 對照基線：Online-only（只跑線上，延遲最佳）、Time-sharing（GPU 驅動預設分時，Gandiva 採用）、PB-time-sharing（優先權分時，AntMan 與 PAI 採用）。三個基線都在模擬器內實作。另有消融版 MuxFlow-S（無動態 SM）、MuxFlow-M（無匹配排程）、MuxFlow-S-M（兩者皆無）。
- 指標與主要結果（數字照原文）：
  - Testbed（1,000 張 T4、12 小時）：線上平均延遲 +16.0%、99 百分位延遲 +15.3%（文中稱不到 20%、即 10 ms）；1.5% 的離線執行被驅逐；最多把 86.42% 的 GPU 資源給離線負載（§7.2；§7 開頭另寫「oversells up to 90.0%」）；GPU utilization 4.0×、SM activity 4.7×、GPU 記憶體 1.5×；12 小時內沒有發生錯誤傳染。
  - 模擬對照：MuxFlow 平均 JCT 改善 1.10–2.24×、oversold GPU 提升 1.08–1.97×，線上變慢不到 20%；Time-sharing 讓線上最多變慢 50%。
  - 生產部署（四週，**不含**動態 SM 配置與匹配排程）：GPU utilization 26%→76%、SM activity 16%→33%、GPU 記憶體 42%→48%；線上平均與 99 百分位延遲增加不到 10 ms；每日出錯裝置比例低於 0.9%（Online-only 為 0.7%）。
  - 動機小實驗（T4，圖 4）：一張 GPU 可多提供最多 62% 算力，同時線上變慢不到 20%。
  - 開銷：剖析每個離線負載 <10 分鐘；每次預測 <1 ms；KM 演算法對數千個負載要跑數分鐘。
- 實測或模擬：三種都有——1,000 GPU testbed 實測、trace 驅動模擬器（與 testbed 差異 <5%，剖析超過 200 次執行）、生產部署數據。與其他系統的比較（§7.3）與消融（§7.4）只在模擬器中做。

## 4. 是否改模型／訓練（標記）
- 標記：【控制訓練執行（暫停／休眠／逐步排程）】【改訓練框架或 runtime】
- 程度說明：
  - 不改模型、不改使用者訓練程式碼的邏輯；改動在「離線容器內的 CUDA driver API 攔截層」xCUDA（攔截近 800 個 CUDA driver API），對離線負載的 kernel launch 做延後、對記憶體配置做配額檢查，並攔截 SIGINT／SIGTERM。原文未給行數。
  - 線上（推論）容器不裝 xCUDA，不改推論端。
  - 離線負載需能 checkpoint／重啟（被驅逐或被重排搬移時），批次大小要配合 40% 的記憶體配額。
  - 叢集層改 Kubernetes：排程 plugin、Best-Effort GPU DevicePlugin、SysMonitor。
  - 訓練與延遲敏感推論共置：是，這正是本文主題（線上推論＋離線訓練／批次推論等）。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中（重現「單卡上的保護機制」）；叢集層的匹配排程在兩張卡上沒有意義，等同不可重現。
- 需要而我們有的：
  - NVIDIA MPS 與 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（A40 可用，且本文刻意不依賴 MIG）。
  - Kubernetes、DCGM／NVML 指標、可自由改訓練程式。
  - 離線模型（ResNet50、VGG16、DenseNet201、Inception-V3）與 Microsoft 公開 trace 均可下載。
- 需要而我們沒有的：
  - xCUDA 與 SysMonitor 的程式碼（未公開）；狀態機門檻與式 (1)(2) 的參數（a_L、a_H、T_SM、PID 增益）原文都沒給數值。
  - 大規模異質叢集（1,000–20,000 張 T4／A10）與真實生產線上負載；速度預測器需要每型 GPU 約 2,000 筆共用剖析資料。
  - 「SM clock 隨負載下降」的現象原文說在推論型 GPU（如 T4）特別明顯；A40 上是否有同樣可用的訊號，原文未述，須自行量測。
- 可行的替代方式與會損失什麼：
  - 算力節流：既然我們可以改訓練程式，可在訓練迴圈（每個 step 或每幾個 step）依 GPU 指標或推論延遲決定休眠／放行，取代 kernel 級攔截；損失是控制粒度從單一 kernel 變成 step，且不再「對使用者透明」。若要 kernel 級，需自寫 LD_PRELOAD 攔截 `cuLaunchKernel` 等 driver API（不必做到 800 個）。
  - 記憶體配額：用框架層的上限（例如 PyTorch 的 per-process memory fraction）取代 driver 層檢查。
  - SysMonitor：用 DCGM exporter 指標＋自寫狀態機，Overlimit 時刪除訓練 pod；門檻要自己調。
  - 動態 SM 百分比：`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 是行程啟動時的環境變數，要改就得重啟訓練行程（搭配 checkpoint）；原文自己也承認「the SM percentage for offline workloads cannot be reduced timely」。
  - 匹配排程：兩張卡、少數負載時可直接枚舉配對，不需要 MLP 預測器；損失是無法驗證其叢集層效益。
- 粗估工作量：約 1–2 週——數天做 MPS 互補百分比＋step 級節流＋驅逐狀態機與門檻調校，再數天接推論負載與量測；若要寫 driver API 攔截層則再加 1–2 週。

## 6. 對我們有用的地方
- 可當「MPS＋離線端節流＋驅逐」這一類做法的代表基線：機制簡單、只需要 MPS，是三篇中唯一不要求 A100／H 系列硬體特性的。
- 可借的機制：(1) 離線負載 SM 百分比與線上 SM 用量互補；(2) 以 SM activity × clock 係數當 GPU 負載、PID 控制放行；(3) 帶指數退避的驅逐狀態機，避免反覆驅逐；(4) 攔截 SIGINT／SIGTERM 並主動釋放 CUDA context，避免 MPS hang 傳染——我們用 Kubernetes 刪 pod 正是送這兩個訊號，這點與我們的平台直接相關。
- 可引的數字：專屬推論 GPU 的低利用率（99% 以上 GPU 的 GPU utilization 與 SM activity 低於 60%）；共用後線上延遲 +16.0%／+15.3%；生產 GPU utilization 26%→76%；傳染型錯誤 99% 來自 SIGINT／SIGTERM。
- 與我們場景的差異：他們的線上負載延遲需求多在 100 ms 以上，所以能接受約 10 ms（<20%）的變慢；若我們的推論是毫秒級週期，這個容忍度不適用。規模上他們靠數千組配對做匹配，我們只有兩張卡。

## 7. 疑點與待確認
- 生產部署結果（§7.5）明寫不含動態 SM 配置與匹配排程：「we concentrate on the results of MuxFlow without the dynamic SM allocation mechanism and the matching-based scheduling」；所以 26%→76% 這組數字只代表「MPS＋兩層保護＋錯誤處理」，兩個效率機制的效果只有模擬與 testbed 佐證。
- 與 Time-sharing、PB-time-sharing 的比較只在自家模擬器內做（基線是模擬器內的實作），不是實機對照。
- 「oversold GPU」上限前後不一致：§7 開頭寫 up to 90.0%，§7.2 寫 up to 86.42%。
- 沒有定義明確的延遲 SLO 與違反率，只報平均與 99 百分位延遲的相對增加；毫秒級 SLO 下是否守得住，原文未述。
- 「動態」SM 配置的更新頻率不清楚：演算法 1 是在排程時對每一對算一次 SM 百分比；執行中是否會隨線上負載變化而重設、如何重設（環境變數需重啟行程），原文未述。
- 所有門檻與控制參數皆為經驗值且未公開；xCUDA 延後 kernel 的具體方式（睡多久、以什麼週期判斷）原文未述。
- 線上負載用的具體模型、請求分布、訓練資料集均未公開；單位以 CompanyX 匿名。
- 是否有後續正式會議版本、內容是否有更新：原文未述，待確認。
