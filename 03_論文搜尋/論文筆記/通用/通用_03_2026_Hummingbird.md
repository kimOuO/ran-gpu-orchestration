# Hummingbird（2026 arXiv）

## 0. 基本資料
- 完整標題：Hummingbird: SLO-Oriented GPU Preemption at Microsecond-scale
- 作者／單位：Tiancheng Hu、Chenxi Wang、Ting Cao、Jin Qin、Lei Chen、Xinyu Xiao、Junhao Hu、Hongliang Tian、Shoumeng Yan、Huimin Cui、Quan Chen、Tao Xie（北京大學 SCS／Key Lab of HCST、中國科學院大學、清華大學 AIR、華中科技大學、Ant Group、上海交通大學）
- 發表：arXiv 2601.04071（讀的是 v2，2026-02-10；首版 2026-01）；https://arxiv.org/abs/2601.04071 。原文未見會議資訊。
- 程式碼是否公開：未見。原文沒有 repo 連結或 artifact 說明；做過一次網路搜尋也沒找到官方 repo。原文提到的相依元件：NEUTRINO 的 probe engine [59]、「open-source HUVM [49] driver stack」。
- 核對程度：✓ 讀過全文（第 1–8 節＋Supplementary Materials A.1／A.2／B；參考文獻略過）。Figure 1、5、10–14 為圖，只讀到圖說與內文引用的數字。讀取來源：本機 arXiv PDF 轉文字（scratchpad/llm/raw/2601.04071.txt，表格以 txt/2601.04071.txt 核對）。

## 1. 提出的問題
作者把 GPU 共用分成空間共用（multi-streams、MPS、MIG、Orion、LithOS）與時間共用（REEF、TGS 等），認為兩類都無法同時守住高優先工作的 SLO 並把利用率拉高。空間共用的問題是干擾：NVIDIA GPU 不開放細粒度排程與資源隔離，L2 cache、HBM 頻寬、PCIe 頻寬都不受使用者控制；MIG 能隔離但不能動態重切；LithOS／Green Context 能控制 TPC 級算力，但 HBM 頻寬與 L2 cache 干擾仍在。時間共用（REEF）較能守延遲，但 (1) NVIDIA GPU 不支援主動搶占，高優先工作得等執行中的低優先 kernel 跑完（Llama-8B 在 A100 上的 kernel 執行時間從 5 µs 到 7.49 ms）；(2) 低優先工作被頻繁搶占、驅逐、重送，同步與重啟開銷大，也用不到高優先工作執行中的微小空檔。
- 引文（Sec. 1）："Second, since the NVIDIA GPU does not support proactive preemption [77], the high-priority tasks have to wait for the completion of any running low-priority kernels, which could last many milliseconds and violate SLO."
- 引文（Sec. 3）："In our experiments, 23.4% of low-priority task computations are wasted due to kernel eviction and relaunch."

## 2. 方法
- 核心想法：把低優先工作的每個 kernel 依 thread block 切成執行時間在微秒級的「split-kernel」，一次只讓一個 split-kernel 待在 GPU 裝置佇列，於是高優先 kernel 到來時最多等一個 split-kernel。再偵測高優先工作留下的 GPU「bubble」（空檔）——小 bubble（數百微秒到數毫秒）塞 split-kernel，大 bubble（數十毫秒到秒）則把 split-kernel 合併回原 kernel 以降低開銷。另有一套 NVLink 擴充的記憶體管理，讓低優先工作的資料被換出到相鄰 GPU 的記憶體。
- 決策變數：每個低優先 kernel 的切分大小（每個 split-kernel 的 block 數）；何時送低優先 kernel、何時停送；何時合併（consolidate）；記憶體不足時換出哪個工作的頁、換到哪張 GPU 或 DRAM。沒有份額、放置、准入決策；多個低優先工作以 round-robin 服務。
- 決策訊號：
  - 線上輕量剖析（`cudaEvent` 量 kernel 執行時間＋CUDA API 取硬體特性與 kernel occupancy），每個工作約數秒；結果寫成 splitting logs。
  - 執行期：高優先 kernel 佇列是否為空；host 端 API 模式提示（hint）；裝置佇列的定期掃描；請求間隔預測器（原文引 [2] N-BEATS）用於決定合併。
  - NVLink 延遲探測（ping-like）得到的壅塞分數。
- GPU 共用的底層手段：自家 runtime（時間共用＋block 級切片），不是 MPS／MIG。
  - 攔截低層 CUDA Driver API（不需改應用程式）：把 `cuLaunchKernel`、`cuMemAlloc` 等導向自訂 wrapper。攔截是否用 LD_PRELOAD，原文未述。
  - PTX 轉換：hook `cuModuleLoad`、`cuModuleGetFunction`，把 GPU binary（ELF／FatBinary）objdump 出 PTX；在 kernel 參數列加 offset 參數（如 Listing 1 的 `mulmat_param_offset_x／y／z`），插入 `ld.param` 載入並用 `add` 指令把原生 blockIdx（PTX 中的 `ctaid`）加上 offset；再用 `ptxas` 等組譯器轉回機器碼。建立在 NEUTRINO 的 probe engine 上。
  - 封閉函式庫（cuBLAS、cuDNN）拿不到 PTX：大多換成 CUTLASS。
  - 記憶體：建立在 HUVM（NVIDIA UVM 驅動的衍生版）之上，以 2 MB chunk 管理；高優先工作的記憶體用 `cuMemAdvise` 的 `CU_MEM_ADVISE_SET_PREFERRED_LOCATION` 釘在本地 GPU；並修改 HUVM 驅動的頁驅逐策略。
- 演算法要點：
  - 最佳切分大小（Sec. 4.2）兩步：先算 N_block = N_SM · o · SM_MAX_THREADS ÷ THREADS_PER_BLOCK（o 為 kernel occupancy），即剛好填滿 SM 的 block 數；再從這個數往下減 block 並觀察執行時間，若變短表示 kernel 受記憶體頻寬限制，持續減到時間穩定為止。
  - 依據的觀察：A100 上各類 AI 負載（CNN、LLM、MLLM；推論、微調、訓練）99.999% 的 thread block 在 400 µs 內執行完（Figure 3(b) 各類別為 80～390 µs），所以可把 kernel 執行時間壓在 400 µs 內；split-kernel 平均執行時間 77 µs。
  - 排程（Algorithm 1）：高優先佇列非空 → 設搶占旗標、停送新的低優先 kernel、送高優先 kernel。否則偵測 bubble；有 bubble 且為大 bubble 則合併；先 `GPU_sync()` 等高優先 kernel 跑完，清旗標，再起一個非同步執行緒以 kernel-tick 策略送低優先 kernel，旗標一設就退出。
  - 小 bubble 偵測（hint-based）：各框架的 bubble 有固定 API 模式，例如 LLM 推論每次迭代的 `cudaMemcpyAsync` 接 `cudaStreamSynchronize`、pipeline parallelism 的 `ncclSend/Recv`。Hummingbird 在 host 發出前用輕量 `cudaEvent` 插入 start／end 標記事件。另有自動工具從 Nsight Systems trace 找模式（補充材料 A.2：先篩「硬體利用率為零但 host 端在做事」的區間，再實際塞低優先 kernel 驗證，搶占延遲劣化超過 1% 就判為誤報）。
  - 大 bubble 偵測：定期掃裝置佇列，超過門檻時間沒有高優先 kernel 就判定；門檻設在各高優先工作／框架觀察到的小 bubble 長度之上（具體數值原文未述）。
  - kernel-tick：裝置佇列最多一個 kernel。不在每個 kernel 後同步（同步 API 約 5 µs，再加 6–7 µs 的 launch 延遲），而是依「kernel 執行時間 − launch 開銷」算出發送間隔，在前一個快結束時送下一個。
  - 不切的情況：跨 block 同步（`grid_group::sync()`）或 persistent kernel；CUDA graph 則攔截建圖 API 切成子圖（子圖執行不超過 400 µs）。
  - 記憶體管理（Sec. 4.4、補充 B）：三層——本地 HBM、NVLink 相連 GPU 的 HBM、DRAM。記憶體滿時只驅逐低優先工作的頁；全域監控器週期性（10 ms–100 ms）在 GPU 對之間傳固定大小探測封包（例 4 MB），壅塞分數＝T_curr／T_base（例如 >1.5 表示嚴重競爭），優先換到壅塞低的 GPU；NVLink 記憶體用盡或沒有 NVLink 時退回 DRAM。

## 3. 實驗環境
- 硬體：
  - 單卡實驗：一台 8×A100（80 GB HBM，SXM4）、2 顆 Xeon 8358P（共 64 核）、1 TB 主機記憶體；關閉 GPU 的 DVFS 以降低延遲抖動。
  - 多卡實驗：AWS EC2 兩台 p4de.24xlarge，共 16 張 A100 80 GB；節點內 600 GB/s NVLink 3.0，節點間 400 Gbps Ethernet。（Sec. 1 另寫「two NVIDIA DGX A100 640GB servers」。）
  - 泛化實驗：L40s、H100（各一組 Llama-8B＋Mistral-7B）。
- 軟體：Ubuntu 22.04、CUDA 12.6；推論用 llama.cpp（8-bit 量化），訓練用 PyTorch；Hummingbird 本體約 8000 行 C++／CUDA。編排（Kubernetes 等）原文未述。
- 推論工作負載：
  - 高優先：Llama-8B（LMA）、Yi-34B（Yi），llama.cpp serving 模式，請求取自 BurstGPT 真實 trace。SLO＝單獨執行時的 P99 TTFT 與 P99 TPOT；SLO attainment＝達標請求比例。Llama-8B／Mistral-7B 每 token 延遲約 10 ms。
  - 低優先（離線批次推論）：Mistral-7B（MIST）、DeepSeekMoE-16B（DS），batch size 32；動機實驗用 ShareGPT 對話摘要。
- 訓練工作負載（低優先）：ResNet-101（RN，CNN 訓練，batch 64）、GPT-2 124M（GPT2，LLM 訓練，batch 16；有長達數十毫秒的 kernel）。資料集原文未述。Table 1：RN 的 SM active 88.8%、頻寬利用 16.4%、記憶體 12.7%；GPT2 為 91.2%、18.4%、12.4%。多卡實驗的低優先為 GPT-2 的 DDP 訓練。Figure 3(b) 另出現 LLM_Finetune 類別（316 µs），但評估表中沒有微調工作。
- 負載如何隨時間變化：BurstGPT trace（真實 GPT 服務 trace；原文稱大 bubble 在該 trace 中佔最多 23.6% GPU 時間）。無日週期設計。
- 對照基線：REEF（時間共用，裝置佇列容量 4；因 NVIDIA 閉源，是等 kernel 跑完的版本，文中稱 REEF-N）、Orion（高優先放最高優先 CUDA stream、低優先放預設 stream）、LithOS（未開源，作者自行重建：libsmctrl 做動態 TPC 映射＋開源 kernel 上的 kernel atomization＋TPC stealing）；記憶體密集場景加上 HUVM；另有 Exclusive（高優先獨占）。
- 指標與主要結果（數字照原文）：
  - 八種組合（LMA／Yi × MIST／DS／RN／GPT2）：Hummingbird 的 SLO attainment 在所有情境接近 99%；平均比 LithOS 高 5.6×、比 REEF 高 3.0×。Orion 沒有一組超過 22.8%，低優先為訓練時不超過 10%。REEF 在 Llama-8B＋GPT 訓練時掉到 14.9% 以下。
  - 最大搶占延遲壓在 400 µs；平均搶占延遲 121～165 µs（Sec. 4.3.1 另寫平均 139 µs），比 REEF 快 4.3×～6.6×；高優先工作變慢 <1%。
  - 低優先吞吐：平均比 REEF 高 1.9×（高優先為 Yi-34B 時 2.5×）；GPU 利用率 Hummingbird 82%、REEF 67%。Orion／LithOS 吞吐更高但 SLO 差。
  - Figure 1（利用率, SLO attainment）：Exclusive (33%, 99%)、Hummingbird (82%, 98.4%)、REEF (67%, 72.3%)、LithOS (92%, 31%)、Orion (95%, 12.5%)、MPS (98%, 2.5%)、Multi-streams (99%, 7.2%)、MIG (87%, 0.1%)。
  - 拆解（Llama-8B＋Mistral-7B）：P99 TPOT——REEF 12.5 ms、加切片後 10.9 ms、獨占 10.6 ms。切片先讓低優先吞吐降 37%；合併把吞吐拉高 1.5×；kernel-tick 再提高 1.43×；相較不切不同步的原始實作只慢 1.3%。合併對整體搶占延遲的影響 <0.7%。
  - 記憶體密集（Llama-8B／Yi-34B 高優先＋Llama-70B 低優先，需約 90 GB／115 GB，約 13%／47% 低優先記憶體被換出）：Orion／LithOS 的 SLO attainment 最高 12%；Hummingbird 比 REEF（＋HUVM）高 5.6×、劣化 <3%；低優先吞吐高 4.2×。
  - 多卡（Llama-405B，節點內 tensor parallelism＋節點間 pipeline parallelism；低優先 GPT-2 DDP 訓練）：SLO attainment 比 REEF 高 9.7×，低優先吞吐高 3.3×。
  - L40s／H100：P99 TPOT 比 Orion 與 REEF 低「39.0%, 31% and 13.3%」（原文如此，對應關係不清）；低優先吞吐比 REEF 高 1.25×。
  - 小 bubble 佔比：Llama-8B、DeepSeek-16B 推論超過 15% GPU 時間；Llama-70B（TP）、GPT-oss-120B（EP）超過 24%。
- 實測或模擬：實測。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】（對使用者程式）；系統本身屬【改訓練框架或 runtime】中的 runtime 層，記憶體管理部分還動到驅動層（HUVM／UVM 驅動）。
- 程度說明：
  - 排程與切片：攔截 CUDA Driver API 並在執行期改寫低優先 kernel 的 PTX，作者稱「without requiring application modifications」；但也寫「integrate Hummingbird to the real-world frameworks like PyTorch」，整合時動了框架多少，原文未述。
  - 小 bubble 偵測要在 host 端 API 模式前後插入 `cudaEvent` 標記；標記是由攔截層自動插入還是要逐框架設定，原文只說模式可用自動工具從 Nsight Systems trace 找出，並需經驗證階段。這表示每種「高優先工作×框架」要先做一次模式發現。
  - 記憶體管理：改 HUVM 驅動的驅逐策略（round-robin 改成壅塞感知）、加背景監控 daemon。
  - 有實測「高優先推論＋低優先訓練」同卡：LMA／Yi × RN／GPT2 四組，以及多卡的 Llama-405B＋GPT-2 DDP。高優先一律是 LLM 推論。
  - 改動量：本體約 8000 行 C++／CUDA。

## 5. 在我們環境重現的難度（只看資源）
- 評級：高
- 需要而我們有的：單卡主實驗只需一張 GPU（作者也在非 A100 的 L40s 上跑過，並稱「requires no hardware-specific instructions」）；llama.cpp、PyTorch、Llama-8B／Mistral-7B 等公開模型與 BurstGPT／ShareGPT 公開資料；A40 46 GB 放得下 Llama-8B（8-bit）＋ResNet-101 或 GPT-2 124M 訓練（Table 1 的記憶體佔比是以 80 GB 計，各約 12%）。
- 需要而我們沒有的：
  - 程式碼未見公開：kernel splitter、PTX 轉換、runtime scheduler、bubble 偵測、kernel-tick 都要自己做。
  - 記憶體管理部分：需要 NVLink 相連的多張 GPU 與改過的 UVM 驅動（HUVM）。我們的兩張 A40 是直通，是否有 NVLink 橋接、能否換驅動，需另查；原文說沒有 NVLink 時退回 DRAM。
  - 多卡分散式實驗：16 張 A100（兩台 p4de.24xlarge）、Llama-405B——我們沒有。
  - Yi-34B 高優先（記憶體佔 80 GB 的 44.3%，約 35 GB）在 A40 上與低優先工作同卡會很緊。
- 可行的替代方式與會損失什麼：
  - 用 Tally（ASPLOS '25，程式碼公開，同樣是 PTX 層的 block 級切片／搶占）代替 Hummingbird 的切片機制。會損失：小 bubble 的 hint 偵測、大 bubble 合併、kernel-tick，以及記憶體管理。
  - 自己重寫最小版：只做 `cuLaunchKernel` 攔截＋blockIdx offset 切片＋「裝置佇列最多一個」的排程，不做 bubble 偵測與記憶體管理。會損失低優先吞吐的那部分增益（原文拆解：只切片時低優先吞吐先降 37%）。
  - 只借概念不借實作：在應用層把訓練切成短步驟並於推論空檔執行——粒度會從微秒退到毫秒以上，無法對照論文數字。
- 粗估工作量：最小版重寫（攔截＋PTX offset 注入＋排程）估 4–8 週，且要處理 cuDNN／cuBLAS 換 CUTLASS；完整重現（含 bubble 偵測、kernel-tick、HUVM 記憶體管理）以我們的資源估計數月，多卡部分不可行。若改用 Tally 當替身，工作量見 Tally 筆記。

## 6. 對我們有用的地方
- 可引的數字：「thread block 99.999% 在 400 µs 內」與「kernel 可長達數毫秒到數十毫秒」的對比，是 block 級搶占可行性的量化依據；REEF 式驅逐／重送浪費 23.4% 低優先計算、佇列長度上限 4 的同步開銷佔 6.8% GPU 週期。
- Figure 1 把 MPS、MIG、multi-streams、Orion、LithOS、REEF 放在同一張（利用率, SLO attainment）圖上，其中 MPS 為 (98%, 2.5%)；可當作「MPS 下高優先推論＋低優先工作」在 LLM 場景的參考點，並和我們在 A40 上用 MPS 的量測對照（負載不同，不能直接比數值）。
- 「bubble」的分類（請求間的大空檔 vs 單一請求內的小空檔）對我們的週期性推論有啟發：我們的推論若是固定週期，大 bubble 的位置可預期，合併／拆分的時機可以用週期直接算，不必用預測器。
- 與我們場景的差異：高優先一律是 LLM 推論（每 token 約 10 ms、請求數百毫秒到數秒），SLO 以獨占 P99 定義；我們的波束預測／通道估測是單次前向的小模型、期限是絕對毫秒值。低優先訓練只有 ResNet-101 與 GPT-2 124M 兩種。

## 7. 疑點與待確認
- 倍數不一致：摘要與 Sec. 1 寫「9.7× and 3.5×」（對空間共用／時間共用）與低優先吞吐「2.4×」；Sec. 6 單卡結果是對 LithOS 5.6×、對 REEF 3.0×、吞吐 1.9×（Yi 時 2.5×）；9.7× 在 Sec. 6.3 是多卡場景「對 REEF」的數字。引用時要註明出處段落。
- 以「獨占執行的 P99」當 SLO，獨占本身的 attainment 就是 99%；任何一點額外延遲都會讓 attainment 大幅下降，所以基線的 attainment（如 MPS 2.5%、MIG 0.1%）不代表絕對延遲差很多。換成寬鬆的絕對期限，差距會不同——原文未提供絕對延遲分布（只有 Figure 12／14 的 P99 TPOT）。
- LithOS 基線是作者自行重建的，非原作者實作；Orion、REEF 的設定「same as in their original papers」。
- 訓練工作的資料集、訓練吞吐的絕對值、訓練被切片後的收斂／正確性驗證，原文未述（只報正規化吞吐）。
- 大 bubble 判定門檻的具體數值、請求間隔預測器的準確度，原文未述。
- 小 bubble 的 hint 模式是針對 LLM 服務框架歸納的（補充 Table 2／3）；對非 LLM 的高優先推論（單次前向、無逐 token 的 D2H 同步）是否還有可用的小 bubble，原文未述。
- 評估節的小節編號錯置（「6.1 Single GPU Performance」「6.2 Memory-intensive Cases」「6.3 Performance Drill Down」，但 Sec. 6 開頭的對應寫法不一致）；Sec. 1 稱多卡用「two NVIDIA DGX A100 640GB servers」，Sec. 6.3 稱 AWS p4de.24xlarge。
- A40 上 block 執行時間的分布是否同樣落在 400 µs 內，需自行量測（原文只給 A100 的 CDF）。
