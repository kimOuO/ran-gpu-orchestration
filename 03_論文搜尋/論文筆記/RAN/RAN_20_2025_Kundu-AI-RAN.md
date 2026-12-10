# Kundu-AI-RAN（2025 arXiv／IEEE Communications Magazine）

## 0. 基本資料
- 完整標題：AI-RAN: Transforming RAN with AI-driven Computing Infrastructure
- 作者／單位：Lopamudra Kundu、Xingqin Lin、Rajesh Gadiyar、Jean-Francois Lacasse、Shuvo Chowdhury（NVIDIA）
- 發表：arXiv 2501.09007（2025-01；讀到的版本頁首註記 "This work has been submitted to the IEEE for possible publication"）；https://arxiv.org/abs/2501.09007 。期刊版資訊原文 PDF 未載；據 C2AIR（arXiv 2611.08739）的參考文獻 [1]，刊於 IEEE Commun. Mag., vol. 64, no. 1, pp. 168–174, 2026（未親自核對期刊頁面）。
- 程式碼是否公開：未見（概念驗證基於 NVIDIA Aerial 等產品）
- 核對程度：✓ 讀過全文（7 頁，雜誌型文章）；讀取來源 https://arxiv.org/pdf/2501.09007 （PDF 轉文字；Fig. 5 的 GPU 利用率曲線讀不到，只讀內文敘述）

## 1. 提出的問題
傳統 RAN 是專用基礎設施（ASIC 做基頻、多核 CPU 做上層），撐不起多樣的 AI-RAN 用途，且資產利用率低。把 RAN 功能與 AI 負載（尤其生成式 AI／LLM）放在同一個邊緣加速運算平台，可同時提升網路效能與資產利用率。作者認為既有文獻缺一個統整 AI 在 RAN 中各種用法的框架，因此提出三分法、需求與使能技術、參考架構與一個概念驗證。
- 引文（Sec. I）："Albeit the growing momentum of AI-RAN, the existing body of works lacks a unified framework for encompassing the diverse usages of AI in RAN."
- 引文（Sec. II）："Enhancing computing resource sharing between RAN network functions (NFs) and AI applications is the crux of sustainable, cost-effective and efficient AI-RAN realization in the telecommunication network."

## 2. 方法
- 核心想法：這是願景／架構文章，沒有排程演算法。三種形態：AI-for-RAN（用 AI 提升 RAN，例：通道估測、波束成形、MCS 選擇、排程、移動管理）、AI-on-RAN（RAN 基礎設施上承載 AI 應用，AIaaS）、AI-and-RAN（RAN 與 AI 共用運算資源）。四項需求與使能：加速運算基礎設施、軟體定義雲原生設計、通訊與運算資源的聯合編排、原生 AI 支援（含網路數位分身）。
- 決策變數：原文未述具體演算法。描述性地說編排器要決定某服務或負載在哪裡執行、動態擴縮；多租戶可以是時間上或空間上的切分："This multi-tenancy can be either in time or in space: dividing the resources based on time of the day, or based on percentage of compute."（Sec. V）
- 決策訊號：原文只概述為當前網路流量、使用者需求與 SLA。
- GPU 共用的底層手段：MIG。概念驗證中把 GPU 1 切成兩個實例——RAN 最多 40%、AI 60%。
- 演算法要點：無。軟體堆疊（Fig. 3）：Kubernetes 作雲 OS；CUDA、DOCA；RAN 側由 SMO 編排 DU／CU／CN；AI 側由 API cluster agent 管理（NeMo、NIM）；上層 E2E orchestrator 同時與 RAN SMO、API cluster agent 協作，"orchestrate RAN workload and AI inferencing requests on the same shared hardware"。

## 3. 實驗環境
- 硬體：NVIDIA MGX Grace-Hopper GH200 伺服器，2 張 GPU；5G gNB 4T4R、100 MHz、30 kHz SCS。RU 與 UE 的具體型號原文未述。
- 軟體：NVIDIA Aerial（5G RAN）；LLM 聊天機器人／數位人（含語音轉碼、影像渲染、串流）；Kubernetes 架構上有提，概念驗證是否用到原文未明述。
- 推論工作負載：LLM（"trained on customer or telco specific data"），模型名稱、請求率、SLO 原文未述。
- 訓練工作負載：無。
- 負載如何隨時間變化：原文未述。
- 對照基線：只跑 RAN（GPU 利用率峰值 40%）vs RAN＋AI 同時跑。
- 指標與主要結果（照原文）：RAN-only 時 "would peak at 40% GPU usage, leaving 60% underutilized"；合併後利用率提高（Fig. 5，無數值表）。另引述業界案例：Aarna AMCOP 把硬體利用率 "from an average 30%-40% (running only RAN workload) to nearly 100%"。原文稱 LLM "runs without affecting the RAN workload"，但沒有給 RAN 側的量測數據。
- 實測或模擬：實機概念驗證（僅 GPU 利用率曲線，無延遲或吞吐數據）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：MIG 靜態切分，RAN 與 AI 各跑各的實例。

## 5. 在我們環境重現的難度（只看資源）
- 評級：不可行（原樣）；替代版為中
- 需要而我們有的：2 張 GPU、Kubernetes、可下載的 LLM。
- 需要而我們沒有的：MIG（A40 不支援）、NVIDIA Aerial 與 GH200、O-RU／UE／無線電硬體、RAN 堆疊。
- 可行的替代方式與會損失什麼：用 MPS 把一張 A40 以 40%／60% 執行緒比例切給「模擬的 RAN 側負載（例如我們的通道估測／波束預測推論，按 slot 週期送）」與 LLM 推論，量雙方利用率與延遲。損失：沒有真的 L1 基頻處理與空口，MPS 也沒有 MIG 的記憶體／故障隔離；結果只能說明「共用下的利用率提升」這個定性結論。
- 粗估工作量：替代版 3–5 天。原文結果只是一張利用率圖，重現的研究價值有限。

## 6. 對我們有用的地方
- AI-for-RAN／AI-on-RAN／AI-and-RAN 的標準三分法出處，幾乎所有後續 AI-RAN 編排論文都引這篇；我們的設定（RAN 用的 AI 模型自己的訓練與推論共用 GPU）可以用這個詞彙定位為「AI-for-RAN 模型在 AI-and-RAN 基礎設施上的生命週期」。
- 可引的需求陳述：邊緣需要線上訓練與推論（見第 7 節 (e) 的原句）。
- 可引的數字：RAN-only GPU 利用率峰值 40%（單一概念驗證）、業界案例 30%–40%。
- 「時間切分或空間切分」兩種多租戶方式的說法，可對應我們的分時 vs MPS 份額。
- 差異：AI 負載是 LLM 推論；無訓練共存、無排程方法、無延遲數據。

## 7. 疑點與待確認
- (a) 概念驗證中共存的是 5G RAN L1 負載（Aerial）＋LLM 推論。訓練／重訓不是被排程的對象。
- (b) RAN 被要求維持電信級效能（"without compromising carrier-grade performance"），但文中沒有把 RAN 用 AI 模型的推論列為獨立的有期限負載；AI-for-RAN 只在用途分類中列舉（通道估測、波束成形等）。
- (c) 資源模型＝GPU＋MIG 硬切分；無決策方法。
- (e) 有一句把邊緣的線上訓練與推論列為基礎設施需求（不是寫成未解問題，但直接相關），出自 Sec. III「Accelerated computing infrastructure」段：
  - "AI-RAN requires general-purpose, software-defined hardware accelerators such as GPUs for handling intensive workloads including not only RAN compute but also AI model training and inference. The infrastructure must be optimized for both training AI models and deploying them for inference at the edge. Offline training of large AI models may happen in the cloud, while online training and inference need to occur in realtime at the edge nodes with integrated computing capabilities."
  未來工作（Sec. VI）談的是編排整體，未特指訓練與推論共存：
  - "Future research should focus on designing AI-driven, closed-loop orchestration frameworks that seamlessly manage compute and communication resources. These frameworks must account for latency, reliability, and energy constraints, while providing on-demand resource allocation for both RAN and AI workloads."
  - "AI-RAN architectures and frameworks are still in their early developmental stages."
  另 Sec. III「Native AI support」主張用網路數位分身當訓練沙盒："The NDT provides a virtual sandbox for training AI models without the risk of disrupting live AI-RAN network operations."——這裡的「不干擾」指的是功能風險，不是 GPU 資源競爭。
- 「40%／60%」如何對應到實際的 MIG profile（MIG 只有離散 profile）原文未述。
- 作者皆為 NVIDIA 員工，文章帶產品立場；LLM「不影響 RAN」的說法沒有數據支撐。
