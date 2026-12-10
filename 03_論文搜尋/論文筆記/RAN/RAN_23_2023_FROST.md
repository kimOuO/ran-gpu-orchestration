# FROST（2023 arXiv）

## 0. 基本資料
- 完整標題：FROST: Towards Energy-efficient AI-on-5G Platforms - A GPU Power Capping Evaluation
- 作者／單位：Ioannis Mavromatis、Pietro Carnelli、Aftab Khan（Toshiba Europe, Bristol Research & Innovation Laboratory）；Stefano De Feo、Robert J. Piechocki（University of Bristol）
- 發表：arXiv 2310.11131v1，2023-10-17（cs.LG）；https://arxiv.org/abs/2310.11131 。正式會議資訊 PDF 未載。
- 程式碼是否公開：是，github.com/stefanodefeo/SustainableML （原文 Sec. I）
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2310.11131 （PDF 轉文字；Fig. 2–6 只讀內文敘述）
- 來源：指派清單外，依規格第 5 條補搜加寫（搜尋關鍵字：O-RAN AI/ML workflow training host inference host resource）。與「訓練與推論共用 GPU」的關係是間接的——它是 O-RAN ML 管線上的 GPU 功耗上限研究，但對 O-RAN 規格中「線上微調在推論主機上做」有明確敘述，故收錄。

## 1. 提出的問題
RAN 佔 5G 系統 73% 的能耗，O-RAN 用 ML 閉迴路來省能，但 ML 本身的耗能常被忽略：高階 GPU 動輒 300 W 以上、整機 1000 W 以上，訓練管線、持續推論與線上重訓會抵銷 ML 帶來的節能。量化、剪枝等節能手法又常犧牲精度，而 O-RAN 規格要求模型的精度、可靠度與時效。作者提出以 GPU 功耗上限（power capping）在不改模型精度的前提下省能。
- 引文（Sec. II-B）："Unfortunately, the ML training pipeline, continuous inference, and online retraining can greatly increase power consumption in an ORAN system and diminish the improvements shown in works like [9], [10]."
- 引文（Sec. I）："In O-RAN literature, energy reductions are a priority, but the power consumed by the ML models is often overlooked."

## 2. 方法
- 核心想法：FROST（Flexible Reconfiguration method with Online System Tuning）是與 ML 管線並行的微服務：一面以軟體介面量測 CPU／GPU／DRAM 功耗，一面在新模型進來時短暫試跑多個功耗上限檔位，擬合能耗曲線後選出使「能量×延遲^m」最小的上限並套用。
- 決策變數：GPU 功耗上限（TDP 的 30%–100%，每 10% 一檔，共 8 檔；細粒度實驗為 1% 一檔）。
- 決策訊號：每檔 30 s 的試跑量測（每樣本能耗）；SMO 經 A1 下發的能耗／QoS 政策（決定 ED^mP 的指數 m）。
- GPU 共用的底層手段：無共用。手段是 NVML 的功耗上限；量測用 NVML（GPU）與 Intel RAPL（CPU），DRAM 以公式估計（P_DRAM = N_DIMM × 3/8 × S_DIMM）。
- 演算法要點：
  - 訓練／推論能耗＝功率對時間積分減去閒置能耗；加上 8 次試跑的開銷。
  - 擬合函數 F(x) = a·e^{bx−c} + d·σ(ex−f) + g，均方誤差 <5% 視為擬合良好；以 downhill simplex 找最小值。
  - 指標 ED^mP：m 小偏省能、m 大偏省時間；作者認為 ED²P 是折衷點。

## 3. 實驗環境
- 硬體：setup 1＝Intel i7-8700K、64 GB、RTX 3080；setup 2＝Intel i9-11900KF、128 GB、RTX 3090。各一張 GPU。無無線電、無 RAN 堆疊。
- 軟體：未明述框架版本（提及 TensorFlow／PyTorch 相容性）；CUDA 12.0／12.1。無 Kubernetes。
- 推論工作負載：16 個 CNN 在 CIFAR-10 的 50k 樣本上推論（用於開銷比較）；無請求率與 SLO。
- 訓練工作負載：16 個 CNN（SimpleDLA、DPN-92、DenseNet-121、EfficientNet-B0、GoogLeNet、LeNet、MobileNet、MobileNetV2、PNASNet、PreActResNet-18、RegNetX-200MF、ResNet-18、ResNeXt-29、SENet-18、ShuffleNetV2、VGG-16）在 CIFAR-10 訓練 100 epoch；batch 128、lr 0.001、Adam。原文自承 CIFAR-10 與 O-RAN 無直接關係。
- 負載如何隨時間變化：無。
- 對照基線：功耗上限 100%（預設）；量測工具開銷對比 CodeCarbon、Eco2AI。
- 指標與主要結果（照原文）：
  - 平均省能 26.4%（setup 1）、17.7%（setup 2）；訓練時間增加 6.9%、5.5%（ED²P）。
  - 能耗與訓練時間高度線性相關（r=0.999）；精度與能耗相關性低（r=0.34）。
  - GPU 功率超過約 300 W 後利用率不再上升（已近 100%）。
  - 各模型最佳上限不同（MobileNet、DenseNet 為 60%，EfficientNet 為 40%）；低於 30%–40% 時能耗與時間急遽上升。
- 實測或模擬：實測（單機單卡，非 RAN 環境）。

## 4. 是否改模型／訓練（標記）
- 標記：【不改】
- 程度說明：只改硬體功耗上限，模型與訓練程式不動，精度不變；代價是訓練時間略增。

## 5. 在我們環境重現的難度（只看資源）
- 評級：低
- 需要而我們有的：A40 可用 `nvidia-smi -pl` 設功耗上限（需確認直通環境下的權限與 A40 的可調範圍）；NVML 量測；CIFAR-10 與 16 個 CNN 皆公開；程式碼公開；也可直接換成我們的波束預測 CNN 與通道估測 Transformer。
- 需要而我們沒有的：無關鍵缺項。RAPL 在虛擬化環境可能讀不到（只影響 CPU 能耗部分）。
- 可行的替代方式與會損失什麼：直接照做；A40 與 RTX 3080／3090 架構同代但功耗曲線不同，最佳上限需重測。
- 粗估工作量：2–3 天。

## 6. 對我們有用的地方
- 提供一句可引的規格轉述，說明 O-RAN 的線上微調預設就在推論主機上做（見第 7 節 (e)），這直接支撐「訓練與推論共用同一台邊緣主機的 GPU」是規格預期的部署形態。
- 功耗上限是一個不需 MIG、A40 上可用的旋鈕，可視為與 MPS 份額正交的「降低訓練對推論干擾／能耗」手段；可考慮作為延伸實驗的變因。
- 「能耗與訓練時間線性相關」可用來在缺功率計時以時間代理能耗。
- 差異：沒有任何共用或干擾量測；模型與資料集與 RAN 無關。

## 7. 疑點與待確認
- (a) 沒有共存實驗：訓練與推論分開量測，各自獨占 GPU。訓練不是被排程、准入或延後的對象。
- (b) 推論沒有期限；只說 O-RAN 要求 "accuracy, reliability, and timeliness"，並以 ED^mP 的指數反映延遲容忍度。
- (c) 資源模型＝單張 GPU 的功耗上限；決策＝試跑剖析＋曲線擬合。
- (e) 沒有把「共用邊緣 GPU 上的共存」寫成未解問題。但 Sec. II-B 有兩句對 O-RAN AI/ML 工作流的敘述與我們的前提直接相關，照錄：
  - "After deployment, they are continuously monitored and, if required, are fine-tuning online [15]. Fine-tuning is usually performed at the inference hosts (based on the hardware availability)."（[15] 為 O-RAN WG2 AI/ML Workflow Description and Requirements；此為 FROST 作者的轉述，引用時宜回查規格原文）
  - "Unfortunately, the ML training pipeline, continuous inference, and online retraining can greatly increase power consumption in an ORAN system"
- 試跑 8 檔 × 30 s 的開銷在短訓練作業中占比不小；原文公式有計入但未單獨報告。
- 26.4% 是 16 個模型的平均，個別模型差異大（LeNet 無變化）。
- 與「AI-on-5G platform」標題相比，實驗完全不涉及 5G 平台。
