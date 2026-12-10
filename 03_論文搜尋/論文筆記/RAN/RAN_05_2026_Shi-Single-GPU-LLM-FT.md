# Shi-Single-GPU-LLM-FT（2026 arXiv）

## 0. 基本資料
- 完整標題：Edge-Deployable LLM Fine-Tuning on a Single GPU for Telecom Network Troubleshooting
- 作者／單位：Chenhua Shi*、Bhavika Jalli*、John Zou*、Gregor Macdonald、Wanlu Lei、Mridul Jain、Joji Philip（Ericsson；*同等貢獻）
- 發表：arXiv 2607.02523v1（cs.DC）；https://arxiv.org/abs/2607.02523 。PDF 首頁戳記日期為 "6 May 2026"，與編號 2607（2026-07）不一致，檔名暫依編號取 2026-07，待主持人核對。未見會議資訊。
- 程式碼是否公開：未見（使用開源 Unsloth 框架；資料集引自作者前作 arXiv 2509.25736，是否公開原文未述）
- 核對程度：✓ 讀過全文（6 頁）；讀取來源 https://arxiv.org/pdf/2607.02523 （PDF 轉文字；Table II／III 已逐列對照，Fig. 1 的記憶體分解由圖內文字讀出）
- 場景說明：電信邊緣站點（區域 NOC、near-RT RIC 節點、MEC）上的 LLM 微調；不是 RAN 訊號處理模型，歸「RAN」是依指派，內容上也可歸「LLM」。

## 1. 提出的問題
電信營運商在邊緣站點部署 AI 輔助障礙排除，站點算力被刻意限制在單張 GPU。LLM 需適應營運商自己的障礙型態、告警詞彙與拓樸；把微調送到中央雲會有往返延遲，且把敏感營運資料外送違反資料主權規範。因此單 GPU 就地微調是部署需求而不只是資源限制，但這類硬體做 LLM 微調的操作極限缺乏量測。
- 引文（Sec. I）："Single-GPU fine-tuning at the edge is therefore not merely a resource constraint but a deployment requirement."
- 引文（Sec. II）："However, the majority of prior work on edge intelligence focuses on deploying pre-trained models for inference at the edge rather than training or fine-tuning models locally [18]."

## 2. 方法
- 核心想法：這是量測／剖析研究，不是排程器。在單張 RTX A6000 上用 Unsloth 做兩階段微調（先 SFT 暖身、再以 GRPO 做 RFT），系統性改變最大序列長度、GPU 記憶體使用比例、LoRA rank、每個 prompt 的 generation 數，找出不會 OOM 的安全操作範圍；另整理 reasoning 與 non-reasoning 模型在 chat template 上的行為差異，提出混合 tokenizer 策略與八步驟流程。
- 決策變數：無排程決策。可調的是訓練組態（max_seq_length、GPU memory utilization、LoRA rank／alpha、target modules、batch size、generations、輸入 token 數）。
- 決策訊號：離線剖析（載入、編譯、快取配置、訓練各階段的顯存）。
- GPU 共用的底層手段：無。訓練獨占整張卡；推論在訓練以外的時間用同一張卡。原文未述任何 MPS／分時／同時共用。
- 演算法要點（實為流程與經驗法則）：
  - 4-bit 量化＋LoRA 只更新 q_proj、k_proj、v_proj。
  - 顯存分解（Fig. 1，SeqLen 50k、util 0.7）：總 VRAM 47.413 GB；配置 35.59 GB；模型約 8 GB；Inductor 編譯 8.1 GB（＝max_seq_length×0.000162）；隨機保護區 6.5 GB（×0.00013）；實際 KV cache 12.4 GB。
  - 建議：max_seq_length 取資料集需求的 75% 分位；GPU utilization 調到剛好夠 KV cache；輸入 token 超過 10k 時以加權裁剪壓縮上下文。
  - 獎勵函式：格式正確（regex 驗 tag）、品質控制、推理依據、領域準則；RAGAS 評分與規則檢查都在同一張邊緣 GPU 上本地跑。
  - 混合 tokenizer：SFT 用 AutoTokenizer（Qwen-3-8B）模板保留 <think> 內容；RFT 與推論用 Unsloth 的 DeepSeek-R1-Qwen3-8B。

## 3. 實驗環境
- 硬體：1 張 NVIDIA RTX A6000（48 GB）；另以 4×RTX A6000（DDP）驗證門檻可沿用。
- 軟體：Unsloth（整合量化、FlashAttention2、XFormers、KV cache 加速）、Hugging Face TRL／AutoTokenizer、PyTorch 2 torch.compile（Inductor）。無 Kubernetes、無 RAN 堆疊。
- 推論工作負載：同一批模型的障礙排除問答；無請求率或 SLO 量測，只有一句敘述 "The 7–8B parameter models serve requests in seconds on the RTX A6000"（Sec. IV-E）。
- 訓練工作負載：Qwen2.5-7B（7.61B 參數，4-bit 權重 3.805 GB）、DeepSeek-R1-0528-Qwen3-8B（8.2B）、交叉驗證用 Llama-3.1-8B-Instruct。資料集＝50 筆專家驗證種子問答＋500 筆合成 RFT 問答，每筆附 top-3 檢索文件（平均約 16,126 tokens）。RFT 250 步。
- 負載如何隨時間變化：無。觸發方式為設想中的夜間維護時段重訓，未實作自動觸發。
- 對照基線：zero-shot vs 微調後；Qwen vs Llama 的剖析門檻比較。無排程基線。
- 指標與主要結果（照原文）：
  - 訓練前剖析（util 0.7）：SeqLen 1k→50k 成功，編譯開銷 8.3→16.2 GB、KV cache 24.9→11.2 GB；60k、80k 出現 CAIM（CannotAccessIllegalMemory）錯誤。SeqLen 50k 時 util 0.3 出現 Cache Error，0.5–0.9 成功。
  - 訓練中（SeqLen 50k、util 0.7、2 gens、250 步）：輸入 1k＝116 min、5k＝173 min、10k＝229 min、20k＝OOM @ step 155；20k 在 util 0.6 可完成（323 min）。4 gens：5k＝241 min；6 gens：5k＝289 min；10k 配 4 或 6 gens 在 util 0.7 於 step 0 OOM，util 0.6 配 4 gens 可完成（313 min）。
  - Llama-3.1-8B：20k 輸入、SeqLen 50k 或 60k 皆 29 min 成功；4 gens 於 step 17 OOM。
  - RAGAS（temp=0）：DeepSeek 微調後 Answer Relevancy 0.77→0.96、Groundedness 0.67→0.78、Answerable 0.96→1.00；Qwen2.5 微調後 0.72→0.85、0.15→0.22、0.84→0.92。
  - 更新節奏：5k 輸入約 3 小時、10k 約 4 小時，可在夜間維護時段完成每日重訓。
- 實測或模擬：實測（單機單卡）。

## 4. 是否改模型／訓練（標記）
- 標記：【選訓練組態】【改模型結構或換模型】
- 程度說明：選的是微調組態（序列長度、LoRA rank、顯存比例、generation 數）與模型家族（Qwen／DeepSeek 蒸餾版／Llama）；以 4-bit 量化＋LoRA 把訓練縮到單卡。沒有執行期控制，也沒有與推論同時共用的機制。訓練程式是使用者自己寫的 Unsloth 腳本，改動量原文未述。

## 5. 在我們環境重現的難度（只看資源）
- 評級：中（硬體充分；資料集是關卡）
- 需要而我們有的：A40 與 RTX A6000 同為 48 GB 級 Ampere 卡（A40 46 GB 可用），幾乎可一對一對照；Unsloth、Qwen2.5-7B、DeepSeek-R1-0528-Qwen3-8B、Llama-3.1-8B 皆可公開下載；兩張 A40 還能做 2 卡 DDP。
- 需要而我們沒有的：電信障礙排除資料集（Ericsson 內部產出；前作 arXiv 2509.25736 是否釋出資料未確認）；獎勵函式與 RAGAS 設定的細節；程式碼。
- 可行的替代方式與會損失什麼：
  - 顯存剖析部分（Table II／III）與資料內容關係不大，只與 token 長度有關：用公開的長上下文問答資料集（例如公開的 3GPP／電信問答集 TeleQnA 類）填到相同 token 長度即可重現 OOM 邊界與訓練時間。損失：RAGAS 品質數字無法比較。
  - A40 可用顯存比 A6000 略少，OOM 邊界可能前移。
- 粗估工作量：3–5 天（裝 Unsloth、備資料、跑十餘個組態，每個 2–5 小時）。

## 6. 對我們有用的地方
- 是「電信邊緣、單張 48 GB GPU、就地重訓」的產業方（Ericsson）實測，可引用來支撐「邊緣站點只有一張 GPU、訓練必須就地做」這個前提，以及資料主權的理由。
- 把重訓排在夜間維護時段（約 3–4 小時）＝訓練與推論以時間錯開而非同時共用；這正好是我們「同時共存」設定的對照情境，可當成一種基線（夜間獨占訓練）。
- 顯存分解（模型／編譯／保護區／KV cache）與「OOM 發生在第 155 步浪費數小時」的觀察，對我們做訓練作業的顯存准入有參考價值。
- 差異：模型是 LLM 而非 RAN 訊號處理模型；沒有任何即時推論負載同時在跑。

## 7. 疑點與待確認
- (a) 共存的負載：實驗中沒有共存。訓練（SFT＋RFT）獨占 GPU；推論與評分在同一張卡但不同時間。訓練作業沒有被排程器排程、准入或延後，只有「安排在夜間時段」的敘述："At 5k input tokens, training completes in under 3 hours, enabling daily model refresh cycles within overnight maintenance windows."（Sec. IV-B）
- (b) RAN 用 AI 模型（xApp／波束／通道估測）的推論不在本文範圍；near-RT RIC 只作為部署地點被提及。LLM 推論沒有期限定義。
- (c) 資源模型＝單張 GPU 的顯存預算；無 MIG／MPS；無決策方法（人工剖析＋經驗法則）。
- (e) 全文未見把「RAN AI 模型的線上訓練與推論在共用邊緣 GPU 上共存」明寫為未解問題的句子。相關但不等同的句子有：
  - 摘要："deploying GPUs at cell sites is fundamentally constrained by power, cooling, space, and weight limitations, and further challenged by RAN traffic patterns that lead to low hardware utilization and poor return on investment"
  - Sec. II（Edge AI for Telecom）："A gap therefore remains in understanding the resource envelopes and configuration trade-offs for LLM finetuning on the single-GPU accelerators typically available at telecom edge sites."
  - Sec. V 未來工作："Automated model update pipelines triggered by network events (e.g., new alarm types, topology changes, or performance shifts) can ensure continuous adaptation to evolving network conditions."
  三者都沒有談到重訓與線上推論同時搶同一張 GPU。
- Sec. IV-E 寫「推論在同一張邊緣 GPU 上跑」，但訓練那 3–4 小時內推論服務怎麼辦（停機？另一份模型？）原文未述。
- Llama「29 min」對比 Qwen「229 min」的輸入長度不同（20k vs 10k），原文稱 7 倍快；差距來源未深入解釋。
- Table III 的 "Random Guardrails" 與係數 0.00013、0.000162 為經驗擬合，僅在此硬體／框架版本下成立。
- 摘要提到 LoRA rank 的影響，但表中未見 rank 掃描的數據列。
