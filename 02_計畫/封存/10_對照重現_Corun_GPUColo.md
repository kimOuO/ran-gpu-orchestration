# 10　對照重現：Corun（改用於訓練）與 GPUColo（內層）——修正內容、差異表、量測腳本

> 建立：2026-11-26 18:11（主機時鐘）。
> 依據：`論文搜尋/核對_1126_對照重現程度稽核_第二層.md`（稽核）、`04_論文理解.md` 第二節與第八節、`封存/03_計劃整體推定.md`（舊差異表與校準）。
> 本次只寫程式與文件，**沒有啟動任何量測**；所有「會怎樣」的敘述在跑完鏈之前都只是預期。原文引句本次重新下載兩篇 PDF 轉文字後核對（Corun：par.nsf.gov 期刊版；GPUColo：par.nsf.gov 作者接受稿）。
> 原文沒寫、由我們自己定的參數一律標「本文設定」。程式都在 `results/slotgc_1121/`，只新增檔案，沒有改任何既有檔。

---

## 一、Corun（改用於訓練）

### 1.1 原文怎麼寫（本次核對的英文原句）

- 排的對象（Sec. 4）："As user inference requests arrive, Corun dispatches and executes the first K inference requests at the head of the FIFO queue with the ongoing training task, if there are K or more compatible inference queries in the queue."
- 判準（Algorithm 1 第 7–8 行）："if OOM error or latency increase > K × solo latency then return K − 1"
- 判準的文字說明（Sec. 4.1）："if an OOM error occurs or the inference latency or the epoch length of training grows faster than K times, Algorithm 1 returns K − 1"；Sec. 4："keeps increasing K offline until an OOM error occurs, or the latency grows superlinearly, i.e., faster than K."
- 抽組合（Algorithm 1 第 4 行）："Randomly choose K from M models."
- 查表（Sec. 4.1）："Corun sets K = C[i] via a single table look-up with O(1) time complexity"——表按「被重訓的模型」分，查到的是**一個** K。
- 「單獨」的定義（Table 5 標題）："Data are normalized to the values of the inference of a single model without training."；訓練（Sec. 6.2）："normalized to the epoch time of its solo training without any concurrent inference."

**倍數怎麼讀（需要研究者確認，見第四節）**。Alg. 1 寫的是「latency increase > K × solo latency」。兩種讀法：

| 讀法 | 不過的條件 | 與原文數據是否相容 |
|---|---|---|
| 增加量（本檔主判準） | 延遲(K) − 單獨 > K × 單獨，即延遲超過單獨的 K+1 倍 | 相容 |
| 比值（較嚴） | 延遲(K) > K × 單獨 | **不相容**：原文 Table 5 在 K=1（一個推論＋訓練）時平均延遲已是單獨的 1.02–1.06 倍、95 百分位最高 1.33 倍；照這個讀法 K=1 就不過，但原文量到 K=4 |

所以主判準採「增加量」讀法（與先前 `corunO` 取 K+1 的結果相同，但理由從「把推論算進去」改成「原文字面＋原文數據」）。較嚴讀法的結果由建表程式一併記在 raw 檔，不用來建表。

### 1.2 這次改了什麼（對應稽核的五點）

| 稽核指出的問題 | 修法 | 檔案 |
|---|---|---|
| 「Corun 原樣」用的是本方法的期限判準表，兩者共用 `tab_W2.json` | 另建一張表 `tab_Corun.json`，判準＝原文 Alg. 1（上節主判準），與 `tab_W2.json` 完全分開 | `chainCorunTab.py` |
| 輕作業（LSTM64、QoE）只量到 12 就截斷 | 走階梯 1、2、4、8、12、16、20、24，第一次不過後對半找到相差 ≤2。上界 24（本文設定：主機 32 核，每個訓練是一個行程，再多會量到主機 CPU 互搶而不是 GPU 同跑）。到上界仍通過就記 24 並在 raw 檔標 `at_bound` | 同上 |
| 24 個作業同時到達，先後其實是 JSON 檔的排列 | 產生三個隨機順序檔（種子 1、2、3，本文設定），加 `ord` 欄；控制器以 (arr, ord) 排先後。`jobs_FA.json` 未改 | `Cmkord.py` → `jobs_FA_ord1.json`、`_ord2`、`_ord3` |
| 第一層動態時固定用保留 16 那一欄，對 Corun 不利 | 表的欄位改成「建表時的第一層條件」這個字串（如 `static:48`、`hold:500`）；控制器只查與執行時相同的欄，查不到就**直接結束**，不再退回別的欄。見 1.4 | `ctlC.py` |
| 混跑規則 Σ(1/C)≤1 是自創 | 拆成兩個策略：`corunK`＝原文字面（單一個 K）；`corunW`＝本文延伸（Σ(1/C)≤1）。兩個都跑、都報 | `ctlC.py` |

### 1.3 兩個策略

- **corunK（原文字面，建議當主對照）**：查表得一個 K，佇列最前面 K 個同跑；先到先做、隊頭不過就擋住後面、不暫停、不看回饋、不隨推論批次改表。K 的來源：三種模型各自上限的最小值（最差組合＝全是最重的模型），再照 Alg. 1 第 4 行抽 3 個（本文設定）隨機組合在該 K 下實測，有不過的就把 K 減 1 重驗。與原文的差別：原文每個 K 都抽組合，這裡只在最後的 K 抽。
- **corunW（本文延伸）**：每種訓練模型各有上限 C（同一張原文判準表），不同種混跑以 Σ(1/C) ≤ 1 合併。原文沒有這條規則（原文只有一個訓練）。它讓輕作業可以多放，對 Corun 的完成時間有利。

### 1.4 第一層為動態保留時 Corun 用哪一欄

建議兩段式（建議，待確認）：

1. **主比較放在固定保留下**（評估負載規定的第一層就是 static:48）：Corun 的表也在 static:48 下建，沒有選欄的問題。
2. **若要在動態第一層下比**：照原文的精神——Alg. 1 是「Run the training job and inferences」後看結果，也就是在實際部署條件下剖析——用同一個第一層設定重建一欄（`CMODE=hold:500 python3 chainCorunTab.py`，再以 `MODE=hold:500 ./chainCorunCmp.sh` 跑）。不再從固定負載的表裡挑一欄代替。這一欄多花約 75–110 分鐘。

### 1.5 差異表（Corun 原文 → 本文）

| 項目 | 原文 | 本文 | 對 Corun 的方向 |
|---|---|---|---|
| **角色（最大的差異）** | 一個訓練固定在跑，被排的是**推論請求**；決定同時放幾個推論 | 一個推論固定在跑（另有實體層），被排的是**訓練作業**；決定同時放幾個訓練 | 性質改變。原文解的不是這個問題；名稱要寫「Corun（改用於訓練）」 |
| 判準 | 不 OOM，且推論延遲、訓練 epoch 時間的增加不超過 K 倍單獨值 | 相同式子（讀法見 1.1）。推論延遲的單獨＝沒有訓練那一輪；訓練每步時間的單獨＝該模型只有 1 個時那一輪（推論與實體層仍在）〔本文設定〕 | 訓練的單獨值含推論干擾，基準偏大、判準偏鬆：對完成時間有利、對推論保護不利 |
| 延遲取哪個統計量 | Alg. 1 沒指明；Table 5 列平均與 95 百分位 | 平均（被丟棄的請求以期限 80 ms 計）；95 百分位與超時比例只記錄〔本文設定〕 | — |
| OOM | 記憶體不足即停 | 對應成「有訓練行程沒起來或一步都沒做」。A40 有 46 GB，預期不會觸發 | 這條判準實質上沒作用 |
| 期限 | 沒有（"accuracy is not a performance metric"；只量平均與 95 百分位） | 判準不看期限（照原文）；結果另報超時比例 | 原文判準不保證期限，超時偏高是它的性質，不寫成實作失敗 |
| 抽組合 | 每個 K 從 M 個推論模型抽 K 個，試 C(M,K) 次 | 單一模型逐一加；最後的 K 抽 3 個隨機組合驗證 | 少量了組合；最差組合有量到 |
| 查表 | 一個 K（按被重訓的模型分） | corunK：一個 K。corunW：各模型一個 C，Σ(1/C)≤1（原文沒有） | corunW 有利 |
| 佇列 | 先到先做、不搶占 | 相同 | — |
| 到達 | 推論請求依 Azure trace 陸續到達 | 24 個訓練同時到達（原文沒測過）；先後以三個隨機順序檔決定 | 設計範圍外；要報三個順序的範圍，不報單一數字 |
| 表的條件 | 部署的那台機器上剖析 | 第一層與評估相同（static:48）、推論批次 80、實體層流量 dyn2（調整段，不是評估的 shiftL）、每輪 60 秒、各一次 | 推論批次升到 160 時表不變（原文也不隨負載改表） |
| 推論批次 | 固定 1 | 每站一批（40／80／160） | 依本文負載 |
| 記憶體分配 | 依模型大小按比例配 | 不分配 | — |
| 硬體 | RTX 3080 Ti／4090 | A40 | — |
| 與實體層的關係 | 無 | 實體層在同一張卡；表在同一個保留量下建 | — |

### 1.6 腳本

| 順序 | 腳本 | 內容 | 輪數 | 預估時間 |
|---|---|---|---|---|
| 0 | `python3 Cmkord.py` | 產生順序檔（不碰 GPU，**已執行**） | 0 | — |
| 1 | `python3 chainCorunTab.py > chainCorunTab.log 2>&1` | 建表：單獨推論 1 輪、波束逐一加（上界 10）、LSTM64／QoE 階梯＋對半、隨機組合驗證 | 25–38（看在哪裡不過） | 75–110 分 |
| 2 | `./chainCorunCmp.sh > chainCorunCmp.log 2>&1` | 評估負載：三個順序 ×（corunK、corunW、本方法 ours2 同卡參考） | 9 | 約 2 小時 40 分（每輪約 17.6 分） |

兩支都以 `GPU_UUID` 選卡（不設＝第二張卡），結尾印 `ALLDONE_CorunTab`／`ALLDONE_CorunCmp`，不等待別的鏈。2 需要 1 的 `tab_Corun.json`，沒有就印 `ABORT_CorunCmp` 結束、不啟動容器。建表可續跑（raw 檔已有的輪次不重量）。

---

## 二、GPUColo（內層）

### 2.1 原文怎麼寫（本次核對的英文原句）

- 受控量與設定點（Sec. IV-C）："measures the average inference latency in the last control period"；"we measure the average latency of each batch in the inference requests"。
- 控制律（Sec. V-B）："u(k) = (1/m)(Lref − l(k))"、"s(k + 1) = u(k) + s(k)"；模型 "l(k) = m × s(k) + n"、"R2 > 79%"。
- 設計目標（Sec. V-B）："The latency should converge to the SLO within a small number of control periods."
- 模型有偏差時（Sec. V-B）："the system is guaranteed to be stable even when the actual workload/hardware varies within a wide range"——**沒有給範圍的數值**，證明省略。
- 休眠（Sec. IV-B）："after each iteration of a training process (approximately 0.4 to 0.8s for most workloads), the training process can be put into sleep for about 0.2 to 0.8 seconds"；上限（Sec. VII-A）："upper bounds (e.g., 1s and 100%)"。
- 週期（Sec. IV-C）："we use 4s in our testbed as an example"。
- 設定點掃描（Sec. VII-A）："we test different SLOs from 75ms to 95ms with a step size of 5ms … collect the average values of each run by excluding any transient periods … its latency is 1ms higher when the SLO is 75ms … the controller saturates"。
- 多訓練（Sec. VII-B）："at time 0s, three training jobs T1, T2, T3 and one inference job I1 arrive. In Burst Stage 2, at 1800s, … four inference jobs I2−I5 and one training job T4. In Burst Stage 3, at 3400s, training jobs T5, T6 and inference job I6 arrive."

### 2.2 稽核六點的修法

| 稽核指出的問題 | 修法 | 狀態 |
|---|---|---|
| 休息值三拍循環不收斂（稽核推測：增益偏高） | 斜率改在操作點附近取：找平均延遲跨過 Lref 的那一段，取該段與左右相鄰兩段中最陡的（本文設定；`Gcal.py` 的 `m`）。依據是自己推的：實際斜率為 g×m 時誤差每拍乘 (1−g)，g>1 會來回、g>2 發散；取最陡的讓 g≤1。鑑別點也加密（0／10／20／30／40／60／80／120／200／1000 ms） | **原因尚未確定**，見 2.3 |
| 斜率隨作業組合差五倍、主實驗固定不變 | 維持固定 m（原文就是固定 m，不加原文沒有的增益排程），但改在**最重的組合**下鑑別（評估鏈用 24 個作業全放行的組合）。作業做完、組合變輕後實際斜率變緩，g<1：控制變慢但不會擺。每拍記錄（平均延遲、休息值、執行中作業數）供事後檢查 | 方向經推導，未實測 |
| 節流比字面實作更強（牆鐘累積＋正比，佔空比可壓到約 4.6%，與擁擠無關） | 新工作者 `w_dynG.py` 加 `--thrmode iter`：每做完一個 iteration 休息固定 s 毫秒（原文字面）。擁擠時每個 iteration 被拉長、休息不變，佔空比比舊做法高。一個 iteration＝波束 1 步、LSTM64 29 步、QoE 15 步（本文設定：都約等於波束單獨一步 48 ms，避免每步 1.7 ms 的作業每步都休息）。舊的正比方式保留為 `prop`，整條鏈可用 `THRMODE=prop` 切換 | 程式未上機 |
| 被丟棄的請求以 120 ms 計入平均 | 改以期限 80 ms 計（`--drop ddl`，預設）。理由：工作者丟掉一筆請求時，那筆已經晚了至少一個週期，80 ms 是它真實延遲的下界；120 ms 沒有依據。另有 `skip`（不計）與 `x1.5`（舊做法）可選 | 已在模擬中驗證計算 |
| Lref 選法兩處不一致 | 兩條鏈都用同一條：設定點掃描後，取「超時 ≤1% 的裡面 Lref 最大的；都超過就取超時最低的」（本文設定；`Gcal.py` 的 `best`）。校準鏈的設定點則是可達範圍內的固定比例點，不涉及選擇 | — |
| 「原文皆一訓練配一推論」不正確 | 差異表改正（見 2.4）。`04_論文理解.md` 2.2 已有 11-26 的更正註記；`05_實驗結果.md` 第 1194 行與封存檔第 1304 行那句仍在，本次依「不改既有檔」沒有動，**請協調者或研究者改** | 待處理 |

另外新增 `--gcap N`（最多同跑 N 個、先到先做；預設 0＝全放行）。原文有派工器，不會把 24 個訓練同時放進一張卡；這個選項用來只比「回饋節流」本身（稽核 G 節的建議）。

### 2.3 三拍循環：目前知道與不知道的

- 稽核的推測是增益偏高（整體斜率 −0.049，操作點附近 −0.17）。用既有鑑別數據重算局部斜率：0–25 ms 為 −0.172、25–50 ms 為 −0.091，確實比整體陡。
- **但這次用純 CPU 模擬檢查，光靠增益偏高重現不出持續的循環**：把量到的五點曲線當成受控對象、舊增益 −0.0491，休息值第一拍衝到 114 ms 後幾拍內就收斂。加上每拍 1.5 ms 的延遲擾動才會出現 0–93 ms 的來回；可是既有數據中 4 秒視窗平均的拍間標準差只有 0.10–0.19 ms，沒有這麼大的擾動。
- 所以原因還沒確定。另一個候選（推測，未驗證）：訓練的「做一步＋休息」週期與推論的 80 ms 週期有拍頻——休息值約 32 ms 時兩者週期相同（48＋32＝80），延遲對休息值在那附近可能不是平滑單調的，而操作點正好落在 38 ms 左右。校準鏈的加密鑑別（含 30、40 ms）會顯示這一段的形狀。
- 改用局部斜率在模擬中把起始過衝從 114 ms 降到沒有過衝，這點可以說；「擺盪會消失」**不能說**，要等校準鏈的結果（摘要有「休息值尾段標準差」與「來回比例」兩欄）。若仍循環，見第四節的待決定事項。

### 2.4 差異表（GPUColo 原文 → 本文）

| 項目 | 原文 | 本文（`ctlG.py` 的 gpucoloG＋`w_dynG.py`） | 對 GPUColo 的方向 |
|---|---|---|---|
| 層數 | 兩層：內層調休眠、外層每 100 秒調訓練的 MPS 百分比（需重啟） | **只有內層**；名稱寫「GPUColo 內層」 | 原文中外層是幅度較大的旋鈕；少了它的影響方向不明 |
| 受控量 | 每個控制週期的平均推論延遲（每批） | 相同；週期性請求，被丟棄的以期限 80 ms 計〔本文設定〕 | 比舊的 120 ms 壓得輕 |
| 控制律、週期 | s(k+1)=s(k)+(Lref−l(k))/m；4 秒 | 相同 | — |
| m 的來源 | 系統鑑別，整體直線 | 固定休息值的穩態點；取操作點附近最陡的局部斜率〔本文設定〕；整體斜率與 R² 仍會印出以對照原文的 79% | 增益較保守 |
| 白噪聲驗證 | 有 | 沒做 | — |
| 休眠方式 | 每個 iteration 後休眠 0.2–0.8 秒（iteration 約 0.4–0.8 秒） | 每個 iteration 後休息固定 s；iteration＝約 48 ms 的運算〔本文設定〕 | — |
| 休眠上限 | 1 秒（相對於 iteration 約 1.25–2.5 倍，佔空比最低約 29–44%） | 1000 ms（絕對值照原文；相對於 48 ms 的 iteration 是 21 倍，單獨時佔空比最低約 4.6%） | 調整範圍比原文大：對守延遲有利；控制器只用到需要的量 |
| 推論的 MPS | 固定 100%；訓練從 80% 起 | 都不設（等於 100%） | — |
| 同卡的訓練數 | **多個**（Sec. VII-B：一張卡上 6 個推論＋6 個訓練分三批；"adjusts the sleep interval of the training jobs"） | 多個、共用同一個休息值 | 在原設計範圍內。〔更正：舊表寫「每卡一個訓練」是錯的〕 |
| 派工 | first-fit bin packing，依作業要求的 GPU 利用率與記憶體 | 預設全放行；`--gcap N` 可設同跑上限 | 超出原設計範圍的是「24 個同時到達且全部放行」與「作業大小差兩個量級」，不是「多個訓練」 |
| 設定點 | Lref＝SLO（平均延遲） | 兩列都報：Lref＝80 ms（原文語意）；Lref＝掃描選出的值（超時 ≤1% 的最大值，用 5 輪調參） | 見 2.5 |
| 突發幅度 | 批次 105→115（約 +10%） | 80→160（2 倍） | 比原文嚴 |

### 2.5 「它控平均、我們評超時比例」怎麼公平呈現

1. 每輪摘要同時印兩套指標：它自己的（每拍平均延遲對 Lref 的誤差、休息值頂到上限的時間比例、來回比例）與我們的（作業期間推論超時比例、完成時間）。
2. 結果表列兩個設定點。「Lref＝期限 80 ms」那一列約一半請求超時是定義使然（平均被控在期限上），文字要這樣寫，不寫成演算法失敗。「掃描選出的 Lref」那一列是把它的目標換成與本方法相同（超時 ≤1%）之後的結果，並註明這是我們加的選法、用了 5 輪調參。
3. 另可加跑 `GCAP=3`（同跑上限與本方法相近），把「全放行」與「回饋節流」兩件事分開看。
4. 休息值頂到上限的比例要寫出來：飽和時延遲守不住是控制器失去調整能力（原文 SLO 75 ms 時也飽和），與控制律對錯無關。

### 2.6 腳本

| 順序 | 腳本 | 內容 | 輪數 | 預估時間 |
|---|---|---|---|---|
| 1 | `./chainGPUColoCal.sh > chainGPUColoCal.log 2>&1` | 校準：(A) 一個訓練的加密鑑別 10 點；(B) 設定點掃描 5 點 × 3 次（最低一點設在可達範圍外，看飽和；對應原文 Fig. 9）；(C) 突發 80→160→80 三次＋無控制一次（對應 Fig. 8）；(D) 三個訓練同跑的鑑別 7 點，再跑 0／100／200 秒分批到達三次＋無控制一次（對應 Sec. VII-B 第一階段） | 40 | 約 2 小時 25 分 |
| 2 | `./chainGPUColoCmp.sh > chainGPUColoCmp.log 2>&1` | 正式比較：鑑別 7 點 → 設定點掃描 5 點各 1 次並選點 → 評估負載：選出的設定點 3 次、Lref 80 一次、本方法同卡參考一次 | 17 | 約 2 小時 25 分 |
| 2'（選做） | `GCAP=3 ./chainGPUColoCmp.sh > chainGPUColoCmpc3.log 2>&1` | 同上，但全程最多同跑 3 個 | 17 | 約 2 小時 5 分 |

都以 `GPU_UUID` 選卡（不設＝第二張卡），結尾印 `ALLDONE_GPUColoCal`／`ALLDONE_GPUColoCmp`（GCAP=3 時是 `ALLDONE_GPUColoCmpc3`），不等待別的鏈。2 不讀 1 的輸出，但建議先看 1 的結果再排 2。校準條件（本文設定）：第一層 static:48、A–C 推論批次 160、D 批次 80。

---

## 三、已驗證與未驗證

**已驗證（純 CPU，沒有碰 GPU）**
- 所有新檔通過語法檢查（`py_compile`／`bash -n`）。
- `ctlC.py`：用假工作者（時間壓縮）跑 `jobs_FA_ord1.json` 24 個作業，corunK 同跑數最多等於表的 K、corunW 的 Σ(1/C) 最多 1.000、開始順序與順序檔一致、全部做完。
- 漏帶 `--tab`、表缺欄位（例如表只有 static:48 卻用 hold:500 執行）、ours2 漏帶 `--tab`：`runC.sh`／`runG.sh` 的啟動前檢查都會擋下並回傳非零（單獨抽出檢查那一行測的，沒有執行整支啟動腳本）。
- `chainCorunTab.py` 的搜尋、對半、隨機組合驗證與寫表邏輯：用假量測資料跑過（結果數字是假的，只驗流程）。
- `Gcal.py`：用既有的真實輸出（`CAL2G_*`、`IDW_thr*`、`W6g_*`）跑過鑑別、取斜率、設定點、摘要；整體斜率 −0.0491、R² 0.818 與舊紀錄一致。
- `ctlG.py` 的 gpucoloG：以量到的五點曲線當受控對象做閉迴路模擬，平均延遲收斂到 Lref（34.3）。
- 既有檔案的修改時間都沒變；`jobs_FA.json` 未改。

**未驗證**
- 任何一輪真實量測。`runC.sh`、`runG.sh`、三支鏈腳本與 `chainCorunTab.py` 的實際啟動流程都沒有執行過。
- `w_dynG.py` 的 `iter` 休息方式只過語法檢查（需要 GPU 才能跑）。
- 每輪時間是由「啟動等待 40＋4×作業數 秒＋量測長度＋收尾約 25–30 秒」估的；實體層程式會跑完整個流量檔，所以各鏈的量測長度都配合流量檔長度設定。
- 輕作業同跑 24 個時能否正常啟動（MPS 用戶端數、主機 CPU）沒有試過；啟動失敗會被記成不過。
- 局部斜率能否消除三拍循環（見 2.3）。
- Corun 表在 static:48 下的實際數值；舊數據（固定 32、p50）推得波束約 6–7，但條件不同。

---

## 四、做完後能到哪一級、還差什麼

| 對照 | 目前（稽核判定） | 鏈跑完且結果正常後 | 還差什麼 |
|---|---|---|---|
| Corun（改用於訓練） | (3) | **(2)「以其核心機制實作的對照」**：判準、建表流程、單一 K 查表、先到先做不搶占都照原文，表獨立，順序有三種 | 到不了 (1)：角色對調是情境決定的。仍缺：錯開到達的版本（稽核建議 ≥3 種子，本次只做同時到達的三種順序）；與原文 Table 5／Fig. 3 趨勢並列的校準文字（建表的 raw 檔有逐 K 數據可寫）；表各格只量一次 |
| GPUColo 內層 | (2)，帶但書 | **鞏固 (2)**，但書不變（只有內層）。前提是校準鏈顯示各設定點平均延遲對得上、休息值不再循環 | 到不了 (1)：外層沒做、原文外層設計也省略。仍缺：白噪聲驗證；若校準仍循環則 (2) 的「行為正確」不成立，要先解決 |

## 五、需要研究者決定的點（建議，待確認）

1. **Corun 判準的讀法**：建議用「增加量」讀法（1.1），因為另一種讀法與原文自己的數據矛盾。
2. **Corun 以哪個策略為主**：建議 corunK（原文字面）當主對照，corunW 當「若把它延伸到多種作業」的補充列。
3. **輕作業搜尋上界 24**：建議接受並在論文寫明；評估負載每種輕作業只有 8 個。
4. **訓練每步時間的單獨值**取「只有 1 個訓練、推論仍在」：建議接受（要量沒有推論的訓練得另寫啟動腳本）。
5. **動態第一層**：建議主比較只放 static:48；需要動態時照 1.4 重建一欄。
6. **是否補錯開到達**：稽核列為升到 (2) 的項目之一，本次沒做（任務只要求同時到達的三種順序）。
7. **GPUColo 的休息方式**：建議主結果用 `iter`（原文字面）；它在 24 個作業全放行時節流比舊做法弱，推論超時可能比舊結果高。要不要同時保留 `prop` 的一組當敏感度。
8. **GPUColo 是否加跑 `GCAP=3`**：建議加，稽核認為這才是只比回饋機制的公平比法。
9. **GPUColo 設定點選法與調參預算**（超時 ≤1% 的最大值、5 輪）：是否與本方法的調參預算對等，由研究者認定。
10. **校準若仍循環怎麼辦**：候選做法是把斜率再取陡一級，或避開與 80 ms 週期同步的休息值；都屬原文沒有的修改，要先決定是否接受。
11. **本方法同卡參考用哪張表**：鏈預設 `tab_W2.json`（與 chainX12 相同）；新環境重量的 `tab_W2n.json` 可用 `TW=` 換。
12. **既有文件的錯句**（`05_實驗結果.md` 第 1194 行、封存檔第 1304 行「原文皆為一個訓練配一個推論」）：本次沒改，請指定誰改。

## 六、新增檔案清單（都在 `results/slotgc_1121/`，除本檔外）

| 檔案 | 用途 |
|---|---|
| `ctlC.py` | `ctlW.py` 的複本＋corunK、corunW、啟動前檢查 |
| `runC.sh` | `runW.sh` 的複本，改用 `ctlC.py`、啟動前檢查、摘要 |
| `Csum.py` | Corun 每輪一行摘要（RESC） |
| `Cmkord.py` | 產生順序檔 |
| `jobs_FA_ord1.json`、`jobs_FA_ord2.json`、`jobs_FA_ord3.json` | 三個隨機到達順序 |
| `chainCorunTab.py` | Corun 建表鏈 → `tab_Corun.json`、`tab_Corun_raw.json`、`Cjobs/` |
| `chainCorunCmp.sh` | Corun 正式比較鏈 |
| `ctlG.py` | `ctlB.py` 的複本＋gpucoloG |
| `w_dynG.py` | `w_dynW.py` 的複本＋`--thrmode iter` |
| `runG.sh` | `runB.sh` 的複本，改用 `ctlG.py`、`w_dynG.py` |
| `Gcal.py` | GPUColo 的鑑別、斜率、設定點、摘要計算 |
| `Gjobs_id3.json`、`Gjobs_cal3.json` | 三個波束同跑／分批到達的校準作業檔 |
| `chainGPUColoCal.sh` | GPUColo 校準鏈 |
| `chainGPUColoCmp.sh` | GPUColo 正式比較鏈 |
