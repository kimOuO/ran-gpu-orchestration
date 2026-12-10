# 早期實測與查因（11-27～11-28）

複製自舊工作區 `stress_test/kubeflow/standalone/paper/11實驗重新調整/論文搜尋/`。這 12 檔原本混在文獻資料夾裡，但內容是實驗、查因、可行性評估與設計紀錄，所以移到這裡；檔名與內容未改。其他檔若寫 `論文搜尋/實測_….md` 等路徑，指的就是這裡的同名檔。

| 檔 | 內容 |
|---|---|
| 實測_1127_A40滿載容量.md | A40 的實體層滿載容量（仿 NVIDIA Aerial Multicell Capacity 定義） |
| 實測_1127_Domino其餘五段.md | Domino T-Mobile 100 MHz 其餘五段的上行負載水準 |
| 實測_1127_Madrid依Beaver建流量.md | 依 Beaver／Weaver 用 Madrid 資料建實體層評估流量（映射 A，位元保留） |
| 實測_1127_Tally與Orion試驗.md | Tally 與 Orion 上機試驗 |
| 實測_1127_libsmctrl讓出時間.md | libsmctrl（TPC 遮罩）外部收回運算單元時 AI 讓出要多久 |
| 實測_1127_碼塊大小與正式流量.md | LDPC 解碼時間對碼塊大小／基圖／碼率、SM 查表、正式評估排程檔 |
| 實測_1128_波束推論容量.md | 一張 A40 能準時服務幾個 cell 的波束推論 |
| 查因_1127_GPUColo休息值擺動.md | GPUColo 內層休息值為什麼一直擺動 |
| 查因_1127_Mix實體層尖峰.md | Mix 批次兩輪實體層尖峰（p99.9 約 20 ms）與不設上限 0.79% |
| 設計_1127_使用者數乘基地台數的流量模型.md | 「使用者數 × 基地台數」的實體層流量模型 |
| 評估_1127_Eunoia可行性.md | Eunoia 能否當第一層對照 |
| 評估_1127_Tally與Orion可行性.md | Tally 與 Orion 能否當「不隔離方向」的對照 |
