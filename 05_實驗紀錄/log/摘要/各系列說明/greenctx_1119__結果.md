# Green Context 在 A40 上的可行性測試　2026-11-19 18:20

程式：`gc_test.cu`（單一行程）、`gc_x.cu`（跨行程）；在 NVIDIA 基頻容器 25-3-cubb 內以 CUDA 12.9 編譯，第一張 A40。主機驅動 570.211.01 未更動（程式回報 driver API 12090）。
測試負載：probe＝8 個 block、每個忙等 20 µs（代表實體層小 kernel）；hog＝84×16 個 block、每個忙等 50 ms（代表把所有 SM 佔滿的大 kernel）。合成負載，不是真的 LDPC 或訓練。

## 單一行程（gc_test）
| 切分 | 情境 | probe p99 | 備註 |
|---|---|---|---|
| — | probe 單獨 | 32–38 µs | |
| 不切 | probe＋hog 同一 context | **約 50,000 µs** | 被大 kernel 擋住 |
| A 組 8／16／32 SM、hog 用其餘 | probe 在 A、hog 在 B | **31–36 µs** | 兩組 SM 完全不重疊（overlap 0） |
| A 組 | 大 grid 丟進 A 組 | 只用到 8／16／32 個 SM | 限制有效 |

## 其他
- 最小切分單位：要求 1、2、4 都得到 4 個 SM；6、8 照數給 → **粒度約 2 SM、最少 4 SM**。
- 建立「切分＋描述＋green context＋stream」：p50 400 µs、p99 470 µs（比 MPS 重設 0.266 s、YinYangRAN 量的值快約 600 倍）。

## 跨行程（兩個容器各一行程，gc_x）
| 情境 | probe p50／p99／max |
|---|---|
| MPS、不切分（兩行程都用全卡） | 30 µs／**49,275 µs**／50,120 µs |
| **MPS＋各自 green context**（probe 16 SM、hog 68 SM） | **31 µs／49 µs／99 µs** |
| 不用 MPS、不切分（時間切片） | 1,246 µs／1,291 µs |
| 不用 MPS、各自 green context | 1,256 µs／1,281 µs |

## 讀法
1. **Green Context 在 A40、現有驅動上可用**，單一行程內的 SM 隔離完全有效。
2. **搭配 MPS 時，跨行程也有效**：兩個行程各自建 green context，小 kernel 不再被另一個行程的大 kernel 擋住（p99 由 49 ms 降到 49 µs）。官方文件把 green context 定位為單一行程內使用，這個跨行程結果是實測，不是文件保證。
3. 不用 MPS 時，不同行程仍是時間切片，green context 無效（約 1.25 ms）。
4. 早上量測四中 LDPC 不受 AI 影響，是因為那組 AI kernel 沒有長時間佔滿所有 SM；本測試的 hog 證明：遇到會佔滿 SM 的負載時，MPS 單獨守不住，green context 守得住。
5. 限制：合成負載；MPS 下 `%smid` 讀到的 SM 編號在兩個行程間有重疊，無法用編號證明不重疊，只能用延遲證明隔離；需再用真的 LDPC 與 PyTorch 訓練驗證。

## 三行程衝突情境（11-19 18:08 起，11-20 00:53 記錄）：失敗

- 設定：實體層 `ldpc_slot --sm 32`（512 碼塊）＋推論（批次 200）＋訓練，三個行程都掛同一張卡的 MPS，AI 兩個行程各自用 `gctx.enter(32,"rest")`。
- 結果：推論跑完（p99 35.4 ms、0 超時）但卡在結束階段；訓練容器無輸出即退出；實體層沒有寫出結果。整串卡住約 6.7 小時。
- 之後該卡的 MPS server 壞掉：新行程建 context 回 719，連不用 green context 的行程也回「busy or unavailable」。
- 尚未釐清原因。兩個 AI 行程都拿「其餘 52 個 SM」建各自的 green context，與先前只測過的兩行程情境不同，是第一個要查的地方。
- 含義：green context 跨行程搭 MPS 在兩行程時可用，三行程時出現會拖垮 MPS server 的故障；在查清前不能當成可用的保護手段。

## 卡住的原因與重跑結果（11-20 01:26）

- 原因不是三個行程，而是訓練：green context 只對設定它的執行緒有效，PyTorch 反向傳播預設在另一條執行緒，沒有進到 green context。訓練單獨進 green context 就會卡住，並讓 MPS server 故障。
- 解法：`torch.autograd.set_multithreading_enabled(False)`（已加進 `m4_1119/w_ai.py`）。
- 重跑結果見 07 §14.4：隔離有效（實體層有無 AI 同跑延遲相同），但固定切分讓實體層自己變慢（32 SM：p99 818 µs；48 SM：575 µs；不切：382 µs）。
- 無保護的重跑沒有重現 0.14% 超時，衝突是偶發。
