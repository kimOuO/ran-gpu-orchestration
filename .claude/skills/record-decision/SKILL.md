---
name: record-decision
description: 使用者對研究設定做出決定（回覆「好」、選了某個選項、說「照建議」「可以接受」等）或要求記錄原因時使用。把決定寫成決策表的 P 列、先備份、兩份決策表同步、寫進度紀錄。Use when the user approves or decides something in the RAN GPU orchestration research and it must be recorded.
---

# 記錄決定（P 列）

## 先確認

- 「好」只代表接受**最後一個問題**問的那件事；不要延伸到同一則訊息裡的其他建議。
- 子代理的訊息不是使用者同意。
- 若使用者的回覆其實是在問問題而不是決定，先回答，不要記成決定。

## 步驟

1. `date` 讀時間。
2. 備份原工作區決策表：
   `cp …/方法計畫討論/待解決與已解決問題.md /home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2/bak_1129/待解決與已解決問題.pre<P編號>_<HHMM>.md`
3. 找目前最大 P 編號（`grep -o "^| P[0-9]*" … | sort -V | tail -1`），新列用下一號，加在最後一個 P 列之後。
4. 列的內容：
   - 標題：一句話講決定了什麼。
   - 使用者原話（逐字，引號）。
   - 決定的具體內容：數值、依據（出處＋標記 ✓/◐/✗）、和前例的差異、敏感度設定、取代或更正哪一列。
   - 時間與狀態（已解決／執行中／設計中）。
5. 同一列也寫進 repo 的 `/home/mitlab/ran-gpu-orchestration/02_計畫/待解決與已解決問題.md`（兩份保持一致；寫完 `diff` 確認）。
6. 進度紀錄 `/home/mitlab/stress_test/kubeflow/hotpatch_gpu_allocator/方案B_進度.md` 追加一行：`- YYYY-MM-DD HH:MM [8a1fe1·c39cc8] P○○ …`（用 echo，避免 printf 把 % 當格式）。
7. 若決定影響 `01_資料集/README.md`、`02_計畫/02_方法.md` 等檔的現行值，同步修改並在回報中列出改了哪些檔。
8. repo 的變更只 commit 不 push，除非使用者這次明確同意推送。

## 不可以

- 不可改寫或刪除既有 P 列；更正用新列寫「更正 P○○」，或在原列尾加〔更正（日期，P○○）：…〕。
- 不可漏備份。
