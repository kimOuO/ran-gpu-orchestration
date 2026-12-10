# -*- coding: utf-8 -*-
# v2.1.5 → v2.1.6（11-27）：比較章第 16–18 頁重寫（決策 P56）；第 14 頁不隔離照實寫；目錄與第 15 頁的章名；刪舊版備用頁 35–45。
# 不動 v2.1.5 與更早的檔。版面樣式沿用原頁的表格與文字框。
import shutil, sys, copy, re, os, importlib.util
from pptx import Presentation
_sp = importlib.util.spec_from_file_location('p214', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'patch_v2.1.4.py')); P4 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(P4)
D = "O-RAN邊緣GPU編排_研究介紹簡報_v2.1.%d.pptx"
SRC, OUT = D % 5, D % 6
shutil.copyfile(SRC, OUT); prs = Presentation(OUT)
NS = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
CITE = re.compile(r'((?:\[\d+\])+|（P[\d、P]+）)')
def sh(s, name): return [x for x in s.shapes if x.name == name][0]
def addnote(s, text): tf = s.notes_slide.notes_text_frame; tf.text = tf.text + "\n" + text
def protos(par_list):
    """從一串段落裡找出一般字與引用小字的 run 樣板。"""
    norm = cite = None
    for p in par_list:
        for r in p.runs:
            if CITE.fullmatch(r.text.strip()) and cite is None: cite = r._r
            elif r.text.strip() and not CITE.fullmatch(r.text.strip()) and norm is None: norm = r._r
    return norm, cite
def fill(par, text, norm, cite):
    """把段落內容換成 text；[n] 與（Pn）用引用小字的樣式。"""
    for r in list(par.runs): par._p.remove(r._r)
    end = par._p.find(NS + 'endParaRPr'); parts = [x for x in CITE.split(text) if x]
    for x in parts:
        n = copy.deepcopy(cite if CITE.fullmatch(x) else norm); n.find(NS + 't').text = x
        if end is not None: end.addprevious(n)
        else: par._p.append(n)
def set_table(shape, widths, heights, rows, norm, cite):
    t = shape.table; tbl = t._tbl; trs = tbl.findall(NS + 'tr'); body = trs[1]
    for tr in trs[2:]: tbl.remove(tr)
    for _ in rows[1:]: tbl.append(copy.deepcopy(body))
    for c, w in zip(t.columns, widths): c.width = w
    hn, hc = protos(t.rows[0].cells[0].text_frame.paragraphs)
    for ri, texts in enumerate([None] + rows):
        row = t.rows[ri]; row.height = heights[ri]
        if texts is None: continue
        for cell, tx in zip(row.cells, texts):
            ps = cell.text_frame.paragraphs
            for p in ps[1:]: p._p.getparent().remove(p._p)
            fill(ps[0], tx, norm, cite)
    shape.height = sum(heights)
def set_header(shape, texts):
    for cell, tx in zip(shape.table.rows[0].cells, texts): cell.text_frame.paragraphs[0].runs[0].text = tx
def set_box(shape, paras, norm, cite):
    ps = shape.text_frame.paragraphs
    assert len(ps) >= len(paras), (len(ps), len(paras))
    for p in ps[len(paras):]: p._p.getparent().remove(p._p)
    for p, tx in zip(ps, paras): fill(p, tx, norm, cite)
def set_src(shape, text):
    p = shape.text_frame.paragraphs[0]; norm, cite = p.runs[0]._r, p.runs[1]._r
    norm, cite = copy.deepcopy(norm), copy.deepcopy(cite); fill(p, text, norm, cite)
def all_pars(shape):
    if shape.has_text_frame: return list(shape.text_frame.paragraphs)
    return [p for r in shape.table.rows for c in r.cells for p in c.text_frame.paragraphs]

s16, s17, s18 = prs.slides[15], prs.slides[16], prs.slides[17]
# 樣板（改動前先取）
tn, tc = protos(all_pars(sh(s17, "Table 2"))[5:]); tn, tc = copy.deepcopy(tn), copy.deepcopy(tc)       # 表格內文＋引用
bn, bc = protos(all_pars(sh(s17, "TextBox 3"))); bn, bc = copy.deepcopy(bn), copy.deepcopy(bc)          # 表下說明＋（P）
# 第 18 頁原本是兩個框；換成和第 17 頁一樣的「表＋說明＋來源」
for x in list(s18.shapes):
    if x.name != "Title 1": x._element.getparent().remove(x._element)
for nm in ("Table 2", "TextBox 3", "TextBox 4"): s18.shapes._spTree.append(copy.deepcopy(sh(s17, nm)._element))
# 第 16 頁的說明框只有兩段，換成第 17 頁那種（三段）以求一致的樣式來源
W = 8229600

# ---- 第 16 頁：總表 ----
sh(s16, "Title 1").text_frame.paragraphs[0].runs[0].text = "比較對象①　誰放在哪個方向比"
set_header(sh(s16, "Table 2"), ["做法", "它決定什麼", "隔離", "不隔離", "說明"])
set_table(sh(s16, "Table 2"), [1700000, 2650000, 560000, 640000, W - 5550000], [270000] * 9, [
    ["本文的做法", "訓練怎麼排：查表放行、短的先做、暫停", "比", "比", "兩個方向用同一套骨架"],
    ["簡單基準", "訓練怎麼排：固定個數上限、短的先做", "比", "比", "不看負載，上限固定"],
    ["Corun（改用於訓練）[18]", "訓練怎麼排：照離線量的表放行、先到先做", "比", "比", "只管訓練的放行，有沒有專屬區都能用"],
    ["GPUColo（內層）[21]", "訓練怎麼排：依推論延遲調訓練的休息時間", "比", "比", "同上"],
    ["Mudi [23]", "推論與訓練各拿多少 GPU 百分比", "不能", "比", "切出專屬區後，百分比在本平台不可用（實測）"],
    ["固定保留", "留多少給實體層：整輪固定", "比", "—", "不隔離時沒有保留量可以決定"],
    ["YinYangRAN [8]", "留多少給實體層：每秒選滿足可靠度目標的最小量", "比", "—", "同上"],
    ["Weaver [9]", "留多少給實體層：把需求攤平，積壓過多才多留", "比", "—", "同上"],
], tn, tc)
b = sh(s16, "TextBox 3"); b.top = 3640000
set_box(b, [
    "怎麼讀這張表：有兩個互相獨立的決定，一是實體層有沒有專屬區，二是訓練怎麼排。只決定「留多少」的做法只能放在隔離；只決定「訓練怎麼排」的做法兩邊都能放。",
    "不納入：AOCL、Beaver 簡化版。 （P43）",
], bn, bc)
set_src(sh(s16, "TextBox 4"), "來源：[8] YinYangRAN, INFOCOM 2024；[9] Weaver, arXiv 2026；[18] Corun, Sensors 2024；[21] GPUColo, ICDCS 2024；[23] Mudi, EuroSys 2025。")
addnote(s16, "11-27 重寫（P56）：比較章改用「隔離／不隔離」組織（原本按第一層／第二層）。Mudi 不能放隔離：MPS 百分比在切了 Green Context 後不可用，"
             "11-26 chainMudiMps 34 輪實測（P51）。Corun、GPUColo 兩邊都比（P52）。AOCL 不納入、Beaver 簡化版不做（P43）。"
             "Tally、Orion、libsmctrl 正在上機試（P54），尚無結論，沒有放上頁面。")

# ---- 第 17 頁：留多少給實體層 ----
sh(s17, "Title 1").text_frame.paragraphs[0].runs[0].text = "比較對象②　留多少給實體層：各篇重現到哪裡"
set_header(sh(s17, "Table 2"), ["做法", "原文怎麼做", "本文怎麼做", "主要差別", "重現程度"])
set_table(sh(s17, "Table 2"), [1000000, 2300000, 2300000, 1600000, W - 7200000], [280000, 280000, 760000, 760000], [
    ["固定保留", "—（基準）", "整輪固定留同一個量", "無", "—"],
    ["YinYangRAN [8]", "每秒決定一次給實體層的份額：用學到的估計器，選滿足可靠度目標的最小份額；另一版把換份額的代價也算進去",
     "決策式子與估計器結構照原文；流量特徵只用每個時槽的工作量；份額換成 16 到 64 五個級距",
     "換份額的手段：原文重設時 GPU 停、實體層退回 CPU；本文直接切換，代價以參數模擬", "核心機制照做：校準四項趨勢有三項與原文一致（待確認）"],
    ["Weaver [9]", "排程器依目前的保留量，限制每個時槽排多少工作；積壓超過門檻才多留，連續 30 個時槽用不到才少留",
     "沒有排程器：把同一套規則離線套在流量紀錄上，延後的工作寫進新的紀錄，實體層照它跑",
     "AI 讓出的速度：原文每個時槽都能讓；本文的訓練要等一步做完（50–390 ms）", "規則照做，讓出速度做不到；歸在哪一級待確認"],
], tn, tc)
set_box(sh(s17, "TextBox 3"), [
    "為什麼可以比：兩篇都在回答「留多少運算單元給實體層」，GPU 上放的也都是 LDPC 解碼。 [8][9]",
    "做不到完全重現的原因：YinYangRAN 沒有公開程式、用客製驅動；Weaver 要改基地台的排程器，執行環境未公開。",
    "兩篇原本同卡的 AI 都只有一種工作；放進本文的環境時，剩下的資源一律交給同一套訓練編排。",
], bn, bc)
set_src(sh(s17, "TextBox 4"), "來源：[8] YinYangRAN, INFOCOM 2024；[9] Weaver, arXiv 2026。")
addnote(s17, "11-27 重寫（P56）。級別是目前的判斷，尚待確認：YinYangRAN (2)、Weaver (3)→可到 (2)。YinYangRAN 校準用估計器 E 重跑，四項趨勢三項成立，"
             "第 1 項在 ε=0.1 以 0.8954 對 0.9 未達。Weaver 的差異見 06 檔第三部分差異表第 10 項。結果數字依決定不放頁面（P56 第 4 項）。")

# ---- 第 18 頁：訓練怎麼排 ----
sh(s18, "Title 1").text_frame.paragraphs[0].runs[0].text = "比較對象③　訓練怎麼排：各篇重現到哪裡"
set_header(sh(s18, "Table 2"), ["做法", "原文怎麼做", "本文怎麼做", "主要差別", "重現程度"])
set_table(sh(s18, "Table 2"), [1000000, 2250000, 2450000, 1500000, W - 7200000], [280000, 280000, 570000, 570000, 570000], [
    ["簡單基準", "—", "同時最多放固定幾個訓練，短的先做", "無", "—"],
    ["Corun（改用於訓練）[18]", "離線量表：一個重訓能配幾個推論；先到先做、不搶占", "角色對調：推論固定，離線量出最多能同時放幾個訓練；先到先做",
     "原文管推論的數量，本文管訓練的數量", "只借用想法"],
    ["GPUColo（內層）[21]", "內層每 4 秒依推論延遲調訓練的休息時間；外層每 100 秒調 MPS 份額（要重啟）", "內層照做；多個訓練共用同一個休息值；原樣與加同跑上限 3 兩種都跑",
     "外層不做", "核心機制照做：校準行為與原文一致（待確認）"],
    ["Mudi [23]", "延遲對份額的兩段直線模型；流量變化超過 50% 重算份額；守不住時暫停訓練", "三個部分都實作，用原文的 GPU 百分比；只放在不隔離",
     "量到的曲線不是兩段直線；改份額要重啟行程", "目前只借用想法，不隔離版跑完再定（待確認）"],
], tn, tc)
set_box(sh(s18, "TextBox 3"), [
    "接受「做不到完全重現」的四條標準： （P7） 不宣稱超出實際做到的；差異逐篇列表；改寫的版本先校準，確認看得到與原文相同的趨勢；做不到的部分當成發現來寫。",
    "重現程度分四種：完全重現（各篇都做不到）、核心機制照做、只借用想法、不適用。標「待確認」的是目前的判斷，重複次數補到 3 次後定稿。",
    "這幾篇原本的情境裡都沒有實體層這個變動來源。Ekya 不列入直接比較（它依精度收益決定訓練對象）。 （P1）",
], bn, bc)
set_src(sh(s18, "TextBox 4"), "來源：[18] Corun, Sensors 2024；[21] GPUColo, ICDCS 2024；[23] Mudi, EuroSys 2025。")
addnote(s18, "11-27 重寫（P56）。級別是目前的判斷，尚待確認：Corun (3)（P46 主對照用字面版）、GPUColo (2)、Mudi (3)。"
             "Mudi 改份額的代價（實測）：訓練每次重啟停 3.6–4.1 秒，推論的新份額約 3.5 秒才生效。原第 18 頁「兩個方向的設計方針」已在方法章第 10–14 頁，這裡不重複。")

# ---- 第 14 頁：不隔離照實寫 ----
s = prs.slides[13]
sh(s, "TextBox 2").text_frame.paragraphs[0].runs[0].text = "骨架相同；差在沒有專屬區，實體層只靠優先權"
t = sh(s, "Table 3").table
for row in t.rows:
    k = row.cells[0].text_frame.text
    if k.startswith("查哪一張表"): row.cells[2].text_frame.paragraphs[0].runs[0].text = "目前沿用同一張表（在隔離的條件下量的）"
    if k.startswith("放行訓練前看什麼"): row.cells[2].text_frame.paragraphs[0].runs[0].text = "同左；沒有另外針對實體層的檢查"
p2 = sh(s, "TextBox 4").text_frame.paragraphs[2]; r = p2.runs
assert r[1].text.startswith("多的那道檢查") and r[3].text.strip() == "[28]", [x.text for x in r]
r[1].text = "實體層沒有額外的保護："; r[2].text = "優先權只是提示、不是保證"
for x in r[4:]: p2._p.remove(x._r)
tail = copy.deepcopy(r[2]._r); r[3]._r.addnext(tail)
tail.find(NS + 't').text = "；目前量到的結果，不隔離時實體層都沒有達到 99.9%。要不要另外量一張表或加一道檢查，尚未決定。"
addnote(s, "11-27 修（P56 第 6 項）：原寫「預計另外量一張表、多一道實體層檢查」，兩件都還沒決定要不要做，改成照實寫。"
           "依據：11-26 不隔離量測（X9b）實體層超過 1 ms 的時槽 0.31–0.48%。")

# ---- 第 15 頁、目錄：章名 ----
def rep_any(slide, old, new):
    n = 0
    for x in slide.shapes:
        if not (x.has_text_frame or getattr(x, 'has_table', False)): continue
        for p in all_pars(x):
            for r in p.runs:
                if old in r.text: r.text = r.text.replace(old, new); n += 1
    assert n == 1, (old, n)
rep_any(prs.slides[14], "預計比較的演算法", "比較對象與重現程度")
rep_any(prs.slides[14], "（各篇能重現到什麼程度，正在逐篇查核）", "（各篇重現到什麼程度見下一章）")
s = prs.slides[1]; ps = sh(s, "TextBox 3").text_frame.paragraphs
ps[0].runs[0].text = "5　比較對象與重現程度"; ps[1].runs[0].text = "誰放在哪個方向比；各篇重現到哪裡、為何可接受"
assert ps[6].runs[0].text.endswith("備用頁")
for p in ps[6:8]: p._p.getparent().remove(p._p)

# ---- 刪舊版備用頁（第 35 頁起） ----
ids = prs.slides._sldIdLst; lst = list(ids)
assert len(lst) == 45 and "備用頁" in prs.slides[34].shapes.title.text_frame.text
for sid in lst[34:]: prs.part.drop_rel(sid.rId); ids.remove(sid)
prs.save(OUT); print("已輸出", OUT, len(prs.slides))
if "--render" in sys.argv:
    P4.OUT, P4.PNG_DIR = os.path.abspath(OUT), os.path.abspath("png_v216"); P4.render()
