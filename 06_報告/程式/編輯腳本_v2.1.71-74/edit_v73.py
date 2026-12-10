import os, re, sys
sys.path.insert(0, "/tmp/claude-1000/s/525435210706/scratchpad")
from helpers73 import *
import helpers73 as H
D = "/tmp/claude-1000/s/525435210706/scratchpad/u73/d/"
P = D + "ppt/"


def rw(f, pairs):
    x = open(P + f).read()
    for o, n in pairs:
        assert x.count(o) >= 1, (f, o)
        x = x.replace(o, n)
    open(P + f, "w").write(x)


# ---------- 1. 結構：刪 slide21、slide22 移到 slide14 之後 ----------
pres = open(P + "presentation.xml").read()
rels = open(P + "_rels/presentation.xml.rels").read()
rid = {m.group(2): m.group(1) for m in re.finditer(r'<Relationship Id="(rId\d+)"[^>]*Target="slides/(slide\d+)\.xml"', rels)}
if not rid:
    rid = {m.group(1): m.group(2) for m in re.finditer(r'Target="slides/(slide\d+)\.xml"[^>]*Id="(rId\d+)"', rels)}
r21, r22, r14 = rid["slide21"], rid["slide22"], rid["slide14"]
e21 = re.search(r'<p:sldId [^>]*r:id="%s"/>' % r21, pres).group(0)
e22 = re.search(r'<p:sldId [^>]*r:id="%s"/>' % r22, pres).group(0)
e14 = re.search(r'<p:sldId [^>]*r:id="%s"/>' % r14, pres).group(0)
pres = pres.replace(e21, "").replace(e22, "").replace(e14, e14 + e22)
open(P + "presentation.xml", "w").write(pres)
rels = re.sub(r'<Relationship [^>]*Target="slides/slide21\.xml"/>', "", rels)
open(P + "_rels/presentation.xml.rels", "w").write(rels)
ct = open(D + "[Content_Types].xml").read()
ct = re.sub(r'<Override PartName="/ppt/slides/slide21\.xml"[^>]*/>', "", ct)
ct = re.sub(r'<Override PartName="/ppt/notesSlides/notesSlide49\.xml"[^>]*/>', "", ct)
open(D + "[Content_Types].xml", "w").write(ct)
for f in ["slides/slide21.xml", "slides/_rels/slide21.xml.rels", "notesSlides/notesSlide49.xml", "notesSlides/_rels/notesSlide49.xml.rels"]:
    os.remove(P + f)
for f in os.listdir(P + "slides/_rels"):
    assert "slide21.xml" not in open(P + "slides/_rels/" + f).read() or f == "slide21.xml.rels", f

# ---------- 2. 文字 ----------
for f in ["slides/slide13.xml", "slides/slide17.xml", "slides/slide19.xml"]:
    rw(f, [("③ Micro-batch × 4 / step", "Micro-batch yield points")])
rw("slides/slide14.xml", [("基於 Green Context 的 SM 資源分割", "執行機制一：把 SM 切成隔離的區（Green Context）")])
rw("slides/slide45.xml", [("③ 重訓", "執行機制")])

# ---------- 3. slide22 重建 ----------
x = open(P + "slides/slide22.xml").read()
title = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Title 1".*?</p:sp>', x, re.S).group(0)
sub = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Subtitle".*?</p:sp>', x, re.S).group(0)
tbl = re.search(r'<p:graphicFrame>.*?</p:graphicFrame>', x, re.S).group(0)
title = title.replace("③ 做法：每步切成小片，換區不必等整步", "執行機制二：讓重訓換區不必等整步（Micro-batch）")
sub = sub.replace("波束每步 64 筆切成 4 片 × 16 筆：片之間可換 SM 區（聽 ①），步之間檢查暫停（聽 ②）；一步仍只更新一次權重。",
                  "只改訓練迴圈：每步 64 筆切成 4 片 × 16 筆、梯度累加後更新一次權重；模型本身不動。片之間可換 SM 區，步之間檢查暫停。")
H.nid[0] = 400
INK, BLUE, GREEN, OR, ORL, GR = "334155", "3977B5", "39866B", "A56B23", "C58D3D", "435466"
S = []
# (a) 模型圖
S.append(text((50, 142, 425, 18), "(a) Beam-Model Training Step: What Is Changed", 1100, GREEN, True))
S.append(box((120, 164, 210, 20), [("Batch 64 × (2 × 64 × 64) channel input", 850, True, INK)], fill="F3F4F6", line="C6CDD4"))
for k in range(4):
    xk = 120 + k * 54
    S.append(ln_(225, 184, xk + 21, 194, c=ORL, w=9525))
    S.append(box((xk, 194, 48, 18), [(f"slice {k+1} · 16", 800, True, OR)], fill="FFF1DD", line=ORL, lw=12700))
S.append(ln_(225, 212, 225, 222, c="708195"))
layers = [("Conv block 1 · (Conv3×3–BN–ReLU)×2 · 96 ch · 64×64", 222),
          ("Conv block 2 · 192 ch · 32×32", 246),
          ("Conv block 3 · 384 ch · 16×16", 270),
          ("Conv block 4 · 768 ch · 8×8", 294),
          ("Global avg-pool → FC 768 → 64 beams", 318),
          ("Cross-entropy loss", 342)]
for i, (t, y) in enumerate(layers):
    S.append(box((120, y, 210, 20), [(t, 820, False, GR)], fill="F3F4F6", line="C6CDD4"))
    if i < len(layers) - 1:
        S.append(ln_(225, y + 20, 225, y + 24, c="708195", arrow=False))
# 左側括號：模型不動
S.append(ln_(110, 222, 110, 362, c="909AA4", arrow=False, w=12700))
S.append(ln_(110, 222, 116, 222, c="909AA4", arrow=False)); S.append(ln_(110, 362, 116, 362, c="909AA4", arrow=False))
S.append(text((40, 280, 68, 26), "model\nunchanged", 800, "909AA4", True, algn="r"))
S.append(text((44, 300, 64, 12), "11 M params", 750, "909AA4", algn="r"))
# 右側：反向、累加、讓出點、更新
S.append(ln_(338, 352, 338, 232, c=ORL, dash=True))
S.append(text((341, 232, 20, 12), "", 700, OR))
S.append(box((348, 222, 122, 30), [("backward per slice", 820, True, OR), ("accumulate grad (× 1/4)", 800, False, OR)], fill="FFF1DD", line=ORL, lw=12700))
S.append(box((348, 260, 122, 36), [("after slice 1–3:", 800, True, BLUE), ("sync · switch partition", 800, False, BLUE), ("if R changed (← ①)", 800, False, BLUE)], fill="EAF1FA", line=BLUE, lw=12700))
S.append(box((348, 304, 122, 24), [("optimizer step × 1 (AdamW)", 800, False, GR)], fill="F3F4F6", line="C6CDD4"))
S.append(box((348, 336, 122, 26), [("step end: pause check", 800, True, GREEN), ("(← ②)", 800, False, GREEN)], fill="EAF4EE", line=GREEN, lw=12700))
S.append(ln_(409, 252, 409, 260, c="708195")); S.append(ln_(409, 296, 409, 304, c="708195")); S.append(ln_(409, 328, 409, 336, c="708195"))
# 圖例
ly = 378
S.append(box((60, ly + 2, 10, 8), None, fill="FFF1DD", line=ORL)); S.append(text((73, ly, 160, 12), "changed: training loop only (a few lines)", 780, GR))
S.append(box((250, ly + 2, 10, 8), None, fill="F3F4F6", line="C6CDD4")); S.append(text((263, ly, 200, 12), "unchanged: model, loss, optimizer", 780, GR))
S.append(text((60, ly + 16, 410, 12), "Only the beam model is sliced; BatchNorm sees 16 instead of 64 samples (approximation).", 760, "637487"))

# (b) 表
S.append(text((495, 150, 460, 18), "(b) How Many Slices? (load 2, one run each)", 1100, GREEN, True))
S.append(tbl)
S.append(text((495, 274, 445, 14), "2 片讓出不夠快（實體層超過 0.1%），8 片吞吐損失太大（達成率 21.5%）→ 取 4 片。", 800))
# (c) 靜態時間軸
S.append(text((495, 296, 460, 18), "(c) SM Switch Request in the Middle of a Step", 1100, GREEN, True))
X0, X1 = 505, 745
for r, (lab, n, xe, desc) in enumerate([
        ("m = 1 · no slicing", 1, X1, "waits until the whole step ends: p99 37 ms (113 ms with 4 jobs)"),
        ("m = 4 · 4 slices × 16", 4, 625, "switches at the end of the current slice: p99 11 ms (30 ms with 4 jobs)")]):
    y0 = 318 + r * 56
    S.append(text((X0 - 5, y0, 300, 13), lab, 850, INK, True))
    w = (X1 - X0) / n
    for k in range(n):
        S.append(box((X0 + k * w, y0 + 15, w, 16), [("step (64)" if n == 1 else "16", 800, False, OR)], fill="FFF1DD", line=ORL, lw=10160))
    S.append(box((571, y0 + 9, 10, 7), None, prst="triangle", fill=BLUE, line=None).replace('<a:xfrm>', '<a:xfrm flipV="1">', 1))
    S.append(text((585, y0 + 3, 160, 10), "SM switch request (← ①)", 750, BLUE))
    S.append(ln_(576, y0 + 35, xe, y0 + 35, c=BLUE, w=15875))
    S.append(text((X0 - 5, y0 + 37, 440, 12), desc, 800, "637487"))
S.append(text((50, 500, 900, 16), "權重接續：每次重訓從上一版權重接著練（每次多約 0.11 s）。", 850, "637487"))

body = title + sub + "".join(S)
head = x[:x.find('<p:spTree>')]
tree_open = re.search(r'<p:spTree>.*?</p:grpSpPr>', x, re.S).group(0)
tail = x[x.find('</p:spTree>'):]
tail = re.sub(r'<p:timing>.*?</p:timing>', '', tail, flags=re.S)
open(P + "slides/slide22.xml", "w").write(head + tree_open + body + tail)

# 多行文字（\n）拆段
y = open(P + "slides/slide22.xml").read()
y = y.replace("model\nunchanged", "model unchanged")
open(P + "slides/slide22.xml", "w").write(y)

# ---------- 4. 備註 ----------
n = open(P + "notesSlides/notesSlide14.xml").read()
old = re.search(r'<a:p><a:r><a:rPr lang="zh-TW"/><a:t>【v2\.1\.72】.*?</a:p>', n, re.S).group(0)
n = n.replace(old, '<a:p><a:r><a:rPr lang="zh-TW"/><a:t>' + escape(
    "【v2.1.73】Micro-batch 改列為「執行機制二」（與 Green Context 同層級的工具，不是第三層演算法），移到 Green Context 頁之後；原 ③ 架構聚焦頁刪除。"
    "左圖為波束模型（B11M，四個卷積區塊＋全域平均池化＋全連接，約 11 M 參數）：只改訓練迴圈（切 4 片、梯度累加 ×1/4、片間讓出點、步末暫停檢查），模型、損失、最佳化器不動。"
    "BatchNorm 每片只看 16 筆，屬近似。右表為負載 2 各一輪；右下時間軸為微基準 p99。") + '</a:t></a:r></a:p>')
open(P + "notesSlides/notesSlide14.xml", "w").write(n)
print("done shapes", H.nid[0] - 400)
