import re
from xml.sax.saxutils import escape
D = "/tmp/claude-1000/s/525435210706/scratchpad/u72/d/ppt/"
E = 9144

# ---------- p21：標題與目標 ----------
p21 = D + "slides/slide21.xml"
x = open(p21).read()
for old, new in [("③ 重訓執行：Micro-batch 切分", "③ 可快速讓出 SM 的重訓執行機制"),
                 ("在重訓程式內接住兩個命令：① 的換 SM 區（片邊界）、② 的暫停（步邊界）。",
                  "第一層縮小 AI 區時，重訓不必等整步算完就換到新 SM 區，不佔住實體層要用的 SM；② 的暫停在步邊界執行。")]:
    assert x.count(old) == 1, old
    x = x.replace(old, new)
open(p21, "w").write(x)

# ---------- p22：重建 ----------
p22 = D + "slides/slide22.xml"
x = open(p22).read()
title = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Title 1".*?</p:sp>', x, re.S).group(0)
sub = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Subtitle".*?</p:sp>', x, re.S).group(0)
tbl = re.search(r'<p:graphicFrame>.*?</p:graphicFrame>', x, re.S).group(0)
title = title.replace("③ Micro-batch 切分與權重接續", "③ 做法：每步切成小片，換區不必等整步")
old = "波束每步切為 4 個 Micro-batches：換 SM 區於 Micro-batch 邊界生效，暫停於步邊界。"
assert old in sub
sub = sub.replace(old, "波束每步 64 筆切成 4 片 × 16 筆：片之間可換 SM 區（聽 ①），步之間檢查暫停（聽 ②）；一步仍只更新一次權重。")

# 表格：移到右上、縮寬到 445
cols = [55, 60, 112, 88, 130]
tbl = re.sub(r'<a:off x="\d+" y="\d+"/><a:ext cx="\d+" cy="\d+"/>',
             f'<a:off x="{495*E}" y="{170*E}"/><a:ext cx="{445*E}" cy="{102*E}"/>', tbl, count=1)
it = iter(cols)
tbl = re.sub(r'<a:gridCol w="\d+"', lambda m: f'<a:gridCol w="{next(it)*E}"', tbl)
hs = iter([30, 18, 18, 18, 18])
tbl = re.sub(r'<a:tr h="\d+"', lambda m: f'<a:tr h="{next(hs)*E}"', tbl)
tbl = tbl.replace('sz="850"', 'sz="800"').replace("讓出 p99（1／4 個行程）", "讓出 p99（1／4 作業）")

nid = [400]
ids = {}


def _id(key=None):
    nid[0] += 1
    if key:
        ids[key] = nid[0]
    return nid[0]


RPR = '<a:rPr lang="zh-TW" sz="{sz}"{b}><a:solidFill><a:srgbClr val="{c}"/></a:solidFill><a:latin typeface="Arial"/><a:ea typeface="Microsoft JhengHei"/></a:rPr>'


def paras(lines, algn):
    out = ""
    for t, sz, b, c in lines:
        out += (f'<a:p><a:pPr algn="{algn}"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef>'
                f'<a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r>{RPR.format(sz=sz, b=" b=\"1\"" if b else "", c=c)}'
                f'<a:t>{escape(t)}</a:t></a:r></a:p>')
    return out


def box(u, lines, prst="rect", fill="E8F3ED", line="708195", lw=12065, algn="ctr", key=None, name="P22", tb=False):
    X, Y, W, H = [int(v * E) for v in u]
    f = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    ln = f'<a:ln w="{lw}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
    i = _id(key)
    t = 'txBox="1"' if tb else ''
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{name} {i}"/><p:cNvSpPr {t}/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{X}" y="{Y}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>{f}{ln}</p:spPr>'
            f'<p:txBody><a:bodyPr rtlCol="0" anchor="ctr" wrap="square" lIns="22860" rIns="22860" tIns="0" bIns="0"/><a:lstStyle/>'
            f'{paras(lines, algn) if lines else "<a:p><a:pPr algn=\"ctr\"/></a:p>"}</p:txBody></p:sp>')


def text(u, t, sz=800, c="637487", b=False, algn="l", key=None):
    return box(u, [(t, sz, b, c)], fill=None, line=None, algn=algn, key=key, tb=True)


def hl(u, key):
    return box(u, None, fill=None, line="A77A34", lw=26670, key=key, name="P22 highlight")


def ln_(x1, y1, x2, y2, c="708195", arrow=True, w=12065, dash=False, key=None):
    fh = ' flipH="1"' if x2 < x1 else ''
    fv = ' flipV="1"' if y2 < y1 else ''
    X, Y = int(min(x1, x2) * E), int(min(y1, y2) * E)
    W, H = int(abs(x2 - x1) * E), int(abs(y2 - y1) * E)
    a = '<a:tailEnd type="triangle" w="sm" len="sm"/>' if arrow else ''
    d = '<a:prstDash val="dash"/>' if dash else ''
    i = _id(key)
    return (f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{i}" name="P22 line {i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>'
            f'<a:xfrm{fh}{fv}><a:off x="{X}" y="{Y}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{w}"><a:solidFill><a:srgbClr val="{c}"/></a:solidFill>{d}{a}</a:ln></p:spPr></p:cxnSp>')


INK, BLUE, GREEN = "334155", "3977B5", "39866B"
S = []
# ---------- (a) 流程圖 ----------
S.append(text((50, 142, 422, 18), "(a) Retraining Worker Loop", 1100, GREEN, True))
cx = 227
S.append(box((100, 164, 254, 23), [("Step start · batch 64 → 4 slices × 16", 950, True, INK)], prst="roundRect", fill="F0F3F6"))
S.append(ln_(cx, 187, cx, 195))
S.append(box((134, 195, 186, 40), [("Pause requested?", 930, True, INK), ("(← ②)", 850, False, GREEN)], prst="diamond", fill="FFF6E6", line="A77A34", key="d_pause"))
S.append(ln_(320, 215, 362, 215)); S.append(text((326, 202, 30, 12), "Yes", 800, GREEN))
S.append(box((362, 202, 100, 26), [("Hold until resume", 850, True, INK)], fill="FFF6E6", line="A77A34", key="b_hold"))
S.append(text((236, 234, 30, 12), "No", 800, "637487"))
S.append(ln_(cx, 235, cx, 245))
S.append(box((81, 245, 292, 26), [("Run slice k (16 samples) · accumulate gradient", 950, True, INK)], key="b_run"))
S.append(ln_(cx, 271, cx, 280))
S.append(box((81, 280, 292, 24), [("Sync: slice k finished on GPU", 950, True, INK)]))
S.append(ln_(cx, 304, cx, 313))
S.append(box((134, 313, 186, 40), [("R changed?", 930, True, INK), ("(← ①)", 850, False, BLUE)], prst="diamond", fill="FFF6E6", line="A77A34", key="d_r"))
S.append(ln_(320, 333, 362, 333)); S.append(text((326, 320, 30, 12), "Yes", 800, BLUE))
S.append(box((362, 318, 100, 30), [("Switch SM partition", 850, True, INK), ("Green Context", 800, False, BLUE)], fill="EAF1FA", line=BLUE, key="b_sw"))
S.append(ln_(412, 348, 412, 358, arrow=False)); S.append(ln_(412, 358, cx, 358, arrow=False))
S.append(text((236, 352, 30, 12), "No", 800, "637487"))
S.append(ln_(cx, 353, cx, 366))
S.append(box((134, 366, 186, 40), [("More slices?", 930, True, INK), ("k < 4", 850, False, INK)], prst="diamond", fill="FFF6E6", line="A77A34"))
S.append(ln_(134, 386, 62, 386, arrow=False)); S.append(ln_(62, 386, 62, 258, arrow=False)); S.append(ln_(62, 258, 81, 258))
S.append(text((66, 372, 60, 12), "Yes · k+1", 800, "637487"))
S.append(text((236, 405, 30, 12), "No", 800, "637487"))
S.append(ln_(cx, 406, cx, 416))
S.append(box((100, 416, 254, 24), [("Update weights once → next step", 950, True, INK)], prst="roundRect", fill="F0F3F6"))
S.append(ln_(100, 428, 44, 428, arrow=False)); S.append(ln_(44, 428, 44, 175, arrow=False)); S.append(ln_(44, 175, 100, 175))
S.append(text((365, 232, 108, 12), "step boundary", 800, GREEN, True))
S.append(text((365, 350, 108, 12), "slice boundary", 800, BLUE, True))

# ---------- (b) 取捨表 ----------
S.append(text((495, 150, 460, 18), "(b) How Many Slices? (load 2, one run each)", 1100, GREEN, True))
S.append(tbl)
S.append(text((495, 274, 445, 14), "2 片讓出不夠快（實體層超過 0.1%），8 片吞吐損失太大（達成率 21.5%）→ 取 4 片。", 800))

# ---------- (c) 例子 ----------
S.append(text((495, 294, 460, 18), "(c) Example: a request arrives in the middle of a step", 1100, GREEN, True))
X0, X1 = 505, 745
rows = [
    ("m = 1 · no slicing", BLUE, 1, X1, "SM switch waits until the whole step ends: p99 37 ms (113 ms with 4 jobs)"),
    ("m = 4 · 4 slices × 16", BLUE, 4, 625, "switch at the end of the current slice: p99 11 ms (30 ms with 4 jobs)"),
    ("Pause request from ②", GREEN, 4, X1, "pause still waits for the step end: all 4 slices run, weights updated once"),
]
groups = []
for r, (lab, col, n, xe, desc) in enumerate(rows):
    y0 = 314 + r * 52
    g0 = nid[0] + 1
    S.append(text((X0 - 5, y0, 300, 13), lab, 850, INK, True))
    w = (X1 - X0) / n
    for k in range(n):
        S.append(box((X0 + k * w, y0 + 15, w, 16), [("step (64)" if n == 1 else "16", 800, False, "A56B23")], fill="FFF1DD", line="C58D3D", lw=10160))
    S.append(box((571, y0 + 9, 10, 7), None, prst="triangle", fill=col, line=None).replace('<a:xfrm>', '<a:xfrm flipV="1">', 1))
    S.append(text((585, y0 + 3, 160, 10), "SM switch request (← ①)" if col == BLUE else "pause request (← ②)", 750, col))
    if r == 2:
        S.append(ln_(X1, y0 + 11, X1, y0 + 35, c=GREEN, arrow=False, w=28575))
    S.append(ln_(576, y0 + 35, xe, y0 + 35, c=col, w=15875))
    S.append(text((X0 - 5, y0 + 37, 440, 12), desc, 800, "637487"))
    groups.append(list(range(g0, nid[0] + 1)))
# 亮框
S.append(hl((491, 199, 453, 20), "h_t1"))
S.append(hl((491, 235, 453, 20), "h_t4"))
for r in range(3):
    S.append(hl((491, 312 + r * 52, 453, 50), f"h_e{r}"))
S.append(hl((130, 311, 336, 44), "h_flow_sw"))
S.append(hl((130, 193, 336, 44), "h_flow_pause"))
# 頁底
S.append(text((50, 500, 900, 16), "權重接續：每次重訓從上一版權重接著練（每次多約 0.11 s）。只有波束切片；QoE、流量模型一步很短，不切。", 850, "637487"))

body = title + sub + "".join(S)
head = x[:x.find('<p:spTree>')]
tree_open = re.search(r'<p:spTree>.*?</p:grpSpPr>', x, re.S).group(0)
tail = x[x.find('</p:spTree>'):]

# ---------- 動畫（三下） ----------
cid = [2]


def c():
    cid[0] += 1
    return cid[0]


def eff(spid, show, node):
    cls, val = ("entr", "visible") if show else ("exit", "hidden")
    return (f'<p:par><p:cTn id="{c()}" presetID="1" presetClass="{cls}" presetSubtype="0" fill="hold" nodeType="{node}">'
            f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:set><p:cBhvr><p:cTn id="{c()}" dur="1" fill="hold">'
            f'<p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
            f'<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="{val}"/></p:to></p:set>'
            f'</p:childTnLst></p:cTn></p:par>')


def click(items):
    out = f'<p:par><p:cTn id="{c()}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
    out += f'<p:par><p:cTn id="{c()}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
    for k, (spid, show) in enumerate(items):
        out += eff(spid, show, "clickEffect" if k == 0 else "withEffect")
    return out + '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'


k1 = [(s, True) for s in groups[0]] + [(ids["h_e0"], True), (ids["h_t1"], True)]
k2 = [(s, True) for s in groups[1]] + [(ids["h_e1"], True), (ids["h_t4"], True), (ids["h_flow_sw"], True),
                                       (ids["h_e0"], False), (ids["h_t1"], False)]
k3 = [(s, True) for s in groups[2]] + [(ids["h_e2"], True), (ids["h_flow_pause"], True),
                                       (ids["h_e1"], False), (ids["h_t4"], False), (ids["h_flow_sw"], False)]
seq = click(k1) + click(k2) + click(k3)
timing = ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
          '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>' + seq +
          '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
          '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
assert '<p:timing' not in tail
tail = tail.replace('</p:clrMapOvr>', '</p:clrMapOvr>' + timing, 1)
open(p22, "w").write(head + tree_open + body + tail)
print("p22 ok shapes", nid[0] - 400, "groups", [len(g) for g in groups])

# ---------- 備註 ----------
for f, note in [("notesSlides/notesSlide49.xml", "【v2.1.72】標題改為「③ 可快速讓出 SM 的重訓執行機制」，目標補上為什麼需要：第一層縮小 AI 區時，不必等整步算完就換區。架構圖只亮重訓框與 AI 分區；新增 ① → 重訓框的藍色虛線（換 SM 區命令），② → 重訓框綠線（暫停命令）；左側放大框畫出一步 4 片、片間換區、步末檢查暫停。"),
                ("notesSlides/notesSlide14.xml", "【v2.1.72】改為與 ①②（p18、p20）同格式：(a) 重訓程式每步迴圈流程圖、(b) 切幾片的取捨表（負載 2，各一輪）、(c) 三下動畫例子：第 1 下不切要等整步（37 ms／113 ms）、第 2 下切 4 片在片尾換區（11 ms／30 ms）、第 3 下 ② 的暫停仍在步邊界。權重接續縮為頁底一行。")]:
    p = D + f
    y = open(p).read()
    m = re.search(r'<p:sp>(?:(?!</p:sp>).)*?type="body".*?</p:sp>', y, re.S)
    j = m.start() + m.group(0).rfind('</p:txBody>')
    add = f'<a:p><a:r><a:rPr lang="zh-TW"/><a:t>{escape(note)}</a:t></a:r></a:p>'
    y = y[:j] + add + y[j:]
    open(p, "w").write(y)
print("notes ok")
