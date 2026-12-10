import re
from xml.sax.saxutils import escape
p = "/tmp/claude-1000/s/525435210706/scratchpad/u72/d/ppt/slides/slide21.xml"
x = open(p).read()
E = 9144


def shape(nm):
    return re.search(r'<p:(sp|cxnSp)>(?:(?!</p:\1>).)*?name="%s".*?</p:\1>' % re.escape(nm), x, re.S)


def sub(nm, old, new):
    global x
    m = shape(nm)
    s = m.group(0)
    assert old in s, (nm, old)
    x = x[:m.start()] + s.replace(old, new) + x[m.end():]


# 1. 灰掉與 ③ 無關的元件
sub("Overview element 14", "39866B", "909AA4"); sub("Overview element 15", "435466", "909AA4")
sub("Overview element 30", "39866B", "909AA4"); sub("Overview element 31", "435466", "909AA4")
for n in (23, 36, 37, 38, 39):
    sub(f"Overview element {n}", "39866B", "C4CCD4")
sub("Overview element 49", "8190A1", "C4CCD4")
sub("Overview element 50", "8190A1", "C58D3D"); sub("Overview element 64", "39866B", "C58D3D")
# 2. 文字
sub("Overview element 34", "③ Micro-batch × 4 / step", "③ Micro-batch × 4 · worker-side")
sub("Title 1", "③ Micro-batch 重訓機制", "③ 重訓執行：Micro-batch 切分")
sub("TextBox 3", "重訓與推論共用 AI SM；換 SM 區於 Micro-batch 邊界生效。", "在重訓程式內接住兩個命令：① 的換 SM 區（片邊界）、② 的暫停（步邊界）。")
sub("TextBox 5", "開始／暫停／恢復執行、新資料（5%）與上一版模型權重。", "① 的 R、② 的開始／暫停／恢復、新資料（5%）與上一版模型權重。")

nid = [300]


def _id():
    nid[0] += 1
    return nid[0]


def rect(u, fill, line, dash=False, w=10160):
    X, Y, W, H = [int(v * E) for v in u]
    d = '<a:prstDash val="dash"/>' if dash else ''
    f = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{_id()}" name="P21 zoom {nid[0]}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{X}" y="{Y}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{f}'
            f'<a:ln w="{w}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill>{d}</a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr rtlCol="0" anchor="ctr"/><a:lstStyle/><a:p><a:pPr algn="ctr"/></a:p></p:txBody></p:sp>')


def text(u, t, sz, color, b=False, algn="l"):
    X, Y, W, H = [int(v * E) for v in u]
    bb = ' b="1"' if b else ''
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{_id()}" name="P21 zoom {nid[0]}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{X}" y="{Y}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="none" lIns="18288" rIns="18288" tIns="0" bIns="0" anchor="ctr"/><a:lstStyle/>'
            f'<a:p><a:pPr algn="{algn}"/><a:r><a:rPr lang="en-US" sz="{sz}"{bb}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/></a:rPr><a:t>{escape(t)}</a:t></a:r></a:p></p:txBody></p:sp>')


def line(x1, y1, x2, y2, color, dash=True, arrow=False, w=12700):
    fh = ' flipH="1"' if x2 < x1 else ''
    fv = ' flipV="1"' if y2 < y1 else ''
    X, Y = int(min(x1, x2) * E), int(min(y1, y2) * E)
    W, H = int(abs(x2 - x1) * E), int(abs(y2 - y1) * E)
    d = '<a:prstDash val="dash"/>' if dash else ''
    a = '<a:tailEnd type="triangle" w="sm" len="sm"/>' if arrow else ''
    return (f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{_id()}" name="P21 zoom {nid[0]}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>'
            f'<a:xfrm{fh}{fv}><a:off x="{X}" y="{Y}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{w}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{d}{a}</a:ln></p:spPr></p:cxnSp>')


S = []
# 3. 放大框（蓋在左側 Offline Preparation 欄；該欄與 ③ 無關）
S.append(rect((64, 208, 198, 140), "FFFFFF", "C58D3D", dash=True, w=12700))
S.append(text((70, 212, 186, 14), "Inside ③ AI Retraining worker", 850, "A56B23", b=True))
S.append(text((70, 228, 186, 12), "1 step = batch 64 = 4 micro-batches × 16", 680, "435466"))
for i in range(4):
    x0 = 78 + i * 42
    S.append(rect((x0, 246, 38, 20), "FFF1DD", "C58D3D"))
    S.append(text((x0, 246, 38, 20), "16", 700, "A56B23", algn="ctr"))
for xb in (118, 160, 202):
    S.append(line(xb, 240, xb, 272, "3977B5", dash=False, w=15875))
S.append(line(244, 236, 244, 276, "39866B", dash=False, w=25400))
S.append(line(72, 286, 90, 286, "3977B5", dash=False, w=15875))
S.append(text((94, 280, 166, 12), "switch SM partition (R ← ①)", 660, "3977B5"))
S.append(line(72, 302, 90, 302, "39866B", dash=False, w=25400))
S.append(text((94, 296, 166, 12), "pause check (← ②), step end", 660, "39866B"))
S.append(text((70, 316, 186, 12), "Beam only · 1 weight update / step", 660, "435466"))
S.append(text((70, 330, 186, 12), "cf. Gandiva mini-batch boundary [78]", 620, "909AA4"))
# 4. ① → ③ 的藍色控制線
S.append(line(562, 264, 612, 264, "3977B5"))
S.append(line(612, 264, 612, 318, "3977B5"))
S.append(line(612, 318, 625, 318, "3977B5", arrow=True))
x = x.replace("</p:spTree>", "".join(S) + "</p:spTree>", 1)
open(p, "w").write(x)
print("ok")
