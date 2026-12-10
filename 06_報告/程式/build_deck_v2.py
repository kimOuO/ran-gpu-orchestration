#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""產生「O-RAN邊緣GPU編排_研究介紹簡報_v2.2.pptx」（第 1–10 頁依使用者 v2.1.1 的骨架重做，其餘頁沿用 v1）。

用法：
    python3 build_deck_v2.py            # 只產生 pptx
    python3 build_deck_v2.py --render   # 另外轉 PDF 再轉成 png_v2/slide_XX.png

做法：以舊版簡報當模板（只沿用母片、版面、配色），刪掉全部舊投影片後重新加頁。
舊版檔案只讀不寫。內容來源：方法計畫討論/待解決問題.md（P1–P32）、08、03、01_v2、07、
論文搜尋/00_總表.md 與各篇筆記。筆記中核對程度不是「讀過全文」者，在簡報上標〔待核對〕。
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "(舊版)O-RAN邊緣GPU編排_介紹簡報.pptx")
OUT = os.path.join(HERE, "O-RAN邊緣GPU編排_研究介紹簡報_v2.2.pptx")
PNG_DIR = os.path.join(HERE, "png_v2")

FONT = "微軟正黑體"
NAVY = RGBColor(0x33, 0x5B, 0x74)   # 舊版標題色
GRAY = RGBColor(0x52, 0x51, 0x4E)   # 舊版內文色
MUTE = RGBColor(0x6B, 0x7F, 0x8E)   # 引用編號、決策編號
RED = RGBColor(0xB0, 0x3A, 0x2E)    # 待核對、待確認
CYAN = RGBColor(0x1C, 0xAD, 0xE4)   # 模板的強調色
HEAD_FILL = RGBColor(0xDC, 0xE6, 0xEE)
BAND_FILL = RGBColor(0xF4, 0xF6, 0xF8)
CARD_FILL = RGBColor(0xEE, 0xF3, 0xF7)
WARM_FILL = RGBColor(0xFB, 0xF1, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

L, R = 0.5, 9.5          # 內容左右邊界（吋）
TOP, BOT = 1.22, 4.68    # 內容上下邊界；右下角 4.7 吋以下是實驗室標誌


# ---------------------------------------------------------------- 文字工具
def _set_font(run, size, color=GRAY, bold=False, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = FONT
    f.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", FONT)


TOKEN = re.compile(r"(\*\*.+?\*\*|\[\d+\]|〔.+?〕|⟦.+?⟧)")


def rich(par, text, size, color=GRAY, bold=False, italic=False):
    """小標記：**粗體**、[n] 引用編號、〔待核對〕紅字、⟦P32⟧ 灰色小標。"""
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok.startswith("**"):
            _set_font(_run(par, tok[2:-2]), size, NAVY, True, italic)
        elif re.fullmatch(r"\[\d+\]", tok):
            _set_font(_run(par, tok), max(size - 1.5, 7), MUTE, False, False)
        elif tok.startswith("〔"):
            _set_font(_run(par, tok), max(size - 1, 7), RED, True, False)
        elif tok.startswith("⟦"):
            _set_font(_run(par, "（" + tok[1:-1] + "）"), max(size - 1.5, 7), MUTE, False, False)
        else:
            _set_font(_run(par, tok), size, color, bold, italic)


def _run(par, text):
    r = par.add_run()
    r.text = text
    return r


def textbox(slide, x, y, w, h, paras, size=11, anchor=MSO_ANCHOR.TOP, margin=0.04,
            line=1.12, after=3):
    """paras：字串或 dict(t=文字, size, bold, italic, color, bullet, indent, after, align)。"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, "margin_" + side, Inches(margin))
    first = True
    for p in paras:
        if isinstance(p, str):
            p = {"t": p}
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        par.line_spacing = p.get("line", line)
        par.space_after = Pt(p.get("after", after))
        par.alignment = p.get("align", PP_ALIGN.LEFT)
        ind = p.get("indent", 0)
        txt = p["t"]
        if p.get("bullet"):
            txt = p["bullet"] + " " + txt
            pPr = par._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.2 + ind))))
            pPr.set("indent", str(int(-Inches(0.2))))
        else:
            pPr = par._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(ind))))
            pPr.set("indent", "0")
        rich(par, txt, p.get("size", size), p.get("color", GRAY), p.get("bold", False),
             p.get("italic", False))
    return tb


def card(slide, x, y, w, h, fill=CARD_FILL, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def quote(slide, x, y, w, h, en, src, size=9.5):
    """英文原文引句卡片（不翻譯）。"""
    card(slide, x, y, w, h)
    textbox(slide, x + 0.08, y + 0.04, w - 0.16, h - 0.08, [
        {"t": "“" + en + "”", "italic": True, "size": size, "color": NAVY, "after": 2},
        {"t": "— " + src, "size": max(size - 1.5, 7.5), "color": MUTE, "after": 0},
    ], anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, w, ratios, rows, size=9, head_size=None, row_h=0.26):
    n_r, n_c = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
    tbl = gf.table
    tot = float(sum(ratios))
    for i, r in enumerate(ratios):
        tbl.columns[i].width = Emu(int(Inches(w) * r / tot))
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Inches(row_h)
        for ci, val in enumerate(row):
            c = tbl.cell(ri, ci)
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = HEAD_FILL if ri == 0 else (WHITE if ri % 2 else BAND_FILL)
            tf = c.text_frame
            tf.word_wrap = True
            lines = val.split("\n")
            for li, ln in enumerate(lines):
                par = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                par.line_spacing = 1.05
                if ri == 0:
                    rich(par, ln, head_size or size, NAVY, True)
                else:
                    rich(par, ln, size, GRAY, False)
    return gf


OLD_BODY = RGBColor(0x0B, 0x0B, 0x0B)   # 舊版條目文字色
OLD_CITE = RGBColor(0x52, 0x51, 0x4E)   # 舊版句尾引用編號色
_CITE_TAIL = re.compile(r"^(.*?)\s*((?:\[\d+\])+)$", re.S)


def old_body(slide, sections, size=11.5, x=L, y=1.25, w=9.0, h=3.4, head_size=13):
    """舊版簡報的內文格式：整頁寬、粗體小標分段、編號條目、句尾灰色小編號。
    sections＝[(小標, [條目, …]), …]；條目可用 **粗體開頭**，句尾的 [n] 會縮成灰色小字。"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, "margin_" + side, Inches(0.04))
    first = True
    for head, items in sections:
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        par.line_spacing = 1.2
        par.space_after = Pt(4)
        if not first:
            par.space_before = Pt(12)
        first = False
        hp = par._p.get_or_add_pPr()   # 小標明確設成不縮排，否則轉檔時會沿用上一段條目的縮排
        hp.set("marL", "0")
        hp.set("indent", "0")
        _set_font(_run(par, head), head_size, NAVY, True)
        for i, item in enumerate(items, 1):
            par = tf.add_paragraph()
            par.line_spacing = 1.3
            par.space_after = Pt(4)
            pPr = par._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.24))))
            pPr.set("indent", str(int(-Inches(0.24))))
            m = _CITE_TAIL.match(item)
            body, cites = (m.group(1), m.group(2)) if m else (item, "")
            _set_font(_run(par, "%d. " % i), size, NAVY, True)
            for k, seg in enumerate(body.split("**")):
                if seg:
                    if k % 2:
                        _set_font(_run(par, seg), size, NAVY, True)
                    else:
                        _set_font(_run(par, seg), size, OLD_BODY, False)
            if cites:
                _set_font(_run(par, "  " + cites), size - 2.5, OLD_CITE, False)
    return tb


def source_line(slide, text, y=4.74, w=7.6, size=8):
    textbox(slide, L, y, w, 0.42, [{"t": text, "size": size, "color": MUTE, "after": 0}], line=1.05)


def heading(slide, x, y, w, text, size=12):
    textbox(slide, x, y, w, 0.3, [{"t": text, "size": size, "bold": True, "color": NAVY, "after": 0}])


def box(slide, x, y, w, h, text, size=9.5, fill=CARD_FILL, color=GRAY, bold=False, line=NAVY,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.12
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line
    sh.line.width = Pt(1)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, "margin_" + side, Inches(0.04))
    for i, ln in enumerate(text.split("\n")):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = PP_ALIGN.CENTER
        par.line_spacing = 1.05
        rich(par, ln, size, color, bold)
    return sh


def arrow(slide, x1, y1, x2, y2, label=None, lx=None, ly=None, color=NAVY):
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    cn.line.color.rgb = color
    cn.line.width = Pt(1.25)
    ln = cn.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    if label:
        textbox(slide, lx, ly, 1.2, 0.24, [{"t": label, "size": 8.5, "color": NAVY, "bold": True, "after": 0}])
    return cn


# ---------------------------------------------------------------- 舊版簡報的排版（第 1–10 頁用）
# 數值都是從「(舊版)O-RAN邊緣GPU編排_介紹簡報.pptx」讀出來的：
#   字型：latin／東亞皆「微軟正黑體」（主題字型為 Arial／新細明體，舊版每個 run 都明確指定微軟正黑體）
#   標題 26 pt 粗體 335B74；小標 12 pt 粗體 335B74，行距 120%，段前 6 pt、段後 3 pt，marL 201168、indent -182880、項目符號「•」
#   條目 10.4 pt 0B0B0B，行距 130%，段後 2 pt，marL 640080、無項目符號，編號「1. 」寫在文字裡；條目開頭可用 335B74 粗體
#   句尾引用編號 7.9 pt 52514E，前面空兩格；表格與時間軸裡的引用編號 7.2 pt
#   收束段（舊版的「共同點」）10.5 pt，行距 138%，段後 5 pt
#   文字框 x 0.5、y 1.25、寬 9.0 吋，四邊內距 0，依文字自動調整高度
#   表格：表頭底色 F2F4F6、9 pt 粗體 335B74；內文列白／DFE3E5 交錯、9 pt 0B0B0B；儲存格內距左右 45720、上下 13716，垂直置中
#   時間軸：線寬 3 pt 335B74；圓點 0.2 吋、填色 2683C6、白邊 2 pt；日期 9.5 pt 粗體置中；說明 8.8 pt、行距 118%
OB = RGBColor(0x0B, 0x0B, 0x0B)
OC = RGBColor(0x52, 0x51, 0x4E)
OBLUE = RGBColor(0x26, 0x83, 0xC6)
O_HEAD = RGBColor(0xF2, 0xF4, 0xF6)
O_BAND = RGBColor(0xDF, 0xE3, 0xE5)
O_X, O_Y, O_W = 0.5, 1.25, 9.0
_OTOK = re.compile(r"(\*\*.+?\*\*|(?:\[\d+\])+)")


def _owidth(text, size):
    """估文字寬度（吋）：全形字 1 個字寬、其餘 0.55 個字寬。只用來估行數排版面。"""
    t = text.replace("**", "")
    cites = "".join(re.findall(r"(?:\[\d+\])+", t))
    t = re.sub(r"\s*(?:\[\d+\])+", "", t)
    n = sum(1.0 if ord(ch) > 0x2E7F else 0.55 for ch in t)
    return (n * size + (len(cites) * 0.55 + 1) * max(size - 2.5, 7) * bool(cites)) / 72.0


def _olines(text, size, width):
    import math
    # 0.95：中英文之間的間距讓實際每行字數略少
    return max(1, int(math.ceil(_owidth(text, size) / max(width * 0.97, 0.1) - 1e-6)))


_NAT = 1.2   # 字型本身的行高約為字級的 1.2 倍（轉檔用 Noto Sans CJK 實測；微軟正黑體略高）


def orich(par, text, size, color=OB, bold=False, cite=None):
    """**粗體** → 335B74 粗體；[n] → 灰色小編號（句尾前空兩格，句中前空一格）。"""
    cite = cite if cite is not None else round(size - 2.5, 2)
    toks = [t for t in _OTOK.split(text) if t]
    for i, tok in enumerate(toks):
        if tok.startswith("**"):
            _set_font(_run(par, tok[2:-2]), size, NAVY, True)
        elif tok.startswith("[") and re.fullmatch(r"(?:\[\d+\])+", tok):
            lead = "  " if i == len(toks) - 1 else " "
            _set_font(_run(par, lead + tok), cite, OC, False)
        else:
            if i + 1 < len(toks) and toks[i + 1].startswith("["):
                tok = tok.rstrip()
            _set_font(_run(par, tok), size, color, bold)


def _oppr(par, marL, indent, line, bef=None, aft=None, bullet=None, align=None):
    pPr = par._p.get_or_add_pPr()
    pPr.set("marL", str(int(marL)))
    pPr.set("indent", str(int(indent)))
    par.line_spacing = line
    if bef is not None:
        par.space_before = Pt(bef)
    if aft is not None:
        par.space_after = Pt(aft)
    if align is not None:
        par.alignment = align
    if bullet:
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    else:
        pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def _obox(slide, x, y, w, h=0.3, anchor=MSO_ANCHOR.TOP):
    from pptx.enum.text import MSO_AUTO_SIZE
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, "margin_" + side, 0)
    return tb, tf


def otext(slide, blocks, x=O_X, y=O_Y, w=O_W, size=10.4):
    """舊版內文框。blocks＝[(種類, 文字), …]；回傳估計的下緣 y（吋），用來接下一個物件。
    種類：h 小標｜i 編號條目（遇到小標重新編號）｜p 收束段｜n 註解｜lead 頁首強調句｜c 貢獻段。"""
    tb, tf = _obox(slide, x, y, w)
    first, num, yy = True, 0, y
    for kind, text in blocks:
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        if kind == "h":
            num = 0
            _oppr(par, 201168, -182880, 1.2, 6, 3, bullet=True)
            _set_font(_run(par, text), 12, NAVY, True)
            yy += ((0 if first else 6) + 3 + 12 * 1.2 * _NAT * _olines(text, 12, w - 0.22)) / 72.0
        elif kind == "i":
            num += 1
            _oppr(par, 640080, 0, 1.3, None, 2)
            # 粗體開頭若是英數字，轉檔時編號後面少了中英文之間的自動間距，會和編號黏在一起；多補一格對齊其他條
            gap = "  " if re.match(r"\*\*[A-Za-z0-9]", text) else " "
            orich(par, "%d.%s%s" % (num, gap, text), size)
            yy += (2 + size * 1.3 * _NAT * _olines("%d. %s" % (num, text), size, w - 0.7)) / 72.0
        elif kind == "i0":
            _oppr(par, 640080, 0, 1.3, None, 4)
            orich(par, text, size)
            yy += (4 + size * 1.3 * _NAT * _olines(text, size, w - 0.7)) / 72.0
        elif kind == "p":
            _oppr(par, 640080, 0, 1.38, None, 5)
            orich(par, text, 10.5, cite=8.0)
            yy += (5 + 10.5 * 1.38 * _NAT * _olines(text, 10.5, w - 0.7)) / 72.0
        elif kind == "n":
            _oppr(par, 0, 0, 1.2, 4, 0)
            orich(par, text, 8.5, color=OC, cite=7.2)
            yy += (4 + 8.5 * 1.2 * _NAT * _olines(text, 8.5, w)) / 72.0
        elif kind == "lead":
            _oppr(par, 0, 0, 1.2, None, 5)
            _set_font(_run(par, text), 13.5, OBLUE, True)
            yy += (5 + 13.5 * 1.2 * _NAT * _olines(text, 13.5, w)) / 72.0
        elif kind == "c":
            _oppr(par, 201168, -201168, 1.22, None, 12)
            orich(par, text, 11.5, cite=8.5)
            yy += (12 + 11.5 * 1.22 * _NAT * _olines(text, 11.5, w - 0.22)) / 72.0
        first = False
    return yy


def otable(slide, rows, ratios, x=O_X, y=O_Y, w=O_W, size=9, row_h=0.3, center=()):
    """舊版表格樣式。回傳估計的下緣 y（吋）。center＝要置中的欄號。"""
    n_r, n_c = len(rows), len(rows[0])
    tot = float(sum(ratios))
    widths = [w * r / tot for r in ratios]
    heights = []
    for row in rows:
        ln = 1
        for ci, val in enumerate(row):
            ln = max(ln, sum(_olines(part, size, widths[ci] - 0.12) for part in val.split("\n")))
        heights.append(max(row_h, (ln * size * 1.2 * _NAT + 6) / 72.0))
    gf = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(sum(heights)))
    tbl = gf.table
    for i in range(n_c):
        tbl.columns[i].width = Emu(int(Inches(widths[i])))
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Inches(heights[ri])
        for ci, val in enumerate(row):
            c = tbl.cell(ri, ci)
            c.margin_left = c.margin_right = Emu(45720)
            c.margin_top = c.margin_bottom = Emu(13716)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = O_HEAD if ri == 0 else (WHITE if ri % 2 else O_BAND)
            tf = c.text_frame
            tf.word_wrap = True
            for li, ln in enumerate(val.split("\n")):
                par = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                par.alignment = PP_ALIGN.CENTER if ci in center else PP_ALIGN.LEFT
                if ri == 0:
                    _set_font(_run(par, ln), size, NAVY, True)
                else:
                    orich(par, ln, size, cite=7.2)
    return y + sum(heights)


def otimeline(slide, y_line, nodes, x=0.7, w=8.6):
    """舊版第 3 頁的時間軸。nodes＝[(日期, 文獻簡稱, 說明, 引用編號), …]。回傳估計的下緣 y。"""
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y_line), Inches(x + w), Inches(y_line))
    cn.line.color.rgb = NAVY
    cn.line.width = Pt(3)
    col = w / len(nodes)
    bottom = y_line
    for i, (date, src, desc, cite) in enumerate(nodes):
        cx = x + col * (i + 0.5)
        ov = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.1), Inches(y_line - 0.1), Inches(0.2), Inches(0.2))
        ov.fill.solid()
        ov.fill.fore_color.rgb = OBLUE
        ov.line.color.rgb = WHITE
        ov.line.width = Pt(2)
        ov.shadow.inherit = False
        tb, tf = _obox(slide, cx - col / 2, y_line - 0.42, col, 0.3)
        _oppr(tf.paragraphs[0], 0, 0, 1.2, None, 0, align=PP_ALIGN.CENTER)
        _set_font(_run(tf.paragraphs[0], date), 9.5, NAVY, True)
        tb, tf = _obox(slide, cx - col / 2 + 0.06, y_line + 0.2, col - 0.12, 0.7)
        _oppr(tf.paragraphs[0], 0, 0, 1.18, None, 2, align=PP_ALIGN.CENTER)
        srcs = src.split("\n")                                       # 文獻簡稱（小字、與日期同色），可指定斷行
        _set_font(_run(tf.paragraphs[0], srcs[0]), 8.8, NAVY, True)
        for extra in srcs[1:]:
            par = tf.add_paragraph()
            _oppr(par, 0, 0, 1.18, None, 2, align=PP_ALIGN.CENTER)
            _set_font(_run(par, extra), 8.8, NAVY, True)
        par = tf.add_paragraph()
        _oppr(par, 0, 0, 1.18, None, 2, align=PP_ALIGN.CENTER)
        _set_font(_run(par, desc), 8.8, OB, False)
        par = tf.add_paragraph()
        _oppr(par, 0, 0, 1.18, None, 2, align=PP_ALIGN.CENTER)
        _set_font(_run(par, cite), 7.2, OC, False)
        ln = _olines(desc, 8.8, col - 0.12) + sum(_olines(t, 8.8, col - 0.12) for t in srcs)
        bottom = max(bottom, y_line + 0.2 + ((ln * 8.8 + 7.2) * 1.18 * _NAT + 6) / 72.0)
    return bottom


def obar(slide, x, y, w, label, segs, h=0.42):
    """一條代表「一張 GPU」的橫條，分成幾段。segs＝[(文字, 比例, 底色), …]。"""
    tb, tf = _obox(slide, x, y, w, 0.2)
    _oppr(tf.paragraphs[0], 0, 0, 1.2, None, 0)
    _set_font(_run(tf.paragraphs[0], label), 9.5, NAVY, True)
    tot = float(sum(s[1] for s in segs))
    cx = x
    for text, ratio, fill in segs:
        sw = w * ratio / tot
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(y + 0.24), Inches(sw), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        sh.line.color.rgb = NAVY
        sh.line.width = Pt(0.75)
        sh.shadow.inherit = False
        tf = sh.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, "margin_" + side, Inches(0.03))
        for li, ln in enumerate(text.split("\n")):
            par = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            par.alignment = PP_ALIGN.CENTER
            par.line_spacing = 1.1
            _set_font(_run(par, ln), 9, OB, False)
        cx += sw
    return y + 0.24 + h


class Deck:
    def __init__(self):
        self.prs = Presentation(TEMPLATE)
        # 刪掉舊版所有投影片（只影響記憶體中的副本，不寫回舊檔）
        lst = self.prs.slides._sldIdLst
        for sld in list(lst):
            self.prs.part.drop_rel(sld.rId)
            lst.remove(sld)
        # 舊版的「章節」清單指向已刪的投影片，一併移除
        pres = self.prs.part._element
        ext_lst = pres.find(qn("p:extLst"))
        if ext_lst is not None:
            for ext in list(ext_lst):
                if "sectionLst" in ext[0].tag if len(ext) else False:
                    ext_lst.remove(ext)
        self.lay_title = self.prs.slide_layouts.get_by_name("標題投影片")
        self.lay_body = self.prs.slide_layouts.get_by_name("TITLE_ONLY")
        self.titles = []
        self.page_quotes = {}   # 頁碼 → [(編號, 英文原句, 節號與出處)]；只寫進備忘錄，不上頁面

    def cover(self, title, sub, sub_size=12, sub_color=GRAY):
        s = self.prs.slides.add_slide(self.lay_title)
        for ph in list(s.placeholders):
            idx = ph.placeholder_format.idx
            if idx == 0:
                ph.text_frame.clear()
                rich(ph.text_frame.paragraphs[0], title, 24, NAVY, True)
            elif idx == 1:
                ph.text_frame.clear()
                lines = sub.split("\n")
                for i, ln in enumerate(lines):
                    par = ph.text_frame.paragraphs[0] if i == 0 else ph.text_frame.add_paragraph()
                    rich(par, ln, sub_size, sub_color)
            else:
                ph._element.getparent().remove(ph._element)
        self.titles.append(title)
        return s

    def oslide(self, title, notes=None, quotes=None):
        """舊版格式的頁面：標題 26 pt 粗體。"""
        return self.slide(title, notes, quotes, title_size=26)

    def slide(self, title, notes=None, quotes=None, title_size=22):
        s = self.prs.slides.add_slide(self.lay_body)
        for ph in list(s.placeholders):
            if ph.placeholder_format.idx == 0:
                ph.text_frame.clear()
                rich(ph.text_frame.paragraphs[0], title, title_size, NAVY, True)
            else:
                ph._element.getparent().remove(ph._element)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        self.titles.append(title)
        if quotes:
            self.page_quotes[len(self.titles)] = quotes
        return s


# ---------------------------------------------------------------- 引用表
# (編號, 年份, 論文／文件名稱, 發表處, 核對)；題名、年份、發表處一律照筆記，筆記沒有的寫「筆記未載」
REFS = [
    (1, "2025", "AI-RAN Platform and Infrastructure Orchestrator", "AI-RAN Alliance WG2 白皮書（文件歷程最後一筆 2025-10-29）", "讀過全文"),
    (2, "2024", "dApps for Real-Time RAN Control: Use Cases and Requirements", "O-RAN nGRG 研究報告 RR-2024-10（不代表聯盟立場）", "讀過全文"),
    (3, "2025", "Next-Gen AI-on-RAN: AI-native, Interoperable, and GPU-Accelerated Testbed Towards 6G Open-RAN（Basaran 等）", "IEEE ICC 2025", "讀過全文"),
    (4, "2021", "AI/ML workflow description and requirements（O-RAN.WG2.AIML-v01.03）", "O-RAN WG2 Technical Report", "11-24 核對引句與相關節"),
    (5, "2026", "On the Impact of Site-Specific Training for a Real-World 5G NR System（Wiesmayr, Baytekin, Dick, Studer）", "arXiv 2609.04004（已獲 Asilomar 2026 接受）", "11-24 核對原文相關節"),
    (6, "2022", "How best to apply AI in the Intelligent RAN Automation（Damola, Filipovic）", "Ericsson Blog，2022-03-23", "11-24 核對原文（存檔快照）"),
    (7, "2026", "AI-RAN Orchestration: A Practical Step Toward Shared Infrastructure", "Ericsson 報告（用例與 SoftBank 共同開發），2026-07-03", "讀過全文"),
    (8, "2024", "YinYangRAN: Resource Multiplexing in GPU-Accelerated Virtualized RANs（Lo Schiavo 等）", "IEEE INFOCOM 2024, pp. 721–730", "11-24 讀過會議論文作者版"),
    (9, "2026", "WEAVER: A System for AI-RAN Compute Sharing with Foundation Model Training", "arXiv 2609.35276（預印本，未標示會議）", "讀過全文"),
    (10, "2026", "Beaver: Elastic GPU Sharing between ML and Latency-Critical vRAN Workloads", "arXiv 2610.02522（預印本，未標示會議）", "讀過全文"),
    (11, "2026", "Eunoia: Toward Application-Transparent, Scalable GPU Sharing in AI-RAN", "arXiv 2610.15404（預印本）", "讀過全文"),
    (12, "2026", "Stochastic AI Model Placement for AI-and-RAN Coexistence in 6G Networks（C2AIR）", "arXiv 2611.08739（預印本）", "讀過全文"),
    (13, "2025", "Proactive AI-and-RAN Workload Orchestration in O-RAN Architectures for 6G Networks（CAORA）", "IEEE Open J. Commun. Soc., vol. 6, pp. 7939–7954", "讀過全文；期刊 11-24 核對"),
    (14, "2026", "Control-Compute Governance in Agentic AI-RAN: AI Agents as Both Controllers and Workloads（Xia, Hu, Zhou, Sun）", "arXiv 2610.04578（預印本，已投稿 IEEE）", "11-24 核對引句與相關節"),
    (15, "2022", "Ekya: Continuous Learning of Video Analytics Models on Edge Compute Servers", "USENIX NSDI 2022", "讀過全文"),
    (16, "2023", "AdaInf: Data Drift Adaptive Scheduling for Accurate and SLO-guaranteed Multiple-Model Inference Serving at Edge Servers", "ACM SIGCOMM 2023", "讀過全文"),
    (17, "2023", "RECL: Responsive Resource-Efficient Continuous Learning for Video Analytics（Khani 等）", "USENIX NSDI 2023, pp. 917–932", "11-24 讀過全文"),
    (18, "2024", "Corun: Concurrent Inference and Continuous Training at the Edge for Cost-Efficient AI-Based Mobile Image Sensing", "Sensors 24(16), 5262", "讀過全文"),
    (19, "2026", "Octopus: Accuracy-aware resource scheduling for multi-video streaming inference at the edge", "Computer Networks 275, 111887", "讀過全文"),
    (20, "2026", "Dora: Online Scheduling of Dual-Model Inference and Retraining for Multi-View Edge Systems", "IEEE Trans. Mobile Computing 25(12)", "讀過正文全文（線上附錄未讀）"),
    (21, "2024", "Latency-guaranteed Co-location of Inference and Training for Reducing Data Center Expenses（GPUColo；Chen, Subramaniyan, Wang）", "IEEE ICDCS 2024, pp. 473–484", "讀過全文；會議名 11-24 核對"),
    (22, "2026", "Real-Time Continual Learning on Embedded GPUs（AOCL；Li, Seo, Dutt, Sheng, Liu）", "IEEE RTSS 2026（已列入大會議程；論文集未出版）", "讀過全文；會議名 11-24 核對"),
    (23, "2025", "Multiplexing Dynamic Deep Learning Workloads with SLO-awareness in GPU Clusters（Mudi）", "EuroSys '25", "讀過全文"),
    (24, "2024", "Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications", "EuroSys '24", "讀過全文"),
    (25, "2025", "Tally: Non-Intrusive Performance Isolation for Concurrent Deep Learning Workloads", "ASPLOS '25", "讀過全文"),
    (26, "2021", "Concordia: Teaching the 5G vRAN to Share Compute（Foukas, Radunovic）", "ACM SIGCOMM 2021, pp. 580–596", "11-24 核對引句與期限設定"),
    (27, "2025", "Online Scheduling of Edge Multiple-Model Inference with DAG Structure and Retraining（Zeng 等）", "IEEE INFOCOM 2025", "讀過全文"),
    (28, "2026", "NVIDIA Multi-Process Service（MPS）官方文件，Release 620（2026-11-11）", "docs.nvidia.com/deploy/mps", "11-24 核對引句所在節（未通讀）"),
    (29, "2024", "Aerial CUDA-Accelerated RAN 24-1：Multicell Capacity", "NVIDIA 技術文件（2024-07-15 更新）", "讀過全文"),
    (30, "2024", "Cloud Architecture and Deployment Scenarios for O-RAN Virtualized RAN（O-RAN.WG6.CADS-v08.01）", "O-RAN WG6 Technical Report", "讀過全文；11-24 核對出處"),
    (31, "2020", "Cloud Platform Reference Designs（O-RAN.WG6.CLOUD-REF-v02.00）", "O-RAN WG6 Technical Specification", "11-24 核對第 2、4、5 章"),
    (32, "2023", "Study on Artificial Intelligence (AI)/Machine Learning (ML) for NR air interface（3GPP TR 38.843 V18.0.0）", "3GPP 技術報告（Rel-18，2023-12）", "11-24 核對相關條文"),
    (33, "2026", "O-RAN Architecture Description（ETSI TS 103 982 V14.0.0；O-RAN.WG1.TS.OAD-R004-v14.00）", "ETSI／O-RAN WG1 規格（2026-03）", "11-24 核對 §5.3.2"),
    (34, "2025", "Automated, Cross-Layer Root Cause Analysis of 5G Video-Conferencing Quality Degradation（Domino；Yi, Wan, Jamieson, Michel）", "ACM IMC 2025, pp. 835–850；資料 doi 10.34770/wrnz-fz39", "11-24 讀過全文（arXiv v1）"),
    (35, "2023", "Characterizing and Modeling Mobile Networks User Traffic at Millisecond Level（馬德里 LTE 資料集；Fernández Pérez, Fiandrino, Widmer）", "ACM WiNTECH '23, pp. 64–71", "11-24 讀過全文（作者版）"),
    (36, "2025／2026", "NR; Multiplexing and channel coding（TS 38.212 V18.8.0）；NR; Physical layer procedures for data（TS 38.214 V18.11.0）", "3GPP 規格", "11-24 核對碼塊分段與 §6.1.2.1"),
    (37, "2025", "Cross-Environment Transfer Learning for Location-Aided Beam Prediction in 5G and Beyond Millimeter-Wave Networks（Tosi 等）", "IEEE ICC 2025, pp. 3563–3568", "11-24 核對原文相關節"),
    (38, "2023", "An Overview of the 3GPP Study on Artificial Intelligence for 5G New Radio（X. Lin）", "arXiv 2308.05315（預印本）", "11-24 核對原文相關節"),
    (39, "2025", "Design of a Standard-Compliant Real-Time Neural Receiver for 5G NR（Wiesmayr 等）", "IEEE ICMLCN 2025；arXiv 2409.02912", "11-24 核對原文相關節"),
    (40, "2024", "Generative-AI for AI/ML Model Adaptive Retraining in Beyond 5G Networks（Gudepu 等）", "arXiv 2408.14827（預印本；查無期刊刊登紀錄）", "11-24 核對原文相關節"),
    (41, "2025", "SAJD: Self-Adaptive Jamming Attack Detection in AI/ML Integrated 5G O-RAN Networks（Rahman 等）", "IEEE MILCOM 2025, pp. 1130–1135", "11-24 核對原文相關節"),
    (42, "2023", "LEAF: Navigating Concept Drift in Cellular Networks（Liu 等）", "Proc. ACM Netw. 1(CoNEXT2), Article 7", "11-24 核對引句與相關節"),
    (43, "2026", "Enabling Programmable Inference and ISAC at the 6GR Edge with dApps（Polese 等）", "arXiv 2603.29146（預印本，已投稿 IEEE）", "11-24 核對書目與相關節"),
    (44, "2023", "Federated Learning for 5G Base Station Traffic Forecasting（Perifanis 等）", "Computer Networks 235；arXiv 2211.15220", "筆記標示已核對"),
    (45, "筆記未載", "O-RAN Software Community QP xApp（ric-app-qp）文件與原始碼", "O-RAN SC", "沿用先前核對"),
    (46, "2024", "ScalO-RAN: Energy-aware Network Intelligence Scaling in Open RAN（Maxenti 等）", "IEEE INFOCOM 2024, pp. 891–900", "11-24 核對原文相關節"),
    (47, "2025", "Programmable GPU-Accelerated dApps for Real-Time Edge Inference and ISAC on NVIDIA Aerial Testbed（Villa 等）", "arXiv 2512.06493（預印本，submitted to IEEE）", "書目 11-24 核對；內文部分閱讀"),
    (48, "2021", "DeepRT: A Soft Real Time Scheduler for Computer Vision Applications on the Edge（Yang, Nahrstedt, Guo, Zhou）", "ACM/IEEE SEC 2021, pp. 271–284", "11-24 讀過全文（arXiv v1）"),
    (49, "2026", "AI-RAN Architecture Overview and Component Definitions, Version 1.2", "AI-RAN Alliance 文件", "11-24 核對 §1.1、§3.2"),
    (50, "2021", "Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters（Helios；Hu 等）", "SC '21", "11-24 核對引句所在段（未通讀）"),
    (51, "2017", "Resource Central: Understanding and Predicting Workloads for Improved Resource Management in Large Cloud Platforms（Cortez 等）", "ACM SOSP '17", "11-24 核對引句所在段（未通讀）"),
    (52, "2023", "Lucid: A Non-intrusive, Scalable and Interpretable Scheduler for Deep Learning Training Jobs（Hu 等）", "ACM ASPLOS '23, pp. 457–472", "11-24 核對引句所在段（未通讀）"),
    (53, "2015", "Mahimahi: Accurate Record-and-Replay for HTTP（Netravali 等）", "USENIX ATC '15", "11-24 核對引句所在段（未通讀）"),
    (54, "2019", "Nexus: A GPU Cluster Engine for Accelerating DNN-Based Video Analysis（Shen 等）", "ACM SOSP '19", "11-24 核對引句所在段（未通讀）"),
    (55, "2024", "TraceUpscaler: Upscaling Traces to Evaluate Systems at High Load（Sajal 等）", "EuroSys '24", "11-24 核對引句所在段（未通讀）"),
    (56, "2020", "Serving DNNs like Clockwork: Performance Predictability from the Bottom Up（Gujarati 等）", "USENIX OSDI '20", "11-24 核對引句所在段（未通讀）"),
    (57, "2019", "Tiresias: A GPU Cluster Manager for Distributed Deep Learning（Gu 等）", "USENIX NSDI '19, pp. 485–500", "11-24 核對引句所在段（未通讀）"),
    (58, "1956", "Various optimizers for single-stage production（W. E. Smith）", "Naval Research Logistics Quarterly 3(1–2):59–66", "11-24 核對摘要（掃描辨識文字）"),
    (59, "2020", "Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads（Gavel；Narayanan 等）", "USENIX OSDI '20, pp. 481–498", "11-24 核對引句所在段（未通讀）"),
    (60, "2022", "Looking Beyond GPUs for DNN Scheduling on Multi-Tenant Clusters（Synergy；Mohan 等）", "USENIX OSDI '22", "11-24 核對引句所在段（未通讀）"),
    (61, "2025", "Management and orchestration; AI/ML management（3GPP TS 28.105 V18.9.0）", "3GPP 規格（Rel-18）", "11-24 核對相關條文"),
    (62, "筆記未載", "NR; Physical channels and modulation（3GPP TS 38.211）", "3GPP 規格", "11-24 核對 §4.3.1、Table 4.3.2-1"),
    (63, "2026", "RANPilot: Making AI Functionalities Robust to Dynamic O-RAN Reconfigurations（S. Yu 等）",
     "arXiv 2607.05038（預印本，發表處未核對）", "11-26 讀關鍵字段落，未通讀"),
    (64, "2024", "Generative-AI for AI/ML Model Adaptive Retraining in Beyond 5G Networks（V. Gudepu 等）",
     "arXiv 2408.14827（正式刊登資訊未核對）", "11-26 讀關鍵字段落，未通讀"),
]


def build():
    d = Deck()

    # ============================================================ v2.2：第 1–10 頁
    # 骨架來自使用者在 v2.1.1 第 3–10 頁寫的每頁重點；排版照舊版簡報（見 otext／otable 的說明）。
    # 頁面只講論文的故事，文獻只當句尾的灰色小編號；英文原句、出處、但書全部放備忘錄。
    lay = {}   # 各頁估計的下緣（吋），build 完印出來檢查版面

    # ------------------------------------------------------------ 1 封面
    d.cover("邊緣 O-Cloud 主機上一張 GPU 的三種工作編排\nRAN 實體層、RAN-AI 推論、RAN-AI 線上再訓練",
            "研究介紹 v2.2　2026-11-26\nEuCNC & 6G Summit 2027 投稿規劃", sub_size=13, sub_color=OC)

    # ------------------------------------------------------------ 2 目錄
    s = d.oslide("目錄",
                 "來源：章節 1–4（第 3–10 頁）依使用者在 v2.1.1 第 3–10 頁寫的骨架重做；章節 5–8 沿用前一版。"
                 "前一版的需求①②③、研究現況①②、研究目標與預計貢獻、方法①② 共八頁暫時保留在第 11–18 頁，"
                 "內容已併入第 3–10 頁，去留待使用者決定。前一版頁面下方的定位說明（待解決問題 P32）已自頁面移除。")
    y1 = otext(s, [
        ("h", "1　背景"),
        ("i0", "三種作業出現在邊緣主機的同一張 GPU"),
        ("h", "2　問題與動機"),
        ("i0", "既有研究的缺口；為何分開推論與線上訓練"),
        ("h", "3　貢獻"),
        ("i0", "問題定義、研究問題與四項預計貢獻"),
        ("h", "4　方法研究"),
        ("i0", "第一個決策點：要不要事先隔離"),
    ], x=0.5, w=4.3, size=11)
    y = otext(s, [
        ("h", "5　預計比較的演算法"),
        ("i0", "兩層各比哪些、改寫程度、為何可接受"),
        ("h", "6　兩個演算法的預計流程"),
        ("i0", "第一層保留規則；第二層訓練編排"),
        ("h", "7　實驗設計"),
        ("i0", "環境、資料集、比較方法"),
        ("h", "8　決策證明、待補項目、引用表"),
        ("i0", "每個設計選擇的依據；還缺的來源"),
    ], x=5.0, w=4.5, size=11)
    otext(s, [("n", "本簡報不含結果章節。")], y=max(y, y1) + 0.2)

    # ------------------------------------------------------------ 3 背景①
    s = d.oslide("背景①　基地台的運算與 AI 往邊緣主機集中",
                 "來源：01_v2 §3.1、§3.2；07 §8.1；核對_1124_C（[1][2][4][30][31][49]）、核對_1124_A（[8]）。"
                 "時間軸的月份：[4] 取修訂紀錄最後一筆「2021.07.20 01.03 Editorial updates for publication (final)」（核對_1124_C）；"
                 "[8]、[3] 是會議論文，月份是會議舉行月份（INFOCOM 2024 為 2024-05、ICC 2025 為 2025-06）；[2] 取封面 Release date 2024.10；"
                 "[1] 取文件歷程最後一筆 2025-10-29（文件沒有另印發布日）；[9] 取 arXiv 編號 2609（2026-09），[10][11] 取 arXiv 編號 2610（2026-10）。"
                 "但書：時間軸各點是文件的敘述或論文的宣稱，不是部署統計。[1] 是白皮書，三種情境並列，量化要求留待後續研究；"
                 "[2] 首頁聲明不代表 O-RAN 聯盟立場，講的是 O-DU 內的 dApp；[3] 只有宣稱，實驗沒有共跑量測；"
                 "[4] 那句是括號附註，講的是 RIC 上的 ML 應用；[9][10][11] 是預印本，同卡的 AI 是與基地台無關的外來 AI；"
                 "[30] 的首要部署情境把近即時控制器放在區域雲，同一雲平台是情境 A；"
                 "[31] 的 16 核、128 GB 在第 4 章需求表。實體層以 LDPC 解碼為例，不代表完整基頻。",
                 quotes=[
                     (1, "The concept of \"AI-and-RAN\" means using a common IT infrastructure to accommodate both AI and RAN workloads.",
                      "AI-RAN Alliance WG2, Platform and Infrastructure Orchestrator, §2.2"),
                     (1, "AI-RAN infrastructure servers can run both AI and RAN workloads concurrently by sharing AI accelerators, "
                         "CPUs, and other resources (e.g., RAM/networking).", "同上 §2.2，Scenario A 的定義"),
                     (49, "AI-for-RAN Apps: These are the AI/ML applications that run on the RAN infrastructure to improve RAN's "
                          "performance. This application can be hosted on or proximal to gNB or CU or DU.",
                      "AI-RAN Architecture Overview v1.2, §3.2"),
                     (3, "A novel aspect of this work is the co-location of training and inference workloads on the same "
                         "NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 "
                         "processing and AI model training for traffic prediction.", "Basaran et al., IEEE ICC 2025, Abstract"),
                     (2, "This AI model will require online training, testing, and validation of the model and model inference. "
                         "It can be done at a configurable frequency of TTI for training and inference.",
                      "O-RAN nGRG RR-2024-10, §2.5"),
                 ])
    y = otext(s, [
        ("h", "發展方向：基地台的運算走上 GPU，AI 跟著進到同一台邊緣主機"),
        ("i", "**基地台功能集中到邊緣主機：**O-DU、O-CU 與控制器可以放在同一台伺服器，一個地點可以只有一台 [30][31]"),
        ("i", "**實體層運算放上 GPU：**LDPC 解碼這類實體層運算，已有放到 GPU 上執行的做法 [8][9][29]"),
        ("i", "**同一套基礎設施同時承載 AI：**產業聯盟把 RAN 與 AI 共用伺服器與加速器、同時執行列為情境 [1][49]"),
    ])
    y = otimeline(s, y + 0.48, [
        ("2021-07", "O-RAN WG2\n技術報告", "線上學習預期在執行環境進行", "[4]"),
        ("2024-05", "YinYangRAN\n（INFOCOM）", "實體層與 ML 推論共用一張 GPU", "[8]"),
        ("2024-10", "O-RAN nGRG\n研究報告", "基頻內的模型需要線上訓練", "[2]"),
        ("2025-06", "Basaran 等\n（ICC）", "同一張 GPU 做實體層處理與模型訓練", "[3]"),
        ("2025-10", "AI-RAN Alliance\n白皮書", "RAN 與 AI 訓練共存、RAN 優先", "[1]"),
        ("2026-09～10", "Weaver／Beaver／\nEunoia（預印本）", "實體層與外來 AI 共卡的研究陸續出現", "[9][10][11]"),
    ])
    lay[3] = otext(s, [
        ("h", "同一張 GPU 上開始同時出現三種作業"),
        ("p", "RAN 實體層、基地台自己使用的 AI 模型的**推論**，以及這些模型的**線上訓練**；後兩者為何出現在邊緣，見下一頁。"),
    ], y=y + 0.04)

    # ------------------------------------------------------------ 4 背景②
    s = d.oslide("背景②　為什麼推論與線上訓練會出現在邊緣",
                 "來源：07 §1.1–1.3、§2.1–2.4、附錄 B；待解決問題 P4、P9、P28；核對_1124_A（[5][37][42][43][46]）、"
                 "核對_1124_C（[2][4][6][7][32][33]、問題 4 的 TS 28.105）。"
                 "表中第四列「直接做實體層訊號處理的模型」指模型本身就是收發訊號處理流程的一環，由神經網路來做通道估計、編解碼這類步驟"
                 "（[2] §2.5 舉的是 CSI 回報的自編碼器解碼端，以及通道估計、編碼、解碼；[5] 是神經接收機），不是在上層做控制或預測的模型。"
                 "但書：[32] 的 20–160 ms 是時域波束預測的量測／回報週期（系統層模擬假設），不是推論期限；"
                 "[33] 原文是「量級」不是硬性上下限，QoE 推論取 1 秒是本文假設；"
                 "[37] 的 5% 分母是目標站自己的資料集，作者另寫一般需要 5%–40%，資料是光線追蹤模擬；"
                 "[42] 的模型是容量規劃用的 KPI 預測，掃的重訓週期是 7–365 天的實驗變因，且明寫不做微調；"
                 "[43] 是架構提案，講感測演算法，主體仍是集中訓練；[44] 筆記標示已核對；[45] 沿用先前核對（ric-app-qp 的 qptrain.py）；"
                 "[46] 只量推論時間、在 CPU 上跑、沒有訓練；[5] 那句講的是全神經接收機，微調是離線做的，沒有說多久微調一次；"
                 "[61] 是管理面的邏輯位置，沒說同一台主機或同一張 GPU，也沒有再訓練頻率的數字；"
                 "[6] 同一篇也寫再訓練用本地資料；[7] 文中的 AI 工作是 rApp。"
                 "「每個基地台的每個模型各一份、各自再訓練」是本文設定（P4），不是規範要求；"
                 "邊緣端實際多久再訓練一次，本次讀到的範圍內未見實測文獻（P27），當成變因掃描。",
                 quotes=[
                     (32, "At least for Temporal Downlink beam prediction: - Periodicity of time instance for each "
                          "measurement/report in T1: 20ms, 40ms, 80ms, [100ms], 160ms, [960ms]. Other values can be reported.",
                      "3GPP TR 38.843 V18.0.0, §6.3.1 Table 6.3.1-1"),
                     (37, "the model generalizes very poorly, with a mean top-1 accuracy of 5% for gNB combinations where the "
                          "reference and target gNBs do not coincide.", "Tosi et al., IEEE ICC 2025, §IV-A"),
                     (37, "by training the model on a reference gNB and transferring the model by fine-tuning with only 5% of the "
                          "target gNB dataset, we can achieve 80% accuracy in predicting the best beam for the target gNB.",
                      "同上，摘要"),
                     (61, "As time progresses, the distribution of the input data used for inference might change as compared to "
                          "the distribution of the data used for training. In such a scenario, the performance of the ML model "
                          "degrades over time. The ML training MnS producer may re-train the ML model if the inference performance "
                          "of the ML model falls below a certain threshold, which needs to be configurable by the MnS consumer.",
                      "3GPP TS 28.105 V18.9.0, §6.2b.2.1"),
                     (2, "As shown in Figure 4, a dApp can be used to host this AI model training, thanks to capabilities for "
                         "real-time processing with low latency.", "O-RAN nGRG RR-2024-10, §2.5"),
                     (6, "At model drift RBS triggers AI model re-training and deployment of new model by Centralized "
                         "Training System in the cloud.", "Ericsson blog, 2022-03-23"),
                     (7, "Deploying multiple clusters dedicated to specific workload domains (Scenario 1) is closely "
                         "aligned with how RAN and adjacent compute resources are deployed in current commercial networks.",
                      "Ericsson, AI-RAN Orchestration, 2026"),
                 ])
    y = otable(s, [
        ["基地台自己用的模型", "在邊緣做的推論", "為什麼要在站點旁訓練或更新"],
        ["波束預測", "跟著每個使用者的量測回報做預測；評估採用的回報週期是 20、40、80、160 ms 等 [32]",
         "模型是站點專屬的：換到另一個站而不微調，最佳波束的預測準確度只剩約 5%；用目標站 5% 的資料微調可達 80% [37]"],
        ["QoE 預測", "屬於近即時控制器上的應用；近即時控制迴圈的量級是 10 ms 到 1 s [33][45]",
         "每個 cell 各訓練並保存一個模型 [45]"],
        ["流量預測", "預測各基地台的流量 [44][46]",
         "已有測試床宣稱：在做實體層處理的同一張 GPU 上訓練流量預測模型 [3]"],
        ["直接做實體層訊號處理的模型\n（如通道估計、神經接收機）", "逐時槽、即時執行 [2]",
         "需要線上訓練 [2]；實測顯示站點專屬微調有效，部署後有持續微調的必要 [5]"],
    ], [2.1, 2.9, 4.0])
    lay[4] = otext(s, [
        ("h", "為什麼在站點旁做，而不是全部送回中央"),
        ("i", "**模型會失準：**資料分布改變後效能下降；規範以「推論效能低於門檻」觸發再訓練，"
              "營運中的網路也常定期重訓 [61][42]"),
        ("i", "**規範留了位置：**3GPP 把「訓練與推論都在基地台」列為部署情境之一；O-RAN 預期線上學習在執行環境進行 [61][4]"),
        ("i", "**資料就在站點：**運作中在站點收到的資料可用來適應各站自己的條件，與集中訓練互補 [43]"),
        ("i", "**GPU 不只跑實體層：**邊緣主機的 GPU 除了實體層，還要承擔多個模型的推論與線上訓練。"),
    ], y=y + 0.06)
    # 灰色小字註解：寬度只到 logo 左邊
    otext(s, [
        ("n", "說明：這是正在出現的情境。現行商用網路多半把 RAN 和 AI 放在不同的機器上，再訓練也多送回雲端 [6][7]；"
              "本文探討的是它們共用一張 GPU 時的問題。"),
    ], y=lay[4] + 0.02, w=7.7)
    lay[4] += 0.02 + (4 + 8.5 * 1.2 * _NAT * 2) / 72.0

    # ------------------------------------------------------------ 5 問題與動機①
    s = d.oslide("問題與動機①　既有研究把同卡的 AI 當成一個工作",
                 "來源：08 第三、七節；00_總表 RAN 段與跨篇觀察 2；03（11-23 00:25、00:41 定位）；待解決問題 P32；"
                 "核對_1124_A（[8][10][14]）。"
                 "但書：[9][10][11][14] 是預印本；[8] 的同卡 AI 是 ML 推論，[9] 是一個基礎模型訓練、沒有推論，"
                 "[10][11][14] 是 LLM 推論、沒有訓練，都是與基地台無關的外來 AI。"
                 "[10][11] 的兩句未來工作引自研讀筆記（RAN_03、RAN_02），11-24 沒有重新核對這兩句。"
                 "「讀過的 24 篇」指 00_總表 RAN 段；搜尋以 arXiv 與公開網頁為主，未涵蓋未上 arXiv 的 2026 會議論文。"
                 "右邊那條橫條的三段寬度只是示意，不代表實際佔用比例。",
                 quotes=[
                     (10, "coordinating multiple ML co-tenants", "Beaver，未來工作；引自研讀筆記 RAN_03"),
                     (11, "In AI-for-RAN, AI models directly drive RAN decisions in real time, either within the PHY pipeline or "
                          "through disaggregated interfaces such as the real-time RIC; the framework must therefore allocate "
                          "resources to these models at the same priority as RAN processing, ensuring RAN stability and performance.",
                      "Eunoia §5，列為未來工作；引自研讀筆記 RAN_02"),
                 ])
    y = otext(s, [
        ("h", "既有研究處理的問題：實體層與 AI 怎麼共用一張 GPU"),
        ("i", "**重心在「留多少給實體層」：**實體層有毫秒級的處理期限，所以做法都是先決定保留多少給實體層，其餘交給 AI [8][9][10][11]"),
        ("i", "**同卡的 AI 只有一種工作：**不是一個推論，就是一個訓練，兩者沒有同時出現 [8][9][10][11][14]"),
        ("i", "**多個 AI 之間怎麼分，被留到未來：**多個 AI 工作的協調、基地台自己用的模型該拿多少資源，都列為未來工作 [10][11]"),
    ])
    yb = y + 0.12
    obar(s, 0.7, yb, 3.7, "既有研究看到的一張 GPU", [("實體層\n（保留）", 2, O_BAND), ("AI：一個工作", 3, O_HEAD)])
    y = obar(s, 4.9, yb, 4.4, "邊緣主機上會出現的一張 GPU",
             [("實體層", 2, O_BAND), ("推論 × 多個\n（有期限）", 2.2, WHITE), ("線上訓練 × 多個\n（可延後）", 2.4, O_HEAD)])
    lay[5] = otext(s, [
        ("h", "缺少的概念：AI 裡面其實有推論與線上訓練兩種工作"),
        ("p", "剩下的資源怎麼分給多個有期限的推論與多個線上訓練，本次讀到的範圍內未見；讀過的 24 篇基地台文獻，"
              "未見把訓練作業當成被排程的對象。下一頁說明為什麼這兩種工作不能當成同一種。"),
    ], y=y + 0.1)

    # ------------------------------------------------------------ 6 問題與動機②
    s = d.oslide("問題與動機②　為什麼要把推論與線上訓練分開看",
                 "來源：01_v2 第一節（三種負載的角色表）；08 第一、二節；07 §1.2、§2.3、§2.5；待解決問題 P1、P3、P4、P17；"
                 "核對_1124_C 問題 3、問題 4；核對_1124_B（[18][21]）。"
                 "但書：「實體層＞推論＞訓練」的順序是本文設定。11-24 核對的標準與產業文件裡，優先順序只有「RAN 高於 AI」"
                 "與「訓練作業彼此之間的優先權」，未見「推論高於訓練」；[1] 的例子裡被暫停的是訓練，但沒有拿推論和訓練比。"
                 "實體層 1 ms 的期限是沿用文獻的作者設定（[8] 約 1 ms、[9] 稱 a typical 1-ms deadline），規範未規定基地台上行處理期限。"
                 "推論欄的「時間要求」與「能不能等」是本文設定：[32][33] 給的是量測／回報週期與控制迴圈的量級，不是回應期限，取週期當期限是本文設定；"
                 "「推論優先於訓練」在標準與產業文件未見，是本文主張。"
                 "線上訓練的時間要求依 核對_1126_線上訓練時間限制：前半句（規範未規定完成期限）依 [61] TS 28.105 V18.9.0 "
                 "§7.3a.1.2.2–7.3a.1.2.4，訓練請求、訓練行程、訓練報告三個 IOC 都沒有完成時間屬性，何時開始訓練由 producer 決定；"
                 "後半句（完成越晚，模型失準越久）依 [63] RANPilot 與 [64] Gudepu 等，兩篇都只讀關鍵字段落、未通讀，都沒有給期限值。"
                 "範圍限定：本頁的線上訓練講的是控制器上那類模型（rApp／xApp 類）的整模型再訓練作業；"
                 "DU 內逐 TTI 的線上訓練（[2] §2.5，屬即時工作）與聯邦學習每輪的期限是不同情況，本頁的說法不適用。"
                 "反面證據：TS 28.105 Rel-18 有選配的 MLUpdateRequest.updateTimeDeadline"
                 "（\"the maximum time that should be taken to complete the update\"，值由 consumer 填，逾時只發通知）；"
                 "Rel-19（V19.6.0，未通讀）有 ClusteringCriteria.allowedClusterTrainingTime"
                 "（\"the combined time limit within which the training of an ML model cluster shall be completed\"，是分群準則）；"
                 "O-RAN 聯邦學習的論文（MCORANFed、SplitMe、FedRIC）把每一輪訓練時間限制在控制迴圈期限內，是作者的問題設定，不是規範條文。"
                 "不要說成「文獻指出再訓練是延遲容忍的」，本次讀到的範圍內未見逐字這樣說的基地台文獻。"
                 "本文實驗替每個訓練工作設 900 秒期限，是本文設定，不是文獻或規範的要求；未見替訓練設超時比例的論文（P3）。"
                 "「本文的安排」那一段（三種工作的角色）是本文的設計，不是事實陳述，所以從表格移到表下。"
                 "[18][21][23] 的量測都在沒有實體層的環境。「把兩者當成一種工作就只剩一個旋鈕」是本文的推論，不是文獻的說法。"
                 "「同一台主機上可能有多個訓練」是本文設定（P4）推出來的，多站同時再訓練沒有直接依據。",
                 quotes=[
                     (1, "In shared compute environments, critical workloads such as RAN functions must be prioritized over "
                         "lower-priority tasks. If a high-priority RAN service request arrives during an ongoing AI job (e.g., "
                         "model training), the orchestrator pauses or preempts the AI workload and reallocates the resources "
                         "without violating service-level agreements.",
                      "AI-RAN Alliance WG2, Platform and Infrastructure Orchestrator, §5.3"),
                     (32, "Online training: An AI/ML training process where the model being used for inference) is (typically "
                          "continuously) trained in (near) real-time with the arrival of new training samples.",
                      "3GPP TR 38.843 V18.0.0, §3.1；左括號不成對為原文"),
                     (61, "The ML training MnS producer may re-train the ML model if the inference performance of the ML model "
                          "falls below a certain threshold, which needs to be configurable by the MnS consumer.",
                      "3GPP TS 28.105 V18.9.0, §6.2b.2.1"),
                     (61, "If the request is accepted, the ML training MnS producer decides when to start the ML model training "
                          "with consideration of the request(s) from the consumer(s).", "3GPP TS 28.105 V18.9.0, §6.2b.2.1"),
                     (63, "Our measurements show that adapting a QoE prediction model via continuous learning takes 29 minutes "
                          "to regain its original performance, while an anomaly detection model requires 20 minutes (Figure 7).",
                      "RANPilot, arXiv 2607.05038v3, 導言"),
                     (64, "Model Re-Placement Time (MRPT): It is defined as the time taken to retrain an AI/ML model and to "
                          "replace with the existing model. A shorter MRPT is essential for minimizing SLA violations and "
                          "addressing resource utilization issues arising due to the changes in the incoming user traffic.",
                      "Gudepu et al., arXiv 2408.14827, 評估指標節"),
                     (21, "because MPS itself is not designed to be aware of any SLO for any latency guarantees.",
                      "GPUColo, IEEE ICDCS 2024, §I"),
                     (4, "…provide the assurances that ML training would not affect its runtime network function processing.",
                      "O-RAN.WG2.AIML-v01.03, §5.2"),
                 ])
    y = otable(s, [
        ["", "RAN 實體層", "推論", "線上訓練（指整個模型的再訓練作業）"],
        ["什麼時候來", "每個時槽都有，量隨流量變動", "週期性地來，量隨使用者數變動 [32]",
         "模型需要更新時才來：定期，或效能低於門檻時觸發 [42][61]"],
        ["時間要求", "毫秒級的處理期限 [8][9]", "本文設定：每個週期內要回應 [32][33]",
         "規範未規定完成期限 [61]；但完成越晚，模型失準越久 [63][64]"],
        ["能不能等", "不能", "本文設定：不能", "可以延後，也可以暫停 [1]"],
    ], [1.3, 2.3, 2.3, 3.1])
    lay[6] = otext(s, [
        ("h", "分開看之後才看得到的事"),
        ("i", "**該讓路的是訓練：**資源不夠時，該延後或暫停的是訓練，不是推論；聯盟文件舉的例子也是暫停進行中的 AI 訓練 [1]"),
        ("i", "**訓練會拖慢同卡的推論：**其他領域已量到，推論延遲會隨同卡訓練的佔用而變，"
              "所以訓練要有准入與節奏的控制 [18][21][23]"),
        ("i", "**訓練不只一個：**站點專屬的模型各自要更新，同一台主機上可能有多個訓練等著做，還要決定誰先 [32][37][45]"),
        ("i", "**分開才能各自對待：**當成同一種 AI 工作，只能決定「給 AI 多少」；分開之後才能讓推論守住期限、訓練填滿剩下的資源。"),
        ("h", "本文的安排：三種工作各自的角色"),
        ("p", "實體層最高優先，只能替它留資源；推論受保護，本身不調整；線上訓練是被編排的對象：放幾個、誰先做、何時暫停。"),
    ], y=y + 0.06)

    # ------------------------------------------------------------ 7 問題與動機③
    s = d.oslide("問題與動機③　已有的方向：誰處理了哪幾種工作",
                 "來源：00_總表（RAN、影像、通用三段與跨篇觀察 1、2）；08 第二、三、七節；各篇研讀筆記第 0 節；"
                 "核對_1124_A（[8][10][13][14]）、核對_1124_B（[18][21][22]）。"
                 "但書：[9][10][11][12][14] 是預印本；[3] 只有宣稱，沒有共跑量測；[12][13] 是數值與模擬；"
                 "[8] 的主方法 YYR-Full 另用學習，「選滿足可靠度的最小份額」是 YYR-Lite；"
                 "產業聯盟文件 [1]（RAN 優先；RAN 需要資源時暫停或搶占 AI 訓練）已在前一頁與第 10 頁使用，本表不另列。"
                 "表中「●」表示該研究的同卡工作包含這一種；RECL [17]（推論在裝置端）與 Octopus [19]（無推論期限）不列入。"
                 "「目的與觀點」一欄是依研讀筆記的一句話摘要改寫，不是原文引句。",
                 quotes=[
                     (9, "instead of predicting future demand, WEAVER adopts a RAN-first approach", "Weaver；引自前一版簡報所錄原文"),
                 ])
    y = otable(s, [
        ["領域", "代表研究", "實體層", "推論", "訓練", "目的與觀點"],
        ["基地台：實體層＋推論", "YinYangRAN [8]、Beaver [10]、Eunoia [11]、Xia 等 [14]", "●", "● 一個", "—",
         "守住實體層的期限，把剩下的 GPU 交給一個推論工作"],
        ["基地台：實體層＋訓練", "Weaver [9]、Basaran 等的測試床 [3]", "●", "—", "● 一個",
         "實體層優先、不預測需求；剩下的算力拿來訓練一個模型"],
        ["基地台：跨站配置", "C2AIR [12]、CAORA [13]", "●", "● 服務", "—",
         "決定各站留多少給實體層、AI 服務放在哪一站"],
        ["邊緣影像", "Ekya [15]、AdaInf [16]、Corun [18]、Dora [20]", "—", "●", "●",
         "模型會漂移，要邊推論邊重訓；在兩者之間分配一張 GPU"],
        ["通用 GPU 共用", "GPUColo [21]、AOCL [22]、Mudi [23]、Orion [24]、Tally [25]", "—", "●", "●",
         "守住推論的延遲，把閒置的 GPU 給訓練；調的是訓練的節奏或份額"],
    ], [1.75, 2.45, 0.6, 0.65, 0.65, 2.9], center=(2, 3, 4))
    lay[7] = otext(s, [
        ("h", "共同點"),
        ("p", "沒有一個方向同時處理三種工作。基地台這邊缺推論與訓練的分工；影像與通用這邊沒有實體層這個最高優先、"
              "毫秒級期限、隨流量變動的工作。三種工作同卡、且同時跟隨實體層與推論兩種負載的編排，本次讀到的範圍內未見。"),
    ], y=y + 0.06)

    # ------------------------------------------------------------ 8 貢獻①
    s = d.oslide("貢獻①　問題定義與研究問題",
                 "來源：使用者在 v2.1.1 第 8–9 頁寫的四點；01_v2 第一節；08 第一節；待解決問題 P1、P3、P5、P10、P19、P22。"
                 "使用者 11-26 指示本頁先不提指標，頁面不列；筆記裡的指標依 P1、P3、P5：實體層＝1 ms 內完成解碼的比例（可靠度目標當參數，評估等級 99%／99.9%／99.99%，P19）；"
                 "推論＝超時比例；訓練＝完成時間（平均與最慢）與合計吞吐，訓練不設硬期限。"
                 "實體層 1 ms 與推論期限的數值是本文設定，不是規範值。"
                 "研究問題三條是把使用者的四點改寫成問句，措辭由助理擬，待使用者確認。本頁不放任何實驗結果。")
    y = otext(s, [
        ("h", "問題定義"),
        ("p", "邊緣 O-Cloud 主機的一張 GPU 上同時有下面三種工作，要決定這張 GPU 怎麼分給它們。"),
    ])
    y = otable(s, [
        ["工作", "在問題裡的角色", "要守住或要達成的"],
        ["RAN 實體層", "最高優先；量隨流量變動，編排不能控制", "每個時槽的處理在期限內完成"],
        ["RAN 推論應用", "受保護；量隨使用者數變動", "每次推論在期限內完成"],
        ["RAN 線上訓練應用", "被編排：放幾個、誰先做、何時暫停", "盡快完成，合計吞吐越高越好"],
    ], [1.9, 3.9, 3.2], y=y + 0.02, row_h=0.28)
    lay[8] = otext(s, [
        ("h", "研究問題"),
        ("i", "**可不可行：**現有的分配演算法（基地台領域的，以及影像與通用領域的）放進三種工作同卡的環境，"
              "守不守得住實體層與推論？"),
        ("i", "**怎麼選：**在不同的情境要求下（負載高低、可靠度要求、訓練作業多寡），哪一種演算法比較合適？"),
        ("i", "**能不能更好：**把各演算法的長處結合起來，能不能設計出一個新的演算法？"),
    ], y=y + 0.06)

    # ------------------------------------------------------------ 9 貢獻②
    s = d.oslide("貢獻②　預計貢獻",
                 "來源：使用者在 v2.1.1 第 8–9 頁寫的四點；待解決問題 P7、P12、P15、P23、P31、P32；08 第四、七節。"
                 "出入：決策表 P32（11-24）的定位是「量測＋把既有做法搬到基地台環境的修正＋同平台比較」，"
                 "前一版簡報寫「不是全新演算法；各元件都有前例」。本頁第 4 項照使用者 11-26 的寫法寫成「設計一個新的演算法」，"
                 "並註明元件沿用既有做法；兩種說法哪一個是論文的定位，待使用者決定。"
                 "第 2 項的做法依 P7（差異表、校準檢查）；第 3 項頁面只寫「透過指標」、不列舉（使用者 11-26 指示）；第 4 項的元件依 P32 與 08 第一節。"
                 "「現象預期可推廣、數字只適用本平台」依 P23（現象只在一個平台量過，是推論，用「預期」）。")
    lay[9] = otext(s, [
        ("lead", "四項預計貢獻，對應前一頁的問題定義與三個研究問題"),
        ("c", "**1　提出三種工作的分配問題**　把邊緣主機一張 GPU 上的 RAN 實體層、RAN 推論應用、RAN 線上訓練應用"
              "當成三種不同的工作，定義怎麼分配；既有研究只處理其中兩種。"),
        ("c", "**2　比較不同演算法的可行性**　把基地台領域與影像、通用領域的代表做法在同一台主機上重現，"
              "放進三種工作同卡的環境比較；每一個都附上與原文的差異表與校準檢查。"),
        ("c", "**3　提出不同情境要求下的演算法推薦**　透過指標比較各演算法，整理出不同情境要求下該選哪一種。"),
        ("c", "**4　結合各演算法的優劣，設計一個新的演算法**　預計沿用既有做法裡有效的元件（查表准入、排序、暫停），"
              "並讓它同時跟隨實體層與推論兩種負載。"),
        ("n", "以上都是預計要做的事，本簡報不放結果。現象的結論預期可推廣；數字只適用本平台。"),
    ])

    # ------------------------------------------------------------ 10 方法研究①
    s = d.oslide("方法研究①　第一個決策點：要不要事先隔離",
                 "來源：03 第二節、11-21 15:30（MPS 文件）；待解決問題 P6、P11、P32；01_v2 §3.5；08 第一、七節。"
                 "但書：預期的好處與代價只寫方向，不放本文數字。本文的 GPU 是 A40，沒有 MIG；隔離用 Green Context 切運算單元"
                 "（先例 [9][10]），不隔離用 MPS 優先權。[9][10] 是預印本。[28] 的兩句是 11-24 核對引句所在節（未通讀）。"
                 "不隔離方向「放行前多看實體層超時」的准入尚未實作（P11）。隔離方向分兩層是 P32 的定位。",
                 quotes=[
                     (9, "overestimation starves co-located workloads, whereas underestimation may violate PHY "
                         "processing deadlines.", "Weaver §2"),
                     (21, "MPS itself is not designed to be aware of any SLO for any latency guarantees.", "GPUColo, IEEE ICDCS 2024, §I"),
                     (1, "In Scenario A, partitioning of the CPU and AI accelerator is crucial.",
                      "AI-RAN Alliance WG2, Platform and Infrastructure Orchestrator, §2.2"),
                     (1, "If a high-priority RAN service request arrives during an ongoing AI job (e.g., model training), the "
                         "orchestrator pauses or preempts the AI workload…", "同上 §5.3"),
                 ])
    y = otext(s, [
        ("h", "三種工作共用一張 GPU，最先要決定：實體層要不要有一塊專屬的運算資源"),
    ])
    y = otable(s, [
        ["", "事先隔離", "不隔離"],
        ["做法", "切一塊專屬的運算單元給實體層，其餘給 AI [9][10]", "三種工作共用整張卡，AI 以較低的優先權執行 [28]"],
        ["預期的好處", "實體層的期限比較守得住", "AI 用得到整張卡，預期完成得比較快"],
        ["預期的代價", "留多了，AI 可用的資源變少；留少了，實體層超時。所以保留量要跟著負載調整 [9]",
         "優先權只是提示，不是保證；預期實體層超時較多 [21][28]"],
        ["接著要決定的", "兩層：先決定保留多少給實體層，再決定剩下的怎麼分給推論與線上訓練",
         "同一套推論與線上訓練的編排；放行訓練前多看一項：實體層超時是否超過目標"],
    ], [1.3, 3.85, 3.85], y=y + 0.04)
    lay[10] = otext(s, [
        ("h", "本文的做法"),
        ("i", "**兩個方向都做：**切分與優先權（暫停或搶占）是共用加速器的兩種基本手段，聯盟文件兩種都列；"
              "兩者的取捨（實體層的可靠度 對 AI 可用的資源）要在同一個平台上量出來 [1]"),
        ("i", "**兩邊用同樣的方式安排推論與訓練：**這樣兩個方向唯一的差別就是「有沒有隔離」，比出來的結果才能歸因到隔離上。"),
        ("p", "後面各頁依這兩個方向展開。"),
    ], y=y + 0.06)
    for _k in sorted(lay):
        print("版面估計：第 %d 頁內容下緣約 %.2f 吋（可用到 4.75 吋）" % (_k, lay[_k]))

    # ============================================================ 以下沿用 v1（原第 3 頁起），內容不動
    # ------------------------------------------------------------ 3 需求①
    # 第 3–5 頁比照舊版格式：整頁寬中文條目、句尾灰色小編號；英文原句只放備忘錄
    s = d.slide("需求①　實體層與 AI 訓練開始共用同一張 GPU",
                "來源：01_v2 §3.1、07 §8.1；待解決問題 P28。引句為筆記所錄原文。",
                quotes=[
                    (1, "If a high-priority RAN service request arrives during an ongoing AI job (e.g., model training), "
                        "the orchestrator pauses or preempts the AI workload…",
                     "AI-RAN Alliance WG2, Platform and Infrastructure Orchestrator, §5.3；對應要求在 §6.1.6"),
                    (1, "partitioning of the CPU and AI accelerator is crucial", "同上 §2.2"),
                    (3, "A novel aspect of this work is the co-location of training and inference workloads on the same "
                        "NVIDIA GPU-centric RAN server, wherein the GPU is simultaneously used for real-time L1/L2 "
                        "processing and AI model training for traffic prediction.",
                     "Basaran et al., IEEE ICC 2025, Abstract"),
                ])
    old_body(s, [
        ("文獻怎麼說", [
            "**共存已被寫成要處理的情況：**產業聯盟 AI-RAN Alliance WG2 的白皮書，把「RAN 與 AI 訓練共存、RAN 優先」"
            "寫成要處理的情況（§5.3，對應要求在 §6.1.6） [1]",
            "**共用時必須切分資源：**同一份文件指出，同一台伺服器共用時，必須切分 CPU 與加速器（§2.2） [1]",
            "**測試床已宣稱同卡進行：**Basaran 等人（IEEE ICC 2025）在摘要宣稱，同一張 GPU 同時做實體層處理"
            "和流量預測模型的訓練 [3]",
        ]),
        ("但書：怎麼編排還缺量測依據", [
            "**聯盟文件沒有量化要求：**這份文件是白皮書，量化要求留待後續研究 [1]",
            "**測試床沒有共跑量測：**這篇論文只有宣稱，實驗沒有共跑量測 [3]",
            "**所以：**有需求、有人開始做，但怎麼編排，本次讀到的範圍內未見量測依據。",
        ]),
    ])

    # ------------------------------------------------------------ 4 需求②
    s = d.slide("需求②　線上再訓練預期在基地台旁進行",
                "來源：01_v2 §3.1、01_來源研讀紀錄/附錄一、03（Q2 擴增依據）；P28。",
                quotes=[
                    (4, "(Note that subsequent online learning would be expected to occur in the execution environment.)",
                     "O-RAN.WG2.AIML-v01.03, §5.2"),
                    (2, "This AI model will require online training, testing, and validation of the model and model "
                        "inference. It can be done at a configurable frequency of TTI for training and inference.",
                     "O-RAN nGRG RR-2024-10, §2.5"),
                    (5, "site-specific finetuning remains effective over time but motivate continued finetuning after "
                        "deployment.",
                     "Wiesmayr et al., arXiv 2609.04004"),
                ])
    old_body(s, [
        ("文獻怎麼說", [
            "**線上學習預期在執行環境進行：**O-RAN 技術報告（WG2 AIML-v01.03 §5.2）指出，初始訓練之後的線上學習"
            "預期在執行環境進行；原文是括號附註，講的是 RIC 上的 ML 應用 [4]",
            "**基頻內的模型需要線上訓練：**O-RAN 研究報告（nGRG RR-2024-10 §2.5）指出，基頻內的模型需要線上訓練，"
            "且可由 dApp 承載 [2]",
            "**部署後有持續微調的必要：**實測研究顯示站點專屬微調有效，並指出部署後有持續微調的必要；"
            "講的是全神經接收機 [5]",
        ]),
        ("但書：三份來源各自的適用範圍", [
            "**研究報告不代表聯盟立場：**這份研究報告在首頁聲明不代表 O-RAN 聯盟立場，講的是 O-DU 內的 dApp [2]",
            "**實測的對象不同：**實測研究的對象是神經接收機，不是本文用的模型 [5]",
            "**只支持線上學習：**O-RAN 技術報告只支持線上學習；初始訓練明寫放中央 [4]",
        ]),
    ])

    # ------------------------------------------------------------ 5 需求③
    s = d.slide("需求③　定位：新興情境，並照實寫出相反的做法",
                "來源：07 §8.1 結論、01_來源研讀紀錄/附錄一（中央派與邊緣派）、(封存)01；P28。"
                "決策編號：「本文怎麼寫」一段依 P28；第 4 條「再訓練頻率當成變因」依 P27。",
                quotes=[
                    (6, "At model drift RBS triggers AI model re-training and deployment of new model by Centralized "
                        "Training System in the cloud.",
                     "Ericsson blog, 2022-03-23"),
                    (7, "Deploying multiple clusters dedicated to specific workload domains (Scenario 1) is closely "
                        "aligned with how RAN and adjacent compute resources are deployed in current commercial networks.",
                     "Ericsson／SoftBank, AI-RAN Orchestration, 2026"),
                    (4, "…provide the assurances that ML training would not affect its runtime network function processing.",
                     "O-RAN.WG2.AIML-v01.03, §5.2"),
                ])
    old_body(s, [
        ("相反的做法：文獻記載的現況", [
            "**再訓練送雲端：**Ericsson 部落格（2022-03-23）描述的流程，把模型漂移後的再訓練與新模型部署"
            "交給雲端的集中訓練系統 [6]",
            "**現行商用多為各自叢集：**Ericsson 與 SoftBank 的 AI-RAN 編排報告（2026）指出，依工作領域各自部署"
            "專用叢集的情境，最接近現行商用網路的部署方式 [7]",
            "**訓練不得影響執行期處理：**O-RAN 技術報告（§5.2）提到，要保證 ML 訓練不影響執行期的網路功能處理 [4]",
        ]),
        ("本文怎麼寫", [
            "**定位成新興情境：**寫成共用基礎設施下會遇到的問題，不主張是現行網路的普遍做法；並照實寫出"
            "上面的相反做法：現行商用多為各自叢集，有具體流程的廠商文件多把再訓練送雲端 [6][7]",
            "**只談線上再訓練：**初始訓練放中央，不在本文範圍 [4]",
            "**把技術報告那句話當成要回答的問題：**訓練放在一起時，怎麼保證不影響執行期處理 [4]",
            "**再訓練頻率當成變因：**「實際多久再訓練一次」在本次讀到的範圍內未見實測文獻，"
            "當成變因掃描並寫進限制。",
        ]),
    ], size=11)   # 本頁七條，11.5 pt 會碰到右下角標誌

    # ------------------------------------------------------------ 6 研究現況①
    s = d.slide("研究現況①　基地台文獻：停在「切多少給實體層」",
                "來源：08 第七節、00_總表 RAN 段與跨篇觀察 2、各篇筆記第 0 節；03（11-23 00:25 定位）。")
    rows = [
        ["論文", "發表", "同卡的 AI 工作", "決定什麼"],
        ["YinYangRAN [8]", "INFOCOM 2024", "ML 推論", "每個週期選給實體層的運算單元比例，其餘給 ML"],
        ["Weaver [9]", "arXiv 2026", "一個基礎模型訓練；無推論", "實體層優先、不預測；剩餘運算單元給訓練"],
        ["Beaver [10]", "arXiv 2026", "LLM 推論；無訓練", "逐時槽切運算單元；多個 AI 的協調列為未來工作"],
        ["Eunoia [11]", "arXiv 2026", "LLM 推論；無訓練", "預測下一時槽的運算單元需求，其餘給 AI"],
        ["C2AIR [12]／CAORA [13]", "arXiv 2026／OJ-COMS 2025", "AI 推論服務（數值、模擬）", "各站留多少 MIG 切片給實體層、AI 服務放哪"],
        ["Control-Compute\nGovernance [14]", "arXiv 2026", "一個 LLM 推論；無訓練", "推論可拿的份額，以守住實體層時間預算"],
    ]
    table(s, L, TOP, 9.0, [2.0, 1.35, 2.35, 3.9], rows, size=9, row_h=0.36)
    textbox(s, L, TOP + 2.72, 9.0, 0.75, [
        {"t": "共同點：都在決定**留多少給實體層**。剩下的資源怎麼分給多個有期限的推論與多個再訓練，"
              "本次讀到的範圍內未見（總表 24 篇基地台文獻，未見把訓練作業當成被排程的對象）。", "size": 10.5},
        {"t": "分類用語（全簡報只出現這一次）：聯盟把「改善基地台自身效能的 AI」稱 AI-for-RAN，"
              "「與基地台並行的外來 AI」稱 AI-on-RAN [49]。本文同卡的是前者；Weaver、Beaver 的是後者。",
         "size": 9, "color": MUTE},
    ])

    # ------------------------------------------------------------ 7 研究現況②
    s = d.slide("研究現況②　訓練與推論共存的例子，在邊緣影像與通用領域",
                "來源：00_總表 影像段、通用段與跨篇觀察 1；各篇筆記第 0 節。")
    left = [
        ["邊緣影像", "做法（一句話）"],
        ["Ekya [15]\nNSDI 2022", "每個視窗試訓估精度，在推論與重訓間分 GPU"],
        ["AdaInf [16]\nSIGCOMM 2023", "把重訓切小段，塞進推論期限的空檔"],
        ["RECL [17]\nNSDI 2023", "模型庫挑舊模型＋線上重訓（推論在裝置端）"],
        ["Corun [18]\nSensors 2024", "離線量好一個重訓配幾個推論，照表放"],
        ["Octopus [19]\nComput. Netw. 2026", "依精度敏感度分多模型的重訓資源；無推論期限"],
        ["Dora [20]\nIEEE TMC 2026", "每 1 秒選重訓組態與推論放置；用 MPS"],
    ]
    right = [
        ["通用領域", "做法（一句話）"],
        ["GPUColo [21]\nICDCS 2024", "雙層回饋：訓練休眠＋MPS 份額"],
        ["AOCL [22]\nRTSS 2026", "單一嵌入式 GPU；調訓練批次與交替間隔，加 p99 期限保護"],
        ["Mudi [23]\nEuroSys 2025", "MPS 共用；推論延遲對份額呈分段線性"],
        ["Orion [24]\nEuroSys 2024", "攔截 kernel，依剖析決定何時放行"],
        ["Tally [25]\nASPLOS 2025", "虛擬化層把盡力而為的 kernel 切片或可搶占"],
    ]
    table(s, L, TOP, 4.45, [1.75, 2.7], left, size=8.5, row_h=0.36)
    table(s, 5.05, TOP, 4.45, [1.95, 2.5], right, size=8.5, row_h=0.36)
    card(s, 5.05, TOP + 2.52, 4.45, 0.93, fill=WARM_FILL)
    textbox(s, 5.13, TOP + 2.54, 4.3, 0.89, [
        {"t": "缺口", "size": 11, "bold": True, "color": NAVY, "after": 1},
        {"t": "這些方法都沒有實體層這個「最高優先、期限 1 ms、隨流量變動」的第三種工作。"
              "三種工作同卡、且同時跟隨實體層與推論兩種負載的編排，本次讀到的範圍內未見。", "size": 9.5, "after": 0},
    ], anchor=MSO_ANCHOR.MIDDLE)

    # ------------------------------------------------------------ 8 目標與貢獻
    s = d.slide("研究目標與預計貢獻",
                "來源：待解決問題 P10、P12、P23、P32；08 第四、七節。現象清單只列要回答的問題，不放數字。")
    card(s, L, TOP, 9.0, 0.62, fill=NAVY)
    textbox(s, L + 0.12, TOP + 0.02, 8.76, 0.58, [
        {"t": "目標：實體層與推論守得住的前提下，把 GPU 用滿，讓線上再訓練盡快完成、吞吐最高。",
         "size": 12, "bold": True, "color": WHITE, "after": 0}], anchor=MSO_ANCHOR.MIDDLE)
    cols = [
        ("① 量測到的現象（主體）", [
            "三種工作共用一張 GPU 時怎麼互相影響。",
            "要回答：可並行的訓練數是否隨實體層負載移動？",
            "訓練合計產出是否隨作業數增加？",
            "固定保留的代價有多大？",
        ]),
        ("② 換環境的修正（方法）", [
            "把通用／影像領域的查表准入、排序、暫停搬到基地台環境。 [18][23]",
            "修正：表同時跟隨實體層與推論負載；依負擔而不是個數；保留量升高時暫停。",
            "不是全新演算法；各元件都有前例。",
        ]),
        ("③ 同平台重現的比較", [
            "把對照方法在同一台機器上重現。",
            "每篇附差異表與校準檢查。",
            "做不到的部分，照實寫成發現。 ⟦P7⟧",
        ]),
    ]
    for i, (t, ls) in enumerate(cols):
        x = L + i * 3.04
        card(s, x, TOP + 0.74, 2.92, 2.05)
        paras = [{"t": t, "size": 11.5, "bold": True, "color": NAVY, "after": 4}]
        paras += [{"t": l, "bullet": "•", "size": 10.2} for l in ls]
        textbox(s, x + 0.08, TOP + 0.8, 2.76, 2.2, paras)
    textbox(s, L, TOP + 2.9, 9.0, 0.5, [
        {"t": "定位＝兩層 ⟦P32⟧：既有基地台研究做第一層；本文補第二層與兩層的配合。"
              "結論分兩類：現象預期可推廣，數字只適用本平台。 ⟦P23⟧", "size": 9.5, "color": GRAY}])

    # ------------------------------------------------------------ 9 方法①
    s = d.slide("方法①　為什麼分隔離與非隔離兩個方向",
                "來源：03 第二節、11-21 15:30（MPS 文件）、P6、P11；01_v2 §3.5。預期取捨只寫方向，不放本文數字。")
    card(s, L, TOP, 4.42, 2.45)
    textbox(s, L + 0.1, TOP + 0.05, 4.22, 2.35, [
        {"t": "隔離：實體層有專屬的運算單元", "size": 12, "bold": True, "color": NAVY},
        {"t": "A40 沒有 MIG；用 Green Context 把 84 個運算單元切一塊給實體層。先例：Weaver、Beaver。 [9][10]", "bullet": "•"},
        {"t": "好處：保得住 1 ms 期限。", "bullet": "•"},
        {"t": "代價：留多了，AI 可用的資源變少；留少了，實體層超時。所以保留量要跟著負載調。", "bullet": "•"},
        {"t": "“overestimation starves co-located workloads, whereas underestimation may violate PHY "
              "processing deadlines.”", "italic": True, "color": NAVY, "size": 9, "after": 1},
        {"t": "— Weaver §2 [9]", "size": 8, "color": MUTE, "after": 0},
    ], size=10)
    card(s, 5.08, TOP, 4.42, 2.45)
    textbox(s, 5.18, TOP + 0.05, 4.22, 2.35, [
        {"t": "非隔離：三者共用整張卡", "size": 12, "bold": True, "color": NAVY},
        {"t": "不預留；AI 以 MPS 低優先執行。", "bullet": "•"},
        {"t": "好處：AI 用得到整張卡，預期較快。", "bullet": "•"},
        {"t": "代價：優先權只是提示，不是保證；預期實體層超時較多。", "bullet": "•"},
        {"t": "“CUDA priority levels are not guarantees of execution order – they are only a "
              "performance hint to the CUDA driver.”", "italic": True, "color": NAVY, "size": 9, "after": 1},
        {"t": "— NVIDIA MPS 文件 Release 620, §1.1.11.8 [28]", "size": 8, "color": MUTE, "after": 4},
        {"t": "\u201cMPS itself is not designed to be aware of any SLO for any latency guarantees.\u201d",
         "italic": True, "color": NAVY, "size": 9, "after": 1},
        {"t": "— GPUColo §I [21]", "size": 8, "color": MUTE, "after": 0},
    ], size=10)
    textbox(s, L, TOP + 2.55, 9.0, 0.9, [
        {"t": "為什麼兩個都做", "size": 11, "bold": True, "color": NAVY, "after": 1},
        {"t": "切分與優先權（暫停或搶占）是 GPU 共用的兩種基本手段，同一份聯盟文件兩種都列。 [1] "
              "期限只有 1 ms，兩者的取捨（可靠度 對 AI 可用資源）要在同一平台量出來。 ⟦P6、P11⟧", "size": 10, "after": 0},
    ])

    # ------------------------------------------------------------ 10 方法②
    s = d.slide("方法②　整體架構：隔離方向兩層；非隔離方向同一套訓練編排",
                "來源：P6、P10、P11、P32；08 第一、七節。")
    # 輸入
    textbox(s, L, TOP, 1.7, 0.26, [{"t": "輸入（會變動）", "size": 10, "bold": True, "color": NAVY}])
    box(s, L, TOP + 0.3, 1.7, 0.6, "實體層負載\n每時槽碼塊數", size=9, fill=WHITE)
    box(s, L, TOP + 1.05, 1.7, 0.6, "推論負載\n每站使用者數", size=9, fill=WHITE)
    box(s, L, TOP + 1.8, 1.7, 0.6, "再訓練作業\n定期到達", size=9, fill=WHITE)
    # 隔離方向
    card(s, 2.55, TOP, 6.95, 1.72, fill=CARD_FILL)
    textbox(s, 2.63, TOP + 0.02, 3.0, 0.26, [{"t": "隔離方向", "size": 10.5, "bold": True, "color": NAVY}])
    box(s, 2.75, TOP + 0.36, 2.75, 1.2,
        "**第一層：實體層保留多少**\n依實體層負載決定保留階\n（16／24／32／48／64 個運算單元）", size=9.5, fill=WHITE)
    box(s, 6.55, TOP + 0.36, 2.8, 1.2,
        "**第二層：剩下的怎麼分**\n推論受保護、不調整\n多個再訓練：准入、排序、暫停", size=9.5, fill=WHITE)
    arrow(s, 5.5, TOP + 0.78, 6.55, TOP + 0.78, "保留階", 5.62, TOP + 0.5)
    arrow(s, 6.55, TOP + 1.2, 5.5, TOP + 1.2)
    textbox(s, 5.47, TOP + 1.22, 1.15, 0.26, [{"t": "升高時暫停", "size": 8.5, "color": NAVY, "bold": True,
                                                "after": 0, "align": PP_ALIGN.CENTER}])
    # 非隔離方向
    card(s, 2.55, TOP + 1.84, 6.95, 1.2, fill=WARM_FILL)
    textbox(s, 2.63, TOP + 1.86, 3.0, 0.26, [{"t": "非隔離方向", "size": 10.5, "bold": True, "color": NAVY}])
    box(s, 2.75, TOP + 2.16, 2.75, 0.76, "不保留\nAI 以 MPS 低優先執行", size=9.5, fill=WHITE)
    box(s, 6.55, TOP + 2.16, 2.8, 0.76, "**同一套第二層訓練編排**\n准入另外看實體層超時是否超過目標",
        size=9.5, fill=WHITE)
    arrow(s, 5.5, TOP + 2.54, 6.55, TOP + 2.54)
    arrow(s, 2.2, TOP + 0.6, 2.75, TOP + 0.9)
    arrow(s, 2.2, TOP + 1.35, 2.55, TOP + 1.35)
    arrow(s, 2.2, TOP + 2.1, 2.55, TOP + 2.3)
    textbox(s, L, TOP + 3.1, 7.7, 0.4, [
        {"t": "兩個方向跑同一套訓練編排，才比得出手段本身的差別。 ⟦P11⟧ "
              "非隔離方向的「看實體層超時」准入尚未實作。〔待補〕", "size": 9.5}])

    # ------------------------------------------------------------ 11 比較①
    s = d.slide("預計比較①　第一層：實體層保留多少",
                "來源：P7、P15、P18；03（11-23 02:49 對照方法必要性、11-24 11:04 Weaver 規則）；附錄己。")
    rows = [
        ["做法", "原文怎麼做", "本文怎麼重現", "改寫程度", "狀態"],
        ["固定保留", "—（基準）", "固定留 32／48／64 個運算單元", "無", "已有"],
        ["YinYangRAN [8]", "每個週期選滿足可靠度的最小份額（原文的 YYR-Lite；主方法 YYR-Full 另用學習）；用 MPS、A100、客製驅動；重設期間實體層退回 CPU",
         "照論文完整實作；解碼器改用 cuPHY；換份額要重啟行程", "中：演算法保留，硬體與驅動不同", "未做\n（約一週）"],
        ["Weaver 規則 [9]", "需求升高立刻多留；連續 30 個時槽可少一階才降；另改 MAC 排程器抹平需求",
         "只取保留規則；不做需求抹平與切塊訓練", "高：只取一條規則", "已實作"],
        ["Beaver 簡化版 [10]", "運算單元需求模型＋逐時槽切換＋記憶體頻寬守衛（改 kernel）",
         "只做「只切運算單元」；需求模型在 A40 重新擬合", "高：標為簡化版，不稱 Beaver", "未做\n（約一天）"],
        ["非預知動態保留", "—", "照當下需求查表決定保留量，不用未來資訊〔定義待確認〕", "—", "進行中"],
    ]
    table(s, L, TOP, 9.0, [1.45, 2.6, 2.5, 1.55, 0.9], rows, size=8.5, row_h=0.4)
    textbox(s, L, TOP + 2.8, 9.0, 0.65, [
        {"t": "為什麼可以比：四者都在回答同一題「留多少運算單元給實體層」，且 GPU 上放的都是 LDPC 類的解碼負載。 [8][9][10]",
         "size": 9.5, "after": 2},
        {"t": "參考線：預知未來 80 ms 的版本只當參考，不當成可實現的方法。 ⟦P18、P21⟧", "size": 9.5, "after": 0},
    ])

    # ------------------------------------------------------------ 12 比較②
    s = d.slide("預計比較②　第二層：推論與再訓練怎麼編排",
                "來源：P15、P31；03（11-23 20:53 Corun 差異表、23:38 GPUColo／AOCL 差異表、11-24 校準）。")
    rows = [
        ["做法", "原文怎麼做", "本文怎麼重現", "改寫程度", "狀態"],
        ["Corun [18]", "離線量表：一個重訓配幾個推論；先到先做、不搶占",
         "角色對調：推論固定，決定放幾個訓練；原文判準與期限判準都做", "中", "已實作\n附差異表"],
        ["GPUColo [21]", "內層每 4 秒調訓練休眠時間；外層每 100 秒調 MPS 份額（要重啟）",
         "內層照做；外層不做；多個訓練共用同一個休眠值", "中", "已實作\n校準通過（定性）"],
        ["AOCL [22]", "同時調訓練批次與交替間隔；p99 期限保護；控制週期 100 ms（γ、η、T_safe 原文未給數值，本文自設）",
         "只調間隔；批次不調。是否讓它調批次〔待確認〕", "高：重現程度低", "已實作\n校準部分通過"],
        ["Mudi [23]", "延遲對份額的分段線性模型；負載變化率超過 50% 重調；守不住時暫停訓練",
         "重現這三個核心部分；程式未公開", "中〔建議，待確認〕", "未做\n（約三到四天）"],
    ]
    table(s, L, TOP, 9.0, [1.2, 2.75, 2.75, 1.2, 1.1], rows, size=8.5, row_h=0.46)
    textbox(s, L, TOP + 2.55, 9.0, 0.95, [
        {"t": "為什麼可以比：四者都是「同一張 GPU 上的推論＋訓練」方法，而且都不改模型內容，只控制訓練的節奏或份額。",
         "size": 9.5, "after": 2},
        {"t": "它們共同缺的：沒有實體層這個第二個變動來源；原文多為一個訓練。這正是本文要量的差別。", "size": 9.5, "after": 2},
        {"t": "另加簡單規則當基準：固定上限、先到先做、短者先。Ekya 不列入直接比較（它依精度收益決定，本文演算法不看精度）。 ⟦P1⟧",
         "size": 9.5, "after": 0},
    ])

    # ------------------------------------------------------------ 13 比較③
    s = d.slide("預計比較③　改寫程度為何可接受；兩個方向的設計方針",
                "來源：P7、P15、P21、P31；附錄己；08 第一節。")
    card(s, L, TOP, 4.42, 3.3)
    textbox(s, L + 0.1, TOP + 0.05, 4.22, 3.2, [
        {"t": "接受「做不到完全重現」的四條標準 ⟦P7⟧", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "不宣稱超出實際做到的。", "bullet": "1."},
        {"t": "差異逐篇列表。", "bullet": "2."},
        {"t": "重寫的版本要校準：在接近原文的條件下，確認看得到同樣的趨勢。", "bullet": "3."},
        {"t": "做不到的部分，當成發現來寫。", "bullet": "4."},
        {"t": "為什麼做不到完全重現", "size": 10.5, "bold": True, "color": NAVY},
        {"t": "Beaver：中介層未公開、硬體不同。", "bullet": "•", "size": 9.5},
        {"t": "Weaver：要改 MAC 排程器，執行環境未公開。", "bullet": "•", "size": 9.5},
        {"t": "YinYangRAN：無程式、用客製驅動。", "bullet": "•", "size": 9.5},
        {"t": "實作順序 ⟦P15、P31⟧：先第二層對照，再第一層；Mudi 排在校準之後。", "size": 9.5, "after": 0},
    ], size=10)
    card(s, 5.08, TOP, 4.42, 3.3)
    textbox(s, 5.18, TOP + 0.05, 4.22, 3.2, [
        {"t": "本文兩個方向的設計方針", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "**隔離方向**", "size": 10.5},
        {"t": "第一層不靠預知：需求升高立刻多留，一段時間用不到才降。 ⟦P18⟧", "bullet": "•"},
        {"t": "第二層：查表准入、排序、步與步之間暫停。", "bullet": "•"},
        {"t": "兩層要配合：保留量變，能放的訓練數跟著變。", "bullet": "•"},
        {"t": "**非隔離方向**", "size": 10.5},
        {"t": "同一套第二層；准入多看一項：實體層超時是否超過目標。 ⟦P11⟧", "bullet": "•"},
        {"t": "**共同**", "size": 10.5},
        {"t": "不改訓練內容，只控制節奏；推論本身不調整；演算法不看精度。 ⟦P1、P10、P17⟧", "bullet": "•"},
    ], size=10)

    # ------------------------------------------------------------ 14 流程①
    s = d.slide("預計流程①　第一層：實體層保留量（Weaver 式規則）",
                "來源：03（11-24 11:04）、P18、P29；Weaver 筆記第 2 節（演算法 1）。")
    y0 = TOP + 0.1
    box(s, L, y0, 1.55, 0.62, "每個時槽\n讀本時槽碼塊數", size=9)
    box(s, 2.4, y0, 1.6, 0.62, "查表\n得「所需保留階」", size=9)
    box(s, 4.4, y0 - 0.14, 1.7, 0.9, "所需階\n高於目前階？", size=9, fill=WHITE, shape=MSO_SHAPE.DIAMOND)
    box(s, 6.55, y0, 1.65, 0.62, "**立刻升到所需階**", size=9.5, fill=WARM_FILL)
    arrow(s, 2.05, y0 + 0.31, 2.4, y0 + 0.31)
    arrow(s, 4.0, y0 + 0.31, 4.4, y0 + 0.31)
    arrow(s, 6.1, y0 + 0.31, 6.55, y0 + 0.31, "是", 6.18, y0 + 0.05)
    box(s, 4.4, y0 + 1.15, 1.7, 0.9, "連續 H 毫秒\n只需較低階？", size=9, fill=WHITE, shape=MSO_SHAPE.DIAMOND)
    arrow(s, 5.25, y0 + 0.76, 5.25, y0 + 1.15, "否", 5.3, y0 + 0.82)
    box(s, 6.55, y0 + 1.29, 1.65, 0.62, "**降一階**", size=9.5, fill=WARM_FILL)
    arrow(s, 6.1, y0 + 1.6, 6.55, y0 + 1.6, "是", 6.18, y0 + 1.34)
    box(s, 6.55, y0 + 2.4, 1.65, 0.55, "**維持目前階**", size=9.5, fill=WARM_FILL)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(5.25), Inches(y0 + 2.05), Inches(5.25),
                                Inches(y0 + 2.67))
    ln.line.color.rgb = NAVY
    ln.line.width = Pt(1.25)
    arrow(s, 5.25, y0 + 2.67, 6.55, y0 + 2.67, "否", 5.3, y0 + 2.2)
    box(s, 8.55, y0, 0.95, 2.95, "把目前\n保留階\n通知\n第二層", size=9.5)
    arrow(s, 8.2, y0 + 0.31, 8.55, y0 + 0.31)
    arrow(s, 8.2, y0 + 1.6, 8.55, y0 + 1.6)
    arrow(s, 8.2, y0 + 2.67, 8.55, y0 + 2.67)
    textbox(s, L, y0 + 0.85, 3.6, 2.2, [
        {"t": "依據與差異", "size": 11, "bold": True, "color": NAVY},
        {"t": "不預測：“instead of predicting future demand, WEAVER adopts a RAN-first approach” [9]",
         "bullet": "•"},
        {"t": "原文保持約 15 毫秒，另有快速降階；本文把保持時間 H 當參數，在調整段決定。", "bullet": "•"},
        {"t": "查表：離線量各碼塊數要幾個運算單元才來得及。做法參考 Weaver 的離線查表與 YinYangRAN 的「選滿足可靠度的最小份額」。 [8][9] ⟦P29⟧",
         "bullet": "•"},
        {"t": "表的餘量是參數，要報敏感度。", "bullet": "•"},
    ], size=9.3)

    # ------------------------------------------------------------ 15 流程②
    s = d.slide("預計流程②　第二層：推論與再訓練的編排",
                "來源：03（11-23 20:53、23:38；11-24 11:33、13:1x）、P10、P17；08 第二節。")
    steps = [
        ("①", "讀輸入", "第一層保留階\n推論負載（每批人數）"),
        ("②", "查表", "各模型此刻\n最多可並行幾個（C）"),
        ("③", "依負擔放行", "每個作業負擔＝1／C\n放到比例和 ≤ 1 為止"),
        ("④", "排序", "寬裕不足者先\n其餘剩餘時間短者先"),
        ("⑤", "讓路", "保留量升高時\n多出來的訓練\n在步與步之間暫停"),
    ]
    w, gap = 1.62, 0.225
    for i, (n, t, body) in enumerate(steps):
        x = L + i * (w + gap)
        card(s, x, TOP + 0.05, w, 1.5, fill=CARD_FILL, line=NAVY)
        textbox(s, x + 0.04, TOP + 0.08, w - 0.08, 1.44, [
            {"t": n + " " + t, "size": 11, "bold": True, "color": NAVY, "align": PP_ALIGN.CENTER, "after": 4},
            {"t": body, "size": 9.3, "align": PP_ALIGN.CENTER, "after": 0},
        ], anchor=MSO_ANCHOR.MIDDLE)
        if i < 4:
            arrow(s, x + w, TOP + 0.8, x + w + gap, TOP + 0.8)
    # 回圈
    arrow(s, L + 4 * (w + gap) + w / 2, TOP + 1.55, L + 4 * (w + gap) + w / 2, TOP + 1.82)
    cn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(L + w / 2), Inches(TOP + 1.82),
                                Inches(L + 4 * (w + gap) + w / 2), Inches(TOP + 1.82))
    cn.line.color.rgb = NAVY
    cn.line.width = Pt(1.25)
    arrow(s, L + w / 2, TOP + 1.82, L + w / 2, TOP + 1.55)
    textbox(s, 3.4, TOP + 1.84, 3.2, 0.26, [
        {"t": "定期重新決定；保留量降低後恢復被暫停的作業", "size": 8.5, "color": NAVY,
         "align": PP_ALIGN.CENTER, "after": 0}])
    textbox(s, L, TOP + 2.15, 4.4, 1.35, [
        {"t": "借自哪裡", "size": 11, "bold": True, "color": NAVY},
        {"t": "查表准入：Corun 的離線量表。 [18]", "bullet": "•"},
        {"t": "執行時修正（選用）：推論延遲逼近期限就縮預算，借 GPUColo、AOCL 的回饋。 [21][22]", "bullet": "•"},
        {"t": "暫停：聯盟文件的 “pauses or preempts the AI workload”。 [1]", "bullet": "•"},
    ], size=9.3)
    textbox(s, 5.1, TOP + 2.15, 4.4, 1.35, [
        {"t": "本文的修正", "size": 11, "bold": True, "color": NAVY},
        {"t": "表多兩維：實體層保留階、推論負載。", "bullet": "•"},
        {"t": "「比例和 ≤ 1」是把 Corun 的表延伸到多種作業混跑；原文沒有。", "bullet": "•"},
        {"t": "暫停不損失進度，記憶體不釋放。 ⟦P17⟧", "bullet": "•"},
        {"t": "非隔離方向：③ 多一個條件（實體層超時）。〔尚未實作〕", "bullet": "•"},
    ], size=9.3)

    # ------------------------------------------------------------ 16 實驗 第一層 環境
    s = d.slide("實驗設計・第一層①　環境：為什麼可稱邊緣基地台主機",
                "來源：01_v2 §3.1、§3.2、§3.5；07 §8.2；待解決問題 E1、P5。")
    rows = [
        ["項目", "本文設定", "依據"],
        ["主機規模", "一台伺服器、32 核、125 GB、2 張 A40（各 84 個運算單元）",
         "[31] 邊緣 O-Cloud 可以只有一台伺服器（第 2 章）；需求表最低 16 核、128 GB（Table 4-1）。"],
        ["稱呼", "承載基頻加速與 RAN AI 功能的邊緣 O-Cloud 主機；不稱「在 RIC 上」",
         "情境 A：RIC、O-CU、O-DU 同一雲平台（§6.1）；可在同一台伺服器（第 6 章前言）。 [30] ⟦E1⟧"],
        ["實體層", "NVIDIA Aerial cuPHY 25.3.2 的 LDPC 解碼；寫明只代表實體層在 GPU 上的佔用",
         "Weaver、YinYangRAN 在 GPU 上放的也是 LDPC；Beaver 用同一套程式庫。 [8][9][10]"],
        ["期限", "每個時槽的解碼在 1 ms 內完成（規範未規定此期限 [62]）",
         "YinYangRAN 約 1 ms（Concordia 本身用 1.5／2 ms）；Weaver \"a typical 1-ms deadline\"。作者設定。 [8][9][26]"],
        ["共用機制", "無 MIG；隔離用 Green Context，非隔離用 MPS 優先權",
         "A40 規格書 \"MIG support No\"；Weaver、Beaver 用 Green Context；YinYangRAN 用 MPS。"],
    ]
    table(s, L, TOP, 9.0, [1.0, 3.5, 4.5], rows, size=8.8, row_h=0.42)
    quote(s, L, TOP + 2.72, 7.6, 0.62,
          "At a given location, the edge O-Cloud can scale from a single server to a clustered configuration "
          "with possibly hundreds of servers.",
          "O-RAN WG6 Cloud Platform Reference Designs v02.00, 第 2 章 [31]", size=8.8)
    source_line(s, "限制（要寫明）：卡上不是完整基頻；沒有無線鏈路，量不到對網路指標的後果；只有一台主機。")

    # ------------------------------------------------------------ 17 實驗 第一層 資料集
    s = d.slide("實驗設計・第一層②　資料集：來源、擴增、先例",
                "來源：P8、P21；03（Q2 11-21 14:04 擴增依據、11-23 20:21 流量切段、負載移動流量）；dataseet/domino_5g/SOURCE.md。")
    textbox(s, L, TOP - 0.02, 9.0, 0.5, [
        {"t": "來源：Domino 5G 排程紀錄 [34]。商用 5G（T-Mobile、100 MHz、TDD）；論文稱每個實驗為 30 分鐘通話，本文取用的檔案為 667.7 秒、約 24 萬筆（由檔案算出；與論文的差異待查）。"
              "上行授權依 3GPP 碼塊分段規則換成每時槽碼塊數。 [36] ⟦P8⟧", "size": 9.8, "after": 0}])
    rows = [
        ["擴增做法", "為什麼", "是否有人這樣做"],
        ["碼塊數 ×22，上限 640", "單站原樣換算太低，看不出保留量的取捨；×22 後的尖端約等於一張卡承載 8 個平均型或 4 個尖峰型基地台 [29]",
         "放大實網流量有先例：Concordia、Beaver（引句見下）。 [26][10] 倍數與上限是本文設定"],
        ["切成調整段 0–330 秒、評估段 335–665 秒", "防止看答案：查表與參數只在調整段決定，評估段只做最終比較 ⟦P21⟧", "有先例：前段訓練、後段評估 [50][51][52]"],
        ["重複播放三次", "一段只有 330 秒，正式長度的作業跑不完", "有先例：迴圈重播 [53][54]；RECL 刻意不重播 [17]，須說明"],
        ["負載移動拼接（×11／×22／×44 各一段）", "讓負載水準會移動，檢驗「任何固定保留值都不對」的情境", "縮放有先例 [56][57]（會扭曲時間樣式 [55]）；拼接未找到先例"],
        ["補充：馬德里每秒形狀 × Domino 時槽級跳動", "[35] 合成較長、起伏不同的流量；標明是合成，並寫明兩個假設", "未找到相同做法的先例"],
    ]
    table(s, L, TOP + 0.5, 9.0, [2.1, 3.6, 3.3], rows, size=8.5, row_h=0.39)
    textbox(s, L, TOP + 3.0, 9.0, 0.5, [
        {"t": "“scaled up to match that expected from 5G deployments (i.e., > ×10 increase in the aggregate "
              "traffic of each cell)” — Concordia §6 [26]　"
              "“replicate the resulting workload across 16 cells.” — Beaver §6.2 [10]",
         "size": 8.5, "italic": True, "color": NAVY, "after": 0}], line=1.05)

    # ------------------------------------------------------------ 18 實驗 第一層 比較與指標
    s = d.slide("實驗設計・第一層③　比較方法、指標、可靠度等級",
                "來源：P5、P18、P19、P20；03（11-23 12:26、12:31 門檻核對）。")
    card(s, L, TOP, 4.42, 3.0)
    textbox(s, L + 0.1, TOP + 0.05, 4.22, 2.9, [
        {"t": "預計比較", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "固定保留（32／48／64）", "bullet": "•"},
        {"t": "YinYangRAN [8]", "bullet": "•"},
        {"t": "Weaver 規則 [9]", "bullet": "•"},
        {"t": "Beaver 簡化版 [10]", "bullet": "•"},
        {"t": "非預知動態保留", "bullet": "•"},
        {"t": "參考線：預知 80 ms（不當成可實現的方法）", "bullet": "•"},
        {"t": "變因", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "保持時間 H；負載水準（含負載移動情境）。", "bullet": "•"},
        {"t": "提前量 0／5／20／80 ms 只當補充量測；「基地台提前 K2 個時槽知道上行授權」為本文推論。 [36] ⟦P18⟧", "bullet": "•"},
        {"t": "同時報代價：訓練量、推論超時。", "bullet": "•"},
    ], size=10)
    card(s, 5.08, TOP, 4.42, 3.0)
    textbox(s, 5.18, TOP + 0.05, 4.22, 2.9, [
        {"t": "指標與等級", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "可靠度＝1 ms 內完成解碼的時槽比例。參考 YinYangRAN（原文以傳輸區塊計，本文改以時槽計），目標當參數。 [8] ⟦P5⟧", "bullet": "•"},
        {"t": "等級：**99%、99.9%、99.99%**，本文參數；規範無直接對應條文。 ⟦P19⟧", "bullet": "•"},
        {"t": "99.99% 在 10 分鐘內只容許約 12 個時槽超時，結論較不穩，要寫明。", "bullet": "•"},
        {"t": "最終方法做至少 10 分鐘的長時間驗證（約 12 萬個時槽），主機要安靜。 ⟦P20⟧", "bullet": "•"},
        {"t": "不提 99.999%：出處是 CPU 上的 vRAN，且本文輪長驗不出來。 [26]", "bullet": "•"},
        {"t": "與 YinYangRAN 的差異要寫明：它算傳輸區塊、每秒分段；本文算時槽、整段平均。", "bullet": "•"},
        {"t": "措辭：寫「未觀察到超時」，不寫「保證」。", "bullet": "•"},
    ], size=9.6)

    # ------------------------------------------------------------ 19 實驗 第二層 環境
    s = d.slide("實驗設計・第二層①　環境：為什麼是基地台的 AI 場景",
                "來源：P1、P4、P9、P17、P26；03（11-23 00:41 定位與說法）；07 §10.1。")
    rows = [
        ["項目", "本文設定", "依據"],
        ["主機", "與第一層同一台；同一張 GPU 上再放推論與再訓練", "聯盟文件的同伺服器共用情境；測試床宣稱同卡訓練。 [1][3]"],
        ["模型份數", "每個基地台的每個模型各一份；8 站 × 3 種＝24 個",
         "站點專屬模型 [32]；跨站不微調準確度大降 [37]；各站在地訓練 [43]；每站一個模型的範例 [45]。本文設定，非規範要求 ⟦P4⟧"],
        ["優先順序", "實體層 ＞ 推論 ＞ 再訓練", "實體層優先於 AI 作業 [1]；推論高於訓練是本文設定（11-24 查 O-RAN WG2、AI-RAN Alliance、TS 28.105，未見此說法）"],
        ["推論期限", "期限＝推論週期；超時 ≤1% 算守住", "期限對齊輸入週期的做法：AOCL、Ekya [22][15]；\"99% of the time\" [45]"],
        ["訓練可否暫停", "可以；在步與步之間等待", "\"pauses or preempts the AI workload\" [1] ⟦P17⟧"],
        ["訓練的目的", "精度的優化；演算法本身不看精度", "「再訓練能改善精度」引文獻，不自行量測 [37][5] ⟦P1⟧"],
    ]
    table(s, L, TOP, 9.0, [1.15, 3.2, 4.65], rows, size=8.8, row_h=0.42)
    source_line(s, "限制（要寫明）：「多個基地台同時再訓練」沒有直接依據，所以週期當掃描變數、同時到達只當壓力情境。⟦P2、P4⟧", y=4.5)

    # ------------------------------------------------------------ 20 實驗 第二層 資料集
    s = d.slide("實驗設計・第二層②　資料集與負載：來源、擴增、先例",
                "來源：P2、P8、P13、P22；03（11-24 完整兩層實驗設定）；01_v2 §3.4。")
    rows = [
        ["負載", "來源與做法", "擴增的原因", "是否有人這樣做"],
        ["實體層", "與第一層相同：Domino 5G 紀錄，調整段建表、評估段比較 [34]", "同第一層", "同第一層"],
        ["推論量", "每站 5／10／20 個使用者，加階梯式切換；之後再看由 Domino 的使用者識別碼算人數 ⟦P13⟧",
         "讓推論負載隨時間變，檢驗准入是否跟得上", "[32] 每站 10 人（§6.3.1 的模擬假設）；以實網紀錄驅動推論量，尚未找到先例"],
        ["訓練到達", "定期到達為主，週期是掃描變數；各站起始時間差用隨機種子，多種子重複 ⟦P2⟧",
         "沒有實測的再訓練頻率", "[42] 定期重訓是常見做法（引句見下；該文重訓、不做微調）；不用隨機到達"],
        ["壓力情境", "全部作業同時到達；只報完成時間", "看最壞情況", "有先例：Gavel、Synergy、Lucid 的 static trace（它們報總完成時間） [59][60][52]"],
    ]
    table(s, L, TOP, 9.0, [0.9, 3.5, 2.2, 2.4], rows, size=8.6, row_h=0.44)
    quote(s, L, TOP + 2.42, 9.0, 0.56,
          "In operational networks, a common approach to counteract potential concept drift is to retrain models regularly.",
          "LEAF, §3.4 [42]", size=8.8)
    textbox(s, L, TOP + 3.05, 7.7, 0.45, [
        {"t": "一次只讓一到兩種負載變動；三種都變的放最後當綜合測試。 ⟦P22⟧ "
              "Domino 單站的每秒排程人數：中位 6、九成 11、最多 21。", "size": 9.5, "after": 0}])

    # ------------------------------------------------------------ 21 實驗 第二層 模型與參數
    s = d.slide("實驗設計・第二層③　三個模型與作業參數",
                "來源：P9、P16、P26、P27；03（11-23 20:32 正式長度的作業規格）；07 §10.1、§10.3。")
    rows = [
        ["模型", "參數量", "推論", "再訓練單次長度", "來源"],
        ["波束預測", "1,059 萬", "週期與期限 80 ms；每批＝每站使用者數", "1,000 步",
         "週期清單與模型大小範圍 [32]；\"10^3 fine-tuning steps\" [39]（模擬資料上掃描的一點）"],
        ["QoE 預測", "45.5 萬", "1 秒（近即時迴圈 10 ms–1 s 的上限，假設）；每批＝每站使用者數", "360 步（訓練集 10% × 60 回合，自訂）",
         "迴圈範圍 [33] §5.3.2；資料比例的例子 [32][37][38]"],
        ["流量預測 LSTM", "5 萬", "不做推論負載", "20,250 步（300 回合 × 12 小時資料）",
         "[46] 同量級的 LSTM（49,987 參數；該文只做推論）；300 回合起 [3]；資料粒度 10 秒為本文設定"],
    ]
    table(s, L, TOP, 9.0, [1.2, 0.8, 2.6, 1.9, 2.5], rows, size=8.6, row_h=0.5)
    textbox(s, L, TOP + 2.25, 9.0, 1.25, [
        {"t": "再訓練週期 ⟦P27⟧", "size": 10.5, "bold": True, "color": NAVY, "after": 1},
        {"t": "直接掃秒數，約 5–20 分鐘。實驗室先例約為每分鐘等級（由 Gudepu、SAJD 的實驗時長推算 [40][41]；另 AdaInf 50 秒、Ekya 200 秒 [16][15]），"
              "實際網路是每天以上（LEAF [42]）。本文取其間並當變因；沒有邊緣端的實測頻率，要寫明。", "size": 9.5},
        {"t": "微調資料量：5–12.5%（[37] 為目標站資料集的 5%；[38] 為從零訓練所需樣本的 6.25%／12.5%；分母不同） [32][37][38]。期限＝同一模型下一次觸發，只當評估指標，不稱超時。 ⟦P3、P16⟧",
         "size": 9.5, "after": 0},
    ])

    # ------------------------------------------------------------ 22 實驗 第二層 比較、指標、防過度擬合
    s = d.slide("實驗設計・第二層④　比較方法、指標、防過度擬合",
                "來源：P3、P7、P14、P21、P22、P31。指標的先例取自既有筆記，正式引用前須回原文核對。")
    card(s, L, TOP, 4.42, 3.0)
    textbox(s, L + 0.1, TOP + 0.05, 4.22, 2.9, [
        {"t": "預計比較", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "Corun（原文判準、期限判準兩版）[18]", "bullet": "•"},
        {"t": "GPUColo [21]、AOCL [22]、Mudi [23]", "bullet": "•"},
        {"t": "簡單規則：固定上限、先到先做、短者先", "bullet": "•"},
        {"t": "兩個方向各跑一次；第一層換成固定值或動態再各跑。", "bullet": "•"},
        {"t": "指標 ⟦P3⟧", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "主要：訓練完成時間，看平均與最慢（先例 Mudi、Zeng）[23][27]；合計吞吐量（先例 AOCL、GPUColo、Weaver）。", "bullet": "•"},
        {"t": "次要：相對單獨跑的變慢倍數（先例 Corun）；沒在下一次觸發前完成的比例（本文設定）。", "bullet": "•"},
        {"t": "限制條件：推論超時 ≤1%；實體層可靠度等級。", "bullet": "•"},
    ], size=9.6)
    card(s, 5.08, TOP, 4.42, 3.0, fill=WARM_FILL)
    textbox(s, 5.18, TOP + 0.05, 4.22, 2.9, [
        {"t": "防過度擬合的四條規則 ⟦P21⟧", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "不用評估流量的未來資訊；預知版只當參考線。", "bullet": "1."},
        {"t": "查表、預測器、參數，都在不同於評估流量的流量上建立。", "bullet": "2."},
        {"t": "本方法與對照方法用相同的調整程序與次數。", "bullet": "3."},
        {"t": "調整期間不看評估流量的結果。", "bullet": "4."},
        {"t": "呈現方式 ⟦P14⟧", "size": 11.5, "bold": True, "color": NAVY},
        {"t": "照實呈現取捨，不回頭調方法。", "bullet": "•"},
        {"t": "論文不寫「本方法全面較好」。", "bullet": "•"},
    ], size=9.8)

    # ------------------------------------------------------------ 23 決策證明
    s = d.slide("決策證明①　審稿人會問的設計選擇（已有依據）",
                "來源：07 §8、§10；01_v2 §3；03（兩卡一致性、MPS 文件、定位與說法）；記憶：MPS 一次只服務一個使用者。")
    rows = [
        ["設計選擇", "為什麼這樣定", "依據"],
        ["只用 LDPC 解碼代表實體層", "與既有研究同一層級；A40 上可實測", "Weaver、YinYangRAN 同樣只放 LDPC [8][9]"],
        ["原系統不直接比 Weaver、Beaver", "它們同卡的是與基地台無關的大模型；只取規則或簡化版", "兩篇筆記：一個訓練或一個 LLM 推論 [9][10]"],
        ["查表准入，而不是線上最佳化", "簡單、可檢查；兩個領域都有前例", "Corun 離線量表 [18]；Weaver 離線查表 [9]"],
        ["訓練用「步間暫停」而不是存檔重啟", "GPU 運算不可中途搶占；不改訓練內容", "\"GPU operations are non-preemptive\" — DeepRT §3.1 [48]"],
        ["Ekya 不列入直接比較", "它依精度收益決定訓練對象；本文演算法不看精度", "Ekya 筆記 [15] ⟦P1⟧"],
        ["每卡承載的基地台數", "照廠商的容量文件，不自訂比例", "獨立 A100：4 個尖峰型或 8 個平均型 [29]"],
        ["同跑前檢查各行程同時上卡", "MPS 一次只服務一個使用者；否則量到的是假的零干擾",
         "\"Only one user on a system may have an active MPS server.\" — §1.1.2.2.1.1 [28]"],
    ]
    table(s, L, TOP, 9.0, [2.4, 3.3, 3.3], rows, size=8.6, row_h=0.4)

    # ------------------------------------------------------------ 24 尚待補證
    s = d.slide("決策證明②　尚待補證的項目",
                "來源：08 第五、六節；待解決問題各列的「連帶影響」；03 各段的「限制」。")
    lcol = [
        {"t": "缺規範或文獻來源", "size": 11, "bold": True, "color": NAVY},
        {"t": "1 ms 期限與三個可靠度等級：已查 3GPP 與 O-RAN 前傳規範，無對應條文；沿用文獻設定。", "bullet": "1."},
        {"t": "「推論高於訓練」的優先順序：本文設定。", "bullet": "2."},
        {"t": "再訓練週期、多站同時再訓練：無實測；規範只說訓練「可以」在 gNB [61]。", "bullet": "3."},
        {"t": "QoE：1 秒週期與批次是假設；「需要再訓練」的文獻未補；單次長度自訂。", "bullet": "4."},
        {"t": "碼塊 ×22、上限 640、×11／×44：人工設定。", "bullet": "5."},
        {"t": "負載拼接、兩資料集相乘的合成：未找到先例。", "bullet": "6."},
        {"t": "短者先沿用 [58][57]（只涵蓋一次一個作業）；寬裕門檻無來源。", "bullet": "7."},
        {"t": "查表餘量、保持時間 H：無來源，要報敏感度。", "bullet": "8."},
    ]
    rcol = [
        {"t": "待確認或待實作", "size": 11, "bold": True, "color": NAVY},
        {"t": "AOCL 是否讓它調訓練批次。〔待確認〕", "bullet": "9."},
        {"t": "「非預知動態保留」和「Weaver 規則」怎麼區分。〔待確認〕", "bullet": "10."},
        {"t": "Mudi、YinYangRAN、Beaver 簡化版：尚未實作。", "bullet": "11."},
        {"t": "非隔離方向「看實體層超時」的准入：尚未實作。", "bullet": "12."},
        {"t": "GPUColo 外層控制未做；AOCL 校準只部分通過。", "bullet": "13."},
        {"t": "AOCL 的 γ、η、T_safe 原文無數值，為本文設定；RTSS 論文集尚未出版。", "bullet": "14."},
        {"t": "Domino 論文稱每實驗 30 分鐘，本文檔案 667.7 秒：差異待查。", "bullet": "15."},
        {"t": "資料只有 Domino 一個實驗、一個基地台、約 11 分鐘；主機只有一台。", "bullet": "16."},
    ]
    card(s, L, TOP, 4.42, 3.05, fill=WARM_FILL)
    textbox(s, L + 0.1, TOP + 0.05, 4.22, 2.95, lcol, size=10)
    card(s, 5.08, TOP, 4.42, 3.05, fill=WARM_FILL)
    textbox(s, 5.18, TOP + 0.05, 4.22, 2.95, rcol, size=10)

    # ------------------------------------------------------------ 25– 引用表
    per = 9
    pages = [REFS[i:i + per] for i in range(0, len(REFS), per)]
    for pi, chunk in enumerate(pages):
        s = d.slide("引用來源表（%d／%d）" % (pi + 1, len(pages)),
                    "年份、名稱、發表處照筆記與 11-24 回原文核對的紀錄（論文搜尋/核對_1124_A／B／C）。")
        rows = [["#", "年份", "論文／文件名稱", "來自哪個期刊／會議", "核對"]]
        for n, yr, name, venue, chk in chunk:
            mark = "〔" + chk + "〕" if ("待核對" in chk) else chk
            rows.append(["[%d]" % n, yr, name, venue, mark])
        table(s, L, TOP - 0.06, 9.0, [0.42, 0.7, 4.3, 2.3, 1.6], rows, size=8, head_size=8.5, row_h=0.26)

    add_sources(d)
    d.prs.save(OUT)
    return d


# ---------------------------------------------------------------- 來源：頁尾灰色小字＋備忘錄（比照舊版格式）
SHORT = {1: "AI-RAN Alliance WG2 白皮書 2025", 2: "O-RAN nGRG RR-2024-10", 3: "Basaran 等, ICC 2025", 4: "O-RAN WG2 AIML-v01.03, 2021",
    5: "Wiesmayr 等, arXiv 2026", 6: "Ericsson Blog 2022", 7: "Ericsson 報告 2026", 8: "YinYangRAN, INFOCOM 2024", 9: "Weaver, arXiv 2026",
    10: "Beaver, arXiv 2026", 11: "Eunoia, arXiv 2026", 12: "C2AIR, arXiv 2026", 13: "CAORA, OJ-COMS 2025", 14: "Control-Compute Governance, arXiv 2026",
    15: "Ekya, NSDI 2022", 16: "AdaInf, SIGCOMM 2023", 17: "RECL, NSDI 2023", 18: "Corun, Sensors 2024", 19: "Octopus, Comput. Netw. 2026",
    20: "Dora, IEEE TMC 2026", 21: "GPUColo, ICDCS 2024", 22: "AOCL, RTSS 2026", 23: "Mudi, EuroSys 2025", 24: "Orion, EuroSys 2024",
    25: "Tally, ASPLOS 2025", 26: "Concordia, SIGCOMM 2021", 27: "Zeng 等, INFOCOM 2025", 28: "NVIDIA MPS 文件 R620", 29: "NVIDIA Aerial 24-1 文件",
    30: "O-RAN WG6 CADS v08.01", 31: "O-RAN WG6 CLOUD-REF v02.00", 32: "3GPP TR 38.843", 33: "ETSI TS 103 982（O-RAN 架構）", 34: "Domino, IMC 2025",
    35: "Fernández Pérez 等, WiNTECH 2023", 36: "3GPP TS 38.212／38.214", 37: "Tosi 等, ICC 2025", 38: "Lin, arXiv 2023", 39: "Wiesmayr 等, ICMLCN 2025",
    40: "Gudepu 等, arXiv 2024", 41: "SAJD, MILCOM 2025", 42: "LEAF, CoNEXT 2023", 43: "Polese 等, arXiv 2026", 44: "Perifanis 等, Comput. Netw. 2023",
    45: "O-RAN SC QP xApp", 46: "ScalO-RAN, INFOCOM 2024", 47: "Villa 等, arXiv 2025", 48: "DeepRT, SEC 2021", 49: "AI-RAN Alliance 架構 v1.2",
    50: "Helios, SC 2021", 51: "Resource Central, SOSP 2017", 52: "Lucid, ASPLOS 2023", 53: "Mahimahi, ATC 2015", 54: "Nexus, SOSP 2019",
    55: "TraceUpscaler, EuroSys 2024", 56: "Clockwork, OSDI 2020", 57: "Tiresias, NSDI 2019", 58: "Smith, Nav. Res. Logist. Q. 1956",
    59: "Gavel, OSDI 2020", 60: "Synergy, OSDI 2022", 61: "3GPP TS 28.105", 62: "3GPP TS 38.211"}
# 原文逐字引句（只放 11-24 回原文核對過、或筆記標示逐字的句子），寫進備忘錄
QUOTES = {
    1: "If a high-priority RAN service request arrives during an ongoing AI job (e.g., model training), the orchestrator pauses or preempts the AI workload…（§5.3）",
    2: "This AI model will require online training, testing, and validation of the model and model inference. … a dApp can be used to host this AI model training（§2.5）",
    4: "(Note that subsequent online learning would be expected to occur in the execution environment.)（§5.2）",
    5: "These observations demonstrate that site-specific finetuning remains effective over time but motivate continued finetuning after deployment.（§V-A-2）",
    6: "At model drift RBS triggers AI model re-training and deployment of new model by Centralized Training System in the cloud.",
    8: "the ratio of TBs timely processed before their latency target（§IV）",
    9: "a typical 1-ms deadline",
    10: "replicate the resulting workload across 16 cells.（§6.2）",
    14: "LLM inference is admitted only at a fraction of the pool that keeps the PHY within its time budget, and each admission draws down the AI agent's remaining compute budget.（§III-A, R1）",
    17: "RECL time-shares the GPU among multiple retraining jobs by micro-windows（§3.2）",
    18: "at most, 35.2% and 38.2% for training and inference（正文；表 4 推論最大值為 21.3%）",
    21: "a linear model fits reasonably well（R2 > 79%）",
    26: "scaled up to match that expected from 5G deployments (i.e., > ×10 increase in the aggregate traffic of each cell)（§6）；The DAG deadline is set to 1.5ms（§2.3）",
    28: "CUDA priority levels are not guarantees of execution order – they are only a performance hint to the CUDA driver.（§1.1.11.8）；Only one user on a system may have an active MPS server.（§1.1.2.2.1.1）",
    30: "could even exist within the same server（第 6 章前言）",
    31: "At a given location, the edge O-Cloud can scale from a single server to a clustered configuration with possibly hundreds of servers.（第 2 章）；Minimum 16-core CPU at 2.2 GHz base frequency and 128 GB DDR4（Table 4-1）",
    32: "10 UEs per sector/cell（§6.3.1 Table 6.3.1-1）",
    33: "with control loops in the order of 10 ms - 1 s.（§5.3.2）",
    34: "Each experiment consists of a 30-minute WebRTC call with one client connected to a 5G network and the other to a wired network（§3）",
    36: "The slot Ks where the UE shall transmit the PUSCH is determined by K2（TS 38.214 §6.1.2.1）",
    37: "fine-tuning with only 5% of the target gNB dataset（摘要）",
    38: "the employment of 1,000 (or 2,000) fine-tuning samples translates to 6.25% (or 12.5%) of the 16,000 samples needed for training the AI/ML model from scratch.（§V）",
    39: "Note that NFT = 10^3 fine-tuning steps only take about 30 s on an NVIDIA RTX 3090 GPU.（§V-B）",
    42: "In operational networks, a common approach to counteract potential concept drift is to retrain models regularly.（§3.4）",
    43: "Local training at individual sites complements centralized training, enabling adaptation to site-specific conditions using data collected by dApps during operation.（§III-C）",
    46: "for forecasting we use a LSTM with 49,987 parameters, bidirectional memory cells, and a fully connected output layer（§V-A）",
    48: "GPU operations are non-preemptive, in the sense that operations already launched on GPU cannot be preempted.（§3.1）",
    50: "We train the GBDT model using the jobs from April to August in the traces, and evaluate the model with the jobs in September.（§4.2.3）",
    51: "we train our models with two months of data and test them on the third month of our dataset（§6.1）",
    52: "a 100-job static trace where all jobs are available at the beginning of the experiment（§4.2）",
    53: "(LinkShell repeats the trace file when it reaches the end)（§3.4 註腳 2）",
    54: "which sample and play in a loop to preserve temporal characteristics while allowing arbitrarily long simulations（§7.1）",
    56: "we scale the trace and gradually offer more load in 60-second intervals（§6.6）",
    57: "shortest-job-first (SJF) and shortest-remaining-time-first (SRTF) algorithms are known to minimize the average JCT（§1）",
    58: "The sum of times until each job is completed may be minimized under various conditions.（摘要）",
    59: "one where all jobs are available at the start of the trace and jobs are not subsequently added (“static”)（§7.1）",
    60: "a static trace where all the jobs arrive at the start of the workload（§5.1）",
    61: "For RAN, the ML training function and AI/ML inference function can both be located in the gNB, or the ML training function can be located in the management system and AI/ML inference function is located in the gNB.（§4a.2）",
}
SRC_GREY = RGBColor(0x52, 0x51, 0x4E)
# 不加頁尾來源列的頁碼（這些頁已改成舊版格式：來源只以句尾灰色小編號呈現）。
# 其餘頁改版後把頁碼加進來即可。
NO_FOOTER_PAGES = set(range(1, 14))   # 新的第 1–10 頁＋原需求①②③（現為第 11–13 頁）


def _slide_text(s):
    out = []
    for sh in s.shapes:
        if sh.has_text_frame:
            out.append(sh.text_frame.text)
        if getattr(sh, "has_table", False) and sh.has_table:
            for r in sh.table.rows:
                for c in r.cells:
                    out.append(c.text_frame.text)
    return "\n".join(out)


def add_sources(d):
    """每頁：頁尾一段灰色小字列出本頁引用；備忘錄列完整書目與原文引句（比照舊版簡報）。"""
    import re as _re
    refmap = {r[0]: r for r in REFS}
    assert len(d.prs.slides) == len(d.titles)
    for page, (s, title) in enumerate(zip(d.prs.slides, d.titles), 1):
        if title.startswith("引用來源表"):
            continue
        pq = d.page_quotes.get(page, [])
        nums = sorted({int(x) for x in _re.findall(r"\[(\d+)\]", _slide_text(s)) if int(x) in refmap})
        old = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        lines = []
        for n in nums:
            _, yr, name, venue, chk = refmap[n]
            lines.append("[%d] %s｜%s｜%s" % (n, yr, name, venue))
            if n in QUOTES:
                core = _re.sub(r"（[^（）]*）$", "", QUOTES[n]).strip()
                # 本頁原句已完整含這一句就不重複列；有出入（較長或另一句）則照列，不遺失
                if not any(qn_ == n and core in en for qn_, en, _ in pq):
                    lines.append("    原文：" + QUOTES[n])
        note = ""
        if pq:
            # 比照舊版備忘錄：[編號] 英文原句（節號與出處）；…
            note += "；".join("[%d] %s（%s）" % (qn_, en, loc) for qn_, en, loc in pq) + "\n\n"
        if lines:
            note += "【本頁引用來源】\n" + "\n".join(lines) + "\n\n"
        if old:
            note += "【內部依據（筆記與決策編號）】\n" + old.replace("來源：", "", 1)
        if note:
            s.notes_slide.notes_text_frame.text = note
        if nums and page not in NO_FOOTER_PAGES:
            txt = "來源：" + "；".join("[%d] %s" % (n, SHORT.get(n, refmap[n][2][:24])) for n in nums) + "。"
            textbox(s, L, 4.86, 7.75, 0.40, [{"t": txt, "size": 6.4, "color": SRC_GREY, "after": 0}], size=6.4, line=1.0,
                    anchor=MSO_ANCHOR.BOTTOM)


def render(n_slides):
    """libreoffice → PDF → pdftoppm → png_v1/slide_XX.png。
    本機沒有微軟正黑體，轉檔時暫時把它對應到 Noto Sans CJK TC（只影響這次轉檔）。"""
    os.makedirs(PNG_DIR, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="deck_v1_")
    conf = os.path.join(tmp, "fonts.conf")
    with open(conf, "w", encoding="utf-8") as f:
        f.write("""<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>
<include ignore_missing="yes">/etc/fonts/fonts.conf</include>
<alias binding="same"><family>微軟正黑體</family><prefer><family>Noto Sans CJK TC</family></prefer></alias>
<alias binding="same"><family>Microsoft JhengHei</family><prefer><family>Noto Sans CJK TC</family></prefer></alias>
</fontconfig>""")
    env = dict(os.environ, FONTCONFIG_FILE=conf)
    src = os.path.join(tmp, "deck.pptx")
    shutil.copy(OUT, src)
    subprocess.run(["soffice", "-env:UserInstallation=file://" + os.path.join(tmp, "lo"), "--headless",
                    "--convert-to", "pdf", "--outdir", tmp, src], check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    for f in os.listdir(PNG_DIR):
        if f.startswith("slide_") and f.endswith(".png"):
            os.remove(os.path.join(PNG_DIR, f))
    subprocess.run(["pdftoppm", "-png", "-r", "160", os.path.join(tmp, "deck.pdf"),
                    os.path.join(tmp, "p")], check=True)
    outs = sorted(f for f in os.listdir(tmp) if f.startswith("p-") and f.endswith(".png"))
    for i, f in enumerate(outs, 1):
        shutil.move(os.path.join(tmp, f), os.path.join(PNG_DIR, "slide_%02d.png" % i))
    shutil.rmtree(tmp, ignore_errors=True)
    print("PNG：%d 張（投影片 %d 張）→ %s" % (len(outs), n_slides, PNG_DIR))


if __name__ == "__main__":
    deck = build()
    print("已存：", OUT)
    for i, t in enumerate(deck.titles, 1):
        print("%02d %s" % (i, t.replace("\n", "｜")))
    if "--render" in sys.argv:
        render(len(deck.titles))
