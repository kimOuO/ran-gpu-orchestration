import copy, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from lxml import etree

SRC, OUT = sys.argv[1], sys.argv[2]
CJK = '微軟正黑體'
ARI = 'Arial'
PRI = '335B74'   # primary
ACC = 'C0392B'   # accent
TXT = '0B0B0B'
G1 = '595959'; G2 = '7F7F7F'; G3 = 'BFBFBF'; G4 = 'F2F2F2'
TINT = 'E8EEF2'; TINT2 = 'C9D6E0'
HDR = 'F2F4F6'

prs = Presentation(SRC)
slides = list(prs.slides)
LAYOUT = slides[9].slide_layout


def I(v):
    return Inches(v)


def runfmt(r, size, bold=False, color=TXT, font=CJK, italic=False):
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = RGBColor.from_string(color)
    rPr = r._r.get_or_add_rPr()
    for tag in ('a:latin', 'a:ea', 'a:cs'):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set('typeface', font)


def fill_tf(tf, paras, size=10, color=TXT, font=CJK, bold=False, align=PP_ALIGN.LEFT, spc=110, after=0):
    """paras: list; each item is str or list of runs; run = str or (text, {opts})"""
    first = True
    for para in paras:
        popts = {}
        if isinstance(para, tuple) and len(para) == 2 and isinstance(para[1], dict) and isinstance(para[0], (list, str)):
            para, popts = para
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = popts.get('align', align)
        p.line_spacing = popts.get('spc', spc) / 100.0
        p.space_after = Pt(popts.get('after', after))
        if popts.get('before'):
            p.space_before = Pt(popts['before'])
        runs = [para] if isinstance(para, str) else para
        for rr in runs:
            if isinstance(rr, str):
                t, o = rr, {}
            else:
                t, o = rr
            r = p.add_run()
            r.text = t
            runfmt(r, o.get('size', popts.get('size', size)), o.get('bold', popts.get('bold', bold)),
                   o.get('color', popts.get('color', color)), o.get('font', popts.get('font', font)),
                   o.get('italic', False))


def no_effect(shape):
    spPr = shape._element.spPr
    if spPr.find(qn('a:effectLst')) is None:
        etree.SubElement(spPr, qn('a:effectLst'))


def tb(sl, x, y, w, h, paras, name=None, anchor=MSO_ANCHOR.TOP, ins=0.0, **kw):
    s = sl.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    for side in ('left', 'right', 'top', 'bottom'):
        setattr(tf, 'margin_' + side, I(ins))
    fill_tf(tf, paras, **kw)
    if name:
        s.name = name
    return s


def box(sl, x, y, w, h, paras=None, fill='FFFFFF', line=PRI, lw=0.75, dash=None, shape=MSO_SHAPE.RECTANGLE,
        anchor=MSO_ANCHOR.MIDDLE, ins=0.04, name=None, **kw):
    s = sl.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = RGBColor.from_string(line)
        s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = dash
    no_effect(s)
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    for side in ('left', 'right', 'top', 'bottom'):
        setattr(tf, 'margin_' + side, I(ins))
    if paras:
        fill_tf(tf, paras, **kw)
    if name:
        s.name = name
    return s


def line(sl, x1, y1, x2, y2, color=G1, lw=1.0, dash=None, head=True, name=None):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = dash
    ln = c.line._get_or_add_ln()
    if head:
        te = etree.SubElement(ln, qn('a:tailEnd'))
        te.set('type', 'triangle'); te.set('w', 'med'); te.set('len', 'med')
    no_effect(c)
    if name:
        c.name = name
    return c


def poly(sl, pts, **kw):
    """polyline of straight connectors; arrowhead only on last segment"""
    head = kw.pop('head', True)
    for i in range(len(pts) - 1):
        line(sl, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], head=(head and i == len(pts) - 2), **kw)


def table(sl, x, y, colw, rows, size=9, rowh=0.22, hdr=True, name=None, bold_first_col=False, hl_rows=()):
    nr, nc = len(rows), len(colw)
    gf = sl.shapes.add_table(nr, nc, I(x), I(y), I(sum(colw)), I(rowh * nr))
    t = gf.table
    tblPr = t._tbl.tblPr
    sid = tblPr.find(qn('a:tableStyleId'))
    if sid is None:
        sid = etree.SubElement(tblPr, qn('a:tableStyleId'))
    sid.text = '{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}'
    for i, w in enumerate(colw):
        t.columns[i].width = I(w)
    for ri, row in enumerate(rows):
        t.rows[ri].height = I(rowh)
        for ci in range(nc):
            val = row[ci] if ci < len(row) else ''
            cell = t.cell(ri, ci)
            cell.margin_left = cell.margin_right = Emu(45720)
            cell.margin_top = cell.margin_bottom = Emu(13716)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            ish = hdr and ri == 0
            cell.fill.fore_color.rgb = RGBColor.from_string(HDR if ish else ('EEF3F7' if ri in hl_rows else 'FFFFFF'))
            tf = cell.text_frame
            tf.word_wrap = True
            if isinstance(val, str):
                runs = [(val, {})]
            else:
                runs = val
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            for t_, o in runs:
                r = p.add_run(); r.text = t_
                b = o.get('bold', ish or (bold_first_col and ci == 0) or (ri in hl_rows))
                runfmt(r, o.get('size', size), b, o.get('color', PRI if ish else TXT), o.get('font', CJK))
    if name:
        gf.name = name
    return gf


def cite(t):
    return (t, {'size': 7.2, 'color': '52514E'})


def new_slide(title, subtitle=None, notes=''):
    s = prs.slides.add_slide(LAYOUT)
    tt = s.shapes.title
    tf = tt.text_frame
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    runfmt(r, 26, True, PRI)
    if subtitle:
        tb(s, 0.5, 1.18, 9.0, 0.26, [subtitle], size=12, bold=True, color=PRI, name='Subtitle')
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


DASH = MSO_LINE.DASH
NOTE_HDR = '【內部依據（12-06 v2.1.14，方法章重做；方法定案＝決策 P214）】'
ORG = 'C55A11'

# ==================== v2.1.19 (P220): restructure + p16 labels + terms ====================
import json, os
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION

REP = '/home/mitlab/stress_test/kubeflow/standalone/paper/11實驗重新調整/Report/'
WIP = REP + 'O-RAN邊緣GPU編排_研究介紹簡報_v2.1.19_wip.pptx'
HERE = os.path.dirname(os.path.abspath(__file__))
E = json.load(open(os.path.join(HERE, 'e217tab.json')))
GRN = '548235'; GRNF = 'E2EFDA'
NH = '【內部依據（12-07 v2.1.19，P220：章節重排、第 16 頁標示、用語統一）】'


def set_title(sl, text, size=None):
    p = sl.shapes.title.text_frame.paragraphs[0]
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    if size:
        p.runs[0].font.size = Pt(size)


def shp(sl, name):
    for sh in sl.shapes:
        if sh.name == name:
            return sh
    raise KeyError(name)


def runs_of(sh):
    tfs = [sh.text_frame] if sh.has_text_frame else [c.text_frame for r in sh.table.rows for c in r.cells]
    for tf in tfs:
        for p in tf.paragraphs:
            for r in p.runs:
                yield r


def repl(sl, name, old, new):
    n = 0
    for r in runs_of(shp(sl, name)):
        if old in r.text:
            r.text = r.text.replace(old, new); n += 1
    assert n, (name, old)


def set_cell(cell, text):
    p = cell.text_frame.paragraphs[0]
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)


def add_note(sl, text):
    sl.notes_slide.notes_text_frame.add_paragraph().text = text


def src_line(sl, text):
    tb(sl, 0.5, 4.86, 7.75, 0.40, [text], size=6.4, color='52514E', spc=100)


def bullets(sl, x, y, w, h, items, size=9.5):
    paras = []
    for it in items:
        if isinstance(it, tuple) and it[0] == 'H':
            paras.append([(it[1], {'bold': True, 'color': PRI, 'size': size + 0.5})])
        else:
            paras.append(it if isinstance(it, list) else [('• ' + it, {})])
    return tb(sl, x, y, w, h, paras, size=size, spc=105, after=2)


slides = list(prs.slides)
OLD = {i + 1: s for i, s in enumerate(slides)}   # v2.1.18 numbering

# ---------------- change (3): terms on p11-15 ----------------
s = OLD[11]
repl(s, 'Rectangle 15', 'PHY SM reservation', 'Per-slot SM reservation')
repl(s, 'Rectangle 16', 'Deadline-aware admission', 'Admission control (EDF, share budget)')
repl(s, 'TextBox 25', '4 slices / step', '4 micro-batches/step')
shp(s, 'TextBox 25').width = I(3.25)
s = OLD[12]
repl(s, 'TextBox 41', 'slice yield', 'micro-batch yield')
shp(s, 'TextBox 41').width = I(2.30)
s = OLD[14]
repl(s, 'Rectangle 8', 'slice boundary', 'micro-batch boundary')
repl(s, 'Table 22', '放行', '准入')
s = OLD[15]
for nm in ('TextBox 12', 'TextBox 17', 'TextBox 22'):
    repl(s, nm, '4 slices', '4 micro-batches')
repl(s, 'TextBox 29', '1 slice', '1 micro-batch')
shp(s, 'TextBox 29').width = I(3.60)
repl(s, 'Rectangle 33', 'chain A', 'warm start')
for n in (11, 12, 14, 15):
    add_note(OLD[n], NH + ' 用語統一為第 16 頁的英文：per-slot SM reservation、admission control、EDF、share budget、micro-batch、warm start；中文用「額度」「准入」。本頁替換：PHY SM reservation、Deadline-aware admission、slice(s)、chain A、放行（依頁面而定）。')

# ---------------- change (2): p16 labels ----------------
s = OLD[16]
for sh in s.shapes:
    if sh.has_text_frame and sh.text_frame.text in ('Δ = 50 ms', 'W = 1 s'):
        sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(GRNF)
        sh.line.color.rgb = RGBColor.from_string(GRN)
lg = shp(s, 'TextBox 65')
lg.text_frame.clear()
fill_tf(lg.text_frame, [[('■', {'color': G2}), (' spec/hardware  ', {}), ('■', {'color': PRI}), (' literature  ', {}),
                         ('■', {'color': ORG}), (' tuned  ', {}), ('■', {'color': GRN}), (' default, sensitivity-checked  ', {}),
                         ('□', {'color': G2}), (' self-defined  ·  solid: step order  dashed: control path', {})]],
        size=9, color=G1, font=ARI, spc=100)
t = shp(s, 'Table 66').table
set_cell(t.cell(0, 0), '參數')
set_cell(t.cell(1, 0), '切小片數 m（調參）')
set_cell(t.cell(2, 0), '負載視窗 W（預設值）')
set_cell(t.cell(3, 0), '決策間隔 Δ（預設值）')
ft = shp(s, 'TextBox 67')
ft.text_frame.paragraphs[0].runs[0].text = ('W 取 1 s：視窗越長，對負載變化反應越慢；1 s 已接近 3 s 的結果（39.9% 對 42.3%）。'
                                           '數字為波束重訓達成率（調整段平常窗、重訓量 1、各一輪）；評估段不用於調參。tail 見附錄第 37 頁，各參數來源見附錄第 38 頁。')
for r in ft.text_frame.paragraphs[0].runs[1:]:
    r._r.getparent().remove(r._r)
add_note(s, NH + ' 使用者核准（P220）：只有 m＝4 維持橘色（調參選出）；W＝1 s、Δ＝50 ms 改標「預設值，經敏感度確認」（綠色標籤，圖例已加）。依據：02 檔 Q3（rwin 1000 ms 為預設未調）、Q9（ctl_v3d.py 每 0.05 s，沿用設定、未調）；P210 敏感度掃描後 P214 定案。W 的理由：視窗越長對負載變化反應越慢；1 s 的 39.9% 已接近 3 s 的 42.3%（P210）。上面「橘（調整段選出）」一段中 W、Δ 的分類以本段為準。頁碼：舊設定敏感度改為附錄第 37 頁、參數總表第 38 頁。')

# appendix parameter master table (old p37)
s = OLD[37]
t = [sh for sh in s.shapes if sh.has_table][0].table
for ri in range(t.rows.__len__()):
    c0 = t.cell(ri, 0).text_frame.text
    if c0.startswith('決策間隔'):
        set_cell(t.cell(ri, 2), '預設值，經敏感度確認'); set_cell(t.cell(ri, 3), '02 檔 Q9 預設；P210 敏感度、P214')
    if c0.startswith('負載視窗'):
        set_cell(t.cell(ri, 2), '預設值，經敏感度確認'); set_cell(t.cell(ri, 3), '02 檔 Q3 預設；P210 敏感度、P214')
    for ci in range(5):
        for r in t.cell(ri, ci).text_frame.paragraphs[0].runs:
            if '附錄第 36 頁' in r.text:
                r.text = r.text.replace('附錄第 36 頁', '附錄第 37 頁')
add_note(s, NH + ' Δ、W 的來源類型改為「預設值，經敏感度確認」（使用者 P220）；舊設定敏感度頁改為附錄第 37 頁，本頁為第 38 頁。')

# retitles
set_title(OLD[25], '實驗設定③　三個模型與作業參數')
set_title(OLD[18], '附錄　比較對象重現細節①　留多少給實體層')
set_title(OLD[19], '附錄　比較對象重現細節②　訓練怎麼排')
for n in (18, 19):
    add_note(OLD[n], NH + ' 依使用者核准（P220）由正文移到附錄；正文的比較對象改為第 20 頁一張。')
for n in (20, 21, 22, 23, 24, 26):
    old = ''.join(r.text for r in OLD[n].shapes.title.text_frame.paragraphs[0].runs)
    set_title(OLD[n], '附錄（舊實驗設計頁）　' + old, size=18)
    add_note(OLD[n], NH + ' 兩條實驗線（隔離層分配、任務編排）的舊頁，內容已併入第 17–21 頁的實驗設定；本頁原文不改，留作出處。')
add_note(OLD[25], NH + ' 由「任務編排實驗③」改稱「實驗設定③」，內容不改。留意：表中波束「1,000 步」與 P213 記載的 f＝5% 波束 540 步不一致，待使用者確認（未改）。')

# TOC (p2)
s = OLD[2]
L, Rt = shp(s, 'TextBox 2').text_frame.paragraphs, shp(s, 'TextBox 3').text_frame.paragraphs
L[7].runs[0].text = '全貌架構；設計原則；第一層、第二層、切小片與接續權重；參數'
Rt[0].runs[0].text = '5　實驗設定'
Rt[1].runs[0].text = '平台與環境；流量與負載；模型與作業；比較對象；指標'
Rt[2].runs[0].text = '6　結果'
Rt[3].runs[0].text = '重訓量曲線；實體層與推論的代價；逐層消融；穩定性'
Rt[5].runs[0].text = '每個設計選擇的依據；還缺的來源；其他相關研究；重現細節；舊版方法與實驗頁'
shp(s, 'TextBox 4').text_frame.paragraphs[0].runs[0].text = '結果章的評估段數字只計算與記錄，未用來調任何設定。'
add_note(s, NH + ' 頁碼：方法第 11–16 頁、實驗設定第 17–21 頁、結果第 22–25 頁、決策證明第 26–27 頁、附錄第 28–44 頁（其他相關研究 28、重現細節 29–30、舊方法頁 31–36、舊設定敏感度 37、參數總表 38、舊實驗設計頁 39–44）、引用表第 45–53 頁；共 53 頁。原第 17 頁「比較對象與驗證方式」刪除，數字移到第 24 頁（逐層消融）。')

prs.save(WIP); print('phase 1 saved')

# ==================== phase 2: new slides ====================
def ns(title, sub=None, notes='', size=24):
    sl = new_slide(title, sub, notes)
    sl.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(size)
    return sl

# ---- A: platform ----
A = ns('實驗設定①　平台與環境', notes='\n'.join([
    '【本頁引用來源】[1] AI-RAN Alliance WG2；[3] Basaran 等；[8] YinYangRAN；[9] Weaver；[10] Beaver；[15] Ekya；[22] AOCL；[26] Concordia；[30] O-RAN WG6 CADS；[31] O-RAN WG6 CLOUD-REF；[32] 3GPP TR 38.843；[37] Tosi 等；[43] Polese 等；[45] O-RAN SC QP xApp；[62] 3GPP TS 38.211。',
    NH, '由兩條實驗線的環境頁（舊第 20、23 頁，現附錄第 39、42 頁）合併；各列文字與引用取自原頁。「16 站 × 3 種模型」依 E217 設定（_sum.json infer.cells＝16；02 檔 Q12 重訓量公式 16×49.45）；舊頁寫的「8 站」為早期設定。']))
table(A, 0.5, 1.22, [1.05, 4.05, 3.90], [
    ['項目', '本文設定', '依據'],
    ['主機', '一台伺服器、32 核、125 GB、2 張 A40（各 84 個運算單元）；實體層、推論、再訓練放在同一張 GPU',
     [('邊緣 O-Cloud 可以只有一台伺服器', {}), cite(' [31]'), ('；同伺服器共用的情境', {}), cite(' [1][3]')]],
    ['稱呼', '承載基頻加速與 RAN AI 功能的邊緣 O-Cloud 主機；不稱「在 RIC 上」',
     [('RIC、O-CU、O-DU 可在同一雲平台、同一台伺服器', {}), cite(' [30]')]],
    ['實體層', 'NVIDIA Aerial cuPHY 25.3.2 的 LDPC 解碼；只代表實體層在 GPU 上的佔用',
     [('Weaver、YinYangRAN 在 GPU 上放的也是 LDPC；Beaver 用同一套程式庫', {}), cite(' [8][9][10]')]],
    ['期限', '每個上行時槽的解碼在 1 ms 內完成（作者設定）',
     [('約 1 ms 的設定有先例', {}), cite(' [8][9][26]'), ('；規範未規定此期限', {}), cite(' [62]')]],
    ['共用機制', '無 MIG；實體層用 Green Context 隔離；派送優先權 實體層 ＞ 推論 ＞ 再訓練',
     [('Green Context', {}), cite(' [9][10]'), ('；實體層優先於 AI 作業', {}), cite(' [1]'), ('，推論高於訓練為本文設定', {})]],
    ['模型份數', '16 站 × 3 種模型（波束、QoE、流量預測），每站每模型各一份',
     [('站點專屬模型', {}), cite(' [32][37][43][45]')]],
    ['推論期限', '期限＝推論週期（波束 80 ms、QoE 1 s）；超時 ≤1% 算守住',
     [('期限對齊輸入週期', {}), cite(' [22][15]'), ('；"99% of the time"', {}), cite(' [45]')]],
    ['訓練暫停', '可以；在 micro-batch 邊界讓出（方法章第 15 頁）',
     [('"pauses or preempts the AI workload"', {}), cite(' [1]')]],
], size=9, rowh=0.30, bold_first_col=True)
tb(A, 0.5, 4.45, 9.0, 0.3, ['限制：卡上不是完整基頻；沒有無線鏈路，量不到對網路指標的後果；只有一台主機。'], size=9.5, color=G1)
src_line(A, '來源：[1] AI-RAN Alliance WG2 白皮書 2025；[3] Basaran 等, ICC 2025；[8] YinYangRAN, INFOCOM 2024；[9] Weaver, arXiv 2026；[10] Beaver, arXiv 2026；[15] Ekya, NSDI 2022；[22] AOCL, RTSS 2026；[26] Concordia, SIGCOMM 2021；[30] O-RAN WG6 CADS v08.01；[31] O-RAN WG6 CLOUD-REF v02.00；[32] 3GPP TR 38.843；[37] Tosi 等, ICC 2025；[43] Polese 等, arXiv 2026；[45] O-RAN SC QP xApp；[62] 3GPP TS 38.211。')

# ---- B: traffic & load ----
Bs = ns('實驗設定②　流量與負載', notes='\n'.join([
    '【本頁引用來源】[10] Beaver；[26] Concordia；[32] 3GPP TR 38.843；[34] Domino；[35] 馬德里 LTE 資料集；[42] LEAF；[50] Helios；[51] Resource Central；[52] Lucid；[59] Gavel；[60] Synergy。',
    NH, '由舊第 21、24 頁（現附錄第 40、43 頁）合併並更新為 E217 的實際設定。窗：05_實驗結果.md 選窗表（tune_busy 04-06 19:22、tune_median 04-06 16:22、eval_busyB 04-08 13:22、eval_median2 04-07 14:22；選窗指標＝每秒需 ≥32 SM 的時槽數，busyB 100.06 對調整尖峰 89.3）。重訓量：02 檔 Q12（重訓量＝c×Σest÷T÷B，B＝全開時的訓練產能；重訓量 1 → T＝324.1 s），05 檔 P217「重訓量 1 需求約為剩餘 GPU 的兩倍」。每輪 DUR 3590 s；種子 s2 為主、s3／s4 穩定性；sync＝同時到達。']))
table(Bs, 0.5, 1.22, [1.25, 4.35, 3.40], [
    ['項目', '本文做法', '依據'],
    ['實體層流量', '馬德里流量的每秒形狀 × Domino 5G 的時槽級跳動合成；碼塊數放大、上限 640；標明是合成',
     [('Domino 商用 5G 紀錄', {}), cite(' [34]'), ('；馬德里流量', {}), cite(' [35]'), ('；放大實網流量有先例', {}), cite(' [26][10]')]],
    ['調整段', '04-06 的尖峰與平常各 1 小時：建查表、調參數', [('前段調整、後段評估的先例', {}), cite(' [50][51][52]')]],
    ['評估段', '另兩天各 1 小時：忙碌窗（04-08）與平常窗（04-07）；只做最終比較', '選窗規則先寫下再算：忙碌窗取「每秒需 ≥32 SM 的時槽數」最接近調整尖峰者'],
    ['推論量', '每站使用者數決定每批大小；波束每 80 ms、QoE 每 1 s', [('每站 10 人', {}), cite(' [32]')]],
    ['重訓到達', '每站每模型每 T 秒一次，期限＝下一次到達；各站起始時間差用隨機種子', [('定期重訓是常見做法', {}), cite(' [42]')]],
    ['重訓量', '0.5／0.625／0.75／1（決定 T）。重訓量 1＝需求等於 GPU 全開時的訓練產能，約為實體層與推論用剩部分的兩倍', '本文設定的負載變數，不是實際的重訓週期'],
    ['重複與壓力', '每輪 3,590 秒、每格一輪；另用兩個種子重跑兩格看穩定性；全部同時到達只當壓力情境',
     [('同時到達的先例', {}), cite(' [59][60][52]')]],
], size=9, rowh=0.32, bold_first_col=True)
src_line(Bs, '來源：[10] Beaver, arXiv 2026；[26] Concordia, SIGCOMM 2021；[32] 3GPP TR 38.843；[34] Domino, IMC 2025；[35] Fernández Pérez 等, WiNTECH 2023；[42] LEAF, CoNEXT 2023；[50] Helios, SC 2021；[51] Resource Central, SOSP 2017；[52] Lucid, ASPLOS 2023；[59] Gavel, OSDI 2020；[60] Synergy, OSDI 2022。')

# ---- D: baselines ----
D = ns('實驗設定④　比較對象：兩層各有候選', notes='\n'.join([
    '【本頁引用來源】[8] YinYangRAN；[9] Weaver；[11] Eunoia；[18] Corun；[21] GPUColo；[23] Mudi。',
    NH, '使用者核准的精簡版（P220）：第一層候選 固定 48 SM、Weaver、YinYangRAN、Eunoia；第二層候選 Corun、GPUColo；兩種比較方式 ① 原樣、② 只換一層。各格出處：調整段原樣 Weaver P211／P215、YinYangRAN P206／P218(2)、GPUColo P215、Corun P211；調整段只換一層 P216（固定 48、Eunoia）、P218(3)（GPUColo、Corun）；評估段 E217（wvo、yyro、wv60、gcg、yyr、cor；yyr、cor 只跑重訓量 1）。原樣的 GPUColo、Corun 第一層為 holdz:20（_sum.json l1 欄位）。評估段 Weaver 第一層用的 decr 參數兩窗不同（忙碌窗 d200、平常窗 d20，_sum.json l1 欄位），待確認選參依據。',
    '公平原則：同一台主機、同一份流量與作業檔、同一套派送優先權；只有本文用切小片 m＝4，對照都是 m＝1；對照依原文描述重新實作。重現細節見附錄第 29–30 頁。']))
table(D, 0.5, 1.22, [1.45, 0.75, 3.20, 1.80, 1.80], [
    ['候選', '層', '原文怎麼分（一句）', '① 原樣', '② 只換一層'],
    ['固定 48 SM', '第一層', '整輪固定留同一個量', '—', '調整段'],
    [[('Weaver', {}), cite(' [9]')], '第一層', '積壓超過門檻才多留，一段時間用不到才少留', '調整段、評估段', '評估段'],
    [[('YinYangRAN', {}), cite(' [8]')], '第一層', '每秒用估計器選滿足可靠度目標的最小份額', '調整段、評估段（重訓量 1）', '評估段'],
    [[('Eunoia', {}), cite(' [11]')], '第一層', '每個時槽預測下一個時槽要用的運算單元', '—', '調整段'],
    [[('Corun', {}), cite(' [18]')], '第二層', '離線量表決定能同時跑幾個', '調整段、評估段（重訓量 1）', '調整段'],
    [[('GPUColo', {}), cite(' [21]')], '第二層', '依推論延遲調訓練的休息時間', '調整段、評估段', '調整段'],
], size=9, rowh=0.27, bold_first_col=True)
bullets(D, 0.5, 3.25, 9.0, 1.5, [
    [('① 原樣：', {'bold': True, 'color': PRI}), ('兩層都照原論文；Corun、GPUColo 原文不處理實體層，第一層用舊第一層（holdz:20）。', {})],
    [('② 只換一層：', {'bold': True, 'color': PRI}), ('另一層用本文，差別才能歸到被換的那一層。', {})],
    [('公平：', {'bold': True, 'color': PRI}), ('同一台主機、同一份流量與作業檔、同一套派送優先權；只有本文切 4 片，對照一步不切；對照依原文描述重新實作。', {})],
    [('不列入：', {'bold': True, 'color': PRI}), ('本平台隔離實體層後，Mudi 依賴的 MPS 百分比無法使用，因此不列入比較', {}), cite(' [23]'), ('。', {})],
], size=9.5)
src_line(D, '來源：[8] YinYangRAN, INFOCOM 2024；[9] Weaver, arXiv 2026；[11] Eunoia, arXiv 2026；[18] Corun, Sensors 2024；[21] GPUColo, ICDCS 2024；[23] Mudi, EuroSys 2025。重現細節見附錄第 29–30 頁。')

# ---- E: metrics ----
Em = ns('實驗設定⑤　指標與防止看答案', notes='\n'.join([
    '【本頁引用來源】[10] Beaver；[54] Nexus。',
    NH, '達成率定義照 P204（看結果前寫下）：每個（站, 模型）每個週期應有一次重訓，在期限前做完＝達成；被跳過、取代、沒開始都算未達成；分母＝期限落在量測窗（≤DUR）的全部觸發；報總達成率與最差站。合格線：實體層 >1 ms ≤0.1% 依 Beaver p99.9（論文搜尋/查證_1128_選擇規則門檻的依據.md ✓）；推論 ≤1% 依 Nexus（同檔 ✓）。防過度擬合四條取自舊第 26 頁（P21），呈現方式取自同頁（P14）。']))
bullets(Em, 0.5, 1.25, 4.4, 3.5, [
    ('H', '主要指標'),
    '波束重訓達成率：每站每週期應有一次重訓，在下一次觸發前做完才算達成；跳過、被取代、沒開始都算未達成。',
    '分母＝期限落在量測窗內的全部觸發；同時報最差站。',
    'QoE、流量預測的達成率當輔助。',
    ('H', '合格線（限制條件）'),
    [('• 實體層：解碼超過 1 ms 的時槽 ≤0.1%', {}), cite(' [10]')],
    [('• 推論：超時 ≤1%', {}), cite(' [54]')],
])
bullets(Em, 5.1, 1.25, 4.4, 3.5, [
    ('H', '防止看答案'),
    '查表與參數只在調整段決定；評估段只計算與記錄。',
    '本方法與對照方法用相同的調整程序。',
    '不用評估流量的未來資訊。',
    ('H', '呈現方式'),
    '照實呈現取捨，不寫「本方法全面較好」。',
    '每格各一輪；另用兩個種子重跑兩格看穩定性。',
])
src_line(Em, '來源：[10] Beaver, arXiv 2026；[54] Nexus, SOSP 2019。')

# ---------------- results ----------------
RHO = ['05', '0625', '075', '1']
RL = ['0.5', '0.625', '0.75', '1']
def g(win, code, r, seed='s2', key='att'):
    k = f'E217_{win}_r{r}_{code}_{seed}'
    return E[k][key] if k in E else None

SER = [('ours', '本文', PRI, None, 2.25), ('wvo', 'Weaver L1＋本文 L2', G1, None, 1.25),
       ('wv60', 'Weaver 原樣', G1, MSO_LINE.DASH, 1.25), ('gcg', 'GPUColo 原樣', 'A6A6A6', None, 1.25),
       ('yyro', 'YinYangRAN L1＋本文 L2', 'A6A6A6', MSO_LINE.DASH, 1.25)]
MK = [XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.SQUARE, XL_MARKER_STYLE.SQUARE, XL_MARKER_STYLE.TRIANGLE, XL_MARKER_STYLE.TRIANGLE]


def style_axis(ax, size=9):
    ax.tick_labels.font.size = Pt(size); ax.tick_labels.font.name = ARI
    ax.format.line.color.rgb = RGBColor.from_string(G3)


def line_chart(sl, x, y, w, h, win, title):
    cd = CategoryChartData(); cd.categories = RL
    for code, name, *_ in SER:
        cd.add_series(name, [g(win, code, r) for r in RHO])
    ch = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, I(x), I(y), I(w), I(h), cd).chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    rr = ch.chart_title.text_frame.paragraphs[0].runs[0]; runfmt(rr, 10, True, PRI)
    ch.has_legend = False
    ch.font.size = Pt(9)
    va = ch.value_axis; va.minimum_scale = 0; va.maximum_scale = 100; va.major_unit = 25
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor.from_string('E5E5E5')
    va.has_title = True; va.axis_title.text_frame.text = '達成率 (%)'
    runfmt(va.axis_title.text_frame.paragraphs[0].runs[0], 9, False, G1)
    style_axis(va)
    ca = ch.category_axis; style_axis(ca)
    ca.has_title = True; ca.axis_title.text_frame.text = '重訓量'
    runfmt(ca.axis_title.text_frame.paragraphs[0].runs[0], 9, False, G1)
    for s_, (code, name, col, dash, lw), mk in zip(ch.plots[0].series, SER, MK):
        s_.smooth = False
        s_.format.line.color.rgb = RGBColor.from_string(col); s_.format.line.width = Pt(lw)
        if dash:
            s_.format.line.dash_style = dash
        s_.marker.style = mk; s_.marker.size = 6 if code == 'ours' else 5
        s_.marker.format.fill.solid(); s_.marker.format.fill.fore_color.rgb = RGBColor.from_string(col)
        s_.marker.format.line.color.rgb = RGBColor.from_string(col)
    return ch


R1 = ns('結果①　評估段：波束重訓達成率隨重訓量變化', '在實體層合格的方法中，本文在兩個窗、四個重訓量都最高')
line_chart(R1, 0.5, 1.50, 4.45, 2.55, 'bB', '評估段・忙碌窗')
line_chart(R1, 5.05, 1.50, 4.45, 2.55, 'm2', '評估段・平常窗')
leg = []
for code, name, col, dash, lw in SER:
    leg += [('━ ' if not dash else '┅ ', {'color': col, 'bold': True}), (name + '　　', {})]
tb(R1, 0.5, 4.07, 9.0, 0.2, [leg], size=9, color=G1, font=ARI, spc=100)
tb(R1, 0.5, 4.30, 7.8, 0.45, [
    '評估段，每點各一輪。Weaver 兩版在部分點達成率接近或高於本文，但實體層 >1 ms 為 0.83–5.24%，不合格（見下一頁）。',
    '重訓量 1 時需求約為剩餘 GPU 的兩倍，各方法絕對值都低；最差站為 0%，本文不主張公平性。'], size=9, color=G1, spc=100)
rows_note = []
for code, name, *_ in SER:
    rows_note.append(name + '：忙碌窗 ' + '／'.join(f"{g('bB', code, r):.1f}" for r in RHO) + '；平常窗 ' + '／'.join(f"{g('m2', code, r):.1f}" for r in RHO))
R1.notes_slide.notes_text_frame.text = '\n'.join([NH,
    '數字由 results/slotgc_1121/v2/out/E217_{bB,m2}_r{05,0625,075,1}_{code}_s2_fresh.json 的 fresh.beam.attain 直接讀出（e217tab.py → e217tab.json），與 05_實驗結果.md P217 表一致，也與協調者給的參考值（忙碌窗 本文 92.0/56.2/43.1/28.1、wvo 86.7/47.9/21.6/15.0、wv60 86.7/5.2/1.7/0.6）一致。',
    '重訓量 0.5／0.625／0.75／1 的達成率（%）：'] + rows_note + [
    '「實體層合格」＝實體層 >1 ms ≤0.1%：本文 0.026–0.085%、GPUColo 原樣 0.040–0.050%、YinYangRAN L1 平常窗 0.057–0.070%（忙碌窗 0.114–0.120% 不合格）；Weaver 兩版 0.83–5.24% 不合格。每一格本文都不低於其餘合格方法。',
    '寫法依協調者指示：「在實體層合格的方法中最高」；不主張公平性（重訓量 1 最差站 0%）；重訓量 1 需求約為剩餘 GPU 的兩倍（05 檔 P217 要點）。'])

# ---- R2: cost table ----
def rng(win, code, key):
    v = [g(win, code, r, key=key) for r in RHO]
    v = [x for x in v if x is not None]
    return min(v), max(v)

def fmt(a, b, d):
    return f'{a:.{d}f}' if abs(a - b) < 10 ** -d / 2 else f'{a:.{d}f}–{b:.{d}f}'

METH = [('ours', '本文'), ('wvo', 'Weaver L1＋本文 L2'), ('wv60', 'Weaver 原樣'), ('gcg', 'GPUColo 原樣'),
        ('yyro', 'YinYangRAN L1＋本文 L2'), ('yyr', 'YinYangRAN 原樣（重訓量 1）'), ('cor', 'Corun 原樣（重訓量 1）')]
rows = [['方法', '實體層 >1 ms\n忙碌窗', '實體層 >1 ms\n平常窗', '推論超時\n忙碌窗', '推論超時\n平常窗', '判定']]
judg = {}
for code, name in METH:
    pb, pm, ib, im = rng('bB', code, 'phy'), rng('m2', code, 'phy'), rng('bB', code, 'inf'), rng('m2', code, 'inf')
    phy_ok = max(pb[1], pm[1]) <= 0.1; inf_ok = max(ib[1], im[1]) <= 1.0
    def cell(rg, d, lim):
        return [(fmt(rg[0], rg[1], d) + '%', {'color': ACC if rg[1] > lim else TXT})]
    j = '兩條都合格' if phy_ok and inf_ok else ('實體層不合格' if inf_ok else ('推論不合格' if phy_ok else '兩條都不合格'))
    if code == 'yyro':
        j = '推論不合格；忙碌窗實體層也超過'
    judg[code] = (pb, pm, ib, im, j)
    rows.append([name, cell(pb, 3, 0.1), cell(pm, 3, 0.1), cell(ib, 2, 1.0), cell(im, 2, 1.0),
                 [(j, {'bold': code == 'ours', 'color': PRI if code == 'ours' else TXT})]])
R2 = ns('結果②　評估段：實體層與推論的代價', '本文是唯一兩條合格線（實體層 ≤0.1%、推論 ≤1%）都守住的方法')
table(R2, 0.5, 1.50, [2.35, 1.25, 1.25, 1.15, 1.15, 1.85], rows, size=9, rowh=0.28, bold_first_col=True, hl_rows=(1,))
bullets(R2, 0.5, 4.02, 7.8, 0.73, [
    '評估段、主種子；範圍為四個重訓量（原樣的 YinYangRAN、Corun 只跑重訓量 1）。紅字＝超過合格線。',
    'Weaver 的達成率靠放寬實體層換來；GPUColo、Corun、YinYangRAN 守住實體層，但推論超時 4–34%。',
    '本文評估段推論超時在忙碌窗為 0.7–0.8%，高於調整段的 0.04%：忙碌窗較忙。',
], size=9)
R2.notes_slide.notes_text_frame.text = '\n'.join([NH,
    '數字：E217_*_s2_sum.json 的 phy_gt1ms×100（實體層 >1 ms 的時槽比例）與 infer.miss_ratio×100（推論超時），e217tab.py 計算；範圍取四個重訓量的最小–最大。',
    ] + [f'{name}：實體層 忙碌窗 {fmt(*judg[c][0],3)}%、平常窗 {fmt(*judg[c][1],3)}%；推論 忙碌窗 {fmt(*judg[c][2],2)}%、平常窗 {fmt(*judg[c][3],2)}%' for c, name in METH] + [
    '「推論超時 4–34%」：GPUColo／Corun／YinYangRAN 各輪最小 4.09%（GPUColo 平常窗）、最大 33.60%（YinYangRAN 原樣忙碌窗）。忙碌窗較忙的說法出自 05 檔 P217 要點。'])

# ---- R3: per-layer ablation (tune segment) ----
R3 = ns('結果③　逐層消融（調整段，重訓量 1）', '換掉任一層，不是達成率下降，就是實體層超過 0.1%')
ab = [('本文', '兩層都用本文', '39.9%', '0.053%', 39.9, False),
      ('換第一層', '固定 48 SM', '2.5%', '0.098%', 2.5, False),
      ('', '舊第一層 holdz:20', '33.1%', '0.096%', 33.1, False),
      ('', 'Eunoia', '39.9%', '0.331%', 39.9, True),
      ('換第二層', 'GPUColo', '6.1%', '0.257%', 6.1, True),
      ('', 'Corun', '5.5%', '0.273%', 5.5, True),
      ('原樣', 'Weaver', '2.5%', '3.1–5.7%', 2.5, True),
      ('', 'GPUColo', '4.3%', '0.034%', 4.3, False),
      ('', 'Corun', '4.3%', '0.033%', 4.3, False),
      ('', 'YinYangRAN', '0%／1.2%', '0.121%／0.406%', 1.2, True)]
rows = [['比較', '組合', '達成率', '實體層 >1 ms']]
for a, b_, c, d, v, bad in ab:
    rows.append([a, b_, c, [(d, {'color': ACC if bad else TXT})]])
table(R3, 0.5, 1.50, [0.95, 1.75, 0.95, 1.30], rows, size=9, rowh=0.22, bold_first_col=True, hl_rows=(1,))
tb(R3, 0.5, 4.02, 4.95, 0.7, ['調整段平常窗、重訓量 1、各一輪；分母 163。紅字＝實體層超過 0.1%。本文 m＝4，其他列 m＝1，所以差別不只在被換的那一層。YinYangRAN 兩版為 ε 0.05／0.1；Weaver 為 decr 60／30。'],
   size=8.5, color=G1, spc=100)
cd = CategoryChartData()
cats = [('本文' if a == '本文' else ('' if not a else a) and b_) for a, b_, *_ in ab]
cats = ['本文', '固定 48 SM', '舊第一層', 'Eunoia', 'GPUColo（換 L2）', 'Corun（換 L2）', 'Weaver 原樣', 'GPUColo 原樣', 'Corun 原樣', 'YinYangRAN 原樣']
cd.categories = cats
cd.add_series('達成率', [x[4] for x in ab])
ch = R3.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, I(5.65), I(1.42), I(3.85), I(3.25), cd).chart
ch.has_legend = False; ch.font.size = Pt(9)
ch.has_title = True; ch.chart_title.text_frame.text = '波束重訓達成率 (%)，調整段'
runfmt(ch.chart_title.text_frame.paragraphs[0].runs[0], 10, True, PRI)
ca = ch.category_axis; ca.reverse_order = True; style_axis(ca, 8.5)
va = ch.value_axis; va.minimum_scale = 0; va.maximum_scale = 50; va.major_unit = 10; style_axis(va, 8.5)
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor.from_string('E5E5E5')
va.tick_label_position = XL_TICK_LABEL_POSITION.HIGH if False else va.tick_label_position
pl = ch.plots[0]; pl.gap_width = 60
pl.has_data_labels = True; dl = pl.data_labels
dl.number_format = '0.0'; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(8.5)
ser = pl.series[0]
for i, x in enumerate(ab):
    pt = ser.points[i]; pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = RGBColor.from_string(PRI if i == 0 else ('E6B8B7' if x[5] else G3))
R3.notes_slide.notes_text_frame.text = '\n'.join([NH,
    '由原第 17 頁（比較對象與驗證方式）移來的數字，全部是調整段 tune_median、重訓量 1、chain A、DUR 3590、各一輪，分母 163：',
    '換第一層（P216，第二層 ours3e、m＝1）：固定 48 SM 2.5%／0.098%；holdz:20 33.1%／0.096%；Eunoia b500 39.9%／0.331%。換第二層（P218 (3)，第一層 st1、m＝1）：GPUColo gcG Lref 75 6.1%／0.257%；Corun cbatch 288 5.5%／0.273%。本文 P200_st1_m4_tabm4 39.9%／0.053%（m＝4）。',
    '原樣：Weaver decr 60 2.5%／3.065%（P211）、decr 30 2.5%／5.674%（P215）；GPUColo Lref 80 4.3%／0.034%（P215）；Corun 4.3%／0.033%（P211）；YinYangRAN ε0.05 0.0%／0.121%（P206）、ε0.1 1.2%／0.406%（P218 (2)）。圖中 YinYangRAN 畫 ε0.1 的 1.2%。',
    '淺紅長條＝實體層超過 0.1%；深藍＝本文。'])

# ---- R4: stability + sync ----
R4 = ns('結果④　評估段：穩定性與同時到達', '三個種子下，忙碌窗與重訓量 1 本文都高於 Weaver L1＋本文 L2；實體層都在 0.1% 內')
def st(win, code, r):
    v = [g(win, code, r, sd) for sd in ('s2', 's3', 's4')]
    return '／'.join(f'{x:.1f}' for x in v), f'{sum(v)/3:.1f}'
rows = [['情境（評估段）', '本文 三種子', '平均', 'Weaver L1＋本文 L2 三種子', '平均']]
for win, wn in (('bB', '忙碌窗'), ('m2', '平常窗')):
    for r, rl in (('0625', '0.625'), ('1', '1')):
        a, am = st(win, 'ours', r); b_, bm = st(win, 'wvo', r)
        rows.append([f'{wn}・重訓量 {rl}', a, [(am, {'bold': True})], b_, bm])
table(R4, 0.5, 1.50, [1.85, 2.30, 0.85, 3.00, 1.00], rows, size=9, rowh=0.25, bold_first_col=True)
def sy(win, code, key='att'):
    k = f'E217_{win}_r1_{code}_sync'; return E[k][key]
rows = [['同時到達（評估段，重訓量 1）', '忙碌窗 達成率', '平常窗 達成率', '實體層 >1 ms（忙碌／平常）']]
for code, name in (('ours', '本文'), ('wvo', 'Weaver L1＋本文 L2'), ('gcg', 'GPUColo 原樣')):
    p1, p2 = sy('bB', code, 'phy'), sy('m2', code, 'phy')
    rows.append([name, f"{sy('bB', code):.1f}%", f"{sy('m2', code):.1f}%",
                 [(f'{p1:.3f}%／{p2:.3f}%', {'color': ACC if max(p1, p2) > 0.1 else TXT})]])
table(R4, 0.5, 2.95, [2.60, 1.60, 1.60, 3.20], rows, size=9, rowh=0.25, bold_first_col=True)
ours_phy = [E[k]['phy'] for k in E if E[k]['code'] == 'ours' and E[k]['seed'] in ('s2', 's3', 's4') and E[k]['r'] in ('0625', '1')]
ours_ib = [E[k]['inf'] for k in E if E[k]['code'] == 'ours' and E[k]['seed'] in ('s2', 's3', 's4') and E[k]['r'] in ('0625', '1') and E[k]['win'] == 'bB']
bullets(R4, 0.5, 4.05, 7.8, 0.7, [
    f'本文三種子的實體層 >1 ms 為 {min(ours_phy):.3f}–{max(ours_phy):.3f}%，忙碌窗推論超時 {min(ours_ib):.2f}–{max(ours_ib):.2f}%。',
    '平常窗重訓量 0.625 兩者都 100%，這一格分不出差異；差異集中在忙碌窗與重訓量 1。',
], size=9)
R4.notes_slide.notes_text_frame.text = '\n'.join([NH,
    '數字：E217_{bB,m2}_r{0625,1}_{ours,wvo}_{s2,s3,s4} 與 E217_*_r1_*_sync 的 _fresh.json（fresh.beam.attain）與 _sum.json（phy_gt1ms），e217tab.py 計算；與 05 檔 P217 穩定性表、同時到達段一致。',
    's3／s4 在重訓量 0.625 的分母為 93（s2 為 96），種子不同使觸發數略有差異。同時到達的分母為 176。'])

prs.save(WIP); print('phase 2 saved')

# ==================== phase 3: reorder, drop old p17 ====================
lst = prs.slides._sldIdLst
ids = list(lst)            # current order: old 1..46, then A, B, D, E, R1, R2, R3, R4
old = {i + 1: ids[i] for i in range(46)}
new = dict(zip(['A', 'B', 'D', 'E', 'R1', 'R2', 'R3', 'R4'], ids[46:]))
order = ([old[i] for i in range(1, 17)] + [new['A'], new['B'], old[25], new['D'], new['E'],
         new['R1'], new['R2'], new['R3'], new['R4'], old[27], old[28], old[29], old[18], old[19]]
         + [old[i] for i in range(30, 38)] + [old[i] for i in (20, 21, 22, 23, 24, 26)] + [old[i] for i in range(38, 47)])
drop = old[17]
for el in ids:
    lst.remove(el)
for el in order:
    lst.append(el)
prs.part.drop_rel(drop.get(qn('r:id')))
assert len(list(lst)) == 53
prs.save(OUT); print('final saved', len(list(lst)))
