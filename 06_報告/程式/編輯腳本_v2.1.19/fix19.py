import sys
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.enum.text import PP_ALIGN
I = lambda v: Emu(int(round(v * 914400)))
p = Presentation(sys.argv[1]); OUT = sys.argv[2]
def S(n): return p.slides[n-1]
def shp(n, name):
    for sh in S(n).shapes:
        if sh.name == name: return sh
    raise KeyError((n, name))
def tfix(n, name, cols=None, size=None, rowh=None, mar=None, cite=None):
    sh = shp(n, name); t = sh.table
    if cols:
        for c, wv in zip(t.columns, cols): c.width = I(wv)
        sh.width = I(sum(cols))
    if rowh:
        for r in t.rows: r.height = I(rowh)
    for row in t.rows:
        for c in row.cells:
            if mar:
                c.margin_left = c.margin_right = I(mar[0]); c.margin_top = c.margin_bottom = I(mar[1])
            for pp in c.text_frame.paragraphs:
                for r in pp.runs:
                    if r.font.size is None: continue
                    if r.font.size.pt >= 8 and size: r.font.size = Pt(size)
                    elif r.font.size.pt < 8 and cite: r.font.size = Pt(cite)
    return sh
def mv(n, name, x=None, y=None, w=None, h=None):
    sh = shp(n, name)
    if x is not None: sh.left = I(x)
    if y is not None: sh.top = I(y)
    if w is not None: sh.width = I(w)
    if h is not None: sh.height = I(h)
    return sh

# p13: example caption clear of the y-axis labels; ablation block up
mv(13, 'TextBox 3', x=0.95, y=1.46, w=4.40)
mv(13, 'TextBox 44', y=3.50)
mv(13, 'TextBox 48', y=3.70)
tfix(13, 'Table 49', rowh=0.16)
mv(13, 'Table 49', y=3.92)
mv(13, 'TextBox 50', y=4.92)

# p14: walk-through table without wraps; right column re-stacked
tfix(14, 'Table 22', cols=[0.40, 0.73, 0.55, 0.62, 0.55, 0.55, 1.00], size=8.5, rowh=0.18)
mv(14, 'TextBox 23', y=2.74)
mv(14, 'TextBox 24', y=2.94, h=1.30)
mv(14, 'TextBox 25', y=4.30, h=0.45)

# p15: figure down 0.10, pause label beside the arrow, table widened
for sh in S(15).shapes:
    if sh.name in ('Title 1', 'Subtitle', 'Table 31', 'Rectangle 33', 'TextBox 25'): continue
    if 1.30 < sh.top/914400 < 3.05: sh.top = I(sh.top/914400 + 0.10)
lab = mv(15, 'TextBox 25', x=4.22, y=1.47, w=1.30, h=0.20)
tf = lab.text_frame
tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
for pp in tf.paragraphs: pp.alignment = PP_ALIGN.LEFT
tfix(15, 'Table 31', cols=[0.70, 0.75, 1.40, 0.85, 1.65], size=8.5, rowh=0.19)
mv(15, 'Table 31', y=3.16)
mv(15, 'Rectangle 33', x=6.00, y=3.16, w=3.50)

# p16: wider first value column, block up a little
mv(16, 'TextBox 65', y=3.68)
tfix(16, 'Table 66', cols=[1.45, 2.75, 2.40, 2.40], rowh=0.19)
mv(16, 'Table 66', y=3.90)
mv(16, 'TextBox 67', y=4.72, h=0.36)
dm = shp(16, 'Diamond 28').text_frame
dm.word_wrap = False
dm.margin_left = dm.margin_right = dm.margin_top = dm.margin_bottom = 0

# p18 / p19: reproduction tables
for n in (18, 19):
    tfix(n, 'Table 2', cols=[0.95, 2.25, 2.30, 1.70, 1.80], size=8.5, cite=7, rowh=0.18, mar=(0.04, 0.012))

# p37: parameter master table
tfix(37, 'Table 2', cols=[2.00, 2.15, 1.15, 2.90, 0.80], size=8.5, rowh=0.17, mar=(0.04, 0.008))
mv(37, 'Table 2', y=1.24)
p.save(OUT); print('saved')
