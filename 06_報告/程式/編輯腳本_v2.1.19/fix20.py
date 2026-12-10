from pptx import Presentation
from pptx.util import Inches, Pt
E=914400
p=Presentation('O-RAN邊緣GPU編排_研究介紹簡報_v2.1.19.pptx')
def shp(n,sid): return [x for x in p.slides[n-1].shapes if x.shape_id==sid][0]
def setfont(tbl,pt):
    for r in tbl.rows:
        for c in r.cells:
            c.margin_top=c.margin_bottom=Emu(9000)
            for pp in c.text_frame.paragraphs:
                for rn in pp.runs: rn.font.size=Pt(pt)
from pptx.util import Emu
# p16
t=shp(16,67).table
for c,w in zip(t.columns,(1.95,2.45,2.3,2.3)): c.width=Inches(w)
for r in t.rows: r.height=Inches(0.2)
setfont(t,9)
n=shp(16,68); n.top=Inches(4.80); n.width=Inches(7.8)
runs=[r for pp in n.text_frame.paragraphs for r in pp.runs]
runs[0].text='W 取 1 s：視窗越長，對負載變化反應越慢；1 s 已接近 3 s 的結果（39.9% 對 42.3%）。數字為調整段平常窗、重訓量 1 的波束重訓達成率；評估段不用於調參。tail 見附錄第 37 頁，參數來源見第 38 頁。'
for r in runs[1:]: r.text=''
for r in runs: r.font.size=Pt(8)
# p24
tb=shp(24,4); tb.top=Inches(1.42); t=tb.table
for r in t.rows: r.height=Inches(0.2)
setfont(t,8)
n=shp(24,5); n.top=Inches(4.42)
for pp in n.text_frame.paragraphs:
    for r in pp.runs: r.font.size=Pt(8)
# p22 subtitle, p19 steps
for n_ in (22,19):
    for sh in p.slides[n_-1].shapes:
        if not sh.has_text_frame and not sh.has_table: continue
        frames=[sh.text_frame] if sh.has_text_frame else [c.text_frame for r in sh.table.rows for c in r.cells]
        for f in frames:
            for pp in f.paragraphs:
                for r in pp.runs:
                    if '四個重訓量都最高' in r.text: r.text=r.text.replace('四個重訓量都最高','四個重訓量都最高或並列最高'); print('p22 ok')
                    if r.text.strip()=='1,000 步': r.text=r.text.replace('1,000 步','540 步'); print('p19 ok')
p.save('O-RAN邊緣GPU編排_研究介紹簡報_v2.1.20.pptx')
