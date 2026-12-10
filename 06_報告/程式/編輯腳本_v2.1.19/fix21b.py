from pptx import Presentation
from pptx.util import Inches
E=914400
f='O-RAN邊緣GPU編排_研究介紹簡報_v2.1.21.pptx'
p=Presentation(f)
def runs(s):
    for sh in s.shapes:
        if sh.has_text_frame:
            for pp in sh.text_frame.paragraphs:
                for r in pp.runs: yield sh,r
for sh,r in runs(p.slides[0]):
    if 'v2.1.13' in r.text: r.text=r.text.replace('v2.1.13','v2.1.21'); print('ver')
    if '2026-12-03' in r.text: r.text=r.text.replace('2026-12-03','2026-12-07'); print('date')
for sh,r in runs(p.slides[38]):
    if '1／8' in r.text: r.text=r.text.replace('1／8','1／9'); print('cite')
for sh in p.slides[32].shapes:
    if sh.has_text_frame and '第 11 頁起改用隔離' in sh.text_frame.text:
        print('p33 box',round(sh.left/E,2),round(sh.top/E,2),round(sh.width/E,2))
        sh.width=Inches(min(sh.width/E, 7.8-sh.left/E))
p.save(f)
