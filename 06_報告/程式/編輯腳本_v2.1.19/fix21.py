from pptx import Presentation
p=Presentation('O-RAN邊緣GPU編排_研究介紹簡報_v2.1.20.pptx')
R={33:[('第 15 頁起改用隔離','第 11 頁起改用隔離')],
   34:[('見第 21–22 頁','見第 29–30 頁'),('改放消融測試（第 20 頁）','改放消融測試')],
   35:[('沿用第 16 頁的規則','沿用第 13 頁的規則')],
   36:[('尚未實驗（第 18 頁）','尚未實驗（第 35 頁）'),('Mudi 不放隔離（第 14 頁）','Mudi 不放隔離（第 20 頁）'),('改放消融測試（第 20 頁）','改放消融測試')]}
for n,reps in R.items():
    for sh in p.slides[n-1].shapes:
        fr=[sh.text_frame] if sh.has_text_frame else ([c.text_frame for r in sh.table.rows for c in r.cells] if sh.has_table else [])
        for f in fr:
            for pp in f.paragraphs:
                full=''.join(r.text for r in pp.runs)
                for a,b in reps:
                    if a in full:
                        # replace within a single run if possible
                        done=False
                        for r in pp.runs:
                            if a in r.text: r.text=r.text.replace(a,b); done=True
                        if not done:
                            pp.runs[0].text=full.replace(a,b)
                            for r in pp.runs[1:]: r.text=''
                        print(n,'ok',a)
                        full=''.join(r.text for r in pp.runs)
# delete slides 39-44
lst=p.slides._sldIdLst; ids=list(lst)
for el in ids[38:44]:
    rId=el.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
    p.part.drop_rel(rId); lst.remove(el)
p.save('O-RAN邊緣GPU編排_研究介紹簡報_v2.1.21.pptx')
print(len(p.slides))
