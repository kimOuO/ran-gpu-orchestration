import zipfile, os, xml.dom.minidom as md, sys
src="/tmp/claude-1000/s/525435210706/scratchpad/u73/d"; out=sys.argv[1]
files=sorted([os.path.relpath(os.path.join(r,f),src) for r,_,fs in os.walk(src) for f in fs],key=lambda x:(x!="[Content_Types].xml",x))
for f in files:
    if f.endswith((".xml",".rels")): md.parse(os.path.join(src,f))
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(os.path.join(src,f),f)
from pptx import Presentation; p=Presentation(out); print("packed slides",len(p.slides))
