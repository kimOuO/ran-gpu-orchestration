import re
from xml.sax.saxutils import escape
E = 9144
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


