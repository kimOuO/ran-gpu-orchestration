import re, sys
sys.path.insert(0, "/tmp/claude-1000/s/525435210706/scratchpad")
from helpers73 import *
import helpers73 as H
P = "/tmp/claude-1000/s/525435210706/scratchpad/u73/d/ppt/"
f = P + "slides/slide22.xml"
x = open(f).read()
title = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Title 1".*?</p:sp>', x, re.S).group(0)
sub = re.search(r'<p:sp>(?:(?!</p:sp>).)*?name="Subtitle".*?</p:sp>', x, re.S).group(0)
tbl = re.search(r'<p:graphicFrame>.*?</p:graphicFrame>', x, re.S).group(0)
title = re.sub(r'<a:t>[^<]*</a:t>', '<a:t>執行機制二：讓重訓換區不必等整步</a:t>', title, count=1)
sub = re.sub(r'<a:t>[^<]*</a:t>', '<a:t>只改訓練迴圈：每步切成 4 片、梯度累加後更新一次；片之間可換 SM 區，步之間檢查暫停。</a:t>', sub, count=1)
H.nid[0] = 400
INK, BLUE, GREEN, OR, ORL, GR = "334155", "3977B5", "39866B", "A56B23", "C58D3D", "435466"
S = []
# (a) 模型圖
S.append(text((50, 150, 425, 18), "(a) Beam-Model Training Step: What Changes", 1100, GREEN, True))
S.append(box((120, 172, 210, 20), [("Batch 64 · input 2 × 64 × 64", 800, True, INK)], fill="F3F4F6", line="C6CDD4"))
for k in range(4):
    xk = 120 + k * 54
    S.append(ln_(225, 192, xk + 24, 202, c=ORL, w=9525))
    S.append(box((xk, 202, 48, 18), [("16", 800, True, OR)], fill="FFF1DD", line=ORL, lw=12700))
S.append(text((335, 204, 100, 14), "4 slices × 16", 800, OR, True))
S.append(ln_(225, 220, 225, 232, c="708195"))
layers = ["Conv block 1 · 96 ch · 64×64", "Conv block 2 · 192 ch · 32×32", "Conv block 3 · 384 ch · 16×16",
          "Conv block 4 · 768 ch · 8×8", "Avg-pool → FC → 64 beams", "Cross-entropy loss"]
for i, t in enumerate(layers):
    y = 232 + i * 26
    S.append(box((120, y, 210, 22), [(t, 780, False, GR)], fill="F3F4F6", line="C6CDD4"))
    if i < len(layers) - 1:
        S.append(ln_(225, y + 22, 225, y + 26, c="708195", arrow=False))
S.append(text((120, 386, 210, 12), "each block: (Conv3×3 – BN – ReLU) × 2", 720, "909AA4", algn="ctr"))
# 左括號
S.append(ln_(110, 232, 110, 384, c="909AA4", arrow=False, w=12700))
S.append(ln_(110, 232, 116, 232, c="909AA4", arrow=False)); S.append(ln_(110, 384, 116, 384, c="909AA4", arrow=False))
S.append(text((40, 290, 66, 12), "model", 800, "909AA4", True, algn="r"))
S.append(text((40, 302, 66, 12), "unchanged", 800, "909AA4", True, algn="r"))
S.append(text((40, 316, 66, 12), "11 M params", 720, "909AA4", algn="r"))
# 右欄
S.append(ln_(338, 384, 338, 236, c=ORL, dash=True))
S.append(box((345, 232, 128, 30), [("backward per slice", 760, True, OR), ("grad × 1/4, accumulate", 720, False, OR)], fill="FFF1DD", line=ORL, lw=12700))
S.append(box((345, 270, 128, 42), [("after slices 1–3:", 760, True, BLUE), ("sync, switch partition", 720, False, BLUE), ("if R changed (← ①)", 720, False, BLUE)], fill="EAF1FA", line=BLUE, lw=12700))
S.append(box((345, 320, 128, 22), [("optimizer step × 1", 760, False, GR)], fill="F3F4F6", line="C6CDD4"))
S.append(box((345, 350, 128, 32), [("step end:", 760, True, GREEN), ("pause check (← ②)", 720, False, GREEN)], fill="EAF4EE", line=GREEN, lw=12700))
S.append(ln_(409, 262, 409, 270, c="708195")); S.append(ln_(409, 312, 409, 320, c="708195")); S.append(ln_(409, 342, 409, 350, c="708195"))
# 圖例
ly = 406
S.append(box((60, ly + 2, 10, 8), None, fill="FFF1DD", line=ORL)); S.append(text((73, ly, 150, 12), "changed: training loop", 760, GR))
S.append(box((230, ly + 2, 10, 8), None, fill="F3F4F6", line="C6CDD4")); S.append(text((243, ly, 220, 12), "unchanged: model, loss, optimizer", 760, GR))
S.append(text((60, ly + 16, 415, 12), "Beam model only; BatchNorm sees 16 instead of 64 samples (approximation).", 720, "637487"))
# (b)
S.append(text((495, 150, 460, 18), "(b) How Many Slices? (load 2, one run each)", 1100, GREEN, True))
it = iter([72, 58, 108, 88, 119])
tbl = re.sub(r'<a:gridCol w="\d+"', lambda m: f'<a:gridCol w="{next(it)*E}"', tbl)
S.append(tbl)
S.append(text((495, 300, 445, 14), "2 片讓出不夠快（實體層超過 0.1%），8 片吞吐損失太大 → 取 4 片。", 800))
# (c)
S.append(text((495, 322, 250, 18), "(c) Switch Request Mid-Step", 1100, GREEN, True))
S.append(box((745, 328, 10, 7), None, prst="triangle", fill=BLUE, line=None).replace('<a:xfrm>', '<a:xfrm flipV="1">', 1))
S.append(text((758, 324, 185, 14), "SM switch request (← ①)", 800, BLUE))
X0, X1 = 505, 745
for r, (lab, n, xe, desc) in enumerate([
        ("m = 1 · no slicing", 1, X1, "waits until the whole step ends: p99 37 ms (113 ms with 4 jobs)"),
        ("m = 4 · 4 × 16", 4, 625, "switches at the end of the current slice: p99 11 ms (30 ms with 4 jobs)")]):
    y0 = 344 + r * 56
    S.append(text((X0 - 5, y0, 300, 13), lab, 850, INK, True))
    w = (X1 - X0) / n
    for k in range(n):
        S.append(box((X0 + k * w, y0 + 18, w, 16), [("step (64)" if n == 1 else "16", 800, False, OR)], fill="FFF1DD", line=ORL, lw=10160))
    S.append(box((571, y0 + 11, 10, 7), None, prst="triangle", fill=BLUE, line=None).replace('<a:xfrm>', '<a:xfrm flipV="1">', 1))
    S.append(ln_(576, y0 + 38, xe, y0 + 38, c=BLUE, w=15875))
    S.append(text((X0 - 5, y0 + 40, 440, 12), desc, 800, "637487"))
S.append(text((50, 500, 900, 16), "權重接續：每次重訓從上一版權重接著練（每次多約 0.11 s）。", 850, "637487"))

head = x[:x.find('<p:spTree>')]
tree_open = re.search(r'<p:spTree>.*?</p:grpSpPr>', x, re.S).group(0)
tail = x[x.find('</p:spTree>'):]
open(f, "w").write(head + tree_open + title + sub + "".join(S) + tail)
print("ok")
