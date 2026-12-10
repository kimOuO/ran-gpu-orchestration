# -*- coding: utf-8 -*-
"""cells.csv → dataset.npz：逐 cell 切 10 步視窗（不跨 cell），特徵/目標 = [pdcpBytesDl, pdcpBytesUl]，split：最後 20% 視窗為驗證（仿 validation_split=0.2）。
用法：python3 -I prep_qoe.py <cells.csv> <out.npz>"""
import sys, csv, numpy as np
src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
groups = {}                                      # csv 各 cell 的列交錯排列：按 cell 分組、保持時間順序（csv 本身已依時間排序）
for r in rows:
    groups.setdefault(r["nrCellIdentity"], []).append([float(r["pdcpBytesDl"]), float(r["pdcpBytesUl"])])
cells = list(groups.items())
N_PAST, N_FUT = 10, 1
X, y, cid = [], [], []
for k, (c, b) in enumerate(cells):
    a = np.asarray(b, dtype=np.float32)
    for s in range(len(a) - N_PAST - N_FUT + 1):
        X.append(a[s:s + N_PAST]); y.append(a[s + N_PAST]); cid.append(k)
X = np.stack(X); y = np.stack(y); cid = np.asarray(cid, dtype=np.int16)
split = np.zeros(len(X), dtype=np.int8); split[int(len(X) * 0.8):] = 1
np.savez(out, X=X, y=y, split=split, cell=cid, cells=np.asarray([c for c, _ in cells]))
print(f"cells {len(cells)}  windows {len(X)}  train {(split==0).sum()}  val {(split==1).sum()}  X {X.shape} y {y.shape}  y range {y.min():.1f}–{y.max():.1f}")
