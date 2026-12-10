import h5py, sys, numpy as np
a, b = h5py.File(sys.argv[1], 'r'), h5py.File(sys.argv[2], 'r')
ka, kb = set(a.keys()), set(b.keys())
print('only A', sorted(ka - kb)); print('only B', sorted(kb - ka))
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    if not isinstance(x, h5py.Dataset): print('group', k); continue
    x, y = x[()], y[()]
    if getattr(x, 'dtype', None) is not None and x.dtype.names:
        diffs = [n for n in x.dtype.names if not np.array_equal(x[n], y[n])]
        if diffs: print('STRUCT', k, {n: (x[n].tolist() if x.size < 3 else '..', y[n].tolist() if y.size < 3 else '..') for n in diffs})
    else:
        eq = (np.shape(x) == np.shape(y)) and np.array_equal(x, y)
        if not eq: print('DATA differs', k, np.shape(x), np.shape(y))
