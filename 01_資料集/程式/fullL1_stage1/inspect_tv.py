import h5py, sys, numpy as np
for fn in sys.argv[1:]:
    f = h5py.File(fn, 'r'); print('==', fn.split('/')[-1]); print('keys:', list(f.keys())[:60])
    for k in ['tb_pars','tb0_pars','gnb_pars','ueGrp_pars','ue_pars','cellStat_pars','pdsch_tb_pars']:
        if k in f:
            d = f[k][()]
            if d.dtype.names:
                print(k, {n: (d[n].tolist() if d.size<4 else d[n][:4].tolist()) for n in d.dtype.names})
