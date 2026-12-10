# 由 e1 的量測建「碼塊數→實體層需要的 SM 數」查表，並產生三欄排程檔（時間_µs 碼塊數 SM數）。
# 用法：mkplan.py <來源排程> <碼塊倍數> <上限> <輸出> ；SM 集合 16,24,32,48,64；預算＝單獨解碼 p99 ≤ BUD µs
import sys, csv, numpy as np
E="/home/mitlab/stress_test/kubeflow/standalone/results/smocc_1121/e1"; SMS=[16,24,32,48,64]; BUD=600.0
tab={}
for s in SMS:
    r=list(csv.DictReader(open(f"{E}/sm{s}.csv"))); tab[s]=(np.array([float(x["ncb"]) for x in r]), np.array([float(x["p99_us"]) for x in r]))
def need(n):
    for s in SMS:
        if np.interp(n, *tab[s]) <= BUD: return s
    return SMS[-1]
if __name__=="__main__":
    src,mul,cap,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; a=np.loadtxt(src); t=a[:,0]; c=np.minimum(np.round(a[:,1]*mul/16)*16,cap).astype(int)
    sm=np.array([need(x) if x>0 else SMS[0] for x in c]); open(out,"w").write("".join(f"{int(tt)} {cc} {ss}\n" for tt,cc,ss in zip(t,c,sm)))
    print("查表（碼塊→SM）：",{n:need(n) for n in (16,64,128,192,256,320,384,512,640,768)})
    print(out,"碼塊 p50/p90/p99/max",[int(np.percentile(c,q)) for q in (50,90,99,100)],"SM 分布",{s:round(float((sm==s).mean()),3) for s in SMS},"平均 SM %.1f"%sm.mean())
