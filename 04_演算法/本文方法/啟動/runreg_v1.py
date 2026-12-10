import os, re, glob, sys, time
V="/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121/v2"
rows=[]
for f in glob.glob(f"{V}/out/*.runlog"):
    n=os.path.basename(f)[:-7]; t=os.path.getmtime(f)
    txt=open(f,errors="replace").read()
    m=re.search(r"^RESV3E\s+(\S+)\s+(\S+)\s+(\S+)(.*)$",txt,re.M)
    pol=l1=phy=bm=qm=pa=late="";
    if m:
        pol,l1,rest=m.group(2),m.group(3),m.group(4)
        g=lambda p: (re.search(p,rest) or [None,""])[1]
        phy=g(r">1ms\s+([0-9.]+%)"); bm=g(r"beam cells.*?miss\s+([0-9.]+%)"); qm=g(r"QoE [0-9/]+ p99\s+[0-9.]+ miss\s+([0-9.]+%)")
        pa=g(r"pauses (\d+)"); late=g(r"late (\d+)")
    a=re.findall(r"達成率 波束 ([0-9.]+%)",txt); att=a[-1] if a else ""
    v=re.search(r"^V3ERUN.*?MICRO=(\d+)",txt,re.M); mic=v.group(1) if v else ""
    q=re.search(r"QoE 週期 (\d+) ms",txt); qp=q.group(1) if q else ""
    pt=len(glob.glob(f"{V}/ctl/{n}/*.pt"))
    if not m and not att: status="無摘要（中斷、只跑實體層或舊格式）"
    else: status=""
    rows.append((t,n,pol,l1,mic,qp,att,phy,bm,qm,pa,late,pt,status))
rows.sort()
print("| 結束時間 | 輪名 | 第二層 | 第一層 | m | QoE 週期 ms | 波束達成率 | 實體層 >1 ms | 波束推論超時 | QoE 超時 | 暫停 | 晚完成 | 剩餘 .pt | 備註 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    t,*x=r; x=[str(v) for v in x]
    x[3]=x[3].replace("|","/")
    print("| "+time.strftime("%m-%d %H:%M",time.localtime(t))+" | "+" | ".join(x)+" |")
print(f"\n共 {len(rows)} 輪", file=sys.stderr)
