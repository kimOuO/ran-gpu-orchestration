# jobhost_v3c.py（11-30 新增，P154 後續；jobhost_v3.py 的複本，原檔未動）：多一道與做法無關的保險——同一組（同 (cell, 模型)）上一個實例的子行程還沒結束時，
#   即使控制器已給下一個實例 go，也先不起它，等上一個結束才起（記 held_by_pred 事件與秒數）；正常情況下 ctlwrap_v3c.py 已讓控制器在上一個做完前看不見下一個，所以這道不會觸發。
#   CHAIN=0 時 run_v3c 傳 --serial 0 關掉這道。
# 以下為 jobhost_v3.py 原註解：
# jobhost_v3.py（11-30 新增，[8a1fe1·c39cc8]；P147 定期到達）：一個 (cell, 模型) 一個容器，依序承載該 (cell, 模型) 的每一次重訓實例。
# 做法：本行程不碰 GPU、不 import torch；每 2 ms 看自己已到達的實例有沒有 go_<jid> 檔（控制器在 arr 之後、決定放行時才建），
#   看到就起一個子行程跑原本的 w_v2.py（--role job --lazy 1，參數與 run_v2.sh 給每個作業容器的逐字相同，只是 --jid／--steps／--out 換成該實例），
#   所以「放行才載入 GPU、做完即釋放」、暫停（pause_<jid>）、進度（prog_<jid>）、完成（done_<jid>）的協定與 v2 完全相同；
#   同一時刻真正持有 CUDA 環境（MPS client）的只有已放行、未做完的實例，數量由控制器的預算與記憶體准入限制。
#   子行程在 go 之後才起：還沒放行的實例不佔行程；w_v2.py 的 load_s 從子行程看到 go 起算，少算子行程直譯器啟動（約數十 ms），完成時間（end−arr）照算。
# 啟動當掉（P116／P130：wlog 有 "OMP: Error #15"、或只有 [syncmode] 行，且沒有結果檔、行程非 0 結束）：同一實例立刻重起，最多 2 次，記在本容器摘要。
# 整輪（--dur）結束：等所有子行程結束；從未放行的實例由本行程寫「未開始」結果檔（欄位同 w_v2.py 沒等到 go 的結果，另加 never_started、worker 標 jobhost_v3）。
# 用法（容器內）：python jobhost_v3.py --mode … --t0 T0 --plan … --look 80 --dur DUR --jobs <作業檔> --cell N --model M --ctl <ctl 目錄> --outp <out 路徑前綴> --worker /g/v2/w_v2.py -- <給 w_v2.py 的共用參數…>
#   （-- 之前本檔不認得的參數連同 --t0／--dur 一起轉給工作者，-- 之後的原樣轉給工作者）
import sys, os, time, json, argparse, subprocess
ap = argparse.ArgumentParser(allow_abbrev=False); ap.add_argument("--jobs"); ap.add_argument("--cell", type=int); ap.add_argument("--model"); ap.add_argument("--ctl"); ap.add_argument("--outp")
ap.add_argument("--t0", type=float); ap.add_argument("--dur", type=float); ap.add_argument("--worker"); ap.add_argument("--retries", type=int, default=2); ap.add_argument("--serial", type=int, default=1)
if "--" not in sys.argv: sys.exit("jobhost_v3：缺 -- 之後的工作者參數")
k_ = sys.argv.index("--"); A, FWD = ap.parse_known_args(sys.argv[1:k_])   # run_v3 的 ai() 把 run_v2 的 $WK（--mode --t0 --plan --look --dur）放在本檔參數裡：本檔讀 t0／dur，其餘原樣轉給工作者
WARGS = FWD + ["--t0", repr(A.t0), "--dur", repr(A.dur)] + sys.argv[k_ + 1:]
for bad in ("--jid", "--steps", "--out", "--model"):
    if bad in WARGS: sys.exit(f"jobhost_v3：共用參數不可含 {bad}（由本行程依實例填）")
PRIO = os.environ.get("CUDA_MPS_CLIENT_PRIORITY"); C = A.ctl; G = f"{A.model}{A.cell}"
I = sorted([j for j in json.load(open(A.jobs)) if j.get("cell") == A.cell and j["model"] == A.model], key=lambda j: (j["arr"], j["ord"]))
CHILD = os.environ.get("W_V2_CHILD")   # 乾跑（v2/dry/drywork.py 設定）：子行程也經 drywork 包裝；正式容器內不設
def cmd(j): return ([sys.executable, CHILD, A.worker] if CHILD else [sys.executable, A.worker]) + WARGS + ["--model", A.model, "--steps", str(j["steps"]), "--jid", j["jid"], "--out", f"{A.outp}_job_{j['jid']}.json"]
def wlog(j): return f"{A.outp}_wlog_{j['jid']}.txt"
def startcrash(j, rc):
    if rc == 0 or os.path.exists(f"{A.outp}_job_{j['jid']}.json"): return False
    try: t = open(wlog(j), errors="replace").read()
    except Exception: return False
    if "Traceback" in t or "CUDA error" in t: return False
    if "OMP: Error #15" in t: return True
    ls = [l for l in t.splitlines() if l.strip()]; return all(l.startswith("[syncmode]") for l in ls)
proc = {}; spawned = {}; retry = {}; ev = []; nxt = 0; held = {}
def spawn(j, why):
    if why == "retry":
        try: os.rename(wlog(j), wlog(j) + f".crash{retry[j['jid']]}")
        except Exception: pass
    proc[j["jid"]] = (j, subprocess.Popen(cmd(j), stdout=open(wlog(j), "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
    spawned.setdefault(j["jid"], round(time.time() - A.t0, 3)); ev.append((round(time.time() - A.t0, 3), why, j["jid"]))
while time.time() < A.t0: time.sleep(0.005)
while time.time() - A.t0 < A.dur:
    now = time.time() - A.t0
    for j in I:   # 只看已到達、還沒起過的實例（實例依 arr 排序）
        if j["arr"] > now: break
        if j["jid"] not in spawned and os.path.exists(f"{C}/go_{j['jid']}"):
            if A.serial and proc:   # 上一個實例（本組）還在跑：先不起
                if j["jid"] not in held: held[j["jid"]] = now; ev.append((round(now, 3), "held_by_pred", j["jid"]))
                continue
            if j["jid"] in held: ev.append((round(now, 3), f"released_after {now - held[j['jid']]:.3f}", j["jid"]))
            spawn(j, "go")
    for jid, (j, p) in list(proc.items()):
        rc = p.poll()
        if rc is None: continue
        del proc[jid]; ev.append((round(time.time() - A.t0, 3), f"exit {rc}", jid))
        if startcrash(j, rc) and retry.get(jid, 0) < A.retries and time.time() - A.t0 < A.dur: retry[jid] = retry.get(jid, 0) + 1; spawn(j, "retry")
    time.sleep(0.002)
for jid, (j, p) in list(proc.items()):   # 子行程自己在 dur 時停（w_v2.py 的步迴圈看 dur）；最多再等 180 s
    try: rc = p.wait(timeout=max(1.0, A.t0 + A.dur + 180 - time.time()))
    except subprocess.TimeoutExpired: p.kill(); rc = "killed"
    ev.append((round(time.time() - A.t0, 3), f"exit {rc}", jid))
ns = []
for j in I:
    if j["jid"] in spawned: continue
    ns.append(j["jid"])
    json.dump(dict(role="job", mode=None, model=A.model, jid=j["jid"], steps=0, steps_target=j["steps"], finished=False, start=None, end=None, ms_per_step=None, restarts=0, lazy=True, load_s=None,
                   slept_s=0.0, worker="jobhost_v3.py(never_started)", never_started=True, arrived=j["arr"] < A.dur, mps_client_priority=PRIO), open(f"{A.outp}_job_{j['jid']}.json", "w"))
json.dump(dict(group=G, cell=A.cell, model=A.model, instances=len(I), spawned=len(spawned), never_started=ns, startcrash_retries=retry, held_by_pred={k: v for k, v in held.items()}, serial=A.serial, events=ev, mps_client_priority=PRIO, child=CHILD or "w_v2.py"),
          open(f"{A.outp}_grp_{G}.json", "w"))
print(f"jobhost_v3c {G}: 實例 {len(I)} 起過 {len(spawned)} 從未放行 {len(ns)} 啟動當掉重起 {sum(retry.values())}", flush=True)
