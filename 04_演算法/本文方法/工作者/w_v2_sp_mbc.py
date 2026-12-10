# w_v2_sp_mbc.py（12-03 新增，[8a1fe1·c39cc8]；P186／P197／P198 chain A）：w_v2_sp_mb.py（md5 72ff2c0f4402167dcb09fd961a00ec13）的複本，原檔未動。只多 --chainw（預設 0＝與原檔逐行為相同）：
#   --chainw 1 且 --role job：chain 名＝jid 去掉結尾 _k<數字>，k＝該數字。建模型前 torch.manual_seed(crc32(chain))（第 0 次＝固定的初始部署模型）；
#   k≥1 且 {ctl}/w_<chain>.pt 存在（且不是 MPS 重啟續跑）→ 以 CPU 載入、算雜湊、load_state_dict；做完時在記 end／寫 done 之前存模型權重（.tmp→os.replace），
#   所以 end 含存檔時間、控制器看到 done 時權重已存好。結果 json 加 chainw、chain、chain_k、loaded_from、load_w_ms、save_w_ms、w_sha_in、w_sha。
#   雜湊＝每個張量名稱、形狀與前 4096 個元素位元組的 sha256 前 16 碼（快速；只用來驗 k＋1 接到 k）。最佳化器狀態不延續（每次重訓新建 AdamW）。
# w_v2_sp_mb.py（12-03 新增，[8a1fe1·c39cc8]；P188 研究 2c）：w_v2_sp.py 的複本（原檔未動，卡 1 正在用）。只多 --micro M（預設 1＝與原檔逐行為相同）：
#   訓練一步（mb 筆）拆成 M 份做梯度累積（loss×份大小/mb；BatchNorm 以份統計，非嚴格等價），每份之間 _SM.sync()＋chk()（讓出點由步間變成每 1/M 步）。
#   暫停（pause 檔）、進度、步數計算都仍以「步」為單位，不變。推論角色不受影響。
# w_v2_sp.py（12-01 新增，[8a1fe1·c39cc8]；P159「派送優先權只用 CUDA stream」）：由 w_v2.py（md5 3220cdec17ec643737aea6315394e2f3）以 scratchpad/mk_wsp.py 產生，原檔未動。
#   只多三件事（參考 w_v2sp.py 的做法，但兩個方向都適用）：
#   1) 環境變數 W_SP_INFPRIO 有設時，推論（--role infer、--serve conc）的每 cell stream 一律以 cuStreamCreateWithPriority(非阻塞, W_SP_INFPRIO) 建立：
#      不隔離／Eunoia（主要 context）用 syncmode 的 libcuda；隔離（Green Context 各階）用 gctx2 的 libcuda、在該階 context 內建立（cuStreamGetCtx 核對照舊）。
#      沒設＝與 w_v2.py 逐字相同的行為（torch.cuda.Stream()／cuStreamCreate）。訓練一律用預設 stream（優先權 0），不受影響。
#   2) 結束時記錄 sp_worker、sp_env_infprio、sp_prio_range（cuCtxGetStreamPriorityRange）、sp_cur_stream_prio（目前 stream＝訓練用的預設 stream），
#      推論另記 sp_inf_stream_prio＝{階: {實際優先權: 條數}}（cuStreamGetPriority 讀回）。讀不到記 sp_err。
#   3) worker 欄位改記本檔名（摘要以 startswith("w_v2")／("w_v8") 判斷，仍相容）。
# 以下為 w_v2.py 原註解：
# w_v2.py（11-27 階段 1；由 w_dynW.py 複製，併入 w_dynY.py／w_dynG.py／w_dynG2.py／w_dynM.py／w_dynEu.py 的對照專用機制；原檔都未動）。
# v2 所有做法（本方法與全部對照、隔離與不隔離）共用這一個 AI 工作者，所以推論負載、訓練步、同步方式、讓出點對每個做法都相同；
# 各對照只多開自己原本就有的機制（預設全關，關著時與 w_dynW.py 的訓練行為逐行相同）：
#   第一層 --mode：static:N（固定讓出 N）｜none（不切 Green Context；不隔離方向）｜hold:H[:L]（本方法 holdz:H 的 AI 端）｜traj:<名稱>（Weaver／YinYangRAN 離線軌跡）｜
#                  eu:<名稱>（Eunoia：AI 不配合＝none，遮罩由同容器 euagent.py 從外部寫入；結束時記錄 libsmctrl 包裝庫是否載入）。軌跡一律來自 resv_v2.py。
#   --rcfg <ms>／--rcfg-infer：YinYangRAN 的重設停頓（w_dynY.py 原樣：軌跡換階起 rcfg 毫秒的全域視窗）。
#   --thrmode iter|prop、--qsteps：GPUColo 的休息方式（w_dynG.py 原樣；預設 prop＝w_dynW.py 的正比休息）。
#   --mps 1：MPS 百分比以重啟套用（GPUColo 外層 w_dynG2.py／Mudi w_dynM.py 的看管行程；訓練存檔→代碼 75→重啟續跑；推論以影子行程接手）。
# 同步：一律經 syncmode.py（環境變數 SYNCMODE，v2 預設 block＝P78；WAITMODE 預設 poll）。與 w_b.py 的 4 項替換一一對應：所有 GPU 同步呼叫 _SM.sync()、
#   T0 前與推論等請求呼叫 _SM.wait_until()、放行時 _SM.mark("go")；pre_init 在任何 CUDA context 之前（gctx2.GC 之前），Green Context 由 patch_gc_class 讀回／補設旗標。
# 推論（--role infer，P75／P77／P81／P87 的新負載；取代舊的單一批次與 BSCHED 階梯）：
#   每 80 ms 週期 k：c 個 cell 各一批波束預測（每個 cell 自己一份 B11M 模型），第 i 個 cell 的批量 n＝--infplan 的 n80[k, i]（Madrid＝該 80 ms 視窗的不同 UE 數，
#     與實體層同源；壓力與 Domino＝固定 10）；n＝0 的 cell 該週期沒有請求。依 cell 順序依序執行，每批完成就同步並記錄（延遲＝完成時刻 − 週期起點，期限 80 ms）。
#   每 1 s：c 個 cell 各一次 QoE（吞吐量）預測（每 cell 自己一份 Q150：3 層 LSTM、150 單元；輸入＝該 cell 最近 10 筆 cell 層級樣本，(1,10,2)），期限 1 s。
#   階段 1d（P98）：--serve conc（v2 預設）＝每週期把所有 n>0 的 cell 批次各送到該 cell 自己的 CUDA stream（每 cell 一份模型不變），全部送出後同步一次
#     （SYNCMODE=block 下＝阻塞同步、不空轉）；每批延遲＝該次同步完成時刻 − 週期起點（＝該批實際完成時刻的上界，保守），期限、丟棄、請求計數規則不變。
#     讓出點（chk：Green Context 換階）改為每週期一次、在送出之前；stream 依 context 各建一組（hold／traj 每階一組、static 一組、none／eu 主要 context 一組），
#     因為 stream 綁定建立它的 context，送到別的 context 的 stream 會用錯 SM 分區。QoE 同樣是每 cell 一份模型 → 每秒一次、16 批同時送出。
#     --serve seq＝階段 1c 以前的依序執行（每批之後同步），只作消融。
#   階段 1f（P103）：--pick batch（預設）＝每個 cell 的批在發射當下讀目前保留階（resv_v2 軌跡，與 chk 同一來源），切到該階的 Green Context（cuCtxSetCurrent，不先同步）
#     再送到該階的第 i 條 stream；已發射的批照舊在原分區跑完（不中斷）。週期結束時對本週期用過的每個 context 各同步一次。每批記「發射時的階」與
#     「發射到同步完成之間保留是否升到高於該階」（發射後保留上升；以同步完成時刻為上界，偏多計），存進 infer_lat.npz 的 beam_lv／beam_rise／qoe_lv／qoe_rise（丟棄＝−1）。
#     只能做到每批（不是每層或每次 kernel 發射：PyTorch 的前向在一次呼叫內連續發射所有 kernel，中途換 context 須改模型程式）。
#   階段 1h（P105 後續，研究者選甲）：--pick layer＝波束模型逐「層」發射：B11M 的 8 個卷積層（4 個區塊各 2 個 conv＋BN＋ReLU；最後一層併入池化與全連接），
#     每一層：讀當下保留階 → 切到該階 Green Context → 16 個 cell 的這一層各送到該階的第 i 條 stream → 同步該 context（block，不空轉）→ 下一層。
#     層與層之間一定同步，所以下一層選階時上一層已完成（換階不需跨 context 事件）；上一層的輸出在下一層同步之後才釋放（避免記憶池在讀取完成前重用）。
#     逐層記：發射時的階、發射到完成之間保留是否上升（以該層同步完成為終點，接近真值）、主機發射耗時、該層牆鐘耗時 → infer_lat.npz 的 beam_layers。
#     QoE（nn.LSTM 3 層是一次 cuDNN 呼叫，拆層要改模型結構）不拆，layer 模式下 QoE 照 batch（每批發射當下選階）。計時、超時、丟棄規則不變。
#   MPS 用戶端優先序：本行程讀環境變數 CUDA_MPS_CLIENT_PRIORITY（由 run_v2.sh 依容器角色設定），寫進輸出 JSON 的 mps_client_priority。
#   兩種事件依到期時刻排序；同一時刻波束先。落後時與舊版相同：已過期的週期整批丟棄（每個 n>0 的 cell 記一筆 −1）。
#   inflat.log（控制器回饋）格式不變：每個 (週期, cell) 一行「時刻 延遲」（丟棄＝−1）；QoE 另寫 inflat_qoe.log，不進回饋（控制器只看 80 ms 期限的負載，與舊版相同）。
# 不支援（v2 不用）：--bsched（推論負載改由 n(t) 決定）、slow／fast／range 模式。
import sys, os, time, json, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--role"); ap.add_argument("--mode"); ap.add_argument("--t0", type=float); ap.add_argument("--plan"); ap.add_argument("--dur", type=float, default=60)
ap.add_argument("--micro", type=int, default=1); ap.add_argument("--look", type=float, default=80.0); ap.add_argument("--mb", type=int, default=0); ap.add_argument("--batch", type=int, default=0); ap.add_argument("--model", default="beam"); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--ctl", default=""); ap.add_argument("--jid", default=""); ap.add_argument("--out")
ap.add_argument("--infplan", default=""); ap.add_argument("--period", type=float, default=80.0); ap.add_argument("--qperiod", type=float, default=1000.0); ap.add_argument("--qddl", type=float, default=1000.0); ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--chainw", type=int, default=0); ap.add_argument("--rcfg", type=float, default=0.0); ap.add_argument("--rcfg-infer", dest="rcfg_infer", type=int, default=0)
ap.add_argument("--thrmode", default="prop", choices=["prop", "iter"]); ap.add_argument("--qsteps", type=int, default=1)
ap.add_argument("--lazy", type=int, default=1); ap.add_argument("--mps", type=int, default=0); ap.add_argument("--child", action="store_true"); ap.add_argument("--gen", type=int, default=0); ap.add_argument("--pct", type=int, default=100)
ap.add_argument("--serve", default="conc", choices=["conc", "seq"])
ap.add_argument("--pick", default="batch", choices=["batch", "period", "layer"]); A = ap.parse_args()   # 階段 1h：layer＝波束逐層發射、每層前選階   # 階段 1f（P103）：conc 時每批發射當下選階（batch，預設）｜週期開頭選一次（period＝1d／1e 的做法，只作消融）
if A.role == "infer" and A.serve == "conc" and os.environ.get("W_V2_ALLOC", "async") == "async":   # 階段 1e（P100）：推論行程改用 CUDA 依串流順序配置器（全部 stream 共用裝置預設記憶池；週期同步後任何 stream 都可重用），
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"   # 取代 PyTorch 快取配置器「每條 stream 各自保留區塊」→ 80 條 stream 時 14.3 GB；必須在 import torch 之前
PRIO = os.environ.get("CUDA_MPS_CLIENT_PRIORITY")   # 階段 1d：行程實際看到的 MPS 用戶端優先序（容器 -e 設定；MPS 重啟的子行程繼承同一環境）
NAME = "infer" if A.role == "infer" else A.jid
def rlog(msg):
    try: open(f"{A.ctl}/rlog_{NAME}", "a").write(f"{time.time() - A.t0:.3f} {msg}\n")
    except Exception: pass
def supervise():   # w_dynM.py 的看管行程（訓練：存檔重啟；推論：影子接手），逐行搬過來；工作行程＝本檔帶 --child
    import subprocess
    C = A.ctl; pf = f"{C}/pct_{NAME}"; rst = f"{C}/rst_{NAME}"; child = os.environ.get("W_V2_CHILD", os.path.abspath(__file__))
    def rd():
        try: return int(open(pf).read().strip())
        except Exception: return None
    def spawn(pct, gen):
        rlog(f"spawn gen {gen} pct {pct}"); return subprocess.Popen([sys.executable, child] + sys.argv[1:] + ["--child", "--gen", str(gen), "--pct", str(pct)], env=dict(os.environ, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(pct)))
    gen = 0
    if A.role == "job":
        go = f"{C}/go_{A.jid}"; tgo = None; p = None
        while p is None:
            p = rd()
            if p is None and os.path.exists(go):
                tgo = tgo or time.time()
                if time.time() - tgo > 0.5: p = 100
            if p is None:
                if time.time() - A.t0 >= A.dur:
                    json.dump(dict(role="job", mode=A.mode, model=A.model, jid=A.jid, steps=0, steps_target=A.steps, finished=False, start=None, end=None, ms_per_step=None, restarts=0, thrmode=A.thrmode, qsteps=A.qsteps, slept_s=0.0, mps_client_priority=PRIO), open(A.out, "w")); return 0
                time.sleep(0.005)
        cur = p; ch = spawn(cur, gen)
        while True:
            rc = ch.poll()
            if rc is not None:
                if rc != 75: return rc
                gen += 1; cur = rd() or cur; rlog(f"exit gen {gen - 1}")
                try: os.remove(rst)
                except FileNotFoundError: pass
                ch = spawn(cur, gen); continue
            p = rd()
            if p is not None and p != cur and not os.path.exists(rst): open(rst, "w").write(str(p)); rlog(f"req pct {p}")
            time.sleep(0.01)
    cur = rd() or 100; ch = spawn(cur, gen); shadow = None; shp = cur
    while True:
        rc = ch.poll()
        if shadow is None:
            if rc is not None: return rc
            p = rd()
            if p is not None and p != cur: gen += 1; shp = p; rlog(f"req pct {p}"); shadow = spawn(p, gen)
        else:
            src = shadow.poll()
            if rc is not None: ch = shadow; cur = shp; shadow = None; rlog(f"handover gen {gen} pct {cur}")
            elif src is not None: rlog(f"shadow gen {gen} ended rc {src} before handover"); cur = shp; shadow = None
        time.sleep(0.01)
if A.mps and not A.child: sys.exit(supervise())
# 階段 1b（P92 甲）：訓練作業「被放行時才載入 GPU、做完即釋放」——--lazy 1（v2 預設）時，作業行程在 go 檔出現之前不建任何 CUDA 環境
#   （syncmode.pre_init、Green Context、import torch、建模型都在下面、放行之後才做），做完寫 done 後行程結束、記憶體隨之釋放。
#   載入時間 load_s＝放行（看到 go）到第一個訓練步開始；完成時間照舊由到達（arr）算到最後一步，所以等待與載入都算在裡面。整輪都沒放行就直接寫「未完成」結果、不碰 GPU。
#   MPS 重啟（--mps 1 的第 1 代以後）是續跑，不算載入時間（重啟代價另由 rlog 計）。
LAZY = A.role == "job" and A.lazy == 1; T_GO = None
if LAZY:
    _go = f"{A.ctl}/go_{A.jid}"
    while not os.path.exists(_go) and time.time() - A.t0 < A.dur: time.sleep(0.002)
    if not os.path.exists(_go):
        json.dump(dict(role="job", mode=A.mode, model=A.model, jid=A.jid, steps=0, steps_target=A.steps, finished=False, start=None, end=None, ms_per_step=None, restarts=0, lazy=True, load_s=None, thrmode=A.thrmode, qsteps=A.qsteps, slept_s=0.0, worker="w_v2_sp.py", mps_client_priority=PRIO), open(A.out, "w")); sys.exit(0)
    T_GO = time.time()
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "/g"); sys.path.insert(0, D)
import syncmode as _SM
_SM.pre_init()
import gctx2, numpy as np
_SM.patch_gc_class(gctx2)
SMS = [16, 24, 32, 48, 64]; MD = A.mode; fixed = int(MD.split(":")[1]) if MD.startswith("static:") else 0
EU = MD.startswith("eu:"); NONE = MD == "none" or EU; SW = MD.startswith(("hold:", "traj:"))
if not (fixed or NONE or SW): raise SystemExit(f"w_v2：不支援的第一層模式 {MD}")
if A.role == "job" and A.mps and not NONE: print("w_v2 警告：訓練在 Green Context 之下，MPS 百分比不成立（--mps 只該用於不隔離方向）", flush=True)
if not NONE: g = gctx2.GC([fixed] if fixed else SMS); g.use(fixed if fixed else 64)
import torch
torch.autograd.set_multithreading_enabled(False)
_SPP = os.environ.get("W_SP_INFPRIO")   # P159：推論 stream 優先權（run_v3e.sh 給 −2）；沒設＝原樣
def _sprio(s_):   # P159：stream 實際優先權（cuStreamGetPriority）
    import ctypes; h_ = getattr(s_, "cuda_stream", 0) if s_ is not None else 0; p_ = ctypes.c_int(99); r = _SM._lib().cuStreamGetPriority(ctypes.c_void_p(h_), ctypes.byref(p_)); return int(p_.value) if r == 0 else f"rc{r}"
sys.path.insert(0, "/stage/families"); import beam_cnn
import resv_v2 as resv
F = resv.traj(MD, A.plan) if SW else None
st = dict(cur=fixed if fixed else 64, nsw=0, last=0.0, gaps=[], rc=0, rcs=0.0, rcj=-1)
import bisect
RC = ((np.flatnonzero(np.diff(F) != 0) + 1) / 2000.0).tolist() if (A.rcfg > 0 and MD.startswith("traj:")) else []
RCON = len(RC) > 0 and (A.role != "infer" or A.rcfg_infer == 1)
def rcwait():   # w_dynY.py 原樣：落在重設視窗內就等到視窗結束
    now = time.time() - A.t0; j = bisect.bisect_right(RC, now) - 1
    if j >= 0 and now < RC[j] + A.rcfg / 1e3:
        z = RC[j] + A.rcfg / 1e3 - now; time.sleep(z); st["rcs"] += z
        if j != st["rcj"]: st["rcj"] = j; st["rc"] += 1
def chk(*a):   # 讓出點（步與步之間；推論每批之前）：與 w_dynW.py 的 chk 相同，去掉 v2 不用的 fast 模式
    now = time.time()
    if st["last"] > A.t0: st["gaps"].append((now - st["last"]) * 1e3)
    st["last"] = now
    if not SW: return
    i = int((time.time() - A.t0) * 2000.0); tgt = int(F[i]) if 0 <= i < len(F) else 64
    if tgt != st["cur"]:
        _SM.sync(); g.use(tgt); st["cur"] = tgt; st["nsw"] += 1
    if RCON: rcwait()
dev = "cuda"; role = A.role
def build(name):
    if name.startswith("lstm"):   # 流量預測：2 層 LSTM（輸入 30 步 × 2 特徵），與 w_dynW.py 相同
        H = int(name[4:])
        class TP(torch.nn.Module):
            def __init__(s): super().__init__(); s.l = torch.nn.LSTM(2, H, 2, batch_first=True); s.o = torch.nn.Linear(H, 1)
            def forward(s, a): h, _ = s.l(a); return s.o(h[:, -1]).squeeze(1)
        return TP().to(dev)
    if name == "qoe":
        import qoe; return qoe.build("Q150").to(dev)   # O-RAN SC QoE 範例原始結構：3 層 LSTM、150 單元，輸入 10 步 × 2 特徵
    return beam_cnn.build("B11M").to(dev)
res = dict(role=role, mode=A.mode, look=A.look, model=A.model, mps_pct=A.pct, mps_gen=A.gen, worker="w_v2_sp_mbc.py", micro=A.micro, mps_client_priority=PRIO)
if role == "infer":
    IP = np.load(A.infplan); N80 = IP["n80"].astype(np.int64); NC = int(N80.shape[1]); PER = A.period / 1e3; QPER = A.qperiod / 1e3
    assert abs(float(IP["per_ms"]) - A.period) < 1e-9, f"--period {A.period} 與推論計畫的 per_ms {float(IP['per_ms'])} 不符"
    MB = [build("beam") for _ in range(NC)]; MQ = [build("qoe") for _ in range(NC)]   # 每個 cell 各一份（P75）
    NMAX = max(1, int(N80.max())); xb = torch.randn(NMAX, 2, 64, 64, device=dev); xq = torch.randn(1, 10, 2, device=dev)
    def beam_batch(i, n):
        with torch.no_grad(): MB[i].eval(); chk(); MB[i](xb[:n])
        _SM.sync()
    def qoe_one(i):
        with torch.no_grad(): MQ[i].eval(); chk(); MQ[i](xq)
        _SM.sync()
    CONC = A.serve == "conc"; LVS = [None] if NONE else ([fixed] if fixed else SMS); STR = {}
    if CONC:   # 階段 1d：每個 context 各建 NC 條 stream（非阻塞 stream；Green Context 下以 driver API 在該 context 內建立，再包成 torch 的 ExternalStream）
        import ctypes
        SCX = {}   # 每階：建好的 stream 以 cuStreamGetCtx 讀回所屬 context，與該階的 Green Context 相同的條數（核對用）
        def _spxs():   # P159：主要 context 內以指定優先權建非阻塞 stream（syncmode 的 libcuda；Eunoia 下經 /smclib 包裝庫轉給真的 libcuda）
            h = ctypes.c_void_p(); r = _SM._lib().cuStreamCreateWithPriority(ctypes.byref(h), ctypes.c_uint(1), ctypes.c_int(int(_SPP)))
            if r != 0: raise SystemExit(f"w_v2_sp.py：cuStreamCreateWithPriority rc {r}")
            return torch.cuda.ExternalStream(h.value)
        def _xstream(lv):
            h = ctypes.c_void_p(); (g.ck(g.cu.cuStreamCreate(ctypes.byref(h), ctypes.c_uint(1)), "cuStreamCreate") if _SPP is None else g.ck(g.cu.cuStreamCreateWithPriority(ctypes.byref(h), ctypes.c_uint(1), ctypes.c_int(int(_SPP))), "cuStreamCreateWithPriority")); c_ = ctypes.c_void_p()   # P159
            SCX[str(lv)] = SCX.get(str(lv), 0) + int(g.cu.cuStreamGetCtx(h, ctypes.byref(c_)) == 0 and c_.value == g.ctx[lv].value); return torch.cuda.ExternalStream(h.value)
        for lv in LVS:
            if lv is None: STR[lv] = [torch.cuda.Stream() for _ in range(NC)] if _SPP is None else [_spxs() for _ in range(NC)]   # P159
            else: g.use(lv); STR[lv] = [_xstream(lv) for _ in range(NC)]
        res["stream_ctx_match"] = SCX
        if not NONE: g.use(st["cur"])
    MP = {}   # 階段 1e：裝置預設記憶池（cudaMallocAsync 後端用的就是它）：關掉「內部相依」重用（避免 cell j 重用 cell i 剛釋放的記憶體時，驅動在兩條 stream 之間插入相依、把同時送出變回依序），
    def _pool():   #   保留「事件相依」與「伺機」重用（週期同步之後，所有釋放都已完成 → 任何 stream 都能重用）。屬性讀寫都走 driver API；記錄回傳碼與水位。
        cu = _SM._lib(); pl = ctypes.c_void_p(); r = cu.cuDeviceGetDefaultMemPool(ctypes.byref(pl), 0); return cu, pl, r
    def pool_attr(k):
        cu, pl, r = _pool(); v = ctypes.c_uint64(0); r2 = cu.cuMemPoolGetAttribute(pl, k, ctypes.byref(v)) if r == 0 else r; return int(v.value) if r2 == 0 else None
    def conc_issue(models, x, cells, lv):   # cells＝[(cell, n)]；n＝0 表示整個 x（QoE）。送出前已同步過（上一週期結束或 chk 換階時），預設 stream 上沒有未完成的工作
        ss = STR[lv]
        with torch.inference_mode():
            for i, n in cells:
                models[i].eval()
                with torch.cuda.stream(ss[i]): models[i](x[:n] if n else x)
        _SM.sync()   # cudaDeviceSynchronize：等目前 context 的所有 stream；block 模式下阻塞、不空轉
    def curlv(): return None if NONE else st["cur"]
    PICK = A.pick; RISE = dict(beam=0, qoe=0); LVU = {}
    def pick():   # 階段 1f：發射當下的保留階；換階不同步（已發射的工作留在原分區跑完）
        if SW:
            i_ = int((time.time() - A.t0) * 2000.0); tgt = int(F[i_]) if 0 <= i_ < len(F) else 64
            if tgt != st["cur"]: g.use(tgt); st["cur"] = tgt; st["nsw"] += 1
            if RCON: rcwait()
        return curlv()
    def rose(lv, tl, td):   # 發射（tl）到同步完成（td）之間，保留是否升到高於發射時的階
        if not SW or lv is None: return 0
        a_ = max(0, int((tl - A.t0) * 2000.0)); b_ = min(len(F), int((td - A.t0) * 2000.0) + 1)
        return int(b_ > a_ and int(F[a_:b_].max()) > lv)
    def tick():   # 讓出點的間隔統計（與 chk 前三行相同；1f 的 batch 模式不呼叫 chk）
        now = time.time()
        if st["last"] > A.t0: st["gaps"].append((now - st["last"]) * 1e3)
        st["last"] = now
    def layers_of(m):   # 階段 1h：B11M 拆成 8 層（共用原模組，不複製權重）；乾跑的假模型沒有 .f／.h → 第 1 層＝整個模型、其餘 7 層＝原樣傳回
        if hasattr(m, "f") and hasattr(m, "h"):
            L_ = []
            for b in list(m.f)[:4]: L_ += [b[0:3], b[3:6]]
            L_[-1] = torch.nn.Sequential(*list(L_[-1]), m.f[4], m.f[5], m.h); return L_
        return [m] + [(lambda h: h)] * 7
    LAYB = [layers_of(m) for m in MB] if PICK == "layer" else None; NLAY = len(LAYB[0]) if LAYB else 0
    LL = []; KCUR = [0]   # 每個服務過的週期一列：k, 各層的階, 各層是否上升, 各層主機發射 ms, 各層牆鐘 ms
    LRISE = [0, 0]; LLV = {}
    def serve_layers(models, x, cells):   # 階段 1h：逐層發射、每層前選階、每層後同步
        tick(); hs = [x[:n] for _, n in cells]; lvs = []; rs = []; iss = []; wall = []; t00 = time.time()
        with torch.inference_mode():
            for j in range(NLAY):
                lv = pick(); tl = time.time(); nh = []
                for c_, (i, n) in enumerate(cells):
                    if j == 0: models[i].eval()
                    with torch.cuda.stream(STR[lv][i]): nh.append(LAYB[i][j](hs[c_]))
                ti = time.time(); _SM.sync(); td = time.time()   # 同步目前 context（＝這一層用的階）的所有 stream
                hs = nh   # 上一層的輸出在此（同步之後）才釋放
                r_ = rose(lv, tl, td); lvs.append(-1 if lv is None else lv); rs.append(r_); iss.append((ti - tl) * 1e3); wall.append((td - tl) * 1e3)
                LRISE[0] += r_; LRISE[1] += 1; LLV[str(lv)] = LLV.get(str(lv), 0) + 1
        LL.append([KCUR[0]] + lvs + rs + iss + wall)
        lv0 = lvs[0]; anyr = int(any(rs)); RISE["beam"] += anyr
        for i, n in cells: LVU[str(lv0)] = LVU.get(str(lv0), 0) + 1
        return td, [(lv0, anyr)] * len(cells)
    def serve(models, x, cells, kind):   # conc：回傳 (同步完成時刻, [(發射時的階, 發射後保留上升)])；cells＝[(cell, n)]，n＝0 表示整個 x
        if PICK == "layer" and kind == "beam": return serve_layers(models, x, cells)
        if PICK == "period": chk(); lv0 = curlv()
        else: tick()
        used = []; info = []
        with torch.inference_mode():
            for i, n in cells:
                lv = pick() if PICK in ("batch", "layer") else lv0
                models[i].eval(); tl = time.time()
                with torch.cuda.stream(STR[lv][i]): models[i](x[:n] if n else x)
                if lv not in used: used.append(lv)
                info.append((lv, tl))
        for lv in used:   # 每個用過的 context 各同步一次（cudaDeviceSynchronize 只等目前 context；block 模式阻塞、不空轉）
            if lv is not None: g.use(lv)
            _SM.sync()
        if not NONE: g.use(st["cur"])
        td = time.time(); out = []
        for lv, tl in info:
            r_ = rose(lv, tl, td); RISE[kind] += r_; LVU[str(lv)] = LVU.get(str(lv), 0) + 1; out.append((-1 if lv is None else lv, r_))
        return td, out
    if CONC:   # 暖機：每個 context（階）都跑一次同時送出，避免第一次進入某階時的延遲載入算進正式週期
        for _ in range(A.warm if A.gen == 0 else 1):
            for lv in LVS:
                if lv is not None: g.use(lv)
                conc_issue(MB, xb, [(i, NMAX) for i in range(NC)], lv); conc_issue(MQ, xq, [(i, 0) for i in range(NC)], lv)
        if not NONE: g.use(st["cur"])
    else:
        for _ in range(A.warm if A.gen == 0 else 1):
            for i in range(NC): beam_batch(i, NMAX); qoe_one(i)
    if CONC:
        try:
            cu, pl, r = _pool(); z = ctypes.c_int(0); r3 = cu.cuMemPoolSetAttribute(pl, 3, ctypes.byref(z)) if r == 0 else r   # 3＝CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES
            MP.update(alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), getpool_rc=r, set_internal_deps0_rc=r3, follow_event=pool_attr(1), opportunistic=pool_attr(2), internal_deps=pool_attr(3))
        except Exception as e: MP["err"] = repr(e)
        if torch.cuda.is_available():
            torch.cuda.synchronize(); MP.update(after_warm_reserved_mb=(pool_attr(5) or 0) / 2**20, after_warm_reserved_high_mb=(pool_attr(6) or 0) / 2**20, after_warm_used_high_mb=(pool_attr(8) or 0) / 2**20)
        res["mempool"] = MP
    if torch.cuda.is_available():
      try: res["gpu_mem_alloc_mb"] = round(torch.cuda.memory_allocated() / 2**20, 1); res["gpu_mem_reserved_mb"] = round(torch.cuda.memory_reserved() / 2**20, 1)
      except Exception as e: res["gpu_mem_err"] = repr(e)
    res.update(cells=NC, period=A.period, qperiod=A.qperiod, infplan=A.infplan, infplan_meta=json.loads(str(IP["meta"])), nmax=NMAX, n_params_beam=sum(p.numel() for p in MB[0].parameters()), n_params_qoe=sum(p.numel() for p in MQ[0].parameters()), serve=A.serve, streams={str(k): len(v) for k, v in STR.items()})
_SM.wait_until(A.t0, 0.0005); _SM.mark("t0")
if role == "infer":
    KMAX = int(round(A.dur / PER)); QMAX = int(round(A.dur / QPER))
    if KMAX > len(N80): raise SystemExit(f"w_v2：DUR {A.dur} s 超過推論計畫長度 {len(N80) * PER:.0f} s")
    BL = []; QL = []   # 階段 1f：與 B／Q 逐筆對應的 (發射時的階, 發射後保留上升)；丟棄、seq 模式＝(−1, −1)
    B = []; Q = []   # B：(k, cell, n, 延遲 ms；−1＝丟棄)；Q：(q, cell, 延遲 ms；−1＝丟棄)
    LF = open(f"{A.ctl}/inflat.log", "a") if A.ctl else None; QF = open(f"{A.ctl}/inflat_qoe.log", "a") if A.ctl else None
    k = 0; q = 0; rdy = lambda gn: f"{A.ctl}/rdy_infer_{gn}"; tend = None; handed = False
    if A.gen > 0:   # 影子行程（Mudi act=mps）：暖機完成，宣告從第 k 個 80 ms 週期接手（留 0.3 s 給舊行程看到）；QoE 從接手時刻之後的第一個 1 s 事件起
        k = int((time.time() + 0.3 - A.t0) / PER) + 1; q = int(np.ceil(k * PER / QPER - 1e-9))
        if k >= KMAX: sys.exit(0)
        open(rdy(A.gen) + ".tmp", "w").write(str(k)); os.replace(rdy(A.gen) + ".tmp", rdy(A.gen)); rlog(f"ready gen {A.gen} takeover_k {k}")
    while k < KMAX or q < QMAX:
        if tend is None and A.mps and os.path.exists(rdy(A.gen + 1)):
            try: tend = int(open(rdy(A.gen + 1)).read()) * PER
            except Exception: tend = None
        beam_next = k < KMAX and (q >= QMAX or k * PER <= q * QPER)
        due_rel = k * PER if beam_next else q * QPER
        if tend is not None and due_rel >= tend - 1e-9: handed = True; break
        due = A.t0 + due_rel; _SM.wait_until(due, 0.0002)
        if beam_next:
            if CONC:
                cells = [(i, int(N80[k, i])) for i in range(NC) if N80[k, i] > 0]
                if cells:
                    KCUR[0] = k; td, inf_ = serve(MB, xb, cells, "beam"); l = (td - due) * 1e3
                    for (i, n), b_ in zip(cells, inf_):
                        B.append((k, i, n, l)); BL.append(b_)
                        if LF: LF.write(f"{due_rel:.3f} {l:.2f}\n")
            else:
                for i in range(NC):
                    n = int(N80[k, i])
                    if n <= 0: continue
                    beam_batch(i, n); l = (time.time() - due) * 1e3; B.append((k, i, n, l)); BL.append((-1, -1))
                    if LF: LF.write(f"{due_rel:.3f} {l:.2f}\n")
            k += 1; k2 = max(k, int((time.time() - A.t0) / PER))   # 落後就丟掉過期的週期（每個 n>0 的 cell 各計一筆超時）
            if tend is not None: k2 = min(k2, max(k, int(round(tend / PER))))
            k2 = min(k2, KMAX)
            for j in range(k, k2):
                for i in range(NC):
                    if N80[j, i] > 0: B.append((j, i, int(N80[j, i]), -1.0)); BL.append((-1, -1)); LF and LF.write(f"{j * PER:.3f} -1\n")
            k = k2
        else:
            if CONC:
                td, inf_ = serve(MQ, xq, [(i, 0) for i in range(NC)], "qoe"); l = (td - due) * 1e3
                for i in range(NC): Q.append((q, i, l)); QL.append(inf_[i]); QF and QF.write(f"{due_rel:.3f} {l:.2f}\n")
            else:
                for i in range(NC): qoe_one(i); l = (time.time() - due) * 1e3; Q.append((q, i, l)); QL.append((-1, -1)); QF and QF.write(f"{due_rel:.3f} {l:.2f}\n")
            q += 1; q2 = min(QMAX, max(q, int((time.time() - A.t0) / QPER)))
            for j in range(q, q2):
                for i in range(NC): Q.append((j, i, -1.0)); QL.append((-1, -1)); QF and QF.write(f"{j * QPER:.3f} -1\n")
            q = q2
        if LF: LF.flush()
        if QF: QF.flush()
    if handed:
        json.dump(dict(gen=A.gen, pct=A.pct, B=B, Q=Q, BL=BL, QL=QL, switches=st["nsw"]), open(f"{A.out}.part{A.gen}", "w")); rlog(f"exit gen {A.gen} at_k {k}"); sys.exit(0)
    import glob
    parts = sorted((json.load(open(f)) for f in glob.glob(f"{A.out}.part*")), key=lambda p: p["gen"])
    for p in reversed(parts): B = [tuple(x) for x in p["B"]] + B; Q = [tuple(x) for x in p["Q"]] + Q; BL = [tuple(x) for x in p.get("BL", [(-1, -1)] * len(p["B"]))] + BL; QL = [tuple(x) for x in p.get("QL", [(-1, -1)] * len(p["Q"]))] + QL; st["nsw"] += p["switches"]
    if A.mps: res["mps_hist"] = [(p["gen"], p["pct"], len(p["B"])) for p in parts] + [(A.gen, A.pct, len(B) - sum(len(p["B"]) for p in parts))]
    Ba = np.array(B, float).reshape(-1, 4); Qa = np.array(Q, float).reshape(-1, 3)
    exp_b = int((N80[:KMAX] > 0).sum()); exp_q = QMAX * NC; lb = Ba[:, 3]; ok = lb >= 0; lq = Qa[:, 2]; okq = lq >= 0
    pc = lambda x, p: float(np.percentile(x, p)) if len(x) else None
    res.update(n=int(ok.sum()), n_expected=exp_b, n_logged=len(Ba), p50=pc(lb[ok], 50), p99=pc(lb[ok], 99),
               miss_ratio=float((np.sum(lb[ok] > A.period) + (exp_b - int(ok.sum()))) / max(exp_b, 1)), dropped=int((~ok).sum()),
               req_total=int(Ba[:, 2].sum()), req_expected=int(N80[:KMAX].sum()), batches_per_period_mean=float(len(Ba) / max(KMAX, 1)),
               miss_ratio_per_cell=[float((np.sum((Ba[:, 1] == i) & ok & (lb > A.period)) + np.sum((Ba[:, 1] == i) & ~ok)) / max(int((N80[:KMAX, i] > 0).sum()), 1)) for i in range(NC)],
               qoe=dict(n=int(okq.sum()), n_expected=exp_q, p50=pc(lq[okq], 50), p99=pc(lq[okq], 99), miss_ratio=float((np.sum(lq[okq] > A.qddl) + (exp_q - int(okq.sum()))) / max(exp_q, 1)), ddl_ms=A.qddl))
    if CONC and torch.cuda.is_available():   # 階段 1e：整輪結束時的記憶池水位（RESERVED_MEM_CURRENT／HIGH、USED_MEM_HIGH；HIGH＝整個行程期間的最高值）
        res["mempool"].update(end_reserved_mb=(pool_attr(5) or 0) / 2**20, reserved_high_mb=(pool_attr(6) or 0) / 2**20, used_high_mb=(pool_attr(8) or 0) / 2**20)
    assert len(BL) == len(B) and len(QL) == len(Q), (len(BL), len(B), len(QL), len(Q))
    BLa = np.array(BL, np.int16).reshape(-1, 2); QLa = np.array(QL, np.int16).reshape(-1, 2)
    if CONC and PICK == "layer":
        La = np.array(LL, np.float32).reshape(-1, 1 + 4 * NLAY); res.update(layer=dict(n_layers=NLAY, launches=LRISE[1], rise=LRISE[0], rise_frac=LRISE[0] / max(LRISE[1], 1), level_counts=LLV,
            issue_ms_per_layer_mean=float(La[:, 1 + 2 * NLAY:1 + 3 * NLAY].mean()) if len(La) else None, wall_ms_per_layer_mean=float(La[:, 1 + 3 * NLAY:].mean()) if len(La) else None,
            issue_ms_per_period_mean=float(La[:, 1 + 2 * NLAY:1 + 3 * NLAY].sum(1).mean()) if len(La) else None))
    if CONC: res.update(pick=PICK, rise_after_launch=dict(RISE), rise_after_launch_frac=dict(beam=RISE["beam"] / max(int(ok.sum()), 1), qoe=RISE["qoe"] / max(int(okq.sum()), 1)), launch_level_counts=LVU)
    np.savez_compressed(f"{A.out[:-5] if A.out.endswith('.json') else A.out}_lat.npz", beam=Ba.astype(np.float32), qoe=Qa.astype(np.float32), beam_lv=BLa[:, 0], beam_rise=BLa[:, 1], qoe_lv=QLa[:, 0], qoe_rise=QLa[:, 1], **({"beam_layers": np.array(LL, np.float32).reshape(-1, 1 + 4 * NLAY)} if PICK == "layer" else {}))
else:
    CW = A.chainw == 1 and role == "job"
    if CW:   # P198 chain A
        import zlib as _zl, hashlib as _hl
        _cn, _sep, _ks = A.jid.rpartition("_k"); CHN = _cn if (_sep and _ks.isdigit()) else A.jid; KI = int(_ks) if (_sep and _ks.isdigit()) else 0
        WF = f"{A.ctl}/w_{CHN}.pt"; torch.manual_seed(_zl.crc32(CHN.encode()) & 0x7fffffff)
        def _wsha(sd):
            h = _hl.sha256()
            for _k in sorted(sd):
                _v = sd[_k].detach().reshape(-1)[:4096].cpu().contiguous(); h.update(_k.encode()); h.update(str(tuple(sd[_k].shape)).encode()); h.update(_v.numpy().tobytes())
            return h.hexdigest()[:16]
    m = build(A.model); LSTM = A.model.startswith("lstm"); QOE = A.model == "qoe"
    if CW:
        res.update(chainw=1, chain=CHN, chain_k=KI, loaded_from=None, load_w_ms=None, save_w_ms=None, w_sha_in=None, w_sha=None)
        if A.gen > 0 and os.path.exists(f"/tmp/ck_{A.jid}.pt"): res["loaded_from"] = "resume_ck"   # MPS 重啟續跑：由下面的 ck 還原（已含接續的權重）
        elif KI > 0 and os.path.exists(WF):
            _t = time.time(); _ck = torch.load(WF, map_location="cpu"); res["w_sha_in"] = _wsha(_ck["m"]); m.load_state_dict(_ck["m"])
            if torch.cuda.is_available(): torch.cuda.synchronize()
            res.update(loaded_from=_ck.get("jid"), load_w_ms=(time.time() - _t) * 1e3)
        else: res["loaded_from"] = "init" if KI == 0 else "init_missing_prev"
    B = A.batch if A.batch else 64; mb = A.mb if A.mb else B
    if LSTM: x = torch.randn(B, 30, 2, device=dev); y = torch.randn(B, device=dev); lossf = torch.nn.functional.mse_loss
    elif QOE: x = torch.randn(B, 10, 2, device=dev); y = torch.randn(B, 2, device=dev); lossf = torch.nn.functional.mse_loss
    else: x = torch.randn(B, 2, 64, 64, device=dev); y = torch.randint(0, 64, (B,), device=dev); lossf = beam_cnn.loss_fn
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
    MU = max(1, A.micro); assert mb % MU == 0, f"mb {mb} 不能被 --micro {MU} 整除"; U_ = mb // MU
    def train_step(i):
        chk(); m.train(); opt.zero_grad(set_to_none=True); j = (i * mb) % B
        if MU == 1: l = lossf(m(x[j:j + mb]), y[j:j + mb]); l.backward(); opt.step(); _SM.sync(); return
        for k_ in range(MU):
            a_ = j + k_ * U_; l = lossf(m(x[a_:a_ + U_]), y[a_:a_ + U_]) * (U_ / mb); l.backward()
            if k_ < MU - 1: _SM.sync(); chk()   # P188：步內讓出點
        opt.step(); _SM.sync()
    CK = f"/tmp/ck_{A.jid}.pt"; resumed = role == "job" and A.gen > 0 and os.path.exists(CK)
    for i in range(3 if A.gen > 0 else (0 if LAZY else 15)): train_step(i)   # 暖機：重啟後 3 次（與 w_dynM.py／w_dynG2.py 相同）；--lazy 1 第 0 代不暖機（第一步的初始化算在載入時間裡）
    res.update(mb=mb, batch=B)
    if role == "job":   # 有固定步數的訓練作業：等控制器放行（go 檔）才開始，做完寫 done 檔
        go = f"{A.ctl}/go_{A.jid}"; i = 0; ts = None; t_first = None; rst = f"{A.ctl}/rst_{A.jid}"; pev = []; slept = 0.0; nrst = 0
        if resumed:
            ck = torch.load(CK, map_location=dev); m.load_state_dict(ck["m"]); opt.load_state_dict(ck["opt"]); i = ck["i"]; ts = ck["ts"]; pev = ck["pev"]; slept = ck["slept"]; nrst = ck["nrst"] + 1; t_first = ck.get("tf"); res["load_s"] = ck.get("load_s"); res["load_gen"] = ck.get("load_gen"); res["first_step_ms"] = ck.get("first_step_ms"); del ck
        while not os.path.exists(go) and time.time() - A.t0 < A.dur: time.sleep(0.002)
        if os.path.exists(go):
            ts = ts or (T_GO if LAZY else time.time()); _SM.mark("go")   # 階段 1c：不再把 t_first 歸零（續跑時保留存檔裡第一步的時刻）
            pf = f"{A.ctl}/pause_{A.jid}"; thrf = f"{A.ctl}/thr"; pgf = f"{A.ctl}/prog_{A.jid}"; idle = 0.0; tchk = 0.0; tpg = 0.0; acc = 0.0; QREF = 0.048; nq = 0; ITER = A.thrmode == "iter"; first = resumed
            while i < A.steps and time.time() - A.t0 < A.dur:
                if A.mps and os.path.exists(rst):   # 看管行程要求換百分比：在步的邊界存檔後結束
                    torch.save(dict(m=m.state_dict(), opt=opt.state_dict(), i=i, ts=ts, pev=pev, slept=slept, nrst=nrst, tf=t_first, load_s=res.get("load_s"), load_gen=res.get("load_gen"), first_step_ms=res.get("first_step_ms")), CK + ".tmp"); os.replace(CK + ".tmp", CK); sys.exit(75)
                if os.path.exists(pf):   # 步與步之間暫停：原地等，不釋放記憶體、不損失進度
                    tp = time.time()
                    while os.path.exists(pf) and not (A.mps and os.path.exists(rst)) and time.time() - A.t0 < A.dur: time.sleep(0.002)
                    pev.append((tp - A.t0, time.time() - A.t0)); continue
                t1 = time.time(); r0 = st["rcs"]
                if t_first is None: t_first = t1
                if LAZY and res.get("load_s") is None: res["load_s"] = t1 - T_GO; res["load_gen"] = A.gen   # 只記一次（走第一步的那一代）；第 0 代還沒走第一步就被要求重啟時才由後一代記，且含重啟（重啟代價另由 rlog 計）
                train_step(i); i += 1; t2 = time.time()
                if res.get("first_step_ms") is None and LAZY: res["first_step_ms"] = (t2 - t1) * 1e3
                t2 = time.time(); acc += t2 - t1 - (st["rcs"] - r0)   # 重設停頓不計入運算量（w_dynY.py）
                if first: first = False; rlog(f"resume gen {A.gen} pct {A.pct} step {i}")
                if t2 - tchk > 0.05:
                    tchk = t2
                    try: idle = float(open(thrf).read() or 0) / 1e3
                    except Exception: idle = 0.0
                if t2 - tpg > 0.25:
                    tpg = t2
                    try: open(pgf, "w").write(str(i))
                    except Exception: pass
                if ITER:   # GPUColo 原文字面：每個 iteration（qsteps 步）後休息固定 idle（w_dynG.py）
                    nq += 1
                    if nq >= A.qsteps:
                        nq = 0; acc = 0.0
                        if idle > 0: time.sleep(idle); slept += idle
                elif acc >= QREF:   # w_dynW.py：休息量與累積運算量成正比
                    if idle > 0: z = idle * acc / QREF; time.sleep(z); slept += z
                    acc = 0.0
            res["pauses"] = pev; res["slept_s"] = slept; res["thrmode"] = A.thrmode; res["qsteps"] = A.qsteps
        if CW and i >= A.steps:   # P198：做完→先存權重再記 end／寫 done
            _t = time.time(); _sd = {k_: v_.detach().cpu() for k_, v_ in m.state_dict().items()}
            torch.save(dict(m=_sd, jid=A.jid, chain=CHN, k=KI), WF + ".tmp"); os.replace(WF + ".tmp", WF); res.update(save_w_ms=(time.time() - _t) * 1e3, w_sha=_wsha(_sd))
        te = time.time(); fin = i >= A.steps
        res.update(jid=A.jid, steps=i, steps_target=A.steps, finished=fin, start=(ts - A.t0) if ts else None, end=(te - A.t0) if fin else None, ms_per_step=((te - (t_first or ts)) / i * 1e3) if i else None, restarts=nrst, lazy=LAZY, go_t=(T_GO - A.t0) if T_GO else None)
        if fin: open(f"{A.ctl}/done_{A.jid}", "w").write(str(te - A.t0))
    else:   # --role train：不限步數、跑滿 dur（建表用）
        i = 0
        while time.time() - A.t0 < A.dur: train_step(i); i += 1
        el = time.time() - A.t0; res.update(steps=i, ms_per_step=el / i * 1e3, samples_per_s=i * mb / el)
res["switches"] = st["nsw"]; res["rcfg_ms"] = A.rcfg; res["rcfg_n"] = st["rc"]; res["rcfg_slept_s"] = st["rcs"]; res["rcfg_on"] = bool(RCON)
if st["gaps"]: res.update(gap_p50=float(np.percentile(st["gaps"], 50)), gap_p99=float(np.percentile(st["gaps"], 99)), gap_max=float(max(st["gaps"])))
if EU:   # w_dynEu.py 的紀錄：這個行程是否真的載入了 libsmctrl 包裝函式庫
    try:
        import ctypes
        maps = open("/proc/self/maps").read(); fds = []
        for f_ in os.listdir("/proc/self/fd"):
            try: fds.append(os.readlink(f"/proc/self/fd/{f_}"))
            except OSError: pass
        ge = ctypes.CDLL(None).getenv; ge.restype = ctypes.c_char_p; v_ = ge(b"CUDA_DEVICE_MAX_CONNECTIONS")
        res.update(eu_mode=MD, smc_wrapper_loaded=("/smclib/libcuda.so.1" in maps), smc_memfd=any("memfd:libsmctrl" in x for x in fds), cuda_max_conn=v_.decode() if v_ else None)
    except Exception as e: res["eu_note_err"] = repr(e)
try:   # P159：實際取得的 stream 優先權
    import ctypes as _ct, collections as _co; _a = _ct.c_int(99); _b = _ct.c_int(99); _rr = _SM._lib().cuCtxGetStreamPriorityRange(_ct.byref(_a), _ct.byref(_b))
    res.update(sp_worker="w_v2_sp_mbc.py", sp_env_infprio=_SPP, sp_prio_range=[_a.value, _b.value] if _rr == 0 else f"rc{_rr}", sp_cur_stream_prio=_sprio(torch.cuda.current_stream()))
    if role == "infer": res["sp_inf_stream_prio"] = {str(k): dict(_co.Counter(str(_sprio(x)) for x in v)) for k, v in STR.items()}
except Exception as e: res["sp_err"] = repr(e)
_SM.mark("end"); res["syncmode"] = _SM.summary()
json.dump(res, open(A.out, "w")); print({k: v for k, v in res.items() if k not in ("pauses", "syncmode", "miss_ratio_per_cell")}, flush=True)
