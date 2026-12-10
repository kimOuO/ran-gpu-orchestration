# yyr_train.py（11-26 新增）：YinYangRAN 可靠度估計器的訓練＋留出資料檢查＋torch／numpy 前向一致性檢查。一支腳本做完。
# 只能在有 torch 的環境執行（主機沒有）：由 yyr_train.sh 在 pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime 容器內、只用 CPU 執行。【到 11-26 為止從未實際執行過】
# 用法：python yyr_train.py <資料.npz> <輸出權重.npz> <輸出檢查.json> [--epochs 2000] [--kappas 0.002,0.01,0.05] [--lr 1e-3] [--threads 2] [--seed 0]
# 步驟：
#   0. 自我檢查：小型合成資料訓練 30 回合，確認訓練迴圈、匯出、numpy 前向都跑得通且兩種前向一致（失敗就立刻結束，不浪費時間）。
#   1. 依時間分塊留出（每 60 秒一塊、每 5 塊留 1 塊；同一段流量時間在所有保留階都不進訓練）：對每個候選 κ 以其餘資料訓練，
#      在留出資料上算最低分位（τ1＝0.005）的 pinball loss，取最小者（原文未給 κ，本文設定：以留出資料挑選）。
#   2. 留一個保留階（預設 32）不進訓練，看估計器在沒看過的份額上內插得如何（只報告，不進閘門）。
#   3. 以全部資料、選定的 κ 訓練最終估計器並匯出；檢查 torch 與 numpy 前向的最大差。
#   4. 寫檢查檔：ok_numeric（兩種前向最大差 < 1e-4）、ok_quality（留出資料上 pinball 不劣於「每階一個常數」基準，且 ε＝0.1、0.01 的錯放率 ≤ 0.05；門檻為本文設定）。
#      chainYYR2／chainYYR3 開頭會讀這個檔：ok_numeric 不過就不跑；ok_quality 不過時 chainYYR3 要 FORCE=1 才跑。
# 結構照原文 Sec. VI：兩層 3×3 卷積（8、4 個濾波器）＋兩層 256 單元全連接＋10 個分位數輸出；全連接吃卷積輸出加動作 a_t；quantile Huber loss（式 9–13）。
# 本文設定：輸入逐格除以訓練資料的標準差（xs）；輸出層偏置初始化為訓練資料的平均可靠度；Adam、學習率 1e-3、全批次 2000 回合；分位數 0.005,0.1,…,0.9。
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yyr, torch
TAUS = yyr.TAUS; MSM = yyr.MSM
KEYS = (("c1.weight", "c1w"), ("c1.bias", "c1b"), ("c2.weight", "c2w"), ("c2.bias", "c2b"), ("f1.weight", "f1w"), ("f1.bias", "f1b"), ("f2.weight", "f2w"), ("f2.bias", "f2b"), ("o.weight", "ow"), ("o.bias", "ob"))

class Net(torch.nn.Module):
    def __init__(s, D):
        super().__init__(); s.c1 = torch.nn.Conv2d(1, 8, 3, padding=1); s.c2 = torch.nn.Conv2d(8, 4, 3, padding=1); s.f1 = torch.nn.Linear(4 * D + 1, 256); s.f2 = torch.nn.Linear(256, 256); s.o = torch.nn.Linear(256, len(TAUS))
    def forward(s, phi, a):   # phi：已除以 xs 的直方圖 (N, D)；a：SM 數／84 (N,)
        x = torch.relu(s.c2(torch.relu(s.c1(phi[:, None, None, :])))).flatten(1); h = torch.relu(s.f2(torch.relu(s.f1(torch.cat([x, a[:, None]], dim=1))))); return s.o(h)

def qhuber(z, q, tau, kappa):   # 式 9–13：各分位的 quantile Huber loss 相加、對樣本取平均
    u = z[:, None] - q; au = u.abs(); hub = torch.where(au <= kappa, 0.5 * u * u, kappa * (au - 0.5 * kappa)); return ((tau - (u < 0).float()).abs() * hub / kappa).sum(dim=1).mean()

def train(X, A, Z, epochs, kappa, lr, seed, tag=""):
    torch.manual_seed(seed); xs = np.maximum(X.std(axis=0), 1e-6); net = Net(X.shape[1])
    with torch.no_grad(): net.o.bias.fill_(float(Z.mean()))
    opt = torch.optim.Adam(net.parameters(), lr=lr); x = torch.tensor(X / xs, dtype=torch.float32); a = torch.tensor(A / MSM, dtype=torch.float32); z = torch.tensor(Z, dtype=torch.float32); tau = torch.tensor(TAUS, dtype=torch.float32); t0 = time.time()
    for ep in range(epochs):
        loss = qhuber(z, net(x, a), tau, kappa); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 500 == 0 or ep == epochs - 1: print(f"  [{tag}] epoch {ep} loss {loss.item():.6f} ({time.time() - t0:.0f} s)", flush=True)
    sd = net.state_dict(); w = {v: sd[k].detach().numpy().copy() for k, v in KEYS}; w["xs"] = xs.astype(np.float64); return net, w

def fwd_diff(net, w, X, A):
    e = yyr.QNetNp(w); Q = np.array([e.all(x, a) for x, a in zip(X, A)])
    with torch.no_grad(): Qt = net(torch.tensor(X / w["xs"], dtype=torch.float32), torch.tensor(A / MSM, dtype=torch.float32)).numpy()
    return float(np.abs(Q - Qt).max()), Q

def opt(name, default): return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

def main():
    ds, outw, outc = sys.argv[1:4]; epochs = opt("--epochs", 2000); lr = opt("--lr", 1e-3); seed = opt("--seed", 0); kappas = [float(k) for k in opt("--kappas", "0.002,0.01,0.05").split(",")]; hold_sm = opt("--holdsm", 32)
    torch.set_num_threads(opt("--threads", 2)); T0 = time.time(); chk = dict(ds=ds, weights=outw, epochs=epochs, lr=lr, kappas=kappas, taus=TAUS, torch=torch.__version__, ok_numeric=False, ok_quality=False)
    try:
        # 0. 自我檢查
        rng = np.random.default_rng(0); Xs = rng.random((200, 5)) * 0.2; As = rng.choice(yyr.SMS, 200).astype(float); Zs = np.clip(0.9 + 0.1 * As / 64 - 0.3 * Xs[:, 4] + 0.01 * rng.normal(size=200), 0, 1)
        n0, w0 = train(Xs, As, Zs, 30, 0.01, lr, 0, "自我檢查"); d0, _ = fwd_diff(n0, w0, Xs, As); print(f"自我檢查：torch 與 numpy 前向最大差 {d0:.2e}", flush=True); assert d0 < 1e-4, "自我檢查：兩種前向不一致"
        d = np.load(ds); X, A, Z, P = d["X"], d["A"], d["Z"], d["P"]; delta = float(d["delta"]); sms = sorted(set(A.astype(int).tolist()))
        print(f"資料 {ds}：樣本 {len(Z)}、保留階 {sms}、平均可靠度 {Z.mean():.4f}、有超時的週期 {np.mean(Z < 1) * 100:.1f}%", flush=True)
        # 1. 時間分塊留出＋挑 κ
        te = yyr.split_blocks(P, delta); tr = ~te; base = {s: float(np.quantile(Z[tr][A[tr] == s], TAUS[0])) for s in sms}; cand = []
        for k in kappas:
            n1, w1 = train(X[tr], A[tr], Z[tr], epochs, k, lr, seed, f"留出 κ={k}"); m = yyr.holdout_metrics(yyr.QNetNp(w1), X[te], A[te], Z[te], base); m["kappa"] = k
            if hasattr(yyr.QNetNp(w1), "all"): Qa = np.array([yyr.QNetNp(w1).all(x, a) for x, a in zip(X[te], A[te])]); m["cover_all"] = {str(t): float(np.mean(Z[te] < Qa[:, i])) for i, t in enumerate(TAUS)}
            cand.append(m); print(f"留出（時間分塊，訓練 {int(tr.sum())}／留出 {int(te.sum())}）κ={k}: τ1 涵蓋率 {m['cover']:.4f}（標稱 0.005）pinball {m['pinball']:.6f} 基準 {m['pinball_base']:.6f}｜" + "｜".join(f"ε={e} 錯放率 {m[f'eps{e}']['false_feasible']}（判達標 {m[f'eps{e}']['n_feasible']} 筆）錯擋率 {m[f'eps{e}']['over_conservative']}（判不達標 {m[f'eps{e}']['n_infeasible']} 筆）" for e in (0.1, 0.01)), flush=True)
        best = min(cand, key=lambda m: m["pinball"]); kappa = best["kappa"]; chk["holdout_time"] = cand; chk["kappa"] = kappa; print(f"選定 κ={kappa}", flush=True)
        # 2. 留一個保留階
        if hold_sm in sms and len(sms) > 2:
            tl = A == hold_sm; n2, w2 = train(X[~tl], A[~tl], Z[~tl], epochs, kappa, lr, seed, f"留階 {hold_sm}"); m2 = yyr.holdout_metrics(yyr.QNetNp(w2), X[tl], A[tl], Z[tl], {hold_sm: float(np.quantile(Z[tl], TAUS[0]))}); chk["holdout_level"] = dict(m2, sm=hold_sm)
            print(f"留階（SM {hold_sm} 不進訓練，{int(tl.sum())} 筆）：τ1 涵蓋率 {m2['cover']:.4f} pinball {m2['pinball']:.6f}（該階自己的常數分位 {m2['pinball_base']:.6f}，這是看過答案的下界參考）｜" + "｜".join(f"ε={e} 錯放率 {m2[f'eps{e}']['false_feasible']} 錯擋率 {m2[f'eps{e}']['over_conservative']}" for e in (0.1, 0.01)), flush=True)
        # 3. 最終估計器
        net, w = train(X, A, Z, epochs, kappa, lr, seed, "最終"); diff, Q = fwd_diff(net, w, X, A); chk["fwd_max_diff"] = diff; chk["train_cover"] = {str(t): float(np.mean(Z < Q[:, i])) for i, t in enumerate(TAUS)}
        np.savez(outw, **w, kappa=kappa, epochs=epochs, taus=np.array(TAUS), edges=d["edges"], delta=delta, nref=float(d["nref"]) if "nref" in d.files else -1.0)
        print(f"最終估計器：torch 與 numpy 前向最大差 {diff:.2e}；訓練資料上各分位的涵蓋率（應接近標稱值）{ {t: round(v, 3) for t, v in chk['train_cover'].items()} }", flush=True)
        # 4. 閘門
        ff = [best[f"eps{e}"]["false_feasible"] for e in (0.1, 0.01)]; chk["ok_numeric"] = bool(diff < 1e-4 and d0 < 1e-4)
        chk["ok_quality"] = bool(best["pinball"] <= best["pinball_base"] * 1.0001 and all(f is None or f <= 0.05 for f in ff)); chk["quality_note"] = f"留出 pinball {best['pinball']:.6f} 對基準 {best['pinball_base']:.6f}；錯放率 ε=0.1 {ff[0]}、ε=0.01 {ff[1]}（門檻 0.05，本文設定）"
    except Exception as e:
        import traceback; traceback.print_exc(); chk["error"] = repr(e)
    chk["seconds"] = time.time() - T0; json.dump(chk, open(outc, "w"), indent=1, default=float)
    print(f"YYRTRAIN {os.path.basename(outw)} ok_numeric={chk['ok_numeric']} ok_quality={chk['ok_quality']} κ={chk.get('kappa')} {chk.get('quality_note', chk.get('error', ''))} 用時 {chk['seconds']:.0f} s", flush=True)
    return 0 if chk["ok_numeric"] else 3

if __name__ == "__main__": sys.exit(main())
