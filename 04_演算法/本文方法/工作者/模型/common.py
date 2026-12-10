# -*- coding: utf-8 -*-
"""無線家族共用：資料載入與訓練迴圈（在 pod 內由 runner.py 呼叫；torch 2.1 / py3.10）。
印出的標記與 srs2bbox 路徑相同：[mark] loaded_epoch / train_start_epoch / train_end_epoch、[info] train_model done。"""
import time, json, sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_npz(stage):
    d = np.load(f"{stage}/deepmimo/dataset.npz")
    return d["X"], d["beam"], d["pilot_mask"], d["split"]

def loaders(X, y, split, batch, seed=42):
    tr = TensorDataset(torch.from_numpy(X[split == 0]), torch.from_numpy(y[split == 0]))
    va = TensorDataset(torch.from_numpy(X[split == 1]), torch.from_numpy(y[split == 1]))
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(tr, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True, generator=g),
            DataLoader(va, batch_size=batch, shuffle=False, num_workers=2, pin_memory=True), len(tr))

def train(model, loss_fn, train_loader, val_loader, epochs, device, lr=1e-3, weight_decay=1e-5, metric=None, ckpt_path=None, ckpt_every=1, opt_state=None):
    """固定 epochs、AdamW、每 epoch 驗證一次；不早停。ckpt_path 給定時（第三層 checkpoint 約定）：啟動若有檔即載入續跑、每 epoch 存檔；否則與原本完全相同。回傳 history。"""
    import os
    model.to(device); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_state:                                   # 11-01 微調：自基底 checkpoint 帶入 optimizer 狀態（model 權重由 runner 先載）
        try: opt.load_state_dict(opt_state)
        except Exception as e: print(f"[warn] init optimizer state skipped: {e}", flush=True)
    hist = {"train_loss": [], "val_loss": [], "val_metric": []}
    start = 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); hist = ck["hist"]; start = int(ck["epoch"])
        print(f"[mark] resumed_epoch={start} t={time.time():.3f}", flush=True)
    hist["_start"] = start
    for ep in range(start, epochs):
        model.train(); tot = 0.0; n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True); out = model(xb); loss = loss_fn(out, yb); loss.backward(); opt.step()
            tot += loss.item() * len(xb); n += len(xb)
        model.eval(); vt = 0.0; vn = 0; m = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                out = model(xb); vt += loss_fn(out, yb).item() * len(xb); vn += len(xb)
                if metric: m += metric(out, yb) * len(xb)
        hist["train_loss"].append(tot / n); hist["val_loss"].append(vt / vn); hist["val_metric"].append(m / vn if metric else None)
        print(f"[epoch {ep+1}/{epochs}] train {tot/n:.4f} val {vt/vn:.4f}" + (f" metric {m/vn:.4f}" if metric else ""), flush=True)
        print(f"[mark] epoch_end={ep+1} t={time.time():.3f}", flush=True)      # 2026-10-26：進度標記（gandiva 打包成敗判定用）
        if ckpt_path and ((ep + 1) % max(int(ckpt_every), 1) == 0 or ep + 1 == epochs):
            _s = time.time(); torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist, "epoch": ep + 1}, ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)
            try: os.chmod(ckpt_path, 0o666)
            except OSError: pass
            print(f"[mark] ckpt_saved={ep+1} t={time.time():.3f} dt={time.time()-_s:.2f}", flush=True)
    return hist
