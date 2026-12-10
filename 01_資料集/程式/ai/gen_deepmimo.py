# -*- coding: utf-8 -*-
"""由 DeepMIMO v4 場景產生兩個無線家族共用的資料集（在 GPU 主機上跑，不需 torch）。

  場景：city_0_newyork_3p5（3.5 GHz ray-tracing，取 BS 0），BS 8×8 UPA（64 天線）、UE 單天線、OFDM 64 子載波（10 MHz）
  輸出 stage/deepmimo/dataset.npz：
    X      float32 [N, 2, 64, 64]   (real/imag, antenna, subcarrier)，每樣本以 RMS 正規化
    beam   int64   [N]              最佳 DFT 波束（8×8 UPA 的 64 個 Kronecker DFT 波束，對子載波平均增益取 argmax）
    pilot_mask bool [64]            通道估測用：每 4 個子載波 1 個導頻為 True
    split  int8    [N]              0 train / 1 val / 2 test（70/15/15，seed 42）
用法：PYTHONPATH= python3 -I gen_deepmimo.py --n 16000
"""
import sys, os, argparse, time
import numpy as np
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/pylib")
HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, "stage", "deepmimo", "raw", "scenarios")
OUT = os.path.join(HERE, "stage", "deepmimo", "dataset.npz")

ap = argparse.ArgumentParser()
ap.add_argument("--scen", default="city_0_newyork_3p5"); ap.add_argument("--bs", type=int, default=0)
ap.add_argument("--n", type=int, default=16000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ant", type=int, default=8, help="UPA 每邊天線數（ant×ant）"); ap.add_argument("--sc", type=int, default=64)
A = ap.parse_args()

import deepmimo as dm
dm.config.set("scenarios_folder", SC)
t0 = time.time()
ds = dm.load(A.scen)
d = ds[A.bs] if hasattr(ds, "datasets") else ds
print(f"scenario {A.scen} bs={A.bs} users={len(d.rx_pos) if hasattr(d, 'rx_pos') else '?'}  load {time.time()-t0:.0f}s", flush=True)
H = d.compute_channels(bs_antenna={"shape": [A.ant, A.ant]}, ue_antenna={"shape": [1, 1]},
                       ofdm={"subcarriers": A.sc, "selected_subcarriers": np.arange(A.sc), "bandwidth": 10e6}, freq_domain=1)
print("channel", H.shape, H.dtype, f"{time.time()-t0:.0f}s", flush=True)      # [n_users, 1, 64, 64]
H = H[:, 0, :, :]                                                               # [N0, ant, sc]
ok = np.isfinite(H).all(axis=(1, 2)) & (np.abs(H).sum(axis=(1, 2)) > 0)
idx = np.flatnonzero(ok); print(f"有效使用者 {len(idx)}/{len(ok)}")
rng = np.random.default_rng(A.seed); idx = rng.choice(idx, size=min(A.n, len(idx)), replace=False); idx.sort()
H = H[idx]
rms = np.sqrt((np.abs(H) ** 2).mean(axis=(1, 2), keepdims=True)) + 1e-12
Hn = (H / rms).astype(np.complex64)

# DFT 碼本：8×8 UPA → 64 個 Kronecker DFT 波束（天線索引順序需與 DeepMIMO 的 shape [8,8] 展平一致：x 快、y 慢）
n = A.ant
Fx = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n) / np.sqrt(n)
F = np.kron(Fx, Fx)                                                            # [64 ant, 64 beams]
gain = np.abs(np.einsum("nas,ab->nbs", Hn, F.conj())) ** 2                     # [N, beam, sc]
beam = gain.mean(axis=2).argmax(axis=1).astype(np.int64)
X = np.stack([Hn.real, Hn.imag], axis=1).astype(np.float32)                    # [N, 2, ant, sc]
split = np.zeros(len(X), dtype=np.int8)
perm = np.random.default_rng(42).permutation(len(X)); nt, nv = int(0.7 * len(X)), int(0.15 * len(X))
split[perm[nt:nt + nv]] = 1; split[perm[nt + nv:]] = 2
pilot = np.zeros(A.sc, dtype=bool); pilot[::4] = True
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, X=X, beam=beam, pilot_mask=pilot, split=split, user_idx=idx, scen=A.scen, bs=A.bs)
u, c = np.unique(beam, return_counts=True)
print(f"→ {OUT}  X {X.shape} {X.nbytes/1e6:.0f} MB  train/val/test {nt}/{nv}/{len(X)-nt-nv}  波束類別 {len(u)}（最多一類占 {c.max()/len(beam)*100:.1f}%）  {time.time()-t0:.0f}s")
