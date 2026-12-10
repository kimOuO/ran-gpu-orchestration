# -*- coding: utf-8 -*-
"""家族 D：O-RAN SC AIMLFW QoE 範例（aimlfw-dep/samples/qoe/qoe_pipeline_l_release.py）之 PyTorch 版。
輸入 10 步 × [pdcpBytesDl, pdcpBytesUl] → 預測下一步兩值；LSTM(u)×3 + Linear(2)，MSE。Q150 為原廠結構（u=150），其餘只放大單元數。
原廠 batch_size=10、epochs 由請求帶入（指南正式範例 20）；資料見 /stage/qoe/SOURCE.md。"""
import numpy as np, torch, torch.nn as nn
LADDER = {"Q150": 150, "Q300": 300, "Q600": 600, "Q1200": 1200}
BATCH = 10

class QoeLSTM(nn.Module):
    def __init__(self, u, n_feat=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_feat, hidden_size=u, num_layers=3, batch_first=True)   # 3 層、tanh（nn.LSTM 預設）
        self.out = nn.Linear(u, n_feat)
    def forward(self, x):                      # x [B, 10, 2]
        h, _ = self.lstm(x); return self.out(h[:, -1])

def cfg_of(label):
    if label in LADDER: return LADDER[label]
    m = __import__("re").fullmatch(r"Qu(\d+)", label)
    if not m: raise KeyError(label)
    return int(m.group(1))
def build(label): return QoeLSTM(cfg_of(label))
def data(stage, common):
    d = np.load(f"{stage}/qoe/dataset.npz")
    return common.loaders(d["X"], d["y"], d["split"], BATCH)
loss_fn = nn.MSELoss()
def metric(out, y):                            # 原廠 'Accuracy'：|誤差| < 5 的比例
    return ((out - y).abs() < 5).float().mean().item()
