# -*- coding: utf-8 -*-
"""家族 B：DeepMIMO 波束預測 CNN。輸入 [2, 64 ant, 64 sc] 通道影像，輸出 64 類最佳 DFT 波束。
階梯以寬度 w 決定：4 個 conv 區塊 (w, 2w, 4w, 8w)，參數量約 378·w²。"""
import torch, torch.nn as nn
LADDER = {"B11M": 96, "B29M": 160, "B57M": 224, "B117M": 320}
BATCH = 64

class BeamCNN(nn.Module):
    def __init__(self, w, n_cls=64):
        super().__init__()
        def blk(ci, co, s): return nn.Sequential(nn.Conv2d(ci, co, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                                                 nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(2, w, 1), blk(w, 2 * w, 2), blk(2 * w, 4 * w, 2), blk(4 * w, 8 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Linear(8 * w, n_cls)
    def forward(self, x): return self.h(self.f(x))

def width_of(label):
    if label in LADDER: return LADDER[label]
    m = __import__("re").fullmatch(r"Bw(\d+)", label)
    if not m: raise KeyError(label)
    return int(m.group(1))
def build(label): return BeamCNN(width_of(label))
def data(stage, common):
    X, y, _, split = common.load_npz(stage)
    return common.loaders(X, y, split, BATCH)
loss_fn = nn.CrossEntropyLoss()
def metric(out, y): return (out.argmax(1) == y).float().mean().item()
