"""Run from fast-reid root:  python projects/MSFANet/check_complexity.py
Paper (Table 4): '1-2-3' -> 2.52M params / 0.82 GFLOPs ; '2-2-2' -> 2.25M / 0.94 ; OSNet 2.2M / 0.98.
(GFLOPs in the paper = multiply-adds at 256x128, same convention as fvcore.)"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "projects/MSFANet")
import torch
from fvcore.nn import FlopCountAnalysis
from msfanet import MSFANet

for name, layers in [("1-2-3", (1, 2, 3)), ("2-2-2", (2, 2, 2))]:
    m = MSFANet(layers=layers).eval()
    x = torch.randn(1, 3, 256, 128)
    assert m(x).shape[1] == 512
    p = sum(q.numel() for q in m.parameters()) / 1e6
    fl = FlopCountAnalysis(m, x); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False)
    print(f"{name}: params={p:.2f}M  GFLOPs={fl.total()/1e9:.2f}   out={tuple(m(x).shape)}")
