# encoding: utf-8
"""
MSFANet: Multi-Scale Focusing Attention Network (Huang et al., Appl. Sci. 2021, 11, 2010)
Re-implementation as a fast-reid backbone.

Paper -> code map
  FA block   (Fig. 3a)  : FABlock   = 1x1 conv -> 3x3 depthwise conv -> BN -> LeakyReLU -> SE
  SE block   (Fig. 3b)  : SEBlock   = GAP -> FC(c,c/r) -> LeakyReLU -> FC(c/r,c) -> Sigmoid -> channel-wise mul
  MSFA block (Fig. 4)   : MSFABlock = 1x1 -> 3 branches with 1/3/5 FA blocks (RF 3/7/11)
                          -> cross-branch averaging (Eq. 3) -> Aggregation Gate (OSNet) -> sum (Eq. 2)
                          -> 1x1 conv -> + residual (Eq. 1) -> LeakyReLU
  Backbone   (Fig. 1)   : 7x7 conv(64) -> avg-pool -> stage1 (1 block, 256) -> stage2 (2 blocks, 384)
                          -> stage3 (3 blocks, 512)   ['1-2-3'];  '2-2-2' also available.

Things the paper does NOT specify (my choices, marked ASSUMPTION below):
  * SE reduction ratio r, LeakyReLU slope, AG reduction ratio, bottleneck ratio,
    transition layers between stages, stem stride/pool kernel.
"""
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastreid.modeling.backbones.build import BACKBONE_REGISTRY

logger = logging.getLogger(__name__)

LEAKY_SLOPE = 0.01  # ASSUMPTION: PyTorch default


def _act():
    return nn.LeakyReLU(LEAKY_SLOPE, inplace=True)


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=1, stride=1, padding=0, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding,
                              bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)
        self.act = _act() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation with LeakyReLU (Fig. 3b)."""

    def __init__(self, c, reduction=16):  # ASSUMPTION: r=16 (SENet default)
        super().__init__()
        hidden = max(c // reduction, 1)
        self.fc1 = nn.Linear(c, hidden)
        self.act = nn.LeakyReLU(LEAKY_SLOPE, inplace=True)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x):
        w = x.mean(dim=(2, 3))                      # squeeze  (B, C)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w[:, :, None, None]              # channel-wise multiplication


class FABlock(nn.Module):
    """Focusing Attention block (Fig. 3a): 1x1 conv -> 3x3 depthwise conv -> BN -> LeakyReLU -> SE."""

    def __init__(self, cin, cout, se_reduction=16):
        super().__init__()
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.dw = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.act = _act()
        self.se = SEBlock(cout, se_reduction)

    def forward(self, x):
        return self.se(self.act(self.bn(self.dw(self.pw(x)))))


class AggregationGate(nn.Module):
    """OSNet's unified aggregation gate G (channel-wise gate), shared by all branches."""

    def __init__(self, c, reduction=16):  # ASSUMPTION: same as OSNet
        super().__init__()
        hidden = max(c // reduction, 1)
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x):
        g = x.mean(dim=(2, 3))
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(g), inplace=True)))
        return g[:, :, None, None]


class MSFABlock(nn.Module):
    """Multi-Scale Focusing Attention block (Fig. 4, Eq. 1-3).

    Branches have 1, 3, 5 FA blocks -> receptive fields 3, 7, 11.
    Eq. 3: for t < T :  FA_t <- 0.5 * (FA_t + FA'_{t+1}) , FA'_{t+1} = output of the (2t-1)-th FA
           block of branch t+1.   For t == T the branch output is used as is.
    Each branch is then re-weighted by G (Hadamard product) and branches are summed (Eq. 2).
    """

    def __init__(self, cin, cout, bottleneck_reduction=4,
                 branch_depths=(1, 3, 5), se_reduction=16):
        super().__init__()
        mid = cout // bottleneck_reduction          # ASSUMPTION: OSNet's bottleneck of 4
        self.conv1 = ConvBNAct(cin, mid, 1)
        self.branches = nn.ModuleList(
            [nn.ModuleList([FABlock(mid, mid, se_reduction) for _ in range(d)])
             for d in branch_depths])
        self.gate = AggregationGate(mid)
        self.conv3 = nn.Sequential(nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.downsample = None
        if cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                            nn.BatchNorm2d(cout))
        self.act = _act()
        self.T = len(branch_depths)

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)

        # run every branch and keep every intermediate FA output
        outs = []
        for branch in self.branches:
            h, feats = x1, []
            for fa in branch:
                h = fa(h)
                feats.append(h)
            outs.append(feats)

        fused = []
        for t in range(self.T):                      # 0-based t  (paper's t = t+1)
            f = outs[t][-1]
            if t < self.T - 1:
                # (2*t_paper - 1)-th FA block of branch t_paper+1  ->  index 2*t_paper-2 = 2*t
                f = 0.5 * (f + outs[t + 1][2 * t])
            fused.append(f)

        out = sum(self.gate(f) * f for f in fused)   # Eq. 2 with AG (Hadamard product)
        out = self.conv3(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.act(out + identity)              # Eq. 1 (residual) + LeakyReLU


class Transition(nn.Module):
    """ASSUMPTION: OSNet-style transition (1x1 conv + 2x2 avg-pool) between stages."""

    def __init__(self, c):
        super().__init__()
        self.conv = ConvBNAct(c, c, 1)
        self.pool = nn.AvgPool2d(2, stride=2)

    def forward(self, x):
        return self.pool(self.conv(x))


class MSFANet(nn.Module):
    def __init__(self, layers=(1, 2, 3), channels=(64, 256, 384, 512)):
        super().__init__()
        self.stem = ConvBNAct(3, channels[0], k=7, stride=2, padding=3)
        self.pool = nn.AvgPool2d(3, stride=2, padding=1)   # Fig. 1 "avg_pooling"
        stages = []
        for i, n in enumerate(layers):
            blocks = [MSFABlock(channels[i] if j == 0 else channels[i + 1], channels[i + 1])
                      for j in range(n)]
            if i < len(layers) - 1:
                blocks.append(Transition(channels[i + 1]))
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.feat_dim = channels[-1]
        self._init_params()

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.stages(self.pool(self.stem(x)))      # (B, 512, H/32, W/32) -> head does GAP


def _load_pretrain(model, cfg):
    if not (cfg.MODEL.BACKBONE.PRETRAIN and cfg.MODEL.BACKBONE.PRETRAIN_PATH):
        return
    state = torch.load(cfg.MODEL.BACKBONE.PRETRAIN_PATH, map_location="cpu")
    state = state.get("state_dict", state.get("model", state))
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    logger.info("MSFANet pretrain loaded. missing=%d unexpected=%d", len(missing), len(unexpected))


@BACKBONE_REGISTRY.register()
def build_msfanet_123_backbone(cfg):
    model = MSFANet(layers=(1, 2, 3))
    _load_pretrain(model, cfg)
    return model


@BACKBONE_REGISTRY.register()
def build_msfanet_222_backbone(cfg):
    model = MSFANet(layers=(2, 2, 2))
    _load_pretrain(model, cfg)
    return model
