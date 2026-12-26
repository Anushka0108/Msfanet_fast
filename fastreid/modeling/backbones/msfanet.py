
import logging

import torch
from torch import nn

from fastreid.layers import get_norm
from .build import BACKBONE_REGISTRY

logger = logging.getLogger(__name__)


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        bn_norm,
        stride=1,
        padding=0,
        groups=1,
        activation=True
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False
        )

        self.bn = get_norm(bn_norm, out_channels)

        self.act = (
            nn.LeakyReLU(0.1, inplace=True)
            if activation else nn.Identity()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.act(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden_channels = max(channels // reduction, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(
            channels, hidden_channels, kernel_size=1
        )

        self.relu = nn.ReLU(inplace=True)

        self.fc2 = nn.Conv2d(
            hidden_channels, channels, kernel_size=1
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weight = self.pool(x)
        weight = self.fc1(weight)
        weight = self.relu(weight)
        weight = self.fc2(weight)
        weight = self.sigmoid(weight)

        return x * weight


class FABlock(nn.Module):
    def __init__(self, channels, bn_norm, reduction=16):
        super().__init__()

        self.pointwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False
        )

        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False
        )

        self.bn = get_norm(bn_norm, channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        self.se = SEBlock(channels, reduction)

    def forward(self, x):
        x = self.pointwise(x)
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.se(x)
        return x

class AggregationGate(nn.Module):
    def __init__(self, channels, num_branches=3, reduction=16):
        super().__init__()

        hidden_channels = max(channels // reduction, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden_channels, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden_channels, num_branches * channels, 1)

    def forward(self, x):
        weight = self.pool(x)
        weight = self.fc1(weight)
        weight = self.relu(weight)
        weight = self.fc2(weight)

        weight = weight.view(
            x.size(0), 3, x.size(1), 1, 1
        )

        return torch.softmax(weight, dim=1)

class MSFABlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        bn_norm,
        reduction=4
    ):
        super().__init__()

        mid_channels = out_channels // reduction

        self.conv1 = ConvBNAct(
            in_channels,
            mid_channels,
            kernel_size=1,
            bn_norm=bn_norm
        )

        self.branch1 = nn.Sequential(
            FABlock(mid_channels, bn_norm)
        )

        self.branch2 = nn.Sequential(
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm)
        )

        self.branch3 = nn.Sequential(
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm),
            FABlock(mid_channels, bn_norm)
        )

        self.gate = AggregationGate(mid_channels, 3)

        self.conv3 = ConvBNAct(
            mid_channels,
            out_channels,
            kernel_size=1,
            bn_norm=bn_norm,
            activation=False
        )

        self.downsample = None

        if in_channels != out_channels:
            self.downsample = ConvBNAct(
                in_channels,
                out_channels,
                kernel_size=1,
                bn_norm=bn_norm,
                activation=False
            )

        self.relu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        identity = x

        x1 = self.conv1(x)

        f1 = self.branch1[0](x1)

        f2 = x1
        f2_mid = None

        for i, block in enumerate(self.branch2):
            f2 = block(f2)
            if i == 0:
                f2_mid = f2

        f3 = x1
        f3_mid = None

        for i, block in enumerate(self.branch3):
            f3 = block(f3)
            if i == 2:
                f3_mid = f3

        fused1 = 0.5 * (f1 + f2_mid)
        fused2 = 0.5 * (f2 + f3_mid)
        fused3 = f3

        weights = self.gate(x1)

        out = (
            weights[:, 0] * fused1 +
            weights[:, 1] * fused2 +
            weights[:, 2] * fused3
        )

        out = self.conv3(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        return self.relu(out + identity)


class MSFANet(nn.Module):
    def __init__(
        self,
        bn_norm,
        layers=(1, 2, 3),
        channels=(256, 384, 512)
    ):
        super().__init__()

        self.conv1 = ConvBNAct(
            3,
            64,
            kernel_size=7,
            bn_norm=bn_norm,
            stride=2,
            padding=3
        )

        self.pool = nn.AvgPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.conv2 = self._make_stage(
            64, channels[0], layers[0], bn_norm,
            reduce_spatial=True
        )

        self.conv3 = self._make_stage(
            channels[0], channels[1], layers[1], bn_norm,
            reduce_spatial=True
        )

        self.conv4 = self._make_stage(
            channels[1], channels[2], layers[2], bn_norm,
            reduce_spatial=False
        )

        self._init_params()

    def _make_stage(
        self,
        in_channels,
        out_channels,
        num_blocks,
        bn_norm,
        reduce_spatial=False
    ):
        blocks = []

        blocks.append(
            MSFABlock(
                in_channels,
                out_channels,
                bn_norm
            )
        )

        for _ in range(1, num_blocks):
            blocks.append(
                MSFABlock(
                    out_channels,
                    out_channels,
                    bn_norm
                )
            )

        if reduce_spatial:
            blocks.append(
                nn.AvgPool2d(kernel_size=2, stride=2)
            )

        return nn.Sequential(*blocks)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="leaky_relu"
                )

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        return x


@BACKBONE_REGISTRY.register()
def build_msfanet_123_backbone(cfg):
    pretrain = cfg.MODEL.BACKBONE.PRETRAIN
    pretrain_path = cfg.MODEL.BACKBONE.PRETRAIN_PATH
    bn_norm = cfg.MODEL.BACKBONE.NORM

    model = MSFANet(
        bn_norm=bn_norm,
        layers=(1, 2, 3),
        channels=(256, 384, 512)
    )

    if pretrain and pretrain_path:
        state_dict = torch.load(
            pretrain_path,
            map_location="cpu"
        )

        if "model" in state_dict:
            state_dict = state_dict["model"]

        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        incompatible = model.load_state_dict(
            state_dict,
            strict=False
        )

        if incompatible.missing_keys:
            logger.info(
                "Missing keys: %s",
                incompatible.missing_keys
            )

        if incompatible.unexpected_keys:
            logger.info(
                "Unexpected keys: %s",
                incompatible.unexpected_keys
            )

    return model
