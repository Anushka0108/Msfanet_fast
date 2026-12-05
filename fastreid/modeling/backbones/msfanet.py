
import torch
import torch.nn as nn

from fastreid.layers import get_norm
from .build import BACKBONE_REGISTRY


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        groups=1,
        norm="BN",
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

        self.bn = get_norm(norm, out_channels)
        self.activation = (
            nn.LeakyReLU(0.1, inplace=True)
            if activation else nn.Identity()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden_channels = max(1, channels // reduction)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(
            channels, hidden_channels, kernel_size=1
        )

        self.activation = nn.LeakyReLU(0.1, inplace=True)

        self.fc2 = nn.Conv2d(
            hidden_channels, channels, kernel_size=1
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weights = self.pool(x)
        weights = self.fc1(weights)
        weights = self.activation(weights)
        weights = self.fc2(weights)
        weights = self.sigmoid(weights)

        return x * weights


class FABlock(nn.Module):
    def __init__(self, channels, reduction=4, norm="BN"):
        super().__init__()

        hidden_channels = max(1, channels // reduction)

        self.reduce = ConvNormAct(
            channels,
            hidden_channels,
            kernel_size=1,
            norm=norm
        )

        self.depthwise = ConvNormAct(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            norm=norm
        )

        self.se = SEBlock(hidden_channels)

        self.expand = ConvNormAct(
            hidden_channels,
            channels,
            kernel_size=1,
            norm=norm,
            activation=False
        )

    def forward(self, x):
        x = self.reduce(x)
        x = self.depthwise(x)
        x = self.se(x)
        x = self.expand(x)

        return x


class AggregationGate(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden_channels = max(1, channels // reduction)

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
        weights = self.pool(x)
        weights = self.fc1(weights)
        weights = self.relu(weights)
        weights = self.fc2(weights)
        weights = self.sigmoid(weights)

        return weights


class MSFABlock(nn.Module):
    def __init__(self, channels, norm="BN"):
        super().__init__()

        self.branch1 = nn.ModuleList([
            FABlock(channels, norm=norm)
        ])

        self.branch2 = nn.ModuleList([
            FABlock(channels, norm=norm)
            for _ in range(3)
        ])

        self.branch3 = nn.ModuleList([
            FABlock(channels, norm=norm)
            for _ in range(5)
        ])

        self.gate1 = AggregationGate(channels)
        self.gate2 = AggregationGate(channels)

        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        identity = x

        out1 = x
        for block in self.branch1:
            out1 = block(out1)

        out2 = x
        branch2_features = []

        for block in self.branch2:
            out2 = block(out2)
            branch2_features.append(out2)

        out3 = x
        branch3_features = []

        for block in self.branch3:
            out3 = block(out3)
            branch3_features.append(out3)

        fused1 = 0.5 * (
            out1 + branch2_features[0]
        ) * self.gate1(x)

        fused2 = 0.5 * (
            branch2_features[-1] + branch3_features[2]
        ) * self.gate2(x)

        fused3 = branch3_features[-1]

        output = fused1 + fused2 + fused3

        output = output + identity

        return self.activation(output)


class MSFANetBackbone(nn.Module):
    def __init__(self, norm="BN"):
        super().__init__()

        self.output_channels = 512

        self.conv1 = ConvNormAct(
            3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            norm=norm
        )

        self.avgpool = nn.AvgPool2d(
            kernel_size=2,
            stride=2
        )

        self.transition1 = ConvNormAct(
            64,
            256,
            kernel_size=1,
            norm=norm
        )

        self.stage1 = nn.Sequential(
            MSFABlock(256, norm=norm)
        )

        self.transition2 = nn.Sequential(
            nn.AvgPool2d(2, stride=2),
            ConvNormAct(
                256,
                384,
                kernel_size=1,
                norm=norm
            )
        )

        self.stage2 = nn.Sequential(
            MSFABlock(384, norm=norm),
            MSFABlock(384, norm=norm)
        )

        self.transition3 = nn.Sequential(
            nn.AvgPool2d(2, stride=2),
            ConvNormAct(
                384,
                512,
                kernel_size=1,
                norm=norm
            )
        )

        self.stage3 = nn.Sequential(
            MSFABlock(512, norm=norm),
            MSFABlock(512, norm=norm),
            MSFABlock(512, norm=norm)
        )

        self.conv5 = ConvNormAct(
            512,
            512,
            kernel_size=1,
            norm=norm
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="leaky_relu",
                    a=0.1
                )

                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.avgpool(x)

        x = self.transition1(x)
        x = self.stage1(x)

        x = self.transition2(x)
        x = self.stage2(x)

        x = self.transition3(x)
        x = self.stage3(x)

        x = self.conv5(x)

        return x


@BACKBONE_REGISTRY.register()
def build_msfanet_backbone(cfg):
    norm = cfg.MODEL.BACKBONE.NORM

    model = MSFANetBackbone(norm=norm)

    return model
