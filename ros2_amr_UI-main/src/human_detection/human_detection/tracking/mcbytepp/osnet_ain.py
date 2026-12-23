"""
OSNet-AIN x1.0 cho ReID (Zhou et al., "Learning Generalisable Omni-Scale Representations for Person
Re-Identification", TPAMI 2021). Chép từ torchreid/models/osnet_ain.py (MIT, Copyright (c) 2018 Kaiyang Zhou),
giữ nguyên tên lớp để nạp được trọng số chính thức, bỏ phần classifier (chỉ dùng khi train).
"""


def build_osnet_ain():
    from torch import nn
    from torch.nn import functional as F

    class ConvLayer(nn.Module):
        def __init__(self, cin, cout, k, stride=1, padding=0, inst=False):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
            self.bn = nn.InstanceNorm2d(cout, affine=True) if inst else nn.BatchNorm2d(cout)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, cin, cout, bn=True):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout) if bn else None

        def forward(self, x):
            x = self.conv(x)
            return self.bn(x) if self.bn is not None else x

    class LightConv3x3(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
            self.bn = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class LightConvStream(nn.Module):
        def __init__(self, c, depth):
            super().__init__()
            self.layers = nn.Sequential(*[LightConv3x3(c, c) for _ in range(depth)])

        def forward(self, x):
            return self.layers(x)

    class ChannelGate(nn.Module):
        def __init__(self, c, reduction=16):
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(c, c // reduction, 1)
            self.relu = nn.ReLU()
            self.fc2 = nn.Conv2d(c // reduction, c, 1)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
            return x * g

    class OSBlock(nn.Module):
        """inin=True: thêm instance norm trong nhánh residual (OSBlockINin của torchreid)."""

        def __init__(self, cin, cout, inin):
            super().__init__()
            mid = cout // 4
            self.conv1 = ConvLayer(cin, mid, 1)
            self.conv2 = nn.ModuleList([LightConvStream(mid, t) for t in range(1, 5)])
            self.gate = ChannelGate(mid)
            self.conv3 = Conv1x1Linear(mid, cout, bn=not inin)
            self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
            self.IN = nn.InstanceNorm2d(cout, affine=True) if inin else None

        def forward(self, x):
            x1 = self.conv1(x)
            x3 = self.conv3(sum(self.gate(stream(x1)) for stream in self.conv2))
            if self.IN is not None:
                x3 = self.IN(x3)
            identity = self.downsample(x) if self.downsample is not None else x
            return F.relu(x3 + identity)

    class OSNetAIN(nn.Module):
        def __init__(self, channels=(64, 256, 384, 512), feature_dim=512):
            super().__init__()
            c0, c1, c2, c3 = channels
            self.conv1 = ConvLayer(3, c0, 7, stride=2, padding=3, inst=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = nn.Sequential(OSBlock(c0, c1, True), OSBlock(c1, c1, True))
            self.pool2 = nn.Sequential(ConvLayer(c1, c1, 1), nn.AvgPool2d(2, stride=2))
            self.conv3 = nn.Sequential(OSBlock(c1, c2, False), OSBlock(c2, c2, True))
            self.pool3 = nn.Sequential(ConvLayer(c2, c2, 1), nn.AvgPool2d(2, stride=2))
            self.conv4 = nn.Sequential(OSBlock(c2, c3, True), OSBlock(c3, c3, False))
            self.conv5 = ConvLayer(c3, c3, 1)
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(nn.Linear(c3, feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU())

        def forward(self, x):
            x = self.pool2(self.conv2(self.maxpool(self.conv1(x))))
            x = self.conv5(self.conv4(self.pool3(self.conv3(x))))
            return self.fc(self.global_avgpool(x).flatten(1))

    return OSNetAIN()
