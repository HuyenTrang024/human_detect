"""
Đặc trưng ngoại hình (ReID) cho McByte++.

Trên robot chạy CPU nên ở đây dùng OSNet của torchreid (Zhou et al., ICCV 2019; https://github.com/KaiyangZhou/deep-person-reid,
MIT), kiến trúc chép nguyên tên lớp để nạp được trọng số chính thức, không cần cài torchreid:

    osnet_x0_25  (0.2 M tham số, nhẹ)  models/osnet_x0_25_msmt17.pth
    osnet_x1_0   (2.2 M tham số, chính xác hơn)    models/osnet_x1_0_msmt17.pth
    osnet_ain_x1_0 (mặc định; instance norm, hợp môi trường khác tập train)   models/osnet_ain_x1_0_msmt17.pth  (osnet_ain.py)
    -> tải ở MODEL_ZOO của torchreid, bảng "MSMT17 (combineall=True)". Xem README của gói.

backend:
    "osnet" : như trên (nạp trọng số bằng torch.load(weights_only=True), không chạy code trong file)
    "hist"  : histogram màu H-S của 3 dải ngang (áo / quần / chân) — không cần trọng số, rất nhẹ, kém hơn OSNet
    "none"  : tắt ReID (chỉ còn ByteTrack + mask)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ======================================================================================= OSNet (torchreid)
def _build_osnet(variant: str):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvLayer(nn.Module):
        def __init__(self, cin, cout, k, stride=1, padding=0, groups=1):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False, groups=groups)
            self.bn = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(ConvLayer):
        def __init__(self, cin, cout, stride=1, groups=1):
            super().__init__(cin, cout, 1, stride=stride, groups=groups)

    class Conv1x1Linear(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(cout)

        def forward(self, x):
            return self.bn(self.conv(x))

    class LightConv3x3(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False, groups=cout)
            self.bn = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        def __init__(self, c, reduction=16):
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(c, c // reduction, kernel_size=1, bias=True, padding=0)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(c // reduction, c, kernel_size=1, bias=True, padding=0)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
            return x * g

    class OSBlock(nn.Module):
        def __init__(self, cin, cout, bottleneck_reduction=4):
            super().__init__()
            mid = cout // bottleneck_reduction
            self.conv1 = Conv1x1(cin, mid)
            self.conv2a = LightConv3x3(mid, mid)
            self.conv2b = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(2)])
            self.conv2c = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(3)])
            self.conv2d = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(4)])
            self.gate = ChannelGate(mid)
            self.conv3 = Conv1x1Linear(mid, cout)
            self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

        def forward(self, x):
            x1 = self.conv1(x)
            x2 = (self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1))
                  + self.gate(self.conv2d(x1)))
            identity = self.downsample(x) if self.downsample is not None else x
            return F.relu(self.conv3(x2) + identity)

    class OSNet(nn.Module):
        def __init__(self, channels, layers=(2, 2, 2), feature_dim=512):
            super().__init__()
            self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = self._make_layer(layers[0], channels[0], channels[1], True)
            self.conv3 = self._make_layer(layers[1], channels[1], channels[2], True)
            self.conv4 = self._make_layer(layers[2], channels[2], channels[3], False)
            self.conv5 = Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(nn.Linear(channels[3], feature_dim), nn.BatchNorm1d(feature_dim),
                                    nn.ReLU(inplace=True))

        @staticmethod
        def _make_layer(n, cin, cout, reduce):
            blocks = [OSBlock(cin, cout)] + [OSBlock(cout, cout) for _ in range(1, n)]
            if reduce:
                blocks.append(nn.Sequential(Conv1x1(cout, cout), nn.AvgPool2d(2, stride=2)))
            return nn.Sequential(*blocks)

        def forward(self, x):
            x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
            return self.fc(self.global_avgpool(x).flatten(1))     # đặc trưng 512 chiều (chế độ eval)

    channels = {"osnet_x0_25": (16, 64, 96, 128), "osnet_x0_5": (32, 128, 192, 256),
                "osnet_x0_75": (48, 192, 288, 384), "osnet_x1_0": (64, 256, 384, 512)}
    if variant not in channels:
        raise ValueError(f"Khong ho tro {variant}; chon: {', '.join(channels)}")
    return OSNet(channels[variant])


def _variant_from_name(path: str) -> str:
    name = Path(path).name
    for v in ("osnet_ain_x1_0", "osnet_x0_25", "osnet_x0_5", "osnet_x0_75", "osnet_x1_0"):
        if name.startswith(v):
            return v
    raise ValueError(f"Khong doan duoc loai OSNet tu ten file {name} (can bat dau bang osnet_x0_25 / osnet_x1_0 ...)")


# ======================================================================================= Embedder
class ReIDEmbedder:
    MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)

    def __init__(self, backend: str = "osnet", weights: Optional[str] = None, device: Optional[str] = None,
                 input_size=(128, 256), half: bool = False):
        self.backend = backend
        self.input_size = tuple(input_size)          # (rộng, cao) như torchreid
        self.model = None
        if backend == "osnet":
            import torch
            if not weights or not Path(weights).is_file():
                raise FileNotFoundError(
                    f"Khong thay trong so ReID '{weights}'. Tai osnet_ain_x1_0 (MSMT17) theo README cua goi, "
                    f"hoac dat reid_backend: hist trong yaml de chay khong can trong so.")
            self.torch = torch
            if device in (None, "", "auto"):
                device = "cuda" if torch.cuda.is_available() else "cpu"
            device = f"cuda:{device}" if str(device).isdigit() else str(device)
            self.device = torch.device(device)
            variant = _variant_from_name(weights)
            if variant.startswith("osnet_ain"):
                from .osnet_ain import build_osnet_ain
                model = build_osnet_ain()
            else:
                model = _build_osnet(variant)
            sd = torch.load(str(weights), map_location="cpu", weights_only=True)
            sd = sd.get("state_dict", sd)
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
            sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}   # lớp phân loại lúc train
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"Trong so ReID khong khop kien truc: thieu {missing[:5]}, thua {unexpected[:5]}")
            model.eval().to(self.device)
            self.half = bool(half) and self.device.type == "cuda"
            if self.half:
                model.half()
            self.model = model
        elif backend not in ("hist", "none"):
            raise ValueError(f"reid_backend '{backend}' khong hop le (osnet | hist | none)")

    @property
    def enabled(self) -> bool:
        return self.backend != "none"

    @staticmethod
    def _clip_boxes(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
        b = np.round(boxes[:, :4]).astype(np.int32)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 1)
        b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 1)
        return b

    def compute(self, img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Đặc trưng đã chuẩn hoá L2 cho từng khung: (N, D)."""
        n = len(boxes)
        if n == 0 or not self.enabled:
            return np.ones((n, 1), dtype=np.float32)
        h, w = img_bgr.shape[:2]
        b = self._clip_boxes(np.asarray(boxes, dtype=float), w, h)
        if self.backend == "hist":
            embs = np.stack([self._hist(img_bgr[y1:y2, x1:x2]) for x1, y1, x2, y2 in b])
        else:
            crops = []
            for x1, y1, x2, y2 in b:
                c = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                c = cv2.resize(c, self.input_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                crops.append(((c - self.MEAN) / self.STD).transpose(2, 0, 1))
            t = self.torch.from_numpy(np.stack(crops)).to(self.device)
            if self.half:
                t = t.half()
            with self.torch.no_grad():
                embs = self.model(t).float().cpu().numpy()
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
        return embs.astype(np.float32)

    @staticmethod
    def _hist(crop: np.ndarray, bins=(12, 6)) -> np.ndarray:
        """Histogram H-S của 3 dải ngang (bỏ 10% mép hai bên để bớt nền), ghép lại."""
        hh, ww = crop.shape[:2]
        mx = int(0.1 * ww)
        crop = crop[:, mx:max(mx + 1, ww - mx)]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        feats = []
        for i in range(3):
            band = hsv[i * hh // 3:max(i * hh // 3 + 1, (i + 1) * hh // 3)]
            hist = cv2.calcHist([band], [0, 1], None, list(bins), [0, 180, 0, 256]).reshape(-1)
            feats.append(np.sqrt(hist / (hist.sum() + 1e-9)))     # Hellinger: cosine của sqrt = Bhattacharyya
        return np.concatenate(feats).astype(np.float32)
