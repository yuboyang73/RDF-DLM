"""Dataset-free construction of the paper's YOLO12n-RDF-DLM detector."""

from collections import OrderedDict
from copy import deepcopy
from math import log
from pathlib import Path

import yaml
from ultralytics.nn.modules import C3k2, Conv, Detect
from ultralytics.nn.tasks import DetectionModel

import torch
from torch import nn
from torch.nn import functional as F


CONFIG = Path(__file__).resolve().parent / "configs" / "yolo12n-rdf-dlm.yaml"


class P2DetailBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(Conv(128, 64, 1), C3k2(64, 64, n=1, c3k=False, e=0.5))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, p3, p2):
        upsampled = F.interpolate(p3, size=p2.shape[-2:], mode="nearest")
        detail = self.refine(torch.cat((p2, upsampled), dim=1))
        return upsampled + self.scale * detail


def _conv_bn(cin, cout, kernel_size=1, groups=1):
    return nn.Sequential(OrderedDict((
        ("c", nn.Conv2d(cin, cout, kernel_size, padding=kernel_size // 2, groups=groups, bias=False)),
        ("bn", nn.BatchNorm2d(cout)),
    )))


class LargeKernelPerception(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.kernel_groups = channels // 8
        self.cv1 = _conv_bn(channels, hidden)
        self.cv2 = _conv_bn(hidden, hidden, kernel_size=7, groups=hidden)
        self.cv3 = _conv_bn(hidden, hidden)
        self.cv4 = nn.Conv2d(hidden, self.kernel_groups * 9, 1)
        self.norm = nn.GroupNorm(self.kernel_groups, self.kernel_groups * 9)

    def forward(self, x):
        features = self.cv2(self.cv1(x).relu())
        weights = self.cv4(self.cv3(features).relu())
        return self.norm(weights).unflatten(1, (self.kernel_groups, 9))


class DynamicLocalMixing(nn.Module):
    """PyTorch implementation of the large-small convolution in Wang et al. (CVPR 2025)."""

    def __init__(self, channels):
        super().__init__()
        self.lkp = LargeKernelPerception(channels)
        self.bn = nn.BatchNorm2d(channels)
        nn.init.constant_(self.bn.weight, 0.1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        weights = self.lkp(x)
        groups = weights.shape[1]
        patches = F.unfold(x, kernel_size=3, padding=1)
        # The weight bank for channel c is c % groups.
        patches = patches.reshape(batch, channels // groups, groups, 9, height, width)
        mixed = (patches * weights.unsqueeze(1)).sum(dim=3).flatten(1, 2)
        return x + self.bn(mixed)


class P2DetailLSDetect(Detect):
    def forward(self, features):
        p3, p4, p5, p2 = features
        detail = self.p2_branch(p3, p2)
        return super().forward([self.p3_refiner(p3), p4, p5, detail])


def build_model() -> DetectionModel:
    """Construct the paper model with random weights and four detection scales."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    num_classes = config["nc"]
    cls_width = config.pop("classification_width")
    # Detect derives its hidden classification width from nc. The training
    # entry inherited the 80-channel branches from the COCO initialization.
    model = DetectionModel({**config, "nc": cls_width}, ch=3, verbose=False)
    model.yaml["nc"] = num_classes
    model.names = {0: "Deer"}

    head = model.model[-1]
    head.nc = num_classes
    head.no = num_classes + 4 * head.reg_max
    for branch in head.cv3:
        branch[-1] = nn.Conv2d(branch[-1].in_channels, num_classes, 1)
    head.bias_init()

    head.__class__ = P2DetailLSDetect
    head.p2_branch = P2DetailBranch()
    head.cv2.append(deepcopy(head.cv2[0]))
    head.cv3.append(deepcopy(head.cv3[0]))
    with torch.no_grad():
        head.cv3[3][-1].bias.fill_(log(5 / num_classes / (640 / 4) ** 2))
    head.p3_refiner = DynamicLocalMixing(64)
    head.nl = 4
    head.stride = torch.tensor([8.0, 16.0, 32.0, 4.0])
    head.f = [14, 17, 20, 2]
    head.type = type(head).__name__
    head.np = sum(parameter.numel() for parameter in head.parameters())
    model.stride = head.stride
    model.save = sorted(set(model.save + [2]))
    return model
