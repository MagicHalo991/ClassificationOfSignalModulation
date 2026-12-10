"""Модели классификации модуляции (описание — docs/models.md).

Одна и та же основа ResNet для всех: двумерная для изображений 64x64 и одномерная
для исходных I/Q-отсчётов (эталон). Объединённая модель — несколько двумерных
основ с общей головой.
"""

import torch
import torch.nn as nn

from source import config


class BasicBlock(nn.Module):
    """Остаточный блок: две свёртки с BatchNorm и ReLU плюс обходная связь."""

    def __init__(self, c_in, c_out, stride, dims=2, kernel=3):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv1d
        bn = nn.BatchNorm2d if dims == 2 else nn.BatchNorm1d
        pad = kernel // 2
        self.conv1 = conv(c_in, c_out, kernel, stride, pad, bias=False)
        self.bn1 = bn(c_out)
        self.conv2 = conv(c_out, c_out, kernel, 1, pad, bias=False)
        self.bn2 = bn(c_out)
        self.relu = nn.ReLU(inplace=True)
        if stride == 1 and c_in == c_out:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(conv(c_in, c_out, 1, stride, bias=False), bn(c_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class Backbone(nn.Module):
    """ResNet: начальная свёртка без уменьшения, 4 стадии по 2 блока, глобальное усреднение.

    dims=2: вход (C, 64, 64), свёртки 3x3; dims=1: вход (C, L), свёртки длины kernel.
    Выход — вектор длины widths[-1].
    """

    def __init__(self, in_channels, dims=2, widths=None, kernel=None):
        super().__init__()
        widths = config.WIDTHS if widths is None else widths
        kernel = (3 if dims == 2 else config.IQ_KERNEL) if kernel is None else kernel
        conv = nn.Conv2d if dims == 2 else nn.Conv1d
        bn = nn.BatchNorm2d if dims == 2 else nn.BatchNorm1d
        pool = nn.AdaptiveAvgPool2d(1) if dims == 2 else nn.AdaptiveAvgPool1d(1)
        layers = [conv(in_channels, widths[0], kernel, 1, kernel // 2, bias=False),
                  bn(widths[0]), nn.ReLU(inplace=True)]
        prev = widths[0]
        for i, w in enumerate(widths):
            layers += [BasicBlock(prev, w, 1 if i == 0 else 2, dims, kernel), BasicBlock(w, w, 1, dims, kernel)]
            prev = w
        layers += [pool, nn.Flatten()]
        self.body = nn.Sequential(*layers)
        self.out_features = prev
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        # последний BatchNorm каждого блока — нулями: блок сначала работает как тождественный
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward(self, x):
        return self.body(x)


class SingleNet(nn.Module):
    """Основа + голова (Dropout -> Linear на NUM_CLASSES)."""

    def __init__(self, in_channels, dims=2):
        super().__init__()
        self.backbone = Backbone(in_channels, dims)
        self.head = nn.Sequential(nn.Dropout(config.DROPOUT),
                                  nn.Linear(self.backbone.out_features, config.NUM_CLASSES))

    def forward(self, x):
        return self.head(self.backbone(x))


class FusionNet(nn.Module):
    """Позднее объединение: у каждого представления своя основа, признаки склеиваются.

    Вход — кортеж тензоров в порядке branches.
    """

    def __init__(self, branches):
        super().__init__()
        self.branches = tuple(branches)
        self.backbones = nn.ModuleDict(
            {b: Backbone(len(config.MODEL_INPUTS[b])) for b in self.branches})
        width = sum(m.out_features for m in self.backbones.values())
        self.head = nn.Sequential(nn.Dropout(config.DROPOUT), nn.Linear(width, config.NUM_CLASSES))

    def forward(self, xs):
        feats = [self.backbones[b](x) for b, x in zip(self.branches, xs)]
        return self.head(torch.cat(feats, dim=1))


def build_model(name):
    """Модель по имени из config.ALL_MODELS."""
    if name == config.IQ_MODEL:
        return SingleNet(2, dims=1)
    if name == "fusion":
        return FusionNet(config.FUSION_BRANCHES)
    if name in config.MODEL_INPUTS:
        return SingleNet(len(config.MODEL_INPUTS[name]))
    raise ValueError(f"неизвестная модель {name!r}; есть {config.ALL_MODELS}")
