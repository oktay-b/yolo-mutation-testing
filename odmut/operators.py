"""Mutasyon işleçleri (Bölüm 4.3, Tablo 2).

Model düzeyi işleçler DeepMutation'dan (Ma vd., 2018) uyarlanmıştır. Evrişimli
bir ağda "nöron", bir Conv katmanının bir çıkış kanalıdır (filtre). Ultralytics
Conv modülü = Conv2d (bias yok) + BatchNorm2d + SiLU olduğu için, filtre
düzeyindeki değişiklikler hem evrişim ağırlıklarına hem de BatchNorm
parametrelerine birlikte uygulanır.

Yapılandırma düzeyi işleçler modeli değiştirmez; ön işleme ve son işleme
ayarlarını (RunConfig) değiştirir.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .inference import RunConfig

#: şiddet düzeyi -> etkilenen filtre oranı
FILTER_RATIO = {"low": 0.05, "mid": 0.15, "high": 0.30}
#: Gauss gürültüsü için şiddet -> katman ağırlıklarının std katsayısı
GF_SIGMA = {"low": 0.5, "mid": 1.0, "high": 2.0}


def get_module(root: nn.Module, name: str) -> nn.Module:
    return root.get_submodule(name)


def set_module(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    if isinstance(parent, (nn.ModuleList, nn.Sequential)) and child.isdigit():
        parent[int(child)] = new
    else:
        setattr(parent, child, new)


def _conv_bn(module: nn.Module) -> tuple[nn.Conv2d, nn.BatchNorm2d]:
    """Ultralytics Conv modülünden (conv, bn) çiftini döndürür."""
    conv, bn = getattr(module, "conv", None), getattr(module, "bn", None)
    if not isinstance(conv, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d):
        raise TypeError("Hedef katman Conv2d + BatchNorm2d içeren bir Conv modülü olmalıdır")
    return conv, bn


def _pick_filters(n: int, severity: str, rng: np.random.Generator, min_count: int = 1) -> np.ndarray:
    k = max(min_count, int(round(FILTER_RATIO[severity] * n)))
    return rng.choice(n, size=min(k, n), replace=False)


class MutationOperator(ABC):
    """Tüm işleçlerin ortak arayüzü."""

    code: str = ""          # Tablo 2'deki kod (M1, C1, ...)
    name: str = ""          # kısa ad (GF, WS, ...)
    level: str = "model"    # "model" | "config"
    stochastic: bool = False  # rastgele işleçler için birden çok örnek üretilir

    @abstractmethod
    def describe(self) -> str: ...


class ModelOperator(MutationOperator):
    level = "model"

    @abstractmethod
    def apply(self, net: nn.Module, target: str, severity: str | None, rng: np.random.Generator) -> None:
        """net üzerinde yerinde değişiklik yapar."""


class ConfigOperator(MutationOperator):
    level = "config"

    @abstractmethod
    def configure(self, cfg: RunConfig) -> RunConfig:
        """Değiştirilmiş bir çalıştırma yapılandırması döndürür."""


# ---------------------------------------------------------------- model düzeyi
class GaussianFuzzing(ModelOperator):
    code, name, stochastic = "M1", "GF", True

    def describe(self) -> str:
        return "Seçilen katmanın ağırlıklarının %30'una Gauss gürültüsü ekler"

    @torch.no_grad()
    def apply(self, net, target, severity, rng):
        conv, _ = _conv_bn(get_module(net, target))
        w = conv.weight
        mask = torch.from_numpy(rng.random(w.shape) < 0.30).to(w.device)
        noise = torch.from_numpy(rng.normal(0.0, GF_SIGMA[severity] * float(w.std()), w.shape)).to(w)
        w.add_(noise * mask)


class WeightShuffling(ModelOperator):
    code, name, stochastic = "M2", "WS", True

    def describe(self) -> str:
        return "Seçilen filtrelerin giriş ağırlıklarını kendi içinde karıştırır"

    @torch.no_grad()
    def apply(self, net, target, severity, rng):
        conv, _ = _conv_bn(get_module(net, target))
        for f in _pick_filters(conv.out_channels, severity, rng):
            flat = conv.weight[f].flatten()
            perm = torch.from_numpy(rng.permutation(flat.numel())).to(flat.device)
            conv.weight[f] = flat[perm].view_as(conv.weight[f])


class NeuronEffectBlocking(ModelOperator):
    code, name = "M3", "NEB"

    def describe(self) -> str:
        return "Seçilen filtrelerin çıkışını sıfırlar"

    @torch.no_grad()
    def apply(self, net, target, severity, rng):
        conv, bn = _conv_bn(get_module(net, target))
        idx = torch.as_tensor(_pick_filters(conv.out_channels, severity, rng))
        conv.weight[idx] = 0.0
        bn.weight[idx] = 0.0   # BN çıkışı = 0, SiLU(0) = 0
        bn.bias[idx] = 0.0


class NeuronActivationInverse(ModelOperator):
    code, name = "M4", "NAI"

    def describe(self) -> str:
        return "Seçilen filtrelerin aktivasyon öncesi çıkışının işaretini çevirir"

    @torch.no_grad()
    def apply(self, net, target, severity, rng):
        conv, bn = _conv_bn(get_module(net, target))
        idx = torch.as_tensor(_pick_filters(conv.out_channels, severity, rng))
        # BN(-z) = -BN(z) olması için: w -> -w, running_mean -> -mean, beta -> -beta
        conv.weight[idx] *= -1.0
        bn.running_mean[idx] *= -1.0
        bn.bias[idx] *= -1.0


class NeuronSwitch(ModelOperator):
    code, name = "M5", "NS"

    def describe(self) -> str:
        return "Aynı katmandaki filtre çiftlerinin yerini değiştirir"

    @torch.no_grad()
    def apply(self, net, target, severity, rng):
        conv, bn = _conv_bn(get_module(net, target))
        sel = _pick_filters(conv.out_channels, severity, rng, min_count=2)
        sel = sel[: len(sel) // 2 * 2]
        a, b = torch.as_tensor(sel[0::2]), torch.as_tensor(sel[1::2])
        for t in (conv.weight, bn.weight, bn.bias, bn.running_mean, bn.running_var):
            tmp = t[a].clone()
            t[a] = t[b]
            t[b] = tmp


class BlockSkip(ModelOperator):
    code, name = "M6", "LD"

    def describe(self) -> str:
        return "Bir darboğaz (Bottleneck) bloğunu kimlik işlevi ile değiştirir"

    def apply(self, net, target, severity, rng):
        block = get_module(net, target)
        if type(block).__name__ != "Bottleneck":
            raise TypeError("LD işleci yalnızca Bottleneck bloklarına uygulanır")
        set_module(net, target, nn.Identity())


# --------------------------------------------------------- yapılandırma düzeyi
class ChannelSwap(ConfigOperator):
    code, name = "C1", "RGB2BGR"

    def describe(self):
        return "Renk kanalı sırasını ters verir (RGB/BGR karışıklığı)"

    def configure(self, cfg):
        return replace(cfg, channel_swap=True)


class NormalizationFault(ConfigOperator):
    code, name = "C2", "NORM"

    def __init__(self, mode: str):
        if mode not in ("skip", "double"):
            raise ValueError(mode)
        self.mode = mode
        self.name = f"NORM-{mode}"

    def describe(self):
        return "Piksel normalizasyonunu atlar" if self.mode == "skip" else "Piksel normalizasyonunu iki kez uygular"

    def configure(self, cfg):
        return replace(cfg, norm_mode=self.mode)


class ThresholdShift(ConfigOperator):
    code, name = "C3", "THR"

    def __init__(self, conf: float | None = None, iou: float | None = None):
        self.conf, self.iou = conf, iou
        self.name = f"THR-conf{conf}" if conf is not None else f"THR-nms{iou}"

    def describe(self):
        return f"Güven eşiğini {self.conf} yapar" if self.conf is not None else f"NMS IoU eşiğini {self.iou} yapar"

    def configure(self, cfg):
        return replace(cfg, conf=self.conf if self.conf is not None else cfg.conf,
                       iou=self.iou if self.iou is not None else cfg.iou)


class ResolutionFault(ConfigOperator):
    code, name = "C4", "RES"

    def __init__(self, imgsz: int | None = None, aspect_distort: bool = False):
        self.imgsz, self.aspect_distort = imgsz, aspect_distort
        self.name = "RES-aspect" if aspect_distort else f"RES-{imgsz}"

    def describe(self):
        return ("En-boy oranını korumadan kare girdiye yeniden boyutlandırır" if self.aspect_distort
                else f"Girdi çözünürlüğünü {self.imgsz} piksele düşürür")

    def configure(self, cfg):
        return replace(cfg, imgsz=self.imgsz or cfg.imgsz, aspect_distort=self.aspect_distort)


MODEL_OPERATORS: dict[str, ModelOperator] = {
    op.name: op for op in (GaussianFuzzing(), WeightShuffling(), NeuronEffectBlocking(),
                           NeuronActivationInverse(), NeuronSwitch(), BlockSkip())
}
