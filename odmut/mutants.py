"""Mutant tanımları ve mutant fabrikası.

Bir mutant *yapılandırması* (config) = işleç + hedef katman + şiddet.
Rastgele işleçlerde (GF, WS) her yapılandırmadan farklı tohumlarla birden çok
*örnek* (instance) üretilir; deterministik işleçlerde tek örnek vardır.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from .inference import Detector, RunConfig
from .operators import (MODEL_OPERATORS, ChannelSwap, ConfigOperator, NormalizationFault, ResolutionFault,
                        ThresholdShift)

#: Pilot hedef katmanları: omurga, boyun ve tespit başlığından birer Conv katmanı
TARGET_CONVS = {"backbone": "model.4.cv2", "neck": "model.15.cv2", "head": "model.22.cv3.0.1"}
#: Blok atlama (LD) için birer Bottleneck bloğu
TARGET_BLOCKS = {"backbone": "model.4.m.1", "neck": "model.15.m.0", "head": "model.21.m.0"}

CONFIG_OPERATORS: dict[str, ConfigOperator] = {
    op.name: op for op in (
        ChannelSwap(), NormalizationFault("skip"), NormalizationFault("double"),
        ThresholdShift(conf=0.45), ThresholdShift(iou=0.90),
        ResolutionFault(imgsz=320), ResolutionFault(aspect_distort=True),
    )
}


@dataclass(frozen=True)
class MutantSpec:
    operator: str            # işleç adı (GF, NEB, RGB2BGR, ...)
    level: str               # model | config
    part: str | None = None  # backbone | neck | head
    target: str | None = None  # modül yolu, ör. "model.4.cv2"
    severity: str | None = None  # low | mid | high
    instance: int = 0

    @property
    def config_id(self) -> str:
        return "__".join(x for x in (self.operator, self.part, self.severity) if x)

    @property
    def mutant_id(self) -> str:
        return f"{self.config_id}__i{self.instance}"

    @property
    def seed(self) -> int:
        """Yapılandırma ve örnekten türetilen kararlı tohum (tekrarlanabilirlik)."""
        return zlib.crc32(self.mutant_id.encode())

    def as_dict(self) -> dict:
        return {"mutant_id": self.mutant_id, "config_id": self.config_id, "operator": self.operator,
                "level": self.level, "part": self.part, "target": self.target, "severity": self.severity,
                "instance": self.instance}


def generate_specs(severities=("low", "mid", "high"), stochastic_severities=("low", "high"),
                   n_instances: int = 5) -> list[MutantSpec]:
    """Pilot mutant havuzunun tüm tanımlarını üretir."""
    specs: list[MutantSpec] = []
    for name, op in MODEL_OPERATORS.items():
        if name == "LD":
            specs += [MutantSpec(name, "model", part, tgt) for part, tgt in TARGET_BLOCKS.items()]
            continue
        sevs = stochastic_severities if op.stochastic else severities
        reps = n_instances if op.stochastic else 1
        for part, tgt in TARGET_CONVS.items():
            for sev in sevs:
                specs += [MutantSpec(name, "model", part, tgt, sev, k) for k in range(reps)]
    specs += [MutantSpec(name, "config") for name in CONFIG_OPERATORS]
    return specs


class MutantFactory:
    """Bir MutantSpec'ten çalıştırılmaya hazır bir Detector üretir."""

    def __init__(self, weights: str, base_cfg: RunConfig = RunConfig(), device: str = "cpu"):
        self.weights, self.base_cfg, self.device = weights, base_cfg, device

    def original(self) -> Detector:
        from ultralytics import YOLO
        return Detector(YOLO(self.weights), self.base_cfg, self.device)

    def build(self, spec: MutantSpec) -> Detector:
        from ultralytics import YOLO
        yolo = YOLO(self.weights)  # her mutant temiz bir kopyadan başlar
        cfg = self.base_cfg
        if spec.level == "model":
            rng = np.random.default_rng(spec.seed)
            MODEL_OPERATORS[spec.operator].apply(yolo.model, spec.target, spec.severity, rng)
        else:
            cfg = CONFIG_OPERATORS[spec.operator].configure(cfg)
        return Detector(yolo, cfg, self.device)
