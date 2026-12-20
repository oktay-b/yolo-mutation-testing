"""Paket genelinde kullanılan veri yapıları."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detections:
    """Bir görüntüdeki kutular.

    boxes   : (N, 4) piksel cinsinden [x1, y1, x2, y2]
    classes : (N,) tam sayı sınıf kimlikleri (COCO, 0-79)
    scores  : (N,) güven skorları; gerçek etiketler için 1.0
    """

    boxes: np.ndarray
    classes: np.ndarray
    scores: np.ndarray

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32))

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    def subset(self, idx) -> "Detections":
        return Detections(self.boxes[idx], self.classes[idx], self.scores[idx])


@dataclass
class ImageRecord:
    """Görüntü havuzundaki bir görüntü ve üst verisi."""

    image_id: str            # örn. "000000000009__fog"
    base_id: str             # bozulmadan önceki COCO görüntü kimliği
    path: str                # diskteki dosya yolu
    condition: str           # clean | low_light | weather | blur
    severity: int            # 0 (temiz) veya 1-5
    small_objects: bool      # nesnelerin çoğu küçük mü (alan < 32x32)
    gt: Detections = field(repr=False, default_factory=Detections.empty)


@dataclass(frozen=True)
class MatchCounts:
    """Bir mutant ile bir görüntü (veya görüntü kümesi) için eşleşme sayıları.

    C : özgün modelin doğru bulduğu ve mutantın da bulduğu nesneler
    L : özgün modelin doğru bulduğu ama mutantın kaçırdığı nesneler
    G : mutantın ne özgün çıktıda ne de gerçek etiketlerde karşılığı olan
        tespitleri (hayalet tespitler)
    """

    C: int = 0
    L: int = 0
    G: int = 0

    def __add__(self, other: "MatchCounts") -> "MatchCounts":
        return MatchCounts(self.C + other.C, self.L + other.L, self.G + other.G)

    @property
    def killed(self) -> bool:
        return (self.L + self.G) > 0

    @property
    def damage(self) -> float:
        """Denklem 2'deki oran: (L + G) / (C + L + G)."""
        total = self.C + self.L + self.G
        return 0.0 if total == 0 else (self.L + self.G) / total
