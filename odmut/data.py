"""Görüntü havuzu: YOLO biçimli etiketleri okur, koşul etiketli görüntüler üretir.

Havuzdaki her görüntü bir koşul (clean, low_light, weather, blur), bir şiddet
(0-5) ve bir "küçük nesne" bayrağı taşır (Bölüm 4.2). Üst veri basit bir CSV
dosyasında tutulur, böylece analiz başkaları tarafından tekrarlanabilir.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import numpy as np

from .corruptions import CORRUPTIONS
from .types import Detections, ImageRecord

#: COCO'nun küçük nesne tanımı: alan < 32 x 32 piksel
SMALL_AREA = 32 * 32


def read_yolo_labels(label_path: Path, width: int, height: int) -> Detections:
    """YOLO biçimli (sınıf cx cy w h, normalize) etiket dosyasını xyxy piksele çevirir."""
    if not label_path.exists():
        return Detections.empty()
    rows = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
    if not rows:
        return Detections.empty()
    arr = np.array(rows, dtype=np.float32)
    cls = arr[:, 0].astype(np.int64)
    cx, cy, w, h = arr[:, 1] * width, arr[:, 2] * height, arr[:, 3] * width, arr[:, 4] * height
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return Detections(boxes.astype(np.float32), cls, np.ones(len(cls), np.float32))


def is_small_object_image(gt: Detections, min_fraction: float = 0.5) -> bool:
    """Görüntüdeki nesnelerin en az yarısı küçükse True."""
    if len(gt) == 0:
        return False
    area = (gt.boxes[:, 2] - gt.boxes[:, 0]) * (gt.boxes[:, 3] - gt.boxes[:, 1])
    return float(np.mean(area < SMALL_AREA)) >= min_fraction


class ImagePool:
    """Koşul etiketli görüntü havuzu."""

    def __init__(self, records: list[ImageRecord]):
        self.records = records
        self.by_id = {r.image_id: r for r in records}

    def __len__(self) -> int:
        return len(self.records)

    def ids(self, condition: str | None = None, small: bool | None = None) -> list[str]:
        out = []
        for r in self.records:
            if condition is not None and r.condition != condition:
                continue
            if small is not None and r.small_objects != small:
                continue
            out.append(r.image_id)
        return out

    def load(self, image_id: str) -> np.ndarray:
        img = cv2.imread(self.by_id[image_id].path)  # BGR uint8
        if img is None:
            raise FileNotFoundError(self.by_id[image_id].path)
        return img

    # ------------------------------------------------------------------ kurulum
    @classmethod
    def build(cls, images_dir: Path, labels_dir: Path, out_dir: Path,
              conditions: tuple[str, ...] = ("low_light", "weather", "blur"),
              seed: int = 0) -> "ImagePool":
        """Temiz görüntülerden ve her biri için birer bozulmuş kopyadan havuz kurar.

        Bozulmuş kopyanın şiddeti 1-5 arasından tohumlu rastgele seçilir.
        Bozulmalar kutu konumlarını değiştirmediği için gerçek etiketler aynen
        kullanılır.
        """
        rng = np.random.default_rng(seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        records: list[ImageRecord] = []
        for img_path in sorted(images_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            gt = read_yolo_labels(labels_dir / (img_path.stem + ".txt"), w, h)
            if len(gt) == 0:
                continue  # etiketsiz görüntü skora katkı vermez
            base = img_path.stem
            small = is_small_object_image(gt)
            records.append(ImageRecord(base, base, str(img_path), "clean", 0, small, gt))
            for cond in conditions:
                sev = int(rng.integers(1, 6))
                out_path = out_dir / f"{base}__{cond}.jpg"
                if not out_path.exists():
                    cv2.imwrite(str(out_path), CORRUPTIONS[cond](img, sev, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
                records.append(ImageRecord(f"{base}__{cond}", base, str(out_path), cond, sev, small, gt))
        return cls(records)

    def save_metadata(self, path: Path) -> None:
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["image_id", "base_id", "path", "condition", "severity", "small_objects", "n_objects"])
            for r in self.records:
                wr.writerow([r.image_id, r.base_id, os.path.relpath(r.path), r.condition, r.severity, int(r.small_objects), len(r.gt)])
