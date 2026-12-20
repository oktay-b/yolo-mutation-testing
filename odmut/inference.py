"""Dedektör sarmalayıcı ve çıktı önbelleği.

Çerçevenin maliyet fikri (Bölüm 4.1): özgün model ve tüm mutantlar ortak
görüntü havuzunda yalnızca BİR KEZ çalıştırılır; tespitler önbelleğe yazılır.
Sonra herhangi bir test kümesinin skoru modeli yeniden çalıştırmadan,
önbellekten hesaplanır.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from .types import Detections


def default_device() -> str:
    """Varsa NVIDIA GPU (cuda), yoksa Apple GPU (mps), o da yoksa işlemci (cpu)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class RunConfig:
    """Modelin çevresindeki ön işleme / son işleme ayarları."""

    imgsz: int = 640
    conf: float = 0.25          # güven eşiği (Ultralytics varsayılanı)
    iou: float = 0.70           # NMS IoU eşiği (Ultralytics varsayılanı)
    channel_swap: bool = False  # C1: RGB/BGR karışıklığı
    norm_mode: str = "normal"   # C2: normal | skip | double
    aspect_distort: bool = False  # C4: en-boy oranını bozan yeniden boyutlandırma


class Detector:
    """Bir Ultralytics YOLO modelini bir RunConfig ile çalıştırır."""

    def __init__(self, yolo, cfg: RunConfig = RunConfig(), device: str = "cpu", batch: int = 8):
        self.yolo, self.cfg, self.device, self.batch = yolo, cfg, device, batch
        self._hook = None
        if cfg.norm_mode != "normal":
            # Ultralytics girdiyi 255'e böler. Ağın girişindeki bir ön kanca:
            #   skip   -> x * 255  (normalizasyon hiç yapılmamış gibi)
            #   double -> x / 255  (normalizasyon iki kez yapılmış gibi)
            factor = 255.0 if cfg.norm_mode == "skip" else 1.0 / 255.0
            self._hook = yolo.model.register_forward_pre_hook(
                lambda _m, args: (args[0] * factor, *args[1:]))

    def close(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def _prepare(self, img: np.ndarray) -> np.ndarray:
        if self.cfg.channel_swap:
            img = np.ascontiguousarray(img[..., ::-1])
        if self.cfg.aspect_distort:
            size = (self.cfg.imgsz, self.cfg.imgsz)
            img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        return img

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        prepared = [self._prepare(im) for im in images]
        results = self.yolo.predict(prepared, imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                    iou=self.cfg.iou, device=self.device, batch=self.batch,
                                    verbose=False)
        out = []
        for im, res in zip(images, results):
            b = res.boxes
            boxes = b.xyxy.cpu().numpy().astype(np.float32)
            if self.cfg.aspect_distort and len(boxes):
                h, w = im.shape[:2]
                boxes *= np.array([w, h, w, h], np.float32) / self.cfg.imgsz
            classes = b.cls.cpu().numpy().astype(np.int64)
            scores = b.conf.cpu().numpy().astype(np.float32)
            out.append(Detections(boxes, classes, scores))
        return out


class OutputCache:
    """Model kimliği -> {görüntü kimliği -> Detections} önbelleği (diskte CSV)."""

    COLUMNS = ["image_id", "x1", "y1", "x2", "y2", "cls", "conf"]

    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "dets").mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / "models.json"
        self.registry: dict[str, dict] = json.loads(self.registry_path.read_text()) if self.registry_path.exists() else {}
        self._mem: dict[str, dict[str, Detections]] = {}

    def has(self, model_id: str) -> bool:
        return (self.root / "dets" / f"{model_id}.csv.gz").exists()

    def put(self, model_id: str, meta: dict, dets: dict[str, Detections]) -> None:
        rows = []
        for image_id, d in dets.items():
            for box, c, s in zip(d.boxes, d.classes, d.scores):
                rows.append((image_id, *map(float, box), int(c), float(s)))
        pd.DataFrame(rows, columns=self.COLUMNS).to_csv(self.root / "dets" / f"{model_id}.csv.gz", index=False)
        self.registry[model_id] = meta
        self.registry_path.write_text(json.dumps(self.registry, indent=1, ensure_ascii=False))
        self._mem[model_id] = dets

    def get(self, model_id: str, image_ids: Iterable[str]) -> dict[str, Detections]:
        if model_id not in self._mem:
            df = pd.read_csv(self.root / "dets" / f"{model_id}.csv.gz", dtype={"image_id": str})
            table: dict[str, Detections] = {}
            for image_id, g in df.groupby("image_id", sort=False):
                table[image_id] = Detections(g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                                             g["cls"].to_numpy(np.int64), g["conf"].to_numpy(np.float32))
            self._mem[model_id] = table
        table = self._mem[model_id]
        return {i: table.get(i, Detections.empty()) for i in image_ids}


def run_to_cache(cache: OutputCache, model_id: str, meta: dict, detector: Detector, pool,
                 image_ids: list[str], chunk: int = 32) -> None:
    """Bir modeli tüm havuzda çalıştırıp sonucu önbelleğe yazar (zaten varsa atlar)."""
    if cache.has(model_id):
        return
    dets: dict[str, Detections] = {}
    for start in range(0, len(image_ids), chunk):
        ids = image_ids[start:start + chunk]
        for i, d in zip(ids, detector.predict([pool.load(i) for i in ids])):
            dets[i] = d
    cache.put(model_id, {**meta, "run_config": asdict(detector.cfg)}, dets)


def release_memory() -> None:
    """Modeller arasında GPU belleğini boşaltır (8 GB'lık Apple M2'de MPS bellek taşmasını önler)."""
    import gc

    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
