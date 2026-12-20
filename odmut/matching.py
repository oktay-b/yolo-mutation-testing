"""IoU hesabı, açgözlü eşleştirme ve C / L / G sayımları (Bölüm 4.4)."""

from __future__ import annotations

import numpy as np

from .types import Detections, MatchCounts


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(Na, 4) ve (Nb, 4) xyxy kutular arasındaki (Na, Nb) IoU matrisi."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float32)


def greedy_match(pred: Detections, ref: Detections, iou_thr: float = 0.5) -> dict[int, int]:
    """Tahminleri referans kutulara bire bir eşler.

    Tahminler güven skoruna göre azalan sırada işlenir. Her tahmin, aynı
    sınıftaki ve IoU >= iou_thr olan, henüz eşleşmemiş referanslardan IoU'su en
    yüksek olanı alır (COCO değerlendirmesindeki kural).

    Dönüş: {tahmin_indeksi: referans_indeksi}
    """
    if len(pred) == 0 or len(ref) == 0:
        return {}
    iou = box_iou(pred.boxes, ref.boxes)
    same_cls = pred.classes[:, None] == ref.classes[None, :]
    iou = np.where(same_cls, iou, 0.0)
    order = np.argsort(-pred.scores, kind="stable")
    taken = np.zeros(len(ref), dtype=bool)
    pairs: dict[int, int] = {}
    for i in order:
        cand = np.where(~taken, iou[i], 0.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            pairs[int(i)] = j
            taken[j] = True
    return pairs


def correct_objects(orig: Detections, gt: Detections, iou_thr: float = 0.5) -> set[int]:
    """Özgün modelin doğru bulduğu gerçek nesnelerin indeksleri."""
    return set(greedy_match(orig, gt, iou_thr).values())


def compare(gt: Detections, orig: Detections, mut: Detections, iou_thr: float = 0.5,
            orig_correct: set[int] | None = None) -> MatchCounts:
    """Tek bir görüntü için mutantın C, L ve G sayılarını hesaplar.

    1. K: özgün modelin doğru bulduğu gerçek nesneler.
    2. Mutant tespitleri gerçek etiketlerle eşlenir. K içindeki eşleşenler C'ye,
       eşleşmeyenler L'ye gider.
    3. Gerçek etiketle eşleşmeyen mutant tespitleri özgün tespitlerle eşlenir.
       Hâlâ eşleşmeyenler hayalet tespittir (G).
    """
    K = orig_correct if orig_correct is not None else correct_objects(orig, gt, iou_thr)
    mut_to_gt = greedy_match(mut, gt, iou_thr)
    found = set(mut_to_gt.values())
    C = len(K & found)
    L = len(K - found)

    rest = np.array([i for i in range(len(mut)) if i not in mut_to_gt], dtype=np.int64)
    if len(rest) == 0:
        return MatchCounts(C, L, 0)
    leftover = mut.subset(rest)
    G = len(leftover) - len(greedy_match(leftover, orig, iou_thr))
    return MatchCounts(C, L, G)
