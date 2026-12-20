"""Eğitim düzeyi hatalar (E1-E4, Tablo 2): gerçek hata vekilleri.

Bu hatalar eğitim verisini veya eğitim ayarlarını değiştirir; hatalı veri
kümesiyle model yeniden eğitilir (Humbatova vd., 2021). Yalnızca mutasyon
skorunun geçerliliğini sınamak için kullanılırlar (H2). Pilot çalışmada eğitim
yapılmaz; işlevler birim testlerle doğrulanır ve 8. dönemde kullanılacaktır.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np


def _read(path: Path) -> np.ndarray:
    rows = [l.split() for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def _write(path: Path, arr: np.ndarray) -> None:
    path.write_text("".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in arr))


def e1_delete_labels(labels: np.ndarray, rng, classes: set[int], ratio: float = 0.5) -> np.ndarray:
    """E1 - Eksik etiketler: seçilen sınıfların kutularının bir kısmını siler."""
    drop = np.array([int(r[0]) in classes and rng.random() < ratio for r in labels], dtype=bool)
    return labels[~drop]


def e2_shift_labels(labels: np.ndarray, rng, max_shift: float = 0.2, max_scale: float = 0.2) -> np.ndarray:
    """E2 - Yanlış etiketler: kutuları kendi boyutlarına oranla kaydırır ve ölçekler."""
    out = labels.copy()
    if len(out) == 0:
        return out
    n = len(out)
    out[:, 1] += rng.uniform(-max_shift, max_shift, n) * out[:, 3]
    out[:, 2] += rng.uniform(-max_shift, max_shift, n) * out[:, 4]
    out[:, 3] *= 1 + rng.uniform(-max_scale, max_scale, n)
    out[:, 4] *= 1 + rng.uniform(-max_scale, max_scale, n)
    out[:, 1:] = np.clip(out[:, 1:], 0.0, 1.0)
    return out


def is_low_light(img_path: Path, threshold: float = 60.0) -> bool:
    """E3 için: ortalama parlaklığı (gri tonlama, 0-255) eşiğin altındaki görüntüler."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    return img is not None and float(img.mean()) < threshold


def e4_hyperparameters(base: dict, kind: str = "lr") -> dict:
    """E4 - Yanlış hiperparametre: öğrenme oranını bozar veya eğitimi erken durdurur."""
    out = dict(base)
    if kind == "lr":
        out["lr0"] = base.get("lr0", 0.01) * 10
    elif kind == "early_stop":
        out["epochs"] = max(1, base.get("epochs", 100) // 5)
    else:
        raise ValueError(kind)
    return out


def make_faulty_dataset(src: Path, dst: Path, fault: str, seed: int, **kw) -> dict:
    """YOLO biçimli bir eğitim kümesinin (images/, labels/) hatalı kopyasını üretir.

    fault: "E1" | "E2" | "E3". Dönüş: değişiklik istatistikleri.
    """
    rng = np.random.default_rng(seed)
    src, dst = Path(src), Path(dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    stats = {"images": 0, "dropped_images": 0, "boxes_before": 0, "boxes_after": 0}
    for img in sorted((src / "images").glob("*.jpg")):
        lab = src / "labels" / (img.stem + ".txt")
        arr = _read(lab)
        if fault == "E3" and is_low_light(img, kw.get("threshold", 60.0)):
            stats["dropped_images"] += 1
            continue
        stats["boxes_before"] += len(arr)
        if fault == "E1":
            arr = e1_delete_labels(arr, rng, set(kw.get("classes", {0})), kw.get("ratio", 0.5))
        elif fault == "E2":
            arr = e2_shift_labels(arr, rng, kw.get("max_shift", 0.2), kw.get("max_scale", 0.2))
        elif fault != "E3":
            raise ValueError(fault)
        stats["boxes_after"] += len(arr)
        shutil.copy2(img, dst / "images" / img.name)
        _write(dst / "labels" / lab.name, arr)
        stats["images"] += 1
    return stats
