"""Sentetik bozulmalar (Hendrycks & Dietterich, 2019; Michaelis vd., 2019).

Her işlev BGR uint8 bir görüntü, 1-5 arası bir şiddet ve bir rastgele sayı
üreteci alır ve aynı boyutta BGR uint8 bir görüntü döndürür. Yalnızca NumPy ve
OpenCV kullanılır; tam deneylerde aynı arayüzle imagecorruptions veya
Albumentations kullanılabilir.
"""

from __future__ import annotations

import cv2
import numpy as np


def _check(severity: int) -> int:
    if not 1 <= severity <= 5:
        raise ValueError("severity 1 ile 5 arasında olmalıdır")
    return severity - 1


def low_light(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Düşük ışık: parlaklığı gama ile düşürür ve sensör gürültüsü ekler."""
    s = _check(severity)
    gain = [0.60, 0.45, 0.32, 0.22, 0.15][s]
    gamma = [1.2, 1.4, 1.6, 1.8, 2.0][s]
    noise_sigma = [2.0, 4.0, 6.0, 8.0, 10.0][s]
    x = img.astype(np.float32) / 255.0
    x = gain * np.power(x, gamma)
    x = x * 255.0 + rng.normal(0.0, noise_sigma, size=x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def fog(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Hava koşulu (sis): düzgün olmayan beyaz bir pus katmanı ile karıştırır."""
    s = _check(severity)
    alpha = [0.25, 0.35, 0.45, 0.55, 0.65][s]
    h, w = img.shape[:2]
    coarse = rng.random((max(2, h // 64), max(2, w // 64))).astype(np.float32)
    mask = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(h, w) / 30)
    mask = (0.6 + 0.4 * (mask - mask.min()) / (np.ptp(mask) + 1e-6))[..., None]
    x = img.astype(np.float32)
    x = x * (1 - alpha * mask) + 230.0 * alpha * mask
    x = cv2.GaussianBlur(x, (0, 0), sigmaX=0.5 + s * 0.3)
    return np.clip(x, 0, 255).astype(np.uint8)


def motion_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Bulanıklık: rastgele açılı doğrusal hareket bulanıklığı çekirdeği."""
    s = _check(severity)
    k = [5, 9, 13, 17, 23][s]
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


#: koşul adı -> bozulma işlevi
CORRUPTIONS = {
    "low_light": low_light,
    "weather": fog,
    "blur": motion_blur,
}
