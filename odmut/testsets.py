"""Test kümesi stratejileri (Bölüm 4.5, Tablo 3).

Her strateji, görüntü havuzundan ve bir tohumdan n görüntülük bir test kümesi
üretir. Aynı strateji farklı tohumlarla tekrarlanarak bir skor dağılımı elde
edilir.
"""

from __future__ import annotations

import numpy as np

from .types import Detections

#: T-K'nin eşit pay verdiği koşullar
STRATA = ("clean", "small", "low_light", "weather", "blur")


def _stratum_ids(pool, stratum: str, allowed: set[str] | None) -> list[str]:
    if stratum == "clean":
        ids = pool.ids("clean", small=False)
    elif stratum == "small":
        ids = pool.ids("clean", small=True)
    else:
        ids = pool.ids(stratum)
    return [i for i in ids if allowed is None or i in allowed]


def random_clean(pool, n: int, seed: int, allowed: set[str] | None = None) -> list[str]:
    """T-R: temiz görüntülerden düzgün rastgele örnek (tipik test kümesi)."""
    ids = [i for i in pool.ids("clean") if allowed is None or i in allowed]
    return list(np.random.default_rng(seed).choice(ids, size=n, replace=False))


def condition_balanced(pool, n: int, seed: int, allowed: set[str] | None = None) -> list[str]:
    """T-K: her koşuldan (temiz, küçük nesne, düşük ışık, hava, bulanıklık) eşit pay."""
    rng = np.random.default_rng(seed)
    share = [n // len(STRATA) + (1 if k < n % len(STRATA) else 0) for k in range(len(STRATA))]
    out: list[str] = []
    for stratum, k in zip(STRATA, share):
        ids = _stratum_ids(pool, stratum, allowed)
        out += list(rng.choice(ids, size=min(k, len(ids)), replace=False))
    return out


def uncertainty_scores(orig: dict[str, Detections], conf_thr: float = 0.25, band: float = 0.25) -> dict[str, float]:
    """Görüntü başına belirsizlik: eşiğe yakın (conf_thr <= conf < conf_thr + band) tespitlerin oranı.

    Yalnızca özgün modelin çıktısını kullanır; etiket gerektirmez.
    """
    out = {}
    for i, d in orig.items():
        out[i] = 0.0 if len(d) == 0 else float(np.mean(d.scores < conf_thr + band))
    return out


def uncertainty_based(pool, n: int, seed: int, scores: dict[str, float],
                      allowed: set[str] | None = None) -> list[str]:
    """T-B: belirsizliği yüksek görüntüleri belirsizlikle orantılı olasılıkla seçer."""
    ids = [i for i in pool.ids() if allowed is None or i in allowed]
    w = np.array([scores[i] for i in ids]) + 1e-3
    return list(np.random.default_rng(seed).choice(ids, size=n, replace=False, p=w / w.sum()))
