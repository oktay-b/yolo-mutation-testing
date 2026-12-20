"""İstatistiksel analiz yardımcıları (Bölüm 4.5 ve 4.6)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def kruskal_wallis(groups: dict[str, list[float]]) -> tuple[float, float]:
    """Kruskal-Wallis H testi; (H, p) döndürür. Tüm değerler eşitse p = 1."""
    values = [np.asarray(v, float) for v in groups.values()]
    if np.ptp(np.concatenate(values)) == 0:
        return 0.0, 1.0
    res = stats.kruskal(*values)
    return float(res.statistic), float(res.pvalue)


def vargha_delaney_a12(x, y) -> float:
    """Vargha-Delaney Â12: x'ten rastgele bir değerin y'den büyük olma olasılığı.

    0.5 = fark yok; >= 0.64 orta, >= 0.71 büyük etki (Vargha & Delaney, 2000).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def a12_magnitude(a12: float) -> str:
    d = abs(a12 - 0.5)
    if d < 0.06:
        return "ihmal edilebilir"
    if d < 0.14:
        return "küçük"
    if d < 0.21:
        return "orta"
    return "büyük"


def paired_bootstrap_ci(diffs, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Görüntü başına eşleştirilmiş farkların ortalaması için yüzdelik bootstrap güven aralığı."""
    d = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def spearman(x, y) -> tuple[float, float]:
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def kendall_tau(x, y) -> float:
    t = stats.kendalltau(x, y).statistic
    return 0.0 if np.isnan(t) else float(t)
