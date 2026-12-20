"""Mutasyon skorları ve öldürme kararı (Bölüm 4.4, Denklem 1 ve 2).

CountMatrix, önbellekteki tespitlerden her (mutant, görüntü) çifti için C, L, G
sayılarını BİR KEZ hesaplar. Herhangi bir test kümesinin skoru, bu matrisin
ilgili sütunlarını toplamaktan ibarettir; modeller yeniden çalıştırılmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .matching import compare, correct_objects


@dataclass
class CountMatrix:
    mutant_ids: list[str]
    config_ids: list[str]      # mutant_ids ile aynı sırada
    stochastic: np.ndarray     # (M,) bool
    image_ids: list[str]
    C: np.ndarray              # (M, N) int
    L: np.ndarray
    G: np.ndarray

    def __post_init__(self):
        self.col = {i: k for k, i in enumerate(self.image_ids)}

    # ----------------------------------------------------------------- kurulum
    @classmethod
    def from_cache(cls, cache, pool, original_id: str, mutant_meta: list[dict], image_ids: list[str],
                   iou_thr: float = 0.5) -> "CountMatrix":
        orig = cache.get(original_id, image_ids)
        gts = {i: pool.by_id[i].gt for i in image_ids}
        K = {i: correct_objects(orig[i], gts[i], iou_thr) for i in image_ids}
        M, N = len(mutant_meta), len(image_ids)
        C, L, G = (np.zeros((M, N), np.int32) for _ in range(3))
        for m, meta in enumerate(mutant_meta):
            dets = cache.get(meta["mutant_id"], image_ids)
            for n, i in enumerate(image_ids):
                c = compare(gts[i], orig[i], dets[i], iou_thr, orig_correct=K[i])
                C[m, n], L[m, n], G[m, n] = c.C, c.L, c.G
        return cls([m["mutant_id"] for m in mutant_meta], [m["config_id"] for m in mutant_meta],
                   np.array([m["stochastic"] for m in mutant_meta]), list(image_ids), C, L, G)

    def to_frame(self) -> pd.DataFrame:
        m_idx, n_idx = np.meshgrid(np.arange(len(self.mutant_ids)), np.arange(len(self.image_ids)), indexing="ij")
        return pd.DataFrame({"mutant_id": np.array(self.mutant_ids)[m_idx.ravel()],
                             "image_id": np.array(self.image_ids)[n_idx.ravel()],
                             "C": self.C.ravel(), "L": self.L.ravel(), "G": self.G.ravel()})

    # ------------------------------------------------------------ yardımcılar
    def columns(self, image_ids) -> np.ndarray:
        return np.fromiter((self.col[i] for i in image_ids), dtype=np.int64)

    def rows(self, mutant_subset=None) -> np.ndarray:
        if mutant_subset is None:
            return np.arange(len(self.mutant_ids))
        return np.asarray(mutant_subset, dtype=np.int64)

    def configs(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """Yapılandırma kimliği -> o yapılandırmanın örneklerinin satır indeksleri."""
        groups: dict[str, list[int]] = {}
        for r in rows:
            groups.setdefault(self.config_ids[r], []).append(int(r))
        return {k: np.array(v) for k, v in groups.items()}

    def damage(self, image_ids, mutant_subset=None) -> np.ndarray:
        """Her mutant örneği için (sum L + sum G) / (sum C + sum L + sum G)."""
        cols, rows = self.columns(image_ids), self.rows(mutant_subset)
        c = self.C[np.ix_(rows, cols)].sum(1)
        lg = self.L[np.ix_(rows, cols)].sum(1) + self.G[np.ix_(rows, cols)].sum(1)
        tot = c + lg
        return np.divide(lg, tot, out=np.zeros(len(rows), float), where=tot > 0)

    def instance_killed(self, image_ids, mutant_subset=None) -> np.ndarray:
        """Görüntü düzeyi: en az bir görüntüde L > 0 veya G > 0 ise örnek öldürülmüştür."""
        cols, rows = self.columns(image_ids), self.rows(mutant_subset)
        lg = self.L[np.ix_(rows, cols)] + self.G[np.ix_(rows, cols)]
        return (lg > 0).any(axis=1)


def ms_img(cm: CountMatrix, image_ids, mutant_subset=None, alpha: float = 0.05) -> float:
    """Denklem 1: MS_img(T) = |Q(T)| / |M| (yapılandırma düzeyinde).

    Deterministik bir yapılandırma, tek örneği öldürülmüşse öldürülmüştür.
    Rastgele bir yapılandırma için tek örneklemli, tek yönlü binom testi
    uygulanır (H0: p = 0.5); p < alpha ise yapılandırma öldürülmüştür
    (Jahangirova & Tonella, 2020). Not: n = 5 örnekte bu, beş örneğin beşinin
    de öldürülmesini gerektirir (en küçük p = 0.031).
    """
    rows = cm.rows(mutant_subset)
    killed_inst = dict(zip(rows.tolist(), cm.instance_killed(image_ids, rows)))
    groups = cm.configs(rows)
    killed = 0
    for cfg_rows in groups.values():
        k = int(sum(killed_inst[r] for r in cfg_rows))
        if cm.stochastic[cfg_rows[0]]:
            killed += binomtest(k, len(cfg_rows), 0.5, alternative="greater").pvalue < alpha
        else:
            killed += k > 0
    return killed / max(len(groups), 1)


def ms_obj(cm: CountMatrix, image_ids, mutant_subset=None) -> float:
    """Denklem 2: MS_obj(T) = (1/|M|) * sum_m (|L_m| + |G_m|) / (|C_m| + |L_m| + |G_m|).

    Rastgele işleçlerde önce aynı yapılandırmanın örnekleri ortalanır, sonra
    yapılandırmalar üzerinden ortalama alınır.
    """
    rows = cm.rows(mutant_subset)
    dmg = dict(zip(rows.tolist(), cm.damage(image_ids, rows)))
    per_cfg = [np.mean([dmg[r] for r in cfg_rows]) for cfg_rows in cm.configs(rows).values()]
    return float(np.mean(per_cfg)) if per_cfg else 0.0


def surviving_configs(cm: CountMatrix, image_ids) -> list[str]:
    """Test kümesindeki hiçbir görüntünün fark yaratmadığı yapılandırmalar."""
    killed = dict(zip(range(len(cm.mutant_ids)), cm.instance_killed(image_ids)))
    return [cfg for cfg, rows in cm.configs(cm.rows()).items() if not any(killed[r] for r in rows)]
