"""Mutant seçimi ve maliyet azaltma (Bölüm 4.6, Denklem 3).

Adım 1 (prob filtresi): her yapılandırma küçük bir prob kümesinde (P)
değerlendirilir. Hatayı çıktıya hiç yaymayanlar (eşdeğer adayı) ve çıktıyı
neredeyse tamamen bozanlar (önemsiz) çıkarılır.

Adım 2 (alt küme seçimi): kalanlardan k yapılandırma dört yöntemle seçilir:
rastgele, tabakalı, kümeleme ve genetik algoritma (GA). Yöntemler, ayrı tutulan
test kümelerinde tam havuzun sıralamasını ne kadar koruduklarına (Kendall tau)
ve göreli maliyete göre karşılaştırılır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import kmeans2

from .scoring import CountMatrix
from .stats import kendall_tau


@dataclass
class ConfigView:
    """CountMatrix'in yapılandırma düzeyindeki görünümü."""

    config_ids: list[str]
    operators: list[str]
    rows: list[np.ndarray]   # her yapılandırmanın örnek satırları

    @classmethod
    def from_matrix(cls, cm: CountMatrix) -> "ConfigView":
        groups = cm.configs(cm.rows())
        ids = list(groups)
        return cls(ids, [c.split("__")[0] for c in ids], [groups[c] for c in ids])

    def n_instances(self, idx) -> int:
        return int(sum(len(self.rows[i]) for i in idx))

    def damage_matrix(self, cm: CountMatrix, test_sets: list[list[str]]) -> np.ndarray:
        """D[c, j]: yapılandırma c'nin test kümesi j üzerindeki ortalama hasar oranı."""
        D = np.zeros((len(self.config_ids), len(test_sets)))
        for j, ts in enumerate(test_sets):
            dmg = cm.damage(ts)
            for c, rows in enumerate(self.rows):
                D[c, j] = dmg[rows].mean()
        return D


# ------------------------------------------------------------- 1. prob filtresi
def probe_filter(cm: CountMatrix, view: ConfigView, probe_ids: list[str],
                 trivial_threshold: float = 0.9) -> tuple[np.ndarray, dict]:
    """Yayılma oranına göre eşdeğer adaylarını ve önemsiz mutantları çıkarır.

    Yayılma oranı r_c: prob görüntülerinden kaçında mutantın en az bir kaçırılan
    veya hayalet tespit ürettiği (örnekler üzerinden ortalama).
    """
    cols = cm.columns(probe_ids)
    keep, info = [], {}
    dmg = cm.damage(probe_ids)
    for c, rows in enumerate(view.rows):
        lg = cm.L[np.ix_(rows, cols)] + cm.G[np.ix_(rows, cols)]
        r = float((lg > 0).mean())
        d = float(dmg[rows].mean())
        status = "equivalent_candidate" if r == 0 else ("trivial" if d >= trivial_threshold else "kept")
        info[view.config_ids[c]] = {"propagation": r, "probe_damage": d, "status": status}
        if status == "kept":
            keep.append(c)
    return np.array(keep, dtype=np.int64), info


# --------------------------------------------------------- 2. alt küme seçimi
def select_random(candidates: np.ndarray, k: int, rng: np.random.Generator, **_) -> np.ndarray:
    return rng.choice(candidates, size=k, replace=False)


def select_stratified(candidates: np.ndarray, k: int, rng: np.random.Generator, view: ConfigView, **_) -> np.ndarray:
    """İşlece göre tabakalar; tabakalardan sırayla (round-robin) rastgele seçer."""
    strata: dict[str, list[int]] = {}
    for c in rng.permutation(candidates):
        strata.setdefault(view.operators[c], []).append(int(c))
    order = list(strata)
    rng.shuffle(order)
    out: list[int] = []
    while len(out) < k:
        for op in order:
            if strata[op] and len(out) < k:
                out.append(strata[op].pop())
    return np.array(out)


def select_cluster(candidates: np.ndarray, k: int, rng: np.random.Generator, features: np.ndarray, **_) -> np.ndarray:
    """Prob çıktılarını k-ortalamalar ile kümeler; her kümeden merkeze en yakın üyeyi seçer."""
    X = features[candidates]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    centroids, labels = kmeans2(X, k, minit="++", seed=int(rng.integers(1 << 31)))
    out: list[int] = []
    for j in range(k):
        members = np.where(labels == j)[0]
        if len(members):
            best = members[np.argmin(((X[members] - centroids[j]) ** 2).sum(1))]
            out.append(int(candidates[best]))
    rest = [c for c in rng.permutation(candidates) if c not in out]
    return np.array(out + rest[: k - len(out)])


def select_ga(candidates: np.ndarray, k: int, rng: np.random.Generator,
              D_train: np.ndarray, full_train: np.ndarray, pop_size: int = 40,
              generations: int = 60, tournament: int = 3, p_mut: float = 0.3,
              elite: int = 2, **_) -> np.ndarray:
    """Genetik algoritma: tam havuzla sıra uyumunu (Kendall tau) en büyükleyen k'lık alt küme.

    Birey   : k farklı yapılandırma indeksinden oluşan küme
    Uygunluk: tau( MS_obj^tam(T_j), MS_obj^S(T_j) ), j = eğitim test kümeleri
    Çaprazlama: iki ebeveynin birleşiminden k eleman örnekleme
    Mutasyon: bir üyeyi kümede olmayan rastgele bir adayla değiştirme
    """
    def fitness(ind):
        return kendall_tau(full_train, D_train[ind].mean(0))

    pop = [rng.choice(candidates, size=k, replace=False) for _ in range(pop_size)]
    fit = np.array([fitness(p) for p in pop])
    for _ in range(generations):
        order = np.argsort(-fit)
        new = [pop[i] for i in order[:elite]]
        while len(new) < pop_size:
            parents = []
            for _ in range(2):
                contenders = rng.choice(pop_size, size=tournament, replace=False)
                parents.append(pop[contenders[np.argmax(fit[contenders])]])
            union = np.union1d(parents[0], parents[1])
            child = rng.choice(union, size=k, replace=False)
            if rng.random() < p_mut:
                outside = np.setdiff1d(candidates, child)
                if len(outside):
                    child[rng.integers(k)] = rng.choice(outside)
            new.append(child)
        pop = new
        fit = np.array([fitness(p) for p in pop])
    return pop[int(np.argmax(fit))]


SELECTORS = {"random": select_random, "stratified": select_stratified,
             "cluster": select_cluster, "ga": select_ga}


def relative_cost(n_all: int, n_probe: int, n_selected: int, n_test: int) -> float:
    """Denklem 3: C(S) = (|M|·|P| + |S|·|T|) / (|M|·|T|)."""
    return (n_all * n_probe + n_selected * n_test) / (n_all * n_test)
