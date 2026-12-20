"""Birim testleri: eşleştirme, skorlar, seçim ve istatistik (model gerektirmez)."""

import numpy as np
import pytest

from odmut.matching import box_iou, compare, greedy_match
from odmut.scoring import CountMatrix, ms_img, ms_obj
from odmut.selection import relative_cost, select_ga
from odmut.stats import a12_magnitude, kendall_tau, vargha_delaney_a12
from odmut.types import Detections


def D(boxes, classes, scores=None):
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    scores = np.ones(len(boxes), np.float32) if scores is None else np.array(scores, np.float32)
    return Detections(boxes, np.array(classes, np.int64), scores)


# ------------------------------------------------------------------ eşleştirme
def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    assert np.allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0]])


def test_greedy_match_requires_same_class_and_is_one_to_one():
    gt = D([[0, 0, 10, 10]], [1])
    pred = D([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], [2, 1, 1], [0.9, 0.8, 0.7])
    pairs = greedy_match(pred, gt)
    assert pairs == {1: 0}  # farklı sınıf eşleşmez; ikinci aynı kutu açıkta kalır


def test_compare_counts_C_L_G():
    gt = D([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], [0, 0, 0])
    # özgün: ilk iki nesneyi doğru bulur + bir yanlış pozitif (60..70)
    orig = D([[0, 0, 10, 10], [20, 0, 30, 10], [60, 0, 70, 10]], [0, 0, 0], [0.9, 0.9, 0.5])
    # mutant: yalnızca ilk nesneyi bulur, özgün yanlış pozitifi tekrarlar, yeni bir kutu üretir
    mut = D([[0, 0, 10, 10], [60, 0, 70, 10], [80, 0, 90, 10]], [0, 0, 0], [0.9, 0.5, 0.4])
    c = compare(gt, orig, mut)
    assert (c.C, c.L, c.G) == (1, 1, 1)


def test_identical_mutant_is_not_killed():
    gt = D([[0, 0, 10, 10]], [3])
    orig = D([[1, 1, 10, 10], [50, 50, 60, 60]], [3, 4], [0.9, 0.3])
    c = compare(gt, orig, orig)
    assert (c.C, c.L, c.G) == (1, 0, 0) and not c.killed


# ------------------------------------------------------------------- skorlar
def _appendix_a_matrix():
    """İlk raporun Ek A, Tablo A1 değerleri: sütun 0 = T-R, sütun 1 = T-K."""
    tr = [(97, 3, 2), (99, 1, 0), (100, 0, 2), (99, 1, 0)]
    tk = [(72, 18, 6), (81, 9, 3), (86, 4, 5), (87, 3, 1)]
    C = np.array([[a[0], b[0]] for a, b in zip(tr, tk)])
    L = np.array([[a[1], b[1]] for a, b in zip(tr, tk)])
    G = np.array([[a[2], b[2]] for a, b in zip(tr, tk)])
    ids = [f"m{k}" for k in range(1, 5)]
    return CountMatrix(ids, ids, np.zeros(4, bool), ["TR", "TK"], C, L, G)


def test_appendix_a_example_is_reproduced():
    cm = _appendix_a_matrix()
    assert ms_img(cm, ["TR"]) == ms_img(cm, ["TK"]) == 1.0          # görüntü düzeyi doygun
    assert ms_obj(cm, ["TR"]) == pytest.approx(0.022, abs=5e-4)     # Tablo A1
    assert ms_obj(cm, ["TK"]) == pytest.approx(0.129, abs=5e-4)


def test_binomial_kill_rule_for_stochastic_configs():
    n = 5
    L = np.zeros((n, 1), int)
    L[:5, 0] = 1                                          # 5/5 örnek öldürüldü
    cm = CountMatrix([f"g{k}" for k in range(n)], ["g"] * n, np.ones(n, bool), ["x"],
                     np.ones((n, 1), int), L, np.zeros((n, 1), int))
    assert ms_img(cm, ["x"]) == 1.0
    cm.L[4, 0] = 0                                        # 4/5 -> p = 0.1875, öldürülmedi
    assert ms_img(cm, ["x"]) == 0.0


# ---------------------------------------------------------- seçim ve istatistik
def test_relative_cost_example_from_report():
    assert relative_cost(300, 50, 60, 500) == pytest.approx(0.30)


def test_ga_returns_k_distinct_candidates_and_beats_worst():
    rng = np.random.default_rng(0)
    D_train = rng.random((30, 12))
    full = D_train.mean(0)
    cand = np.arange(30)
    best = select_ga(cand, 6, rng, D_train=D_train, full_train=full, generations=20)
    assert len(set(best.tolist())) == 6
    assert kendall_tau(full, D_train[best].mean(0)) > 0.5


def test_vargha_delaney():
    assert vargha_delaney_a12([1, 2, 3], [1, 2, 3]) == pytest.approx(0.5)
    assert vargha_delaney_a12([4, 5, 6], [1, 2, 3]) == 1.0
    assert a12_magnitude(0.75) == "büyük" and a12_magnitude(0.52) == "ihmal edilebilir"
