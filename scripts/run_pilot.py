"""Pilot çalışma (HD3): uçtan uca iş hattı.

Adımlar
  1. Görüntü havuzunu kur (COCO128 + 3 sentetik koşul)
  2. Mutant tanımlarını üret (49 yapılandırma, 97 örnek)
  3. Özgün modeli ve tüm mutantları havuzda BİR KEZ çalıştır -> önbellek
  4. (mutant, görüntü) C/L/G matrisini hesapla
  5. H1: test kümesi stratejilerini MS_img ve MS_obj ile karşılaştır
  6. Koşul ve işleç bazında özetler
  7. H3: prob filtresi + dört seçim yöntemi; Kendall tau ve göreli maliyet

Kullanım:  python scripts/run_pilot.py [--device mps|cpu|cuda] [--out results]   (--device verilmezse otomatik seçilir)
Tekrar çalıştırıldığında önbellekteki modeller atlanır.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odmut import selection as sel  # noqa: E402
from odmut.data import ImagePool  # noqa: E402
from odmut.inference import OutputCache, default_device, release_memory, run_to_cache  # noqa: E402
from odmut.mutants import MutantFactory, generate_specs  # noqa: E402
from odmut.operators import MODEL_OPERATORS  # noqa: E402
from odmut.scoring import CountMatrix, ms_img, ms_obj, surviving_configs  # noqa: E402
from odmut.stats import a12_magnitude, kendall_tau, kruskal_wallis, vargha_delaney_a12  # noqa: E402
from odmut.testsets import STRATA, condition_balanced, random_clean, uncertainty_based, uncertainty_scores  # noqa: E402

TEST_SIZE = 60        # test kümesi boyutu (tam deneyde 500)
REPEATS = 10          # strateji başına tekrar
PROBE_SIZE = 30       # prob kümesi |P| (tam deneyde ~50)
K_SELECT = 10         # seçilecek yapılandırma sayısı
SEL_REPEATS = 30      # rastgele/tabakalı/kümeleme yöntemleri için tekrar
GA_REPEATS = 5


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--weights", default=str(ROOT / "yolov8n.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/raw/coco128"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Görüntü havuzu --------------------------------------------------------
    data = Path(args.data)
    pool = ImagePool.build(data / "images/train2017", data / "labels/train2017", ROOT / "data/pool", seed=0)
    pool.save_metadata(out / "image_pool.csv")
    image_ids = pool.ids()
    log(f"havuz: {len(pool)} görüntü")

    # 2-3. Mutantlar ve önbellek ----------------------------------------------
    specs = generate_specs()
    factory = MutantFactory(args.weights, device=args.device)
    cache = OutputCache(out / "cache")
    images = {i: pool.load(i) for i in image_ids}

    class MemPool:  # diskten tekrar okumamak için bellekteki görüntüler
        def load(self, i):
            return images[i]

    t_run = time.time()
    fresh = not cache.has("original") or any(not cache.has(s.mutant_id) for s in specs)
    run_to_cache(cache, "original", {"mutant_id": "original"}, factory.original(), MemPool(), image_ids)
    for k, spec in enumerate(specs, 1):
        if not cache.has(spec.mutant_id):
            det = factory.build(spec)
            run_to_cache(cache, spec.mutant_id, spec.as_dict(), det, MemPool(), image_ids)
            det.close()
            del det
            release_memory()
            log(f"[{k}/{len(specs)}] {spec.mutant_id}")
    inference_minutes = (time.time() - t_run) / 60

    # 4. C/L/G matrisi --------------------------------------------------------
    meta = [{**s.as_dict(), "stochastic": s.level == "model" and MODEL_OPERATORS[s.operator].stochastic} for s in specs]
    cm = CountMatrix.from_cache(cache, pool, "original", meta, image_ids)
    cm.to_frame().to_csv(out / "counts.csv.gz", index=False)
    log("C/L/G matrisi hazır")

    # Özgün modelin temel başarımı (koşul bazında duyarlılık)
    orig = cache.get("original", image_ids)
    from odmut.matching import correct_objects
    base_rows = []
    for cond in ("clean", "low_light", "weather", "blur"):
        ids = pool.ids(cond)
        n_obj = sum(len(pool.by_id[i].gt) for i in ids)
        n_ok = sum(len(correct_objects(orig[i], pool.by_id[i].gt)) for i in ids)
        base_rows.append({"condition": cond, "images": len(ids), "objects": n_obj, "recall": n_ok / n_obj})
    pd.DataFrame(base_rows).to_csv(out / "baseline_recall.csv", index=False)

    # 5. H1: test kümesi stratejileri -----------------------------------------
    unc = uncertainty_scores(orig)
    strategies = {
        "T-R": lambda s: random_clean(pool, TEST_SIZE, s),
        "T-K": lambda s: condition_balanced(pool, TEST_SIZE, s),
        "T-B": lambda s: uncertainty_based(pool, TEST_SIZE, s, unc),
    }
    rows = []
    for name, make in strategies.items():
        for rep in range(REPEATS):
            ts = make(1000 + rep)
            rows.append({"strategy": name, "repeat": rep, "ms_img": ms_img(cm, ts), "ms_obj": ms_obj(cm, ts),
                         "survivors": len(surviving_configs(cm, ts))})
    h1 = pd.DataFrame(rows)
    h1.to_csv(out / "h1_strategy_scores.csv", index=False)
    h1_stats = {}
    for metric in ("ms_img", "ms_obj"):
        groups = {k: g[metric].tolist() for k, g in h1.groupby("strategy")}
        H, p = kruskal_wallis(groups)
        pairs = {}
        for a, b in (("T-K", "T-R"), ("T-B", "T-R"), ("T-K", "T-B")):
            a12 = vargha_delaney_a12(groups[a], groups[b])
            pairs[f"{a} vs {b}"] = {"A12": a12, "magnitude": a12_magnitude(a12)}
        h1_stats[metric] = {"kruskal_H": H, "p": p, "pairs": pairs,
                            "mean": {k: float(np.mean(v)) for k, v in groups.items()},
                            "std": {k: float(np.std(v, ddof=1)) for k, v in groups.items()}}
    log("H1 tamam")

    # 6. Koşul ve işleç özetleri ----------------------------------------------
    cond_rows = []
    for stratum in STRATA:
        ids = pool.ids("clean", small=(stratum == "small")) if stratum in ("clean", "small") else pool.ids(stratum)
        cond_rows.append({"condition": stratum, "images": len(ids), "ms_img": ms_img(cm, ids), "ms_obj": ms_obj(cm, ids),
                          "surviving_configs": len(surviving_configs(cm, ids))})
    pd.DataFrame(cond_rows).to_csv(out / "condition_summary.csv", index=False)

    view = sel.ConfigView.from_matrix(cm)
    dmg_all = cm.damage(image_ids)
    op_rows = []
    for c, cfg in enumerate(view.config_ids):
        r = view.rows[c]
        op_rows.append({"config_id": cfg, "operator": view.operators[c], "instances": len(r),
                        "damage_pool": float(dmg_all[r].mean()),
                        "killed_by_pool": bool(cm.instance_killed(image_ids, r).any())})
    ops = pd.DataFrame(op_rows)
    ops.to_csv(out / "config_damage.csv", index=False)
    ops.groupby("operator").agg(configs=("config_id", "count"), mean_damage=("damage_pool", "mean"),
                                min_damage=("damage_pool", "min"), max_damage=("damage_pool", "max")
                                ).reset_index().to_csv(out / "operator_summary.csv", index=False)

    # 7. H3: mutant seçimi ------------------------------------------------------
    rng = np.random.default_rng(7)
    bases = sorted({pool.by_id[i].base_id for i in image_ids})
    rng.shuffle(bases)
    half_a = set(bases[: len(bases) // 2])
    A = {i for i in image_ids if pool.by_id[i].base_id in half_a}
    B = set(image_ids) - A
    probe = list(rng.choice(sorted(A), size=PROBE_SIZE, replace=False))
    kept, probe_info = sel.probe_filter(cm, view, probe)
    pd.DataFrame([{"config_id": k, **v} for k, v in probe_info.items()]).to_csv(out / "probe_filter.csv", index=False)

    def sets_from(allowed, seed0):
        ts = []
        for j in range(10):
            ts.append(random_clean(pool, 30, seed0 + j, allowed))
            ts.append(condition_balanced(pool, 30, seed0 + 100 + j, allowed))
            ts.append(uncertainty_based(pool, 30, seed0 + 200 + j, unc, allowed))
        return ts

    train_sets, eval_sets = sets_from(A, 5000), sets_from(B, 9000)
    D_train, D_eval = view.damage_matrix(cm, train_sets), view.damage_matrix(cm, eval_sets)
    full_train, full_eval = D_train.mean(0), D_eval.mean(0)  # tam havuzun MS_obj değerleri
    feats = np.stack([cm.damage([p]) for p in probe], 1)        # örnek x prob görüntüsü
    cfg_feats = np.stack([feats[r].mean(0) for r in view.rows])

    n_all = len(cm.mutant_ids)
    h3_rows = []
    for method, fn in sel.SELECTORS.items():
        reps = GA_REPEATS if method == "ga" else SEL_REPEATS
        for rep in range(reps):
            r_ = np.random.default_rng(100 + rep)
            S = fn(kept, K_SELECT, r_, view=view, features=cfg_feats, D_train=D_train, full_train=full_train)
            h3_rows.append({"method": method, "repeat": rep,
                            "tau_eval": kendall_tau(full_eval, D_eval[S].mean(0)),
                            "tau_train": kendall_tau(full_train, D_train[S].mean(0)),
                            "selected_instances": view.n_instances(S),
                            "relative_cost": sel.relative_cost(n_all, PROBE_SIZE, view.n_instances(S), TEST_SIZE),
                            "selected": ";".join(view.config_ids[c] for c in S)})
    h3 = pd.DataFrame(h3_rows)
    h3.to_csv(out / "h3_selection.csv", index=False)
    log("H3 tamam")

    summary = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "device": args.device, "torch": __import__("torch").__version__,
                        "ultralytics": __import__("ultralytics").__version__},
        "pool": {"images": len(pool), "base_images": len(bases), "small_object_images": len(pool.ids("clean", small=True))},
        "mutants": {"configs": len(view.config_ids), "instances": n_all},
        "inference_minutes": inference_minutes,
        "total_minutes": (time.time() - t0) / 60,
        "h1": h1_stats,
        "probe": {"size": PROBE_SIZE, "kept": int(len(kept)),
                  "equivalent_candidates": sum(v["status"] == "equivalent_candidate" for v in probe_info.values()),
                  "trivial": sum(v["status"] == "trivial" for v in probe_info.values())},
        "h3": h3.groupby("method").agg(tau_mean=("tau_eval", "mean"), tau_std=("tau_eval", "std"),
                                        cost_mean=("relative_cost", "mean")).to_dict("index"),
    }
    # Her şey önbellekten okunduysa ölçülen süre anlamsızdır: ilk (gerçek) çalıştırmanın süreleri korunur.
    old = out / "summary.json"
    if not fresh and old.exists():
        prev = json.loads(old.read_text())
        if prev.get("inference_minutes", 0) > 1:
            summary["inference_minutes"], summary["total_minutes"] = prev["inference_minutes"], prev["total_minutes"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"bitti ({summary['total_minutes']:.1f} dk)")


if __name__ == "__main__":
    main()
