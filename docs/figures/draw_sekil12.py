"""Şekil 12: H1 pilot sonuçları — test kümesi stratejilerine göre MS_img ve MS_obj.

Her nokta bir tekrardır (10 tekrar x 60 görüntü); yatay çizgi ortalamadır.
Kullanım: python docs/figures/draw_sekil12.py [results/h1_strategy_scores.csv]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/h1_strategy_scores.csv"
OUT = ROOT / "docs/figures/sekil12_stratejiler.png"

ORDER = ["T-R", "T-K", "T-B"]
NAMES = {"T-R": "T-R\nrastgele", "T-K": "T-K\nkoşullu", "T-B": "T-B\nbelirsizlik"}
COLORS = {"T-R": "#257de0", "T-K": "#f47230", "T-B": "#00b894"}
INK, MUTED, GRID = "#1f2328", "#5b636b", "#e3e6e8"

plt.rcParams.update({"font.family": ["Arial", "Arial Unicode MS"], "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})

df = pd.read_csv(CSV)
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), dpi=300)
panels = [("ms_img", "(a) Görüntü düzeyi skor MS$_{img}$"), ("ms_obj", "(b) Nesne düzeyi skor MS$_{obj}$")]
rng = np.random.default_rng(0)

for ax, (col, title) in zip(axes, panels):
    for x, s in enumerate(ORDER):
        v = df.loc[df.strategy == s, col].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x + jitter, v, s=22, color=COLORS[s], edgecolor="white", linewidth=0.8, zorder=3)
        m = v.mean()
        ax.hlines(m, x - 0.28, x + 0.28, color=INK, linewidth=1.6, zorder=4)
        ax.annotate(f"{m:.3f}".replace(".", ","), (x + 0.30, m), va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(ORDER)), [NAMES[s] for s in ORDER])
    ax.set_xlim(-0.5, len(ORDER) - 0.35)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:.2f}".replace(".", ",")))
    lo, hi = df[col].min(), df[col].max()
    pad = max((hi - lo) * 0.25, 0.01)
    ax.set_ylim((0.95, 1.01) if col == "ms_img" else (lo - pad, hi + pad))

axes[0].set_ylabel("Mutasyon skoru")
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("yazıldı:", OUT)
