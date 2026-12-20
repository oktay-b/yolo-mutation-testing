"""Rapordaki UML diyagramlarını (Şekil 3-10) matplotlib ile çizer.

Çıktılar: docs/figures/*.png (300 dpi)
Kullanım: python docs/uml/draw_uml.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Arial", "Arial Unicode MS"]
INK, FILL, HEAD = "#1f1f1f", "#f4f6f9", "#dfe6f0"
LH = 0.34  # satır yüksekliği (veri birimi; 2 birim = 1 inç)


# ================================================================ yardımcılar
def canvas(w_in, h_in):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, w_in * 2)
    ax.set_ylim(0, h_in * 2)
    ax.axis("off")
    return fig, ax


def box_height(attrs, methods, stereo):
    h = LH * (2 if stereo else 1) + 0.14
    for sec in (attrs, methods):
        if sec is not None:
            h += LH * max(len(sec), 1) + 0.12
    return h


def cls(ax, x, y, w, name, attrs=None, methods=None, stereo=None, abstract=False, fs=8.2):
    """Sol üst köşesi (x, y) olan UML sınıf kutusu; kenar koordinatlarını döndürür."""
    h = box_height(attrs, methods, stereo)
    ht = LH * (2 if stereo else 1) + 0.14
    ax.add_patch(Rectangle((x, y - h), w, h, fc=FILL, ec=INK, lw=0.9, zorder=2))
    ax.add_patch(Rectangle((x, y - ht), w, ht, fc=HEAD, ec=INK, lw=0.9, zorder=2))
    if stereo:
        ax.text(x + w / 2, y - 0.07 - LH * 0.5, f"«{stereo}»", ha="center", va="center", fontsize=fs - 1, zorder=3)
    ax.text(x + w / 2, y - 0.07 - LH * (1.5 if stereo else 0.5), name, ha="center", va="center", fontsize=fs + 0.5,
            fontweight="bold", fontstyle="italic" if abstract else "normal", zorder=3)
    yy = y - ht
    for sec in (attrs, methods):
        if sec is None:
            continue
        for k, t in enumerate(sec):
            ax.text(x + 0.1, yy - 0.06 - LH * (k + 0.5), t, ha="left", va="center", fontsize=fs - 0.8, zorder=3,
                    fontstyle="italic" if t.endswith("{abstract}") else "normal")
        yy -= LH * max(len(sec), 1) + 0.12
        if yy > y - h + 0.01:
            ax.plot([x, x + w], [yy, yy], color=INK, lw=0.9, zorder=3)
    return {"l": x, "r": x + w, "t": y, "b": y - h, "cx": x + w / 2, "cy": y - h / 2}


def line(ax, pts, kind="dep", label=None, seg=0, frac=0.5, off=(0.08, 0.06), ha="left", fs=7.6):
    """Kırık çizgi bağlantı. kind: dep | assoc | inherit | compose | aggregate."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=INK, lw=0.9, ls=(0, (4, 3)) if kind == "dep" else "-", zorder=1)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    a = math.atan2(y1 - y0, x1 - x0)
    L, W = 0.24, 0.12
    bx, by = x1 - L * math.cos(a), y1 - L * math.sin(a)
    px, py = -math.sin(a) * W, math.cos(a) * W
    if kind == "inherit":
        ax.add_patch(Polygon([(x1, y1), (bx + px, by + py), (bx - px, by - py)], closed=True, fc="white", ec=INK,
                             lw=0.9, zorder=4))
    else:
        ax.plot([bx + px, x1, bx - px], [by + py, y1, by - py], color=INK, lw=0.9, zorder=4)
    if kind in ("compose", "aggregate"):
        (sx, sy), (nx, ny) = pts[0], pts[1]
        a2 = math.atan2(ny - sy, nx - sx)
        D, Wd = 0.34, 0.12
        poly = [(sx, sy),
                (sx + D / 2 * math.cos(a2) - math.sin(a2) * Wd, sy + D / 2 * math.sin(a2) + math.cos(a2) * Wd),
                (sx + D * math.cos(a2), sy + D * math.sin(a2)),
                (sx + D / 2 * math.cos(a2) + math.sin(a2) * Wd, sy + D / 2 * math.sin(a2) - math.cos(a2) * Wd)]
        ax.add_patch(Polygon(poly, closed=True, fc=INK if kind == "compose" else "white", ec=INK, lw=0.9, zorder=4))
    if label:
        (ax0, ay0), (ax1, ay1) = pts[seg], pts[seg + 1]
        ax.text(ax0 + (ax1 - ax0) * frac + off[0], ay0 + (ay1 - ay0) * frac + off[1], label, fontsize=fs, ha=ha,
                va="bottom", style="italic", zorder=5, bbox=dict(fc="white", ec="none", pad=0.3))


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("yazıldı:", OUT / name)


# =========================================== Şekil 3: çekirdek sınıf diyagramı
def class_core():
    fig, ax = canvas(10.6, 8.6)
    W, X = 4.5, [0.45, 5.85, 11.25, 16.65]

    # 1. satır: mutant üretimi ve çalıştırma
    y1 = 17.0
    spec = cls(ax, X[0], y1, W, "MutantSpec",
               ["+ operator: str", "+ level: str", "+ part, target: str", "+ severity: str", "+ instance: int"],
               ["+ config_id: str", "+ mutant_id: str", "+ seed: int"], stereo="dataclass")
    fac = cls(ax, X[1], y1, W, "MutantFactory", ["- weights: str", "- base_cfg: RunConfig", "- device: str"],
              ["+ original(): Detector", "+ build(spec: MutantSpec): Detector"])
    det = cls(ax, X[2], y1, W, "Detector", ["- yolo: YOLO", "- cfg: RunConfig"],
              ["+ predict(images): list[Detections]", "+ close()"])
    dts = cls(ax, X[3], y1, W, "Detections", ["+ boxes: ndarray (N, 4)", "+ classes: ndarray (N)",
                                              "+ scores: ndarray (N)"],
              ["+ empty(): Detections", "+ subset(idx): Detections"], stereo="dataclass")
    # 2. satır
    y2 = 12.55
    pool = cls(ax, X[0], y2, W, "ImagePool", ["- records: list[ImageRecord]", "- by_id: dict"],
               ["+ build(images, labels, out, seed)", "+ ids(condition, small): list[str]",
                "+ load(image_id): ndarray", "+ save_metadata(path)"])
    op = cls(ax, X[1], y2, W, "MutationOperator", ["+ code, name, level: str", "+ stochastic: bool"],
             ["+ describe(): str"], stereo="abstract", abstract=True)
    rc = cls(ax, X[2], y2, W, "RunConfig", ["+ imgsz: int", "+ conf, iou: float", "+ channel_swap: bool",
                                            "+ norm_mode: str", "+ aspect_distort: bool"], None, stereo="dataclass")
    cache = cls(ax, X[3], y2, W, "OutputCache", ["- root: Path", "- registry: dict"],
                ["+ has(model_id): bool", "+ put(model_id, meta, dets)", "+ get(model_id, ids): dict"])
    # 3. satır
    y3 = 8.25
    rec = cls(ax, X[0], y3, W, "ImageRecord", ["+ image_id, base_id: str", "+ condition: str", "+ severity: int",
                                               "+ small_objects: bool", "+ gt: Detections"], None, stereo="dataclass")
    mt = cls(ax, X[1], y3, W, "matching", None, ["+ box_iou(a, b): ndarray", "+ greedy_match(pred, ref): dict",
                                                 "+ compare(gt, orig, mut)"], stereo="module")
    cm = cls(ax, X[2], y3, W, "CountMatrix", ["+ mutant_ids, config_ids: list", "+ C, L, G: ndarray (M, N)"],
             ["+ from_cache(cache, pool, ...)", "+ damage(T, S): ndarray", "+ instance_killed(T, S): ndarray"])
    sc = cls(ax, X[3], y3, W, "scoring", None, ["+ ms_img(cm, T, S): float", "+ ms_obj(cm, T, S): float",
                                                "+ surviving_configs(cm, T): list"], stereo="module")
    # 4. satır
    y4 = 4.0
    ts = cls(ax, X[0], y4, W, "testsets", None, ["+ random_clean(pool, n, seed)", "+ condition_balanced(pool, n, seed)",
                                                 "+ uncertainty_based(pool, n, seed)"], stereo="module")
    mc = cls(ax, X[1], y4, W, "MatchCounts", ["+ C, L, G: int"], ["+ killed: bool", "+ damage: float"],
             stereo="dataclass")
    sel = cls(ax, X[2], y4, W, "selection", None, ["+ probe_filter(cm, view, P)", "+ select_random / _stratified",
                                                   "+ select_cluster / _ga", "+ relative_cost(M, P, S, T): float"],
              stereo="module")
    cv = cls(ax, X[3], y4, W, "ConfigView", ["+ config_ids, operators: list", "+ rows: list[ndarray]"],
             ["+ from_matrix(cm): ConfigView", "+ damage_matrix(cm, sets)"])

    g = 0.55  # kutular arası boşluğun yarısı
    # yatay bağlantılar (1. satır)
    yy = spec["t"] - 1.0
    line(ax, [(fac["l"], yy), (spec["r"], yy)], "dep", "okur", off=(0, 0.05), ha="center")
    line(ax, [(fac["r"], yy), (det["l"], yy)], "dep", "«create»", off=(0, 0.05), ha="center")
    line(ax, [(det["r"], yy), (dts["l"], yy)], "dep", "üretir", off=(0, 0.05), ha="center")
    # dikey bağlantılar
    line(ax, [(fac["cx"], fac["b"]), (op["cx"], op["t"])], "dep", "uygular", frac=0.45, off=(0.1, 0))
    line(ax, [(det["cx"], det["b"]), (rc["cx"], rc["t"])], "assoc", "cfg", frac=0.45, off=(0.1, 0))
    line(ax, [(cache["cx"], cache["t"]), (dts["cx"], dts["b"])], "aggregate", "saklar", frac=0.45, off=(0.1, 0))
    line(ax, [(pool["cx"], pool["b"]), (rec["cx"], rec["t"])], "compose", "1..*", frac=0.75, off=(0.12, 0))
    line(ax, [(mt["cx"], mt["b"]), (mc["cx"], mc["t"])], "dep", "«create»", frac=0.45, off=(0.1, 0))
    line(ax, [(sel["cx"], sel["t"]), (cm["cx"], cm["b"])], "dep", "kullanır", frac=0.45, off=(0.1, 0))
    # CountMatrix -> OutputCache (2. ve 3. satır arasındaki koridor)
    corr = (rc["b"] + cm["t"]) / 2 + 0.15
    line(ax, [(cm["r"] - 0.6, cm["t"]), (cm["r"] - 0.6, corr), (cache["cx"], corr), (cache["cx"], cache["b"])],
         "dep", "okur", seg=1, frac=0.5, off=(0, 0.03))
    # CountMatrix -> ImagePool (gt okur), aynı koridordan sola
    corr2 = corr - 0.45
    line(ax, [(cm["l"] + 0.6, cm["t"]), (cm["l"] + 0.6, corr2), (pool["r"] - 0.6, corr2), (pool["r"] - 0.6, pool["b"])],
         "dep", "gt okur", seg=1, frac=0.25, off=(0, 0.03))
    # yatay bağlantılar (3. ve 4. satır)
    line(ax, [(cm["l"], cm["cy"] + 0.3), (mt["r"], cm["cy"] + 0.3)], "dep", "kullanır", off=(0, 0.05), ha="center")
    line(ax, [(sc["l"], sc["cy"]), (cm["r"], sc["cy"])], "dep", "okur", off=(0, 0.05), ha="center")
    line(ax, [(sel["r"], sel["cy"]), (cv["l"], sel["cy"])], "dep", "kullanır", off=(0, 0.05), ha="center")
    # testsets -> ImagePool (sol kenar koridoru)
    xl = 0.2
    line(ax, [(ts["l"], ts["cy"]), (xl, ts["cy"]), (xl, pool["cy"]), (pool["l"], pool["cy"])], "dep")
    save(fig, "sekil3_sinif_cekirdek.png")


# ==================================== Şekil 4: işleç hiyerarşisi (sınıf)
def class_operators():
    fig, ax = canvas(10.6, 7.0)
    base = cls(ax, 6.6, 13.7, 7.2, "MutationOperator",
               ["+ code: str  {M1–M6, C1–C4}", "+ name: str", "+ level: str", "+ stochastic: bool"],
               ["+ describe(): str  {abstract}"], stereo="abstract", abstract=True)
    mo = cls(ax, 0.3, 9.9, 7.4, "ModelOperator", ["+ level = \"model\""],
             ["+ apply(net, target, severity, rng)  {abstract}"], stereo="abstract", abstract=True)
    co = cls(ax, 12.7, 9.9, 7.4, "ConfigOperator", ["+ level = \"config\""],
             ["+ configure(cfg: RunConfig): RunConfig  {abstract}"], stereo="abstract", abstract=True)
    bus = (base["b"] + mo["t"]) / 2
    for c in (mo, co):
        ax.plot([c["cx"], c["cx"]], [c["t"], bus], color=INK, lw=0.9)
    ax.plot([mo["cx"], co["cx"]], [bus, bus], color=INK, lw=0.9)
    line(ax, [(base["cx"], bus), (base["cx"], base["b"])], "inherit")

    def tree(parent, items, x_trunk, x_box, w):
        top = parent["b"] - 0.55
        ys = []
        y = top
        for name, a in items:
            b = cls(ax, x_box, y, w, name, [a], None, fs=8)
            ys.append(b["cy"])
            ax.plot([x_trunk, b["l"]], [b["cy"], b["cy"]], color=INK, lw=0.9)
            y = b["b"] - 0.28
        ax.plot([x_trunk, x_trunk], [min(ys), parent["b"] - 0.24], color=INK, lw=0.9)
        line(ax, [(x_trunk, parent["b"] - 0.24), (x_trunk, parent["b"])], "inherit")

    tree(mo, [("GaussianFuzzing", "M1 · GF · stochastic = True"), ("WeightShuffling", "M2 · WS · stochastic = True"),
              ("NeuronEffectBlocking", "M3 · NEB"), ("NeuronActivationInverse", "M4 · NAI"),
              ("NeuronSwitch", "M5 · NS"), ("BlockSkip", "M6 · LD (Bottleneck → Identity)")],
         x_trunk=1.3, x_box=2.1, w=5.6)
    tree(co, [("ChannelSwap", "C1 · RGB ↔ BGR"), ("NormalizationFault", "C2 · mode: skip | double"),
              ("ThresholdShift", "C3 · conf | NMS iou"), ("ResolutionFault", "C4 · imgsz | aspect_distort")],
         x_trunk=13.7, x_box=14.5, w=5.6)
    rc = cls(ax, 15.2, 13.7, 4.9, "RunConfig", ["imgsz, conf, iou,", "channel_swap, norm_mode,", "aspect_distort"],
             None, stereo="dataclass", fs=8)
    line(ax, [(co["r"] - 1.2, co["t"]), (co["r"] - 1.2, rc["b"])], "dep", "«create»", frac=0.4, off=(0.1, 0))
    save(fig, "sekil4_sinif_islecler.png")


# ========================================================= Şekil 7: sıralama
def sequence():
    fig, ax = canvas(10.6, 8.8)
    parts = [":run_pilot", ":MutantFactory", ":ModelOperator", ":Detector", ":OutputCache", ":CountMatrix",
             "scoring /\ntestsets"]
    xs = [1.25 + k * 3.1 for k in range(len(parts))]
    top, bottom = 17.0, 0.35
    for x, p in zip(xs, parts):
        ax.add_patch(Rectangle((x - 1.2, top - 0.4), 2.4, 0.8, fc=HEAD, ec=INK, lw=0.9, zorder=3))
        ax.text(x, top, p, ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=4)
        ax.plot([x, x], [top - 0.4, bottom], color="#888", lw=0.8, ls=(0, (4, 3)), zorder=0)

    def act(i, y0, y1):
        ax.add_patch(Rectangle((xs[i] - 0.1, y1), 0.2, y0 - y1, fc="white", ec=INK, lw=0.8, zorder=2))

    def msg(i, j, y, text, ret=False, fs=7.6):
        if i == j:
            x = xs[i] + 0.1
            ax.plot([x, x + 0.55, x + 0.55, x + 0.03], [y, y, y - 0.32, y - 0.32], color=INK, lw=0.8, zorder=3)
            ax.add_patch(Polygon([(x, y - 0.32), (x + 0.18, y - 0.24), (x + 0.18, y - 0.40)], closed=True, fc=INK,
                                 zorder=3))
            ax.text(x + 0.65, y - 0.16, text, fontsize=fs, va="center", zorder=4,
                    bbox=dict(fc="white", ec="none", pad=0.2))
            return
        s = 1 if j > i else -1
        x0, x1 = xs[i] + 0.1 * s, xs[j] - 0.1 * s
        ax.plot([x0, x1], [y, y], color=INK, lw=0.8, ls=(0, (4, 3)) if ret else "-", zorder=3)
        if ret:
            ax.plot([x1 - 0.2 * s, x1, x1 - 0.2 * s], [y + 0.1, y, y - 0.1], color=INK, lw=0.8, zorder=3)
        else:
            ax.add_patch(Polygon([(x1, y), (x1 - 0.2 * s, y + 0.09), (x1 - 0.2 * s, y - 0.09)], closed=True, fc=INK,
                                 zorder=3))
        ax.text((x0 + x1) / 2, y + 0.06, text, ha="center", va="bottom", fontsize=fs, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.15))

    def frame(x0, x1, y0, y1, kw, guard):
        ax.add_patch(Rectangle((x0, y1), x1 - x0, y0 - y1, fill=False, ec=INK, lw=0.9, zorder=1))
        ax.add_patch(Polygon([(x0, y0), (x0 + 0.95, y0), (x0 + 0.95, y0 - 0.25), (x0 + 0.8, y0 - 0.4),
                              (x0, y0 - 0.4)], closed=True, fc="white", ec=INK, lw=0.9, zorder=4))
        ax.text(x0 + 0.1, y0 - 0.2, kw, fontsize=7.8, fontweight="bold", va="center", zorder=5)
        ax.text(x0 + 1.1, y0 - 0.2, guard, fontsize=7.6, va="center", style="italic", zorder=5)

    R = xs[-1] + 1.3
    act(0, 16.4, 0.6)
    # --- mutant döngüsü
    frame(0.15, R, 16.2, 8.6, "loop", "[her mutant tanımı s ∈ generate_specs()]")
    y = 15.35
    msg(0, 4, y, "has(s.mutant_id)")
    msg(4, 0, y - 0.5, "False", ret=True)
    y -= 1.15
    act(1, y + 0.05, y - 3.0)
    msg(0, 1, y, "build(s)")
    msg(1, 1, y - 0.3, "YOLO(weights): temiz kopya")
    frame(xs[1] + 0.35, xs[3] + 0.4, y - 0.8, y - 2.6, "alt", "[s.level = \"model\"]")
    act(2, y - 1.65, y - 2.05)
    msg(1, 2, y - 1.65, "apply(net, …, rng)")
    msg(2, 1, y - 2.05, "ağırlıklar değişti", ret=True)
    ax.plot([xs[1] + 0.35, xs[3] + 0.4], [y - 2.22, y - 2.22], color=INK, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.text(xs[1] + 0.45, y - 2.4, "[s.level = \"config\"]   cfg ← configure(cfg)", fontsize=7.4, style="italic",
            va="center")
    msg(1, 0, y - 2.95, "Detector", ret=True)
    y -= 3.55
    frame(xs[0] + 0.4, xs[4] - 0.35, y + 0.15, y - 1.3, "loop", "[her parça: 32 görüntü]")
    act(3, y - 0.45, y - 1.15)
    msg(0, 3, y - 0.5, "predict(images)")
    msg(3, 0, y - 1.05, "list[Detections]", ret=True)
    y -= 1.75
    act(4, y + 0.05, y - 0.35)
    msg(0, 4, y, "put(mutant_id, meta, dets)")
    # --- C/L/G matrisi
    y = 8.05
    act(5, y + 0.05, y - 2.95)
    msg(0, 5, y, "from_cache(cache, pool, \"original\", specs, ids)")
    frame(xs[4] - 1.35, R, y - 0.25, y - 2.45, "loop", "[her mutant m, her görüntü i]")
    msg(5, 4, y - 1.05, "get(m, ids)")
    msg(4, 5, y - 1.55, "Detections", ret=True)
    msg(5, 5, y - 1.85, "compare() → C, L, G")
    msg(5, 0, y - 2.9, "CountMatrix", ret=True)
    # --- skorlar
    y = 4.55
    frame(0.15, R, y + 0.3, 0.45, "loop", "[her strateji ∈ {T-R, T-K, T-B}, her tekrar]")
    act(6, y - 0.35, 0.75)
    msg(0, 6, y - 0.4, "T ← condition_balanced(pool, n, seed)")
    msg(6, 0, y - 0.9, "T: list[image_id]", ret=True)
    msg(0, 6, y - 1.5, "ms_obj(cm, T)  /  ms_img(cm, T)")
    msg(6, 5, y - 2.0, "damage(T) / instance_killed(T)")
    msg(5, 6, y - 2.5, "ndarray", ret=True)
    msg(6, 0, y - 3.1, "skor (model yeniden çalıştırılmaz)", ret=True)
    save(fig, "sekil7_siralama.png")


# ========================================================== Şekil 10: aktivite
def activity():
    fig, ax = canvas(10.6, 10.2)
    cx = 9.4

    def node(x, y, text, w, h=0.8):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.28",
                                    fc=FILL, ec=INK, lw=0.9, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.2, zorder=3)
        return {"t": y + h / 2, "b": y - h / 2, "l": x - w / 2, "r": x + w / 2, "x": x, "y": y}

    def arr(pts, label=None, li=0, off=(0.1, 0.05), ha="left"):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=INK, lw=0.9, zorder=1)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = math.atan2(y1 - y0, x1 - x0)
        L, W = 0.22, 0.1
        bx, by = x1 - L * math.cos(a), y1 - L * math.sin(a)
        ax.add_patch(Polygon([(x1, y1), (bx - math.sin(a) * W, by + math.cos(a) * W),
                              (bx + math.sin(a) * W, by - math.cos(a) * W)], closed=True, fc=INK, zorder=3))
        if label:
            (p, q) = pts[li], pts[li + 1]
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=7.6, style="italic",
                    ha=ha, va="bottom", zorder=4)

    def diamond(x, y, s=0.34):
        ax.add_patch(Polygon([(x, y + s), (x + s * 1.3, y), (x, y - s), (x - s * 1.3, y)], closed=True, fc="white",
                             ec=INK, lw=0.9, zorder=3))
        return {"t": y + s, "b": y - s, "l": x - s * 1.3, "r": x + s * 1.3}

    def bar(x0, x1, y):
        ax.add_patch(Rectangle((x0, y - 0.08), x1 - x0, 0.16, fc=INK, zorder=3))

    def flow_final(x, y, r=0.2):
        ax.add_patch(plt.Circle((x, y), r, fc="white", ec=INK, lw=0.9, zorder=3))
        d = r * 0.7
        ax.plot([x - d, x + d], [y - d, y + d], color=INK, lw=0.9, zorder=4)
        ax.plot([x - d, x + d], [y + d, y - d], color=INK, lw=0.9, zorder=4)

    # başlangıç ve hazırlık
    ax.add_patch(plt.Circle((cx, 19.6), 0.24, color=INK, zorder=3))
    a1 = node(cx, 18.6, "Görüntü havuzunu kur (temiz + düşük ışık, sis, bulanıklık)", 9.0)
    a2 = node(cx, 17.4, "Mutant tanımlarını üret (işleç × katman × şiddet × örnek)", 9.0)
    a3 = node(cx, 16.2, "Özgün modeli havuzda çalıştır; tespitleri önbelleğe yaz", 9.0)
    arr([(cx, 19.36), (cx, a1["t"])])
    arr([(cx, a1["b"]), (cx, a2["t"])])
    arr([(cx, a2["b"]), (cx, a3["t"])])
    # mutant döngüsü
    merge_y = 15.1
    d1 = diamond(cx, 14.35)
    arr([(cx, a3["b"]), (cx, d1["t"])])
    ax.text(cx - 0.6, 14.35, "işlenmemiş mutant var mı?", fontsize=7.6, style="italic", ha="right", va="center")
    bx = cx + 6.4
    b1 = node(bx, 13.35, "Mutantı üret: build(s)", 4.6)
    b2 = node(bx, 12.15, "Havuzda çalıştır; önbelleğe yaz", 4.6)
    arr([(d1["r"], 14.35), (bx, 14.35), (bx, b1["t"])], "[evet]", li=0, off=(0.0, 0.05))
    arr([(bx, b1["b"]), (bx, b2["t"])])
    xr = b2["r"] + 0.5
    arr([(b2["r"], b2["y"]), (xr, b2["y"]), (xr, merge_y), (cx, merge_y)])
    c1 = node(cx, 12.6, "(mutant, görüntü) için C / L / G matrisini hesapla", 6.4)
    arr([(cx, d1["b"]), (cx, c1["t"])], "[hayır]", off=(0.12, -0.1))
    # çatallanma
    fy = 11.55
    bar(cx - 6.2, cx + 6.2, fy)
    arr([(cx, c1["b"]), (cx, fy + 0.08)])
    L, R = cx - 4.6, cx + 4.6
    l1 = node(L, 10.4, "Test kümesi stratejilerini örnekle\n(T-R, T-K, T-B; 10 tekrar)", 6.4, 1.0)
    l2 = node(L, 8.95, "MS_img ve MS_obj hesapla\n(önbellekten; model çalışmaz)", 6.4, 1.0)
    l3 = node(L, 7.5, "Kruskal–Wallis ve Â12 ile\nstratejileri karşılaştır (H1, H2)", 6.4, 1.0)
    arr([(L, fy - 0.08), (L, l1["t"])])
    arr([(L, l1["b"]), (L, l2["t"])])
    arr([(L, l2["b"]), (L, l3["t"])])
    r1 = node(R, 10.4, "Prob kümesinde (P) yayılma oranı r\nve hasar d hesapla", 6.4, 1.0)
    arr([(R, fy - 0.08), (R, r1["t"])])
    d2 = diamond(R, 9.15)
    arr([(R, r1["b"]), (R, d2["t"])])
    ax.text(d2["l"] - 0.1, 9.15, "r = 0 ?", fontsize=7.6, style="italic", ha="right", va="center")
    e1 = node(R + 3.35, 9.15, "Eşdeğer aday", 2.2, 0.62)
    arr([(d2["r"], 9.15), (e1["l"], 9.15)], "[evet]", off=(-0.35, 0.03))
    flow_final(e1["r"] + 0.45, 9.15)
    arr([(e1["r"], 9.15), (e1["r"] + 0.25, 9.15)])
    d3 = diamond(R, 7.95)
    arr([(R, d2["b"]), (R, d3["t"])], "[hayır]", off=(0.12, -0.12))
    ax.text(d3["l"] - 0.1, 7.95, "d ≥ 0,9 ?", fontsize=7.6, style="italic", ha="right", va="center")
    e2 = node(R + 3.35, 7.95, "Önemsiz", 2.2, 0.62)
    arr([(d3["r"], 7.95), (e2["l"], 7.95)], "[evet]", off=(-0.35, 0.03))
    flow_final(e2["r"] + 0.45, 7.95)
    arr([(e2["r"], 7.95), (e2["r"] + 0.25, 7.95)])
    r2 = node(R, 6.55, "k yapılandırma seç: rastgele,\ntabakalı, kümeleme, GA", 6.4, 1.0)
    arr([(R, d3["b"]), (R, r2["t"])], "[hayır]", off=(0.12, -0.12))
    r3 = node(R, 5.1, "Ayrı test kümelerinde Kendall τ\nve göreli maliyet C(S) hesapla (H3)", 6.4, 1.0)
    arr([(R, r2["b"]), (R, r3["t"])])
    jy = 3.95
    bar(cx - 6.2, cx + 6.2, jy)
    arr([(L, l3["b"]), (L, jy + 0.08)])
    arr([(R, r3["b"]), (R, jy + 0.08)])
    z = node(cx, 2.9, "Sonuçları CSV / JSON olarak yaz; koşul ve işleç özetlerini üret", 9.0)
    arr([(cx, jy - 0.08), (cx, z["t"])])
    ax.add_patch(plt.Circle((cx, 1.65), 0.27, fc="white", ec=INK, lw=1.0, zorder=3))
    ax.add_patch(plt.Circle((cx, 1.65), 0.17, color=INK, zorder=4))
    arr([(cx, z["b"]), (cx, 1.92)])
    save(fig, "sekil10_aktivite.png")


# =========================================================== Şekil 5: paket bağımlılıkları
def package_deps():
    """odmut paketinin modül bağımlılıklarını kaynak koddaki import satırlarından çıkarıp çizer."""
    import ast
    import sys as _sys
    root = Path(__file__).resolve().parents[2] / "odmut"
    mods = sorted(p.stem for p in root.glob("*.py") if p.stem != "__init__")
    edges, ext = [], {}
    pretty = {"cv2": "OpenCV", "numpy": "NumPy", "pandas": "pandas", "scipy": "SciPy", "torch": "PyTorch",
              "ultralytics": "Ultralytics", "yaml": "YAML", "matplotlib": "Matplotlib", "PIL": "Pillow",
              "sklearn": "scikit-learn"}
    for m in mods:
        tree = ast.parse((root / f"{m}.py").read_text(encoding="utf-8"))
        deps, libs = set(), set()
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.ImportFrom):
                if n.level == 1 and n.module:
                    deps.add(n.module.split(".")[0])
                elif n.module and n.module.startswith("odmut."):
                    deps.add(n.module.split(".")[1])
                elif n.level == 0 and n.module:
                    names.append(n.module.split(".")[0])
            elif isinstance(n, ast.Import):
                names += [a.name.split(".")[0] for a in n.names]
            for nm in names:
                if nm not in _sys.stdlib_module_names and nm != "odmut" and nm != "__future__":
                    libs.add(pretty.get(nm, nm))
        edges += [(m, d) for d in sorted(deps) if d in mods]
        ext[m] = sorted(libs)

    pos = {  # (merkez x, merkez y)
        "mutants": (6.2, 14.6), "selection": (12.0, 14.6), "stats": (15.6, 14.6),
        "operators": (6.2, 11.0), "scoring": (12.0, 11.0),
        "inference": (6.2, 7.4), "data": (2.2, 7.4), "matching": (12.0, 7.4), "testsets": (15.6, 7.4),
        "corruptions": (2.2, 3.8), "types": (6.2, 3.8), "training_faults": (12.6, 3.8),
    }
    W, H = 3.0, 1.7
    fig, ax = canvas(9.0, 9.6)
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 19.2)
    ax.add_patch(Rectangle((0.3, 2.3), 17.4, 14.1, fill=False, ec=INK, lw=1.0, ls=(0, (6, 3)), zorder=0))
    ax.add_patch(Rectangle((0.3, 16.4), 4.4, 0.9, fc=HEAD, ec=INK, lw=1.0, zorder=1))
    ax.text(2.5, 16.85, "odmut/ (paket)", ha="center", va="center", fontsize=10, fontweight="bold")

    def pbox(name, cx, cy):
        x, y = cx - W / 2, cy - H / 2
        ax.add_patch(Rectangle((x, y + H), 1.1, 0.34, fc=HEAD, ec=INK, lw=0.9, zorder=3))
        ax.add_patch(Rectangle((x, y), W, H, fc=FILL, ec=INK, lw=0.9, zorder=2))
        ax.text(cx, cy + 0.28, name, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
        libs = ext[name]
        if not libs:
            lib = "yalnız standart kütüphane"
        elif len(libs) > 2:
            lib = ", ".join(libs[:2]) + ",\n" + ", ".join(libs[2:])
        else:
            lib = ", ".join(libs)
        ax.text(cx, cy - 0.42, lib, ha="center", va="center", fontsize=6.6, color="#555", zorder=4, linespacing=1.15)

    for m, (cx, cy) in pos.items():
        pbox(m, cx, cy)

    def arrow(pts):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = math.atan2(y1 - y0, x1 - x0)
        ax.plot([x1 - 0.26 * math.cos(a) + 0.12 * math.sin(a), x1, x1 - 0.26 * math.cos(a) - 0.12 * math.sin(a)],
                [y1 - 0.26 * math.sin(a) - 0.12 * math.cos(a), y1, y1 - 0.26 * math.sin(a) + 0.12 * math.cos(a)],
                color=INK, lw=0.9, zorder=4)

    def top(m):
        return pos[m][0], pos[m][1] + H / 2

    def bot(m):
        return pos[m][0], pos[m][1] - H / 2

    for a_, b_ in edges:
        (ax_, ay_), (bx_, by_) = pos[a_], pos[b_]
        if (a_, b_) == ("mutants", "inference"):          # operators kutusunun solundan dolan
            arrow([(ax_ - W / 2, ay_), (ax_ - W / 2 - 0.45, ay_), (ax_ - W / 2 - 0.45, by_), (bx_ - W / 2, by_)])
        elif (a_, b_) == ("selection", "stats"):
            arrow([(ax_ + W / 2, ay_), (bx_ - W / 2, by_)])
        elif (a_, b_) in (("data", "types"), ("matching", "types"), ("testsets", "types")):
            tx = {"data": bx_ - 0.35, "matching": bx_ + 0.4, "testsets": bx_ + 1.1}[a_]
            sx = ax_ + (0.6 if bx_ > ax_ else -0.6)
            arrow([(sx, ay_ - H / 2), (tx, by_ + H / 2)])
        elif ax_ == bx_:
            arrow([(ax_, ay_ - H / 2), (bx_, by_ + H / 2)])
        else:
            sx = ax_ + (0.6 if bx_ > ax_ else -0.6)
            tx = bx_ + (-0.6 if bx_ > ax_ else 0.6)
            arrow([(sx, ay_ - H / 2), (tx, by_ + H / 2)])
    ax.text(9.0, 1.55, "Kesikli ok: «import» bağımlılığı (okun ucundaki modül kullanılır). İkinci satır: modülün kullandığı dış kütüphaneler.",
            ha="center", fontsize=7.8, style="italic")
    # betik ve testler
    for txt, cx in (("scripts/run_pilot.py, demo.py", 5.2), ("tests/", 13.4)):
        ax.add_patch(Rectangle((cx - 3.0, 17.7), 6.0, 1.0, fc=FILL, ec=INK, lw=0.9, zorder=2))
        ax.text(cx, 18.2, txt, ha="center", va="center", fontsize=9, fontweight="bold")
        arrow([(cx, 17.7), (cx, 16.4)])
        ax.text(cx + 0.15, 17.0, "«import»", fontsize=7.4, style="italic")
    save(fig, "sekil5_paket.png")


# =========================================================== Şekil 6: kullanım durumu
def use_case():
    from matplotlib.patches import Ellipse
    fig, ax = canvas(8.8, 7.0)
    ax.set_xlim(0, 17.6)
    ax.set_ylim(0, 14.0)
    ax.add_patch(Rectangle((4.0, 0.5), 13.0, 12.9, fill=False, ec=INK, lw=1.0, zorder=0))
    ax.text(10.5, 13.0, "odmut", ha="center", va="center", fontsize=10.5, fontweight="bold")

    def actor(x, y, name):
        ax.add_patch(plt.Circle((x, y + 1.0), 0.28, fc="white", ec=INK, lw=1.0, zorder=3))
        ax.plot([x, x], [y + 0.72, y - 0.2], color=INK, lw=1.0)
        ax.plot([x - 0.5, x + 0.5], [y + 0.45, y + 0.45], color=INK, lw=1.0)
        ax.plot([x, x - 0.45], [y - 0.2, y - 1.0], color=INK, lw=1.0)
        ax.plot([x, x + 0.45], [y - 0.2, y - 1.0], color=INK, lw=1.0)
        ax.text(x, y - 1.4, name, ha="center", va="top", fontsize=8.6, fontweight="bold")

    def uc(x, y, text, w=5.6, h=1.05):
        ax.add_patch(Ellipse((x, y), w, h * 1.25, fc=FILL, ec=INK, lw=0.9, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.8, zorder=3)
        return (x, y, w, h * 1.25)

    def assoc(a, uc_):
        ax.plot([a[0] + 0.5, uc_[0] - uc_[2] / 2 * 0.98], [a[1] + 0.2, uc_[1]], color=INK, lw=0.8, zorder=1)

    def dep(p, q, label):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8, ls=(0, (4, 3))), zorder=1)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, label, ha="center", va="bottom", fontsize=7.2,
                style="italic", bbox=dict(fc="white", ec="none", pad=0.2))

    me = (1.6, 7.0)
    actor(*me, "Araştırmacı\n(test mühendisi)")
    LX, RX = 7.6, 14.0
    rows = [("Görüntü havuzunu kur (İG1)", 11.4), ("Mutant tanımlarını üret (İG2)", 9.9),
            ("Mutantları çalıştır, çıktıları\nönbelleğe yaz (İG3)", 8.4), ("Test kümesi örnekle:\nT-R, T-K, T-B (İG6)", 6.9),
            ("Test kümesini skorla:\nMS_img, MS_obj (İG5)", 5.4), ("Mutant alt kümesi seç (İG7)", 3.9),
            ("Eğitim düzeyi hatalı veri\nüret (E1-E4, İG8)", 2.4)]
    L = {}
    for text, y in rows:
        L[text.split(" (")[0].split("\n")[0]] = uc(LX, y, text)
        assoc((me[0], me[1]), L[text.split(" (")[0].split("\n")[0]])
    ucs = list(L.values())
    h_ = uc(RX, 6.2, "C / L / G sayılarını\nhesapla (İG4)", w=5.0)
    i_ = uc(RX, 4.6, "Hayatta kalan mutantları\nlistele", w=5.0)
    j_ = uc(RX, 3.0, "Prob filtresi uygula", w=5.0)
    score, sel = ucs[4], ucs[5]
    dep((score[0] + score[2] / 2 * 0.95, score[1] + 0.2), (h_[0] - h_[2] / 2 * 0.95, h_[1] - 0.2), "«include»")
    dep((i_[0] - i_[2] / 2 * 0.95, i_[1] + 0.2), (score[0] + score[2] / 2 * 0.9, score[1] - 0.35), "«extend»")
    dep((sel[0] + sel[2] / 2 * 0.95, sel[1] - 0.1), (j_[0] - j_[2] / 2 * 0.95, j_[1] + 0.1), "«include»")
    save(fig, "sekil6_kullanim.png")


# =========================================================== Şekil 8: öldürme kararı sıralama diyagramı
def sequence_scoring():
    fig, ax = canvas(8.8, 9.8)
    ax.set_xlim(0, 17.6)
    ax.set_ylim(0, 19.6)
    parts = ["run_pilot.py", "scoring", "CountMatrix", "scipy.stats"]
    xs = [2.4, 7.0, 12.0, 16.0]
    top, bottom = 18.9, 0.8
    for x, p in zip(xs, parts):
        ax.add_patch(Rectangle((x - 1.4, top - 0.4), 2.8, 0.8, fc=HEAD, ec=INK, lw=0.9, zorder=3))
        ax.text(x, top, p, ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=4)
        ax.plot([x, x], [top - 0.4, bottom], color="#888", lw=0.8, ls=(0, (4, 3)), zorder=0)

    def act(i, y0, y1):
        ax.add_patch(Rectangle((xs[i] - 0.1, y1), 0.2, y0 - y1, fc="white", ec=INK, lw=0.8, zorder=2))

    def msg(i, j, y, text, ret=False, fs=7.8):
        if i == j:
            x = xs[i] + 0.1
            ax.plot([x, x + 0.6, x + 0.6, x + 0.03], [y, y, y - 0.35, y - 0.35], color=INK, lw=0.8, zorder=3)
            ax.add_patch(Polygon([(x, y - 0.35), (x + 0.2, y - 0.27), (x + 0.2, y - 0.43)], closed=True, fc=INK, zorder=3))
            ax.text(x + 0.75, y - 0.17, text, fontsize=fs, va="center", zorder=4, bbox=dict(fc="white", ec="none", pad=0.2))
            return
        s = 1 if j > i else -1
        x0, x1 = xs[i] + 0.1 * s, xs[j] - 0.1 * s
        ax.plot([x0, x1], [y, y], color=INK, lw=0.8, ls=(0, (4, 3)) if ret else "-", zorder=3)
        if ret:
            ax.plot([x1 - 0.22 * s, x1, x1 - 0.22 * s], [y + 0.1, y, y - 0.1], color=INK, lw=0.8, zorder=3)
        else:
            ax.add_patch(Polygon([(x1, y), (x1 - 0.22 * s, y + 0.1), (x1 - 0.22 * s, y - 0.1)], closed=True, fc=INK, zorder=3))
        ax.text((x0 + x1) / 2, y + 0.07, text, ha="center", va="bottom", fontsize=fs, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.15))

    def frame(x0, x1, y0, y1, kw, guard):
        ax.add_patch(Rectangle((x0, y1), x1 - x0, y0 - y1, fill=False, ec=INK, lw=0.9, zorder=1))
        ax.add_patch(Polygon([(x0, y0), (x0 + 0.95, y0), (x0 + 0.95, y0 - 0.25), (x0 + 0.8, y0 - 0.4), (x0, y0 - 0.4)],
                             closed=True, fc="white", ec=INK, lw=0.9, zorder=4))
        ax.text(x0 + 0.1, y0 - 0.2, kw, fontsize=7.8, fontweight="bold", va="center", zorder=5)
        ax.text(x0 + 1.1, y0 - 0.2, guard, fontsize=7.6, va="center", style="italic", zorder=5)

    R = xs[-1] + 1.3
    act(0, 18.0, 1.9)
    # --- MS_img
    act(1, 17.8, 8.3)
    msg(0, 1, 17.8, "ms_img(cm, T)")
    act(2, 16.9, 16.35)
    msg(1, 2, 16.9, "configs(rows): örnekleri yapılandırmaya göre grupla")
    msg(2, 1, 16.4, "{config_id: satırlar}", ret=True)
    act(2, 15.7, 15.15)
    msg(1, 2, 15.7, "instance_killed(T): en az bir görüntüde L + G > 0")
    msg(2, 1, 15.2, "öldürüldü[örnek]: bool[]", ret=True)
    frame(0.35, R, 14.6, 9.1, "loop", "[her yapılandırma g; k = öldürülen örnek sayısı]")
    frame(xs[1] + 0.35, R - 0.2, 13.9, 9.55, "alt", "[g rastgele işleç]")
    act(3, 13.1, 12.6)
    msg(1, 3, 13.1, "binomtest(k, n = 5, 0,5, \"greater\")")
    msg(3, 1, 12.6, "p", ret=True)
    msg(1, 1, 12.05, "öldü_g ← (p < 0,05)", fs=7.6)
    ax.plot([xs[1] + 0.35, R - 0.2], [11.1, 11.1], color=INK, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.text(xs[1] + 0.5, 10.5, "[deterministik]   öldü_g ← (k > 0)", fontsize=7.6, style="italic", va="center")
    msg(1, 0, 8.6, "MS_img = |öldürülen| / |yapılandırmalar|", ret=True)
    # --- MS_obj
    act(1, 7.7, 4.0)
    msg(0, 1, 7.7, "ms_obj(cm, T)")
    act(2, 6.8, 6.25)
    msg(1, 2, 6.8, "damage(T)")
    msg(2, 1, 6.3, "(ΣL + ΣG) / (ΣC + ΣL + ΣG), her örnek için", ret=True)
    msg(1, 1, 5.6, "yapılandırma içinde örnekleri ortala", fs=7.6)
    msg(1, 1, 4.8, "yapılandırmalar üzerinden ortala", fs=7.6)
    msg(1, 0, 4.2, "MS_obj", ret=True)
    # --- hayatta kalanlar
    act(1, 3.3, 2.2)
    msg(0, 1, 3.3, "surviving_configs(cm, T)")
    msg(1, 0, 2.3, "hiçbir görüntüde fark yaratmayan yapılandırmalar", ret=True)
    save(fig, "sekil8_siralama_skor.png")


# =========================================================== Şekil 9: mutantın durum makinesi
def state_machine():
    fig, ax = canvas(8.8, 7.8)
    ax.set_xlim(0, 17.6)
    ax.set_ylim(0, 15.6)

    def state(x, y, text, w=3.8, h=1.1):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc=FILL,
                                    ec=INK, lw=0.9, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.4, zorder=4)
        return {"x": x, "y": y, "w": w, "h": h}

    def arr(pts):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=INK, lw=0.9, zorder=2)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = math.atan2(y1 - y0, x1 - x0)
        Lh, Wh = 0.24, 0.11
        bx, by = x1 - Lh * math.cos(a), y1 - Lh * math.sin(a)
        ax.add_patch(Polygon([(x1, y1), (bx - math.sin(a) * Wh, by + math.cos(a) * Wh),
                              (bx + math.sin(a) * Wh, by - math.cos(a) * Wh)], closed=True, fc=INK, zorder=4))

    def lab(x, y, text, ha="left", fs=7.4):
        ax.text(x, y, text, fontsize=fs, style="italic", ha=ha, va="center", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.2))

    cx = 4.2
    ax.add_patch(plt.Circle((cx, 14.9), 0.25, color=INK, zorder=3))
    s1 = state(cx, 13.2, "Tanımlı\n(MutantSpec)")
    s2 = state(cx, 10.9, "Üretildi\n(Detector)")
    s3 = state(cx, 8.6, "Çalıştırıldı")
    arr([(cx, 14.65), (cx, s1["y"] + 0.55)]); lab(cx + 0.2, 14.0, "generate_specs()")
    arr([(cx, s1["y"] - 0.55), (cx, s2["y"] + 0.55)]); lab(cx + 0.2, 12.05, "MutantFactory.build(s)")
    arr([(cx, s2["y"] - 0.55), (cx, s3["y"] + 0.55)]); lab(cx + 0.2, 9.75, "Detector.predict(havuz)")
    # not kutusu
    ax.add_patch(Rectangle((cx - 2.5, 5.5), 5.0, 1.3, fill=False, ec=INK, lw=0.8, ls=(0, (4, 3)), zorder=2))
    ax.text(cx, 6.15, "Not: önbellekte has(mutant_id) = True\nise mutant yeniden çalıştırılmaz\n(kesintiden devam)", ha="center",
            va="center", fontsize=7.4, style="italic", linespacing=1.3)

    # önbellek bileşik durumu
    X0, X1, Y0, Y1 = 8.0, 17.2, 0.6, 13.0
    ax.add_patch(FancyBboxPatch((X0, Y0), X1 - X0, Y1 - Y0, boxstyle="round,pad=0,rounding_size=0.5", fill=False,
                                ec=INK, lw=1.0, zorder=1))
    ax.text(X0 + 0.3, Y1 - 0.5, "Önbellekte (OutputCache.put)", fontsize=8.8, fontweight="bold", va="center")
    ax.text(X1 - 0.3, Y1 - 0.5, "iki bağımsız bölge", fontsize=7.4, style="italic", ha="right", va="center")
    ax.plot([X0, X1], [6.9, 6.9], color=INK, lw=0.9, ls=(0, (6, 3)), zorder=1)
    arr([(s3["x"] + s3["w"] / 2, s3["y"]), (X0, s3["y"])]); lab(7.05, s3["y"] + 0.45, "put(mutant_id)", ha="center")
    mx = 12.6
    # bölge 1
    ax.text(X0 + 0.3, 11.7, "Bölge 1 – skorlama (her test kümesi T için)", fontsize=7.8, style="italic", va="center")
    d1 = (X0 + 1.5, 10.7)
    ax.add_patch(plt.Circle(d1, 0.2, color=INK, zorder=3))
    sd = state(mx, 9.6, "Değerlendirilmedi", w=3.6)
    sk = state(10.0, 7.9, "Öldürüldü", w=3.2)
    sh = state(15.0, 7.9, "Hayatta", w=3.2)
    arr([(d1[0] + 0.2, d1[1]), (mx, d1[1]), (mx, sd["y"] + 0.55)])
    lab(X1 - 0.3, 10.45, "rastgele işleçte: binom p < 0,05", ha="right", fs=7.0)
    arr([(mx - 1.0, sd["y"] - 0.55), (sk["x"] + 0.3, sk["y"] + 0.55)])
    lab(10.65, 9.5, "L + G > 0\n(en az bir görüntüde)", ha="right", fs=7.0)
    arr([(mx + 1.0, sd["y"] - 0.55), (sh["x"] - 0.3, sh["y"] + 0.55)])
    lab(15.0, 8.85, "aksi halde", ha="left", fs=7.2)
    # bölge 2
    ax.text(X0 + 0.3, 6.45, "Bölge 2 – prob filtresi (|P| = 30 görüntü)", fontsize=7.8, style="italic", va="center")
    d2 = (X0 + 1.5, 5.6)
    ax.add_patch(plt.Circle(d2, 0.2, color=INK, zorder=3))
    sp = state(mx, 4.6, "Prob değerlendirmesi", w=4.2)
    se = state(9.6, 2.0, "Eşdeğer aday", w=2.8)
    st_ = state(12.6, 2.0, "Önemsiz", w=2.4)
    sa = state(15.6, 2.0, "Aday (kept)", w=2.6)
    arr([(d2[0] + 0.2, d2[1]), (mx, d2[1]), (mx, sp["y"] + 0.55)])
    arr([(mx - 1.2, sp["y"] - 0.55), (se["x"] + 0.5, se["y"] + 0.55)]); lab(10.0, 3.5, "r = 0", ha="center", fs=7.2)
    arr([(mx, sp["y"] - 0.55), (st_["x"], st_["y"] + 0.55)]); lab(12.75, 3.5, "d ≥ 0,9", ha="left", fs=7.2)
    arr([(mx + 1.2, sp["y"] - 0.55), (sa["x"] - 0.4, sa["y"] + 0.55)]); lab(14.9, 3.5, "diğer", ha="center", fs=7.2)
    save(fig, "sekil9_durum.png")


if __name__ == "__main__":
    class_core()
    class_operators()
    package_deps()
    use_case()
    sequence()
    sequence_scoring()
    state_machine()
    activity()
