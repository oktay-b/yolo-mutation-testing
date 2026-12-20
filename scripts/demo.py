"""Sistemi tek bir görüntü üzerinde gözle görülür biçimde gösteren demo.

Aynı görüntüyü önce özgün YOLOv8n modeline, sonra seçilen mutantlara (bilerek
bozulmuş kopyalara) verir. Her mutant için şunları çizer ve yazdırır:
  yeşil kutu    : özgün modelin de bulduğu ve mutantın hâlâ bulduğu nesne (C)
  kırmızı kesik : özgün modelin bulduğu ama mutantın KAÇIRDIĞI nesne (L)
  turuncu kutu  : mutantın uydurduğu, gerçekte olmayan HAYALET tespit (G)
L + G > 0 ise mutant bu görüntüde "öldürülmüştür" (test hatayı yakalamıştır).

Kullanım:
  python scripts/demo.py
  python scripts/demo.py --image 000000000308 --mutants NEB__neck__high__i0 RGB2BGR__i0
Çıktı: docs/figures/demo_<görüntü>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odmut.data import read_yolo_labels  # noqa: E402
from odmut.inference import default_device  # noqa: E402
from odmut.matching import correct_objects, greedy_match  # noqa: E402
from odmut.mutants import MutantFactory, generate_specs  # noqa: E402

GREEN, RED, ORANGE, GRAY = "#1a9850", "#d73027", "#f46d43", "#9e9e9e"


def load(image_id: str):
    base = image_id.split("__")[0]
    coco = ROOT / "data/raw/coco128"
    path = coco / f"images/train2017/{image_id}.jpg" if image_id == base else ROOT / f"data/pool/{image_id}.jpg"
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    gt = read_yolo_labels(coco / f"labels/train2017/{base}.txt", w, h)
    return img, gt


def explain(gt, orig, mut, iou=0.5):
    """compare() ile aynı mantık; ayrıca hangi kutunun C, L, G olduğunu döndürür."""
    K = correct_objects(orig, gt, iou)
    mut_to_gt = greedy_match(mut, gt, iou)
    found = set(mut_to_gt.values())
    kept = [g for g in K if g in found]
    lost = [g for g in K if g not in found]
    rest = [i for i in range(len(mut)) if i not in mut_to_gt]
    ghosts = []
    if rest:
        left = mut.subset(np.array(rest))
        matched = greedy_match(left, orig, iou)
        ghosts = [rest[j] for j in range(len(rest)) if j not in matched]
    return K, kept, lost, ghosts


def draw_box(ax, box, color, label=None, dashed=False):
    x1, y1, x2, y2 = box
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                                   linewidth=2.2, linestyle="--" if dashed else "-"))
    if label:
        ax.text(x1 + 2, y1 - 4, label, color="white", fontsize=7, fontweight="bold",
                bbox=dict(facecolor=color, edgecolor="none", pad=1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="000000000308")
    ap.add_argument("--mutants", nargs="+",
                    default=["NEB__head__low__i0", "NEB__neck__high__i0", "RGB2BGR__i0"])
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()

    img, gt = load(args.image)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    specs = {s.mutant_id: s for s in generate_specs()}
    factory = MutantFactory(str(ROOT / "yolov8n.pt"), device=args.device)

    det = factory.original()
    names = det.yolo.names
    orig = det.predict([img])[0]
    det.close()

    print(f"\nGörüntü {args.image}: etikette {len(gt)} gerçek nesne var.")
    K = correct_objects(orig, gt)
    print(f"ÖZGÜN MODEL bunlardan {len(K)} tanesini doğru buldu "
          f"(toplam {len(orig)} tespit yaptı).\n")

    n = len(args.mutants) + 1
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.7), dpi=150)
    ax = axes[0]
    ax.imshow(rgb)
    for g in K:
        draw_box(ax, gt.boxes[g], GREEN, names[int(gt.classes[g])])
    ax.set_title(f"Özgün model\n{len(K)} nesneyi doğru buldu", fontsize=11)

    killed_total = 0
    for ax, mid in zip(axes[1:], args.mutants):
        det = factory.build(specs[mid])
        mut = det.predict([img])[0]
        det.close()
        _, kept, lost, ghosts = explain(gt, orig, mut)
        ax.imshow(rgb)
        for g in kept:
            draw_box(ax, gt.boxes[g], GREEN)
        for g in lost:
            draw_box(ax, gt.boxes[g], RED, "KAÇTI: " + names[int(gt.classes[g])], dashed=True)
        for i in ghosts:
            draw_box(ax, mut.boxes[i], ORANGE, "HAYALET: " + names[int(mut.classes[i])])
        dead = (len(lost) + len(ghosts)) > 0
        killed_total += dead
        damage = (len(lost) + len(ghosts)) / max(len(kept) + len(lost) + len(ghosts), 1)
        verdict = "ÖLDÜRÜLDÜ (hata yakalandı)" if dead else "HAYATTA (hata fark edilmedi)"
        ax.set_title(f"Mutant: {mid.rsplit('__i', 1)[0]}\nC={len(kept)}  L={len(lost)}  G={len(ghosts)}  →  {verdict}",
                     fontsize=9.5, color=RED if dead else GRAY)
        print(f"MUTANT {mid}")
        print(f"   hâlâ bulunan (C) = {len(kept)}, kaçırılan (L) = {len(lost)}, hayalet (G) = {len(ghosts)}")
        print(f"   hasar oranı = (L+G)/(C+L+G) = {damage:.2f}  →  {verdict}\n")

    for ax in axes:
        ax.axis("off")
    fig.suptitle("Yeşil: doğru bulunan   Kırmızı kesik: mutantın kaçırdığı   Turuncu: mutantın uydurduğu",
                 fontsize=10, y=0.02)
    fig.tight_layout()
    out = ROOT / f"docs/figures/demo_{args.image}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"Bu görüntü {len(args.mutants)} mutanttan {killed_total} tanesini öldürdü.")
    print("Resim kaydedildi:", out)


if __name__ == "__main__":
    main()
