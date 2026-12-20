"""İşleç testleri: gerçek YOLOv8n ağırlıkları üzerinde (yolov8n.pt gerekir)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from odmut.inference import Detector, RunConfig
from odmut.mutants import CONFIG_OPERATORS, TARGET_CONVS, MutantSpec, generate_specs
from odmut.operators import MODEL_OPERATORS
from odmut.training_faults import e1_delete_labels, e2_shift_labels, make_faulty_dataset

WEIGHTS = Path(__file__).resolve().parents[1] / "yolov8n.pt"
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="yolov8n.pt bulunamadı")


@pytest.fixture
def net():
    from ultralytics import YOLO
    m = YOLO(str(WEIGHTS)).model.eval()
    return m


def _bn_preact(net, target, x):
    """Hedef Conv modülünün aktivasyon öncesi (BN çıkışı) değerleri."""
    out = {}
    mod = net.get_submodule(target)

    def keep(_m, _i, o):  # None döndürmeli: aksi hâlde çıktı değiştirilir ve yerinde SiLU kopyayı bozar
        out["z"] = o.detach().clone()

    h = mod.bn.register_forward_hook(keep)
    with torch.no_grad():
        net(x)
    h.remove()
    return out["z"]


X = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(0))
TGT = TARGET_CONVS["neck"]


def test_neb_zeroes_selected_filters(net):
    from ultralytics import YOLO
    MODEL_OPERATORS["NEB"].apply(net, TGT, "high", np.random.default_rng(1))
    z = _bn_preact(net, TGT, X)
    zero_ch = (z.abs().amax(dim=(0, 2, 3)) == 0).sum().item()
    assert zero_ch == round(0.30 * z.shape[1])


def test_nai_negates_preactivation(net):
    from ultralytics import YOLO
    ref = _bn_preact(YOLO(str(WEIGHTS)).model.eval(), TGT, X)
    rng = np.random.default_rng(2)
    MODEL_OPERATORS["NAI"].apply(net, TGT, "mid", rng)
    z = _bn_preact(net, TGT, X)
    flipped = [c for c in range(z.shape[1]) if torch.allclose(z[:, c], -ref[:, c], atol=1e-4)
               and not torch.allclose(z[:, c], ref[:, c], atol=1e-4)]
    assert len(flipped) == round(0.15 * z.shape[1])


def test_ns_swaps_channels(net):
    from ultralytics import YOLO
    ref = _bn_preact(YOLO(str(WEIGHTS)).model.eval(), TGT, X)
    MODEL_OPERATORS["NS"].apply(net, TGT, "low", np.random.default_rng(3))
    z = _bn_preact(net, TGT, X)
    changed = [c for c in range(z.shape[1]) if not torch.allclose(z[:, c], ref[:, c], atol=1e-5)]
    assert len(changed) >= 2 and len(changed) % 2 == 0
    for c in changed:  # her değişen kanal başka bir kanalın özgün değeridir
        assert any(torch.allclose(z[:, c], ref[:, d], atol=1e-5) for d in changed if d != c)


def test_gf_and_ws_are_seeded_and_change_weights(net):
    from ultralytics import YOLO
    w0 = net.get_submodule(TGT).conv.weight.clone()
    MODEL_OPERATORS["GF"].apply(net, TGT, "low", np.random.default_rng(7))
    w1 = net.get_submodule(TGT).conv.weight.clone()
    assert not torch.equal(w0, w1)
    net2 = YOLO(str(WEIGHTS)).model.eval()
    MODEL_OPERATORS["GF"].apply(net2, TGT, "low", np.random.default_rng(7))
    assert torch.equal(w1, net2.get_submodule(TGT).conv.weight)   # aynı tohum -> aynı mutant
    net3 = YOLO(str(WEIGHTS)).model.eval()
    MODEL_OPERATORS["WS"].apply(net3, TGT, "low", np.random.default_rng(7))
    w3 = net3.get_submodule(TGT).conv.weight
    assert torch.allclose(w3.sum(dim=(1, 2, 3)), w0.sum(dim=(1, 2, 3)), atol=1e-4)  # karıştırma toplamı korur
    assert not torch.equal(w3, w0)


def test_ld_replaces_bottleneck_with_identity(net):
    MODEL_OPERATORS["LD"].apply(net, "model.15.m.0", None, np.random.default_rng(0))
    assert isinstance(net.get_submodule("model.15.m.0"), torch.nn.Identity)
    with torch.no_grad():
        net(X)  # ağ hâlâ çalışır


def test_config_operators_change_run_config():
    base = RunConfig()
    assert CONFIG_OPERATORS["RGB2BGR"].configure(base).channel_swap
    assert CONFIG_OPERATORS["NORM-skip"].configure(base).norm_mode == "skip"
    assert CONFIG_OPERATORS["THR-conf0.45"].configure(base).conf == 0.45
    assert CONFIG_OPERATORS["THR-nms0.9"].configure(base).iou == 0.90
    assert CONFIG_OPERATORS["RES-320"].configure(base).imgsz == 320
    assert CONFIG_OPERATORS["RES-aspect"].configure(base).aspect_distort


def test_normalization_hook_scales_network_input():
    from ultralytics import YOLO
    seen = []
    yolo = YOLO(str(WEIGHTS))
    det = Detector(yolo, RunConfig(norm_mode="double", imgsz=320), device="cpu")
    h = yolo.model.model[0].register_forward_pre_hook(lambda _m, a: seen.append(float(a[0].max())))
    det.predict([np.full((320, 320, 3), 255, np.uint8)])
    h.remove()
    det.close()
    assert seen and seen[0] == pytest.approx(1 / 255, rel=1e-3)   # 1.0 / 255


def test_spec_ids_and_pool_size():
    specs = generate_specs()
    assert len({s.mutant_id for s in specs}) == len(specs)
    assert len(specs) == 97 and len({s.config_id for s in specs}) == 49
    assert MutantSpec("GF", "model", "neck", TGT, "low", 3).seed == MutantSpec("GF", "model", "neck", TGT, "low", 3).seed


def test_training_faults(tmp_path):
    rng = np.random.default_rng(0)
    lab = np.array([[0, .5, .5, .2, .2], [1, .3, .3, .1, .1], [0, .7, .7, .1, .1]])
    assert len(e1_delete_labels(lab, rng, {0}, ratio=1.0)) == 1
    shifted = e2_shift_labels(lab, rng)
    assert shifted.shape == lab.shape and not np.allclose(shifted, lab)
    import cv2
    (tmp_path / "src/images").mkdir(parents=True)
    (tmp_path / "src/labels").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "src/images/a.jpg"), np.full((64, 64, 3), 200, np.uint8))
    cv2.imwrite(str(tmp_path / "src/images/b.jpg"), np.full((64, 64, 3), 10, np.uint8))
    for n in "ab":
        (tmp_path / f"src/labels/{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    st = make_faulty_dataset(tmp_path / "src", tmp_path / "dst", "E3", seed=0)
    assert st["dropped_images"] == 1 and st["images"] == 1
