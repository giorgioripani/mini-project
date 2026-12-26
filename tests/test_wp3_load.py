"""Tests for vamr.wp3.load_einexus (src/vamr/wp3/README.md 4.1 "Done when").
Skipped without EI-Nexus or its checkpoints.

Run with:  python tests/test_wp3_load.py   (or `pytest tests/` if pytest is installed)
"""
import sys

import torch

from vamr.wp3.load_einexus import einexus_path, load_models, read_config

CFG = read_config()
HAVE_EINEXUS = all(einexus_path(CFG, k).exists() for k in ("ckpt_stage1", "ckpt_stage2", "model_config_mnn"))

try:
    import pytest
    needs_einexus = pytest.mark.skipif(not HAVE_EINEXUS, reason="third_party/EI-Nexus or its ckpts missing")
except ImportError:
    def needs_einexus(fn):
        return fn


def _run(matcher):
    cfg = read_config()
    cfg["matching"]["matcher"] = matcher
    m = load_models(cfg, device="cpu")  # raises on any missing / unexpected checkpoint key
    events = torch.randn(1, 16, 480, 640)
    mask = torch.zeros(1, 1, 480, 640, dtype=torch.bool)
    mask[..., 100:300, 200:500] = True   # keypoints may only appear where events are
    image = torch.rand(1, 1, 480, 640) * 255
    with torch.no_grad():
        fe = m["event_extractor"](events, mask)
        fi = m["image_extractor"](image)
        out = m["matcher"](fe, fi)
    return fe, fi, out


@needs_einexus
def test_mnn_loads_and_runs():
    fe, fi, out = _run("mnn")
    pos, desc = fe["sparse_positions"][0], fe["sparse_descriptors"][0]
    assert pos.shape[1] == 3 and desc.shape == (len(pos), 256)
    assert torch.allclose(desc.norm(dim=1), torch.ones(len(desc)), atol=1e-4)
    y, x = pos[:, 0] - 0.5, pos[:, 1] - 0.5          # EI-Nexus (y, x) + 0.5 convention
    # EI-Nexus dilates the event mask by one pixel (3x3 conv in EventExtractors.py) before masking the scores
    assert (y >= 99).all() and (y < 301).all() and (x >= 199).all() and (x < 501).all(), "keypoint outside mask"
    m0 = out["matches0"][0]
    assert m0.shape[-1] == len(pos) and int(m0.max()) < len(fi["sparse_positions"][0])


@needs_einexus
def test_lightglue_loads_and_runs():
    fe, fi, out = _run("lightglue")
    assert out["matches0"][0].shape[-1] == len(fe["sparse_positions"][0])


def test_auto_device_never_picks_mps():
    """auto = cuda if available, else cpu, on every OS; mps only when asked for (20x slower for WP3, D9)."""
    from vamr.wp3.load_einexus import resolve_device
    assert resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device("mps").type == "mps" and resolve_device("cpu").type == "cpu"


@needs_einexus
def test_silk_dependencies_not_imported():
    _run("mnn")
    assert not any(n in sys.modules for n in ("pytorch_lightning", "skimage", "jax"))


if __name__ == "__main__":
    if not HAVE_EINEXUS:
        print("SKIPPED: third_party/EI-Nexus or its checkpoints missing")
    else:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"PASS {name}")
