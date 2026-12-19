"""Tests for vamr.wp3.conventions (src/vamr/wp3/README.md 4.5): EI-Nexus (y, x)+0.5 <-> hloc (x, y).
No EI-Nexus needed.

Run with:  python tests/test_wp3_conventions.py   (or `pytest tests/` if pytest is installed)
"""
import numpy as np

from vamr.wp3.conventions import einexus_to_hloc, hloc_to_einexus


def test_hand_made_example():
    # EI-Nexus: torch.nonzero(score)+0.5 -> pixel at row 10, column 20 is (y, x) = (10.5, 20.5)
    assert np.array_equal(einexus_to_hloc(np.array([[10.5, 20.5, 0.9]])), [[20.0, 10.0]])
    assert np.allclose(hloc_to_einexus(np.array([[20.0, 10.0]]), scores=[0.9]), [[10.5, 20.5, 0.9]])


def test_roundtrip():
    rng = np.random.default_rng(0)
    xy = rng.integers(0, [640, 480], size=(200, 2)).astype(float)
    assert np.array_equal(einexus_to_hloc(hloc_to_einexus(xy)), xy)


def test_accepts_two_columns_and_torch():
    import torch
    pos = torch.tensor([[0.5, 0.5], [479.5, 639.5]])
    assert np.array_equal(einexus_to_hloc(pos), [[0.0, 0.0], [639.0, 479.0]])


def test_default_score_and_dtype():
    out = hloc_to_einexus(np.zeros((3, 2)))
    assert out.shape == (3, 3) and out.dtype == np.float32 and np.all(out[:, 2] == 1)


def test_bad_shapes_raise():
    for fn, arg in ((einexus_to_hloc, np.zeros((5, 4))), (hloc_to_einexus, np.zeros((5, 3)))):
        try:
            fn(arg)
        except ValueError:
            continue
        raise AssertionError(f"{fn.__name__} accepted shape {arg.shape}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
