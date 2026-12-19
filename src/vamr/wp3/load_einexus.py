"""Load EI-Nexus (github.com/ZhonghuaYi/EI-Nexus_official, GPL-3.0) from third_party/EI-Nexus
(src/vamr/wp3/README.md, 4.1).

EI-Nexus is research code without an inference API. This module is the ONLY place that imports it. It
  - makes `core` (EI-Nexus's package) importable: third_party/EI-Nexus is APPENDED to sys.path, so its generic
    top-level folders (`utils`, `datasets`) never shadow other packages (e.g. E2VID's `utils` in WP2);
  - registers a stub for EI-Nexus's SiLK extractor: `core/modules/Extractors.py` imports it unconditionally, and it
    pulls in pytorch_lightning + scikit-image. We only use the SuperPoint checkpoints, so SiLK is never needed;
  - loads EI-Nexus's datasets/representations.py from its file path (no top-level `datasets` import);
  - builds EI-Nexus's wrapper modules and loads the released checkpoints STRICTLY: any missing or unexpected key
    raises, instead of silently running a half-initialised network.

Checkpoint pairing (decision D6 in WP3_notebook.ipynb): the stage-1 and stage-2 files contain DIFFERENT event
extractors, so the event extractor always comes from the checkpoint of the chosen matcher:
    matcher mnn       -> event extractor from ckpt_stage1 (MNN has no weights)
    matcher lightglue -> event extractor AND LightGlue from ckpt_stage2
The SuperPoint image extractor is the same in both (and byte-identical to hloc's superpoint_v1.pth).

Usage:
    from vamr.wp3.load_einexus import read_config, load_models
    cfg = read_config()
    models = load_models(cfg)   # {"event_extractor", "image_extractor", "matcher", "device", "matcher_type"}
"""
import importlib.util
import sys
import types
import warnings
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]          # mini-project/
DEFAULT_CONFIG = Path(__file__).with_name("wp3_configs.yaml")
SILK_MODULE = "core.modules.image_extractors.silk_extractor"
MATCHERS = ("mnn", "lightglue")


# ---------------------------------------------------------------------------------------------------------------------
# Config and paths
# ---------------------------------------------------------------------------------------------------------------------

def read_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read wp3_configs.yaml (fresh every call, like WP2's read_config)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg["matching"]["matcher"] not in MATCHERS:
        raise ValueError(f"matching.matcher must be one of {MATCHERS}, got {cfg['matching']['matcher']!r}")
    return cfg


def einexus_dir(cfg: dict) -> Path:
    return REPO_ROOT / cfg["paths"]["einexus_dir"]


def einexus_path(cfg: dict, key: str) -> Path:
    """A path from cfg["paths"] that is relative to the EI-Nexus folder (checkpoints, model configs)."""
    return einexus_dir(cfg) / cfg["paths"][key]


def resolve_device(device: str = "auto") -> torch.device:
    """auto = cuda if available, else cpu (as WP2). EI-Nexus's classes default to "cuda", so we always pass the
    device explicitly.

    Apple's GPU ("mps") is never chosen automatically, only when asked for: it gives the same poses as the CPU
    but a whole WP3 query is ~20x slower (44-56 s vs 2-2.6 s, M-series Mac, torch 2.4.1). Matching against
    every map frame is many tiny GPU calls, and one operator (aten::im2col) is not implemented on MPS at all,
    so it falls back to the CPU (WP3_notebook.ipynb, D9)."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------------------------------------------------
# Importing EI-Nexus
# ---------------------------------------------------------------------------------------------------------------------

def _setup_imports(cfg: dict) -> None:
    root = einexus_dir(cfg)
    if not (root / "core" / "modules" / "EIM.py").exists():
        raise FileNotFoundError(
            f"EI-Nexus not found in {root}. Clone it first (src/vamr/wp3/README.md, 4.1):\n"
            f"  git clone https://github.com/ZhonghuaYi/EI-Nexus_official.git {cfg['paths']['einexus_dir']}")
    if str(root) not in sys.path:
        sys.path.append(str(root))  # appended, not prepended: EI-Nexus must not shadow other packages
    if SILK_MODULE not in sys.modules:
        stub = types.ModuleType(SILK_MODULE)
        stub.__doc__ = "Stub registered by vamr.wp3.load_einexus: the SiLK checkpoints are not used."

        class SiLKModel:  # noqa: D401  same name as the real class, fails loudly if anyone builds it
            def __init__(self, *args, **kwargs):
                raise RuntimeError("SiLK is stubbed out by vamr.wp3.load_einexus; only SuperPoint checkpoints "
                                   "are supported (src/vamr/wp3/README.md, 4.1).")

        stub.SiLKModel = SiLKModel
        sys.modules[SILK_MODULE] = stub


def einexus_modules(cfg: dict) -> types.SimpleNamespace:
    """EI-Nexus's classes and helper functions we use (src/vamr/wp3/README.md, section 3)."""
    _setup_imports(cfg)
    with warnings.catch_warnings():
        # EI-Nexus's LightGlue uses torch.cuda.amp.custom_fwd, deprecated in our torch: harmless, but it fills every log
        warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.custom_(fwd|bwd)", category=FutureWarning)
        from core.modules.Extractors import EventKeypointsExtractor, ImageKeypointsExtractor
        from core.modules.Matchers import Matcher
        from core.modules.matchers.MNN import find_nn, mutual_check
        from core.modules.utils.descriptor_util import sparsify_low_resolution_descriptors
    return types.SimpleNamespace(
        EventKeypointsExtractor=EventKeypointsExtractor,
        ImageKeypointsExtractor=ImageKeypointsExtractor,
        Matcher=Matcher,
        find_nn=find_nn,
        mutual_check=mutual_check,
        sparsify_low_resolution_descriptors=sparsify_low_resolution_descriptors,
    )


def load_representations(cfg: dict) -> types.ModuleType:
    """EI-Nexus's datasets/representations.py (events_to_voxel_grid, ...), loaded from its file path."""
    name = "vamr_wp3_einexus_representations"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, einexus_dir(cfg) / "datasets" / "representations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def einexus_model_config(cfg: dict):
    """EI-Nexus's OmegaConf model config for the chosen matcher, with our keypoint overrides and WITHOUT its own
    checkpoint loading (we load the weights ourselves, strictly)."""
    from omegaconf import OmegaConf

    key = "model_config_mnn" if cfg["matching"]["matcher"] == "mnn" else "model_config_lightglue"
    conf = OmegaConf.load(einexus_path(cfg, key))
    conf.pretrain_stage1.model_path = None
    conf.pretrain_stage2.model_path = None
    for k in ("detection_top_k", "nms_radius", "remove_borders"):
        conf.event_extractor.vgg[k] = cfg["keypoints"][k]
    return conf


# ---------------------------------------------------------------------------------------------------------------------
# Building the networks
# ---------------------------------------------------------------------------------------------------------------------

def _checkpoint(cfg: dict, key: str) -> dict:
    path = einexus_path(cfg, key)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint {path} not found; download it from the EI-Nexus release "
                                "(src/vamr/wp3/README.md, 4.1)")
    return torch.load(path, map_location="cpu", weights_only=True)  # weights only: nothing in the file can execute


def _load_strict(module: torch.nn.Module, state: dict, prefix: str, what: str) -> None:
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    result = module.load_state_dict(sub, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"{what}: {len(result.missing_keys)} missing keys {result.missing_keys[:5]}, "
                           f"{len(result.unexpected_keys)} unexpected keys {result.unexpected_keys[:5]}")
    if not sub and any(True for _ in module.parameters()):
        raise RuntimeError(f"{what}: no weights with prefix {prefix!r} in the checkpoint")


def _event_ckpt_key(cfg: dict) -> str:
    return "ckpt_stage1" if cfg["matching"]["matcher"] == "mnn" else "ckpt_stage2"


def load_event_extractor(cfg: dict, device: torch.device | None = None) -> torch.nn.Module:
    """EI-Nexus event extractor (VGG, 16 voxel bins -> 256-d SuperPoint-space descriptors), frozen, eval mode.
    Forward: (events (B,16,H,W), mask (B,1,H,W) bool) -> dict with sparse_positions (y, x, score) +0.5, ..."""
    device = device or resolve_device(cfg["run"]["device"])
    m = einexus_modules(cfg)
    net = m.EventKeypointsExtractor(einexus_model_config(cfg), logger=None, device=str(device))
    _load_strict(net, _checkpoint(cfg, _event_ckpt_key(cfg)), "event_extractor.", "event extractor")
    return net.to(device).eval()


def load_image_extractor(cfg: dict, device: torch.device | None = None) -> torch.nn.Module:
    """EI-Nexus SuperPointv1 image extractor, frozen, eval mode. Input: image (B,1,H,W) float 0-255.
    Its weights are byte-identical to hloc's superpoint_v1.pth (loaded here from the stage-1 checkpoint's copy;
    constructing SuperPointv1 also fetches superpoint_v1.pth via torch.hub once)."""
    device = device or resolve_device(cfg["run"]["device"])
    m = einexus_modules(cfg)
    net = m.ImageKeypointsExtractor(einexus_model_config(cfg), logger=None, device=str(device))
    _load_strict(net, _checkpoint(cfg, "ckpt_stage1"), "image_extractor.", "image extractor")
    return net.to(device).eval()


def load_matcher(cfg: dict, device: torch.device | None = None) -> torch.nn.Module:
    """EI-Nexus matcher wrapper: MNN (no weights) or LightGlue fine-tuned for events (weights from stage 2).
    Forward: (feats0, feats1) dicts with sparse_positions, sparse_descriptors, image_size -> matches0, ..."""
    device = device or resolve_device(cfg["run"]["device"])
    m = einexus_modules(cfg)
    net = m.Matcher(einexus_model_config(cfg), logger=None, device=str(device))
    if cfg["matching"]["matcher"] == "lightglue":
        _load_strict(net, _checkpoint(cfg, "ckpt_stage2"), "matcher.", "LightGlue matcher")
    return net.to(device).eval()


def load_models(cfg: dict, device: str | torch.device | None = None) -> dict:
    """All three networks for the configured matcher, on one device."""
    device = resolve_device(cfg["run"]["device"] if device is None else str(device))
    return {
        "device": device,
        "matcher_type": cfg["matching"]["matcher"],
        "event_extractor": load_event_extractor(cfg, device),
        "image_extractor": load_image_extractor(cfg, device),
        "matcher": load_matcher(cfg, device),
    }
