"""
Loading E2VID: the network, its options, and a fresh reconstructor per run.

E2VID's code lives in third_party/rpg_e2vid (a git clone, not a Python package). Its own files import each other as
top-level packages (`from utils.timers import ...`, `from model.model import ...`, `from base import ...`), so the
rpg_e2vid folder itself has to be on Python's path before anything from E2VID is imported.
"""

import sys
from pathlib import Path
from types import SimpleNamespace  # stands in for E2VID's argparse `options` object
import torch
import yaml

from vamr.maps import resolve_map

# ---------------------------------------------------------------------------------------------------------------------
# Imports: E2VID (order matters, do not reorder this block)
# ---------------------------------------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
E2VID_DIR = REPO_ROOT / "third_party" / "rpg_e2vid"
DEFAULT_WEIGHTS = E2VID_DIR / "pretrained" / "E2VID_lightweight.pth.tar"

if str(E2VID_DIR) not in sys.path:
    sys.path.insert(0, str(E2VID_DIR))

import utils.timers as e2vid_timers

if not torch.cuda.is_available():
    e2vid_timers.CudaTimer = e2vid_timers.Timer

# 3. The E2VID pieces we use (now safe to import):
import model.model as e2vid_models  # noqa: E402,F401  network classes; getattr(e2vid_models, "E2VIDRecurrent") etc.
from image_reconstructor import ImageReconstructor  # noqa: E402,F401  runs the network, keeps the recurrent memory
from utils.inference_utils import events_to_voxel_grid_pytorch  # noqa: E402,F401  events (N,4) [t,x,y,p] -> voxel grid
#    (Use events_to_voxel_grid_pytorch, not events_to_voxel_grid: the NumPy version uses np.int, removed in NumPy >= 1.24.)

DEFAULT_CONFIG = REPO_ROOT / "src" / "vamr" / "wp2" / "wp2_configs.yaml"

# E2VID's ImageReconstructor reads its settings as attributes of an `options` object (normally built by argparse in
# run_reconstruction.py). These are the "plumbing" settings that never change for us; the tunable ones come from the
# `e2vid:` section of wp2_configs.yaml. `use_gpu` is NOT here: it follows configs["run"]["device"].
FIXED_E2VID_OPTIONS = dict(
    output_folder=None,          # None = E2VID does not write images itself; we catch them (see ImageCatcher)
    dataset_name="reconstruction",
    display=False,               # no live OpenCV window
    show_events=False,
    event_display_mode="red-blue",
    num_bins_to_show=-1,
    display_border_crop=0,
    display_wait_time=1,
    flip=False,                  # do not mirror the output image
    color=False,                 # grayscale camera (color is only for the Color-DAVIS346)
)


def read_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """
    Reads wp2_configs.yaml into a nested dictionary:
    Two "automatic" values are resolved here, so every later use reads a real value:
        - run.device "auto"           -> "cuda" if an NVIDIA GPU is available, else "cpu"
        - windowing.window_size null  -> N = width * height * num_events_per_pixel, with the image size read from
                                         map_camera.txt of the map paths.map (E2VID's own rule; 640 x 480 x 0.35 = 107 520 events)
    """
    with open(path) as file:
        configs = yaml.safe_load(file)

    return resolve_automatic_values(configs)


def resolve_automatic_values(configs: dict) -> dict:
    """
    Replaces the two "automatic" settings by real values (see read_config). Also called by the sweep after it
    sets a value, e.g. window_size null.
    """
    if configs["run"]["device"] == "auto":
        configs["run"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    if configs["windowing"]["window_size"] is None:
        # map_camera.txt holds one line: "PINHOLE W H fx fy cx cy" -> the image size is the 2nd and 3rd word
        _, width, height, *_ = resolve_map(configs["paths"]["map"]).map_camera.read_text().split()
        events_per_pixel = configs["windowing"]["num_events_per_pixel"]
        configs["windowing"]["window_size"] = int(round(int(width) * int(height) * events_per_pixel))

    return configs


def load_e2vid_model(configs: dict, weights_path: str | Path = DEFAULT_WEIGHTS) -> tuple[torch.nn.Module, int]:
    """
    Loads the pretrained E2VID network from its checkpoint file. Call once; the same network serves every run.

    The checkpoint (.pth.tar) is a dictionary with three entries:
        "arch":       name of the network class, e.g. "E2VIDRecurrent"
        "model":      the settings the network was built with (num_bins, num_encoders, ...)
        "state_dict": the trained weights

    Returns:
        model:    the network, on configs["run"]["device"], in inference mode
        num_bins: number of time bins B of the voxel grid the network expects (fixed by training, 5)
    """

    device = configs["run"]["device"]

    # 1. Read the checkpoint. map_location puts the weights on OUR device
    raw = torch.load(weights_path, map_location=device, weights_only=False)

    # 2. Build an empty network of the right class with the saved settings. getattr(module, "E2VIDRecurrent") returns the class named E2VIDRecurrent from model/model.py.
    network_class = getattr(e2vid_models, raw["arch"])
    model = network_class(raw["model"])

    # 3. Fill it with the trained weights.
    model.load_state_dict(raw["state_dict"])

    # 4. Move it to the device and switch to inference mode (.eval() turns off training-only behaviour).
    model = model.to(device).eval()

    num_bins = model.num_bins

    return model, num_bins


def make_e2vid_options(configs: dict) -> SimpleNamespace:
    """
    Builds the `options` object ImageReconstructor expects: fixed settings defined at the top of the script 
    + our tunable parameters.
    """
    
    all_options = {
        **FIXED_E2VID_OPTIONS,                              # 1. fixed parameters
        **configs["e2vid"],                                 # 2. our parameters
        "use_gpu": configs["run"]["device"] == "cuda",      # 3. must match the device the model is on
    }
    # {**a, **b} merges dictionaries (later ones win on equal keys); SimpleNamespace(**d) turns keys into attributes,
    # so E2VID can read options.auto_hdr just like it would from argparse.
    return SimpleNamespace(**all_options)


class ImageCatcher:
    
    """
    Stands in for E2VID's ImageWriter. ImageReconstructor.update_reconstruction() returns nothing: at its end it calls
    self.image_writer(img, event_tensor_id, stamp, events=...). Putting an ImageCatcher there makes that call keep the
    image in memory (self.image) instead of writing it to disk, so our loop can read it and save it under our names.
    """

    def __init__(self):
        self.image = None             # latest reconstruction; None until the first window has been processed

    def __call__(self, img, event_tensor_id, stamp=None, events=None):
        # Same arguments as ImageWriter.__call__, so E2VID can call it without knowing the difference.
        self.image = img              # (H, W) float array, already contrast-rescaled by E2VID


def new_reconstructor(
    model: torch.nn.Module, height: int, width: int, num_bins: int, options: SimpleNamespace
) -> ImageReconstructor:
    """
    Creates a fresh ImageReconstructor = one run with EMPTY recurrent memory. Call once per run.

    The reconstructor stores the network's memory itself (self.last_states_for_each_channel) and updates it on every
    update_reconstruction() call. So:
        - keep using the SAME reconstructor for all windows of a run -> memory carries over (also across chunks)
        - create a NEW one                                           -> memory reset (new run / new setting)

    Usage per window (in the loop):
        reconstructor.update_reconstruction(voxel_grid, event_tensor_id=window_index)
        img = reconstructor.image_writer.image
    """
    # ImageReconstructor is a CLASS: calling it creates an object. Its __init__ stores the model and sizes and calls
    # initialize() itself (padding, filters, empty memory), so we never call initialize() directly.
    reconstructor = ImageReconstructor(model, height, width, num_bins, options)

    # Replace the writer so images stay in memory (see ImageCatcher).
    reconstructor.image_writer = ImageCatcher()

    return reconstructor
