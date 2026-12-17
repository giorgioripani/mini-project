# WP3: direct event–image matching with EI-Nexus

VAMR mini-project · group of 4 · deadline 4 January 2027 · WP3 owner: Person 4 (all components below)

This file says **what WP3 has to build**: the problem, the code files, where they live, and the inputs and outputs of each, so that WP3 plugs into the existing pipeline without changing WP1, WP2 or the shared code. Like `README_roles.md`, it doesn't say how to implement each piece. Read `README_roles.md` first: every rule and file format there still applies, and this file only adds to it.

---

## 1. The problem

**Task (project description).** *"WP3 — Evaluate direct event-image matching. Replace image reconstruction with an existing event-image matcher and compare localization performance."* The matcher is EI-Nexus [6]: Yi et al., *EI-Nexus: Towards Unmediated and Flexible Inter-Modality Local Feature Extraction and Matching for Event-Image Data*, WACV 2025.

**What changes compared with WP2.** In WP2, events are first turned into an image (E2VID), and that image is then treated like any photo: NetVLAD retrieval, SuperPoint keypoints, LightGlue matching. In WP3 there is **no reconstructed image**. EI-Nexus extracts keypoints and descriptors **directly from a window of events**, in the same descriptor space as SuperPoint, and matches them against the map frames' SuperPoint keypoints. Everything after the matches (2D–3D lifting, PnP-RANSAC, evaluation) is reused unchanged.

```
WP2:  events → E2VID image → NetVLAD retrieval → SuperPoint + LightGlue ──────────────────────────────┐
                                                                                                      ├→ 2D–2D matches → lift_matches_to_3d → estimate_pose → evaluation
WP3:  events → voxel grid → EI-Nexus event extractor ─┐                                               │       (vamr.pose, vamr.evaluation: unchanged)
                                                      ├→ EI-Nexus matcher (MNN / LightGlue) ──────────┘
      WP1 map keypoints + EI-Nexus SuperPoint descriptors ┘   (computed once per map, section 4.3)
```

**Formulation.**

- **Events.** The event camera (cam1) gives a stream $\mathcal{E} = \{e_j = (x_j, y_j, t_j, p_j)\}$: pixel, time in seconds, polarity $p_j \in \{-1, +1\}$.
- **Query window.** For a query time $t_k$, the window is $W_k = \{e_j : t_k - \Delta t < t_j \le t_k\}$, or the last $N$ events before $t_k$. $W_k$ is turned into a voxel grid $V_k \in \mathbb{R}^{16 \times H \times W}$ (EI-Nexus's own `events_to_voxel_grid`) plus an **event mask** $M_k$ (pixels that saw at least one event; keypoints are only detected there).
- **Map.** From WP1: map frames $I_m$ (undistorted cam0 images), their SuperPoint keypoints $K_m = \{\mathbf{k}_{m,i}\}$ (stored in WP1's h5, in a fixed order $i$), and the aligned SfM model, where some keypoints $\mathbf{k}_{m,i}$ have a 3D point $\mathbf{X}_{m,i}$ in the GT frame (metres).
- **Matching (EI-Nexus).** The event extractor $\mathcal{E}_E$ gives event keypoints and descriptors $E_p = \mathcal{E}_E(V_k, M_k)$. On the map side we do **not** let EI-Nexus detect its own keypoints: we keep WP1's $K_m$ and give each one the descriptor EI-Nexus's frozen SuperPoint $\mathcal{E}_I$ produces at that position, $I_p = \{(\mathbf{k}_{m,i}, \mathbf{d}_{m,i})\}$ with $\mathbf{d}_{m,i}$ sampled from $\mathcal{E}_I(I_m)$ at $\mathbf{k}_{m,i}$ (section 4.3). A matcher $\mathcal{M}$ (mutual nearest neighbour, or a LightGlue fine-tuned for events) gives the assignment $\mathbf{P} = \mathcal{M}(E_p, I_p)$, i.e. pairs (event keypoint $a$, map keypoint $i$), where $i$ is directly WP1's index.
- **Lifting.** Every match whose map keypoint has a 3D point gives a 2D–3D pair $(\mathbf{u}_a, \mathbf{X}_{m,i})$.
- **Pose.** PnP-RANSAC estimates the world→cam1 pose $(R_k, \mathbf{t}_k)$ that minimizes the robust reprojection error $\sum \rho\big(\lVert \mathbf{u}_a - \pi_{cam1}(R_k \mathbf{X} + \mathbf{t}_k) \rVert\big)$, where $\pi_{cam1}$ is the event camera's projection **with its lens distortion** (OPENCV model).
- **Evaluation.** The same metrics as WP2 against the cam1 ground truth at $t_k$: position error, rotation error, recall at (5 cm, 2°), (10 cm, 5°), (25 cm, 10°).

**The one hard constraint.** `lift_matches_to_3d` finds 3D points through `img.points2D[i]`, where **`i` is the index of the keypoint in WP1's `feats-superpoint-n4096-r1024.h5`**, because the SfM map was built from exactly those keypoints. EI-Nexus extracts its own image keypoints with different settings (NMS radius 4, top-1024; the map uses NMS radius 3, up to 4096). **WP3's matches must therefore always be written as indices into WP1's map keypoints**, never into EI-Nexus's own image keypoints.

**How we meet it (checked on 30 Nov, details in 4.3).** EI-Nexus's SuperPoint image extractor uses **the same weights** as hloc's `superpoint_aachen`: both `superpoint_v1.pth` files are byte-identical (SHA-256 `52b67086…`). So the map's keypoints live in EI-Nexus's descriptor space. But WP1's **stored descriptors cannot be reused as they are**: EI-Nexus samples descriptors at a keypoint differently from hloc. On five WP1 map frames, the same keypoints gave cosine similarity 0.96–0.97 (median) and down to 0.83 between the two samplings, and a descriptor's nearest neighbour stayed the same keypoint for only 81–93% of keypoints. **The approach: keep WP1's keypoints (positions and order, hence their indices), and recompute only their descriptors with EI-Nexus's SuperPoint and EI-Nexus's own sampling function.** Indices are then correct by construction, and the matcher sees exactly the descriptors it was trained with. No keypoint association is needed for the SuperPoint variant.

**What EI-Nexus was trained on, and why it matters here.** The released checkpoints are trained on MVSEC (DAVIS346, 346×260, **rectified and undistorted** events, Δt = 0.4 s) or EC (DAVIS240C, Δt = 0.04 s), with a 16-bin voxel grid and keypoints with border 4, NMS radius 4, top-1024 (EC: top-512). EDS is 640×480, raw (distorted) cam1 events, with a different event rate. The networks are fully convolutional (any size, padded to a multiple of 8), but expect a domain gap. Window length, resolution and keypoint count are the first things to tune (and are themselves WP4 material).

---

## 2. Rules (in addition to `README_roles.md`, section 2)

| Topic | Rule |
|---|---|
| Don't touch | Nothing in `src/vamr/wp1/`, `src/vamr/wp2/`, `scripts/localize_e2vid.py`, `outputs/wp1/`, `outputs/wp2/` is modified by WP3. WP1 outputs are **read-only** inputs. |
| Shared code | `src/vamr/pose.py`, `src/vamr/evaluation.py`, `src/vamr/eds_io.py`: **import, don't copy**. Additions are allowed only as new functions or new optional arguments with defaults; existing signatures and outputs stay as they are, and `python tests/test_*.py` must still pass. |
| Code location | Library code in `src/vamr/wp3/` (a package with `__init__.py`, like `wp1`, `wp2`); runnable entry points in `scripts/`; tests in `tests/test_wp3_*.py`. |
| Outputs | `outputs/wp3/runs/<run.name>/` (one folder per run, like WP2); map-side EI-Nexus features shared by all runs in `outputs/wp3/map_features/`; evaluation in `outputs/wp4/<run.name>_{hloc,ours}_*`. |
| EI-Nexus code + weights | `third_party/EI-Nexus/`: git clone of https://github.com/ZhonghuaYi/EI-Nexus_official (ignored by git, like `third_party/rpg_e2vid/`); checkpoints in `third_party/EI-Nexus/ckpts/` (the folder the authors' scripts use). Never commit weights. The code is **GPL-3.0**: import it from `third_party/`, don't copy its files into `src/vamr/`. |
| Query names | `query_events/%06d.png`, relative to the run's `images/` folder. Each name has a real file: an image of the event window (e.g. positive/negative events in two colours), used for checking matches and for the failure-case figures of WP4. Results files then hold `000123.png`, as everywhere else. |
| Camera | Event keypoints stay in **raw cam1 pixels** (no rectification, as agreed for WP2 on 26 Nov). `queries_with_intrinsics.txt` holds cam1's `OPENCV 640 480 fx fy cx cy k1 k2 p1 p2` (cx, cy + 0.5, the same line as unrectified WP2 runs). Ground truth for evaluation: **cam1**. |
| Pixels | Keypoints in h5 files: hloc convention, **(x, y)**, top-left pixel centre = (0, 0), in the **full 640×480** resolution, even if the network runs on a downscaled tensor (scale them back before writing). EI-Nexus uses a third convention: `sparse_positions` are **(y, x, score)** with top-left pixel centre = (0.5, 0.5). Convert in exactly one place (`src/vamr/wp3/conventions.py`): EI → hloc is `xy = pos[:, [1, 0]] - 0.5`; hloc → EI is `pos = (xy + 0.5)[:, [1, 0]]`. A forgotten swap breaks everything; a forgotten 0.5 biases every pose. |
| Time | Seconds everywhere; the pose time of a query is the end of its window, `t_end`. |
| Matches | Written in hloc's matches format (`README_roles.md`, section 3), with the pair name made by hloc's own `hloc.utils.parsers.names_to_pair(query, map_image)`, not by hand. `matches0[a]` = index **into WP1's map keypoints** of the map frame, or -1. |
| RANSAC | Same seed for hloc (`localize_sfm`) and ours (`localize_from_hloc_files`), as in WP2, so the two must give identical poses. |
| Imports | `import torch` before anything that imports `pycolmap` (macOS segfault), or set `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE`. EI-Nexus modules are imported **only** through `src/vamr/wp3/load_einexus.py` (it sets up `sys.path` and the SiLK stub, section 4.1). |
| Environment | The team's `vamr` environment (`environment.yml` includes `omegaconf` and `rich` for WP3; existing environments: `conda env update -f environment.yml --prune`). Don't use EI-Nexus's `requirements.txt` (Linux/CUDA, PyTorch 2.2). Pass `device` explicitly everywhere (`run.device`: `auto` = cuda if available, else cpu / `cpu` / `mps` / `cuda`); EI-Nexus's classes default to `"cuda"`. |
| Settings | All run settings in `src/vamr/wp3/wp3_configs.yaml`: one file = one run, the same pattern as `wp2_configs.yaml`, and every run writes `config_used.yaml`. |

---

## 3. Files of a WP3 run

```
outputs/wp3/
├── map_features/                              computed once from WP1, shared by all runs (section 4.3)
│   ├── feats-einexus-sp-wp1kp.h5              WP1's keypoints (same positions, same order) + descriptors
│   │                                          recomputed with EI-Nexus's SuperPoint: the input of the matcher
│   └── feats-einexus-silk-n1024.h5            (only for the SiLK variant, option B) EI-Nexus's own keypoints
└── runs/<run.name>/
    ├── config_used.yaml                       exact settings (written first)
    ├── einexus_settings.txt                   readable summary: window, representation, checkpoints, matcher, stats
    ├── query_times.csv                        name,t_start,t_end,n_events (seconds), same format as WP2
    ├── queries_with_intrinsics.txt            name + cam1 OPENCV line
    ├── images/query_events/000000.png ...     picture of each event window (for checking and figures)
    ├── feats-einexus-event-n1024.h5           event keypoints (+ descriptors, scores) per query, hloc local-features format
    ├── pairs-events-all.txt                   every (query, map frame) pair that was matched
    ├── matches-einexus-<matcher>.h5           matches in hloc format, matches0 indexes WP1's map keypoints
    ├── pairs-events-top<K>.txt                per query, the K map frames with the most matches (used for the pose)
    ├── results.txt (+ _logs.pkl)              pose A: hloc localize_sfm
    └── results_ours.txt (+ _logs.pkl)         pose B: vamr.pose (identical to A with the same seed)
```

Both `feats-einexus-*.h5` files follow the local-features table of `README_roles.md` (section 3): `keypoints` (N, 2) in hloc convention, `descriptors` (256, N), `scores` (N,), `image_size` (2,) = (640, 480). Only `keypoints` of the event file is read by the pose step; descriptors are kept so the matching can be re-run with another matcher without re-extracting. `feats-einexus-sp-wp1kp.h5` has, per map frame, **the same `keypoints` and `scores` arrays as WP1's h5** (copied) and only different `descriptors`; it depends only on the map, not on a run.

---

## 4. Components

Each component lists its files, inputs and outputs. The split into components is what keeps the pipeline intact: each one only reads files written by the previous ones, so each can be built and tested on its own.

### 4.1 Setup: EI-Nexus code and weights

**The code.** https://github.com/ZhonghuaYi/EI-Nexus_official (GPL-3.0; checked at commit `292d8fd`, "update configs"). It is research code for training and benchmarking on MVSEC/EC, with no ready-made "match these events against this image" API, so we write a thin loader around its modules.

**Setup, on any OS** (macOS, Linux, Windows; needs `git` and the `vamr` environment). From `mini-project/`:

```
python scripts/setup_einexus.py
python tests/test_wp3_load.py
```

The script is safe to re-run. It clones the code into `third_party/EI-Nexus` at commit `292d8fd` and downloads the two MVSEC SuperPoint checkpoints into `third_party/EI-Nexus/ckpts/`, from release v1.0.0 (tag `v1.0,0`, hence `%2C` in the URLs), checking each file's SHA-256. It also copies hloc's `superpoint_v1.pth` into `torch.hub`'s cache, so the first run needs no internet (see below). It is plain Python, with no `curl`, `wget` or bash, which Windows PowerShell does not have in the same form.

**Released checkpoints** (release v1.0.0, 6 Dec 2024):

| File | Size | Contains | Use for us |
|---|---|---|---|
| `MVSEC_EI_SP_MNN_Stage1.pth` | 10.5 MB | event extractor, distilled from SuperPoint (stage 1) | **yes**: event keypoints + MNN matching |
| `MVSEC_EI_SP_LG_ft_Stage2.pth` | 58.0 MB | event extractor + LightGlue fine-tuned for events ↔ SuperPoint (stage 2) | **yes**: the paper's best setting |
| `EC_EI_SP_MNN_Stage1.pth` | 10.5 MB | event extractor trained on EC (Δt = 0.04 s, DAVIS240C) | optional comparison (shorter windows) |
| `MVSEC_EI_SiLK_MNN_Stage1.pth`, `MVSEC_EI_SiLK_LG_Stage2.pth`, `EC_EI_SiLK_MNN_Stage1.pth` | | SiLK variants | only for option B (4.3); the SiLK image extractor additionally needs `silk/pvgg-4.ckpt`, which is in the repo |

The **SuperPoint image extractor** (`core/modules/image_extractors/superpoint_extractor.py`, class `SuperPointv1`) has no checkpoint of its own: on construction it downloads `superpoint_v1.pth` from LightGlue's release through `torch.hub` (cached after the first run). That file is **byte-identical** to the one hloc uses for our WP1 map (SHA-256 `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e`).

**What the modules take and return** (everything we call):

| Module (in `third_party/EI-Nexus/`) | Input | Output (dict, one entry per batch item) |
|---|---|---|
| `datasets/representations.py`: `events_to_voxel_grid(events, (16, H, W))` | `events` dict with `x`, `y`, `t`, `p` (p in ±1), the same keys `vamr.eds_io` returns | `(16, H, W)` float tensor: bilinear in x, y and time, normalized by mean/std of its non-zero cells |
| `core/modules/event_extractors/EventExtractors.py`: `VGGExtractor` (config `event_extractor.vgg` in `configs/model/test/EI_SP_*.yaml`: 16 input channels, 256-d descriptors, NMS 4, top-1024, border 4) | `events (B, 16, H, W)`, `events_mask (B, 1, H, W)` bool (pixels with ≥ 1 event; the authors use the event-count image `> 0`) | `sparse_positions` (N, 3) = **(y, x, score), +0.5 convention**; `sparse_descriptors` (N, 256), L2-normalized; `image_size` |
| `core/modules/image_extractors/superpoint_extractor.py`: `SuperPointv1` | `image (B, 1, H, W)` float, **0–255** (it divides by 255 itself) | same keys; also `raw_descriptors` (B, 256, H/8, W/8), which we need for 4.3 |
| `core/modules/utils/descriptor_util.py`: `sparsify_low_resolution_descriptors(raw_descriptors, positions, image_size)` | the dense map + positions in EI's convention | the descriptors EI-Nexus would have sampled at those positions |
| `core/modules/matchers/MNN.py` / `matchers/lightglue.py` (wrapped by `core/modules/Matchers.py`) | two feature dicts with `sparse_positions` (1, N, 3), `sparse_descriptors` (1, N, 256), `image_size` | `matches0` (indices into the second dict's keypoints, -1 = none), `matching_scores0`, … |

**Loading the weights.** Mirror `core/modules/EIM.py`: the event extractor's state dict is every key of the checkpoint containing `event_extractor` with the 16-character prefix `event_extractor.` removed, and the matcher's is every key containing `matcher` with `matcher.` removed. LightGlue's own weight download is disabled in their code: the matcher weights come **only** from the stage-2 checkpoint. Always pass `device` (`cpu` / `mps` / `cuda`); their classes default to `"cuda"`, and their `test_*.py` scripts call `.cuda()`, so **don't run those scripts without an NVIDIA GPU**. `device: auto` means cuda if available, else cpu: it never picks Apple's `mps`, which gives the same poses as the CPU but makes a WP3 query ≈ 20× slower (notebook D9).

**Dependencies and the SiLK import trap.** Their `requirements.txt` is a Linux/CUDA conda export (PyTorch 2.2) and can't be used with our `vamr` environment. For the SuperPoint path we only need **`omegaconf`** and **`rich`** on top of `vamr` (kornia, torchvision, h5py, opencv are already there). But `core/modules/__init__.py` imports `EIM`, and `Extractors.py` imports the **SiLK** extractor unconditionally, which pulls in `pytorch_lightning` and `scikit-image` at import time. Either install those too, or (preferred, nothing heavy) make `load_einexus.py` register a stub module for `core.modules.image_extractors.silk_extractor` in `sys.modules` before the first EI-Nexus import. Never edit files inside `third_party/EI-Nexus/`.

**Files.**

| File | Purpose |
|---|---|
| `src/vamr/wp3/__init__.py` | makes `vamr.wp3` importable |
| `src/vamr/wp3/load_einexus.py` | `read_config(path=DEFAULT_CONFIG) -> dict`; `load_event_extractor(cfg) -> nn.Module`; `load_image_extractor(cfg) -> nn.Module` (SuperPointv1); `load_matcher(cfg) -> nn.Module`; puts `third_party/EI-Nexus` on `sys.path` the way `vamr/wp2/load_e2vid.py` does for E2VID, plus the SiLK stub |
| `src/vamr/wp3/conventions.py` | `einexus_to_hloc(pos) -> (N, 2) xy`; `hloc_to_einexus(xy, scores=None) -> (N, 3)`; the only place where the (y, x)+0.5 ↔ (x, y) conversion happens |
| `src/vamr/wp3/wp3_configs.yaml` | run settings (see the table at the end of 4.2) |

`omegaconf` and `rich` are in `environment.yml` (under `pip:`). Any further dependency goes there too, only if it doesn't change the pinned `torch==2.4.1` / `torchvision==0.19.1`.

**Done when:** in the `vamr` environment, on CPU (and CUDA or MPS where available), `load_einexus.py` builds the event extractor and LightGlue from the two MVSEC SuperPoint checkpoints with **no missing or unexpected keys**, and a random `(1, 16, 480, 640)` tensor with a full mask returns keypoints and 256-d descriptors.

---

### 4.2 Event queries: windows → event keypoints

**Inputs**
- Events via `vamr.eds_io.load_events` / `events_between` (`x, y` raw cam1 pixels, `t` seconds, `p` ±1). This dict already has the keys EI-Nexus's `events_to_voxel_grid` expects. Reuse WP2's windowing (`vamr.wp2.event_windows`) where it fits; don't copy it.
- cam1 calibration from `data/EDS/calib.yaml` (`vamr.eds_io.load_calib`), for `queries_with_intrinsics.txt`.
- EI-Nexus event extractor `VGGExtractor` and `events_to_voxel_grid`, through `load_einexus.py` (4.1).
- **Window length.** The MVSEC checkpoints were trained with Δt = 0.4 s on a 346×260 sensor; EDS produces roughly 14 million events per second at 640×480, so 0.4 s is far denser per pixel. Start with short windows (tens of milliseconds, or a fixed number of events) and sweep; the `EC` checkpoint (trained with Δt = 0.04 s) is the natural comparison.

**Outputs** (in `outputs/wp3/runs/<run.name>/`)

| Output | Format |
|---|---|
| `src/vamr/wp3/event_representation.py` | `events_to_tensor(window, cfg) -> (tensor (16, H, W), event_mask (H, W) bool)`: calls EI-Nexus's own `events_to_voxel_grid` (don't reimplement it; the checkpoints expect exactly its binning and normalization); `event_mask` = pixels with at least one event |
| `src/vamr/wp3/extract_event_features.py` | `run(cfg) -> run_dir`: windows → tensor → `VGGExtractor(events, events_mask)` → keypoints (border, NMS, top-k are done inside, and only where the mask is true) → converted with `conventions.einexus_to_hloc` → files below |
| `feats-einexus-event-n<k>.h5` | per query `query_events/%06d.png`: `keypoints` (N, 2) **(x, y), hloc convention**, in 640×480 cam1 pixels; `descriptors` (256, N); `scores` (N,); `image_size` |
| `query_times.csv` | `name,t_start,t_end,n_events` (seconds), same as WP2 |
| `queries_with_intrinsics.txt` | `name OPENCV 640 480 fx fy cx cy k1 k2 p1 p2` of cam1 (cx, cy + 0.5) |
| `images/query_events/%06d.png` | picture of each window |
| `config_used.yaml`, `einexus_settings.txt` | settings + statistics (windows, events per window, keypoints per query, runtime) |

**Settings (`wp3_configs.yaml`), minimum.**

| Section | Keys |
|---|---|
| `run` | `name`, `overwrite`, `sequence`, `device` (`auto` / `cpu` / `mps` / `cuda`), `t_start`, `t_end` (seconds after the first GT time, as in WP2) |
| `paths` | `calib`, `map` (WP1 map by name, default `01_peanuts_light` = folder `outputs/wp1/<map>/`), `einexus_dir` (`third_party/EI-Nexus`), `ckpt_stage1` (default `ckpts/MVSEC_EI_SP_MNN_Stage1.pth`), `ckpt_stage2` (default `ckpts/MVSEC_EI_SP_LG_ft_Stage2.pth`, only for LightGlue), `einexus_model_config` (default `configs/model/test/EI_SP_LG.yaml` / `EI_SP_MNN.yaml`), `map_features_dir` (`outputs/wp3/map_features`), `output_root` (`outputs/wp3/runs`) |
| `windowing` | `mode` (`fixed_duration` / `fixed_events`), `window_duration` (s), `window_size` (events) |
| `representation` | `type` (`voxel_grid`; the paper also tests event stack and time surface, but the released checkpoints expect the voxel grid), `num_bins` (16, fixed by the checkpoint) |
| `keypoints` | overrides of EI-Nexus's `event_extractor.vgg` config: `detection_top_k` (1024), `nms_radius` (4), `remove_borders` (4); plus `input_scale` (1.0, or < 1 to run the network at lower resolution) |
| `queries` | `mode` / `interval` / `max_queries`, the same meaning as WP2, so query times can match a WP2 run |
| `matching` | `matcher` (`mnn` / `lightglue`), `map_frames` (`all`, or an integer stride S: coarse-to-fine, every S-th frame, then the frames within S of the K best ones), `top_k_frames` (K), `map_keypoints` (`wp1` = option A, default / `einexus` = option B), `association_radius_px` (option B only), `max_map_keypoints` (null, or e.g. 1024 to keep WP1's best-scoring ones) |

**Done when:** for a few windows, the event keypoints plotted on `images/query_events/` sit on scene structure (edges), not on noise, every keypoint lies within 1 px of a pixel with events (EI-Nexus dilates the mask by one pixel on purpose), and the file formats above are respected (keypoints converted with `conventions.einexus_to_hloc`). Use the **same query times as a WP2 run** (same `queries` settings) so WP2 and WP3 compare the same moments.

---

### 4.3 Matching events ↔ map frames (keeping WP1's keypoint indices)

**The constraint again.** The matches file must index **WP1's map keypoints** (`outputs/wp1/<map>/feats-superpoint-n4096-r1024.h5`).

**What we checked (30 Nov).**

| Question | Answer |
|---|---|
| Same SuperPoint weights as hloc? | **Yes.** EI-Nexus's `SuperPointv1` downloads `superpoint_v1.pth` from LightGlue's release; hloc's `superpoint_aachen` loads `superpoint_v1.pth` from SuperGlue's repo. The two files are byte-identical (same SHA-256; all 24 tensors equal). |
| So are WP1's stored descriptors EI-Nexus descriptors? | **No, not exactly.** hloc L2-normalizes the dense descriptor map first, then samples it with `align_corners=True` (cell centres at 8i + 3.5 px). EI-Nexus samples the **raw** map with `align_corners=False` (pixel p ↦ 2p/(W−1) − 1), then normalizes. Measured on 5 WP1 map frames, same keypoints: cosine similarity median 0.96–0.97, 1st percentile ≈ 0.88, minimum 0.83; a descriptor's nearest neighbour stays the same keypoint for only **81–93 %** of keypoints. Enough to hurt mutual-nearest-neighbour matching. |
| Same keypoint convention? | **No.** EI-Nexus: (y, x, score), top-left pixel centre (0.5, 0.5). hloc: (x, y), (0, 0). See the Pixels rule in section 2. |

**Option A (default, SuperPoint checkpoints): WP1 keypoints, EI-Nexus descriptors.** For every registered map frame, once:
1. Read WP1's `keypoints` (and `scores`) for that frame, **in their stored order**.
2. Run EI-Nexus's `SuperPointv1` on the same undistorted map image (`outputs/wp1/<map>/images/map/…`, 0–255) and take its `raw_descriptors`.
3. Sample them at WP1's keypoints with EI-Nexus's own `sparsify_low_resolution_descriptors`, after converting the positions with `conventions.hloc_to_einexus`.
4. Write `outputs/wp3/map_features/feats-einexus-sp-wp1kp.h5`: the **same `keypoints` array as WP1** (copied, not recomputed) and the new `descriptors`.

The matcher then gets WP1's keypoints with descriptors exactly as EI-Nexus produces them, and `matches0` indexes WP1's keypoints **by construction**: no association, no radius, no lost matches. If `max_map_keypoints` is set (e.g. 1024, the number LightGlue was trained with), keep WP1's best-scoring keypoints and map the matcher's indices back through the kept-index array before writing `matches0`.

**Option B (only for the SiLK checkpoints): EI-Nexus's own map keypoints + association.** SiLK descriptors are not SuperPoint's, so WP1's keypoints can't be reused. Run EI-Nexus's SiLK image extractor on all map frames once (→ `outputs/wp3/map_features/feats-einexus-silk-n1024.h5`), match event ↔ SiLK keypoints, then **convert each matched image keypoint to the nearest WP1 keypoint of the same map frame within `association_radius_px`** (e.g. 2 px). Matches without a WP1 keypoint that close are dropped (they have no 3D point anyway). Report the association rate.

**Which map frames.** There is no reconstructed image, so no NetVLAD retrieval. Following `README_roles.md` (section 5), start **exhaustively**: every query against every registered map frame (`pairs-events-all.txt`). Then keep, per query, the `top_k_frames` map frames with the most matches (`pairs-events-top<K>.txt`). Only those go to the pose step, so wrong matches from unrelated frames don't swamp RANSAC. Retrieval for events is a WP3/WP4 discussion point, not a requirement.

**Inputs**
- `feats-einexus-event-n<k>.h5` (4.2).
- WP1 (read-only): `outputs/wp1/<map>/feats-superpoint-n4096-r1024.h5`, `outputs/wp1/<map>/images/map/`, `outputs/wp1/<map>/sfm_aligned/` (to list the registered map frames).
- EI-Nexus `SuperPointv1`, `sparsify_low_resolution_descriptors` and the matcher, through `load_einexus.py` (4.1).

**Cost.** Exhaustive matching is (number of queries) × (registered map frames) pairs, e.g. 100 × 179 ≈ 18 000 for `01_peanuts_light`. MNN is cheap; LightGlue on CPU is not. Try a run with MNN, or `map_frames` set to every k-th frame, first. The prototype (`src/vamr/wp3/prototype.py`) keeps the map features on the device and runs MNN batched over the map frames with exactly EI-Nexus's matches: about 1 s per query and window on a GPU, all 373 frames of `01_peanuts_light`. Its runs on a WP2 run's query times (`src/vamr/wp3/WP3_run.ipynb`) are saved after every query in `outputs/wp3/<map>/same_queries_as/<wp2_run>/` and resume where they stopped.

**Outputs**

| Output | Format |
|---|---|
| `src/vamr/wp3/map_features.py` | `extract_map_features(cfg) -> Path`. Option A: writes `outputs/wp3/map_features/feats-einexus-sp-wp1kp.h5` (WP1's keypoints copied, EI-Nexus descriptors). Option B: `feats-einexus-silk-n<k>.h5`. Names `map/frame_%010d.png` as in WP1. |
| `src/vamr/wp3/match_events.py` | `match_run(cfg) -> (pairs_all, matches_path, pairs_topk)`; `associate_to_map_keypoints(kp_einexus (M,2), kp_wp1 (N,2), radius_px) -> (M,) int` (option B only: index into WP1 or -1) |
| `pairs-events-all.txt`, `pairs-events-top<K>.txt` | `query_name map_name` per line |
| `matches-einexus-<matcher>.h5` | hloc matches format; `matches0` (N_query,) int16 into **WP1** map keypoints; `matching_scores0` |

**Done when:**
1. For every map frame, `feats-einexus-sp-wp1kp.h5` has **exactly** WP1's `keypoints` array (`np.array_equal`), and its descriptors agree with EI-Nexus's own `SuperPointv1` output at the keypoints both detect.
2. For a query, matches drawn between `images/query_events/` and the map frame closest in time look mostly correct.
3. hloc's own reader `hloc.utils.io.get_matches(matches_path, query, map_image)` returns the expected `(query index, WP1 map index)` pairs.

---

### 4.4 Pose and evaluation

**Nothing new is needed in the pose code.** `vamr.pose.localize_from_hloc_files` already reads query keypoints from any hloc-format features file and matches from any hloc-format matches file, and looks up the 3D points through WP1's map keypoint indices, which is exactly what 4.3 guarantees. The only new piece is a script that wires the WP3 files into the existing functions, the WP3 counterpart of `scripts/localize_e2vid.py` (which stays unchanged). EI-Nexus itself is not needed in this step.

**Inputs**
- From 4.2: `feats-einexus-event-n<k>.h5` (event keypoints, hloc convention), `queries_with_intrinsics.txt` (cam1 OPENCV), `query_times.csv`.
- From 4.3: `pairs-events-top<K>.txt`, `matches-einexus-<matcher>.h5` (indices into WP1's map keypoints). The map-features file is **not** an input here: the pose step only needs WP1's 3D points.
- WP1 (read-only): `outputs/wp1/<map>/sfm_aligned/`.

**Outputs**

| Output | Format |
|---|---|
| `scripts/localize_events.py --run outputs/wp3/runs/<name>` | (A) hloc `localize_sfm` → `results.txt` + `_logs.pkl`; (B) `localize_from_hloc_files` + `write_results` + `write_inlier_logs` → `results_ours.txt` + `_logs.pkl`; same RANSAC seed; then `evaluate_results_file(..., camera="cam1")` for both → `outputs/wp4/<run.name>_{hloc,ours}_{summary.txt,errors.png,per_query.csv}`; prints whether A and B are identical |
| `src/vamr/evaluation.py`: `match_precision` (new, optional) | per query: the fraction of 2D–3D pairs whose 3D point, projected with the **GT** cam1 pose, lands within e.g. 5 px of the event keypoint. Separates "the matcher is wrong" from "PnP failed" (WP4 failure analysis). Additive only. |

**Done when:** A and B give identical poses on a WP3 run, the evaluation files exist, and the summary is directly comparable with the WP2 run that has the same query times.

---

### 4.5 Tests

| File | Checks |
|---|---|
| `tests/test_wp3_conventions.py` | `einexus_to_hloc(hloc_to_einexus(xy)) == xy`; a hand-made EI position (y, x) = (10.5, 20.5) becomes hloc (x, y) = (20, 10); no EI-Nexus import needed |
| `tests/test_wp3_association.py` | `associate_to_map_keypoints` on hand-made keypoints: nearest within radius, -1 outside, ties; matches written with `names_to_pair` are read back correctly by `hloc.utils.io.get_matches` |
| `tests/test_wp3_map_features.py` | `feats-einexus-sp-wp1kp.h5` has, for every map frame, the identical `keypoints` array as WP1's h5 and unit-norm 256-d descriptors; **skipped** when `outputs/wp3/map_features/` is missing |
| `tests/test_wp3_formats.py` | a WP3 run folder has every file of section 3, keypoints inside 640×480, `matches0` indices < number of WP1 keypoints of that map frame; **skipped** when `outputs/wp3/` or the EI-Nexus weights are missing |

The existing tests (`tests/test_pose.py`, `test_lift.py`, `test_evaluation.py`, `test_ground_truth.py`) must still pass unchanged.

---

## 5. How it all fits together

```mermaid
flowchart TB
    X[4.1 third_party/EI-Nexus + ckpts, loaded via load_einexus.py] --> Q
    X --> MF
    X --> M
    E[EDS events + cam1 calib] --> Q[4.2 event windows -> voxel grid -> EI-Nexus event keypoints]
    W1[outputs/wp1/map: map keypoints h5 + map images, read-only] --> MF[4.3 map features, once per map: WP1 keypoints + EI-Nexus descriptors]
    MF -->|feats-einexus-sp-wp1kp.h5| M[4.3 matching events <-> map frames]
    Q -->|feats-einexus-event.h5| M
    W1S[outputs/wp1/map/sfm_aligned, read-only] --> P
    M -->|pairs-events-topK.txt + matches h5, indices into WP1 keypoints| P[4.4 localize_events.py: hloc A + vamr.pose B]
    Q -->|queries_with_intrinsics.txt cam1, query_times.csv| P
    P -->|results.txt, results_ours.txt| V[evaluate_results_file, GT cam1]
    V --> R[outputs/wp4: WP3 vs WP2 vs real-frame baseline]
```

**What to compare.** For the same sequence and the same query times: the WP3 run, the WP2 run (E2VID, unrectified), and the real-frame baseline. For reference, an early WP2 run on `01_peanuts_light`, 0–10 s, 30 000 events per window, unrectified, localized 99/99 queries within 5 cm / 2° (median 1.03 cm, 0.51°).

**What the comparison tells us.**

| If… | It means… |
|---|---|
| hloc (A) and ours (B) disagree | The matches file doesn't index WP1's keypoints correctly (pair naming, the `max_map_keypoints` index mapping, or option B's association), or the query camera line is wrong. |
| Poses consistently off by a small, constant amount | A missing or doubled 0.5 px shift between EI-Nexus's and hloc's conventions (`conventions.py`). |
| Many matches, but `match_precision` low | The matcher confuses structures across modalities (domain gap: resolution, window length, distortion), or the map descriptors were not recomputed with EI-Nexus's sampling (option A, step 3). Try other windows / `input_scale`. |
| `match_precision` high, but few 2D–3D pairs | Matched map keypoints have no 3D point (WP1 keypoints never triangulated), option B's association radius is too small, or the top-K frames are poorly chosen. |
| WP3 fails where WP2 works (or vice versa) | That's the WP3 finding: where direct matching beats or loses to reconstruction. Keep example windows for WP4. |
| Failures concentrate in slow-motion stretches | Too few events per window for EI-Nexus (no memory, unlike E2VID). Longer windows or `fixed_events` windows. |
| Results depend strongly on `top_k_frames` | The exhaustive matching picks wrong map frames. Motivates event retrieval (discussion for the report). |
