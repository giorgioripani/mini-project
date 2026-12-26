# WP3: direct event–image matching with EI-Nexus

VAMR mini-project · group of 4 · deadline 4 January 2027 · WP3 owner: Person 4

This file says **what WP3 is, how to run it and where its results are**. Read `README_roles.md` first: its rules and file formats apply here too. Progress, decisions (D1–D24) and all figures are in `src/vamr/wp3/WP3_notebook.ipynb`. All paths here are relative to `mini-project/` (the repo root), not to this folder.

**Quick start** (from `mini-project/`, in the `vamr` environment; the WP1 maps and WP2 runs of the tests must be in `outputs/`, see section 4.4):

```
python scripts/setup_einexus.py              # once: EI-Nexus code + checkpoints (any OS)
python tests/test_wp3_load.py                # checks the networks load
python scripts/run_wp3_experiments.py --status
python scripts/run_wp3_experiments.py        # every WP2 vs WP3 test (resumable), then the summary table
```

---

## 1. The problem

**Task (project description).** *"WP3 — Evaluate direct event-image matching. Replace image reconstruction with an existing event-image matcher and compare localization performance."* The matcher is EI-Nexus [6]: Yi et al., *EI-Nexus: Towards Unmediated and Flexible Inter-Modality Local Feature Extraction and Matching for Event-Image Data*, WACV 2025.

**What changes compared with WP2.** In WP2, events are first turned into an image (E2VID), and that image is then treated like any photo: NetVLAD retrieval, SuperPoint keypoints, LightGlue matching. In WP3 there is **no reconstructed image**. EI-Nexus extracts keypoints and descriptors **directly from a window of events**, in the same descriptor space as SuperPoint, and matches them against the map frames' SuperPoint keypoints. Everything after the matches (2D–3D lifting, PnP-RANSAC, evaluation) is the shared code of `vamr.pose` and `vamr.evaluation`.

```
WP2:  events → E2VID image → NetVLAD retrieval → SuperPoint + LightGlue ──────────────────────────────┐
                                                                                                      ├→ 2D–2D matches → lift_matches_to_3d → estimate_pose → evaluation
WP3:  events → voxel grid → EI-Nexus event extractor ─┐                                               │       (vamr.pose, vamr.evaluation)
                                                      ├→ EI-Nexus matcher (MNN / LightGlue) ──────────┘
      WP1 map keypoints + EI-Nexus SuperPoint descriptors ┘   (computed once per map, section 3)
```

**Formulation.**

- **Events.** The event camera (cam1) gives a stream $\mathcal{E} = \{e_j = (x_j, y_j, t_j, p_j)\}$: pixel, time in seconds, polarity $p_j \in \{-1, +1\}$.
- **Query window.** For a query time $t_k$, the window is $W_k = \{e_j : t_k - \Delta t < t_j \le t_k\}$ ($\Delta t$ = 5, 20 or 50 ms). $W_k$ is turned into a voxel grid $V_k \in \mathbb{R}^{16 \times H \times W}$ (EI-Nexus's own `events_to_voxel_grid`) plus an **event mask** $M_k$ (pixels that saw at least one event; keypoints are only detected there).
- **Map.** From WP1: map frames $I_m$ (undistorted cam0 images), their SuperPoint keypoints $K_m = \{\mathbf{k}_{m,i}\}$ (stored in WP1's h5, in a fixed order $i$), and the aligned SfM model, where some keypoints $\mathbf{k}_{m,i}$ have a 3D point $\mathbf{X}_{m,i}$ in the GT frame (metres).
- **Matching (EI-Nexus).** The event extractor $\mathcal{E}_E$ gives event keypoints and descriptors $E_p = \mathcal{E}_E(V_k, M_k)$. On the map side EI-Nexus does **not** detect its own keypoints: we keep WP1's $K_m$ and give each one the descriptor EI-Nexus's frozen SuperPoint $\mathcal{E}_I$ produces at that position (option A, section 3). A matcher $\mathcal{M}$ (mutual nearest neighbour, or a LightGlue fine-tuned for events) gives pairs (event keypoint $a$, map keypoint $i$), where $i$ is directly WP1's index.
- **Lifting.** Every match whose map keypoint has a 3D point gives a 2D–3D pair $(\mathbf{u}_a, \mathbf{X}_{m,i})$.
- **Pose.** PnP-RANSAC estimates the world→cam1 pose $(R_k, \mathbf{t}_k)$ that minimizes the robust reprojection error $\sum \rho\big(\lVert \mathbf{u}_a - \pi_{cam1}(R_k \mathbf{X} + \mathbf{t}_k) \rVert\big)$, where $\pi_{cam1}$ is the event camera's projection **with its lens distortion** (OPENCV model).
- **Evaluation.** The same metrics as WP2 against the cam1 ground truth at $t_k$: position error, rotation error, recall at (5 cm, 2°), (10 cm, 5°), (25 cm, 10°).

**The one hard constraint.** `lift_matches_to_3d` finds 3D points through `img.points2D[i]`, where **`i` is the index of the keypoint in WP1's `feats-superpoint-n4096-r1024.h5`**, because the SfM map was built from exactly those keypoints. EI-Nexus's own image keypoints have different settings (NMS radius 4, top-1024; the map uses NMS radius 3, up to 4096). WP3's matches are therefore always indices into WP1's map keypoints, never into EI-Nexus's own image keypoints (section 3, option A).

**What EI-Nexus was trained on, and why it matters here.** The released checkpoints are trained on MVSEC (DAVIS346, 346×260, rectified and undistorted events, Δt = 0.4 s) or EC (DAVIS240C, Δt = 0.04 s), with a 16-bin voxel grid. EDS is 640×480, raw (distorted) cam1 events, with another event rate. The networks are fully convolutional (any size), but there is a domain gap; it shows in the dark and under HDR lighting (section 5).

---

## 2. Rules (in addition to `README_roles.md`, section 2)

| Topic | Rule |
|---|---|
| Don't touch | WP3 does not modify anything in `src/vamr/wp1/`, `src/vamr/wp2/`, `scripts/localize_e2vid.py`, `outputs/wp1/`. It reads WP1 maps and WP2 runs; the only things it writes into a WP2 run are features and a localization in another map (section 4.4), and it moves results localized in another map to `<run>/localization_<map>/` instead of overwriting them. |
| Shared code | `src/vamr/pose.py`, `evaluation.py`, `eds_io.py`, `maps.py`: **import, don't copy**. |
| Code location | Library code in `src/vamr/wp3/`, runnable entry points in `scripts/`, tests in `tests/test_wp3_*.py`. |
| EI-Nexus code + weights | `third_party/EI-Nexus/` (git clone, ignored by git; `python scripts/setup_einexus.py`). The code is **GPL-3.0**: import it from `third_party/`, never copy its files into `src/vamr/`. EI-Nexus modules are imported **only** through `src/vamr/wp3/load_einexus.py`. |
| Camera | Event keypoints stay in **raw cam1 pixels** (no rectification, as agreed for WP2 on 26 Nov); the pose uses cam1's `OPENCV` camera (cx, cy + 0.5, the same line as unrectified WP2 runs). Ground truth: **cam1**. |
| Pixels | Keypoints in hloc convention: **(x, y)**, top-left pixel centre = (0, 0), full 640×480. EI-Nexus's `sparse_positions` are **(y, x, score)** with top-left pixel centre = (0.5, 0.5). The conversion happens in exactly one place, `src/vamr/wp3/conventions.py`: EI → hloc is `xy = pos[:, [1, 0]] - 0.5`. A forgotten swap breaks every match; a forgotten 0.5 biases every pose. |
| Time | Seconds everywhere; the pose time of a query is the end of its window, `t_end`. WP3 is evaluated on the **query times of a WP2 run**, so both methods are compared on the same moments. |
| Device | `run.device: auto` = cuda if available, else cpu. Apple's `mps` only when set explicitly: same poses as the CPU, ≈ 20× slower (notebook D9). EI-Nexus's classes default to `"cuda"`, so the device is always passed explicitly. |
| Imports | `import torch` before anything that imports `pycolmap` (macOS segfault). Scripts that extract features with hloc need `if __name__ == "__main__":` (worker processes on macOS / Windows). |
| Records | Every WP3 output folder has a `config_used.yaml`: the map, the sequence, and per window the matcher, keypoint settings, top-K, seed, device and git commit. |

---

## 3. How WP3 works

Per query (`src/vamr/wp3/pipeline.py`, `localize_query`):

1. **Event window.** The events of `(t_end − Δt, t_end]` are read from `events.h5` (`vamr.eds_io.load_events`), turned into EI-Nexus's 16-bin voxel grid and a mask of the pixels with events.
2. **Event features.** EI-Nexus's event extractor (stage-1 checkpoint for MNN, stage-2 for LightGlue: they hold different extractors, D6) gives up to 1024 keypoints with 256-d descriptors, converted to hloc's convention (`conventions.einexus_to_hloc`).
3. **Map features, option A** (once per map, cached in `outputs/wp3/<map>/map_features_sp_wp1kp.pt`). For every registered map frame: WP1's keypoints **in their stored order**, with the descriptors EI-Nexus's SuperPoint gives at those positions (`sparsify_low_resolution_descriptors`, EI-Nexus's own sampling). EI-Nexus's SuperPoint weights are byte-identical to hloc's (SHA-256 `52b67086…`), but WP1's *stored* descriptors were sampled differently (cosine ≈ 0.97, nearest neighbour preserved for only 81–93 % of keypoints), so they are recomputed (notebook E2, E5, E6). Matches index WP1's keypoints by construction.
4. **Frame selection.** There is no image, so no NetVLAD retrieval: the event features are matched against **every registered map frame** (`matching.map_frames: all`, or a stride for coarse-to-fine), and the `top_k_frames` (10) best frames are kept. MNN is batched over frames with exactly EI-Nexus's matches (≈ 2 s per query on a laptop CPU, ≈ 1 s on a GPU). "Best" depends on `matching.rank_by`:
   - `inliers` (default since 19 Dec): for every map frame, a PnP-RANSAC on its own 2D–3D pairs (12 px, 2000 trials); the frames with the most inliers. ≈ 1.5–3 s more per query than `matches`, much better across recordings (section 5).
   - `matches` (the default before): the frames with the most matches. Works when map and events come from the same recording, but fails across recordings (dark, HDR): with an unfamiliar viewpoint every frame gets a similar, mostly wrong, number of matches. `verify_frames` limits the check to the first N frames by match count, but the good frames can sit far down that list, so keep `all`.
5. **Pose.** The matches of those frames are lifted to 2D–3D pairs (`vamr.pose.lift_matches_to_3d`) and the pose is estimated with `vamr.pose.estimate_pose` (PnP-RANSAC, 12 px, fixed seed), the same functions WP2's "ours" pose uses.
6. **Diagnostics** per query (`diagnostics_<w>ms.csv`): events, keypoints, matches, 2D–3D pairs, **match precision** (share of pairs within 5 / 12 px of the GT projection), whether the map frame closest in time is in the top K, inliers, errors, runtime.

**Different from the first plan (30 Nov).** The plan wrote hloc-format files per run (event features h5, pairs, matches) and a `scripts/localize_events.py` that ran hloc's `localize_sfm` next to `vamr.pose`. The built pipeline calls `vamr.pose` directly per query and writes the poses in the team's results format: the intermediate files were not needed by anyone, and WP2's two-pipeline check (hloc vs ours, identical poses) already validates `vamr.pose`. Option B (SiLK checkpoints, keypoint association) was not needed: option A works with the SuperPoint checkpoints.

---

## 4. Files

### 4.1 Setup: EI-Nexus code and weights

**The code.** https://github.com/ZhonghuaYi/EI-Nexus_official (GPL-3.0; used at commit `292d8fd`, "update configs"). It is research code for training and benchmarking on MVSEC/EC, with no "match these events against this image" API, so `load_einexus.py` is a thin loader around its modules.

**Setup, on any OS** (macOS, Linux, Windows; needs `git` and the `vamr` environment):

```
python scripts/setup_einexus.py
python tests/test_wp3_load.py
```

The script is safe to re-run. It clones the code into `third_party/EI-Nexus` at commit `292d8fd`, downloads the two MVSEC SuperPoint checkpoints into `third_party/EI-Nexus/ckpts/` (release v1.0.0, tag `v1.0,0`) and checks their SHA-256, and copies hloc's `superpoint_v1.pth` into `torch.hub`'s cache, so the first run needs no internet. Plain Python: no `curl`, `wget` or bash.

| Checkpoint | Size | Contains | Used |
|---|---|---|---|
| `MVSEC_EI_SP_MNN_Stage1.pth` | 10.5 MB | event extractor, distilled from SuperPoint (stage 1) | yes: matcher `mnn` |
| `MVSEC_EI_SP_LG_ft_Stage2.pth` | 58.0 MB | its own event extractor + LightGlue fine-tuned for events ↔ SuperPoint (stage 2) | yes: matcher `lightglue` |
| `EC_EI_SP_MNN_Stage1.pth` | 10.5 MB | event extractor trained on EC (Δt = 0.04 s, DAVIS240C) | not yet (an experiment candidate) |

**Loading.** `load_einexus.py` appends (not prepends) `third_party/EI-Nexus` to `sys.path`, registers a stub for EI-Nexus's SiLK extractor (its import pulls in `pytorch_lightning` and `scikit-image`, which the SuperPoint path does not need), and loads the weights **strictly** with `weights_only=True`: any missing or unexpected key raises. Their `requirements.txt` (Linux/CUDA, PyTorch 2.2) is not used; `environment.yml` has the two extra packages, `omegaconf` and `rich`. Never edit files inside `third_party/EI-Nexus/`.

### 4.2 Code

| File | What it does |
|---|---|
| `src/vamr/wp3/load_einexus.py` | `read_config()`, `load_event_extractor`, `load_image_extractor`, `load_matcher`, `load_models`, `resolve_device`; the only module that imports EI-Nexus |
| `src/vamr/wp3/conventions.py` | `einexus_to_hloc`, `hloc_to_einexus`: the only place of the (y, x) + 0.5 ↔ (x, y) conversion |
| `src/vamr/wp3/pipeline.py` | the WP3 pipeline (section 3): `setup`, `localize_query`, `run_on_query_times` (all query times of a WP2 run, resumable, writes results + diagnostics + `config_used.yaml`); called `prototype.py` until 19 Dec |
| `src/vamr/wp3/compare.py` | WP2 vs WP3 (and the map's baseline) on the same query times: `comparison_setup`, `run_missing_wp3`, `compare_methods`, `plot_errors_over_time`, `example_figures` |
| `src/vamr/wp3/experiments.py` | the experiments of section 4.4: query subsets, WP2 localized in the test's map, WP3, comparison, status and summary |
| `src/vamr/wp3/viz.py` | figures: event windows, keypoints, matches coloured by GT reprojection error |
| `src/vamr/wp3/wp3_configs.yaml` | WP3 settings: device, EI-Nexus paths, map, keypoint and matching settings, one notebook comparison |
| `src/vamr/wp3/wp3_experiments.yaml` | the list of WP2 vs WP3 tests and the window sweep |
| `src/vamr/wp3/WP3_notebook.ipynb` | progress, decisions D1–D24, evidence and every result with figures (steps 1–4) |
| `src/vamr/wp3/WP3_run.ipynb` | one comparison interactively, with keypoint and match figures of chosen queries |
| `scripts/setup_einexus.py` | EI-Nexus code + checkpoints (4.1) |
| `scripts/run_wp3_experiments.py` | runs the experiments (4.4) |
| `scripts/wp3_diagnostics.py` | the diagnostics of notebook step 4: nearest map view, oracle frame ranking, queries with near map views hidden, events in another recording's map, world-frame offset between two maps |

### 4.3 Outputs (git-ignored)

```
outputs/wp3/
├── <map>/map_features_sp_wp1kp.pt                    option-A map features, once per map (section 3)
├── <map>/same_queries_as/<wp2 run>/[<variant>/]       WP3 on the query times of a WP2 run, in map <map>:
│   ├── results_<w>ms.txt (+ _logs.pkl)               poses (team results format) + inlier counts (hloc log layout)
│   ├── diagnostics_<w>ms.csv                          one row per query (section 3, step 6)
│   └── config_used.yaml                               map, sequence, query times, and per window: matcher, keypoint
│                                                      settings, top K, seed, device, git commit
└── prototype/                                         the first prototype runs (notebook P1, steps 1-2, old map)
outputs/wp4/compare/
├── <map>/<wp2 run>/[<variant>/]                       one test: comparison.csv, errors_over_time.png,
│                                                      <method>_{summary.txt,per_query.csv,errors.png}, experiment.yaml
└── summary[_<variant>].csv                            all tests in one table
```

A *variant* is a WP3 setting other than the default (MNN, top 10, all map frames, frames ranked by inliers), e.g. `mnn_top10_matches` or `lightglue_top10_from20`; its results never mix with the default ones.

### 4.4 Experiments

`src/vamr/wp3/wp3_experiments.yaml` lists the tests: a name, the WP1 map, the WP2 run whose query times (and WP2 results) are used, and optionally `subset_of` (make the WP2 run as one query every *s* seconds of a longer run). The script, per test:

1. makes the subset run if needed (the source run is not changed);
2. makes sure WP2 is localized **in the test's map**: if not, it extracts the query features and runs `scripts/localize_e2vid.py --map <map> --seq <sequence>`; results localized in another map are first moved to `<run>/localization_<map>/`;
3. runs WP3 for every window (`windows_ms`, default 5 / 20 / 50 ms), only what is missing, resumable after an interruption;
4. scores WP2, WP3 and the map's baseline with the same evaluation (`evaluate_results_file`, `min_inliers` = 20, GT camera from `vamr.maps.gt_camera`) and writes the comparison.

```
python scripts/run_wp3_experiments.py --status                      # what exists for every test
python scripts/run_wp3_experiments.py --only T2_dark T5_ziggy_hdr   # some tests
python scripts/run_wp3_experiments.py --windows 50 100              # other windows
python scripts/run_wp3_experiments.py --rank-by matches             # a variant: frames ranked by number of matches
python scripts/run_wp3_experiments.py --matcher lightglue --only T2_dark   # another variant
python scripts/run_wp3_experiments.py --summary                     # the table of all compared tests
```

| Test | WP2 run (queries) | Map | What it tests |
|---|---|---|---|
| `T1_light` | `relocalization_0-10s_30000_norectification` (99) | `01_peanuts_light` | normal light, slow to medium motion |
| `T2_dark` | `relocalization_0-10s_30000_norectification_dark` (99) | `01_peanuts_light` | darkness; map from another recording |
| `T3_light_full` | `full_0-25s_30000_norectification` (237) | `01_peanuts_light` | fast rotation at 20–24 s |
| `T4_ziggy` | `ziggy_06_0-25s_N107520` (243, subset of `colmap_06_…`) | `06_ziggy_and_fuzz` | another scene |
| `T5_ziggy_hdr` | `ziggy_hdr_07_full_N107520` (239, subset of `colmap_07_…`) | `06_ziggy_and_fuzz` | HDR lighting; map from another recording |

**Needed on the PC:** the maps (`outputs/wp1/<map>/`, shared by Person 1) and the WP2 runs (`outputs/wp2/runs/`, shared by Person 3), plus the EDS sequences in `data/EDS/`. **Time** on a laptop CPU (4 CPU threads): ≈ 3.3 s per query and window with the 373-frame map, ≈ 5.2 s with the 900-frame map (`--rank-by matches`: ≈ 2.3 / 2.7 s); the option-A map features take ≈ 1 s per map frame, once. T1–T3 use E2VID images of 30 000 events, T4–T5 Person 3's map-building runs (107 520 events, bilateral filter): compare WP2 with WP3 **within** a test.

To add a test: add an entry to the YAML (a new sequence needs its map and a WP2 run of its query times), then `python scripts/run_wp3_experiments.py --only <name>`.

### 4.5 Tests

| File | Checks |
|---|---|
| `tests/test_wp3_conventions.py` | the EI-Nexus ↔ hloc conversion: round trip, a hand-made example, shapes; no EI-Nexus needed |
| `tests/test_wp3_load.py` | both matchers load strictly and run on a random tensor; keypoints only where the mask is (± 1 px, EI-Nexus dilates it); SiLK dependencies never imported; `auto` never picks `mps`. Skipped without EI-Nexus |
| `tests/test_wp3_config_used.py` | `config_used.yaml` keeps every window's settings, records the sequence used and the code version |
| `tests/test_wp3_experiments.py` | the test list, query subsets, variant names, moving WP2 results localized in another map |

Run any of them with `python tests/<file>`; the existing tests (`test_pose`, `test_lift`, `test_evaluation`, `test_ground_truth`) must still pass.

---

## 5. Results and how to read them

The current results (19 Dec, MNN, top 10, frames ranked by PnP inliers; share of queries within 5 cm / 2°; full tables in `outputs/wp4/compare/summary.csv`, figures in the notebook, step 4):

| Test | E2VID (WP2) | WP3 5 ms | WP3 20 ms | WP3 50 ms | WP3 50 ms, match-count ranking (before) |
|---|---|---|---|---|---|
| T1 light, 0–10 s | 100 % | 100 % | 100 % | 100 % | 100 % |
| T2 dark, 0–10 s | 91.9 % | 70.7 % | 87.9 % | **96.0 %** | 63.6 % |
| T3 light, 0–24 s | 93.2 % | 94.9 % | 95.8 % | 95.4 % | 91.1 % |
| T4 ziggy, 0–25 s | 93.8 % | 91.8 % | 93.8 % | 95.1 % | 90.1 % |
| T5 ziggy HDR, 0–60 s | 72.4 % | 67.8 % | 76.6 % | **79.1 %** | 30.5 % |

WP3 at 50 ms is on par with or ahead of E2VID in every test, at ≈ 3.3–5.3 s per query (≈ 2–2.7 s with the old ranking). With the old ranking (`--rank-by matches`, results in the `mnn_top10_matches` subfolders and `summary_mnn_top10_matches.csv`; notebook step 3) WP3 failed in the dark and under HDR. **Two causes together** (notebook, step 4): in T2 and T5 the queries come from another recording than the map, so no map frame is close to the query's viewpoint (≈ 20 cm / 10°), **and** dark/HDR events give 3–4× lower match precision. Ranking frames by match count then picks the wrong ones; normal-light events with the same viewpoint gap still work (96 %).

**How to read a comparison.**

| If… | It means… |
|---|---|
| Poses consistently off by a small, constant amount | A missing or doubled 0.5 px shift between EI-Nexus's and hloc's conventions (`conventions.py`). |
| Many matches, but match precision low | The matcher confuses structures across modalities (domain gap: lighting, sensor, window length), or the map descriptors were not recomputed with EI-Nexus's sampling (section 3, option A). Match **counts** are no evidence: on random input EI-Nexus still returns ≈ 180 matches (notebook E8). |
| Match precision high, but few 2D–3D pairs | Matched map keypoints have no 3D point, or the top-K frames are poorly chosen. |
| The map frame closest in time is rarely in the top K, and the poses are metres off | Frame selection failed (MNN counts are nearly flat across frames): check that `rank_by` is `inliers` (the default). Only meaningful when map and events come from the same recording. |
| Low match precision, poses metres off, queries from another recording than the map | The viewpoint is far from every map frame and match counts pick wrong frames: use `rank_by: inliers`, the default (notebook, step 4). |
| Failures concentrate in slow-motion stretches | Too few events per window: longer windows. |
| WP3 fails where WP2 works (or vice versa) | That is the WP3 finding: where direct matching beats or loses to reconstruction. |
