# WP2: event queries with E2VID (Person 3)

Turns the event stream of an EDS sequence into E2VID query images, rectified into the map camera, plus their
SuperPoint and NetVLAD features, in hloc's h5 formats (one group per image name; keypoints x, y in pixels, top-left pixel
centre = (0, 0)). Times are in seconds.

## Before the first run

You need, inside `mini-project/`:

| What | Where |
|---|---|
| EDS sequence + calibration (00_calib) | `data/EDS/01_peanuts_light/`, `data/EDS/calib.yaml` |
| WP1 map, chosen by name (`paths.map`) | `outputs/wp1/<map>/` with `map_camera.txt`, `map_frames.csv` |
| E2VID code + weights | `third_party/rpg_e2vid/` with `pretrained/E2VID_lightweight.pth.tar` |
| Python environment | `conda activate vamr` |

On a Mac, if feature extraction crashes with a segmentation fault, set `OMP_NUM_THREADS=1` and
`KMP_DUPLICATE_LIB_OK=TRUE` before anything imports torch (e.g. first line of the notebook).

## Camera and ground truth of the queries (unrectified by default)

WP2 runs **unrectified** by default (`rectification.where: none` in `wp2_configs.yaml`), because it localizes clearly
better than rectifying the events (which left a hole pattern that E2VID's memory amplified).

| `rectification.where` | Query images are | `queries_with_intrinsics.txt` | Ground truth for evaluation |
|---|---|---|---|
| `none` (default) | raw event-camera (cam1) images | `OPENCV 640 480 fx fy cx cy k1 k2 p1 p2` of cam1 (cx, cy + 0.5) | cam1 (the EDS GT as is) |
| `events` | images in the map camera (cam0 orientation, cam1 centre) | `PINHOLE` line of `map_camera.txt` | virtual camera: cam0 orientation at cam1's centre |

`queries_with_intrinsics.txt` is written with the right camera automatically. SuperPoint, NetVLAD and LightGlue do not
use a camera model; only the pose step (hloc `localize_sfm`, `vamr.pose`) does, and both accept the OPENCV model.
`scripts/localize_e2vid.py` picks the GT camera from the run's `config_used.yaml` and the map (override with `--camera`):
cam1 if unrectified or the map is an E2VID map (cam1; then `events` only undistorts, no rotation), cam0 otherwise.

## How a run works

All settings live in **`wp2_configs.yaml`**: one file = one run. A run writes everything into its own folder:

```
outputs/wp2/runs/<run.name>/
├── images/query_e2vid/000000.png ...   query images (grayscale, 640x480, map camera)
├── config_used.yaml                    the exact settings of this run (written first, so even a crashed run has one)
├── query_times.csv                     name, t_start, t_end, n_events (seconds); pose time = t_end
├── queries_with_intrinsics.txt         name + map camera line
├── e2vid_settings.txt                  readable summary of all settings + run statistics
├── feats-superpoint-n4096-r1024.h5     local features (same config as the map)
└── global-feats-netvlad.h5             global features (same config as the map)
```

## Launching a run

1. **Edit `wp2_configs.yaml`**: the span (`run.t_start`, `run.t_end`, seconds after the first ground-truth time),
   window size, query interval, ...
2. **Give the run a new name** (`run.name`), or set it to `null` for an automatic, unique name built from the
   settings and the time (e.g. `N30000_0.0-10.0s_20261126-1041`).
3. **Run it**, e.g. at the end of `WP2_notebook.ipynb` (restart the kernel first if any `.py` file changed):

   ```python
   from vamr.wp2.load_e2vid import read_config
   from vamr.wp2.make_queries import run
   from vamr.wp2.extract_features import extract_e2vid_features

   cfg = read_config()
   rows, query_names, stats = run(cfg)
   run_dir = ROOT / cfg["paths"]["output_root"] / cfg["run"]["name"]
   extract_e2vid_features(run_dir)
   ```

## Settings reference (`wp2_configs.yaml`)

**How to change a setting:** edit the value in `wp2_configs.yaml`, give the run a new `run.name` (or `null`), and run
again (see "Launching a run"). `read_config()` reads the file fresh every time, so no kernel restart is needed for
config changes. YAML values: numbers as `30000` / `0.01`, nothing as `null`, switches as `true` / `false`.
Every run records the exact settings it used in its `config_used.yaml` and `e2vid_settings.txt`.

### `run`: which data, where the results go
| Key | Values | What it does |
|---|---|---|
| `name` | text, or `null` | Run folder name: `outputs/wp2/runs/<name>/`. `null` = automatic, e.g. `N30000_0.0-10.0s_20261126-1041`. |
| `overwrite` | `false` / `true` | `false`: stop if the run folder already has results. `true`: delete them first. |
| `sequence` | e.g. `01_peanuts_light` | EDS sequence under `data/EDS/`. |
| `device` | `auto` / `cpu` / `cuda` | `auto` = NVIDIA GPU if present, else CPU. |
| `t_start`, `t_end` | seconds, or `null` | Span to process, in seconds **after the first ground-truth time**; `null` = start / end of the GT. Clamped to the GT. |

### `paths`: inputs and output location (relative to `mini-project/`)
`calib` (Kalibr file), `map` (WP1 map by name = folder `outputs/wp1/<map>/`: its camera and frame times; recorded in
the run's `config_used.yaml`, and localization uses it unless `localization.map` is set), `e2vid_weights`,
`output_root` (default `outputs/wp2/runs`). Change only if files live elsewhere.

### `loading`
| Key | Values | What it does |
|---|---|---|
| `chunk_duration` | seconds (e.g. `1.0`) | Events loaded into memory at once. **Memory only, results are identical.** Lower it if RAM is tight. |

### `rectification`: fixed for experiments
| Key | Values | What it does |
|---|---|---|
| `where` | `none` (default) / `events` | `none`: E2VID on raw events, queries are cam1 images (see "Camera and ground truth"). `events`: rectify into the map camera first (kept for comparison). |
| `coordinates` | `round` | Only used with `events`. |

### `windowing`: how the event stream is cut into E2VID inputs
| Key | Values | What it does |
|---|---|---|
| `mode` | `fixed_events` / `fixed_duration` | `fixed_events`: every window has `window_size` events (its duration follows the event rate). `fixed_duration`: every window lasts `window_duration` seconds (windows with no events are skipped). |
| `window_size` | events, or `null` | `fixed_events` only. E.g. 15 000 / 30 000 / 60 000. `null` = width × height × `num_events_per_pixel` (≈ 107 500). |
| `num_events_per_pixel` | e.g. `0.35` | Only when `window_size` is `null`. 0.35 is E2VID's default density. |
| `window_duration` | seconds (e.g. `0.01`) | `fixed_duration` only. E2VID's default is 0.033 s. |
| `stride` | events / seconds, or `null` | Distance between window **starts** (events in `fixed_events`, seconds in `fixed_duration`). `null` = no overlap. Smaller than the window = overlapping windows (more windows per second). Larger is not allowed (events would be skipped). |

### `e2vid`: network options (names as in E2VID's `inference_options.py`)
| Key | Default | What it does |
|---|---|---|
| `no_recurrent` | `false` | `true` = no memory between windows (each window reconstructed on its own). |
| `no_normalize` | `false` | `true` = skip normalizing the voxel grid. |
| `auto_hdr` | `true` | Stretch each image's contrast automatically. |
| `auto_hdr_median_filter_size` | `10` | Number of consecutive images over which that contrast range is smoothed. |
| `Imin`, `Imax` | `0.0`, `1.0` | Fixed contrast range, only when `auto_hdr` is `false`. |
| `unsharp_mask_amount`, `unsharp_mask_sigma` | `0.3`, `1.0` | Sharpening strength / size (`0` = off). |
| `bilateral_filter_sigma` | `0.0` | Edge-preserving denoising (`0` = off). |
| `hot_pixels_file` | `null` | CSV of `x,y` pixels to ignore. |

The number of voxel bins (B = 5) is fixed by the trained weights and is not a setting. Best not to change for now and focus on varying other parameters.

### `warmup`: E2VID starts with an empty memory
| Key | Values | What it does |
|---|---|---|
| `num_windows` | e.g. `20` | First windows of a run that are never saved as queries (`continuous` mode). Counted in **windows**: with `fixed_duration` 10 ms windows, 20 windows = 0.2 s. |
| `pre_roll` | seconds (e.g. `0.1`) | Events fed **before** `run.t_start`, so the memory has settled when the span begins. In `per_query` mode: the history fed before **each** query (must be > 0). |

### `reconstruction`: how long E2VID's memory lives
| Key | Values | What it does |
|---|---|---|
| `mode` | `continuous` / `per_query` | `continuous`: one recurrent run over the whole span; the memory carries over from window to window. `per_query`: a fresh reconstructor for every query, fed only `warmup.pre_roll` seconds before it (runtime depends on the number of queries, not on the span). |

### `queries`: which reconstructions are saved as query images
| Key | Values | What it does |
|---|---|---|
| `mode` | `fixed_interval` / `near_frames` / `every_k` | `fixed_interval`: one query every `interval` seconds (same times for every window setting). `near_frames`: one query at each reference frame time (same moments as the real-frame baseline). `every_k`: every k-th window (`continuous` only; times depend on N). |
| `interval` | seconds (e.g. `0.1`) | `fixed_interval`: 0.1 s gives ~10 queries per second of data. |
| `near_frames_prefix` | `query_frames/` / `map/` | `near_frames`: which frames of `map_frames.csv` to use. |
| `near_frames_max_dt` | seconds (e.g. `0.005`) | `near_frames`: skip a frame if the saved window ends later than this after it. |
| `every_k` | e.g. `50` | `every_k`: save every k-th window after the warm-up. |
| `max_queries` | number, or `null` | Cap on saved queries (e.g. `20` for a quick test). |
| `name_format` | `"query_e2vid/{:06d}.png"` | Team naming; do not change. |

### `enhancement`: post-processing of each query image before saving
| Key | Values | What it does |
|---|---|---|
| `method` | `none` / `clahe` / `hist_eq` | `hist_eq`: global histogram equalization (stretches grey values over 0-255 for the whole image). `clahe`: the same per tile (each region gets its own stretch), with a cap on how much any grey value is amplified. Only the query images are enhanced, not the map images. |
| `clahe_clip_limit` | e.g. `2.0` | `clahe`: amplification cap (1-4 typical; higher = stronger contrast stretch). |
| `clahe_tile_grid` | e.g. `[8, 8]` | `clahe`: number of tiles (columns, rows). |

### `features`, `validation`
`features` records the hloc configs; they **must** match the map, do not change. `validation` is used by the
notebook's validation cells only.

### Common changes
| Goal | Change |
|---|---|
| Quick test | `t_start: 2.0`, `t_end: 2.5`, `max_queries: 5`, new `name` |
| Compare window sizes | `window_size: 15000` / `30000` / `60000` / `null`, one run each, same span and `queries` settings |
| Fixed time windows | `windowing.mode: fixed_duration`, `window_duration: 0.01`; use `pre_roll` instead of `num_windows` for warm-up |
| Fresh memory for every query | `reconstruction.mode: per_query`, `warmup.pre_roll: 0.1` |
| Same moments as the real-frame baseline | `queries.mode: near_frames`, `near_frames_prefix: query_frames/` |
| Try contrast enhancement | `enhancement.method: clahe` (then `clahe_clip_limit`) |

## Safeguards: results are never overwritten by accident

- **Same `run.name` as an existing run with results** → the run stops immediately with an error, before anything
  is computed or written. Choose a new name, or `null`.
- **`run.overwrite: true`** → the old run folder is **deleted completely** first, then the run starts in an empty
  folder (so old and new images can never mix). Set it back to `false` afterwards.
- `config_used.yaml` in every run folder records which settings produced it.


## Running an experiment on one parameter (sweep)

A sweep runs the full pipeline once per value of **one** parameter (queries → features → localization → evaluation)
and collects the localization performance of every value in one table, e.g. to see how the window size affects the
pose errors. All other settings stay as they are in `wp2_configs.yaml`.

### 1. Set up the sweep in `wp2_configs.yaml`

Choose the base settings as for a normal run (span, query interval, modes), then fill in the `sweep:` section at the
bottom:

```yaml
sweep:
  parameter: windowing.window_size     # the setting to vary, as section.key
  values: [15000, 30000, 60000, null]  # one run per value (null = that setting's automatic value)
  name: window_size                    # folder name; null = the parameter's key
```

- `parameter` must be an existing setting, written as `section.key` (e.g. `windowing.window_duration`,
  `reconstruction.mode`, `warmup.pre_roll`, `enhancement.method`, `e2vid.auto_hdr`). A typo stops the sweep with an error.
- `values` can be numbers, text (e.g. `[none, clahe, hist_eq]`), `true` / `false` or `null`.
- Use a new `name` for every sweep you want to keep separately (e.g. `window_size_per_query`).
- `run.name` is not used in a sweep: each value gets the folder `<parameter key>=<value>`.
- Set `sweep.parameter: null` again for normal single runs.

### 2. Run it

Open `run_experiment.ipynb` and run its three cells (setup, check of what is about to run, run). The second cell
prints the sweep and its output folder: check it before starting.

Requirements, in addition to "Before the first run": `pip install -e .` once in `mini-project/` (the localization
script imports `vamr`), and the WP1 map in `outputs/wp1/<map>/` (the run's `paths.map`): `sfm_aligned/`, `feats-superpoint-n4096-r1024.h5` and
`global-feats-netvlad.h5`.

### 3. Plot

Cell 4 of `run_experiment.ipynb` plots the sweep (only when `sweep.parameter` is set):

```python
from vamr.wp2.plotting import plot_sweep
from vamr.wp2.sweep import sweep_dir
plot_sweep(sweep_dir(cfg))
```

It shows four line plots against the swept parameter: median position error [cm], median rotation error [°], recall at
the three thresholds (share of all queries) and runtime of each run [s]. Numeric values are placed at their value on
the x axis, other values (e.g. `none` / `clahe`) evenly in sweep order; failed values are left out. It saves the figure as
`<sweep folder>/plots/sweep_performance.png`. It reads only `sweep_results.csv`, so it can also be run later for a
sweep that already finished: set the same `sweep:` section and run cells 1, 2 and 4.

### 4. Results

```
outputs/wp2/sweeps/<sweep name>/
├── <key>=<value 1>/      full run folder: images, query_times.csv, queries_with_intrinsics.txt, features,
│                         pairs, matches, results.txt (hloc poses), *_hloc_per_query.csv (errors per query), ...
├── <key>=<value 2>/
├── sweep_results.csv     one row per value
└── plots/sweep_performance.png
```

`sweep_results.csv` columns: `parameter`, `value`, `run`, `status` (`ok` or `failed: <reason>`), `num_queries`,
`success_rate`, `median_pos_err_cm`, `median_rot_err_deg`, `recall_5cm_2deg`, `recall_10cm_5deg`,
`recall_25cm_10deg`, and the run statistics (`n_windows`, `n_queries`, `runtime_s`, `s_per_window`).
The table is rewritten after every value, so it always holds the values finished so far.

### Interruptions and failures

- **A value that fails** (e.g. an invalid setting) is recorded as `failed: <reason>` and the sweep continues.
- **Restarting a sweep** (same `name`) skips every step whose output already exists, so it continues where it stopped;
  a value that crashed half-way is redone from scratch.
- To redo a value completely, delete its folder in the sweep folder and run the sweep again.

### Runtime

Each value is a full run plus localization: about (runtime of one run) × (number of values). Test the sweep first with
a short span (e.g. `run.t_start: 2.0`, `run.t_end: 2.5`) and two values, then start the real one.
