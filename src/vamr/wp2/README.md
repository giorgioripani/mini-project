# WP2: event queries with E2VID (Person 3)

Turns the event stream of an EDS sequence into E2VID query images, rectified into the map camera, plus their
SuperPoint and NetVLAD features, in the formats of `README_roles.md`.

## Before the first run

You need, inside `mini-project/`:

| What | Where |
|---|---|
| EDS sequence + calibration (00_calib) | `data/EDS/01_peanuts_light/`, `data/EDS/calib.yaml` |
| WP1 map camera + frame times | `outputs/wp1/map_camera.txt`, `outputs/wp1/map_frames.csv` |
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
`scripts/localize_e2vid.py` picks the GT camera from the run's `config_used.yaml` (override with `--camera`).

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

## Safeguards: results are never overwritten by accident

- **Same `run.name` as an existing run with results** → the run stops immediately with an error, before anything
  is computed or written. Choose a new name, or `null`.
- **`run.overwrite: true`** → the old run folder is **deleted completely** first, then the run starts in an empty
  folder (so old and new images can never mix). Set it back to `false` afterwards.
- `config_used.yaml` in every run folder records which settings produced it.

## Delivering results to the team

Integration reads the WP2 files from `outputs/wp2/` (see `README_roles.md`, section 3). Once a run is chosen,
copy its images (`copy_query_images(query_names, run_dir, ROOT / "outputs/wp2")`) and its csv / txt / `.h5` files
to `outputs/wp2/`, then upload to polybox. Only deliver one run at a time.

## Timing

About 0.5 s per window on a laptop CPU (much faster on an NVIDIA GPU; `run.device: auto` uses it if present).
With N = 30 000 there are ~320 windows per second of recording, so ~2.7 min per second of data.
Every window goes through E2VID (its memory needs them all); the number of saved queries does not change the runtime.
