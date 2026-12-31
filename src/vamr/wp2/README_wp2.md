# WP2: event queries with E2VID

An event camera does not take images: each pixel sends a signal, an event, when its brightness changes. WP2 turns the
event stream of an EDS sequence into images with the neural network E2VID, and localizes them in a map of
[WP1](../wp1/README_wp1.md). Each of these images is called a query. Times are in seconds.

## Before the first run

You need the installation (it includes the code and the weights of E2VID) and the EDS sequence with its calibration: see
the [main README](../../../README.md). You also need a WP1 map in `outputs/wp1/<map>/`. All paths and commands here start
from the `mini-project` folder.

On a Mac, if feature extraction crashes with a segmentation fault, set `OMP_NUM_THREADS=1` and
`KMP_DUPLICATE_LIB_OK=TRUE` before anything imports torch (e.g. first line of the notebook).

## Camera and ground truth of the queries (unrectified by default)

EDS has two cameras: `cam0` is the RGB camera and `cam1` is the event camera. To rectify the events means to move them to
where the camera of the map would see them. WP2 runs **unrectified** by default (`rectification.where: none` in
`wp2_configs.yaml`), because it localizes clearly better than rectifying the events (which left a hole pattern that
E2VID's memory amplified).

| `rectification.where` | Query images are | `queries_with_intrinsics.txt` | Ground truth for evaluation |
|---|---|---|---|
| `none` (default) | raw event-camera (cam1) images | `OPENCV 640 480 fx fy cx cy k1 k2 p1 p2` of cam1 (cx, cy + 0.5) | cam1 (the EDS ground truth as it is) |
| `events` | images in the map camera | `PINHOLE` line of `map_camera.txt` | cam0, or cam1 if the map was made from events |

`queries_with_intrinsics.txt` is written with the right camera automatically: `OPENCV` is the camera model with lens
distortion, `PINHOLE` the one without. Only the last step, which computes the pose, uses the camera model.
`scripts/localize_e2vid.py` also picks the ground truth camera by itself (override with `--camera`). With `events` and an
RGB map, the few millimetres between the two cameras are ignored.

## How a run works

1. **Windows** (`event_windows.py`). The events are cut into windows, with a fixed number of events (default) or a fixed
   duration.
2. **Images** (`make_queries.py`, `load_e2vid.py`). E2VID turns every window into an image. It remembers the previous
   windows, so the first images of a run are grey and are not used (warm-up).
3. **Queries.** One image every `queries.interval` seconds is saved. Its pose time is the end of its window.
4. **Features** (`extract_features.py`). SuperPoint finds the keypoints of every query and NetVLAD describes the whole
   image, as for the images of the map.
5. **Localization** (`scripts/localize_e2vid.py`). NetVLAD finds the 10 most similar map images, LightGlue matches their
   keypoints with the ones of the query, and PnP + RANSAC computes the pose. This is done with hloc and with our own code
   (`vamr.pose`): the two must give the same poses.
6. **Evaluation.** The poses are compared with the ground truth.

A run writes everything into its own folder, `outputs/wp2/runs/<run.name>/`. Open first `<run.name>_hloc_summary.txt`,
with the errors of the run, and look at the images in `images/query_e2vid/`. `config_used.yaml` records the exact settings.

## Launching a run

All settings live in `src/vamr/wp2/wp2_configs.yaml`, where each one is explained by a comment. One file = one run.

1. **Edit `wp2_configs.yaml`**: the sequence (`run.sequence`), the map (`paths.map`) and the span (`run.t_start`,
   `run.t_end`, seconds after the first ground-truth time; `null` = the whole sequence). For a quick test use a short span,
   e.g. `2.0` and `2.5`.
2. **Give the run a new name** (`run.name`), or set it to `null` for an automatic, unique name built from the
   settings and the time (e.g. `N30000_0.0-10.0s_20261126-1041`).
3. **Run it** with section 4 of `main_notebook.ipynb`, which does all the steps above.

`run_experiment.ipynb` also launches a run, but it stops after the features. To localize the run, use the script with the
name of your run. Always write its sequence, because the default is `01_peanuts_light`:

```
python scripts/localize_e2vid.py --run outputs/wp2/runs/dark_full_N107520 --seq 00_peanuts_dark
```

In this case the summary goes to `outputs/wp4/`.

### The other notebooks

- `WP2_notebook.ipynb` explains the steps with figures, on one second of events. Its section "Actual testing" launches a
  real run, so write a new `run.name` first. The comparisons with real frames only make sense if the map was built from
  the same sequence as the events.
- `warm_up_visualization.ipynb` shows how long the warm-up takes.
- `image_quality_test.ipynb` compares E2VID settings, to find the best images for a map made from events.
  `e2vid_for_colmap.ipynb` makes these images; section 3b of `main_notebook.ipynb` does the same and also builds the map.

## Safeguards: results are never overwritten by accident

- **Same `run.name` as an existing run** → section 4 of `main_notebook.ipynb` only shows the old run (or stops, if that
  run is not complete or used another sequence or map). The other notebooks stop with an error before anything is
  computed. Choose a new name, or `null`.
- **`run.overwrite: true`** → the old run folder is **deleted completely** first, then the run starts in an empty
  folder (so old and new images can never mix). Set it back to `false` afterwards.

## Running an experiment on one parameter (sweep)

A sweep runs the full pipeline once per value of **one** parameter and collects the results of every value in one table,
e.g. to see how the window size affects the pose errors. All other settings stay as they are in `wp2_configs.yaml`.

1. Fill in the `sweep:` section at the bottom of `wp2_configs.yaml`:

   ```yaml
   sweep:
     parameter: windowing.window_size     # the setting to vary, as section.key
     values: [15000, 30000, 60000, null]  # one run per value (null = that setting's automatic value)
     name: window_size                    # folder name; null = the parameter's key
   ```

2. Open `run_experiment.ipynb` and run its cells. The second cell prints what is about to run: check it before starting.
   The last one plots the results. Section 4 of `main_notebook.ipynb` can run the sweep too, but without this plot.
3. Set `sweep.parameter: null` again for normal single runs.

The results are in `outputs/wp2/sweeps/<sweep name>/`: open first `sweep_results.csv`, with one row per value, and
`plots/sweep_performance.png`. Every value also has its own run folder. A sweep takes about (time of one run) × (number of
values), so test it first with a short span and two values.

**If a sweep stops**, start it again with the same `name`: it skips every step whose output already exists. A value that
fails is recorded as `failed: <reason>` and the sweep continues with the next one. Two cases need attention:

- If it stopped while computing the features, that value is not repaired by itself: delete its folder and start again.
- If you change another setting or build the map again, use a new `name`. The old values are reused without checking the
  settings, and `run.overwrite` has no effect on a sweep.
