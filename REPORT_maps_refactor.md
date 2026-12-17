# Maps refactor: every map in `outputs/wp1/<map name>/`, chosen by name

Date: 17 Dec 2026. Nothing was committed: git was not touched (I ran only one read-only `git diff --stat` to list
the changed files).

## 1. Files changed

### New

| File | What it is |
|---|---|
| `src/vamr/maps.py` | Shared helper. `resolve_map(name, need=...)` returns a `Map` with `folder`, `sfm_aligned`, `map_camera`, `map_frames`, `local_feats`, `global_feats`, `images`, `baseline`, `camera` (`cam0`/`cam1`), `e2vid`, `sequence`, `camera_line()` and `record()`. The kind (RGB or E2VID) comes from the map's `config_used.yaml` (`e2vid_map.enabled: true` or `map.camera: cam1` gives E2VID). If the folder, its `config_used.yaml` or a needed file is missing, it stops with an error that lists the available maps and mentions the migration script. Also: `list_maps()`, `gt_camera(rectified, map)` (the GT rule), `read_run_config`, `is_rectified`, `run_map_name` (with the legacy rule), `localization_map_name`, `check_rectified_queries`. |
| `scripts/migrate_maps.py` | Migration of the local `outputs/` (section 3). Uses only pathlib and shutil. |
| `REPORT_maps_refactor.md` | This report. |

### WP2

| File | Change |
|---|---|
| `src/vamr/wp2/wp2_configs.yaml` | `paths.map_camera` and `paths.map_frames_csv` are replaced by `paths.map: 01_peanuts_light` ([active], with a comment). New section `localization:` with `map: null` ([active]). The `validation.reference_prefix` comment now says "map folder" instead of `outputs/wp1`. |
| `src/vamr/wp2/load_e2vid.py` | `window_size: null` reads the image size from the chosen map's `map_camera.txt`. |
| `src/vamr/wp2/rectify.py` | `rectification_from_config` takes the map camera from `paths.map`. For an **E2VID map** it calls `build_rectification_mapping` with an identity transform (no cam1→cam0 rotation; only undistortion and projection with the map's pinhole camera). For an RGB map it does exactly what it did before (`T_cam1_cam0`). |
| `src/vamr/wp2/write_outputs.py` | The run's `config_used.yaml` gets `paths.map` (from the config) plus a new `map_used: {name, camera, map_camera}` block. `e2vid_settings.txt` gets a `map:` line (name, RGB/E2VID, folder). The map camera line now comes from the chosen map. |
| `src/vamr/wp2/make_queries.py` | Map camera (image size, `queries_with_intrinsics.txt` for rectified queries) and `map_frames.csv` (`near_frames` mode) come from `paths.map`. |
| `src/vamr/wp2/image_quality.py` | Image size comes from the chosen map's camera. |
| `src/vamr/wp2/sweep.py` | `localize_and_evaluate(run_dir, map_name=None)` passes `--map` only when `localization.map` is set. Otherwise the script uses the run's own map. |
| `scripts/localize_e2vid.py` | `--wp1` is replaced by `--map NAME` (default: the map recorded in the run, see section 4). It checks rectified queries against the chosen map's camera. The default GT camera follows the rule (section 5). It writes `<out>/localization_used.yaml` (run, map name/camera/map_camera, GT camera, seq, num_matched, seed, min_inliers). The evaluation titles say `map <name>`. |
| `scripts/evaluate_queries.py` | The usage text points to the new baseline paths (`outputs/wp1/01_peanuts_light/baseline/...`, `.../map_frames.csv`). |
| `src/vamr/wp2/WP2_notebook.ipynb` | Cell 7 (rectification demo): map from `paths.map`, identity rotation for an E2VID map. Cells 12, 17, 19, 30: camera, frames and images come from the chosen map. In cell 30 the warp uses no rotation for an E2VID map. Cell 37 (localization): it uses the run's map (or `localization.map`), checks rectified queries, takes the GT camera from the rule via `vamr.evaluation.ground_truth` (same math as the old `PoseInterpolator` calls), writes `localization/localization_used.yaml`, and the summary title names the map. Cell 39 (RGB baseline of the run's sequence): writes to `<map>/baseline/<sequence>/` instead of `outputs/wp4/<sequence>/`. |
| `src/vamr/wp2/warm_up_visualization.ipynb` | Cells 2, 4, 10: map camera, frames and images come from `paths.map`. |
| `src/vamr/wp2/e2vid_for_colmap.ipynb` | Cell 2: the input check uses the chosen map's `map_camera.txt`. |
| `src/vamr/wp2/README_wp2.md` | Inputs table, the `paths` key description, the GT camera sentence, and the sweep requirements now describe the map folder and `paths.map`. |

### WP3

| File | Change |
|---|---|
| `src/vamr/wp3/wp3_configs.yaml` | `paths.wp1_dir` ([planned]) is replaced by `paths.map: 01_peanuts_light` ([active], with a comment). The two `compare` comments that named `outputs/wp1/` and `outputs/wp4/results_query_frames.txt` were updated. |
| `src/vamr/wp3/prototype.py` | The hard-coded `WP1` is removed. New `wp1_map(cfg)`, `map_features_cache(cfg)` and `write_config_used(...)`. The option-A cache is now per map: `outputs/wp3/<map>/map_features_sp_wp1kp.pt`, created once and re-read when it exists. `setup()` reads sfm_aligned and map_frames from the map, puts `map` into the context, and gets the GT from `gt_camera(False, map)` (always cam1: events are unrectified). `run_on_query_times` writes `config_used.yaml` (map, settings, config) into its out_dir. `run()` writes `prototype_<matcher>_config_used.yaml` next to its csv. |
| `src/vamr/wp3/WP3_notebook.ipynb` | Cell 0 (md): the map folder. Cell 3 (md, D15): the cache path is per map. Cell 5: `WP1 = resolve_map(cfg["paths"]["map"]).folder`. Cell 49 (md): baseline path and GT rule. Cell 50 (comparison): details in section 5. |
| `README_WP3.md` | The `paths` row (`map` instead of `wp1_dir`), and `outputs/wp1/...` became `outputs/wp1/<map>/...` in 7 places. |

### WP1 (module defaults only; how maps are built is unchanged)

| File | Change |
|---|---|
| `src/vamr/wp1/alignment.py` | `WP1_DIR = map_dir(DEFAULT_MAP)`, i.e. `outputs/wp1/01_peanuts_light`. |
| `src/vamr/wp1/baseline.py` | `WP1_DIR = map_dir(DEFAULT_MAP)`, `WP4_DIR = WP1_DIR / "baseline"`. The `run_baseline` docstring says the default is `<map folder>/baseline/`. |
| `src/vamr/wp1/undistortion.py` | `MAP_CAMERA_PATH = map_dir(DEFAULT_MAP) / "map_camera.txt"`. |
| `README_roles.md` | The WP1 outputs, `sfm_aligned`, `alignment.txt`, the baseline row and the map path now use `outputs/wp1/<map>/...`. |

`src/vamr/evaluation.py` is **not changed**. It already takes `camera` from its caller, and every caller now picks it
with `vamr.maps.gt_camera`. `src/vamr/wp4/` does not exist in the repo. Existing comments were kept as they were,
including inline comments that still mention `outputs/wp4` / `outputs/wp1/map_camera.txt` in `baseline.py`. No
comments were added inside code. CRLF/LF line endings of every file are preserved (new files are CRLF). For the
notebooks, only the listed cell sources changed: I checked that a JSON round-trip reproduces each notebook byte for
byte, and no outputs were touched.

## 2. New config keys and defaults

| File | Key | Default | Meaning |
|---|---|---|---|
| `wp2_configs.yaml` | `paths.map` | `01_peanuts_light` | WP1 map by name = folder `outputs/wp1/<map>/`; replaces `paths.map_camera` + `paths.map_frames_csv` |
| `wp2_configs.yaml` | `localization.map` | `null` | `null` = localize a run in the map recorded in that run; a name = override |
| `wp3_configs.yaml` | `paths.map` | `01_peanuts_light` | WP1 map by name, used by `prototype.py` and the WP3 notebook; replaces `paths.wp1_dir` |
| `scripts/localize_e2vid.py` | `--map` | none (= the run's map) | replaces `--wp1` |

Map names on this PC (`vamr.maps.list_maps()`): `01_peanuts_light`, `01_peanuts_light_N107520`,
`06_ziggy_and_fuzz`, `07_ziggy_and_fuzz_hdr_N107520`, `08_peanuts_running`.

## 3. Migration for teammates

Run it **from the repo root `mini-project/`** (the script checks this and stops otherwise). It needs only the
Python standard library, so the `vamr` env or any Python 3 works. Do the dry run first, read it, then add `--apply`.

Windows (Anaconda Prompt or PowerShell):
```
cd C:\path\to\mini-project
conda activate vamr
python scripts\migrate_maps.py
python scripts\migrate_maps.py --apply
```

macOS / Linux:
```
cd ~/path/to/mini-project
conda activate vamr
python scripts/migrate_maps.py
python scripts/migrate_maps.py --apply
```

Behaviour:
- The default is a dry run: it prints every move and changes nothing.
- It is idempotent: a second run only prints `DONE ... (already there)`.
- Missing items are printed as `SKIP ... (not found)`.
- A non-empty target is never overwritten (`REFUSE`, exit code 1). An empty target folder is replaced.
- If `outputs/wp1/01_peanuts_light/` is already a map built with the WP1 config (its `config_used.yaml` has no `built_before_wp1_config`), the loose files are not mixed into it.
- Top-level files in `outputs/wp1/` that start with `.` are ignored.

## 4. Legacy runs and old results

- **Old WP2 runs**: their `config_used.yaml` has `paths.map_camera: outputs/wp1/map_camera.txt` and no `paths.map`. `run_map_name` treats them as map `01_peanuts_light`, and that is what localization uses by default. A `paths.map_camera` pointing into a subfolder would give that folder's name. A run with no `config_used.yaml` at all also counts as `01_peanuts_light`.
- **New WP2 runs** record `paths.map` and `map_used` (name, cam0/cam1, map camera line) in `config_used.yaml`, and the map in `e2vid_settings.txt`.
- **Rectified queries in a different map**: `check_rectified_queries` compares the camera the queries were rectified into (from `map_used`; for legacy runs, the camera of the run's map folder) with the chosen map's camera (kind and `map_camera.txt` line). If they differ, it stops with an error. Unrectified runs are not checked. There is no check of sequence against map.
- **Localization outputs** record the map in `localization_used.yaml` (script: in `--out-dir`, i.e. the run folder; notebook: in `<run>/localization/`) and in the summary titles.
- **WP3 outputs** record the map in `config_used.yaml` (in `same_queries_as/<run>/`) and in `prototype_<matcher>_config_used.yaml`. The comparison titles say `map <name>`.
- **Old baseline**: it moved from `outputs/wp4/` into `outputs/wp1/01_peanuts_light/baseline/`, with `00_peanuts_dark/` inside it. `outputs/wp4/06_ziggy_and_fuzz/` stays where it was.
- **Old WP3 cache**: it moved to `outputs/wp3/01_peanuts_light/map_features_sp_wp1kp.pt`, so it is re-read for that map. Any other map builds its own cache.

## 5. GT camera and rectification (decision 6)

Rule, in `vamr.maps.gt_camera`: **cam1 if the queries are unrectified OR the map is an E2VID map, cam0 otherwise**.
Where it is applied:
- `scripts/localize_e2vid.py` (default `--camera`), and through it `sweep.py`;
- WP2 notebook cell 37;
- `prototype.setup` (always cam1);
- WP3 notebook cell 50.

Rectification:
- `rectify.rectification_from_config`, WP2 notebook cells 7 and 30: for an E2VID map, undistortion into the map's pinhole camera only, with no cam1→cam0 rotation.
- `make_queries` still writes the map's PINHOLE line for rectified queries and cam1's OPENCV line for unrectified ones. That code is unchanged, and the line now comes from the chosen map.

## 6. Check outputs

### Compile / import / YAML / notebooks (`vamr` env, Python 3.10.22)
```
py_compile OK (14 files)
import OK: vamr.maps, vamr.wp1.alignment, vamr.wp1.baseline, vamr.wp1.undistortion, vamr.wp2.load_e2vid,
           vamr.wp2.rectify, vamr.wp2.write_outputs, vamr.wp2.make_queries, vamr.wp2.image_quality, vamr.wp2.sweep,
           vamr.wp3.prototype, scripts/localize_e2vid, scripts/evaluate_queries, scripts/migrate_maps
YAML OK src/vamr/wp2/wp2_configs.yaml | paths.map = 01_peanuts_light | localization = {'map': None}
YAML OK src/vamr/wp3/wp3_configs.yaml | paths.map = 01_peanuts_light
nbformat valid: WP2_notebook (40 cells), warm_up_visualization (15), e2vid_for_colmap (7), WP3_notebook (69)
WP2 read_config OK; WP3 read_config OK
```
nbformat prints a `MissingIDFieldWarning`: it comes from 2 cells of `e2vid_for_colmap.ipynb` that already had no id
before my changes.

Extra fast check (mapping table only, no E2VID). Rectification for `01_peanuts_light` is bit-identical to the old
formula with `T_cam1_cam0`. For `01_peanuts_light_N107520` it equals the identity-rotation mapping.
`window_size: null` resolves to 107520.

### Migration dry run (before `--apply`)
```
DRY RUN (nothing is changed; add --apply to do it) in C:\Users\giorg\Documents\Scaramuzza\mini-project

1. old map, loose in outputs/wp1/ -> outputs/wp1/01_peanuts_light/
[dry run] would MOVE   outputs/wp1/alignment.txt -> outputs/wp1/01_peanuts_light/alignment.txt
[dry run] would MOVE   outputs/wp1/feats-superpoint-n4096-r1024.h5 -> outputs/wp1/01_peanuts_light/feats-superpoint-n4096-r1024.h5
[dry run] would MOVE   outputs/wp1/global-feats-netvlad.h5 -> outputs/wp1/01_peanuts_light/global-feats-netvlad.h5
[dry run] would MOVE   outputs/wp1/images -> outputs/wp1/01_peanuts_light/images
[dry run] would MOVE   outputs/wp1/map_camera.txt -> outputs/wp1/01_peanuts_light/map_camera.txt
[dry run] would MOVE   outputs/wp1/map_camera.yaml -> outputs/wp1/01_peanuts_light/map_camera.yaml
[dry run] would MOVE   outputs/wp1/map_frames.csv -> outputs/wp1/01_peanuts_light/map_frames.csv
[dry run] would MOVE   outputs/wp1/map_report.txt -> outputs/wp1/01_peanuts_light/map_report.txt
[dry run] would MOVE   outputs/wp1/matches-superpoint-lightglue_pairs-sfm-seq5-retrieval20.h5 -> outputs/wp1/01_peanuts_light/matches-superpoint-lightglue_pairs-sfm-seq5-retrieval20.h5
[dry run] would MOVE   outputs/wp1/pairs-sfm-seq5-retrieval20.txt -> outputs/wp1/01_peanuts_light/pairs-sfm-seq5-retrieval20.txt
[dry run] would MOVE   outputs/wp1/sfm -> outputs/wp1/01_peanuts_light/sfm
[dry run] would MOVE   outputs/wp1/sfm_aligned -> outputs/wp1/01_peanuts_light/sfm_aligned
[dry run] would MOVE   outputs/wp1/undistorted -> outputs/wp1/01_peanuts_light/undistorted

2. outputs/wp1/01_peanuts_light/config_used.yaml
[dry run] would WRITE  outputs/wp1/01_peanuts_light/config_used.yaml

3. baseline of the old map, outputs/wp4/ -> outputs/wp1/01_peanuts_light/baseline/
[dry run] would MOVE   outputs/wp4/results_query_frames.txt -> outputs/wp1/01_peanuts_light/baseline/results_query_frames.txt
[dry run] would MOVE   outputs/wp4/results_query_frames.txt_logs.pkl -> outputs/wp1/01_peanuts_light/baseline/results_query_frames.txt_logs.pkl
[dry run] would MOVE   outputs/wp4/summary_query_frames.txt -> outputs/wp1/01_peanuts_light/baseline/summary_query_frames.txt
[dry run] would MOVE   outputs/wp4/errors_query_frames.png -> outputs/wp1/01_peanuts_light/baseline/errors_query_frames.png
[dry run] would MOVE   outputs/wp4/feats-superpoint-n4096-r1024.h5 -> outputs/wp1/01_peanuts_light/baseline/feats-superpoint-n4096-r1024.h5
[dry run] would MOVE   outputs/wp4/global-feats-netvlad.h5 -> outputs/wp1/01_peanuts_light/baseline/global-feats-netvlad.h5
[dry run] would MOVE   outputs/wp4/matches-query_frames-lightglue.h5 -> outputs/wp1/01_peanuts_light/baseline/matches-query_frames-lightglue.h5
[dry run] would MOVE   outputs/wp4/pairs-query_frames-netvlad10.txt -> outputs/wp1/01_peanuts_light/baseline/pairs-query_frames-netvlad10.txt
[dry run] would MOVE   outputs/wp4/queries_with_intrinsics.txt -> outputs/wp1/01_peanuts_light/baseline/queries_with_intrinsics.txt
[dry run] would MOVE   outputs/wp4/00_peanuts_dark -> outputs/wp1/01_peanuts_light/baseline/00_peanuts_dark

4. WP3 map-feature cache -> outputs/wp3/01_peanuts_light/
[dry run] would MOVE   outputs/wp3/prototype/map_features_sp_wp1kp.pt -> outputs/wp3/01_peanuts_light/map_features_sp_wp1kp.pt

24 moves and 1 files to do, 0 already done, 0 not found (skipped), 0 refused
```
Run from `src/` instead of the repo root, the script stops (exit 2):
`error: run this from the repo root mini-project/ (the folder with scripts/ and src/), not from ...\mini-project\src`.

`--apply` did the same 24 moves and 1 write (`24 moves and 1 files done, ... 0 refused`). A second `--apply` printed
`0 moves and 0 files done, 13 already done, 0 not found (skipped), 0 refused`. Now `outputs/wp1/` holds only map
folders, and `outputs/wp4/` holds only `06_ziggy_and_fuzz/`.

Written `outputs/wp1/01_peanuts_light/config_used.yaml`:
```yaml
map:
  sequence: 01_peanuts_light
  name: 01_peanuts_light
  output_root: outputs/wp1
  images_dir: data/EDS/01_peanuts_light
  camera: cam0
e2vid_map:
  enabled: false
built_before_wp1_config: true
note: written by scripts/migrate_maps.py. This RGB map was built before the WP1 config existed (it was loose in
  outputs/wp1/), so its exact build settings are not recorded.
```

### Map resolution (every map folder, all 8 files of `MAP_FILES` resolved)
```
map                              kind           seq                      files                GT rectified / unrectified queries
01_peanuts_light                 RGB (cam0)     01_peanuts_light         all 8 found          cam0 / cam1
    camera: PINHOLE 640 480 714.964144 739.211747 289.323349 227.985785
01_peanuts_light_N107520         E2VID (cam1)   01_peanuts_light         all 8 found          cam1 / cam1
    camera: PINHOLE 640 480 563.655237 564.698661 311.484242 216.528889
06_ziggy_and_fuzz                RGB (cam0)     06_ziggy_and_fuzz        all 8 found          cam0 / cam1
    camera: PINHOLE 640 480 714.964144 739.211747 289.323349 227.985785
07_ziggy_and_fuzz_hdr_N107520    E2VID (cam1)   07_ziggy_and_fuzz_hdr    all 8 found          cam1 / cam1
    camera: PINHOLE 640 480 563.655237 564.698661 311.484242 216.528889
08_peanuts_running               RGB (cam0)     08_peanuts_running       all 8 found          cam0 / cam1
    camera: PINHOLE 640 480 714.964144 739.211747 289.323349 227.985785

missing map -> map 'does_not_exist' not found: no folder ...\outputs\wp1\does_not_exist. Maps available in
...\outputs\wp1: 01_peanuts_light, 01_peanuts_light_N107520, 06_ziggy_and_fuzz, 07_ziggy_and_fuzz_hdr_N107520,
08_peanuts_running. (Old layout? Run `python scripts/migrate_maps.py --apply` from mini-project/.)
```

### Existing WP2 runs (`outputs/wp2/runs/`): all legacy, all resolve to `01_peanuts_light`
```
WP2 run                                          paths.map  legacy  where   run map            loc. map           GT   rect. check
colmap_01_peanuts_light_N107520                  None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
colmap_06_ziggy_and_fuzz_N107520                 None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
colmap_06_ziggy_and_fuzz_N107520_test0.0-5.0s    None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
colmap_07_ziggy_and_fuzz_hdr_N107520             None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
klt_test                                         None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
klt_test_with                                    None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
relocalization_0-10s                             None       True    events  01_peanuts_light   01_peanuts_light   cam0 ok
relocalization_0-10s_15000perwindow              None       True    events  01_peanuts_light   01_peanuts_light   cam0 ok
relocalization_0-10s_30000_norectification       None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
relocalization_0-10s_30000_norectification_dark  None       True    none    01_peanuts_light   01_peanuts_light   cam1 n/a
relocalization_0-10s_60000perwindow              None       True    events  01_peanuts_light   01_peanuts_light   cam0 ok
(every run: paths.map_camera in config_used = outputs/wp1/map_camera.txt)

rectified run relocalization_0-10s against every map:
  01_peanuts_light: ok | 06_ziggy_and_fuzz: ok | 08_peanuts_running: ok   (same cam0 PINHOLE line)
  01_peanuts_light_N107520 / 07_ziggy_and_fuzz_hdr_N107520: stops ("its queries are rectified into the camera of map
  '01_peanuts_light' (cam0: PINHOLE ...), but map ... has another camera (cam1: ...)")
```
The GT column matches what these runs used before (unrectified: cam1, rectified: cam0).

## 7. Not done, unsure, or ambiguous

1. **WP3 comparison (notebook cell 50) now uses the GT rule for each method.** Before, the WP3 rows used the WP2 run's camera `CAM`. They now use cam1, because WP3 events are always unrectified. This changes WP3 numbers only when `compare.wp2_run` is a *rectified* run; the default run is unrectified, so it is unchanged. The baseline row now uses the map's sequence and `gt_camera(True, map)` (cam0 for an RGB map, cam1 for an E2VID map) instead of the hard-coded `01_peanuts_light` / cam0. That is identical for the default map. The WP2 row uses the map the run was localized in (`localization_used.yaml` next to the results file, else the run's map).
2. **WP3 results in `outputs/wp3/prototype/same_queries_as/<run>/` are not stored per map.** Decision 7 only covers the feature cache, so I did not move them. They now get a `config_used.yaml` with the map. In the comparison cell, folders without one count as `01_peanuts_light`. If that map differs from `paths.map`, the cell stops and asks you to move or delete the folder, so results from two maps are never mixed silently. If you prefer `outputs/wp3/<map>/same_queries_as/`, that is a small change plus one more move in the migration script.
3. **`scripts/localize_e2vid.py --seq` still defaults to `01_peanuts_light`.** I left it because it is not part of this task. The sweep passes the run's sequence, but a manual call on a run of another sequence still needs `--seq`.
4. **WP2 notebook cell 39** (RGB baseline of the run's sequence) now writes to `<map>/baseline/<sequence>/`, using `localization.map`, else `paths.map`. With an E2VID map, WP1's `run_baseline_sequence` undistorts RGB frames with cam0 and will stop, because that camera differs from the map camera. That is WP1 code, which I did not change.
5. **WP2 notebook cell 37** used to read `rectification.where` from the current `cfg`. It now reads it from the run's `config_used.yaml` (falling back to `cfg`), so the GT matches how the run was actually made.
6. **WP1 defaults** (`WP1_DIR`, `WP4_DIR`, `MAP_CAMERA_PATH`) now point to `outputs/wp1/01_peanuts_light/` and its `baseline/`. The WP1 notebook passes every path explicitly, so it is unaffected. The inline comments in `baseline.py` that still mention `outputs/wp4` / `outputs/wp1/map_camera.txt` were kept, because existing comments were not to be changed.
7. **`evaluation.ground_truth` docstring** still says "use cam0 for both real frames and E2VID queries". It is outdated since the unrectified default, but it names no old path or key, so I left it.
8. **Not run**: no notebook, E2VID, SfM, localization or WP3 matching was run. The saved outputs in the notebooks still show the old paths until the cells are run again. Notebook cell code was checked only by reading it and by nbformat validation, not by execution.
9. **Your uncommitted changes**: `WP3_notebook.ipynb` and `wp3_configs.yaml` already had uncommitted changes. My edits sit on top of them, and only in the cells and lines listed above.
10. **Old historical paths left on purpose**: WP3 notebook cell 60 (`outputs/wp4/full_0-25s_...`, `outputs/wp3/prototype/full_sequence`) and the markdown of cell 48 refer to past results of the old map that are not on this PC. The planned key `paths.map_features_dir` in `wp3_configs.yaml` is unchanged.
