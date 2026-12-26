# WP3 speed, resume and readability: report

Scope: `src/vamr/wp3/` is now faster, resumable and usable with any map/sequence. The networks and weights (EI-Nexus extractor, MNN/LightGlue matcher, SuperPoint) are unchanged. So are the PnP/RANSAC step and the evaluation maths.

**Result.** One query now takes about **0.6 s** instead of about **45 s** (≈ 60–80× faster) on the RTX 3050. The results are **bit-identical**: same matches in every map frame, same pose, inliers and errors. Cell C1 (99 queries × 2 windows) drops from ≈ 3.4 h to ≈ 2–3 min.

No git commands were run. All files keep their line endings: CRLF for the `.py`, `.yaml` and `.md` files, LF for `WP3_notebook.ipynb`. The new files are CRLF.

---

## 1. Changed and new files

| File | Change |
|---|---|
| `src/vamr/wp3/prototype.py` | Map features moved to the device once in `setup()` (`map_features_on_device`). Exact batched MNN (`match_mnn`). `match_frames` (MNN batched, LightGlue per frame with device-resident map features). `rank_frames` (`top_k_frames`, optional coarse-to-fine `map_frames`). Resumable `run_on_query_times`: saves after every query, checks settings, shows progress and ETA. Sequence from `run.sequence` or the WP2 run. H, W from the calibration (cam1) and the map camera. `same_queries_dir(map, run)`. New diagnostics column `frames_matched`. All existing comments kept, none added. |
| `src/vamr/wp3/load_einexus.py` | `einexus_modules()` also returns EI-Nexus's own `find_nn` and `mutual_check` (used by the exact MNN). |
| `src/vamr/wp3/compare.py` (new) | The functions behind the comparison: `wp2_runs`, `comparison_setup`, `describe`, `run_missing_wp3`, `compare_methods`, `plot_errors_over_time`. Same rules as C1. |
| `src/vamr/wp3/WP3_run.ipynb` (new, 10 cells) | Setup from the config → list of WP2 runs and the chosen one → WP3 on its query times (resumable) → comparison table vs WP2 and the baseline → errors-over-time plot. Uses only `compare.py`. |
| `src/vamr/wp3/wp3_configs.yaml` | `run.sequence`, `matching.map_frames` and `matching.top_k_frames` are now `[active]`, with one-line descriptions. The `wp3_windows_ms` comment shows the new path and timing. |
| `src/vamr/wp3/WP3_notebook.ipynb` | Sources of cells 48, 49 and 50 only, no outputs touched. New results path, re-run snippet fixed, and the old map-mismatch check removed (folders are now per map). |
| `scripts/migrate_maps.py` | New step 5: `outputs/wp3/prototype/same_queries_as/<run>/` → `outputs/wp3/01_peanuts_light/same_queries_as/<run>/`, plus `config_used.yaml` (map 01_peanuts_light) where missing. |
| `src/vamr/wp3/README.md` | Two sentences: the `map_frames` meaning (section 4.4 table) and speed/resume/where results go (section 4.3 "Cost"). |
| `REPORT_wp3_speed.md` (new; now `src/vamr/wp3/REPORT_wp3_speed.md`) | This report. |

**Notebook cells about results that are absent.** Cell 60 (`outputs/wp4/full_0-25s_...`, `outputs/wp3/prototype/full_sequence`) and cells 62, 64 and 66 already skip with a clear message. Cell 58 only defines the `full_sequence` path and plots the GT rotation speed, which works without those results. No further change was needed.

## 2. Profile (one query, 20 ms window, `relocalization_0-10s_30000_norectification`, CUDA, 373 map frames)

Times in seconds, from `torch.cuda.synchronize()` around each step.

| Step | before, q0 | before, q1 | after, q0 | after, q1 | after, q2 | after, `map_frames: 5`, q1 |
|---|---:|---:|---:|---:|---:|---:|
| read events (events.h5) | 0.039 | 0.033 | 0.023 | 0.032 | 0.018 | 0.026 |
| voxel grid + mask | 0.117 | 0.098 | 0.090 | 0.102 | 0.064 | 0.098 |
| event extractor | 0.880 | 0.407 | 0.649* | 0.122 | 0.118 | 0.121 |
| **matching, all frames** | **41.188** | **46.195** | **0.390** | **0.322** | **0.306** | **0.123** (139 frames) |
| lift to 3D | 0.025 | 0.014 | 0.016 | 0.013 | 0.014 | 0.015 |
| PnP (RANSAC) | 0.048 | 0.012 | 0.038 | 0.015 | 0.019 | 0.015 |
| **total** | **42.30** | **46.76** | **1.21** | **0.61** | **0.54** | **0.40** |

\* The first query includes CUDA warm-up. Setup (map features from the cache, networks) takes ≈ 4–5 s, before and after.

**Why matching was slow.** EI-Nexus's `MNN.forward` ends with a Python loop over the event keypoints, `if matches0[0][j] > -1`. Each iteration is one GPU→CPU sync, so 1024 syncs per frame × 373 frames per query. That explains the ≈ 14 % GPU use. The similarity maths itself takes milliseconds.

With `map_frames: 5`, query 1 had the same top-10 frames, pairs, pose and inliers as `all` (q0–q2: 992/681/878 pairs, 340/356/412 inliers in both modes). This was checked on 3 queries only. The option is off by default.

## 3. Equivalence check: old vs new (3 queries, 20 ms)

The old `prototype.py` (a copy made before the change) and the new one ran in the same process on the first 3 queries of `outputs/wp2/runs/relocalization_0-10s_30000_norectification/query_times.csv`. The check also compares against the existing 99-query results (`diagnostics_20ms.csv`, made by the old code).

```
device cuda, map frames 373, reference outputs\wp3\prototype\same_queries_as\relocalization_0-10s_30000_norectification\diagnostics_20ms.csv

query_e2vid/000000.png (t_end 1644768486.594542):
  event keypoints identical: True (1024)
  matches identical in 373/373 map frames (61798 matches in total)
  top-10 frames identical: True | 2D-3D pairs identical: True (992)
  pose R, t and inliers bit-identical: True (340 inliers)
  diagnostics row identical old vs new: True; new vs reference CSV (old full run): True
  errors: 1.3403 cm / 0.6995 deg (reference 1.3403 cm / 0.6995 deg)
  runtime per query: old 49.6 s, new 0.82 s (x61); reference CSV runtime_s 54.5
query_e2vid/000001.png (t_end 1644768486.694409):
  event keypoints identical: True (1024)
  matches identical in 373/373 map frames (61444 matches in total)
  top-10 frames identical: True | 2D-3D pairs identical: True (681)
  pose R, t and inliers bit-identical: True (356 inliers)
  diagnostics row identical old vs new: True; new vs reference CSV (old full run): True
  errors: 1.1853 cm / 0.3394 deg (reference 1.1853 cm / 0.3394 deg)
  runtime per query: old 45.7 s, new 0.86 s (x53); reference CSV runtime_s 64.3
query_e2vid/000002.png (t_end 1644768486.796234):
  event keypoints identical: True (1024)
  matches identical in 373/373 map frames (63856 matches in total)
  top-10 frames identical: True | 2D-3D pairs identical: True (878)
  pose R, t and inliers bit-identical: True (412 inliers)
  diagnostics row identical old vs new: True; new vs reference CSV (old full run): True
  errors: 0.9732 cm / 0.3297 deg (reference 0.9732 cm / 0.3297 deg)
  runtime per query: old 42.4 s, new 0.81 s (x52); reference CSV runtime_s 63.6

ALL IDENTICAL
```

(The "new" runtime here was measured with the old code's model sharing the GPU in the same process. Run alone it is 0.5–0.6 s, see section 2.)

**How the batched MNN stays exact** (`prototype.match_mnn`):

1. Each frame's similarity is computed with EI-Nexus's own call, `torch.einsum("bnd,bmd->bnm")` on (1, N, D) × (1, M, D), so the values are bit-identical.
2. The similarities are stacked into one padded (B, N, max M) tensor (−inf padding, 64 frames per chunk). Nearest neighbours of all frames come from one `topk(1)` per direction, and the mutual check works as in EI-Nexus.
3. A frame with an exact tie (a row or column maximum that is not unique) is redone with EI-Nexus's `find_nn` and `mutual_check`, because `topk`'s choice could depend on the tensor layout. The same happens if a ratio or distance threshold is set in the matcher config. Frames or windows without keypoints give no matches, as in EI-Nexus.
4. There is one `.cpu()` per chunk instead of one sync per keypoint.

**Why not one big matrix product.** A single GEMM over all map descriptors (or a padded batched einsum) is another ≈ 0.25 s faster per query. But cuBLAS then uses other kernels, and almost every similarity differs by up to ≈ 8·10⁻⁷. On the 3 test queries the matches still came out the same. With near-ties, though, a match could flip, so identical results would not be guaranteed. That is why this path is not used.

**LightGlue** keeps EI-Nexus's per-frame matcher (`match_one`), now with the map features already on the device. It was not part of the equivalence check: the config uses MNN, and LightGlue's code path is unchanged apart from where the tensors live.

## 4. Resume check (3 queries, interrupted after 1, restarted)

A 3-query copy of the run's `query_times.csv` was used, with the output in the scratchpad. The first process was killed as soon as one query was saved, then restarted:

```
=== run 1: start, kill as soon as 1 query is saved
map 01_peanuts_light, features: 373 frames (0 s)
20 ms: 1/3 queries | 1 s elapsed, ~2 s left
[killed] files: ['config_used.yaml', 'diagnostics_20ms.partial.csv', 'partial_20ms.pkl']; partial rows: 1
=== run 2: restart
map 01_peanuts_light, features: 373 frames (0 s)
20 ms: resuming, 1 queries already done (partial_20ms.pkl)
20 ms: 2/3 queries | 1 s elapsed, ~1 s left
20 ms: 3/3 queries | 2 s elapsed, ~0 s left
20 ms: done -> ...\resume_test\out\results_20ms.txt
exit 0; files: ['config_used.yaml', 'diagnostics_20ms.csv', 'results_20ms.txt', 'results_20ms.txt_logs.pkl']
                  name  num_inliers  pos_err_m  rot_err_deg  runtime_s
query_e2vid/000000.png          340   0.013403     0.699455        1.2
query_e2vid/000001.png          356   0.011853     0.339406        1.1
query_e2vid/000002.png          412   0.009732     0.329727        0.6
```

The resumed `results_20ms.txt` is byte-identical to the first 3 lines of the old 99-query `results_20ms.txt`.

Settings mismatch, tested directly on `load_partial`:

```
20 ms: partial_20ms.pkl was made with other settings (matching, top_k): starting over
```

**How it works.** After every query, `partial_<w>ms.pkl` (settings, poses, inlier logs, rows) is written. It goes to a temporary file first and is then renamed, so an interruption never leaves a broken file. A readable `diagnostics_<w>ms.partial.csv` is written next to it.

On restart, the saved queries are skipped only if all of these match: map (name, camera), sequence, query-times file, window, top_k, seed, matching (`matcher`, `map_frames`) and the `keypoints` overrides. Otherwise the window starts over, and the message names the settings that differ.

When a window is complete, the final `results_<w>ms.txt`, `results_<w>ms.txt_logs.pkl` and `diagnostics_<w>ms.csv` are written in query-time order, as before, and the partial files are removed. Progress is printed after the 1st query, every 10th query and the last one, with elapsed time and ETA.

## 5. Config keys

| Key | Default | Status / meaning |
|---|---|---|
| `run.sequence` | `01_peanuts_light` | now `[active]`. Default sequence for `prototype.setup` / `run`. `run_on_query_times` uses the WP2 run's sequence (its `config_used.yaml`) and falls back to this key. The old `seq="01_peanuts_light"` defaults are gone. |
| `matching.top_k_frames` | `10` | now `[active]`. K frames with the most matches go to the pose (it was hard-coded to 10). |
| `matching.map_frames` | `all` | now `[active]`. `all` matches every registered map frame, as before. An integer S means coarse-to-fine: match every S-th frame, then the frames within S of the K best of those, and rank all frames matched (ties by name order, as before). Off by default. |
| `paths.map` | `01_peanuts_light` | already `[active]` (maps refactor). Also chooses the WP3 results folder `outputs/wp3/<map>/same_queries_as/<wp2 run>/`. |

H and W are no longer constants. The event side comes from the calibration (`cam1.size`), the map side from the map's `map_camera.txt`. Both are 480×640 for EDS, so results are unchanged (section 3).

## 6. Migration step (WP3 results per map)

`scripts/migrate_maps.py` has a new **step 5**. It moves each `outputs/wp3/prototype/same_queries_as/<wp2 run>/` to `outputs/wp3/01_peanuts_light/same_queries_as/<wp2 run>/`. It also writes a `config_used.yaml` (map `01_peanuts_light`, camera cam0, its `map_camera` line, and a note that the exact settings were not recorded) in every such folder that has none.

Like the other steps, it is a dry run by default, idempotent, and refuses to overwrite a non-empty target.

Run here, from the repo root:

```
# dry run
5. WP3 results on WP2 query times, outputs/wp3/prototype/same_queries_as/<wp2 run>/ -> outputs/wp3/01_peanuts_light/same_queries_as/<wp2 run>/
[dry run] would MOVE   outputs/wp3/prototype/same_queries_as/relocalization_0-10s_30000_norectification -> outputs/wp3/01_peanuts_light/same_queries_as/relocalization_0-10s_30000_norectification
[dry run] would WRITE  outputs/wp3/01_peanuts_light/same_queries_as/relocalization_0-10s_30000_norectification/config_used.yaml
1 moves and 1 files to do, 13 already done, 0 not found (skipped), 0 refused

# --apply
MOVE   outputs/wp3/prototype/same_queries_as/relocalization_0-10s_30000_norectification -> outputs/wp3/01_peanuts_light/same_queries_as/relocalization_0-10s_30000_norectification
WRITE  outputs/wp3/01_peanuts_light/same_queries_as/relocalization_0-10s_30000_norectification/config_used.yaml
1 moves and 1 files done, 13 already done, 0 not found (skipped), 0 refused

# --apply again (idempotent)
DONE   no run folders in outputs/wp3/prototype/same_queries_as/
DONE   outputs/wp3/01_peanuts_light/same_queries_as/relocalization_0-10s_30000_norectification/config_used.yaml (already there)
0 moves and 0 files done, 15 already done, 0 not found (skipped), 0 refused
```

**How teammates run it.** From the repo root, in the `vamr` environment. It looks first and changes nothing; then apply:

Windows (Anaconda Prompt or PowerShell):
```
conda activate vamr
python scripts\migrate_maps.py
python scripts\migrate_maps.py --apply
```

macOS (Terminal):
```
conda activate vamr
python scripts/migrate_maps.py
python scripts/migrate_maps.py --apply
```

Running it again is safe: finished steps print `DONE`. Teammates who never ran WP3 just see `skip` for steps 4–5.

## 7. `[planned]` keys still not implemented

- `run.name`
- `run.overwrite`
- `run.t_start`
- `run.t_end`
- `paths.calib`
- `paths.map_features_dir`
- `paths.output_root`
- `keypoints.input_scale`
- `matching.map_keypoints`
- `matching.max_map_keypoints`

They are all left in the config unchanged.

## 8. Open issues and uncertainties

- **Tie fallback is exact but not timed on real ties.** On the 3 test queries no frame hit the fallback path (exact float32 ties are rare). If many frames had ties, those frames would fall back to EI-Nexus's per-frame `find_nn` (still without the slow sync loop), so a query would be at most ≈ 0.7 s slower.
- **Equivalence was checked on 3 queries at 20 ms with MNN only**, as agreed. The batched path cannot change results by construction (same similarity call, same argmax semantics, ties delegated to EI-Nexus). The 99-query C1 results were not recomputed (no long runs). The existing ones were made by the old code and are bit-identical on the 3 queries checked.
- **LightGlue path not re-run.** It only gains device-resident map features. Its speed (and that of a LightGlue run of C1) was not measured.
- **`map_frames: S`** was tested for speed and on 3 queries only. Its effect on recall over a full run is not known. It is off by default.
- **New diagnostics column `frames_matched`** (number of map frames matched for the query: 373 with `all`). Old diagnostics CSVs lack it. Nothing that reads the CSVs indexes columns by position.
- **Resume compares the settings listed in section 4**, not the network weights or the map-features cache. If a checkpoint or the cache is replaced in the middle of a run, delete the `partial_*` files by hand.
- **`setup()` memory.** All map descriptors live on the device: 373 frames × ≈ 400 keypoints × 256 floats ≈ 150 MB here. A much larger map could need more GPU memory. `MATCH_CHUNK_FRAMES` (64) also bounds the padded similarity buffer (≈ 64 × 1024 × 625 floats ≈ 160 MB).
- **Leftovers.** `outputs/wp3/prototype/same_queries_as/` is now an empty folder; it can be deleted by hand. Running `WP3_run.ipynb` as a test wrote `errors_over_time.png` (and refreshed the evaluation files) in `outputs/wp4/compare/relocalization_0-10s_30000_norectification/` (git-ignored).
- **Old results path in history.** The dated narrative of `WP3_notebook.ipynb` (cell 48, "Step 1, 1 Dec 2026") now points to the new folder. No notebook or README still names `outputs/wp3/prototype/same_queries_as*`.

---

## 9. Addendum: WP3 example figures in `WP3_run.ipynb`

The keypoints figure (old `WP3_notebook` cell 36) and the coloured matches figure (cell 38) are now shown for a few queries per window. Nothing about results changed: no change to matching, PnP, evaluation, the saved results files or the networks.

**Files changed**

| File | Change |
|---|---|
| `src/vamr/wp3/viz.py` | New `map_image`, `map_keypoints` (from the context's map: `images/`, local_feats `.h5`). New `match_colors(ctx, r, frame, px=12.0)` (same code as cell 38, `prototype.reprojection_error_gt` with the same +0.5). New `confirmed_per_rank`, `show_matches(ax, ctx, r, label, frame=None, px=12.0)`. New `matches_figure(ctx, r, frame=None, px=12.0, label=None, title=None)` and `keypoints_figure(ctx, r, frame=None, title=None)`, which return the figure. Existing code and comments untouched; LF kept. |
| `src/vamr/wp3/compare.py` | New `example_figures(cfg, info, which=None, windows_ms=None, device=None)`, plus helpers `pick_queries` and `saved_run_settings`. |
| `src/vamr/wp3/wp3_configs.yaml` | New key `compare.example_queries`. |
| `src/vamr/wp3/WP3_run.ipynb` | Two new cells (markdown on how to read the figures, code calling `example_figures`) after the comparison table. The next heading is renumbered "## 5. Errors over time". The file had been run in Jupyter in the meantime: its outputs and LF line endings were kept. |
| `src/vamr/wp3/WP3_notebook.ipynb` | Cells 36 and 38: sources only, outputs untouched. Their local plotting code is replaced by calls to `viz`, because the figures stay pixel-identical (check below). Cell 46 still uses `match_colors`, `show_matches` and `confirmed_per_rank`, so cell 38 keeps those three names as one-line aliases to the `viz` functions. |

**New config key**

`compare.example_queries: [first, worst]  # [active]`

- `first`: the first query.
- `worst`: the largest position error; a query without a pose counts as worst.
- `best`: the smallest position error.
- an integer: a query index (negative counts from the end).
- `[]`: no figures.

**Where the figures go:** `outputs/wp3/<map>/same_queries_as/<wp2 run>/figures/keypoints_<w>ms_<label>.png` and `matches_<w>ms_<label>.png`, where `<label>` is `first`, `worst`, `best` or `q<index>`. The overall title of each figure gives the window, the label, the query name, `t_end` and the time since the first GT pose.

**How the queries are re-run.** `prototype.setup` runs once, with events read per query. The matching and keypoints sections, `top_k` and seed come from the folder's `config_used.yaml`. The existing 20 ms results were migrated and record no settings, so the current config is used for them; this is printed. The inliers and errors of each re-run are compared with its diagnostics row (`num_inliers` equal, errors equal within 1e-9 relative), and a `WARNING` is printed if they differ.

**Check output** (compare.wp2_run = `relocalization_0-10s_30000_norectification`, 20 ms, 2 queries, CUDA):

```
config_used.yaml records no WP3 settings: re-running with the current config
map 01_peanuts_light, features: 373 frames (0 s)
20 ms, first: query_e2vid/000000.png | inliers 340 (saved 340), error 1.34 cm / 0.70 deg (saved 1.34 cm / 0.70 deg)
20 ms, worst: query_e2vid/000059.png | inliers 150 (saved 150), error 3.10 cm / 1.07 deg (saved 3.10 cm / 1.07 deg)
figures saved in ...\outputs\wp3\01_peanuts_light\same_queries_as\relocalization_0-10s_30000_norectification\figures
example_figures: 2 pairs, 10.4 s, all same as saved: True
['keypoints_20ms_first.png', 'keypoints_20ms_worst.png', 'matches_20ms_first.png', 'matches_20ms_worst.png']
```

The old cell 36/38 code (copied verbatim, with the notebook's `h5` and `map_img`) was compared with the new `viz` functions on the same `localize_query` result (t + 1.0 s, 20 ms), rendered to PNG:

```
keypoints figure pixel-identical (cell 36 vs viz): True
matches figure pixel-identical (cell 38 vs viz): True
match_colors identical map/frame_0000000090.png True
match_colors identical map/frame_0000000110.png True
match_colors identical map/frame_0000000125.png True
confirmed_per_rank identical: True [188, 180, 170, 145, 214, 182, 129, 196, 201, 182]
show_matches(frame=rank 2 ) pixel-identical: True
show_matches(frame=rank 3 ) pixel-identical: True
```

I looked at the PNGs. They render like the originals: event window with black keypoints next to the map frame with yellow WP1 keypoints, and green/red/grey match lines with the same panel title.

The first version put the query line into the matches panel title, which made it too long and clipped. That line is now the figure's overall title, and the panel title is unchanged from cell 38.

**Unsure / notes**

- `compare.wp3_windows_ms` is now `[20, 50]` in the config, but only 20 ms results exist on this PC. `example_figures` skips a window without diagnostics (with a message). In the notebook, cell "2." (`run_missing_wp3`) would first compute the 50 ms window (99 queries, about 1–2 min on GPU). I did not run it (no full runs), and I did not execute `WP3_run.ipynb` end to end this time. The new code cell was not run inside Jupyter; `example_figures` itself was run from Python.
- The worst 20 ms query (000059, 3.1 cm) has a rank-1 frame with mostly red matches (26 confirmed, 202 wrong), but the pose is still good: the pose uses all top-10 frames, the figure shows only rank 1. This is expected, and the markdown cell says so.
- Saved settings are read from the folder's single `config_used.yaml`. It is rewritten by every `run_on_query_times` call, so if windows were computed at different times with different matching settings, the re-run of the older window may differ. The warning catches this.
- `WP3_notebook.ipynb` cells 36/38 were not re-executed: their saved outputs are left as they were. They were made on CPU, while my pixel check ran on CUDA with old and new code on the same inputs.
