# WP2 parameter experiments (Person 3)

Each `.yaml` file here is one experiment: **one parameter swept over a few values, on the tuning sequences**, with
localization and evaluation for every value; `V_validation` then checks the chosen settings on new scenes. Anyone with time or a GPU can run one, tick it off in the checklist
below and commit the small results table. `wp2_configs.yaml` is never changed.

## How settings are built

```
wp2_configs.yaml   <-   base.yaml   <-   <experiment>.yaml      (later files win)
(all defaults)          (best settings so far)   (the swept parameter + anything it needs)
```

`base.yaml` holds the best settings of the image quality test (8 Dec 2026): unrectified images, **107 520 events per
window**, **bilateral filter σ = 1.0**, continuous memory, one query every 0.1 s over the whole sequence. Every
experiment changes one thing from there, so results are comparable across experiments: the value `107520` of A,
`1.0` of D, `none` of C and the continuous runs are all the same reference setting.

## Before running

1. `pip install -e .` once in `mini-project/`, `conda activate vamr`.
2. The sequence in `data/EDS/<sequence>/` (events.h5, stamped_groundtruth.txt) and `data/EDS/calib.yaml`
   (check with Giorgio that the sequence uses this calibration).
3. Its **WP1 map** in `outputs/wp1/<sequence>/` (`wp1_configs.yaml` with `map.name: null`): `sfm_aligned/`,
   `map_camera.txt`, both feature files. A map elsewhere: `wp1_maps={"<sequence>": "outputs/wp1/<folder>"}`.
4. The E2VID weights in `third_party/rpg_e2vid/pretrained/`.

Missing inputs are listed and that sequence is skipped; the others still run.

## How to run

In `run_experiment.ipynb`, run cell 1 (setup), then in a new cell instead of cells 2-4:

```python
from vamr.wp2.experiment_configs import run_experiment_file

run_experiment_file("A_window_size", dry_run=True)        # 1. check: what would run, what is missing
run_experiment_file("A_window_size")                      # 2. all sequences of the file
run_experiment_file("A_window_size", ["01_peanuts_light"])                   # only some sequences
run_experiment_file("A_window_size", ["01_peanuts_light"], t_start=5, t_end=15)   # quick test on 10 s
```

- **Results:** `outputs/wp2/experiments/<experiment>/<sequence>/<parameter>=<value>/` (images, poses, per-query
  errors, error-over-time plot), plus `sweep_results.csv` per sequence.
- **For the team:** each finished sequence's table is copied to `experiments/results/<experiment>__<sequence>.csv`
  and one figure over all finished sequences is drawn, `experiments/results/<experiment>.png`, plus one table per
  metric (values × sequences), printed and saved as `experiments/results/<experiment>_summary.csv`. To show them again
  later: `from vamr.wp2.experiment_configs import summary_tables, plot_experiment; summary_tables("A_window_size")`. **Commit these** (a
  few kB); `outputs/` stays out of git. Quick-test tables carry the span in their name (`..._5-15s`): don't commit them.
- **Interrupted?** Run the same call again: finished values are skipped.
- **Compute:** E2VID runs on every window of the whole sequence for every value, so use a GPU for full runs. On a
  laptop CPU (~0.7 s per window) use `t_start` / `t_end`. Costliest: small windows (A 30 000, B 5 ms).

## Tuning set and test set

Settings are chosen on three sequences and checked on three others, so the reported numbers do not flatter the
settings that were tuned on them.

| Set | Sequences | Why |
|---|---|---|
| **Tuning** (sweeps A-E) | `01_peanuts_light`, `00_peanuts_dark`, `08_peanuts_running` | same objects, one factor changed at a time: light (00 vs 01), speed (08 vs 01) |
| **Test** (V only) | `02_rocket_earth_light`, `03_rocket_earth_dark`, `06_ziggy_and_fuzz` | other scenes: do the chosen settings generalize? Never used for tuning |

## The experiments

| File | Parameter → values | Sequences | Question |
|---|---|---|---|
| `A_window_size` | events per window → 30 000, 60 000, **107 520**, 200 000 | tuning (3) | best window size, and does it change with light and speed? |
| `B_window_duration` | fixed-duration windows → 5, 10, 20, 33 ms | tuning (3) | fixed time instead of fixed events: better, worse, which duration? |
| `C_enhancement_dark` | enhancement → **none**, clahe, hist_eq | 00 (dark) | does contrast enhancement help in a dark scene? |
| `D_bilateral` | bilateral filter σ → 0, 0.5, **1.0**, 2.0 | tuning (3) | does the filter help localization too, and which strength? |
| `E_memory` | fresh memory fed only the last 0.05 / 0.2 / 1.0 s before each query (vs continuous) | tuning (3) | does a bounded memory avoid carry-over over a long sequence? |
| `P_pose_prior` (WP4) | retrieval from the previous pose instead of NetVLAD; frames per query k → 5, 10 | 01 (proof of concept) | does it beat NetVLAD, and how often is NetVLAD still needed? |
| `V_validation` | two variants: **default** (30 000 events, no filter) vs **best** (`base.yaml`) | test (3) | do the chosen settings also win on new scenes? |

Bold = the reference setting (`base.yaml`). Every experiment keeps all other `base.yaml` settings, including the
bilateral filter (σ = 1.0), except D, which sweeps it.

**A, window size (fixed number of events).** A window ends after N events, so its duration follows the event rate.
107 520 is E2VID's training density and gave the sharpest images in fast motion. Smaller N = shorter windows with
fewer edges each; larger N = more motion inside one window. In dark scenes the event rate drops, so the same N lasts
longer: A tells us whether dark sequences need a smaller N (e.g. 60 000).

**B, window duration (fixed time).** Every window lasts the same time, whatever the event rate: dense windows in
fast or textured parts, sparse ones in slow or dark parts. Comparing B's best with A's best answers "fixed events or
fixed time?" for each sequence.

**C, contrast enhancement in the dark.** CLAHE and histogram equalization gave no gain in 01_peanuts_light (they
amplify E2VID's noise together with the edges). Dark scenes are the one case where they might still help, so only
the dark tuning sequence is run (on top of the bilateral filter).

**D, bilateral filter strength.** The filter averages each pixel with neighbours of similar brightness: grain goes,
edges stay. It gave +45 % inliers and a better mini SfM; D checks that it also improves localization in the map, on
every sequence, and whether a weaker or stronger filter is better (σ scales E2VID's 25-grey-level range and space
parameters).

**E, memory length.** E2VID's memory normally runs over the whole sequence and may carry blur from slow phases and
dots forward. Here every query gets a fresh memory fed only the last 0.05 / 0.2 / 1.0 s. Queries every 0.5 s (every
5th of A's query times) keep the cost down. Reference: A's `window_size=107520` run (continuous memory, same settings).

**P, pose-prior retrieval (WP4 idea).** Queries are 0.1 s apart, so the camera is close to where it was. For each
query in time order: if the previous one was localized (≥ 20 inliers, at most 0.5 s ago), match against the k map
frames nearest to that pose (looking within 30° of its direction); otherwise fall back to NetVLAD. Matching and PnP
are the team's ("ours" in `localize_e2vid.py`), so only the retrieval differs. It **reuses A's `window_size=107520`
run** of the same sequence (run A there first): no new E2VID images, only matching and PnP. The table has a
`netvlad` row (the run's own results) next to the k values, plus:
- *retrieval hit rate*: share of queries where a chosen map frame really sees the query's scene (judged with the
  ground truth, evaluation only), next to NetVLAD's for the same k: tells whether NetVLAD's mistakes cause failures;
- *share of queries that needed NetVLAD*: the speed argument (NetVLAD has to run on those query images only) and
  the robustness one (each fallback follows a failure). Wall time is not a fair speed measure here: LightGlue is
  reloaded for every query.

Proof of concept on `01_peanuts_light`; if it helps, add `00_peanuts_dark` and `08_peanuts_running` to its
`sequences:` list (or pass them to `run_experiment_file`), then compare on the test set. Code:
`src/vamr/wp4/pose_prior_retrieval.py`; settings (k, maximum gap, angle, inliers) in `P_pose_prior.yaml`.

**V, validation on new scenes.** No sweep: two full runs per test sequence, the old default and the best settings.
Run it last, after `base.yaml` has been updated with the winners: then "best" is simply `base.yaml`.

## Choosing the winners (by hand)

There is no formula: we look at the tables and figures together and decide. Things to check before calling a value
better:

- **All metrics, not one.** Median errors say how good the typical query is; recall says how many queries are good
  enough; the success rate says how many got a pose at all. A value that lowers the median but loses queries is not
  clearly better.
- **Every sequence.** Prefer a value that wins on all tuning sequences, or at least loses on none. If dark or fast
  sequences prefer another value, that is a finding in itself (and an argument for adaptive settings), not noise to
  average away. The "mean over sequences" column is a summary, not the decision.
- **Size of the difference.** Each number comes from one run of ~100-300 queries: differences of a fraction of a
  centimetre or a few points of recall are within noise. When in doubt, keep the reference setting.
- **Where in the sequence.** The error-over-time plot of each run (`outputs/.../<value>/*_errors.png`) shows whether a
  value fixes the fast or dark parts or only shifts the easy ones.
- **Cost.** Runtime is in the tables: a setting that is a bit better but twice as slow needs a reason.

Write the decision and its reason in one or two sentences under the experiment's checklist entry, then update
`base.yaml`.

## Order (phases of the parameter study plan)

1. **Pilot:** A on `01_peanuts_light` with `t_start=5, t_end=15`, to check the whole chain (minutes on a GPU).
2. **Sweeps on the tuning set, one at a time:** A, then D, then E, B, C. **After each, update `base.yaml`** if another
   value clearly won on all three sequences (or lost on none), so the next experiment starts from the better setting.
   This tunes one parameter at a time and ignores interactions (e.g. the best filter strength depending on N):
   mention it in the report.
3. **WP4 proof of concept:** P on `01_peanuts_light` as soon as A has run there (minutes: no E2VID).
4. **Validation:** V on the test set with the final `base.yaml`.
5. **Deliverables:** the figures in `results/`, one per experiment; per-run error-over-time plots in `outputs/`. The
   summary table (real-frame baseline / default E2VID / best settings / WP3 per sequence) is made with the group once
   all maps exist.
6. **Failure cases:** from the per-query errors of the reference runs: where recall drops, at what speed and event rate.

## Checklist

Tick a box (and add your name) when the sequence's results table is committed in `results/`.

- **A_window_size**
  - [ ] 01_peanuts_light
  - [ ] 00_peanuts_dark
  - [ ] 08_peanuts_running
- **D_bilateral**
  - [ ] 01_peanuts_light
  - [ ] 00_peanuts_dark
  - [ ] 08_peanuts_running
- **E_memory**
  - [ ] 01_peanuts_light
  - [ ] 00_peanuts_dark
  - [ ] 08_peanuts_running
- **B_window_duration**
  - [ ] 01_peanuts_light
  - [ ] 00_peanuts_dark
  - [ ] 08_peanuts_running
- **C_enhancement_dark**
  - [ ] 00_peanuts_dark
- **P_pose_prior (WP4, after A on the same sequence)**
  - [ ] 01_peanuts_light (proof of concept)
- **V_validation (after updating base.yaml)**
  - [ ] 02_rocket_earth_light
  - [ ] 03_rocket_earth_dark
  - [ ] 06_ziggy_and_fuzz

## Later (not set up yet)

- **Across maps** (RGB map vs E2VID map, baseline vs WP2 vs WP3): once all maps exist and the best event settings
  are chosen with the group.
- **Ideas that need code first:** windows with a time cap (N events or at most ~30 ms, for dark scenes), overlapping
  windows (`windowing.stride`), a hot-pixel mask (`e2vid.hot_pixels_file`).
