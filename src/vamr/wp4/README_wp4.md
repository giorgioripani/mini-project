# WP4: experiments and evaluation

Compares three ways to localize a camera in a map of [WP1](../wp1/README_wp1.md): normal RGB frames (the reference), the
E2VID images of [WP2](../wp2/README_wp2.md) and the direct matching of [WP3](../wp3/README_wp3.md). It also tests one idea
to improve WP2: using the previous pose to choose the map images.

The idea is in `src/vamr/wp4/pose_prior_retrieval.py`. The programs that run the tests and make the numbers and figures of
the report are in `scripts/`.

## Before the first run

You need the installation, all five EDS sequences and four maps. The [main README](../../../README.md) explains how to get
them, in "Data" and "Numbers and figures of the report". All paths and commands here start from the `mini-project` folder.

For a first look you don't need all this: sections 4 to 7 of `main_notebook.ipynb` compare the three methods on one
sequence.

## Launching the tests

Run these commands in this order:

```
python scripts/run_all_tests.py --plan
python scripts/run_all_tests.py --quick
python scripts/run_all_tests.py
python scripts/plot_results.py
python scripts/plot_failures.py
```

1. **`--plan`** computes nothing: it shows the tests and the number of queries (moments to localize), and stops if a
   sequence or a map is missing.
2. **`--quick`** tries every step on the first 3 seconds of each sequence, in its own folder `outputs/final_run_quick/`.
   Use it to check that everything works, not to read the results.
3. **The full run** is long. It is made of many small jobs. If it stops, start it again: the finished jobs are skipped. At
   the end it prints the jobs that failed, and tries them again the next time.
4. **`plot_results.py`** makes the tables and the figures. It needs the results of all the tests, so it doesn't work if you
   run only some of them (e.g. with `--only light dark`).
5. **`plot_failures.py`** makes the figure with the failure examples. It must run after `plot_results.py`, which creates
   its output folder.

Everything is saved in `outputs/final_run/`. Open first `summary.csv`, with one row per test and method; the tables and
figures of the report are in `outputs/final_run/report/`.

**Before a new run**, move `outputs/final_run/` away if you have built a map again or changed a setting of WP2 or WP3. The
finished jobs are not checked again, so old and new results would mix.

## The tests

| Test | Queries from | Map | What it tests |
|---|---|---|---|
| `light` | `01_peanuts_light` | `01_peanuts_light` | normal light |
| `dark` | `00_peanuts_dark` | `01_peanuts_light` | darkness; map from another recording |
| `running` | `08_peanuts_running` | `08_peanuts_running` | fast motion |
| `ziggy` | `06_ziggy_and_fuzz` | `06_ziggy_and_fuzz` | another scene |
| `ziggy_hdr` | `07_ziggy_and_fuzz_hdr` | `06_ziggy_and_fuzz` | very bright and very dark areas together (HDR); map from another recording |
| `light_control`, `ziggy_control` | as `light`, `ziggy` | as `light`, `ziggy` | normal light, but far from the map (see below) |
| `dark_event_map` | `00_peanuts_dark` | `01_peanuts_light_N107520` | darkness, in a map made from events |

In `dark` and `ziggy_hdr` two things change together: the light is difficult, and the camera is farther from the map
images, because the map comes from another recording. The two control tests separate them: they use the queries in normal
light, but hide the map images that are too close.

All the methods are tested at the same moments, one every 0.1 s, with the RGB frame closest in time. A query counts as
localized only if at least 20 matches agree with its pose. The main result is the recall: the percentage of queries with
an error of at most 5 cm and 2°, 10 cm and 5°, or 25 cm and 10°.

The script also repeats some tests with other event windows (WP2 and WP3) and with another strength of the noise filter of
E2VID, to see how much these settings matter. All the combinations are in the function `jobs()` of
`scripts/run_all_tests.py`.

## Pose prior retrieval

In WP2, NetVLAD chooses the 10 map images to match with a query, by comparing whole images. But two queries are only 0.1 s
apart, so the camera is still close to where it was. This method uses the previous pose instead (the "prior"):

1. Take the previous query, if it was localized and is at most 0.5 s old.
2. Choose the 10 map images closest to its position, among the ones that look in a similar direction (less than 30° apart).
3. Match and compute the pose exactly as in WP2.

For the first query, and after a query that failed, there is no previous pose to trust, so NetVLAD chooses the images as
before. `run_all_tests.py` runs this method by itself; in the results it is called `E2VID+prior`.
