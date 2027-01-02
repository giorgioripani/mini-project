# WP3: direct event–image matching with EI-Nexus

This file says **what WP3 is, how to run it and where its results are**. Times are in seconds and positions in metres. The
world frame is the one of the ground truth (the camera poses measured by the dataset). All paths and commands here start
from the `mini-project` folder.

**Quick start.** You need the installation and the EDS sequence (see the [main README](../../../README.md)), a map of
[WP1](../wp1/README_wp1.md), and a run of [WP2](../wp2/README_wp2.md) localized in that map. All settings live in
`src/vamr/wp3/wp3_configs.yaml`, where each one is explained by a comment.

1. In `wp3_configs.yaml`, write the name of the WP2 run in `compare.wp2_run` and its map in `paths.map`.
2. Run section 5 of `main_notebook.ipynb`, or open `src/vamr/wp3/WP3_run.ipynb`, which also shows the matches and a table
   that compares WP2 and WP3.

An interrupted run continues where it stopped, and finished results are reused. Section 5 first checks that the map and
the settings are still the same. `WP3_run.ipynb` does not: after you build the map again or change `keypoints`, use
section 5.

The results are in `outputs/wp3/<map>/same_queries_as/<wp2 run>/`. Open first `diagnostics_50ms.csv`, with one row per
query (50 is the length of the window), and the pictures in `figures/`. The comparison table of `WP3_run.ipynb` is saved
as one summary per method in `outputs/wp4/compare/<map>/<wp2 run>/`. The checks and experiments made during the
development are in `WP3_notebook.ipynb`, which is only meant to be read.

---

## 1. The problem

**Task (project description).** *"WP3 — Evaluate direct event-image matching. Replace image reconstruction with an existing event-image matcher and compare localization performance."* The matcher is EI-Nexus: Yi et al., *EI-Nexus: Towards Unmediated and Flexible Inter-Modality Local Feature Extraction and Matching for Event-Image Data*, WACV 2025.

**What changes compared with WP2.** In WP2, events are first turned into an image (E2VID), and that image is then treated like any photo. In WP3 there is **no reconstructed image**. EI-Nexus finds keypoints (points that are easy to recognize) **directly in a window of events**, and gives each one a descriptor (a vector that describes the area around it). These descriptors can be compared with the ones that SuperPoint gives for normal images, so the events can be matched with the map images. Everything after the matches is the code shared with WP2, in `vamr.pose` and `vamr.evaluation`.

```
WP2:  events → E2VID image → NetVLAD retrieval → SuperPoint + LightGlue ──┐
                                                                          ├→ 2D–2D matches → 2D–3D pairs → pose → evaluation
WP3:  events → voxel grid → EI-Nexus event keypoints ─┐                   │
                                                      ├→ EI-Nexus matcher ┘
      WP1 map keypoints + EI-Nexus descriptors ───────┘   (computed once per map)
```

**Formulation.**

- **Events.** The event camera (`cam1`) gives a stream of events $e_j = (x_j, y_j, t_j, p_j)$: pixel, time, and polarity $p_j \in \{-1, +1\}$ (the brightness went down or up).
- **Query window.** For a query time $t_k$, we use the events with $t_k - \Delta t < t_j \le t_k$. $\Delta t$ is 50 ms by default. They are put into a voxel grid, a stack of 16 images where each one collects the events of a part of the window. Keypoints are only searched where there are events.
- **Map.** WP1 gives the map images, their SuperPoint keypoints in a fixed order $i$, and the 3D point $\mathbf{X}_i$ of some of them.
- **Matching.** EI-Nexus gives pairs (event keypoint $\mathbf{u}_a$, map keypoint $i$).
- **Lifting.** Every match whose map keypoint has a 3D point gives a 2D–3D pair $(\mathbf{u}_a, \mathbf{X}_i)$.
- **Pose.** We look for the rotation $R$ and translation $\mathbf{t}$ of the event camera for which the 3D points fall closest to their keypoints: small $\lVert \mathbf{u}_a - \pi(R\,\mathbf{X}_i + \mathbf{t}) \rVert$, where $\pi$ projects a point into the event camera, **with its lens distortion**. PnP computes the pose from the pairs, and RANSAC ignores the wrong ones.
- **Evaluation.** The same as WP2, against the ground truth of `cam1` at $t_k$: position error, rotation error and recall, the share of queries within (5 cm, 2°), (10 cm, 5°) and (25 cm, 10°).

**The one hard constraint.** The 3D points of the map are connected to the keypoints of WP1 by their index in `feats-superpoint-n4096-r1024.h5`. So the matches of WP3 must always use these keypoints, in this order. EI-Nexus could find its own keypoints in the map images, but they would have no 3D point.

**What EI-Nexus was trained on, and why it matters here.** We use the weights trained on the MVSEC dataset: another event camera (346×260 pixels), without lens distortion, and longer windows. EDS has 640×480 pixels, distorted events and another event rate. The network accepts any image size, but this difference makes the matching harder, above all in the dark and in scenes with very bright and very dark areas (HDR).

---

## 2. Rules

Only for someone who wants to change the code:

- **EI-Nexus code.** It has a **GPL-3.0** licence: never copy its files into `src/vamr/`, and do not edit them in `third_party/EI-Nexus/`. Import it only through `load_einexus.py`.
- **Pixels.** We use **(x, y)**, with the centre of the top-left pixel in (0, 0). EI-Nexus uses **(y, x)**, with the same centre in (0.5, 0.5). The conversion is only in `conventions.py`. A forgotten swap breaks every match; a forgotten 0.5 shifts every pose.
- **Camera.** The events stay in the raw pixels of `cam1`. The pose uses the camera of `cam1` with its distortion.
- **Shared code.** Import `pose.py`, `evaluation.py`, `eds_io.py` and `maps.py` from `src/vamr/`, don't copy them.
- **Imports.** `import torch` before anything that imports `pycolmap`, otherwise Python can crash on macOS.

---

## 3. How WP3 works

Per query (`pipeline.py`, function `localize_query`):

1. **Event window.** The events of the window are read and turned into the voxel grid. The query times are the ones of the WP2 run, so both methods are compared at the same moments.
2. **Event features.** EI-Nexus gives up to 1024 keypoints with their descriptors.
3. **Map features** (once per map, then saved). The keypoints are the ones of WP1, but their descriptors are computed again with EI-Nexus. The ones saved by WP1 are computed in a slightly different way, and would give worse matches.
4. **Frame selection.** There is no image, so NetVLAD can't find the most similar map images. The events are matched with **every map image** instead. By default a match is kept when each of the two keypoints is the most similar one to the other (mutual nearest neighbour, MNN). Then PnP + RANSAC runs on each map image alone, and the 10 images with the most inliers (matches that agree with the pose) are kept. Counting only the matches (`matching.rank_by: matches`) is faster, but often chooses the wrong images when the map comes from another recording.
5. **Pose.** The matches of these 10 images are used together to compute the final pose, with the same functions as WP2.
6. **Diagnostics.** For each query the number of events, matches and inliers, the errors and the **match precision** are saved. The match precision is the share of 2D–3D pairs that are correct, i.e. within 5 or 12 pixels of where the true pose puts them.

---

## 4. Setup: EI-Nexus code and weights

The code is https://github.com/ZhonghuaYi/EI-Nexus_official, used at commit `292d8fd`. The installation of the project already sets it up. If only this part is missing or damaged, run (it needs `git`, and is safe to run again):

```
python scripts/setup_einexus.py
```

It puts the code in `third_party/EI-Nexus/` and downloads two files of weights into `third_party/EI-Nexus/ckpts/`, checking that they are not damaged:

- `MVSEC_EI_SP_MNN_Stage1.pth` (10.5 MB), for the default matcher, `matching.matcher: mnn`;
- `MVSEC_EI_SP_LG_ft_Stage2.pth` (58.0 MB), for `matching.matcher: lightglue`, a slower matcher based on a neural network. It has its own network for the event keypoints.

---

## 5. How to read a comparison

The errors of WP2 and WP3 are in the table of `WP3_run.ipynb` and in the graph of section 7 of `main_notebook.ipynb`. The other values are columns of the diagnostics. The numbers of the report come from [WP4](../wp4/README_wp4.md).

| If… | It means… |
|---|---|
| Poses consistently off by a small, constant amount | A missing or doubled 0.5 pixel shift (`conventions.py`). |
| Many matches, but match precision low (`precision_12px`) | EI-Nexus confuses different parts of the scene: the light, the sensor or the window length is too different from its training. The **number** of matches proves nothing: EI-Nexus returns many matches even on random input. |
| Match precision high, but few 2D–3D pairs (`pairs_2d3d`) | The matched map keypoints have no 3D point, or the 10 map images are poorly chosen. |
| Low match precision and poses metres off | The wrong map images were chosen, often because the query is far from every map image: check that `matching.rank_by` is `inliers` (the default). |
| Failures concentrate where the camera moves slowly | Too few events per window: use longer windows (`compare.wp3_windows_ms`). |
| WP3 fails where WP2 works (or vice versa) | That is the result of WP3: where direct matching beats or loses to reconstruction. |
