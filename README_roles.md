# Team roles: event camera relocalization

VAMR mini-project · group of 4 · deadline 4 January 2027

This file says **what each person is responsible for**: inputs, outputs, and how your part fits into the whole. It doesn't say how to implement it. For implementation hints and example calls, see `README.md` (the detailed version). You can hand this file to an LLM assistant as the task description for your role.

---

## 1. The project in one page

**The problem.** A normal camera and an event camera film the same scene (EDS dataset, `01_peanuts_light` to start). The normal camera gives ordinary images; the event camera gives a stream of brightness changes (events). We want to find the **pose of the event camera** (position and orientation) inside a **3D map built only from the ordinary images**. This matters because maps are usually built with ordinary cameras, while event cameras keep working in fast motion and difficult lighting.

**The approach** (WP1 + WP2, our goal for the next meeting):

1. **Build the map (WP1).** From a subset of the ordinary frames, Structure-from-Motion (COLMAP, run through hloc) estimates a 3D point cloud and the pose of every map frame. Each 3D point is triangulated from SuperPoint keypoints, so it carries a SuperPoint descriptor. Each map frame also gets a NetVLAD descriptor: one vector for the whole image.
2. **Align the map to ground truth.** SfM gives a map with arbitrary scale and orientation. We transform it into the ground-truth frame, in metres, so errors can be reported in cm and degrees.
3. **Turn events into images (WP2).** E2VID reconstructs grayscale images from windows of events. Each one is a **query**: an image whose pose we want to find. Queries get the same two kinds of descriptors as the map frames.
4. **Retrieval.** For each query, compare its NetVLAD descriptor with all map frames' and keep the ~10 most similar map frames.
5. **Matching.** Match the query's SuperPoint keypoints to those of the retrieved map frames (LightGlue). Every matched map keypoint that has a 3D point gives a **2D–3D pair**: a query pixel paired with a map 3D point.
6. **Pose.** PnP-RANSAC computes the query camera pose from the 2D–3D pairs and rejects wrong matches.
7. **Evaluate (WP4).** Compare estimated poses with ground truth: position error, rotation error, recall. Compare with a baseline: localizing held-out *real* frames the same way.

Later, WP3 replaces steps 3–5 with EI-Nexus, which matches raw events to map frames directly. Steps 6–7 stay the same, which is why Person 4 builds them as our own code.

```mermaid
flowchart TB
    F[EDS frames] --> P1[Person 1: build map + map descriptors]
    G[EDS ground truth + calib] --> P2[Person 2: data loading + align map to GT]
    P1 -->|SfM map| P2
    E[EDS events] --> P3[Person 3: E2VID query images + descriptors]
    P1 -->|map descriptors| I[Integration: retrieval + matching]
    P2 -->|aligned map| I
    P3 -->|query descriptors| I
    I -->|2D-3D pairs| P4[Person 4: PnP + evaluation]
    P2 -->|GT poses| P4
```

**Why the formats matter.** We split the work so nobody waits for anybody. Our pieces connect at the end through **files in hloc's formats**, because hloc does retrieval and matching. If every output below follows its format, integration is a few function calls. If not, it becomes a week of conversions.

---

## 2. Rules everyone follows

| Topic | Rule |
|---|---|
| Image names | Paths relative to an `images/` folder: `map/frame_0000000040.png`, `query_frames/frame_0000000045.png`, `query_e2vid/000123.png` |
| Time | Seconds, everywhere in our files |
| Camera | All images (map and queries) use **one** undistorted PINHOLE camera, 640×480, written in `map_camera.txt` as `PINHOLE 640 480 fx fy cx cy`. **Exception (agreed 26 Nov):** unrectified E2VID queries (WP2 default) are raw event-camera images: their `queries_with_intrinsics.txt` holds cam1's `OPENCV 640 480 fx fy cx cy k1 k2 p1 p2`, and they are evaluated against the cam1 ground truth (see `src/vamr/wp2/README_wp2.md`) |
| Pose | World→camera: $x_{cam} = R\,X_{world} + t$. Camera centre $c = -R^\top t$ |
| Quaternions | Text files use `qw qx qy qz`. pycolmap and the EDS GT file use `x y z w`: convert carefully |
| World frame | Ground-truth frame, metres (after alignment) |
| Pixels | hloc h5 keypoints: top-left pixel centre = (0, 0). COLMAP models and PnP: (0.5, 0.5) |
| hloc configs | Map and queries use the same: `superpoint_aachen` (local), `netvlad` (global), `superpoint+lightglue` (matcher) |
| Storage | Code in git. `data/` and `outputs/` never in git; outputs shared via polybox in `outputs/wp1/`, `outputs/wp2/`, `outputs/wp4/` |

---

## 3. Shared file formats

**Local features: `feats-superpoint-n4096-r1024.h5`.** One group per image name, containing:

| Dataset | Shape | Type | Meaning |
|---|---|---|---|
| `keypoints` | (N, 2) | float16 | x, y in pixels (top-left pixel centre = (0, 0)) |
| `descriptors` | (256, N) | float16 | one SuperPoint descriptor per keypoint |
| `scores` | (N,) | float16 | detection confidence |
| `image_size` | (2,) | int | (width, height) |

**Global features: `global-feats-netvlad.h5`.** One group per image name, containing `global_descriptor`, shape (4096,), float16.

**SfM map: COLMAP folder** (`cameras.bin`, `images.bin`, `points3D.bin`), read with `pycolmap.Reconstruction(path)`. In map image `img`, `img.points2D[i]` is keypoint `i` of that image in the h5 file (+0.5 px). If `img.points2D[i].has_point3D()`, then `model.points3D[img.points2D[i].point3D_id].xyz` is its 3D point.

**Pairs: `pairs-*.txt`.** One pair per line: `query_name map_name`.

**Matches: `matches-*.h5`.** One group per pair, named `<query>/<map image>`, with `/` inside the names replaced by `-`. Contains `matches0` (N_query,) int16: for each query keypoint, the matched map keypoint index, or -1. Also `matching_scores0` (N_query,) float16.

**Queries list: `queries_with_intrinsics.txt`.** One line per query: `name PINHOLE 640 480 fx fy cx cy` (unrectified E2VID queries: `name OPENCV 640 480 fx fy cx cy k1 k2 p1 p2` of cam1).

**Results: `results*.txt`.** One line per query: `basename qw qx qy qz tx ty tz` (world→camera; basename only, e.g. `000123.png`, because that's how hloc writes it).

---

## 4. Roles

### Person 1 — Map builder

**Your role.** You build the map that every other part localizes against. Its quality caps the accuracy of the whole project: a query can't be localized better than the map it's matched to. You also produce the map frames' descriptors, which is what queries are compared with.

**Inputs**
- EDS ordinary frames `data/EDS/<seq>/images/frame_%010d.png`, timestamps `images_timestamps.txt` (µs).
- Frame camera intrinsics and distortion (`cam0` in `data/EDS/calib.yaml`).

**Outputs** (in `outputs/wp1/<map name>/`, one folder per map)

| Output | Format |
|---|---|
| `images/map/*.png` | undistorted map frames (e.g. every 10th frame) |
| `images/query_frames/*.png` | undistorted held-out frames between map frames, for Person 2's baseline test |
| `map_camera.txt` | `PINHOLE 640 480 fx fy cx cy` of the undistorted images; everyone uses this camera |
| `map_frames.csv` | `name,t` (seconds) for every map and held-out frame |
| `feats-superpoint-n4096-r1024.h5` | local features of all map frames (section 3) |
| `global-feats-netvlad.h5` | global features of all map frames (section 3) |
| `sfm/` | COLMAP map built from those features, intrinsics fixed to `map_camera.txt` |
| `map_report.txt` | registered frames / total, number of 3D points, mean reprojection error |

**Done when:** most map frames are registered (aim for > 90%), reprojection error is about 1 px or less, and every file above exists with the stated format.

---

### Person 2 — Data, ground truth and alignment

**Your role.** You make sure everyone reads the dataset correctly, and you put the map in metres in the ground-truth frame. Wrong time units, a swapped quaternion order or the wrong camera frame would make every result in the report wrong without any error message. You also run the baseline (real frames localized in the map), which tells us how good "good" is.

**Inputs**
- EDS files: `events.h5` (LZF-compressed, plain `h5py` reads it; `t` in µs), `images_timestamps.txt` (µs), `stamped_groundtruth.txt` (`t px py pz qx qy qz qw`, seconds, pose of the **event camera** `cam1` in the world; `PoseInterpolator` gives `cam1` by default, for `cam0` pass `T_cam_cam1 = inv(T_cam1_cam0)`), `calib.yaml` (Kalibr; `cam0` = frame camera, `cam1` = event camera).
- From Person 1: `sfm/`, `map_frames.csv`, `images/query_frames/`, the feature files.

**Outputs**

| Output | Format |
|---|---|
| `src/vamr/eds_io.py` (**deliver first**, others need it) | `load_events(seq) -> {"x","y": float32, "t": float64 s, "p": ±1}`; `events_between(ev, t0, t1)`; `load_frame_times(seq) -> (F,) s`; `load_groundtruth(seq)`; `PoseInterpolator(...)(t) -> (R_world_cam (3,3), c (3,))`; `load_calib(path)` |
| `src/vamr/wp1/alignment.py` | `align_model_to_gt(model, frame_time, gt) -> similarity transform`; uses camera centres **and** orientations |
| `outputs/wp1/<map>/sfm_aligned/` | COLMAP map in metres, GT frame |
| `outputs/wp1/<map>/alignment.txt` | scale, position residual (median/max, cm), rotation residual (median, deg) |
| `outputs/wp1/<map>/baseline/results_query_frames.txt` + summary | baseline: held-out real frames localized with hloc, in the results format (`src/vamr/wp1/baseline.py`; summary in `summary_query_frames.txt`) |
| Note in README | which camera the GT poses belong to, time units of each file |

**Done when:** loaders agree with the raw files (units checked), alignment residuals are a few cm and well under 1°, and the baseline results exist.

---

### Person 3 — Event queries (E2VID)

**Your role.** You turn the event stream into query images that hloc can handle, and give them the same descriptors as the map frames. Your choices (window size, rectification) decide how well event data can be matched to a map made from real frames. That comparison is the core result of WP2.

**Inputs**
- Events from `events.h5` via `eds_io.load_events` / `events_between` (Person 2): `x, y` in raw event-camera pixels, `t` in seconds, `p` in ±1.
- Event camera calibration `cam1` in `calib.yaml` (intrinsics, distortion, transform to `cam0`).
- `map_camera.txt` (Person 1): the camera your output images must be in.
- E2VID (`third_party/rpg_e2vid`, weights `E2VID_lightweight.pth.tar`).

**Outputs** (in `outputs/wp2/`)

| Output | Format |
|---|---|
| `images/query_e2vid/%06d.png` | grayscale 640×480 E2VID images, **rectified into the map camera** (event camera's distortion removed, rotated into the frame camera, projected with `map_camera.txt`) |
| `queries_with_intrinsics.txt` | one line per query, intrinsics from `map_camera.txt` (section 3) |
| `query_times.csv` | `name,t_start,t_end,n_events` (seconds); the query's pose time is `t_end` |
| `feats-superpoint-n4096-r1024.h5` | local features of all queries, **same config as the map** |
| `global-feats-netvlad.h5` | global features of all queries, **same config as the map** |
| `e2vid_settings.txt` | events per window, voxel bins, warm-up frames skipped, weights file |

**Done when:** the images look like the scene (not noise), and an E2VID image matched against the real frame closest in time gives many correct-looking LightGlue matches. Ideally you compare 2–3 window sizes this way.

---

### Person 4 — Matches to poses, and evaluation

**Your role.** You own the last steps: turning 2D–2D matches into 2D–3D pairs, computing the pose with PnP-RANSAC, and measuring how good the poses are. hloc can do the first two internally for WP2, but WP3 (EI-Nexus) gives matches outside hloc, so we need our own version. Your evaluation code produces the numbers and plots of the final report.

**Inputs**
- Map: `outputs/wp1/<map>/sfm_aligned/` (Person 2), as described in section 3.
- Query keypoints: `feats-superpoint-n4096-r1024.h5`. Matches: `matches-*.h5` and `pairs-*.txt` (section 3). Until integration, make your own test data, e.g. from hloc's demo dataset.
- Camera: `map_camera.txt`.
- Ground truth: `PoseInterpolator` (Person 2) and `query_times.csv` (Person 3).

**Outputs**

| Output | Format |
|---|---|
| `src/vamr/pose.py`: `lift_matches_to_3d` | query keypoints + matches to one or more map images → `uv (K,2)` in COLMAP pixel convention, `xyz (K,3)` in metres, duplicates removed |
| `src/vamr/pose.py`: `estimate_pose` | `uv, xyz, camera` → `{"R": (3,3), "t": (3,), "num_inliers": int, "inlier_mask": (K,)}` or `None`; uses pycolmap's PnP-RANSAC |
| `src/vamr/pose.py`: `write_results` | poses → results file (section 3) |
| `src/vamr/evaluation.py` | `read_results`; `pose_errors` → per query: time, position error [m], rotation error [deg], success; `summarize` → medians and recall at (5 cm, 2°), (10 cm, 5°), (25 cm, 10°); error-over-time plot |
| Failure handling | a query counts as failed if PnP returned nothing (in hloc: `PnP_ret is None` in the `_logs.pkl` file) or inliers are below a threshold; failures count against recall |

Errors: position $\lVert c_{est} - c_{gt} \rVert$, rotation $\arccos\!\big((\mathrm{tr}(R_{est} R_{gt}^\top) - 1)/2\big)$.

**Done when:** on synthetic data with known pose (noise + 30% outliers) your pose is correct to millimetres, and your pipeline gives the same poses as hloc's `localize_sfm` on the same matches.

---

## 5. How it all fits together (integration meeting)

Everything is joined by four steps, each reading the files above:

1. **Retrieval.** hloc's `pairs_from_retrieval` compares the NetVLAD descriptors of the queries (Person 3) with those of the map frames (Person 1). It writes `outputs/wp2/pairs-loc.txt`: each query with its 10 most similar map frames.
2. **Matching.** hloc's `match_features` (`superpoint+lightglue`) matches each query's SuperPoint keypoints (Person 3) to each retrieved map frame's (Person 1). It writes `outputs/wp2/matches-loc.h5`.
3. **Pose**, two ways on the same inputs:
   - **A, hloc:** `localize_sfm` with the aligned map (Person 2), `queries_with_intrinsics.txt`, pairs, query features and matches → `outputs/wp2/results.txt` + logs.
   - **B, ours:** `lift_matches_to_3d` + `estimate_pose` (Person 4) → `outputs/wp2/results_ours.txt`.

   A and B should agree. Afterwards B becomes the base for WP3.
4. **Evaluation.** Person 4's `pose_errors` + `summarize` on both results files, with `query_times.csv` (Person 3) and the GT (Person 2). Compare with Person 2's real-frame baseline.

What the comparison tells us:

| If… | It means… |
|---|---|
| Real frames localize well, E2VID queries don't | The gap comes from the event side (E2VID quality, window size, rectification). This is the WP2 finding. |
| Real frames also localize badly | Problem in the map, the alignment or the conventions. Fix before looking at events. |
| A and B disagree | Bug in Person 4's lifting step (usually the +0.5 px shift or the keypoint-index mapping). |
| Many queries fail retrieval but match well to the true nearby frame | NetVLAD doesn't recognize E2VID images well. Motivates the retrieval discussion for WP3. |

After WP2 works, WP3 swaps steps 1–2 for EI-Nexus matching between event windows and map frames (with exhaustive search over map frames at first). Steps 3B and 4 are reused unchanged.
