# WP1: 3D map from images

Builds the 3D map of a scene from the images of one EDS sequence: a cloud of 3D points, plus the position and
orientation of the camera for every image used. [WP2](../wp2/README_wp2.md) and [WP3](../wp3/README_wp3.md) then localize
the event camera in this map. Normally the images are the RGB frames of the sequence, but they can also be images made
from events.

## Before the first run

You need the installation and the EDS sequence with its calibration in `data/EDS/`: see the
[main README](../../../README.md). All paths and commands here start from the `mini-project` folder. An NVIDIA GPU is
used if there is one; on the CPU everything works, but it is much slower.

## Launching a run

All settings live in `src/vamr/wp1/wp1_configs.yaml`, where each one is explained by a comment.

1. **Edit `wp1_configs.yaml`**: write the sequence in `map.sequence`. To keep more than one map of the same sequence, give
   the new one a name in `map.name`.
2. **Run it** with section 3 of `main_notebook.ipynb`. For a map made from events use section 3b, which also makes the
   images.

A map that already exists is never replaced by accident: section 3 only shows it. With `map.overwrite: true` the old map
folder is **deleted completely** and the map is built again. Set it back to `false` afterwards.

To see every step with its figures, use the notebook of this work package:

```
jupyter notebook src/vamr/wp1/WP1_notebook.ipynb
```

Its "Undistortion" cell starts a new map, so it stops if the map already exists and `map.overwrite` is `false`. To look at
an existing map, run the "Setup" cell and then only the cells you need.

## How the map is built

1. **Undistortion** (`undistortion.py`). The lens bends straight lines, so all the images are corrected with the
   calibration.
2. **Keyframe selection** (`select_frames.py`). Neighbouring frames are almost identical, so only some of them, the
   keyframes, are used for the map. A new keyframe is taken when the camera has moved enough, which means that the same
   points are seen from an angle of at least `baseline_threshold_deg`. If this takes too many frames, a keyframe is taken
   anyway, so the map has no holes. Among the possible frames a sharp one is chosen, to avoid motion blur.
3. **Held-out frames.** The frame in the middle between two keyframes is kept out of the map, and is used at the end to
   test it.
4. **Features** (`extract_features.py`). SuperPoint finds the keypoints of every keyframe: points that are easy to
   recognize, each with a descriptor (a vector that describes the area around it). NetVLAD describes the whole image with
   one vector, to find similar images quickly.
5. **Matching** (`match_features.py`). Every keyframe is paired with its neighbours in time and with the most similar
   images, and LightGlue finds the keypoints that the two images have in common.
6. **Reconstruction** (`build_sfm.py`). COLMAP computes the 3D points and the camera poses from the matches. This is
   called Structure from Motion (SfM).
7. **Alignment** (`alignment.py`). The map of COLMAP has no real scale or orientation. It is scaled, rotated and moved onto
   the ground truth (the camera poses measured by the dataset), so that it is in metres. The ground truth is the pose of
   the event camera, so for RGB frames it is first converted to the RGB camera with the calibration.
8. **Baseline** (`baseline.py`). The held-out frames are localized in the map: NetVLAD finds the most similar keyframes,
   LightGlue matches the keypoints, and PnP + RANSAC computes the pose from the pairs of 2D and 3D points, ignoring the
   wrong ones. This is the best result we can expect from the map, because the queries are normal images.

## Is the map good?

Every map is saved in its own folder, `outputs/wp1/<map name>/`. Look at these files, in this order:

1. **`figures/map_3d.html`**: the 3D map, to open in a browser (the notebook shows the same figure). You should recognize
   the scene, and the cameras should form one continuous path.
2. **`map_report.txt`**: how many keyframes COLMAP could place in the map. It should be almost all of them. The missing
   ones are listed: many of them close in time mean that a part of the path has no map.
3. **`alignment.txt`**: the distance between the cameras of the map and the ground truth. It should be small compared with
   the errors that you want to measure, and only a few cameras should be outliers.
4. **`baseline/summary_query_frames.txt`**: the errors of the held-out frames, with the plot in
   `baseline/errors_query_frames.png`. If they are similar to the errors in `alignment.txt`, the localization works and
   what is left comes from the map or from the alignment. If they are much larger, the problem is the localization.
