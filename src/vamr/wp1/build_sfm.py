import pycolmap
from hloc import reconstruction

from vamr.wp1.undistortion import read_map_intrinsics

from pathlib import Path
from hloc.utils.io import list_h5_names

# Parameters for COLMAP
CAMERA_MODE = pycolmap.CameraMode.SINGLE
MIN_MATCH_SCORE = None

MAPPER =  dict(
    random_seed = 1,
    init_min_tri_angle = 16,
    init_min_num_inliers = 100,
    filter_max_reproj_error = 4.0,
    abs_pose_min_num_inliers = 60,
    abs_pose_min_inlier_ratio = 0.4,
    max_reg_trials = 5,
)

MAPPER_OPTIONS = dict(
    random_seed = 1,
    ba_refine_focal_length = False,
    ba_refine_principal_point = False,
    ba_refine_extra_params = False,
    min_num_matches = 15,
    multiple_models = True,
    mapper = MAPPER
)



def build_sfm(sfm_dir: str | Path, img_dir: str | Path, pairs: str | Path, local_feats: str | Path, matches: str | Path, intr_txt: str | Path, mapper: dict | None = None, mapper_options: dict | None = None) -> pycolmap.Reconstruction:
    """
    sfm_dir     :   where to put the output
    img_dir     :   images path
    pairs       :   .txt file with the output of LightGlue's pairing
    local_feats :   .h5 file of features extracted by SuperPoint
    matches     :   .h5 file with the matches output of LightGlue
    intr_txt  :   .txt file with the intrinsics of the camera
    mapper          :   overrides of MAPPER (None = the values above)
    mapper_options  :   overrides of MAPPER_OPTIONS (None = the values above)
    """

    sfm_dir, img_dir, pairs, local_feats, matches, intr_txt = Path(sfm_dir), Path(img_dir), Path(pairs), Path(local_feats), Path(matches), Path(intr_txt)

    _, _, params = read_map_intrinsics(intr_txt)
    image_options = dict(camera_model="PINHOLE", camera_params=",".join(str(p) for p in params))

    image_list = sorted(n for n in list_h5_names(local_feats) if n.startswith("map/"))

    options = {**MAPPER_OPTIONS, **(mapper_options or {})}
    options["mapper"] = {**MAPPER, **(mapper or {})}

    model = reconstruction.main(

        sfm_dir,
        img_dir,
        pairs,
        local_feats,
        matches,

        camera_mode = CAMERA_MODE,
        skip_geometric_verification = False,
        min_match_score = MIN_MATCH_SCORE,
        image_list = image_list,
        image_options = image_options,
        mapper_options = options,
    )

    if model is None:
        raise RuntimeError("SfM failed: no model reconstructed")
    return model



def write_map_report(model: pycolmap.Reconstruction, local_feats, report_path) -> str:
    """map_report.txt: registered frames / total, 3D points, mean reprojection error (README_roles.md)."""
    map_names = sorted(n for n in list_h5_names(local_feats) if n.startswith("map/"))
    registered = {model.images[i].name for i in model.reg_image_ids()}
    unregistered = [n for n in map_names if n not in registered]

    lines = [
        f"registered frames: {len(registered)} / {len(map_names)} ({100 * len(registered) / len(map_names):.1f} %)",
        f"3D points: {model.num_points3D()}",
        f"mean reprojection error [px]: {model.compute_mean_reprojection_error():.3f}",
        f"unregistered frames: {len(unregistered)}",
        *[f"  {n}" for n in unregistered],
    ]
    text = "\n".join(lines) + "\n"
    Path(report_path).write_text(text)
    return text