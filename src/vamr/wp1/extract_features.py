from pathlib import Path

from hloc import extract_features

SUPERPOINT_CONF = "superpoint_aachen"
NETVLAD_CONF = "netvlad"


def extract_features_local_global(images_dir: str | Path, out_dir: str | Path, local_conf_name: str = SUPERPOINT_CONF) -> list[Path]:
    """local_conf_name: {"sift", "superpoint_aachen"}"""

    images_dir, out_dir = Path(images_dir), Path(out_dir)

    # Names relative to images_dir, always with "/" (also on Windows)
    image_list = sorted(f"map/{p.name}" for p in (images_dir / "map").glob("*.png"))

    if not image_list:
        raise FileNotFoundError(f"no images in {images_dir}")

    local_conf = extract_features.confs[local_conf_name]
    global_conf = extract_features.confs[NETVLAD_CONF]

    local_path = extract_features.main(
        local_conf,
        image_dir = images_dir,
        image_list = image_list,
        feature_path = out_dir / f"{local_conf['output']}.h5",
        as_half = True,
        overwrite = False,
    )

    global_path = extract_features.main(
        global_conf,
        image_dir = images_dir,
        image_list = image_list,
        feature_path = out_dir / f"{global_conf['output']}.h5",
        as_half = True,
        overwrite = False,
    )

    return local_path, global_path
