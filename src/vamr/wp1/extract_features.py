from pathlib import Path

from hloc import extract_features

SUPERPOINT_CONF = "superpoint_aachen"
NETVLAD_CONF = "netvlad"

"""
superpoint_aachen must be put in the shared config file, as it has to be the same for the other parts, otherwise descriptors don't match
"""

def extract_features_local_global(images_dir: str | Path, out_dir: str | Path, subfolder: str = "map") -> list[Path]:
    """
    images_dir: outputs/wp1/images (image names in the .h5 files are relative to it, e.g. map/frame_0000000040.png)
    out_dir: outputs/wp1
    subfolder: which images to process ("map" for the map frames)

    Output files, named by hloc from the configs (README_roles.md, Person 1):
        out_dir / feats-superpoint-n4096-r1024.h5   local features (SuperPoint)
        out_dir / global-feats-netvlad.h5           global features (NetVLAD)
    """
    images_dir, out_dir = Path(images_dir), Path(out_dir)

    # Names relative to images_dir, always with "/" (also on Windows)
    image_list = sorted(p.relative_to(images_dir).as_posix() for p in (images_dir / subfolder).glob("*.png"))
    if not image_list:
        raise FileNotFoundError(f"no images in {images_dir / subfolder}")

    local_conf = extract_features.confs[SUPERPOINT_CONF]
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
