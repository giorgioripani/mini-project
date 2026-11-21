from hloc import extract_features

SUPERPOINT_CONF = "superpoint_aachen"
NETVLAD_CONF = "netvlad"

"""
superpoint_aachen must be put in the shared config file, as it has to be the same for the other parts, otherwise descriptors don't match
"""

def extract_features_local_global(src_dir: str, out_dir: str) -> list[str]:

    local_path = extract_features.main(
        extract_features.confs[SUPERPOINT_CONF],
        image_dir = src_dir,
        feature_path = out_dir / "local_features.h5",
        as_half = True,
        overwrite = False,
    )

    global_path = extract_features.main(
        extract_features.confs[NETVLAD_CONF],
        image_dir = src_dir,
        feature_path = out_dir / "global_features.h5",
        as_half = True,
        overwrite = False,
    )

    return local_path, global_path