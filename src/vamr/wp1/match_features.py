
from hloc import pairs_from_exhaustive, pairs_from_retrieval, match_features
from hloc.utils.io import list_h5_names

from pathlib import Path

def make_sfm_pairs(method: str, global_feats: str | Path, out_dir, num_matched: int = 20) -> Path:
    """
    "exhaustive": LightGlue on every combination
    "retrieval": only the [num_mached] best matches with NetVLAD
    """
    global_feats, out_dir = Path(global_feats), Path(out_dir)
    image_list = sorted(n for n in list_h5_names(global_feats) if n.startswith("map/"))

    if method == "exhaustive":
        pairs_path = out_dir / "pairs-sfm-exhaustive.txt"
        pairs_from_exhaustive.main(pairs_path, image_list = image_list)

    elif method == "retrieval":
        pairs_path = out_dir / f"pairs-sfm-retrieval{num_matched}.txt"
        pairs_from_retrieval.main(
            Path(global_feats),
            output = pairs_path,
            num_matched = num_matched,
            query_list = image_list,
            db_list = image_list,
        )

    else:
        raise TypeError(f"unknown method {method!r}: use 'exhaustive' or 'retrieval'")

    return pairs_path




MATCHER_CONF = "superpoint+lightglue"


def match_pairs(pairs_path: str | Path, local_feats: str | Path, out_dir: str | Path) -> Path:

    pairs_path, local_feats, out_dir = Path(pairs_path), Path(local_feats), Path(out_dir)
    
    conf = match_features.confs[MATCHER_CONF]
    matches_path = out_dir / f"{conf['output']}_{pairs_path.stem}.h5"

    match_features.main(conf, pairs_path, features=local_feats, matches=matches_path, overwrite=False)
    return matches_path
