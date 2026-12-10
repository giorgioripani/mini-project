
from hloc import pairs_from_exhaustive, pairs_from_retrieval, match_features
from hloc.utils.io import list_h5_names

from pathlib import Path

def make_sfm_pairs(method: str, global_feats: str | Path, out_dir, top_k: int = 20, window: int = 5) -> Path:
    """
    "exhaustive"            :   LightGlue on every combination
    "retrieval"             :   Only the [top_k] best matches with NetVLAD
    "sequential+retrieval"  :   NetVLAD [top_k] + neighbours +- [window_rad]
    """
    global_feats, out_dir = Path(global_feats), Path(out_dir)
    image_list = sorted(n for n in list_h5_names(global_feats) if n.startswith("map/"))

    if method == "exhaustive":
        pairs_path = out_dir / "pairs-sfm-exhaustive.txt"
        pairs_from_exhaustive.main(pairs_path, image_list = image_list)

    elif method == "retrieval":
        pairs_path = out_dir / f"pairs-sfm-retrieval{top_k}.txt"
        pairs_from_retrieval.main(
            Path(global_feats),
            output = pairs_path,
            num_matched = top_k,
            query_list = image_list,
            db_list = image_list,
        )

    elif method == "sequential+retrieval":
        pairs_path = out_dir / f"pairs-sfm-seq{window}-retrieval{top_k}.txt"
        pairs_from_retrieval.main(
            Path(global_feats),
            output = pairs_path,
            num_matched = top_k,
            query_list = image_list,
            db_list = image_list,
        )
        pairs = {tuple(sorted(line.split())) for line in open(pairs_path)} # Read the file just create by pairs_from_retrieval.main(), because it'll be overwritten later
        for i, img_a in enumerate(image_list):
            for img_b in image_list[i + 1 : i + 1 + window]:
                pairs.add((img_a, img_b))
        pairs_path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))

    else:
        raise TypeError(f"unknown method {method!r}: use 'exhaustive' or 'retrieval'")

    return pairs_path




MATCHER_CONF = "superpoint+lightglue"


def match_pairs(pairs_path: str | Path, local_feats: str | Path, out_dir: str | Path, matcher_conf_name: str = MATCHER_CONF) -> Path:
    """matcher_conf_name: {"NN-ratio", ""superpoint+lightglue}"""

    pairs_path, local_feats, out_dir = Path(pairs_path), Path(local_feats), Path(out_dir)
    
    conf = match_features.confs[matcher_conf_name]
    matches_path = out_dir / f"{conf['output']}_{pairs_path.stem}.h5"

    match_features.main(conf, pairs_path, features=local_feats, matches=matches_path, overwrite=False)
    return matches_path
