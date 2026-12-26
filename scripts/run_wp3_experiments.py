"""WP3 experiments: WP2 (E2VID + hloc) vs WP3 (EI-Nexus) on the same query times, in the same WP1 map.

    python scripts/run_wp3_experiments.py                    # every test of src/vamr/wp3/wp3_experiments.yaml
    python scripts/run_wp3_experiments.py --only T2_dark     # some tests
    python scripts/run_wp3_experiments.py --status           # what exists, without running anything
    python scripts/run_wp3_experiments.py --summary          # the table of all tests that are done
    python scripts/run_wp3_experiments.py --rank-by matches --only T2_dark   # a variant (own result folders)

Per test (see src/vamr/wp3/experiments.py): the WP2 run (made as a subset of another run if the test says so), WP2
localized in the test's map if it is not yet, WP3 for every window of the sweep (resumable: an interrupted run
continues where it stopped), then both scored with the same evaluation. Outputs:
    outputs/wp3/<map>/same_queries_as/<wp2 run>/[<variant>/]   WP3 poses, diagnostics, config_used.yaml
    outputs/wp4/compare/<map>/<wp2 run>/[<variant>/]           comparison.csv, errors_over_time.png, per-method files,
                                                               experiment.yaml
    outputs/wp4/compare/summary[_<list>][_<variant>].csv       all tests in one table (<list>: an --experiments file)
WP3 settings come from src/vamr/wp3/wp3_configs.yaml; a variant (--matcher / --top-k / --rank-by other than mnn / 10 / inliers) writes to
its own subfolders. Needs the WP1 maps (outputs/wp1/<map>/) and the WP2 runs (outputs/wp2/runs/) of the tests.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import torch  # noqa: F401  before pycolmap (macOS)
import pandas as pd

from vamr.maps import read_run_config
from vamr.wp3 import experiments as ex
from vamr.wp3.compare import COMPARE_DIR
from vamr.wp3.load_einexus import read_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default=ex.DEFAULT_EXPERIMENTS, help="test list (default: %(default)s)")
    parser.add_argument("--only", nargs="+", metavar="TEST", help="run only these tests (names from the test list)")
    parser.add_argument("--windows", nargs="+", type=int, metavar="MS", help="WP3 windows in ms (default: the list's)")
    parser.add_argument("--matcher", choices=("mnn", "lightglue"), help="override matching.matcher of wp3_configs.yaml")
    parser.add_argument("--top-k", type=int, help="override matching.top_k_frames of wp3_configs.yaml")
    parser.add_argument("--rank-by", choices=("matches", "inliers"), help="override matching.rank_by of wp3_configs.yaml")
    parser.add_argument("--device", help="cpu / cuda / mps (default: run.device of wp3_configs.yaml)")
    parser.add_argument("--status", action="store_true", help="show what exists for every test and stop")
    parser.add_argument("--summary", action="store_true", help="show the table of all compared tests and stop")
    args = parser.parse_args()

    exp = ex.read_experiments(args.experiments)
    cfg = read_config()
    if args.matcher:
        cfg["matching"]["matcher"] = args.matcher
    if args.top_k:
        cfg["matching"]["top_k_frames"] = args.top_k
    if args.rank_by:
        cfg["matching"]["rank_by"] = args.rank_by
    windows = args.windows or exp["windows_ms"]
    variant = ex.variant_name(cfg)
    pd.set_option("display.width", 250, "display.max_columns", 30)

    if args.status:
        print(f"variant: {variant or 'default (mnn, top 10)'} | windows {windows} ms\n")
        print(ex.status(cfg, exp, windows).to_string())
        return 0
    if args.summary:
        table = ex.summary(cfg, exp, windows)
        print(table.to_string(index=False) if len(table) else "no test compared yet")
        return 0

    tests = exp["tests"]
    if args.only:
        unknown = set(args.only) - {t["name"] for t in tests}
        if unknown:
            parser.error(f"unknown tests {sorted(unknown)}; the list has {[t['name'] for t in tests]}")
        tests = [t for t in tests if t["name"] in args.only]

    failed = []
    for test in tests:
        t0 = time.time()
        print(f"\n######## {test['name']}: {test['wp2_run']} in map {test['map']} "
              f"({variant or 'default'}, windows {windows} ms) {time.strftime('%H:%M')}", flush=True)
        try:
            ex.check_test(test)
            run = ex.prepare_run(test)
            ex.ensure_wp2(run, test["map"], read_run_config(run)["run"]["sequence"])
            test_cfg = ex.test_config(cfg, test, windows)
            info = ex.setup_test(test_cfg)
            ex.run_wp3(test_cfg, info, device=args.device)
            table = ex.compare_test(test_cfg, info, test)
            print(table.to_string())
            print(f"{test['name']} done in {time.time() - t0:.0f} s -> {info['compare_dir']}", flush=True)
        except Exception:  # one failed test does not stop the others
            traceback.print_exc()
            failed.append(test["name"])
            print(f"{test['name']} FAILED", flush=True)

    table = ex.summary(cfg, exp, windows)
    if len(table):
        own_list = Path(args.experiments).resolve() != ex.DEFAULT_EXPERIMENTS.resolve()
        path = COMPARE_DIR / f"summary{'_' + Path(args.experiments).stem if own_list else ''}{'_' + variant if variant else ''}.csv"
        table.to_csv(path, index=False)
        print(f"\nsummary of all compared tests -> {path}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":  # the guard is needed: hloc's feature extraction starts worker processes
    sys.exit(main())
