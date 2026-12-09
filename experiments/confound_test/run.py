"""Train on the held-out sets of splits.py; everything else is the code comparison's Hadamard setting (n = 512,
unrotated, type weight 4, 5 epochs, lr 0.01). The original split's runs are code_comparison/results/hadamard.

    python -m experiments.confound_test.run                 # 8 splits x 2 losses x 3 seeds = 48 runs, about 3.5 min each
    python -m experiments.confound_test.run --seeds 0 --losses unbinding_cos

Result files keep the last-epoch summary only (no per-epoch history).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common.typepos import Config, run_one, write_result
from experiments.code_comparison.run import SETTING

from .splits import SPLIT_SETS

RESULTS = Path(__file__).resolve().parent / "results"
KEEP = ("config", "seconds", "sizes", "final", "final_test_per_combination")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--losses", nargs="+", default=["hersche_ce", "unbinding_cos"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=list(SPLIT_SETS), choices=list(SPLIT_SETS))
    a = ap.parse_args()
    for seed in a.seeds:
        for split in a.splits:
            for loss in a.losses:
                path = RESULTS / f"{split}__{loss}__seed{seed}.json"
                if path.exists():
                    continue
                cfg = Config(loss=loss, code="hadamard", split=split, held_out=SPLIT_SETS[split], seed=seed, **SETTING)
                r = run_one(cfg, verbose=False)
                write_result(path, {k: r[k] for k in KEEP})
                print(f"{path.stem}: {r['seconds'] / 60:.1f} min, held-out pair {100 * r['final']['test']['pair_acc']:.1f}, "
                      f"seen train {100 * r['final']['train']['pair_acc']:.1f}", flush=True)


if __name__ == "__main__":
    main()
