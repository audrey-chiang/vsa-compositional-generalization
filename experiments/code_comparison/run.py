"""Code comparison on the type-position task: three sets of bound vectors that differ only in their structure.

    python -m experiments.code_comparison.run                    # all 54 runs (about 4 min each)
    python -m experiments.code_comparison.run --codes random --seeds 0 1

    hadamard   6 rows of the 512 x 512 Sylvester matrix: exactly orthogonal, with linear relations among the 9 bound vectors
    basis      the 9 characters (-1)^{bit i of t}: exactly orthogonal, no relations
    random     i.i.d. uniform +-1, drawn per seed: quasi-orthogonal (cosines about +-1/sqrt(512))

Setting (from the loss comparison's best setting, 5 epochs): unrotated pictures, type weight 4, position-type split,
n = 512, ResNet-18 from scratch, SGD lr 0.01, batch 16. Losses: cross-entropy and cosine unbinding. The same seed gives
the same initial network, split and batch order under every code. The Hadamard folder doubles as the baseline of the
confound test and the slot penalty.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common.typepos import Config, result_name, run_all

RESULTS = Path(__file__).resolve().parent / "results"
CODES = ("hadamard", "basis", "random")
LOSSES = ("hersche_ce", "unbinding_cos")
SETTING = dict(angles="zero", type_weight=4.0, epochs=5, lr=0.01)


def jobs(codes=CODES, losses=LOSSES, seeds=range(9)):
    out = []
    for seed in seeds:
        for code in codes:
            for loss in losses:
                cfg = Config(loss=loss, code=code, seed=seed, **SETTING)
                out.append((cfg, RESULTS / code / result_name(cfg)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", nargs="+", default=list(CODES), choices=CODES)
    ap.add_argument("--losses", nargs="+", default=list(LOSSES), choices=["hersche_ce", "unbinding", "unbinding_cos"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9)))
    ap.add_argument("--verbose", action="store_true", help="print every epoch")
    a = ap.parse_args()
    run_all(jobs(a.codes, a.losses, a.seeds), verbose=a.verbose)


if __name__ == "__main__":
    main()
