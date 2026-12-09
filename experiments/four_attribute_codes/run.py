"""Four-attribute experiment: role-filler encodings whose vectors come from different code families, against Hersche
et al.'s multiplicative-additive encoding, on the six splits of their Supplementary Table II.

    python -m experiments.four_attribute_codes.run --out ep20 --arms random random_linear linear_best hadamard --seeds 0
    python -m experiments.four_attribute_codes.run --out ep20 --arms arc --seeds 0 1 2
    python -m experiments.four_attribute_codes.run --out type_position_only --arms tp-hadamard --pairs position-type

Results go to results/<out>/<pair>__<tag>__seed<seed>.json; finished runs are skipped. README.md lists the commands
that produced the stored results. One 20-epoch run takes about 2 minutes at d = 512 and much longer for hadamard
(d = 16384).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from common.hersche import PAIRS

from .pipeline import Config, result_name, run

RESULTS = Path(__file__).resolve().parent / "results"

ARMS = {
    # role-filler, all four attributes categorical (cross-entropy per slot), vectors from a code family
    "random": dict(encoding="role_filler", code="random"),
    "random_linear": dict(encoding="role_filler", code="random_linear"),
    "linear_best": dict(encoding="role_filler", code="linear_best"),
    "hadamard": dict(encoding="role_filler", code="hadamard"),
    # role-filler, random vectors, L2 unbinding loss instead of cross-entropy (lambda = 1/512 keeps the scale sane)
    "l2": dict(encoding="role_filler", code="random", slot_loss="l2", slot_lambda=1 / 512),
    # role-filler with Hersche's ordinal heads for size and color (the arc ablation)
    "arc": dict(encoding="role_filler", code="random", arc=True),
    "arc-protovector": dict(encoding="role_filler", code="random", arc=True, proto_loss="vector"),
    # Hersche et al.'s multiplicative-additive encoding
    "mult_additive": dict(encoding="mult_additive"),
    "mult_additive-protovector": dict(encoding="mult_additive", proto_loss="vector"),
    # type and position only, at a dimension where an exactly orthogonal code fits (k = 6, n = 512)
    "tp-random": dict(encoding="role_filler", code="random", slots="tp"),
    "tp-random_linear": dict(encoding="role_filler", code="random_linear", slots="tp"),
    "tp-hadamard": dict(encoding="role_filler", code="hadamard", slots="tp"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results subfolder, e.g. ep20")
    ap.add_argument("--arms", nargs="+", required=True, choices=list(ARMS))
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    out = RESULTS / a.out
    grid = [(p, arm, s) for p in a.pairs for arm in a.arms for s in a.seeds]
    for i, (pair, arm, seed) in enumerate(grid, 1):
        cfg = replace(Config(split_name=pair, seed=seed, codebook_seed=1234 + seed, epochs=a.epochs), **ARMS[arm])
        if (out / result_name(cfg)).exists():
            continue
        print(f"=== run {i}/{len(grid)} ===", flush=True)
        run(cfg, out, verbose=not a.quiet)


if __name__ == "__main__":
    main()
