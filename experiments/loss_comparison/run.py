"""Loss comparison on the type-position task: cross-entropy, L2 unbinding and cosine unbinding, Hadamard vectors.

Each setting below is one folder of results/, and the command reproduces it exactly (finished runs are skipped):

    python -m experiments.loss_comparison.run unrotated_tw4_ep10
    python -m experiments.loss_comparison.run rotated_tw1_ep15 --seeds 0      # one seed only

Everything not listed in a setting is common.typepos.Config's default: position-type split, Hadamard vectors,
n = 512, ResNet-18 from scratch, SGD lr 0.01, batch 16. Settings are listed in the order they were run; each changed
one thing from an earlier one (see README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common.typepos import Config, result_name, run_all

RESULTS = Path(__file__).resolve().parent / "results"
CE_L2 = ("hersche_ce", "unbinding")

SETTINGS = {
    # learning rate: 10 epochs, seed 0, three rates
    "lr_probe": dict(config=dict(angles="all", type_weight=1.0, epochs=10), lrs=(0.001, 0.01, 0.1),
                     seeds={l: (0,) for l in CE_L2}),
    "rotated_tw1_ep15": dict(config=dict(angles="all", type_weight=1.0, epochs=15), seeds={l: range(5) for l in CE_L2}),
    "rotated_tw1_ep5_pretrained": dict(config=dict(angles="all", type_weight=1.0, epochs=5, pretrained=True),
                                       seeds={l: range(3) for l in CE_L2}),
    "unrotated_tw1_ep7": dict(config=dict(angles="zero", type_weight=1.0, epochs=7), seeds={l: range(5) for l in CE_L2}),
    "rotated_tw4_ep5": dict(config=dict(angles="all", type_weight=4.0, epochs=5), seeds={l: range(5) for l in CE_L2}),
    "rotated_tw8_ep5": dict(config=dict(angles="all", type_weight=8.0, epochs=5), seeds={l: range(5) for l in CE_L2}),
    "unrotated_tw4_ep5": dict(config=dict(angles="zero", type_weight=4.0, epochs=5), seeds={l: range(5) for l in CE_L2}),
    "unrotated_tw4_ep10": dict(config=dict(angles="zero", type_weight=4.0, epochs=10),
                               seeds={"hersche_ce": range(9), "unbinding": range(7), "unbinding_cos": range(9)}),
}


def jobs(name: str, seeds=None, losses=None):
    s = SETTINGS[name]
    out = []
    for lr in s.get("lrs", (0.01,)):
        for loss, loss_seeds in s["seeds"].items():
            if losses and loss not in losses:
                continue
            for seed in (seeds if seeds is not None else loss_seeds):
                cfg = Config(loss=loss, seed=seed, lr=lr, **s["config"])
                out.append((cfg, RESULTS / name / result_name(cfg)))
    return sorted(out, key=lambda j: (j[0].seed, j[0].lr, j[0].loss))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="+", choices=list(SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the seeds of the stored results")
    ap.add_argument("--losses", nargs="+", default=None, choices=["hersche_ce", "unbinding", "unbinding_cos"])
    ap.add_argument("--verbose", action="store_true", help="print every epoch")
    a = ap.parse_args()
    run_all([j for name in a.settings for j in jobs(name, a.seeds, a.losses)], verbose=a.verbose)


if __name__ == "__main__":
    main()
