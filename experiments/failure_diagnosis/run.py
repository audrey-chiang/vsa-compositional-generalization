"""Retrain networks of the code comparison (same settings, same seeds, so the same networks) and save, for each of the
1200 distinct pictures, the last-epoch output q and the features entering the last layer, for analyze.py.

    python -m experiments.failure_diagnosis.run                       # 16 networks, about 4 min each
    python -m experiments.failure_diagnosis.run --codes hadamard --losses unbinding_cos --seeds 0

Each retrained network is checked against the stored code-comparison run with the same seed: its held-out pair
accuracy must be identical (it is, on the machine that produced the results; other hardware may differ slightly).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.typepos import Config, result_name, run_one, save_outputs
from experiments.code_comparison.run import RESULTS as CODE_RESULTS
from experiments.code_comparison.run import SETTING

OUTPUTS = Path(__file__).resolve().parent / "results" / "network_outputs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", nargs="+", default=["hadamard", "random"], choices=["hadamard", "basis", "random"])
    ap.add_argument("--losses", nargs="+", default=["hersche_ce", "unbinding_cos"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    a = ap.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for code in a.codes:
            for loss in a.losses:
                path = OUTPUTS / f"{code}__{loss}__seed{seed}.npz"
                if path.exists():
                    continue
                cfg = Config(loss=loss, code=code, seed=seed, **SETTING)
                r = run_one(cfg, verbose=False, on_end=lambda *x: save_outputs(path, *x))
                got = 100 * r["final"]["test"]["pair_acc"]
                stored = CODE_RESULTS / code / result_name(cfg)
                want = 100 * json.loads(stored.read_text())["final"]["test"]["pair_acc"] if stored.exists() else float("nan")
                print(f"{path.stem}: {r['seconds'] / 60:.1f} min, held-out pair {got:.1f} (stored run {want:.1f}), seen train "
                      f"{100 * r['final']['train']['pair_acc']:.1f}" + ("" if abs(got - want) < 1e-6 else "  DIFFERS FROM STORED RUN"), flush=True)


if __name__ == "__main__":
    main()
