"""Check that this code reproduces the stored results: retrain the first epochs of one stored run per experiment and
compare every per-epoch number with the stored history.

    python check_reproduction.py             # about 5 minutes
    python check_reproduction.py --full      # also two complete 5-epoch runs with saved outputs, about 8 more minutes

On the machine that produced the results (Apple M2 Pro, MPS, torch 2.14) every check matches exactly: there is no
learning-rate schedule, so the first k epochs of a run do not depend on its total length, and each run fixes its own
seeds. On other hardware (CUDA, CPU) floating-point order differs and the numbers drift slightly; the script then
reports the largest difference instead of an exact match.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"


def compare(stored, new, path="") -> list[tuple[str, float]]:
    """Differences between two nested records: (path, absolute difference or inf for structural differences)."""
    if isinstance(stored, dict):
        if not isinstance(new, dict) or set(stored) != set(new):
            return [(path, math.inf)]
        return [d for k in stored for d in compare(stored[k], new[k], f"{path}.{k}")]
    if isinstance(stored, list):
        if not isinstance(new, list) or len(stored) != len(new):
            return [(path, math.inf)]
        return [d for i, (a, b) in enumerate(zip(stored, new)) for d in compare(a, b, f"{path}[{i}]")]
    if isinstance(stored, (int, float)) and isinstance(new, (int, float)) and not isinstance(stored, bool):
        return [] if stored == new else [(path, abs(stored - new))]
    return [] if stored == new else [(path, math.inf)]


def report(name: str, diffs, t0: float) -> bool:
    took = f"{time.time() - t0:.0f} s"
    if not diffs:
        print(f"  EXACT     {name} ({took})", flush=True)
        return True
    worst = max(diffs, key=lambda d: d[1])
    print(f"  DIFFERENT {name} ({took}): {len(diffs)} values differ, largest {worst[1]:.3g} at {worst[0]}", flush=True)
    return False


def check_typepos(name, folder, cfg_kw, epochs=1):
    from common.typepos import Config, run_one
    t0 = time.time()
    stored = json.loads((EXP / folder).read_text())["history"][:epochs]
    r = run_one(Config(**{**cfg_kw, "epochs": epochs}), verbose=False)
    # the oldest runs were saved before the per-epoch held-out predictions (test_per_combination) were logged:
    # compare the fields the stored run has
    new = [{k: h[k] for k in s if k in h} for s, h in zip(stored, r["history"])]
    return report(name, compare(stored, new), t0)


def check_four_attribute(name, file, arm, seed, epochs=1):
    from experiments.four_attribute_codes.pipeline import Config, run
    from experiments.four_attribute_codes.run import ARMS
    t0 = time.time()
    stored = json.loads((EXP / "four_attribute_codes" / "results" / file).read_text())
    cfg = replace(Config(split_name=stored["config"]["split_name"], seed=seed, codebook_seed=1234 + seed, epochs=epochs), **ARMS[arm])
    with tempfile.TemporaryDirectory() as tmp:
        r = run(cfg, Path(tmp), verbose=False)
    return report(name, compare(stored["history"][:epochs], r["history"]), t0)


def check_hersche(name, file, epochs=1):
    from experiments.hersche_reproduction.run import Cfg, run_one
    t0 = time.time()
    stored = json.loads((EXP / "hersche_reproduction" / "results" / file).read_text())
    c = stored["config"]
    r = run_one(Cfg(**{**c, "epochs": epochs}), verbose=False)
    return report(name, compare(stored["history"][:epochs], r["history"]), t0)


def check_poc(name, file, loss, epochs=2):
    from experiments.poc_reproduction.run import Cfg, run_one
    t0 = time.time()
    stored = json.loads((EXP / "poc_reproduction" / "results" / file).read_text())
    c = stored["config"]
    cfg = Cfg(loss=loss, codebook_kind=c["codebook_kind"], lambda_type=c["lambda_type"], lambda_recon=c.get("lambda_recon", 0.0),
              lambda_mag=c.get("lambda_mag", 0.0), seed=c["seed"], lr=c["lr"], epochs=epochs)
    r = run_one(cfg, verbose=False)
    return report(name, compare(stored["history"][:epochs], r["history"]), t0)


def check_saved_outputs(name, stored_npz, stored_json, cfg_kw, make_slots=None):
    """A complete run with saved outputs: the final accuracies and the saved arrays must match."""
    from common.typepos import Config, run_one, save_outputs
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.npz"
        r = run_one(Config(**cfg_kw), verbose=False, on_end=lambda *x: save_outputs(out, *x), make_slots=make_slots)
        a, b = np.load(stored_npz), np.load(out)
        diffs = [(k, float(np.abs(a[k].astype(float) - b[k].astype(float)).max()) if a[k].shape == b[k].shape else math.inf)
                 for k in a.files if not np.array_equal(a[k], b[k])]
    diffs += compare(json.loads(Path(stored_json).read_text())["final"], r["final"], "final")
    return report(name, diffs, t0)


def check_slot_penalty():
    """lam = 0.25, seed 0 of the slot penalty experiment, with its own Slots subclass."""
    from functools import partial
    from experiments.slot_cube_penalty.run import CubeSlots, config
    folder = EXP / "slot_cube_penalty/results"
    return check_saved_outputs("slot penalty, lam 0.25, seed 0", folder / "network_outputs/lam0.25__seed0.npz",
                               folder / "lam0.25__seed0.json", asdict(config(0)), make_slots=partial(CubeSlots, lam=0.25))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    unrot = dict(angles="zero", type_weight=4.0, lr=0.01)
    ok = []
    print("type-position (one epoch each)", flush=True)
    ok.append(check_typepos("code comparison, Hadamard, cross-entropy, seed 0", "code_comparison/results/hadamard/hersche_ce__lr0.01__seed0.json",
                            dict(loss="hersche_ce", code="hadamard", seed=0, **unrot)))
    ok.append(check_typepos("code comparison, random, cosine unbinding, seed 1", "code_comparison/results/random/unbinding_cos__lr0.01__seed1.json",
                            dict(loss="unbinding_cos", code="random", seed=1, **unrot)))
    ok.append(check_typepos("loss comparison, rotated, L2 unbinding, seed 0 (oldest run format)",
                            "loss_comparison/results/rotated_tw1_ep15/unbinding__lr0.01__seed0.json",
                            dict(loss="unbinding", code="hadamard", seed=0, angles="all", type_weight=1.0, lr=0.01)))
    print("four-attribute (one epoch each)", flush=True)
    ok.append(check_four_attribute("random code, position-color, seed 0", "ep20/position-color__role_filler-random__seed0.json", "random", 0))
    ok.append(check_four_attribute("arc ablation, color-type, seed 1", "ep20/color-type__role_filler-random-arc__seed1.json", "arc", 1))
    ok.append(check_four_attribute("multiplicative-additive, position-size, seed 0", "ep20/position-size__mult_additive__seed0.json", "mult_additive", 0))
    print("Hersche reproduction (one epoch)", flush=True)
    ok.append(check_hersche("multiplicative-additive from scratch, position-type", "scratch/position-type__mult_additive__seed0.json"))
    print("PoC reproduction (two epochs each)", flush=True)
    ok.append(check_poc("PoC loss, lr 1e-3, random, seed 0", "slotwise_lr1e-3/random_fixed__recon2__lt4__seed0.json", "slotwise"))
    ok.append(check_poc("cross-entropy, lr 1e-3, block, seed 1", "ce_lr1e-3/hadamard_q0__lt8__seed1.json", "ce"))
    ok.append(check_poc("L2 unbinding, lr 1e-3, random, seed 2", "l2_lr1e-3/random_fixed__lt4__seed2.json", "unbinding"))
    if a.full:
        print("complete runs with saved outputs (about 4 minutes each)", flush=True)
        ok.append(check_saved_outputs("failure diagnosis, Hadamard, cross-entropy, seed 0",
                                      EXP / "failure_diagnosis/results/network_outputs/hadamard__hersche_ce__seed0.npz",
                                      EXP / "code_comparison/results/hadamard/hersche_ce__lr0.01__seed0.json",
                                      dict(loss="hersche_ce", code="hadamard", seed=0, epochs=5, **unrot)))
        ok.append(check_slot_penalty())
    print(f"{sum(ok)} of {len(ok)} checks exact")


if __name__ == "__main__":
    main()
