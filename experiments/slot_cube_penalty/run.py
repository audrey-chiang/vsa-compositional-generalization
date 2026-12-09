"""Cosine unbinding loss plus a label-free, per-slot penalty towards legal +-1 fillers:

    y_a = projection of q * r_a onto the span of slot a's fillers
    d_a = 1 - ||y_a||_1^2 / (n ||y_a||_2^2)      (sin^2 of the angle between y_a and sign(y_a))
    L = L_cos + lam * mean over the batch of (d_type + d_pos) / 2

Everything else is the code comparison's Hadamard setting (n = 512, unrotated, type weight 4, 5 epochs, lr 0.01), whose
cosine-unbinding runs are the lam = 0 arm. For each run the last-epoch network's outputs and features are saved (the
failure-diagnosis format) for analyze.py.

    python -m experiments.slot_cube_penalty.run                   # lam 0.25 and 1, seeds 0-5: 12 runs, about 4 min each
    python -m experiments.slot_cube_penalty.run --lams 0.25 --seeds 0
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch

from common.typepos import Config, Slots, batches, run_one, save_outputs, write_result
from experiments.code_comparison.run import SETTING

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUTS = RESULTS / "network_outputs"
KEEP = ("config", "seconds", "sizes", "final", "final_test_per_combination")


class CubeSlots(Slots):
    """The usual slots, with lam * (d_type + d_pos) / 2 added to the loss."""

    def __init__(self, cfg: Config, lam: float):
        super().__init__(cfg)
        self.penalty_weight = lam
        for a in ("type", "pos"):          # pinv(F) = F^T (F F^T)^-1, so (u @ pinv(F)) @ F is the projection onto span{f_a,j}
            self.register_buffer("pinv_" + a, torch.linalg.pinv(getattr(self, "F_" + a).double()).float())

    def slot_penalties(self, q):
        """Per picture: {slot: d_slot}."""
        u, out = self.unbind(q), {}
        for a in ("type", "pos"):
            y = (u[a] @ getattr(self, "pinv_" + a)) @ getattr(self, "F_" + a)
            out[a] = 1 - y.abs().sum(1) ** 2 / (self.n * (y ** 2).sum(1)).clamp_min(1e-12)
        return out

    def penalty(self, q):
        d = self.slot_penalties(q)
        return ((d["type"] + d["pos"]) / 2).mean()

    def loss(self, q, y):
        return super().loss(q, y) + self.penalty_weight * self.penalty(q)


def config(seed: int) -> Config:
    return Config(loss="unbinding_cos", code="hadamard", seed=seed, **SETTING)


@torch.no_grad()
def penalty_values(model, slots, X, Y, idx):
    """Mean d_type and d_pos of the last-epoch network over the seen (training) and the held-out pictures."""
    model.eval(); out = {}
    for k in ("train", "test"):
        tot = {"type": 0.0, "pos": 0.0}
        for ix in batches(idx[k], 128, False):
            d = slots.slot_penalties(model(X[ix].float().unsqueeze(1)))
            for a in tot:
                tot[a] += float(d[a].sum())
        out[k] = {a: v / len(idx[k]) for a, v in tot.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.25, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    a = ap.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for lam in a.lams:
            name = f"lam{lam:g}__seed{seed}"
            if (RESULTS / f"{name}.json").exists():
                continue
            extra = {}

            def on_end(model, slots, X, Y, idx):
                save_outputs(OUTPUTS / f"{name}.npz", model, slots, X, Y, idx)
                extra["penalty"] = penalty_values(model, slots, X, Y, idx)

            r = run_one(config(seed), verbose=False, on_end=on_end, make_slots=partial(CubeSlots, lam=lam))
            write_result(RESULTS / f"{name}.json", {**{k: r[k] for k in KEEP}, "lam": lam, "penalty_last_epoch": extra["penalty"]})
            p = extra["penalty"]
            print(f"{name}: {r['seconds'] / 60:.1f} min, held-out pair {100 * r['final']['test']['pair_acc']:.1f} "
                  f"(shape {100 * r['final']['test']['type_acc']:.1f}, position {100 * r['final']['test']['pos_acc']:.1f}), "
                  f"seen pair {100 * r['final']['train']['pair_acc']:.1f}; d_type seen {p['train']['type']:.3f} "
                  f"held-out {p['test']['type']:.3f}, d_pos seen {p['train']['pos']:.3f} held-out {p['test']['pos']:.3f}", flush=True)


if __name__ == "__main__":
    main()
