"""Reproduce the proof of concept (PoC): random against block-structured ("hadamard_q0") complex vectors, type and
position only, two type-position combinations held out.

    python -m experiments.poc_reproduction.run --loss slotwise --lr 1e-3 --out poc_loss_lr1e-3      # 24 runs, ~1 min each
    python -m experiments.poc_reproduction.run --loss unbinding --lr 5e-3 --seeds 0 1 2 3 4 5 --out l2_lr5e-3

Copied from the PoC's code (single_object_holdout_experiment.py, Config and generate_q_comparison_runs):
  split          test = (type, pos) in {(1, 1), (4, 2)}
  data           1200 pictures, one per label; validation = random 15 % of the training pool (torch random_split
                 seeded by the run seed): 918 / 162 / 120
  encoding       type and position only, target r_type f_type + r_pos f_pos
  vectors        n_in = 24 complex, p = 3; codebook seed 777, role seed 123, the same for every run (vsa.py)
  network        nvsa ResNet-18 (from scratch), 2 n_in real outputs read as n_in complex numbers
  optimiser      Adam, lr 5e-3, weight decay 1e-4, batch 128, 30 epochs
  slot weights   lambda_type in {4, 8}, lambda_pos = 1
  selection      the epoch with the best validation pair accuracy (strict improvement)
The renderer is a reconstruction (render.py); the PoC's was not available.

LOSSES, with u_a = q (x) conj(r_a), (x) the entrywise complex product, cos(a, b) = Re<a, b> / (|a| |b|):
  unbinding  sum_a lambda_a ||u_a - f_a,y||^2 (the L2 unbinding loss of the project notes); decode: nearest filler
  ce         sum_a lambda_a CE(kappa cos(u_a, f_a,j), y_a), kappa = 10: the classification part of the PoC's loss as
             far as its argument names show; decode: nearest filler
  slotwise   ce + lambda_recon (1 - cos(q, v)) + lambda_mag mean_j (|q_j| - 1)^2 with v the target scene: a
             reconstruction of the PoC's slotwise_unbinding_loss(q, labels, codebooks, roles, kappa=10, lambda_mag=0.7,
             lambda_recon, lambda_type_cls, lambda_pos_cls=1), whose body was not available. The forms of the last two
             terms are guesses. decode: largest cosine
Fillers have unit length, so nearest filler and largest cosine are the same decoder.

SWEEPS. The PoC's sweep is arms {hadamard_q0, random_fixed} x lambda_recon {2, 3} x lambda_type {4, 8} x seeds {0, 1, 2}
(24 runs). The unbinding and ce losses have no lambda_recon, so that axis is replaced by seeds 3-5.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from nvsa.perception.resnet import resnet18

from . import vsa
from .render import generate_dataset

RESULTS = Path(__file__).resolve().parent / "results"
HELDOUT_TYPE_POS = ((1, 1), (4, 2))
POC_RESULT = {  # the PoC's q_comparison_poc_summaries.json, 12 runs per arm, slotwise loss, Adam lr 5e-3
    "random_fixed": {"best": 52.5, "best_sd": 24.2, "final": 39.1, "Q": 0.315},
    "hadamard_q0": {"best": 20.9, "best_sd": 22.9, "final": 16.3, "Q": 0.0},
}


@dataclass
class Cfg:
    loss: str = "slotwise"        # "unbinding", "ce" or "slotwise"
    codebook_kind: str = "random_fixed"
    lambda_type: float = 4.0
    lambda_pos: float = 1.0
    lambda_recon: float = 2.0     # slotwise only
    lambda_mag: float = 0.7       # slotwise only
    kappa: float = 10.0           # ce and slotwise
    seed: int = 0
    n_in: int = 24
    p: int = 3
    codebook_seed: int = 777
    role_seed: int = 123
    lr: float = 5e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    epochs: int = 30
    val_fraction: float = 0.15


def set_seed(seed: int) -> None:  # the PoC's set_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


# ------------------------------------------------------------------ data
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        images, labels = generate_dataset()
        _DATA = (torch.from_numpy(images).unsqueeze(1), torch.from_numpy(labels))
    return _DATA


def make_splits(cfg: Cfg):
    images, labels = data()
    test_mask = torch.tensor([(int(l[0]), int(l[3])) in HELDOUT_TYPE_POS for l in labels])
    pool = TensorDataset(images[~test_mask], labels[~test_mask])
    n_val = max(1, int(round(cfg.val_fraction * len(pool))))
    gen = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = random_split(pool, [len(pool) - n_val, n_val], generator=gen)
    return train_ds, val_ds, TensorDataset(images[test_mask], labels[test_mask])


# ------------------------------------------------------------------ model and VSA
class ComplexResNet(torch.nn.Module):
    """nvsa ResNet-18 with 2 n_in real outputs (each in (-1, 1) via its tanh) read as n_in complex numbers."""

    def __init__(self, n_in: int):
        super().__init__()
        self.n_in = n_in
        self.net = resnet18(pretrained=False, num_classes=2 * n_in)

    def forward(self, x):
        out = self.net(x)
        return out[:, : self.n_in], out[:, self.n_in:]  # (real, imag)


def _dot(a, b):
    """Re<a, b> for complex vectors given as (real, imag); a: (B, n), b: (m, n) -> (B, m)."""
    return a[0] @ b[0].T + a[1] @ b[1].T


def _norm(a):
    return (a[0] ** 2 + a[1] ** 2).sum(-1).sqrt()


class Slots:
    """Type and position fillers and roles, stored as real and imaginary parts on the device."""

    def __init__(self, cfg: Cfg, dev):
        cb = vsa.build_codebooks(cfg.codebook_kind, cfg.n_in, cfg.p, cfg.codebook_seed)
        roles = vsa.slot_roles(cfg.n_in, cfg.p, np.random.default_rng(cfg.role_seed))
        self.Q = vsa.compute_type_pos_q(cb, roles)
        self.F = {a: tuple(t.to(dev) for t in vsa.split_reim(cb[a])) for a in ("type", "pos")}
        self.R = {a: tuple(t.to(dev) for t in vsa.split_reim(roles[a])) for a in ("type", "pos")}

    def unbind(self, q, a):
        """q (x) conj(r_a), with q = (qr, qi), r_a = (rr, ri)."""
        qr, qi = q
        rr, ri = self.R[a]
        return qr * rr + qi * ri, qi * rr - qr * ri

    def bind(self, f, a):
        fr, fi = f
        rr, ri = self.R[a]
        return fr * rr - fi * ri, fr * ri + fi * rr

    def sqdist(self, u, a):
        """||u - f_a,j||^2 for every filler j: (B, m_a)."""
        ur, ui = u
        fr, fi = self.F[a]
        return ((ur[:, None, :] - fr[None]) ** 2 + (ui[:, None, :] - fi[None]) ** 2).sum(-1)

    def cos(self, u, a):
        """cos(u, f_a,j) for every filler j: (B, m_a)."""
        return _dot(u, self.F[a]) / (_norm(u)[:, None] * _norm(self.F[a])[None, :] + 1e-8)

    def predict(self, q, a, loss):
        u = self.unbind(q, a)
        return self.cos(u, a).argmax(1) if loss == "slotwise" else self.sqdist(u, a).argmin(1)


def loss_fn(q, y, slots: Slots, cfg: Cfg):
    total = 0.0
    for a, col, lam in (("type", 0, cfg.lambda_type), ("pos", 3, cfg.lambda_pos)):
        u = slots.unbind(q, a)
        if cfg.loss == "unbinding":
            total = total + lam * slots.sqdist(u, a).gather(1, y[:, col: col + 1]).mean()
        else:
            total = total + lam * F.cross_entropy(cfg.kappa * slots.cos(u, a), y[:, col])
    if cfg.loss == "slotwise":
        if cfg.lambda_recon:
            ft = tuple(t[y[:, 0]] for t in slots.F["type"])
            fp = tuple(t[y[:, 3]] for t in slots.F["pos"])
            bt, bp = slots.bind(ft, "type"), slots.bind(fp, "pos")
            v = (bt[0] + bp[0], bt[1] + bp[1])                           # target r_type f_type + r_pos f_pos
            cos_qv = (q[0] * v[0] + q[1] * v[1]).sum(-1) / (_norm(q) * _norm(v) + 1e-8)
            total = total + cfg.lambda_recon * (1.0 - cos_qv).mean()
        if cfg.lambda_mag:
            total = total + cfg.lambda_mag * ((q[0] ** 2 + q[1] ** 2).sqrt() - 1.0).pow(2).mean()
    return total


@torch.no_grad()
def evaluate(model, loader, slots, dev, loss):
    model.eval()
    n = t_ok = p_ok = pair_ok = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        q = model(x)
        ct, cp = slots.predict(q, "type", loss) == y[:, 0], slots.predict(q, "pos", loss) == y[:, 3]
        n += len(y); t_ok += ct.sum().item(); p_ok += cp.sum().item(); pair_ok += (ct & cp).sum().item()
    return {"n": n, "pair_acc": pair_ok / n, "type_acc": t_ok / n, "pos_acc": p_ok / n}


# ------------------------------------------------------------------ one run
def run_one(cfg: Cfg, verbose: bool = True) -> dict:
    t0 = time.time()
    dev = device()
    set_seed(cfg.seed)
    train_ds, val_ds, test_ds = make_splits(cfg)
    slots = Slots(cfg, dev)
    model = ComplexResNet(cfg.n_in).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    L = {"train": DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True),
         "train_eval": DataLoader(train_ds, batch_size=cfg.batch_size),
         "val": DataLoader(val_ds, batch_size=cfg.batch_size),
         "test": DataLoader(test_ds, batch_size=cfg.batch_size)}
    evals = lambda: {s: evaluate(model, L[k], slots, dev, cfg.loss) for s, k in (("train", "train_eval"), ("val", "val"), ("test", "test"))}
    best_val, best_state, history = -1.0, None, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot = cnt = 0
        for x, y in L["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y, slots, cfg)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); cnt += len(y)
        ev = evals()
        rec = {"epoch": epoch, "train_loss": tot / cnt, **{f"{s}_{k}": v for s, m in ev.items() for k, v in m.items() if k != "n"}}
        if ev["val"]["pair_acc"] > best_val:
            best_val, best_state = ev["val"]["pair_acc"], copy.deepcopy(model.state_dict())
            rec["best"] = True
        history.append(rec)
        if verbose:
            print(f"  ep {epoch:02d} loss {rec['train_loss']:.4f} | train pair {rec['train_pair_acc']:.3f} | val pair {rec['val_pair_acc']:.3f} "
                  f"| test pair {rec['test_pair_acc']:.3f} (type {rec['test_type_acc']:.2f} pos {rec['test_pos_acc']:.2f}){'  *' if rec.get('best') else ''}")
    final = evals()
    model.load_state_dict(best_state)
    best = evals()
    return {"config": asdict(cfg), "Q": slots.Q, "device": str(dev), "seconds": time.time() - t0,
            "sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
            "best_epoch": next(h["epoch"] for h in reversed(history) if h.get("best")),
            "best": best, "final": final, "history": history}


def result_name(cfg: Cfg) -> str:
    recon = f"__recon{cfg.lambda_recon:g}" if cfg.loss == "slotwise" else ""
    return f"{cfg.codebook_kind}{recon}__lt{cfg.lambda_type:g}__seed{cfg.seed}.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results subfolder")
    ap.add_argument("--loss", choices=["unbinding", "ce", "slotwise"], default="slotwise")
    ap.add_argument("--lr", type=float, default=5e-3, help="Adam learning rate (PoC: 5e-3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 0-2 for slotwise, 0-5 otherwise")
    ap.add_argument("--arms", nargs="+", default=["hadamard_q0", "random_fixed"], choices=["hadamard_q0", "random_fixed"])
    ap.add_argument("--lambda-types", type=float, nargs="+", default=[4.0, 8.0])
    ap.add_argument("--lambda-recons", type=float, nargs="+", default=[2.0, 3.0], help="slotwise only")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    seeds = a.seeds if a.seeds is not None else ([0, 1, 2] if a.loss == "slotwise" else [0, 1, 2, 3, 4, 5])
    recons = a.lambda_recons if a.loss == "slotwise" else [0.0]
    run_dir = RESULTS / a.out
    run_dir.mkdir(parents=True, exist_ok=True)
    cfgs = [Cfg(loss=a.loss, codebook_kind=k, lambda_recon=lr_, lambda_type=lt, lambda_mag=0.7 if a.loss == "slotwise" else 0.0,
                seed=s, epochs=a.epochs, lr=a.lr) for k, lr_, lt, s in itertools.product(a.arms, recons, a.lambda_types, seeds)]
    for i, cfg in enumerate(cfgs, 1):
        path = run_dir / result_name(cfg)
        if path.exists():
            continue
        print(f"=== run {i}/{len(cfgs)}: {path.stem} ===", flush=True)
        r = run_one(cfg, verbose=not a.quiet)
        path.write_text(json.dumps(r, indent=1))
        print(f"  done {r['seconds']:.0f}s | Q={r['Q']:.3f} | best ep {r['best_epoch']} | best test pair "
              f"{100 * r['best']['test']['pair_acc']:.1f}% | final {100 * r['final']['test']['pair_acc']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
