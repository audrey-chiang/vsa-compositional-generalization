"""The type-position setting: data, split, vectors, losses, training loop and evaluation shared by the loss comparison,
code comparison, failure diagnosis, confound test and slot penalty experiments.

DATA       The 9600 RAVEN panels (common.raven): every (type, size, color, pos) label at RAVEN's 8 angles, 160 x 160,
           fed to the network as raw 0-255 values, as in Hersche et al.'s released loader. Only type (5 values) and
           position (4 values) are encoded and scored; size, gray level and angle are nuisance variation.
           angles="zero" draws every panel unrotated; each label then appears as 8 identical copies, so the split,
           the set sizes and the batch order are unchanged.
SPLIT      A set of held-out (type, pos) combinations. The default is Hersche et al.'s position-type split (train if
           pos in {0, 3} or type in {0, 2}), which holds out types {1, 3, 4} at positions {1, 2}: 6 of the 20
           combinations, 2880 pictures. Validation is a random 15 % of the training panels, so it contains only seen
           combinations and cannot be used to choose settings that generalize.
VECTORS    Roles r_type, r_pos and fillers f_type,j, f_pos,k of length n = 512 from common.codes:
             hadamard  6 rows of the 512 x 512 Sylvester matrix, message layout [role 1 bit | type 3 | pos 2]
             basis     the 9 characters (-1)^{bit i of t}, i = 0..8, as bound vectors (roles all-ones)
             random    i.i.d. uniform +-1, drawn per seed from a separate generator (seed + 3000), so the network
                       initialisation and batch order match the other codes seed for seed.
           Losses and decoding depend on the code only through the 9 bound vectors b_a,j = r_a * f_a,j.
NETWORK    Hersche et al.'s ResNet-18 (nvsa package), 512 outputs through tanh, random initialisation by default.
OPTIMISER  SGD, momentum 0.9, weight decay 1e-4 (Hersche et al., Supp. Note 1a), batch 16 and gradient-norm clipping
           at 10 (their released code), learning rate 0.01, no schedule.
LOSSES     u_a = q * r_a (roles are +-1, so self-inverse). The type weight w sets lambda_type = 2w/(w+1) and
           lambda_pos = 2/(w+1), which always sum to 2, so the SGD step size does not depend on w.
             hersche_ce     sum_a lambda_a CE(s cos(u_a, f_a,j), y_a), s trainable, initialised at 6
             unbinding      sum_a lambda_a ||u_a - f_a,y||^2 / n                  (L2 unbinding)
             unbinding_cos  sum_a lambda_a (1 - cos(u_a, f_a,y))                  (cosine unbinding)
DECODING   Per slot, the filler with the largest cosine to the unbound output.
SEEDS      The same seed gives the same initial network, split and batch order in every arm, so arms are compared
           seed by seed.
"""

from __future__ import annotations

import copy
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvsa.perception.resnet import resnet18

from . import codes
from .raven import load_dataset

POSITION_TYPE = tuple((t, p) for t in (1, 3, 4) for p in (1, 2))   # Hersche et al.'s position-type split
SPLITS = {"position-type": POSITION_TYPE}
COMBOS = tuple(f"t{t}p{p}" for t, p in POSITION_TYPE)
LOSSES = ("hersche_ce", "unbinding", "unbinding_cos")
LOSS_NAMES = {"hersche_ce": "cross-entropy", "unbinding": "L2 unbinding", "unbinding_cos": "cosine unbinding"}


@dataclass
class Config:
    loss: str = "unbinding_cos"
    code: str = "hadamard"
    split: str = "position-type"  # a name in SPLITS, or any label when `held_out` is given
    held_out: tuple | None = None  # held-out (type, pos) combinations; None means SPLITS[split]
    seed: int = 0
    n: int = 512
    s_init: float = 6.0
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    batch_size: int = 16
    clip: float = 10.0
    epochs: int = 5
    val_fraction: float = 0.15
    pretrained: bool = False      # ImageNet-1k weights via the nvsa loader
    angles: str = "zero"          # "all": RAVEN's 8 angles; "zero": every panel unrotated
    type_weight: float = 4.0


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ------------------------------------------------------------------ data
def load_panels(angles: str = "all"):
    return load_dataset(160, 8, unrotated=(angles == "zero"))


def split(labels: np.ndarray, held_out, val_fraction: float, seed: int) -> dict[str, np.ndarray]:
    held = {tuple(c) for c in held_out}
    test = np.array([(int(l[0]), int(l[3])) in held for l in labels])
    pool = np.random.default_rng(seed).permutation(np.flatnonzero(~test))
    n_val = int(round(val_fraction * len(pool)))
    return {"train": np.sort(pool[n_val:]), "val": np.sort(pool[:n_val]), "test": np.flatnonzero(test)}


def held_out_of(cfg: Config):
    return cfg.held_out if cfg.held_out is not None else SPLITS[cfg.split]


# ------------------------------------------------------------------ vectors, losses, decoding
def vectors(code: str, n: int, seed: int) -> dict[str, torch.Tensor]:
    cv = codes.make_code(code, n, seed=seed + 3000, attrs=("type", "pos"))
    return {"roles": cv.roles, "type": cv.fillers["type"], "pos": cv.fillers["pos"]}


def code_stats(V) -> dict:
    """Largest |cosine| between the two roles, between distinct fillers of one slot, and between an unbinding
    cross-term r_type r_pos f (f a filler of the other slot) and a filler of the slot being read."""
    n = V["roles"].shape[1]; R, T, P = (V[k].numpy().astype(np.float64) for k in ("roles", "type", "pos"))
    off = lambda G: np.abs(G[~np.eye(len(G), dtype=bool)]).max() / n
    rr = R[0] * R[1]
    return {"roles": float(abs(R[0] @ R[1]) / n), "type_fillers": float(off(T @ T.T)), "pos_fillers": float(off(P @ P.T)),
            "cross_terms": float(max(np.abs((rr * P) @ T.T).max(), np.abs((rr * T) @ P.T).max()) / n)}


class Slots(nn.Module):
    """Roles, fillers, the loss and the decoder."""

    def __init__(self, cfg: Config):
        super().__init__()
        V = vectors(cfg.code, cfg.n, cfg.seed)
        self.code_stats = code_stats(V)
        self.register_buffer("roles", V["roles"])
        self.register_buffer("F_type", V["type"])
        self.register_buffer("F_pos", V["pos"])
        self.loss_name, self.n = cfg.loss, cfg.n
        w = cfg.type_weight; self.lam = {"type": 2 * w / (w + 1), "pos": 2 / (w + 1)}
        self.s = nn.Parameter(torch.tensor([cfg.s_init]))                          # used by hersche_ce only

    def unbind(self, q):
        return {"type": q * self.roles[0], "pos": q * self.roles[1]}

    def cos(self, u, a):
        return F.normalize(u, dim=1) @ F.normalize(getattr(self, "F_" + a), dim=1).T

    def bound(self):
        """The 9 bound vectors: rows 0-4 type, rows 5-8 position."""
        return torch.cat([self.roles[0] * self.F_type, self.roles[1] * self.F_pos])

    def loss(self, q, y):
        u = self.unbind(q); cols = {"type": 0, "pos": 3}
        if self.loss_name == "hersche_ce":
            return sum(self.lam[a] * F.cross_entropy(self.s * self.cos(u[a], a), y[:, c]) for a, c in cols.items())
        if self.loss_name == "unbinding":
            return sum(self.lam[a] * ((u[a] - getattr(self, "F_" + a)[y[:, c]]) ** 2).sum(1).mean() for a, c in cols.items()) / self.n
        if self.loss_name == "unbinding_cos":
            return sum(self.lam[a] * (1 - F.cosine_similarity(u[a], getattr(self, "F_" + a)[y[:, c]], dim=1)).mean()
                       for a, c in cols.items())
        raise ValueError(self.loss_name)

    @torch.no_grad()
    def predict(self, q):
        u = self.unbind(q)
        return self.cos(u["type"], "type").argmax(1), self.cos(u["pos"], "pos").argmax(1)


# ------------------------------------------------------------------ training and evaluation
def batches(idx, bs, shuffle, rng=None):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


@torch.no_grad()
def evaluate(model, slots, X, Y, idx, bs=128):
    model.eval(); n = t = p = both = 0
    for ix in batches(idx, bs, False):
        pt, pp = slots.predict(model(X[ix].float().unsqueeze(1)))
        ct, cp = pt == Y[ix, 0], pp == Y[ix, 3]
        n += len(ix); t += ct.sum().item(); p += cp.sum().item(); both += (ct & cp).sum().item()
    return {"pair_acc": both / n, "type_acc": t / n, "pos_acc": p / n}


@torch.no_grad()
def per_combination(model, slots, X, Y, idx, bs=128):
    """For each held-out (type, pos) combination: pair accuracy and counts of the predicted (type, pos)."""
    model.eval(); out = {}
    for ix in batches(idx, bs, False):
        pt, pp = slots.predict(model(X[ix].float().unsqueeze(1)))
        for tt, tp, a, b in zip(Y[ix, 0].tolist(), Y[ix, 3].tolist(), pt.tolist(), pp.tolist()):
            d = out.setdefault(f"t{tt}p{tp}", {"n": 0, "pred": {}})
            d["n"] += 1; d["pred"][f"t{a}p{b}"] = d["pred"].get(f"t{a}p{b}", 0) + 1
    for k, d in out.items():
        d["pair_acc"] = d["pred"].get(k, 0) / d["n"]
        d["pred"] = dict(sorted(d["pred"].items(), key=lambda kv: -kv[1]))
    return dict(sorted(out.items()))


def run_one(cfg: Config, verbose: bool = True, on_end=None, make_slots=None) -> dict:
    """Train one network and return its results. `on_end(model, slots, X, Y, idx)`, if given, is called with the
    last-epoch network before the best-validation checkpoint is restored (used to save outputs for diagnostics).
    `make_slots(cfg)`, if given, builds the Slots module instead of Slots(cfg), e.g. a subclass with an extra loss term."""
    t0 = time.time(); dev = device(); set_seed(cfg.seed)
    images, labels = load_panels(cfg.angles)
    idx = split(labels, held_out_of(cfg), cfg.val_fraction, cfg.seed)
    X, Y = torch.from_numpy(images).to(dev), torch.from_numpy(labels).to(dev)
    slots = (make_slots or Slots)(cfg).to(dev)
    model = resnet18(pretrained=cfg.pretrained, num_classes=cfg.n).to(dev)
    params = list(model.parameters()) + [slots.s]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    brng = np.random.default_rng(cfg.seed + 1000)
    probe = np.sort(np.random.default_rng(cfg.seed + 2000).choice(idx["train"], 1000, replace=False))
    best, best_state, hist = -1.0, None, []
    for ep in range(1, cfg.epochs + 1):
        model.train(); tot = cnt = 0
        for ix in batches(idx["train"], cfg.batch_size, True, brng):
            opt.zero_grad()
            loss = slots.loss(model(X[ix].float().unsqueeze(1)), Y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            tot += loss.item() * len(ix); cnt += len(ix)
        ev = {"train": evaluate(model, slots, X, Y, probe), "val": evaluate(model, slots, X, Y, idx["val"]),
              "test": evaluate(model, slots, X, Y, idx["test"])}
        rec = {"epoch": ep, "loss": tot / cnt, "s": slots.s.item(),
               **{f"{k}_{m}": v for k, d in ev.items() for m, v in d.items()},
               "test_per_combination": per_combination(model, slots, X, Y, idx["test"])}
        if ev["val"]["pair_acc"] > best:
            best, best_state = ev["val"]["pair_acc"], copy.deepcopy(model.state_dict()); rec["best"] = True
        hist.append(rec)
        if verbose:
            print(f"  ep {ep:02d} loss {rec['loss']:.4f} | train {rec['train_pair_acc']:.3f} | val {rec['val_pair_acc']:.3f} "
                  f"| test pair {rec['test_pair_acc']:.3f} (type {rec['test_type_acc']:.2f} pos {rec['test_pos_acc']:.2f})"
                  f"{'  *' if rec.get('best') else ''}", flush=True)
    final = {k: evaluate(model, slots, X, Y, idx[k]) for k in ("train", "val", "test")}
    final_combos = hist[-1]["test_per_combination"]
    if on_end is not None:
        on_end(model, slots, X, Y, idx)
    model.load_state_dict(best_state)
    at_best = {k: evaluate(model, slots, X, Y, idx[k]) for k in ("train", "val", "test")}
    last5 = statistics.fmean(h["test_pair_acc"] for h in hist[-5:])
    return {"config": asdict(cfg), "device": str(dev), "seconds": time.time() - t0,
            "sizes": {k: int(len(v)) for k, v in idx.items()},
            "best_epoch": next(h["epoch"] for h in reversed(hist) if h.get("best")),
            "code_stats": slots.code_stats, "best": at_best, "final": final,
            "final_test_per_combination": final_combos, "test_pair_last5": last5, "history": hist}


@torch.no_grad()
def save_outputs(path: Path, model, slots, X, Y, idx) -> None:
    """Save the network's output q and the 512 features entering its last layer for one copy of each of the 1200
    distinct labels (with unrotated pictures the 8 copies of a label are identical), with the labels, a held-out mask
    and the 9 bound vectors. This is the format read by common.measures."""
    model.eval()
    labels = Y.cpu().numpy()
    _, first = np.unique(labels, axis=0, return_index=True)
    if not bool((X[first] == X[first + 7]).all()):
        raise ValueError("save_outputs keeps one copy per label, which is only valid for unrotated pictures")
    grabbed, qs = [], []
    hook = model.fc.register_forward_pre_hook(lambda m, a: grabbed.append(a[0].cpu()))
    for ix in batches(first, 128, False):
        qs.append(model(X[ix].float().unsqueeze(1)).cpu())
    hook.remove()
    bound = slots.bound().cpu().numpy()
    np.savez_compressed(path, q=torch.cat(qs).numpy().astype(np.float32), features=torch.cat(grabbed).numpy().astype(np.float32),
                        labels=labels[first], held_out=np.isin(first, idx["test"]), bound=bound)


# ------------------------------------------------------------------ result files
def result_name(cfg: Config) -> str:
    return f"{cfg.loss}__lr{cfg.lr:g}__seed{cfg.seed}.json"


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))


def run_all(jobs, verbose: bool = False) -> None:
    """Run (Config, path) jobs in order, skipping any whose result file already exists, so an interrupted sweep can
    be restarted with the same command and finished results are never overwritten."""
    todo = [(c, p) for c, p in jobs if not Path(p).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} runs already done", flush=True)
    for i, (cfg, path) in enumerate(todo, 1):
        print(f"=== {i}/{len(todo)}: {Path(path).parent.name}/{Path(path).name}", flush=True)
        r = run_one(cfg, verbose=verbose)
        write_result(Path(path), r)
        print(f"    {r['seconds'] / 60:.1f} min | held-out pair {100 * r['final']['test']['pair_acc']:.1f} % "
              f"(shape {100 * r['final']['test']['type_acc']:.1f}, position {100 * r['final']['test']['pos_acc']:.1f}) "
              f"| seen train {100 * r['final']['train']['pair_acc']:.1f} %", flush=True)


def load_runs(folder: Path) -> dict[str, dict[int, dict]]:
    """{loss: {seed: result}} for the result files in a folder."""
    runs: dict[str, dict[int, dict]] = {}
    for p in sorted(Path(folder).glob("*.json")):
        r = json.loads(p.read_text())
        runs.setdefault(r["config"]["loss"], {})[r["config"]["seed"]] = r
    return runs
