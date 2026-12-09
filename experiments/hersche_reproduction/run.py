"""Reproduce Hersche et al. (2023), Supplementary Note 1b, Supplementary Table II.

    python -m experiments.hersche_reproduction.run --out pretrained                 # 12 runs, ImageNet weights
    python -m experiments.hersche_reproduction.run --out scratch --no-pretrained --encodings mult_additive
    python -m experiments.hersche_reproduction.run --out lr_probe --pairs position-color --epochs 10 --lr 0.001

Every setting is tagged with its source:
  [P]  the paper (main text, Methods, Supplementary Notes 1a-1c)
  [C]  Hersche et al.'s released code: the nvsa package or the companion repository
       github.com/IBM/neuro-vector-symbolic-architectures-raven (raven/main_nvsa_marg.py, run.sh, raven/dataset_nvsa.py)
  [X]  not specified anywhere; my choice

DATA      [P] Supp. Note 1b: single object, 2x2-grid constellation. [P] Note 1c: all 5 types x 6 sizes x 10 colors x
          4 positions x 8 angles = 9600 panels, 160 x 160, drawn by a port of the RAVEN renderer (common.raven).
          [C] fed to the network as raw 0-255 values (dataset_nvsa.py casts the uint8 image to float without rescaling).
SPLIT     [P] Table II: train if A in V_A or B in V_B, test otherwise (common.hersche). [X] validation = random 15 % of
          the training panels.
NETWORK   [P][C] nvsa ResNet-18, d = 512, tanh output, [P][C] ImageNet-pretrained. [P][C] Their first layer has stride 1
          and no max-pool (--stem paper); the default --stem standard keeps the usual stride-2 conv and max-pool, which is
          about 16 times cheaper [X].
OPTIMISER [P] Note 1a: SGD, momentum 0.9, weight decay 1e-4. [C] batch 16, gradient-norm clipping 10. [X] learning
          rate (chosen on validation: lr_probe), [X] 30 epochs.
CODEBOOK  [C] nvsa.perception.metrics.generate_IM(512, (5, 6, 10, 4), rng), rng seeded by the run seed.
ENCODINGS multiplicative: [P][C] one dictionary row per object (generate_IM), cosine readout with a trainable inverse
          temperature (nvsa fixCos), [C] s initialised at 6 (run.sh, 2x2); [P] additive cross-entropy, Note 1a eq. (3),
          k = 1; decode = argmax row.
          mult_additive: [P] eq. (4) w = sum_a r_a * value_a with random +-1 roles; [P] cross-entropy for type and
          position (on s * cosine of the unbound vector; [X] form of the logits, s shared); [P] hyperspherical
          regression for color and size, eq. (5) with ref. 57 (Mettes et al., eq. 7): (rho_y - cos(u, x))^2,
          rho_i = 2 i/(m-1) - 1, one reference vector x per attribute; [X] all four terms weighted 1; [X] decode color
          and size as the value whose rho is nearest cos(u, x).
SELECTION [X] keep the epoch with the best validation all-four-attribute accuracy.
REPORTED  [X] test accuracy of the held-out PAIR (both attributes) and of the FULL object (all four); Table II does not
          say which it reports. [P] Methods: 5 seeds; here 1 seed per cell for time.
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
import torch.nn as nn
import torch.nn.functional as F

from nvsa.perception.metrics import fixCos, generate_IM
from nvsa.perception.resnet import resnet18

from common.hersche import PAIRS, TABLE_II
from common.raven import ATTRS, DIMS, SIZES, load_dataset

RESULTS = Path(__file__).resolve().parent / "results"
LR = {"multiplicative": 0.001, "mult_additive": 0.1}   # chosen on validation in lr_probe


@dataclass
class Cfg:
    pair: str = "position-color"
    encoding: str = "mult_additive"
    seed: int = 0
    stem: str = "standard"          # "paper" = stride-1 conv, no max-pool; "standard" = usual ResNet stem
    pretrained: bool = True
    d: int = 512
    s_init: float = 6.0
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    batch_size: int = 16
    clip: float = 10.0
    epochs: int = 30
    val_fraction: float = 0.15


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def split(labels: np.ndarray, pair: str, val_fraction: float, seed: int):
    a, b = TABLE_II[pair]["pair"]
    sets = TABLE_II[pair]["sets"]
    ia, ib = ATTRS.index(a), ATTRS.index(b)
    train_mask = np.isin(labels[:, ia], list(sets[a])) | np.isin(labels[:, ib], list(sets[b]))
    pool, test = np.flatnonzero(train_mask), np.flatnonzero(~train_mask)
    rng = np.random.default_rng(seed)
    pool = rng.permutation(pool)
    n_val = int(round(val_fraction * len(pool)))
    return {"train": np.sort(pool[n_val:]), "val": np.sort(pool[:n_val]), "test": test}


# ------------------------------------------------------------------ encodings
def _im_row(lab: torch.Tensor) -> torch.Tensor:
    """Row of generate_IM's matrix for (type, size, color, pos); it reserves one 'empty' row per position."""
    nt, ns, nc, _ = DIMS
    return lab[:, 3] * (nc * ns * nt + 1) + lab[:, 2] * ns * nt + lab[:, 1] * nt + lab[:, 0]


class Multiplicative(nn.Module):
    def __init__(self, cfg: Cfg, rng):
        super().__init__()
        matrix, _ = generate_IM(cfg.d, dims=DIMS, rng=rng)
        labels = torch.tensor(list(itertools.product(*(range(n) for n in DIMS))))
        self.register_buffer("labels", labels)
        lookup = torch.full(DIMS, -1, dtype=torch.long)
        lookup[labels[:, 0], labels[:, 1], labels[:, 2], labels[:, 3]] = torch.arange(len(labels))
        self.register_buffer("lookup", lookup)
        self.readout = fixCos(num_features=cfg.d, num_classes=len(labels), mat=matrix[_im_row(labels)],
                              fixed_weights=True, s=cfg.s_init, trainable_s=True)

    def loss(self, q, y):
        z = self.readout(q)                                            # s * cos(q, w_i), all 1200 rows
        idx = self.lookup[y[:, 0], y[:, 1], y[:, 2], y[:, 3]]
        target = z.gather(1, idx[:, None])
        return F.cross_entropy(torch.cat([target, z], 1), torch.zeros_like(idx))   # additive CE, eq. (3), k = 1

    @torch.no_grad()
    def predict(self, q):
        return self.labels[self.readout(q).argmax(1)]


class MultAdditive(nn.Module):
    def __init__(self, cfg: Cfg, rng):
        super().__init__()
        _, im_dict = generate_IM(cfg.d, dims=DIMS, rng=rng)
        self.register_buffer("roles", torch.from_numpy((rng.integers(0, 2, (4, cfg.d)) * 2 - 1).astype(np.float32)))
        self.register_buffer("type_codes", im_dict[0, :5].clone())
        self.register_buffer("pos_codes", im_dict[3, :4].clone())
        for a in ("size", "color"):
            x = rng.standard_normal(cfg.d); x /= np.linalg.norm(x)
            self.register_buffer(f"x_{a}", torch.from_numpy(x.astype(np.float32)))
            m = SIZES[a]
            self.register_buffer(f"rho_{a}", torch.from_numpy((2 * np.arange(m) / (m - 1) - 1).astype(np.float32)))
        self.s = nn.Parameter(torch.tensor([cfg.s_init]))

    def _cos(self, u, codes):
        return F.normalize(u, dim=1) @ F.normalize(codes, dim=1).T

    def _ord_cos(self, q, a):
        return F.normalize(q * self.roles[ATTRS.index(a)], dim=1) @ getattr(self, f"x_{a}")

    def loss(self, q, y):
        l = F.cross_entropy(self.s * self._cos(q * self.roles[0], self.type_codes), y[:, 0])
        l = l + F.cross_entropy(self.s * self._cos(q * self.roles[3], self.pos_codes), y[:, 3])
        for a in ("size", "color"):
            col = ATTRS.index(a)
            l = l + ((getattr(self, f"rho_{a}")[y[:, col]] - self._ord_cos(q, a)) ** 2).mean()
        return l

    @torch.no_grad()
    def predict(self, q):
        out = [self._cos(q * self.roles[0], self.type_codes).argmax(1)]
        for a in ("size", "color"):
            out.append((self._ord_cos(q, a)[:, None] - getattr(self, f"rho_{a}")[None]).abs().argmin(1))
        out.append(self._cos(q * self.roles[3], self.pos_codes).argmax(1))
        return torch.stack(out, 1)


# ------------------------------------------------------------------ train / evaluate
def batches(idx, bs, shuffle, rng=None):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


@torch.no_grad()
def evaluate(model, enc, X, Y, idx, pair, bs=128):
    model.eval()
    preds = [enc.predict(model(X[ix].float().unsqueeze(1))) for ix in batches(idx, bs, False)]
    pred, true = torch.cat(preds), Y[idx]
    ok = pred == true
    a, b = TABLE_II[pair]["pair"]
    out = {"n": int(len(idx)), "full_acc": ok.all(1).float().mean().item(),
           "pair_acc": (ok[:, ATTRS.index(a)] & ok[:, ATTRS.index(b)]).float().mean().item()}
    out.update({f"{n}_acc": ok[:, i].float().mean().item() for i, n in enumerate(ATTRS)})
    return out


def run_one(cfg: Cfg, verbose=True) -> dict:
    t0 = time.time(); dev = device(); set_seed(cfg.seed)
    images, labels = load_dataset(160, 8)
    idx = split(labels, cfg.pair, cfg.val_fraction, cfg.seed)
    X, Y = torch.from_numpy(images).to(dev), torch.from_numpy(labels).to(dev)
    rng = np.random.default_rng(cfg.seed)
    enc = (Multiplicative if cfg.encoding == "multiplicative" else MultAdditive)(cfg, rng).to(dev)
    model = resnet18(pretrained=cfg.pretrained, num_classes=cfg.d, no_maxpool=(cfg.stem == "paper")).to(dev)
    params = list(model.parameters()) + [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    brng = np.random.default_rng(cfg.seed + 1000)
    # per-epoch training accuracy is measured on a fixed sample of 1000 training panels (speed);
    # the full training set is evaluated at the end
    train_probe = np.sort(np.random.default_rng(cfg.seed + 2000).choice(idx["train"], size=min(1000, len(idx["train"])), replace=False))
    best, best_state, history = -1.0, None, []
    for ep in range(1, cfg.epochs + 1):
        model.train(); tot = cnt = 0
        for ix in batches(idx["train"], cfg.batch_size, True, brng):
            x = X[ix].float().unsqueeze(1)                      # raw 0-255, as in the released loader
            opt.zero_grad()
            loss = enc.loss(model(x), Y[ix])
            loss.backward()
            if cfg.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            tot += loss.item() * len(ix); cnt += len(ix)
        ev = {"train": evaluate(model, enc, X, Y, train_probe, cfg.pair),
              **{k: evaluate(model, enc, X, Y, idx[k], cfg.pair) for k in ("val", "test")}}
        rec = {"epoch": ep, "loss": tot / cnt, **{f"{k}_{m}": v for k, d in ev.items() for m, v in d.items() if m != "n"}}
        if ev["val"]["full_acc"] > best:
            best, best_state = ev["val"]["full_acc"], (copy.deepcopy(model.state_dict()), copy.deepcopy(enc.state_dict()))
            rec["best"] = True
        history.append(rec)
        if verbose:
            print(f"  ep {ep:02d} loss {rec['loss']:.4f} | train full {rec['train_full_acc']:.3f} | val full {rec['val_full_acc']:.3f} "
                  f"| test pair {rec['test_pair_acc']:.3f} full {rec['test_full_acc']:.3f}{'  *' if rec.get('best') else ''}", flush=True)
    final = {k: evaluate(model, enc, X, Y, idx[k], cfg.pair) for k in ("train", "val", "test")}
    model.load_state_dict(best_state[0]); enc.load_state_dict(best_state[1])
    at_best = {k: evaluate(model, enc, X, Y, idx[k], cfg.pair) for k in ("train", "val", "test")}
    return {"config": asdict(cfg), "device": str(dev), "seconds": time.time() - t0,
            "sizes": {k: int(len(v)) for k, v in idx.items()},
            "best_epoch": next(h["epoch"] for h in reversed(history) if h.get("best")),
            "hersche_pct": TABLE_II[cfg.pair]["reported"][cfg.encoding],
            "best": at_best, "final": final, "history": history}


def result_name(cfg: Cfg, with_lr: bool = False) -> str:
    return f"{cfg.pair}__{cfg.encoding}{f'__lr{cfg.lr:g}' if with_lr else ''}__seed{cfg.seed}.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results subfolder: pretrained, scratch, lr_probe, ...")
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    ap.add_argument("--encodings", nargs="+", default=["multiplicative", "mult_additive"], choices=["multiplicative", "mult_additive"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--stem", choices=["standard", "paper"], default="standard")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--lr", type=float, default=None, help=f"default: per encoding, {LR}; given, it also goes into file names")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    run_dir = RESULTS / a.out
    run_dir.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(a.pairs, a.encodings, a.seeds))
    for i, (pair, enc, seed) in enumerate(grid, 1):
        cfg = Cfg(pair=pair, encoding=enc, seed=seed, stem=a.stem, pretrained=not a.no_pretrained,
                  lr=a.lr if a.lr is not None else LR[enc], epochs=a.epochs)
        path = run_dir / result_name(cfg, with_lr=a.lr is not None)
        if path.exists():
            continue
        print(f"=== run {i}/{len(grid)}: {pair} {enc} seed {seed} ===", flush=True)
        r = run_one(cfg, verbose=not a.quiet)
        path.write_text(json.dumps(r, indent=1))
        print(f"  done {r['seconds'] / 60:.1f} min | best ep {r['best_epoch']} | test pair {100 * r['best']['test']['pair_acc']:.1f}% "
              f"full {100 * r['best']['test']['full_acc']:.1f}% (Hersche {r['hersche_pct']}%) | train full {100 * r['best']['train']['full_acc']:.0f}%", flush=True)


if __name__ == "__main__":
    main()
