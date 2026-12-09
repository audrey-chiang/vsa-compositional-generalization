"""Data, split, training loop and evaluation of the four-attribute experiment.

DATA       common.raven.load_dataset(96, 4): every (type, size, color, pos) label at RAVEN's first 4 angles
           (-135, -90, -45, 0 degrees), 96 x 96, 4800 pictures, scaled to [0, 1]. Smaller and cheaper than Hersche et
           al.'s 160 x 160 x 8 angles (used by the Hersche reproduction) so that many arms fit in the time available.
SPLIT      Supplementary Table II: a picture is for training if A in V_A or B in V_B (common.hersche), test otherwise.
           Validation: for each training label, one of its 4 pictures is moved to validation with probability
           4 x 0.15, so validation labels are also training labels.
NETWORK    Hersche et al.'s ResNet-18 (nvsa), d outputs through tanh, random initialisation, standard first layer.
OPTIMISER  SGD, momentum 0.9, weight decay 1e-4, batch 64, lr 0.05, no clipping.
VECTORS    codebook_seed = 1234 + seed, so every seed also redraws the vectors.
SELECTION  The epoch with the best validation accuracy on all encoded attributes; held-out accuracy is reported there
           ("at_best_val") and at the last epoch ("final").
"""

from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from nvsa.perception.resnet import resnet18

from common.hersche import TABLE_II
from common.raven import ATTRS, load_dataset

from .encodings import build_encoding

SLOT_SETS = {"all": ATTRS, "tp": ("type", "pos")}


@dataclass
class Config:
    split_name: str = "position-type"
    encoding: str = "role_filler"     # "role_filler" or "mult_additive"
    seed: int = 0
    image_size: int = 96
    n_angles: int = 4
    val_fraction: float = 0.15
    d: int = 512
    codebook_seed: int = 1234         # set to 1234 + seed by run.py
    s_init: float = 10.0              # trainable inverse temperature of the cross-entropy slots
    code: str = "random"              # role_filler: a family of common.codes; hadamard raises d to 16384
    code_trials: int = 200            # linear_best: generators drawn, the best by minimum distance kept
    slots: str = "all"                # role_filler: "all" four attributes, or "tp" type and position only
    arc: bool = False                 # role_filler: ordinal heads for size and color
    slot_loss: str = "ce"             # role_filler categorical slots: "ce" or "l2"
    slot_lambda: float = 1.0          # role_filler, slot_loss "l2": weight of every slot
    proto_loss: str = "cosine"        # ordinal heads: "cosine" (the paper's) or "vector" (stricter variant)
    epochs: int = 20
    batch_size: int = 64
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 1e-4


def run_tag(cfg: Config) -> str:
    """Short label identifying an arm: encoding[-code][-l2][-arc][-protovector][-tp]. Used in file names and tables."""
    if cfg.encoding == "mult_additive" and cfg.proto_loss != "cosine":
        return f"{cfg.encoding}-proto{cfg.proto_loss}"
    if cfg.encoding != "role_filler":
        return cfg.encoding
    tag = f"{cfg.encoding}-{cfg.code}"
    if cfg.slot_loss != "ce":
        tag += f"-{cfg.slot_loss}"
    if cfg.arc:
        tag += "-arc"
    if cfg.arc and cfg.proto_loss != "cosine":
        tag += f"-proto{cfg.proto_loss}"
    if cfg.slots != "all":
        tag += f"-{cfg.slots}"
    return tag


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ split
def split_indices(labels: np.ndarray, split_name: str, val_fraction: float, seed: int) -> dict[str, np.ndarray]:
    spec = TABLE_II[split_name]
    a, b = spec["pair"]
    ia, ib = ATTRS.index(a), ATTRS.index(b)
    train_mask = np.array([int(l[ia]) in spec["sets"][a] or int(l[ib]) in spec["sets"][b] for l in labels])
    rng = np.random.default_rng(seed)
    test_idx = np.flatnonzero(~train_mask)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in np.flatnonzero(train_mask):
        groups[tuple(labels[i])].append(int(i))
    train, val = [], []
    for members in groups.values():
        members = list(members)
        rng.shuffle(members)
        n_val = 0
        if len(members) >= 2:
            # expected validation share about val_fraction, never emptying the group
            n_val = min(len(members) - 1, int(rng.random() < val_fraction * len(members)))
        val.extend(members[:n_val])
        train.extend(members[n_val:])
    return {"train": np.sort(np.asarray(train, dtype=np.int64)), "val": np.sort(np.asarray(val, dtype=np.int64)),
            "test": np.sort(test_idx)}


def describe_split(labels: np.ndarray, idx: dict[str, np.ndarray]) -> dict[str, int]:
    n_labels = lambda ix: len({tuple(l) for l in labels[ix]})
    assert not ({tuple(l) for l in labels[idx["train"]]} & {tuple(l) for l in labels[idx["test"]]}), "train and test overlap"
    return {"n_train": int(len(idx["train"])), "n_val": int(len(idx["val"])), "n_test": int(len(idx["test"])),
            "n_train_labels": n_labels(idx["train"]), "n_val_labels": n_labels(idx["val"]), "n_test_labels": n_labels(idx["test"])}


# ------------------------------------------------------------------ training and evaluation
def _batches(idx: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator | None):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), batch_size):
        yield idx[i: i + batch_size]


def _to_input(images_u8: torch.Tensor, ix) -> torch.Tensor:
    return images_u8[ix].float().div_(255.0).unsqueeze(1)  # (B, 1, H, W) in [0, 1]


@torch.no_grad()
def evaluate(model, enc, images_u8, labels_t, idx, pair, batch_size) -> dict:
    model.eval()
    pred = torch.cat([enc.predict(model(_to_input(images_u8, ix))) for ix in _batches(idx, batch_size, False, None)])
    correct = pred == labels_t[idx]  # (N, 4)
    active = list(getattr(enc, "active_slots", range(len(ATTRS))))
    a, b = (ATTRS.index(p) for p in pair)
    out = {"n": int(len(idx)),
           "full_acc": correct[:, active].all(dim=1).float().mean().item(),  # over encoded attributes only
           "pair_acc": (correct[:, a] & correct[:, b]).float().mean().item()}
    for i, name in enumerate(ATTRS):
        out[f"{name}_acc"] = correct[:, i].float().mean().item()
    return out


def run(cfg: Config, out_dir: Path, verbose: bool = True) -> dict:
    """Train one network and write out_dir/<split>__<tag>__seed<seed>.json."""
    t0 = time.time()
    dev = device()
    set_seed(cfg.seed)
    images, labels = load_dataset(cfg.image_size, cfg.n_angles)
    idx = split_indices(labels, cfg.split_name, cfg.val_fraction, cfg.seed)
    sizes = describe_split(labels, idx)
    pair = TABLE_II[cfg.split_name]["pair"]
    images_u8, labels_t = torch.from_numpy(images).to(dev), torch.from_numpy(labels).to(dev)

    enc = build_encoding(cfg.encoding, cfg.d, cfg.codebook_seed, cfg.s_init, code=cfg.code, code_trials=cfg.code_trials,
                         attrs=SLOT_SETS[cfg.slots], arc=cfg.arc, proto_loss=cfg.proto_loss, slot_loss=cfg.slot_loss,
                         slot_lambda=cfg.slot_lambda)
    if getattr(enc, "d", cfg.d) != cfg.d:                                   # hadamard raised the length
        cfg = replace(cfg, d=enc.d)
    enc = enc.to(dev)
    model = resnet18(pretrained=False, num_classes=cfg.d, no_maxpool=False).to(dev)
    params = list(model.parameters()) + [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    if verbose:
        print(f"[{cfg.split_name} | {run_tag(cfg)} d={cfg.d} | seed {cfg.seed}] device={dev} train={sizes['n_train']} "
              f"val={sizes['n_val']} test={sizes['n_test']}", flush=True)

    history, best, best_state = [], {"val_full_acc": -1.0}, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, count = 0.0, 0
        for ix in _batches(idx["train"], cfg.batch_size, True, rng):
            opt.zero_grad()
            loss = enc.loss(model(_to_input(images_u8, ix)), labels_t[ix])
            loss.backward()
            opt.step()
            running += loss.item() * len(ix)
            count += len(ix)
        ev = {s: evaluate(model, enc, images_u8, labels_t, idx[s], pair, cfg.batch_size) for s in ("train", "val", "test")}
        record = {"epoch": epoch, "train_loss": running / count, "s": float(enc.s.item())}
        for s, m in ev.items():
            for k, v in m.items():
                record[f"{s}_{k}"] = v
        history.append(record)
        if ev["val"]["full_acc"] > best["val_full_acc"]:
            best = {"epoch": epoch, "val_full_acc": ev["val"]["full_acc"]}
            best_state = copy.deepcopy(model.state_dict()), copy.deepcopy(enc.state_dict())
        if verbose:
            print(f"  ep {epoch:03d} loss={record['train_loss']:.4f} | train full={ev['train']['full_acc']:.3f} "
                  f"| val full={ev['val']['full_acc']:.3f} | test pair={ev['test']['pair_acc']:.3f} "
                  f"({pair[0]}={ev['test'][pair[0] + '_acc']:.2f}, {pair[1]}={ev['test'][pair[1] + '_acc']:.2f})"
                  f"{'  *' if best.get('epoch') == epoch else ''}", flush=True)

    final = {s: evaluate(model, enc, images_u8, labels_t, idx[s], pair, cfg.batch_size) for s in ("train", "val", "test")}
    model.load_state_dict(best_state[0])
    enc.load_state_dict(best_state[1])
    at_best = {s: evaluate(model, enc, images_u8, labels_t, idx[s], pair, cfg.batch_size) for s in ("train", "val", "test")}
    summary = {"config": asdict(cfg), "device": str(dev), "seconds": time.time() - t0, "pair": list(pair), "tag": run_tag(cfg),
               "hersche_reported_pct": TABLE_II[cfg.split_name]["reported"].get(cfg.encoding),
               "code": getattr(enc, "code_diagnostics", None), "sizes": sizes, "best_epoch": best["epoch"],
               "at_best_val": at_best, "final": final, "history": history}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / result_name(cfg)).write_text(json.dumps(summary, indent=1))
    if verbose:
        print(f"  done in {summary['seconds']:.0f}s | best epoch {best['epoch']} | test pair acc "
              f"{100 * at_best['test']['pair_acc']:.1f}% at best validation, {100 * final['test']['pair_acc']:.1f}% at the end", flush=True)
    return summary


def result_name(cfg: Config) -> str:
    return f"{cfg.split_name}__{run_tag(cfg)}__seed{cfg.seed}.json"
