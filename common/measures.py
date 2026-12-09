"""Measures on saved network outputs (the .npz files written by typepos.save_outputs), used by the failure diagnosis
and the slot penalty.

Each file holds, for one trained type-position network and one copy of each of the 1200 distinct labels:
    q          (1200, n)  the network's output
    features   (1200, 512) the input to its last layer
    labels     (1200, 4)  (type, size, color, pos)
    held_out   (1200,)    True for the 360 pictures of held-out combinations
    bound      (9, n)     the bound vectors b_type,0..4 = r_type f_type,j (rows 0-4), b_pos,0..3 (rows 5-8)

Since the roles are +-1, cos(q r_type, f_type,j) = cos(q, b_type,j): the slot decoder compares q with the bound vectors.
"Seen" below means a picture of a training combination that the network decodes correctly.
"""

from __future__ import annotations

import numpy as np


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def ridge_acc(Xtr, ytr, Xte, yte, k=5, lam=10.0):
    """Accuracy of a one-vs-rest ridge classifier (targets +-1, standardised inputs, penalty lam)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (np.eye(k)[ytr] * 2 - 1))
    return float(((B @ w).argmax(1) == yte).mean())


def measure(path) -> dict:
    """All per-network measures; the failure-diagnosis README defines each. Fractions are in [0, 1]."""
    z = np.load(path)
    q, features, labels, held, B = z["q"], z["features"], z["labels"], z["held_out"], z["bound"]
    t, size, color, p = labels.T
    Bt, Bp = B[:5], B[5:]
    ct, cp = unit(q) @ unit(Bt).T, unit(q) @ unit(Bp).T
    pt, pp = ct.argmax(1), cp.argmax(1)
    right = (pt == t) & (pp == p)

    # 1. slot decoder against the nearest of the 20 scene vectors
    V = unit((Bt[:, None] + Bp[None]).reshape(20, -1))
    near = (unit(q) @ V.T).argmax(1)
    nt, np_ = near // 4, near % 4
    agree = (nt == pt) & (np_ == pp)
    true_scene_nearest = (nt == t) & (np_ == p)

    # 2. shape of the output, against this network's correct seen outputs
    srt = np.sort(ct, 1)
    top, second = srt[:, -1], srt[:, -2]
    Binv = np.linalg.pinv(B)                                  # projection onto the span of the 9 bound vectors
    span = (((q @ Binv) @ B) ** 2).sum(1) / (q ** 2).sum(1)
    ref = ~held & right
    lo = lambda a: np.percentile(a[ref], 5)
    hi = lambda a: np.percentile(a[ref], 95)
    normal = (top >= lo(top)) & (second <= hi(second)) & (span >= lo(span))
    true_cos = ct[np.arange(len(t)), t]
    means = {(a, b): unit(q[ref & (t == a) & (p == b)].mean(0)) for a in range(5) for b in range(4)
             if (ref & (t == a) & (p == b)).any()}
    own = np.array([unit(q[i]) @ means[t[i], p[i]] for i in np.flatnonzero(ref)])
    like = np.array([unit(q[i]) @ means[pt[i], pp[i]] if (pt[i], pp[i]) in means else np.nan for i in range(len(q))])

    # 3. is the shape readable from the features / the output?
    half = (size + color) % 2 == 0
    probes = {}
    for name, X in (("features", features), ("output", q)):
        probes[f"all_{name}"] = ridge_acc(X[half], t[half], X[held & ~half], t[held & ~half])
        probes[f"seen_{name}"] = ridge_acc(X[~held], t[~held], X[held], t[held])
    f = lambda m: float(m.mean()) if m.size else float("nan")
    coef = q @ np.linalg.pinv(B)                              # least-squares coefficients: removes cross-talk between vectors
    lt, lp = coef[:, :5].argmax(1), coef[:, 5:].argmax(1)
    margin = top - second
    extra = {
        "near_pair": f(((nt == t) & (np_ == p))[held]), "lsq_pair": f(((lt == t) & (lp == p))[held]),
        "lsq_type": f((lt == t)[held]), "lsq_pos": f((lp == p)[held]),
        "margin_seen": float(np.median(margin[ref])), "margin_right": float(np.median(margin[held & right])) if (held & right).any() else float("nan"),
        "margin_wrong": float(np.median(margin[held & (pt != t)])) if (held & (pt != t)).any() else float("nan"),
        "wrong_margin_below_.1": f(margin[held & (pt != t)] < 0.1),
        "small_sizes": f(right[held & (size <= 2)]), "large_sizes": f(right[held & (size >= 3)]),
    }
    w = np.flatnonzero(held & (pt != t))
    # the shape cosines of wrong outputs: predicted shape, true shape, the other shape seen at this position
    fallback = {pred: other for pred, other in ((0, 2), (2, 0))}
    other = np.array([ct[i, fallback[pt[i]]] if pt[i] in fallback else np.nan for i in w]) if len(w) else np.array([])
    return {
        "pair": f(right[held]), "seen": f(right[~held]), "type": f(pt[held] == t[held]), "pos": f(pp[held] == p[held]),
        "n_shape_wrong": len(w) / held.sum(),
        "to_seen_shape": f(np.isin(pt[w], (0, 2))),
        "decoder_disagree": f(~agree[held]),
        "true_nearest_but_decoded_wrong": f((true_scene_nearest & ~right)[held]),
        "span_seen": f(span[ref]), "span_heldout_right": f(span[held & right]), "span_wrong": f(span[w]),
        "normal_of_right": f(normal[held & right]), "normal_of_wrong": f(normal[w]),
        "top_seen": f(top[ref]), "second_seen": f(second[ref]), "pos_seen": f(cp.max(1)[ref]),
        "top_right": f(top[held & right]), "second_right": f(second[held & right]),
        "top_wrong": f(top[w]), "second_wrong": f(second[w]), "pos_wrong": f(cp.max(1)[w]),
        "true_shape_cos_wrong": f(true_cos[w]), "other_seen_cos_wrong": float(np.nanmean(other)) if len(w) and np.isfinite(other).any() else float("nan"),
        "clean_wrong_top_.9": f(top[w] >= 0.9), "blend_wrong_second_.2": f(second[w] >= 0.2),
        "like_seen_own": float(own.mean()), "like_pred_mean_wrong": float(np.nanmean(like[w])) if len(w) else float("nan"),
        "norm_seen": f(np.abs(q[ref]).mean(1)), "norm_wrong": f(np.abs(q[w]).mean(1)), **probes, **extra,
    }


def target_cosines(path) -> dict:
    """Mean cosine between q and three candidate targets, on seen (correctly decoded), held-out right and held-out
    shape-wrong pictures. plain: b_t + b_p. weighted: 1.6 b_t + 0.4 b_p, the minimiser of the cosine loss with type weight 4.
    centred: a unit(b_t - mean shape vector) + b unit(b_p - mean position vector), a and b fit by least squares on seen
    pictures (so it is favoured on them); cross-entropy outputs follow this one."""
    z = np.load(path)
    q, labels, held, B = z["q"], z["labels"], z["held_out"], z["bound"]
    t, p = labels[:, 0], labels[:, 3]
    Bt, Bp = B[:5], B[5:]
    pt, pp = (unit(q) @ unit(Bt).T).argmax(1), (unit(q) @ unit(Bp).T).argmax(1)
    right = (pt == t) & (pp == p)
    ct, cp = unit(Bt[t] - Bt.mean(0)), unit(Bp[p] - Bp.mean(0))
    seen = ~held & right
    a = np.linalg.lstsq(np.stack([ct[seen].ravel(), cp[seen].ravel()], 1), unit(q)[seen].ravel(), rcond=None)[0]
    targets = {"plain": Bt[t] + Bp[p], "weighted": 1.6 * Bt[t] + 0.4 * Bp[p], "centred": a[0] * ct + a[1] * cp}
    groups = {"seen": seen, "right": held & right, "wrong": held & (pt != t)}
    nan = float("nan")
    return {f"target_{k}_{g}": float((unit(q[m]) * unit(v[m])).sum(1).mean()) if m.any() else nan
            for k, v in targets.items() for g, m in groups.items()}


def feature_controls() -> dict:
    """The two shape classifiers of `measure` (fit on all combinations; fit on seen combinations only) applied to raw
    pixels and to the features of untrained networks, on the same 1200 unrotated pictures. Returns
    {input: (all-combinations accuracy, seen-only accuracy)}."""
    import torch
    from nvsa.perception.resnet import resnet18

    from .typepos import POSITION_TYPE, load_panels
    images, labels = load_panels("zero")
    _, first = np.unique(labels, axis=0, return_index=True)
    X, (t, size, color, p) = torch.from_numpy(images[first].astype(np.float32))[:, None], labels[first].T
    held = np.array([(int(a), int(b)) in POSITION_TYPE for a, b in zip(t, p)])
    half = (size + color) % 2 == 0
    probe = lambda F: (ridge_acc(F[half], t[half], F[held & ~half], t[held & ~half]), ridge_acc(F[~held], t[~held], F[held], t[held]))
    out = {"raw pixels (downsampled to 20 x 20)": probe(torch.nn.functional.avg_pool2d(X, 8).flatten(1).numpy())}
    for s in range(3):
        torch.manual_seed(s)
        m, g = resnet18(pretrained=False, num_classes=512).eval(), []
        m.fc.register_forward_pre_hook(lambda _, a: g.append(a[0].detach()))
        with torch.no_grad():
            for i in range(0, len(X), 128):
                m(X[i:i + 128])
        out[f"untrained network, seed {s}"] = probe(torch.cat(g).numpy())
    return out
