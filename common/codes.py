"""Role and filler vectors as codewords of binary linear codes (Raviv 2024, Sections II-III), and the controls.

Alphabet: F_2 is represented as {+1, -1} via bit -> (-1)^bit, so XOR becomes the entrywise product and binding and
unbinding by a +-1 role are exact (every +-1 vector is its own inverse).

Message layout. For the active attributes a_1, ..., a_m the k message bits are split into blocks

    [ roles : ceil(log2 m) bits (at least 1) | a_1 | a_2 | ... ]      with FILLER_BITS bits per attribute.

Role i is the codeword of the message with i in the role block and zeros elsewhere; filler v of attribute a is the
codeword of the message with v in block a and zeros elsewhere. The code is then the direct sum
K + F_a1 + ... + F_am of subcodes (Raviv 2024, Section III-A). After unbinding with r_i, a cross-term
r_i r_j f_j (i != j) has a nonzero role component, so it is a nonzero codeword outside F_i and lies at Hamming distance
at least d_min from every filler of slot i: its cosine with any filler is at most 1 - 2 d_min / n.
With all four attributes k = 2 + 3 + 3 + 4 + 2 = 14; with type and position only k = 1 + 3 + 2 = 6.

Families (make_code):
    random          i.i.d. uniform +-1 vectors, no code (Hersche et al.'s kind of vectors; the control).
    random_linear   a uniformly random full-rank generator matrix G in F_2^{k x n}.
    linear_best     the best of `trials` random generators by minimum distance.
    hadamard        the k bit-rows of the coordinate index, i.e. k rows of the Sylvester Hadamard matrix of order n
                    (the first-order Reed-Muller code without the all-ones row). Every nonzero codeword has weight
                    exactly n/2, so distinct codewords are exactly orthogonal and none are antipodal (keeping the
                    all-ones row would add complementary pairs with cosine -1). Needs n >= 2^k, so 16384 for k = 14;
                    with type and position only (k = 6) it fits at n = 512.
    basis           no role structure: roles are all-ones and the fillers, taken in order over the attributes, are
                    the characters (-1)^{bit i of t} for i = 0, 1, 2, ... Exactly orthogonal like `hadamard`, but the
                    messages are linearly independent, so no product relation holds among the bound vectors.
                    Needs n >= 2^(number of fillers): type and position only (9 fillers) at n = 512.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .raven import ATTRS, SIZES

FILLER_BITS = {"type": 3, "size": 3, "color": 4, "pos": 2}
FAMILIES = ("random", "random_linear", "linear_best", "hadamard", "basis")


def make_layout(attrs: tuple[str, ...]) -> tuple[dict[str, tuple[int, int]], int]:
    """Message blocks [roles | attr_1 | ...] for the active attributes. Returns ({block: (lo, hi)}, k)."""
    role_bits = max(1, int(np.ceil(np.log2(len(attrs)))))
    blocks = {"roles": (0, role_bits)}
    off = role_bits
    for a in attrs:
        blocks[a] = (off, off + FILLER_BITS[a])
        off += FILLER_BITS[a]
    return blocks, off


def _bits(value: int, width: int) -> np.ndarray:
    return np.array([(value >> i) & 1 for i in range(width)], dtype=np.uint8)


def _message(block: str, value: int, blocks, k: int) -> np.ndarray:
    m = np.zeros(k, dtype=np.uint8)
    lo, hi = blocks[block]
    m[lo:hi] = _bits(value, hi - lo)
    return m


def _rank_f2(G: np.ndarray) -> int:
    A = G.copy() % 2
    rank = 0
    rows, cols = A.shape
    for c in range(cols):
        pivot = next((r for r in range(rank, rows) if A[r, c]), None)
        if pivot is None:
            continue
        A[[rank, pivot]] = A[[pivot, rank]]
        for r in range(rows):
            if r != rank and A[r, c]:
                A[r] ^= A[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def min_distance(G: np.ndarray) -> int:
    """Minimum weight over all nonzero codewords, which for a linear code is its minimum distance."""
    k, n = G.shape
    msgs = ((np.arange(1, 2 ** k)[:, None] >> np.arange(k)) & 1).astype(np.uint8)
    weights = (msgs.astype(np.int64) @ G.astype(np.int64)) % 2
    return int(weights.sum(axis=1).min())


def random_generator(n: int, rng: np.random.Generator, k: int) -> np.ndarray:
    while True:
        G = rng.integers(0, 2, size=(k, n), dtype=np.uint8)
        if _rank_f2(G) == k:
            return G


def hadamard_generator(k: int, n: int | None = None) -> np.ndarray:
    """Row j is the j-th bit of the coordinate index, j < k. Any k <= log2(n) such rows span a subcode in which every
    nonzero codeword has weight exactly n/2. n defaults to 2^k, the smallest length that fits."""
    if n is None or n < 2 ** k:
        n = 2 ** k
    if n & (n - 1):
        raise ValueError(f"hadamard length must be a power of two, got {n}")
    idx = np.arange(n)
    return np.stack([((idx >> j) & 1).astype(np.uint8) for j in range(k)])


@dataclass
class CodeVectors:
    family: str
    d: int
    roles: torch.Tensor                      # (number of attributes, d), +-1, one role per active attribute
    fillers: dict[str, torch.Tensor]         # attribute -> (number of values, d), +-1
    generator: np.ndarray | None = None      # (k, d) over F_2; None for `random`
    attrs: tuple[str, ...] = ATTRS
    diagnostics: dict = field(default_factory=dict)


def _encode(G: np.ndarray, msgs: np.ndarray) -> torch.Tensor:
    bits = (msgs.astype(np.int64) @ G.astype(np.int64)) % 2
    return torch.from_numpy((1 - 2 * bits).astype(np.float32))


def _from_generator(family: str, G: np.ndarray, attrs: tuple[str, ...]) -> CodeVectors:
    blocks, k = make_layout(attrs)
    assert G.shape[0] == k
    roles = _encode(G, np.stack([_message("roles", i, blocks, k) for i in range(len(attrs))]))
    fillers = {a: _encode(G, np.stack([_message(a, v, blocks, k) for v in range(SIZES[a])])) for a in attrs}
    cv = CodeVectors(family, G.shape[1], roles, fillers, G, attrs)
    cv.diagnostics = diagnostics(cv, d_min=min_distance(G))
    return cv


def _basis(d: int, attrs: tuple[str, ...]) -> CodeVectors:
    m = sum(SIZES[a] for a in attrs)
    if d < 2 ** m:
        raise ValueError(f"basis needs n >= 2^{m}, got {d}")
    B = (1 - 2 * ((np.arange(d)[None, :] >> np.arange(m)[:, None]) & 1)).astype(np.float32)   # (m, d)
    offsets = np.cumsum([0] + [SIZES[a] for a in attrs])
    fillers = {a: torch.from_numpy(B[offsets[i]:offsets[i + 1]]) for i, a in enumerate(attrs)}
    roles = torch.from_numpy(np.ones((len(attrs), d), np.float32))
    G = hadamard_generator(m, d)
    cv = CodeVectors("basis", d, roles, fillers, G, attrs)
    cv.diagnostics = diagnostics(cv, d_min=min_distance(G))
    return cv


def make_code(family: str, d: int, seed: int, trials: int = 1, attrs: tuple[str, ...] = ATTRS) -> CodeVectors:
    """Roles and fillers of the given family for the active attributes. `seed` matters for random, random_linear and
    linear_best only; `trials` for linear_best only. For hadamard, d is raised to 2^k if it is smaller."""
    rng = np.random.default_rng(seed)
    _, k = make_layout(attrs)
    if family == "random":
        roles = torch.from_numpy((1 - 2 * rng.integers(0, 2, size=(len(attrs), d))).astype(np.float32))
        fillers = {a: torch.from_numpy((1 - 2 * rng.integers(0, 2, size=(SIZES[a], d))).astype(np.float32)) for a in attrs}
        cv = CodeVectors(family, d, roles, fillers, None, attrs)
        cv.diagnostics = diagnostics(cv, d_min=None)
        return cv
    if family == "random_linear":
        return _from_generator(family, random_generator(d, rng, k), attrs)
    if family == "linear_best":
        best, best_dmin = None, -1
        for _ in range(trials):
            G = random_generator(d, rng, k)
            dm = min_distance(G)
            if dm > best_dmin:
                best, best_dmin = G, dm
        cv = _from_generator(family, best, attrs)
        cv.diagnostics["trials"] = trials
        return cv
    if family == "hadamard":
        G = hadamard_generator(k, n=d)
        if d != G.shape[1]:
            print(f"NOTE: hadamard with k = {k} needs length >= 2^{k} = {2 ** k}; using d = {G.shape[1]} instead of {d}.")
        return _from_generator(family, G, attrs)
    if family == "basis":
        return _basis(d, attrs)
    raise ValueError(f"unknown code family {family!r}; choose from {FAMILIES}")


@torch.no_grad()
def diagnostics(cv: CodeVectors, d_min: int | None) -> dict:
    """Incoherence of the vectors: the largest |cosine| between distinct fillers of one attribute, and between an
    unbinding cross-term r_i r_j f (f a filler of attribute j != i) and a filler of attribute i."""
    n = cv.d
    out = {"family": cv.family, "n": n, "k": make_layout(cv.attrs)[1], "attrs": list(cv.attrs), "d_min": d_min,
           "d_min_over_n": (d_min / n) if d_min is not None else None,
           "cross_term_cos_bound": (1 - 2 * d_min / n) if d_min is not None else None}
    unit = lambda M: M / M.norm(dim=-1, keepdim=True)
    within = 0.0
    for Fm in cv.fillers.values():
        C = unit(Fm) @ unit(Fm).T
        C.fill_diagonal_(0)
        within = max(within, C.abs().max().item())
    out["max_within_slot_cos"] = within
    cross = 0.0
    for i, a in enumerate(cv.attrs):
        for j, b in enumerate(cv.attrs):
            if i != j:
                terms = cv.roles[i] * cv.roles[j] * cv.fillers[b]
                cross = max(cross, (unit(terms) @ unit(cv.fillers[a]).T).abs().max().item())
    out["max_cross_term_cos"] = cross
    return out
