"""Held-out sets for the confound test. Combinations are (type, pos).

BLOCK is the original position-type split: at positions 1 and 2 training shows only types 0 and 2.

    python -m experiments.confound_test.splits       # re-derive DISPERSED and print the statistics of each design

DISPERSED splits hold out the same number of combinations (6 of 20), so training sets are the same size, but as evenly as
possible: 2, 2, 1, 1 per position and 2, 1, 1, 1, 1 per type, so every position shows 3 or 4 types in training. Together
they hold out every BLOCK combination exactly once, one at position 1 and one at position 2 per split, so the same pictures
can be compared under both designs. They are fixed before any training: the lexicographically first triple that is
disjoint and whose doubly held-out types differ.

Mutual information does NOT separate the designs: I(type; pos) over training combinations is higher for DISPERSED than for
BLOCK. BLOCK's confound is local, so the measure used is the number of types seen at the tested position.
"""

from __future__ import annotations

import itertools

import numpy as np

BLOCK = tuple(sorted(itertools.product((1, 3, 4), (1, 2))))
ALL = tuple(itertools.product(range(5), range(4)))


def types_seen_at_position(held, pos) -> int:
    return 5 - sum(p == pos for _, p in held)


def positions_seen_for_type(held, typ) -> int:
    return 4 - sum(t == typ for t, _ in held)


def mutual_information(held) -> float:
    """I(type; pos) in bits, for a picture drawn uniformly from the training combinations."""
    m = np.ones((5, 4))
    for t, p in held:
        m[t, p] = 0
    m /= m.sum()
    a, b = m.sum(1, keepdims=True), m.sum(0, keepdims=True)
    return float((m[m > 0] * np.log2(m[m > 0] / (a @ b)[m > 0])).sum())


def even(held) -> bool:
    return (sorted(sum(t == v for t, _ in held) for v in range(5)) == [1, 1, 1, 1, 2]
            and sorted(sum(p == v for _, p in held) for v in range(4)) == [1, 1, 2, 2])


def doubled_type(held) -> int:
    return next(v for v in range(5) if sum(t == v for t, _ in held) == 2)


def search():
    others = [c for c in ALL if c not in BLOCK]
    pairs = (((1, 1), (3, 2)), ((3, 1), (4, 2)), ((4, 1), (1, 2)))                 # different type, different position
    options = [[s for s in itertools.combinations(others, 4) if even(p + s)] for p in pairs]
    for s0, s1, s2 in itertools.product(*options):
        if len(set(s0 + s1 + s2)) == 12:
            triple = tuple(tuple(sorted(p + s)) for p, s in zip(pairs, (s0, s1, s2)))
            if len({doubled_type(h) for h in triple}) == 3:
                return triple
    raise RuntimeError("no triple")


DISPERSED = (
    ((0, 0), (0, 1), (1, 1), (2, 0), (3, 2), (4, 3)),
    ((0, 2), (1, 0), (1, 3), (2, 1), (3, 1), (4, 2)),
    ((0, 3), (1, 2), (2, 2), (2, 3), (3, 0), (4, 1)),
)

# Fixed by hand, to separate two things BLOCK has together. For a BLOCK combination (t, p):
#   k = types seen at position p in training       (the position cue: low k means p says a lot about the type)
#   m = positions at which type t is seen in training   (exposure of the shape across positions)
# POSITION_CUE keeps k = 2 and raises m to 3; TYPE_CUE keeps m = 2 and raises k to 4.
POSITION_CUE = (
    ((1, 1), (3, 1), (4, 1), (0, 0), (2, 3), (0, 2)),
    ((1, 2), (3, 2), (4, 2), (2, 1), (2, 0), (0, 3)),
)
TYPE_CUE = (
    ((1, 1), (1, 2), (0, 0), (2, 3), (3, 0), (4, 3)),
    ((3, 1), (3, 2), (0, 3), (2, 0), (1, 0), (4, 3)),
    ((4, 1), (4, 2), (0, 0), (2, 3), (1, 3), (3, 0)),
)
DESIGNS = {"dispersed": DISPERSED, "position_cue": POSITION_CUE, "type_cue": TYPE_CUE}
SPLIT_SETS = {f"{d}{i}": h for d, sets in DESIGNS.items() for i, h in enumerate(sets)}


def cell(held, combo) -> tuple[int, int]:
    return types_seen_at_position(held, combo[1]), positions_seen_for_type(held, combo[0])


def check():
    for name, h in SPLIT_SETS.items():
        assert len(set(h)) == 6, name
    assert all(cell(BLOCK, c) == (2, 2) for c in BLOCK)
    for design, sets, want in (("dispersed", DISPERSED, None), ("position_cue", POSITION_CUE, (2, 3)), ("type_cue", TYPE_CUE, (4, 2))):
        tested = [c for h in sets for c in h if c in BLOCK]
        assert sorted(tested) == sorted(BLOCK), design                             # each BLOCK combination held out exactly once
        for h in sets:
            for c in h:
                if c in BLOCK:
                    k, m = cell(h, c)
                    assert (k, m) == want if want else (k >= 3 and m == 3), (design, c, k, m)


check()

if __name__ == "__main__":
    found = search()
    print(f"block {BLOCK}: I = {mutual_information(BLOCK):.4f} bits")
    for i, h in enumerate(found):
        print(f"dispersed{i} = {h}: I = {mutual_information(h):.4f} bits, "
              f"types seen at position {[types_seen_at_position(h, p) for p in range(4)]}, "
              f"positions seen for type {[positions_seen_for_type(h, t) for t in range(5)]}")
    print("matches DISPERSED constant:", found == DISPERSED)
