# Confound test: is the failure caused by the split?

In the position-type split, positions 1 and 2 show only triangles and pentagons during training, so the rule "position 1
means triangle or pentagon" fits all the training data. A natural hypothesis is that the network learns this shortcut and
that this, rather than anything about shape features, causes the held-out failure. This experiment varies only which six
combinations are held out and compares accuracy on the same pictures.

## Design

Everything except the split is the code comparison's Hadamard setting: n = 512, unrotated pictures, type weight 4,
5 epochs, lr 0.01, cross-entropy and cosine unbinding. Every split holds out 6 of the 20 type-position combinations, so
the training sets have the same size.

For a held-out combination (t, p), let k be the number of types seen at position p during training (the position cue: low
k means the position says a lot about the type) and m the number of positions at which type t is seen (the shape's exposure
across positions). The original split has k = m = 2 for all six of its combinations; spreading out the held-out set raises
both together, so `splits.py` builds designs that separate them:

| design | k | m | splits | runs per loss |
|---|---|---|---|---|
| original | 2 | 2 | 1 | 9 (the code comparison's Hadamard runs) |
| position cue kept | 2 | 3 | 2 (`position_cue0`, `1`) | 6 |
| type cue kept | 4 | 2 | 3 (`type_cue0`–`2`) | 9 |
| both removed | 3–4 | 3 | 3 (`dispersed0`–`2`) | 9 |

Within each design the splits together hold out every original combination exactly once, so accuracy is compared on the
6 original combinations, on the same pictures. The dispersed splits were fixed by a search before any training (the
lexicographically first suitable triple; `python -m experiments.confound_test.splits` re-derives them); the other two
designs were fixed by hand. 48 new runs: 8 splits, 2 losses, seeds 0–2.

Mutual information between type and position does not measure this confound: over training combinations it is 0.29 bits
for the original split and 0.48 bits for the dispersed ones. The original split's confound is local to positions 1 and 2.

## Commands

```bash
python -m experiments.confound_test.run        # 48 runs, about 3.5 min each
python -m experiments.confound_test.analyze    # writes RESULTS.md
```

Result files keep only the last-epoch summary and per-combination predictions, not the per-epoch history.

## Predictions, written before training

If the position cue causes the failure: accuracy rises with k (type cue kept and both removed are high) but not with m
(position cue kept stays near the original), and wrong answers favour shapes seen at the tested position beyond the
uniform-error rate only when k is low.

If exposure of the shape across positions causes it: accuracy rises with m but not with k.

If neither does: all four designs have similar accuracy, and the hypothesis is refuted for this range of k and m.

A difference counts as clear only if it exceeds about twice its standard error. With a seed sd near 19 (cross-entropy)
and 10 (cosine), effects below about 15 points may not be resolved.

## Findings

Tables are in `RESULTS.md`. Accuracy on the six original combinations, mean over runs (%):

| design | k | m | CE pair | CE shape | cos pair | cos shape |
|---|---|---|---|---|---|---|
| original | 2 | 2 | 63.7 | 65.3 | 66.4 | 73.9 |
| position cue kept | 2 | 3 | 63.5 | 64.2 | 51.8 | 86.0 |
| type cue kept | 4 | 2 | 49.5 | 49.5 | 58.0 | 58.0 |
| both removed | 3–4 | 3 | 83.0 | 83.0 | 64.9 | 95.8 |

The position-cue hypothesis is not supported. On pair accuracy, the measure fixed in advance, raising k changes little
(+2.7 points under cross-entropy, +2.3 under cosine, standard error 9–10), and no effect clears two standard errors,
including raising m (+16.6 and −3.9). Removing the cue on its own (type cue kept) did not help. The intervals are wide, so
a moderate effect of k is not excluded.

Added after seeing the results, and so to be confirmed: shape accuracy, the measure closest to the hypothesis, rises with m
rather than with k (m: +16.1 and +25.0; k: +1.5 and −3.1; standard error about 9; each effect averaged over the other
factor). What seems to matter is how many positions the network has seen a shape in, not how many shapes it has seen in a
position. Dispersing the held-out set raises shape accuracy from 65.3 to 83.0 (cross-entropy) and from 73.9 to 95.8
(cosine). The gain from m looks larger when k is also high, but that interaction is not resolved.

The cue does seem to decide which wrong answer appears. In the position-cue-kept splits (k = 2), every wrong shape was
one of the two shapes seen at that position, against 50 % for a uniform wrong answer; in the original split the rates are
93 % (cross-entropy) and 69 % (cosine).

Unexplained: under cosine, position accuracy on these combinations falls to 66–69 % when m = 3, mostly because true
positions 1 and 2 are decoded as position 3 (83 % of the position errors), and only in some splits (dispersed: 57, 100 and
50 %). This hides the shape gain in pair accuracy.

## Limits

The standard errors treat runs as independent, but splits within a design differ enormously: the type-cue-kept splits
give shape accuracies of 97, 33 and 18 % under cross-entropy and 88, 80 and 6 % under cosine (square, hexagon, circle), so
the real uncertainty is larger than the standard errors suggest. Each split has 3 seeds, k and m were varied only over
these splits, and k and m do not exhaust what changes between splits. Hadamard only.
