# Slot penalty: pushing each slot towards a legal ±1 filler

The failure diagnosis found that wrong held-out outputs lie in the span of the code but between legal scenes. This
experiment adds a label-free penalty that pushes each slot of the output towards a legal ±1 filler and asks what that
does to held-out accuracy.

## Setting

For each slot a, the output is unbound with the role, projected onto the span of that slot's fillers, and penalised by
its angle to the nearest scaled ±1 vector:

    y_a = P_a (q ⊙ r_a)                         P_a = orthogonal projection onto span{f_a,j}
    d_a(q) = 1 − ‖y_a‖₁² / (n ‖y_a‖₂²)          = sin² of the angle between y_a and sign(y_a)
    L = L_cos + lam · mean over the batch of (d_type + d_pos) / 2

Only the loss changes. Everything else is the code comparison's Hadamard setting with cosine unbinding: n = 512,
position-type split, unrotated pictures, type weight 4, 5 epochs, lr 0.01. The lam = 0 arm is the code comparison's
Hadamard cosine-unbinding runs; its output measures come from the 4 failure-diagnosis networks (seeds 0–3). New:
lam = 0.25 and 1, seeds 0–5, 12 runs. Each run saves its last-epoch outputs in the failure-diagnosis format
(`results/network_outputs/lam{lam}__seed{s}.npz`, 50 MB).

Choices. A penalty towards {±1}^n on q itself would push towards the wrong set, since a scene vector b_t + b_p has
entries in {−2, 0, 2}. The projection removes the other slot's cross-term (exactly, for the Hadamard code), so a correct
scene vector gives y_t = f_t and y_p = f_p. d_a measures an angle, so each slot keeps its own scale: with type weight 4
the cosine loss is minimised by q ∝ 1.6 b_t + 0.4 b_p, where both d_a are 0, so the penalty does not conflict with the
type weight. The two slots are averaged with equal weight, so the penalty lies in [0, 1).

d_a is zero exactly at the ±1 vectors in the span of the slot's fillers. For the Hadamard code these include spurious
points: 18 legal shape points, of which 10 are ±fillers and 8 spurious, such as (−f_tri + f_sq + f_pent + f_hex)/2, and 16
legal position points, 8 of them spurious. Spurious points exist exactly when four of a slot's fillers multiply to the
all-ones vector (their messages are not a Sidon set; see the report's theory section). Here f_tri ⊙ f_sq ⊙ f_pent ⊙ f_hex = 1
and the four position fillers multiply to 1. `analyze.py` reports which kind of legal point each output is nearest to.

## Commands

```bash
python -m experiments.slot_cube_penalty.run        # 12 runs, about 4 min each
python -m experiments.slot_cube_penalty.analyze    # about a minute; writes RESULTS.md
```

`python check_reproduction.py --full` retrains lam = 0.25, seed 0 and compares its saved outputs and final accuracies with
the stored ones.

## Predictions, written before training

On the 4 saved baseline networks, d is already 0.001–0.006 (shape) and 0.006–0.020 (position) on seen pictures, against
0.19–0.32 (shape) on held-out ones. Held-out pictures never enter training, so the penalty acts only where it is already
nearly zero, and reaches held-out outputs only through the shared network.

1. lam = 0.25 and lam = 1: held-out pair and shape accuracy within about 2 standard errors of the baseline (paired over
   seeds 0–5; seed sd about 12 points, so differences under about 7 points are not resolved).
2. No collapse at lam = 1: seen pair accuracy stays near 100 %.
3. The penalty on held-out outputs falls little (by less than a third of its baseline value), and the median held-out
   shape margin changes by less than 0.1.
4. Wrong held-out outputs do not move towards spurious legal points: the share whose nearest legal point is spurious
   does not rise by more than about 10 points over the baseline.

A change in held-out shape accuracy beyond about 2 standard errors, or a collapse, would contradict these.

## Findings

Tables are in `RESULTS.md`. Accuracy (%), mean over seeds 0–5:

| lam | seen pair | seen shape | seen position | held-out pair | held-out shape | held-out position |
|---|---|---|---|---|---|---|
| 0 | 100 | 100 | 100 | 65.3 | 71.0 | 94.4 |
| 0.25 | 38.6 | 100 | 38.6 | 21.0 | 84.5 | 26.8 |
| 1 | 32.8 | 100 | 32.8 | 25.1 | 81.9 | 28.8 |

Position collapses at both weights, which was not predicted. Seen shape stays at 100 % in every run, so the whole drop in
seen accuracy is position: the network largely stops encoding position, on training pictures as well as held-out ones
(paired with the baseline, held-out position −67.6 and −65.6 points, lower on every seed). In every penalised network the
position part of the output sits at nearly the same legal point for all pictures: the commonest one is nearest for
74–100 % of the 1200 pictures, and for at least 99 % in 10 of the 12 networks. In 7 networks this point is a position
filler, in the other 5 a spurious point with cosine 1/2 to three position fillers. Seven networks decode the same position
for every picture; their seen pair accuracy, 14 % or 36 %, is just the share of seen pictures at that position (positions 1
and 2 each occur in 2 of the 14 seen combinations, positions 0 and 3 in 5 each). The two networks that keep most of the
position information (83 and 86 % seen pair) both sit at a spurious point, from which the decoder separates three
positions by small deviations. A likely reason that position is hit so hard, not tested separately: d_a is scale-invariant, so its
gradient grows like 1/‖y_a‖, and with type weight 4 the position part of the output is small (top position cosine 0.20
on seen pictures, falling to 0.11 and 0.09 under the penalty). The penalty then weighs on position several times more than
lam suggests.

Shape moves the other way, though not conclusively. Paired with the baseline, held-out shape accuracy is +13.6 points
(se 8.3, higher on 5 of 6 seeds) at lam 0.25 and +11.0 (se 8.7, 3 of 6) at lam 1, inside the predicted 2 standard errors.
Two other measures point the same way: the shape classifier fit on the features of seen combinations reads held-out shape
at 84 and 88 %, against 73 % at baseline, and wrong shapes are less often the two shapes seen at those positions (57 and
11 %, against 72 %). Correct held-out outputs become much more decisive (median shape margin 0.44 → 0.74 and 0.80), wrong
ones do not (0.15 → 0.12 and 0.14). Since the network also stopped encoding position, this experiment cannot say whether
the shape gain comes from the penalty on the shape slot or from no longer learning position. The second reading would fit
the diagnosis that the bottleneck is shape features tied to position, but it is post hoc.

Against the predictions: 1 fails for pair accuracy and holds for shape; 2 fails; 3 fails (the held-out penalty falls by 52
and 68 %, d_type alone by 41 and 49 %, and the median margin of correct held-out outputs rises by 0.30 and 0.36) except for
wrong outputs, whose median margin changes by less than 0.05; 4 holds (the share of wrong outputs nearest a spurious shape
point is 41 % at baseline, 41 and 26 % with the penalty).

## Limits and next steps

Six seeds per weight, one split, Hadamard and cosine unbinding only. Output measures for lam = 0 come from seeds 0–3.
The collapse is inferred from the final networks; per-epoch accuracies were not saved. Two follow-ups would separate the
effects: a version that does not collapse position (weight each slot's term by its loss weight, or multiply d_a by
‖y_a‖/‖q‖, which also tests the gradient explanation), and a version that penalises the shape slot only.
