# Four-attribute experiment: code families and ordered fillers

The project's first direct test. All four attributes are in a role-filler encoding, w = Σ_a r_a ⊙ f_a, with roles and
fillers taken from different code families (`common/codes.py`). Does the family change held-out accuracy on Hersche et
al.'s six splits? Two follow-ups came out of it. One asks what makes Hersche et al.'s own fix generalize (the arc
ablation). The other removes the dimension confound by encoding only type and position (`type_position_only`).

## Setting

Smaller than the Hersche reproduction, so that many arms fit: 96 × 96 RAVEN panels at RAVEN's first 4 angles (4800
pictures, scaled to [0, 1]), ResNet-18 from scratch, SGD lr 0.05, batch 64, 20 epochs, no gradient clipping, the same
six Table II splits. Validation moves one picture of some training labels to a validation set. Held-out accuracy is
reported at the best-validation epoch. The vectors are redrawn with every seed (codebook seed 1234 + seed). Details are in
`pipeline.py`.

| arm (`--arms`) | encoding |
|---|---|
| `random` | role-filler, i.i.d. ±1 roles and fillers (Hersche et al.'s kind of vector), cross-entropy on every attribute |
| `random_linear` | the same with the codewords of a random [512, 14] binary linear code (message = 2 role bits, then 3 + 3 + 4 + 2 value bits) |
| `linear_best` | the best of 200 random [512, 14] codes by minimum distance |
| `hadamard` | 14 rows of the Sylvester Hadamard matrix: exactly orthogonal, but this needs length 2^14 = 16384 |
| `l2` | `random` with the L2 unbinding loss λ‖q ⊙ r_a − f_a‖² instead of cross-entropy (λ = 1/512; it does not train at λ = 1) |
| `arc` | `random` with Hersche et al.'s ordinal heads for size and color (scalar target cosine with one reference vector) |
| `mult_additive` | Hersche et al.'s multiplicative-additive encoding, as in the Hersche reproduction |
| `*-protovector` | the stricter ordinal loss used before the paper's form was checked: squared distance to one prototype vector per value |
| `tp-random`, `tp-random_linear`, `tp-hadamard` | type and position only, k = 6 message bits, so all three fit at n = 512 |

## Commands

```bash
python -m experiments.four_attribute_codes.run --out ep20 --arms random random_linear linear_best hadamard l2 mult_additive mult_additive-protovector --seeds 0
python -m experiments.four_attribute_codes.run --out ep20 --arms random random_linear linear_best hadamard --pairs position-color position-type --seeds 1 2
python -m experiments.four_attribute_codes.run --out ep20 --arms arc arc-protovector --seeds 0 1 2
python -m experiments.four_attribute_codes.run --out ep60 --epochs 60 --arms mult_additive mult_additive-protovector arc-protovector --seeds 0
python -m experiments.four_attribute_codes.run --out ep60 --epochs 60 --arms arc --seeds 0 1 2
python -m experiments.four_attribute_codes.run --out type_position_only --arms tp-random tp-random_linear tp-hadamard --pairs position-type --seeds 0 1 2
python -m experiments.four_attribute_codes.analyze
```

## Findings

Tables are in `RESULTS.md`.

The code family made no detectable difference, because every family was near the floor. Mean held-out pair
accuracy over the six pairs (seed 0): random 3.6 %, random linear 3.8 %, best linear 2.9 %, Hadamard 8.1 %. The three
length-512 arms are indistinguishable, and Hadamard differs in dimension as well as in code. With seeds 1–2 on two pairs
the picture is the same. The L2 unbinding loss did worse (1.7 %).

What did matter was the geometry of the fillers for ordered attributes. Keeping the same random role-filler vectors and
replacing only the size and color fillers by Hersche et al.'s ordinal heads (`arc`) raised the mean from 3.6 % to 34.8 %
(3 seeds), as high as their full encoding (31.9 %). So the part of their fix that generalizes is that neighboring values of
an ordered attribute get similar targets. With quasi-orthogonal fillers, the targets for size 3 and size 4 are unrelated,
and nothing ties a value seen in some contexts to the same value in a new one. At 60 epochs all of these rise (arc 41.4 %,
their encoding 42.5 %), above Hersche et al.'s mean of 25.2 %. Shape does not benefit: position-type and size-type stay
near 0, except two arc seeds at 20 epochs (16.5 and 2.2 % on position-type).

Type and position only, all at n = 512: random 5.8 %, random linear 7.4 %, Hadamard 7.3 % (3 seeds each, spread up to 18
points within an arm). Exact orthogonality bought nothing here, but every arm was at the floor; the code comparison
(`../code_comparison`) shows the difference once the setting generalizes.

A note on the coding-theoretic guarantee: cross-terms at cosine at most 1 − 2 d_min / n guarantee that *decoding* is
correct when the output is near its target. They say nothing about whether training on some combinations puts the output
near the target on unseen ones, which is what failed here.

## Correction: two versions of the ordinal loss

Hersche et al.'s eq. (5), read with their source (Mettes et al., eq. 7), is a squared error between a scalar target
cosine ρ_y and cos(unbound output, one reference vector x), which leaves the perpendicular direction free. It was first
implemented as squared distance to one prototype vector per value, which fixes the whole direction. Both are selectable
(`proto_loss`), and runs with the stricter version carry the tag `-protovector`. At 20 epochs the stricter version gives
a higher mean (arc 39.2 against 34.8 %; their encoding 33.7 against 31.9 %), and at 60 epochs as well (50.8 and 49.6 against
41.4 and 42.5 %). Both versions beat Hersche et al.'s mean, so the stricter loss is not what made these numbers high.

## Limits

Mostly one seed per cell. The pictures are smaller and fewer than in Hersche et al.'s setting. The ordinal arms do not
fit their training pictures at 20 epochs (all four attributes right on about 35 % of them, against about 90 % for the
categorical arms), so their held-out numbers are not at convergence. Hadamard differs from the other families in
dimension (16384 against 512).
