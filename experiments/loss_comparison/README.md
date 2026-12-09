# Loss comparison: when does anything generalize?

Every code comparison up to this point was near the floor, and the PoC's numbers seemed to depend more on the loss and
optimizer than on the vectors. This experiment fixes the vectors (exactly orthogonal Hadamard), the pictures (RAVEN),
the network (ResNet-18) and the split (Hersche et al.'s position-type), encodes only type and position, and varies the
loss. The aims were to see whether training by unbinding generalizes better than Hersche et al.'s cross-entropy, and to
find a setting that generalizes well enough for a code comparison to be informative. Size and color were dropped
because their generalization is governed by the ordered-filler effect of the four-attribute experiment.

## Setting

`common/typepos.py`: 9600 RAVEN panels (160 × 160, raw 0–255 values), only type (5) and position (4) encoded and scored,
with size, gray level and angle as nuisance variation. The position-type split holds out squares, hexagons and circles at
positions 1 and 2 (6 of the 20 combinations, 2880 pictures); in those positions, training shows only triangles and
pentagons. The code is the [512, 6, 256] Hadamard code (6 rows of the 512 × 512 Sylvester matrix), and its 9 bound vectors
are mutually orthogonal. Training uses SGD with momentum 0.9 and weight decay 1e-4, batch 16, gradient clipping at 10 and
learning rate 0.01, from random initialisation unless marked pretrained. With u_a = q ⊙ r_a:

| loss | definition |
|---|---|
| cross-entropy (Hersche et al.'s) | Σ_a λ_a CE(s · cos(u_a, f_a,j), y_a), s trainable, initialised at 6 |
| L2 unbinding | Σ_a λ_a ‖u_a − f_a,y‖² / n |
| cosine unbinding | Σ_a λ_a (1 − cos(u_a, f_a,y)) |

A type weight w sets λ_type = 2w/(w+1) and λ_pos = 2/(w+1), so the weights always sum to 2. Decoding takes, per slot,
the filler with the largest cosine. Held-out pair accuracy is reported at the last epoch.

## Commands

Each setting is one folder of `results/`, in the order run; each changes one thing from an earlier one.

```bash
python -m experiments.loss_comparison.run lr_probe                    # rotated, w = 1, 10 epochs, lr 0.001 / 0.01 / 0.1
python -m experiments.loss_comparison.run rotated_tw1_ep15            # 5 seeds x 15 epochs
python -m experiments.loss_comparison.run rotated_tw1_ep5_pretrained  # ImageNet weights, 3 seeds x 5 epochs
python -m experiments.loss_comparison.run unrotated_tw1_ep7           # all panels drawn at angle 0
python -m experiments.loss_comparison.run rotated_tw4_ep5 rotated_tw8_ep5
python -m experiments.loss_comparison.run unrotated_tw4_ep5 unrotated_tw4_ep10    # adds cosine unbinding in ep10
python -m experiments.loss_comparison.analyze
```

"Unrotated" draws every panel at angle 0 (each label's 8 copies are then identical), which keeps the split, the set sizes
and the batch order unchanged.

## Findings

Tables are in `RESULTS.md`. Held-out pair accuracy, mean over seeds (%):

| pictures | type weight | seeds × epochs | cross-entropy | L2 unbinding | cosine unbinding |
|---|---|---|---|---|---|
| rotated | 1 | 5 × 15 | 14.4 | 4.1 | – |
| rotated, pretrained | 1 | 3 × 5 | 97.9 | 100 | – |
| unrotated | 1 | 5 × 7 | 27.0 | 32.8 | – |
| rotated | 4 | 5 × 5 | 12.4 | 22.9 | – |
| rotated | 8 | 5 × 5 | 14.1 | 0.0 | – |
| unrotated | 4 | 5 × 5 | 73.3 | 40.7 | – |
| unrotated | 4 | 7 × 10 | 66.7 | 40.4 | 67.4 |

Position transfers to held-out pictures essentially always; shape is the hard part. With an ImageNet-pretrained network
both losses generalize almost perfectly, so the problem is learning shape features independently of position from scratch.
Removing rotation helps a great deal, but it also cuts the number of distinct pictures by a factor of 8, so the two changes
are confounded. Weighting type four times above position helps a great deal once rotation is removed (cross-entropy from
27 to 67–73 %); with rotated pictures it helped only L2 unbinding. In the best setting (unrotated, w = 4), cosine
unbinding beat L2 unbinding by 27.0 ± 4.6 points on 7 of 7 seeds, the clearest loss effect of the semester, and the gain is
in position. Cross-entropy and cosine unbinding are equal within noise (9 seeds: 63.3 against 68.2 %, difference −5.0 ± 7.5),
and cosine has about half the seed-to-seed spread. Cosine unbinding reaches its plateau by about epoch 3; cross-entropy
is there after one epoch.

Why L2 behaves differently (report, Section 4): the L2 loss pins the output to one point, the weighted average
(λ_t b_t + λ_p b_p)/2 of the two bound vectors, which a tanh network has to hit exactly, while the cosine loss fixes only
the direction of λ_t b_t + λ_p b_p. This is consistent with the gain being in position, but was not tested further.

The learning-rate probe (rotated, w = 1, seed 0) ranked rates by the mean validation accuracy over 10 epochs:
cross-entropy prefers 0.001, L2 unbinding 0.1. 0.01 is the one rate at which both train comparably on validation
(94.1 and 96.5 %), so it was used for every loss.

## Limits

Five to nine seeds per cell, with seed-to-seed standard deviations of 6–19 points. One split. Rotation and the number of
distinct pictures change together. Validation contains only seen combinations, so these settings were chosen while
looking at held-out accuracy; the code comparison that follows fixes the setting before comparing codes.
