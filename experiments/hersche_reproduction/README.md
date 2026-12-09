# Hersche reproduction

Does a pipeline built from scratch reproduce Supplementary Table II of Hersche et al. (2023)? This is the baseline the
project extends: if their 0 % (multiplicative encoding) and their partial fix (multiplicative-additive encoding) do not
reproduce, nothing built on top can be compared with them.

## Setting

All 9600 single-object 2×2 RAVEN panels (5 types × 6 sizes × 10 colors × 4 positions × 8 angles, 160 × 160), drawn by a
port of the RAVEN renderer and fed as raw 0–255 values, as in their released loader. For each of the six attribute pairs
(A, B), a picture is used for training if A ∈ V_A or B ∈ V_B and held out otherwise, so the held-out pictures are exactly
the combinations never seen in training. `run.py` tags every setting with its source: the paper, their released code,
or my choice. The main choices of mine: the standard ResNet-18 first layer instead of their stride-1, no-max-pool
variant (16 times cheaper), 30 epochs, a validation set of 15 % of the training pictures, and the learning rates below.

| encoding | target | loss | decoding |
|---|---|---|---|
| multiplicative (their baseline) | one row of their codebook matrix per object, w = t_a ⊙ s_b ⊙ c_c ⊙ l_d | additive cross-entropy over all 1200 rows (their eq. 3) | the best row |
| multiplicative-additive (their fix) | w = Σ r_i ⊙ value_i with random ±1 roles (eq. 4) | cross-entropy on cosines for type and position; for size and color, (ρ_y − cos(u, x))² with ρ_i = 2i/(m−1) − 1 and one reference vector x (eq. 5 with Mettes et al., eq. 7) | per attribute; size and color as the value whose ρ is nearest cos(u, x) |

## Commands

```bash
python -m experiments.hersche_reproduction.run --out lr_probe --pairs position-color --epochs 10 --lr 0.001   # also 0.01, 0.1
python -m experiments.hersche_reproduction.run --out pretrained                                          # 12 runs
python -m experiments.hersche_reproduction.run --out scratch --no-pretrained --encodings mult_additive    # 6 runs
python -m experiments.hersche_reproduction.analyze
```

Without `--lr`, each encoding uses the rate chosen in `lr_probe` (multiplicative 0.001, multiplicative-additive 0.1).
`--stem paper` uses their first layer.

## Findings

Tables are in `RESULTS.md` (one seed per cell).

The multiplicative baseline reproduces exactly: 0 % held-out accuracy on every pair, with 100 % on the training
pictures. The multiplicative-additive fix reproduces only partly. With ImageNet weights, position-type comes out at
71.6 % against their 0.0 %. From scratch it falls to 14.1 %, and color-type (72.2 against 72.0) and size-type (0.0 against
0.0) then match their table. This suggests that their Note 1b network was not pretrained, although their Methods section
states pretraining for the end-to-end system. Position-color, position-size and color-size stay at two to four times
their values (59–73 % against 15–35 %), and I did not resolve why. Candidates are details of the hyperspherical loss that the
paper does not give (relative weighting, decoding), training length and the first layer.

With the multiplicative-additive encoding, position is decoded perfectly on held-out pictures in every run; the
failures are in shape, size and color.

## Limits

One seed per cell (the paper used 5). The learning-rate choice used the best validation accuracy over 10 epochs; by the
mean over epochs, 0.01 would have won for both encodings (see `RESULTS.md`), so the choice is not robust. The standard
first layer differs from theirs.
