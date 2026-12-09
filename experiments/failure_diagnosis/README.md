# Failure diagnosis: what does a wrong held-out output look like?

In the code comparison, held-out errors are almost all in shape, and which held-out combinations fail changes from seed
to seed. This experiment asks where the failure happens. When a held-out picture is misclassified, does the network
produce the right scene and the decoder misread it, or does it produce the wrong thing? If the wrong thing, is it a clean
wrong codeword ("a circle read as a square") or something that is not a scene vector at all? And is the shape
information missing from the image features, or present in the features but lost in the last layer?

## Setting

The code comparison's setting, unchanged: position-type split, unrotated pictures, type weight 4, n = 512, 5 epochs,
lr 0.01. Two codes (Hadamard and random ±1), two losses (cross-entropy and cosine unbinding), seeds 0–3: 16 networks,
retrained with the same seeds as the stored code-comparison runs and therefore the same networks. All 16 reproduce the
stored held-out pair accuracy exactly (`run.py` checks this and prints `DIFFERS FROM STORED RUN` otherwise).

For each network and one copy of each of the 1200 distinct labels (360 of them held out), `run.py` saves the last-epoch
output q and the 512 features entering the last layer, together with the labels, a held-out mask and the 9 bound vectors
(`results/network_outputs/{code}__{loss}__seed{s}.npz`, 68 MB; format in `common/measures.py`). Unrotated pictures make
the 8 copies of a label identical, so one copy loses nothing.

## Commands

```bash
python -m experiments.failure_diagnosis.run        # 16 networks, about 4 min each
python -m experiments.failure_diagnosis.analyze    # about a minute; writes KEY_DATA.md and RESULTS.md
```

`KEY_DATA.md` has the main measures grouped by question, with per-seed values; `RESULTS.md` has every measure and the
controls for the feature classifiers.

## Measures

All measures are in `common/measures.py`. Since the roles are ±1, cos(q ⊙ r_type, f_type,j) = cos(q, b_type,j), so every
decoder works with the cosines between q and the 9 bound vectors. "Seen" means a picture of a training combination that
the network decodes correctly.

The three decoders are the usual slot-wise one (largest cosine per slot), the nearest of the 20 scene vectors
b_t + b_p, and least squares (the coefficients q B⁺, with B the 9 × n matrix of bound vectors, which removes cross-talk
between non-orthogonal vectors). The share in span is ‖Pq‖²/‖q‖² with P the orthogonal projection onto the real span of
the bound vectors, which is cos² of the angle between q and that span; a random direction gives 9/512 ≈ 1.8 %, and
components outside the span cannot change any decoder's answer. The margin is the top minus the second shape cosine.
"Inside the seen range" means top shape cosine and share in span at least their seen 5th percentiles and second shape
cosine at most its seen 95th percentile. The shape classifiers are one-vs-rest ridge regressions (penalty 10, standardised
inputs) on the features or on q; "seen combinations only" fits on the 14 training combinations and tests on the 6
held-out ones, which amounts to refitting the last layer without any code.

## Findings

Mean over 4 seeds, held-out pictures unless stated:

| measure | Hadamard, CE | Hadamard, cos | random, CE | random, cos |
|---|---|---|---|---|
| pair accuracy, slot-wise decoder | 71.7 | 70.0 | 56.7 | 47.6 |
| ... nearest of the 20 scene vectors | 71.7 | 70.0 | 56.5 | 54.2 |
| ... least squares | 71.7 | 70.0 | 56.5 | 55.3 |
| top shape cosine: seen | 0.70 | 0.98 | 0.70 | 0.98 |
| top shape cosine: held-out wrong | 0.27 | 0.66 | 0.27 | 0.69 |
| second shape cosine: held-out wrong | 0.14 | 0.49 | 0.14 | 0.47 |
| median margin: seen / held-out right / held-out wrong | 0.85 / 0.27 / 0.11 | 0.97 / 0.44 / 0.15 | 0.84 / 0.28 / 0.13 | 0.93 / 0.36 / 0.19 |
| share of ‖q‖² in span: seen / held-out wrong (%) | 97 / 92 | 99.7 / 95 | 97 / 90 | 99.6 / 95 |
| shape classifier on features, seen combinations only (%) | 80.7 | 73.4 | 69.9 | 66.0 |
| network's own held-out shape accuracy (%) | 71.7 | 70.6 | 56.8 | 58.5 |

Decoding is not the failure. For an orthogonal code, slot-wise decoding and nearest-scene decoding are the same function,
since all scene vectors have the same norm and cos(q, v_jk) is proportional to ⟨q, b_t,j⟩ + ⟨q, b_p,k⟩; the data agree (no
disagreements), so brute force over scenes cannot help there. For random vectors under cross-entropy, least squares
changes nothing. The exception is random vectors under the cosine loss: least squares raises pair accuracy from 47.6 to
55.3, entirely through position (89.1 → 96.9, shape 58.5 → 58.4), and the gain is on seeds 2 and 3 only (35 → 57, 56 → 68).
A likely reason, not tested separately: with type weight 4 the cosine-loss output is mostly shape (on seen pictures the top
shape cosine is 0.98 and the top position cosine 0.20), so cross-talk of 0.05–0.16 between random vectors is comparable to
the position signal. About a third of the Hadamard − random gap under cosine in these seeds (22.4 → 14.7 points) is this
decoding effect, and none of the gap under cross-entropy.

Wrong outputs are neither codewords nor off the code. They keep 90–95 % of their squared length in the 9-dimensional span
of the bound vectors, so the network is not emitting arbitrary vectors. But none is close to a valid scene vector: no wrong
output has a top shape cosine of 0.9, and no held-out output, right or wrong, falls inside the seen range. Under cosine
the wrong outputs are blends of two shapes with nearly equal weight (top 0.66–0.69, second 0.47–0.49). Under cross-entropy
they have a strong position part and a weak shape part (top position cosine 0.69–0.71, against 0.52 on seen pictures; top
shape 0.27). Right held-out outputs are weaker than seen ones too (median margin 0.27–0.44 against 0.84–0.97), so right and
wrong held-out outputs differ in degree, not in kind; 20–47 % of wrong outputs have a margin below 0.1, and their magnitude
also falls (mean |q_i| 0.23–0.27 against 0.37–0.60 on seen pictures). The network is producing an indecisive mixture inside
the code, not confidently naming the wrong shape. When it is wrong, the shape it names is usually one of the two shapes
seen at that position in training (triangle or pentagon): 98.5 and 95.8 % of wrong shapes under cross-entropy, 72 and 75 %
under cosine, where seeds range from 10 to 100 % (uniform guessing would give 50 %).

The failure is mostly in the image features. A shape classifier fit on the features of seen combinations only reaches
66–81 % on held-out pictures, only 3–13 points above the network's own shape accuracy. The
controls give 0 % from raw pixels (downsampled to 20 × 20) and 12–17 % from untrained networks, so training does create
shape features that partly transfer across positions, but not enough. A classifier fit on all 20 combinations (pictures with
size + color even, tested on held-out pictures with size + color odd) reads held-out shape at 99–100 % from any input,
including raw pixels, so that version is uninformative. The Hadamard arm stays ahead of random after refitting (by 11 points under cross-entropy and 7 under
cosine), which suggests the code acts on the features themselves; with 4 seeds this is tentative.

Held-out accuracy also depends on object size: pair accuracy for sizes 3–5 against sizes 0–2 is 89.0 / 54.3 (Hadamard,
cross-entropy), 79.9 / 60.1 (Hadamard, cosine), 72.1 / 41.4 (random, cross-entropy) and 49.4 / 45.8 (random, cosine).

Section 4 of `KEY_DATA.md` also compares q with three candidate targets. Seen outputs under cosine unbinding sit at the
loss's minimiser 1.6 b_t + 0.4 b_p (cosine 0.99–1.00); seen outputs under cross-entropy follow a centred target, a
combination of b_t and b_p with each slot's mean vector subtracted, fit on seen pictures (0.98), rather than the plain
bundle b_t + b_p (0.86).

## Limits

Four seeds per arm and one split. The ridge penalty was not tuned. The seen percentile ranges are narrow, so "outside the
seen range" is a low bar. Least-squares decoding was not used in training or in any other reported number. The measures
explain where the failure is, not why the features fail to transfer.
