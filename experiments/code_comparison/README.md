# Code comparison where the setting generalizes

The project's question, asked in the setting found by the loss comparison (unrotated, type weight 4, 5 epochs), where
held-out accuracy is well above the floor. Three arms differ only in the nine bound vectors b_a,j = r_a ⊙ f_a,j, which are
all that the losses and decoders see:

| code | vectors | orthogonality | linear relations among the 9 bound vectors |
|---|---|---|---|
| `hadamard` | 6 rows of the 512 × 512 Sylvester matrix: the [512, 6, 256] code, message [role 1 bit, type 3, position 2] | exact | three: f_triangle is all-ones, f_hexagon = f_square ⊙ f_pentagon, the four position vectors multiply to all-ones |
| `basis` | the characters (−1)^{t_i} of F_2^9 at the 9 standard basis vectors (roles all-ones) | exact | none |
| `random` | i.i.d. uniform ±1, drawn per seed (equivalent to a random [512, 9] linear code) | about ±1/√512 ≈ 0.044, largest 0.16 | none |

Hadamard against basis isolates the linear relations at an identical (identity) Gram matrix; basis against random
isolates exact against approximate orthogonality at identical message structure. Losses: cross-entropy and cosine
unbinding. Seeds 0–8; the same seed gives the same initial network, split and batch order under every code.

## Commands

```bash
python -m experiments.code_comparison.run          # 3 codes x 2 losses x 9 seeds, about 3.5 min each
python -m experiments.code_comparison.analyze
```

## Findings

Tables are in `RESULTS.md`. Held-out pair accuracy, mean (sd) over 9 seeds:

| loss | Hadamard | basis | random ±1 |
|---|---|---|---|
| cross-entropy | 63.7 (17.4) | 59.6 (13.8) | 45.6 (17.7) |
| cosine unbinding | 66.4 (12.3) | 71.2 (12.4) | 55.2 (11.2) |

Paired differences, mean (standard error), seeds on which the first arm is higher:

| loss | Hadamard − random | Hadamard − basis | basis − random |
|---|---|---|---|
| cross-entropy | +18.1 (7.7), 7/9 | +4.1 (9.8), 4/9 | +14.0 (8.7), 6/9 |
| cosine unbinding | +11.2 (5.1), 6/9 | −4.8 (5.8), 4/9 | +16.0 (5.8), 7/9 |

Under both losses the two exactly orthogonal arms beat random ±1 by roughly 11–18 points (1.6 to 2.8 standard errors),
and Hadamard and basis are indistinguishable. In this regime orthogonal beats quasi-orthogonal, and the linear relations
of the Hadamard code add nothing detectable on top of orthogonality. The difference is in shape, not position.

Two cautions. With 5 seeds, the cross-entropy runs showed Hadamard well above both basis and random, which suggested an
effect of the relations; that pattern belonged to seeds 0–4 and reversed on seeds 5–8. And this result runs opposite to
the PoC's preliminary finding, but the setups differ in nearly every respect (dimension, alphabet, split, data, optimizer),
so it does not refute the PoC.

## Limits

Seed-to-seed standard deviations are 11–18 points, so effects of about 5 points cannot be resolved with 9 seeds. Only
nine vectors are needed, and nine exactly orthogonal ±1 vectors fit easily at n = 512, so the random arm is a deliberately
handicapped control: this shows that cross-talk of size 1/√n costs accuracy here, not that a structured code beats the best
unstructured choice. Part of the gap under the cosine loss is a decoding effect (see `../failure_diagnosis`). One split,
one dimension, 5 epochs.
