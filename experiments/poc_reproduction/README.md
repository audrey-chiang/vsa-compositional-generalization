# PoC reproduction

The project started from a preliminary proof of concept (the PoC): with type and position only and two held-out
type-position combinations, quasi-orthogonal random vectors beat block-structured ones, 52.5 % against 20.9 % held-out
pair accuracy (12 runs each, standard deviations 24 and 23 points). This folder tries to reproduce it.

## Setting

Copied from the PoC's code where it was available (`run.py` lists each setting): held-out combinations (type 1,
position 1) and (type 4, position 2), one picture per label (918 / 162 / 120 training / validation / held-out pictures),
24-dimensional complex vectors with cube-root-of-unity entries, Hersche et al.'s ResNet-18 with 48 real outputs read as
24 complex numbers, Adam, batch 128, 30 epochs, type weight λ_type ∈ {4, 8} with λ_pos = 1. The two arms are
`random_fixed` (random phasor vectors) and `hadamard_q0`. Despite the name, `hadamard_q0` is random signs on disjoint
coordinate blocks (type on the first 12 coordinates, position on the last 12), not a Hadamard code. Its unbinding
cross-terms are exactly orthogonal to the fillers.

Three pieces of the PoC were not available and are reconstructed: its renderer (`render.py`; one filled gray shape on
black), two vector generators (`vsa.py`), and the body of its loss. From the call signature, the loss was most likely a
per-slot cosine cross-entropy (κ = 10) plus a reconstruction term and a magnitude term; `--loss slotwise` implements
that guess. `--loss unbinding` is the L2 unbinding loss of the project notes, and `--loss ce` the cross-entropy part alone.

## Commands

```bash
python -m experiments.poc_reproduction.run --loss unbinding --lr 5e-3 --out l2_lr5e-3
python -m experiments.poc_reproduction.run --loss ce --lr 5e-3 --lambda-types 4 --seeds 0 1 2 --out ce_lr5e-3
python -m experiments.poc_reproduction.run --loss slotwise --lr 5e-3 --arms hadamard_q0 --lambda-recons 2 --out slotwise_lr5e-3
python -m experiments.poc_reproduction.run --loss unbinding --lr 1e-3 --out l2_lr1e-3
python -m experiments.poc_reproduction.run --loss unbinding --lr 1e-3 --lambda-types 1 --out l2_lr1e-3_equal_weights
python -m experiments.poc_reproduction.run --loss ce --lr 1e-3 --out ce_lr1e-3
python -m experiments.poc_reproduction.run --loss slotwise --lr 1e-3 --out slotwise_lr1e-3     # the PoC's sweep, 24 runs
python -m experiments.poc_reproduction.analyze
```

The unbinding and ce losses have no reconstruction weight, so their sweeps replace the PoC's λ_recon ∈ {2, 3} axis by
seeds 3–5 (12 runs per arm in both cases).

## Findings

Tables are in `RESULTS.md`.

1. At the PoC's learning rate (5e-3) this network never fits the training pictures with any of the three losses
   (8–28 % training pair accuracy at the last epoch). At 1e-3 it fits them. Something in the PoC's unavailable network variant, renderer or
   data must tolerate the larger step.
2. With unequal slot weights, the L2 unbinding loss is minimised by the weighted average
   q* = (λ_t b_t + λ_p b_p)/(λ_t + λ_p). After unbinding with the position role, only λ_p/(λ_t + λ_p) of the signal is
   the position filler, and the rest is cross-talk from the type term. At n = 24 the random arm's cross-terms are large
   (cosines up to 0.36), and decoding q* itself fails in position on 5 of the 18 training combinations at λ_t = 4 and
   11 at λ_t = 8, with 2 more exact ties in each case. A network at the optimum would therefore get 61–72 % and 28–39 %
   of the training pictures right. The observed values at the last epoch (69.5 and 38.6 % on average) sit at the top of
   these ranges; single runs exceed them by up to 5 points (and the best-validation epochs average 72.8 and 44.0 %),
   since a trained network is not exactly at the optimum. The block arm has no ceiling. Incoherence mattered here, but for whether the loss's optimum is decodable at all, not for generalization.
   With equal weights the ceiling disappears, but held-out accuracy stays low (10.6 %).
3. With the reconstructed PoC loss at 1e-3, random scores 36.7 % (PoC 52.5) and block 35.3 % (PoC 20.9), with standard
   deviations of 23–29 points over 12 runs. Each arm is within about 1.5 standard errors of the PoC, but its 31.6-point
   gap between the arms does not reproduce: here it is 1.4 points.

## Limits

Three pieces are reconstructions. The PoC's result could not be pinned down further without its loss code. The
held-out set is 120 pictures of 2 combinations, so single runs swing widely (0–89 %).
