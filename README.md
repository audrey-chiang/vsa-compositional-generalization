# Linear codes and compositional generalization in a VSA perception model

Code and results for the CSE 4001 independent study (Washington University in St. Louis, Fall 2026) described in the
accompanying semester report. The question is whether the code from which role and filler vectors are taken (Hadamard,
random linear, random ±1, ...) changes how well the vector-symbolic perception model of Hersche et al. (2023,
Supplementary Note 1b) recognises attribute combinations it never saw in training.

Everything here was rebuilt from scratch. The only outside code is Hersche et al.'s `nvsa` package, which supplies the
ResNet-18, their codebook generator and their cosine readout.

## Setup

Tested with Python 3.14, torch 2.14, numpy 2.5 and opencv-python-headless 5.0 on an Apple M2 Pro (MPS). CUDA and CPU
also work, but runs are bit-exact only on the same hardware and software (see "Reproducibility").

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/IBM/neuro-vector-symbolic-architectures
pip install --no-deps -e neuro-vector-symbolic-architectures     # its setup.py requires a broken 'pytorch' package
```

All commands are run from this folder, as modules: `python -m experiments.<name>.run ...` trains,
`python -m experiments.<name>.analyze` regenerates that experiment's `RESULTS.md` from the stored runs. The
RAVEN panels are rendered on first use and cached in `cache/` (a few seconds; safe to delete). The pretrained runs
download ImageNet weights for ResNet-18 once.

## Layout

```
common/                 shared by several experiments
  raven.py              RAVEN's attribute space; line-for-line port of the RAVEN renderer; the datasets
  hersche.py            the six splits of Hersche et al.'s Supplementary Table II and their reported numbers
  codes.py              role and filler vectors from binary linear codes (and random/basis controls)
  typepos.py            the type-position setting: data, split, vectors, the three losses, training loop, evaluation
  measures.py           measures on saved network outputs (failure diagnosis, slot penalty)
  stats.py              mean (sd), paired differences
experiments/            one folder per experiment: run.py, analyze.py, README.md, RESULTS.md, results/
check_reproduction.py   retrains the first epochs of stored runs and compares them number for number
```

The experiments, in the order of the report's sections. Each README gives the question, the setting, the commands that
produced the stored results, the findings and their limits.

| folder | question | report |
|---|---|---|
| `hersche_reproduction/` | Does a from-scratch pipeline reproduce Hersche et al.'s Table II? (four attributes, 160 px, 8 angles) | §3.1 |
| `four_attribute_codes/` | With all four attributes in a role-filler encoding, does the code family matter? What makes Hersche et al.'s fix generalize? | §3.2 |
| `poc_reproduction/` | Does the preliminary proof of concept (the PoC: random beat block-structured vectors, 52.5 vs 20.9 %) reproduce? | §3.3 |
| `loss_comparison/` | Type and position only, Hadamard vectors: which loss and data setting generalizes at all? | §3.4 |
| `code_comparison/` | In the setting that generalizes: Hadamard vs. basis vs. random ±1 vectors | §3.5 |
| `failure_diagnosis/` | Why are held-out pictures wrong: decoding, output format, or the learned features? | §3.6 |
| `confound_test/` | Is the failure caused by the split's confound (only two shapes ever seen at the tested positions)? | §3.7 |
| `slot_cube_penalty/` | Does a label-free penalty pushing each slot of the output towards a legal ±1 filler help? | §3.8 |

The type-position experiments (the last five) all use `common/typepos.py`; `code_comparison/results/hadamard` is the
baseline of the failure diagnosis, the confound test and the slot penalty.

## Main findings

- Hersche et al.'s multiplicative baseline reproduces exactly (0 % on every held-out pair). Their multiplicative-additive
  fix reproduces only partly: position-type 71.6 % against their 0.0 % with a pretrained network, 14.1 % from scratch.
- With all four attributes, random vectors, random linear codes, the best of 200 random linear codes and a Hadamard code
  are all near the floor (3–8 %). What made Hersche et al.'s fix generalize was ordered (hyperspherical) fillers for size
  and color, not the choice of vectors.
- The PoC's gap between random and block vectors does not reproduce (36.7 vs 35.3 % with a reconstruction of its loss).
  With unequal slot weights, the L2 unbinding loss has an optimum that the random arm cannot even decode for about a
  third (type weight 4) to two thirds (type weight 8) of the combinations.
- Type and position only: removing rotation and weighting the type term 4:1 lifts held-out accuracy from about 15 % to
  about 65 %. Cosine unbinding then beats L2 unbinding by 27 points and ties with cross-entropy.
- In that setting, exactly orthogonal vectors (Hadamard or basis) beat random ±1 by 11–18 points over 9 seeds, and the
  linear relations of the Hadamard code add nothing detectable on top of orthogonality.
- Held-out failures are weak blends, not confident wrong answers. They mostly come from the features learned before the
  last layer; decoding matters only for random vectors under the cosine loss.
- The split's confound (only two shapes are seen at the tested positions) is not supported as the cause. A post hoc
  reading suggests that shape accuracy rises with the number of positions at which each shape is seen.
- A penalty pushing each slot of the output towards a legal ±1 filler collapses position (held-out pair accuracy 65 →
  21–25 %, seen pair 100 → 33–39 %): the position part of the output ends at one legal point for nearly every picture.
  Held-out shape accuracy rises by 11–14 points, within two standard errors.

## Conventions

- One JSON file per run, never overwritten: the run scripts skip runs whose file exists, so an interrupted sweep is
  resumed by repeating its command. Delete a file to rerun it.
- The same seed gives the same initial network, split and batch order in every arm, so arms are compared seed by seed
  (paired differences with standard errors).
- Validation sets contain only seen combinations, so they saturate early and say nothing about generalization. The
  type-position experiments report held-out accuracy at the last epoch ("final"); the four-attribute, Hersche and PoC
  experiments report it at the best-validation epoch, as originally run. Both are stored in every run file.
- Held-out pair accuracy = both held-out attributes right; "full" = all four attributes right.

## Reproducibility

On the machine that produced the results, every run is bit-exact given its seed. `python check_reproduction.py`
retrains the first epochs of one stored run per experiment and compares every logged number (about 5 minutes);
`--full` adds two complete runs with saved network outputs (about 8 more minutes). On other hardware the numbers drift slightly but
conclusions should not change. Training on Apple's GPU pauses if the laptop sleeps, so long runs need the lid open and
power connected. Typical times on an M2 Pro: a 5-epoch type-position run 3.5 minutes, a 20-epoch four-attribute run
2 minutes (3 at length 16384), a 30-epoch Hersche run 18 minutes, a 30-epoch PoC run under a minute.

The `results/network_outputs` folders of `failure_diagnosis` (68 MB, 16 networks) and `slot_cube_penalty` (50 MB, 12
networks) hold saved outputs and features of trained networks; they can be regenerated with those experiments' `run.py`
(about an hour each).

## References

- M. Hersche, M. Zeqiri, L. Benini, A. Sebastian, A. Rahimi. A neuro-vector-symbolic architecture for solving Raven's
  progressive matrices. Nature Machine Intelligence 5, 363–375 (2023). Supplementary Notes 1a–1c.
- N. Raviv. Linear codes for hyperdimensional computing. arXiv:2403.03278 (2024).
- C. Zhang, F. Gao, B. Jia, Y. Zhu, S.-C. Zhu. RAVEN: a dataset for relational and analogical visual reasoning. CVPR 2019.
- P. Mettes, E. van der Pol, C. Snoek. Hyperspherical prototype networks. NeurIPS 2019.
