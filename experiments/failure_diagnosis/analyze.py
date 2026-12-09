"""Why do held-out pictures fail? Reads the outputs saved by run.py and writes two files:

    KEY_DATA.md   the most useful measures, grouped by the question each answers
    RESULTS.md    every measure

    python -m experiments.failure_diagnosis.analyze          # about a minute (the controls run 3 untrained networks on CPU)

The measures are defined in common/measures.py and explained in README.md.
"""

from __future__ import annotations

import statistics as st
from collections import defaultdict
from pathlib import Path

from common.measures import feature_controls, measure, target_cosines

from .run import OUTPUTS

HERE = Path(__file__).resolve().parent

ROWS = [("pair", "held-out pair accuracy, slot decoder (as reported)"), ("near_pair", "... nearest scene vector"),
        ("lsq_pair", "... least-squares decoder"), ("type", "held-out shape, slot decoder"), ("lsq_type", "held-out shape, least squares"),
        ("pos", "held-out position, slot decoder"), ("lsq_pos", "held-out position, least squares"),
        ("decoder_disagree", "slot decoder disagrees with nearest scene"),
        ("true_nearest_but_decoded_wrong", "nearest scene right, slot decoder wrong"),
        ("to_seen_shape", "wrong shapes that are triangle or pentagon"),
        ("span_seen", "output energy in span of the 9 vectors: seen"), ("span_heldout_right", "... held-out, decoded right"), ("span_wrong", "... held-out, shape wrong"),
        ("normal_of_right", "held-out right outputs inside the seen range"), ("normal_of_wrong", "held-out wrong outputs inside the seen range"),
        ("clean_wrong_top_.9", "wrong outputs with top shape cosine >= 0.9"),
        ("top_seen", "top shape cosine: seen"), ("top_right", "... held-out right"), ("top_wrong", "... held-out wrong"),
        ("second_wrong", "second shape cosine: held-out wrong"), ("true_shape_cos_wrong", "true shape cosine: held-out wrong"), ("pos_wrong", "top position cosine: held-out wrong"),
        ("pos_seen", "top position cosine: seen"),
        ("margin_seen", "median top - second shape cosine: seen"), ("margin_right", "... held-out right"), ("margin_wrong", "... held-out wrong"),
        ("wrong_margin_below_.1", "wrong outputs with margin below 0.1"),
        ("norm_seen", "mean output |q_i|: seen"), ("norm_wrong", "... held-out wrong"),
        ("small_sizes", "held-out pair accuracy, sizes 0-2"), ("large_sizes", "... sizes 3-5"),
        ("all_features", "shape classifier on features, trained on all combinations"), ("seen_features", "shape classifier on features, seen combinations only"),
        ("all_output", "shape classifier on output, trained on all combinations"), ("seen_output", "shape classifier on output, seen combinations only")]

# (key, label, kind): kind "pct" is shown as %, "cos" as a cosine
SECTIONS = [
    ("1. Shape vs position",
     "Accuracy on the 360 held-out pictures (square, hexagon, circle at positions 1 and 2), usual slot-wise decoder.",
     [("pair", "pair accuracy (shape and position both right)", "pct"), ("type", "shape accuracy", "pct"), ("pos", "position accuracy", "pct")]),
    ("2. Decoding accuracy",
     "If another decoder were right where the usual one is wrong, the information was in q and decoding lost it. "
     "Nearest scene tries all 20 scene vectors b_t + b_p; least squares first removes the overlap between non-orthogonal vectors.",
     [("pair", "pair accuracy, usual slot-wise decoder", "pct"), ("near_pair", "pair accuracy, nearest of the 20 scene vectors", "pct"),
      ("lsq_pair", "pair accuracy, least squares", "pct"), ("true_nearest_but_decoded_wrong", "nearest scene right but usual decoder wrong", "pct")]),
    ("3. Format of wrong outputs",
     "Cosine between q, unbound into the shape slot, and each of the 5 shape bound vectors (equivalently cos(q, b_shape,j)). "
     "\"Wrong\" means the shape is wrong. A clean wrong answer would look like a seen output with a different shape on top.",
     [("top_seen", "top shape cosine: seen", "cos"), ("top_right", "top shape cosine: held-out right", "cos"),
      ("top_wrong", "top shape cosine: held-out wrong", "cos"), ("second_wrong", "second shape cosine: held-out wrong", "cos"),
      ("true_shape_cos_wrong", "true shape cosine: held-out wrong", "cos"), ("pos_wrong", "top position cosine: held-out wrong", "cos"),
      ("clean_wrong_top_.9", "wrong outputs with top shape cosine >= 0.9", "pct"),
      ("margin_seen", "median margin (top minus second shape cosine): seen", "cos"), ("margin_right", "median margin: held-out right", "cos"),
      ("margin_wrong", "median margin: held-out wrong", "cos"), ("wrong_margin_below_.1", "wrong outputs with margin below 0.1", "pct"),
      ("to_seen_shape", "wrong shapes that are triangle or pentagon (uniform guessing: 50 %)", "pct")]),
    ("4. Is output still built from the code's vectors",
     "Share of squared length in the span of the 9 bound vectors: ||Pq||^2 / ||q||^2, with P the orthogonal projection onto their real "
     "span (q pinv(B) B). It is cos^2 of the angle between q and the span; a random direction gives 9/512 = 1.8 %. Components outside the "
     "span cannot change any decoder's answer. Target cosines: how close q is to what the loss trains it towards (see common/measures.py).",
     [("span_seen", "share in span: seen", "pct"), ("span_heldout_right", "share in span: held-out right", "pct"),
      ("span_wrong", "share in span: held-out wrong", "pct"),
      ("norm_seen", "mean |q_i|: seen", "cos"), ("norm_wrong", "mean |q_i|: held-out wrong", "cos"),
      ("target_weighted_seen", "cos with weighted target 1.6 b_t + 0.4 b_p: seen", "cos"),
      ("target_weighted_right", "... held-out right", "cos"), ("target_weighted_wrong", "... held-out wrong", "cos"),
      ("target_centred_seen", "cos with centred target (fit on seen): seen", "cos"),
      ("target_centred_right", "... held-out right", "cos"), ("target_centred_wrong", "... held-out wrong", "cos"),
      ("target_plain_seen", "cos with plain bundle b_t + b_p: seen", "cos"),
      ("target_plain_right", "... held-out right", "cos"), ("target_plain_wrong", "... held-out wrong", "cos")]),
    ("5. Is the failure in the image features?",
     "A new ridge shape classifier fit on the 512 features entering the last layer, using seen combinations only, tested on held-out "
     "pictures: a refitted last layer with no code at all. Controls are below.",
     [("seen_features", "shape classifier on features, seen combinations only", "pct"), ("type", "the network's own held-out shape accuracy", "pct")]),
]


def arm_name(code, loss):
    return f"{code}, {'CE' if loss == 'hersche_ce' else 'cosine'}"


def main():
    runs = defaultdict(dict)
    for p in sorted(OUTPUTS.glob("*.npz")):
        code, loss, seed = p.stem.split("__")
        runs[code, loss][int(seed[4:])] = {**measure(p), **target_cosines(p)}
    arms = sorted(runs)
    seeds = sorted(runs[arms[0]])
    controls = feature_controls()
    head = "| measure | " + " | ".join(arm_name(*a) for a in arms) + " |"

    # RESULTS.md: every measure
    L = ["# Failure diagnosis: all measures", "", "Generated by `analyze.py` from the outputs saved by `run.py`; the selection in "
         "`KEY_DATA.md` is easier to read. All values are %, computed on the 1200 distinct pictures (360 held out) of the "
         f"last-epoch network, 5 epochs, seeds {seeds}. Each cell gives the mean over seeds, then the per-seed values.", "",
         head, "|---|" + "---|" * len(arms)]
    for k, name in ROWS:
        cells = []
        for arm in arms:
            v = [100 * runs[arm][s][k] for s in sorted(runs[arm])]
            cells.append(f"**{st.fmean(v):.1f}** (" + " ".join(f"{x:.0f}" for x in v) + ")")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Controls for the shape classifiers", "", "| input | trained on all combinations | seen combinations only |", "|---|---|---|"]
    L += [f"| {k} | {100 * a:.1f} | {100 * b:.1f} |" for k, (a, b) in controls.items()]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")

    # KEY_DATA.md: the useful measures by question
    L = ["# Failure diagnosis: key data", "",
         "Generated by `analyze.py` from the networks saved by `run.py`; interpretation is in `README.md`, every measure in `RESULTS.md`. "
         f"{len(arms) * len(seeds)} networks: Hadamard and random ±1 codes, cross-entropy (CE) and cosine unbinding losses, seeds {seeds}; "
         "position-type split, n = 512, 5 epochs, unrotated, type weight 4, last-epoch networks. Each picture's output q was saved for all "
         f"1200 distinct pictures (360 held out). Each cell is the mean over the {len(seeds)} seeds, then the per-seed values in brackets. "
         "\"Seen\" means not held out and decoded correctly.", ""]
    for title, note, rows in SECTIONS:
        L += [f"## {title}", "", note, "", head, "|---|" + "---|" * len(arms)]
        for k, name, kind in rows:
            cells = []
            for arm in arms:
                v = [runs[arm][s][k] for s in seeds]
                if kind == "pct":
                    v = [100 * x for x in v]
                    cells.append(f"**{st.fmean(v):.1f} %** (" + " ".join(f"{x:.0f}" for x in v) + ")")
                else:
                    cells.append(f"**{st.fmean(v):.2f}** (" + " ".join(f"{x:.2f}" for x in v) + ")")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Controls for section 5 (same classifier; the version fit on all combinations reads 99-100 % from any input, so it shows nothing):", "",
          "| input | seen combinations only |", "|---|---|"]
    L += [f"| {k} | {100 * b:.1f} % |" for k, (_, b) in controls.items()]
    (HERE / "KEY_DATA.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
