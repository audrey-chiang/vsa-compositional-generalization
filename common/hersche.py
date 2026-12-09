"""Hersche et al. (2023), Supplementary Note 1b: the compositional-generalization splits of Supplementary Table II.

For a pair of attributes (A, B) with value sets V_A, V_B, a picture is used for training if A in V_A or B in V_B, and
for testing if neither holds, so the test set consists of exactly the attribute combinations never seen in training.
`reported` holds the held-out accuracies (%) of their Table II for the multiplicative encoding and for their
multiplicative-additive fix.
"""

from __future__ import annotations

TABLE_II = {
    "position-color": {"pair": ("pos", "color"), "sets": {"pos": {0, 3}, "color": {0, 3, 6, 8}},
                       "reported": {"multiplicative": 0.0, "mult_additive": 34.8}},
    "position-type": {"pair": ("pos", "type"), "sets": {"pos": {0, 3}, "type": {0, 2}},
                      "reported": {"multiplicative": 0.0, "mult_additive": 0.0}},
    "position-size": {"pair": ("pos", "size"), "sets": {"pos": {0, 3}, "size": {1, 5}},
                      "reported": {"multiplicative": 0.0, "mult_additive": 15.1}},
    "color-size": {"pair": ("color", "size"), "sets": {"color": {0, 3, 6, 8}, "size": {1, 5}},
                   "reported": {"multiplicative": 0.0, "mult_additive": 29.3}},
    "color-type": {"pair": ("color", "type"), "sets": {"color": {0, 3, 6, 8}, "type": {0, 2}},
                   "reported": {"multiplicative": 0.0, "mult_additive": 72.0}},
    "size-type": {"pair": ("size", "type"), "sets": {"size": {1, 5}, "type": {0, 2}},
                  "reported": {"multiplicative": 0.0, "mult_additive": 0.0}},
}
PAIRS = tuple(TABLE_II)
