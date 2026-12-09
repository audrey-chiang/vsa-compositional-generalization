"""Small summary statistics used by the analysis scripts. Standard deviations are sample standard deviations (n - 1)."""

from __future__ import annotations

import statistics as st


def mean_sd(xs, digits: int = 1) -> str:
    """'mean (sd)', or just the mean for a single value, or '–' for none."""
    xs = list(xs)
    if not xs:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{st.fmean(xs):.{digits}f} ({st.stdev(xs):.{digits}f})"


def mean_se(xs) -> tuple[float, float]:
    xs = list(xs)
    return st.fmean(xs), (st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan"))


def paired(a: dict, b: dict) -> str:
    """Paired difference a - b over the keys (seeds) the two dicts share: 'mean (se), first higher on w of n'."""
    common = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in common]
    if len(d) < 2:
        return "–"
    m, se = mean_se(d)
    return f"{m:+.1f} ({se:.1f}), {sum(x > 0 for x in d)}/{len(d)}"
