"""KL break detection as the dashboard asks for it: one call, every curve and break.

The dashboard picks the analysis (global or local), the window r and whether the stocks
are analysed one by one or jointly. This module runs the matching detector of
kl_divergence or multivariate and returns the D(m) curves, the breaks and the level.
"""

from dataclasses import dataclass

import pandas as pd

from yule import kl_divergence, multivariate

JOINT = "Joint"


@dataclass
class BreakAnalysis:
    curves: pd.DataFrame  # D(m), one column per stock, or a single "Joint" column
    breaks: dict  # column name -> dates of the breaks
    level: float | None  # threshold of the local analysis, None for the global one


def kl_breaks(returns, analysis="local", r=60, joint=False):
    # Global analysis: one break per curve, m* = argmax D(m).
    # Local analysis: the peaks above the threshold, at least r days apart.
    if analysis not in ("global", "local"):
        raise ValueError(f"analysis is 'global' or 'local', not {analysis!r}")

    if joint:
        # The joint detector works on standardised returns (see multivariate.py)
        data = {JOINT: multivariate.standardise(returns)}
        curve_of = {
            "global": multivariate.global_divergence,
            "local": lambda x: multivariate.local_divergence(x, r),
        }[analysis]
        level = multivariate.threshold(r, returns.shape[1], "kl")
    else:
        data = {ticker: returns[ticker] for ticker in returns.columns}
        curve_of = {
            "global": kl_divergence.global_divergence,
            "local": lambda x: kl_divergence.local_divergence(x, r),
        }[analysis]
        level = kl_divergence.threshold(r)

    curves = {name: curve_of(values) for name, values in data.items()}
    if analysis == "global":
        breaks = {
            name: pd.DatetimeIndex([kl_divergence.best_break(c)])
            for name, c in curves.items()
        }
        level = None
    else:
        breaks = {
            name: kl_divergence.find_breaks(c, r, level=level)
            for name, c in curves.items()
        }
    return BreakAnalysis(pd.DataFrame(curves), breaks, level)
