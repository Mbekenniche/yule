"""Change-point detection with the symmetric Kullback-Leibler divergence.

A Gaussian is fitted on the samples before and after a candidate date m, and the two
Gaussians are compared. Returns have a near-zero mean, so the divergence mostly reacts
to a change of variance: the breaks found are changes of volatility regime.

Run with: uv run python -m yule.kl_divergence
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from yule import config, dataset

# Local windows tried for the stability check, in trading days (about 1.5, 3 and 6
# months).
WINDOWS = (30, 60, 120)

# A peak is kept when its variance ratio is at least Z standard errors away from 1.
# For a window of r samples, the log of the variance ratio has a standard error of
# about 2 / sqrt(r) on Gaussian data, so the level shrinks as the window grows. A
# median + MAD level was tried first, but the curve is skewed and strongly
# autocorrelated, and that level kept peaks in plain white noise. Z = 6 keeps white
# noise clean (the maximum of the curve over 2500 samples stays below it) and leaves a
# handful of breaks on the stocks.
Z = 6

# Two peaks closer than the window are the same break: their windows overlap, so only
# the highest stays. find_breaks uses r as its default spacing, in trading days.

# The global curve is only computed for m between this share of T and 1 minus this
# share.
# A variance estimated on a few samples is noisy and a small block makes D explode, so
# without a margin the argmax lands on an edge, whatever the data. 10 % of T was enough
# to stop that on white noise with a known break.
GLOBAL_MARGIN = 0.1

# Two breaks of different windows are the same break when they are at most this many
# calendar days apart (a larger window moves the peak by a few weeks).
MATCH_DAYS = 45

# Known events, as (first day, last day), to compare the detected dates with.
EVENTS = {
    "Covid": (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-03-31")),
    "Credit Suisse takeover": (pd.Timestamp("2023-03-19"), pd.Timestamp("2023-03-19")),
}


def symmetric_kl(mean1, var1, mean2, var2):
    # KL(1||2) + KL(2||1) between two Gaussians. The log terms cancel:
    # D = (var1 + dm^2) / (2 var2) + (var2 + dm^2) / (2 var1) - 1
    mean1, var1, mean2, var2 = map(np.asarray, (mean1, var1, mean2, var2))
    shift2 = (mean1 - mean2) ** 2
    return (var1 + shift2) / (2 * var2) + (var2 + shift2) / (2 * var1) - 1


def block_stats(series):
    # Mean and variance (maximum likelihood, divided by n) of every block ending at a
    # given index, from the cumulative sums. The first n is the count of each block.
    total = np.concatenate([[0.0], np.cumsum(series)])
    total2 = np.concatenate([[0.0], np.cumsum(series**2)])

    def stats(start, end):
        # Samples start..end-1 (0-indexed, end excluded)
        n = end - start
        mean = (total[end] - total[start]) / n
        var = (total2[end] - total2[start]) / n - mean**2
        return mean, np.maximum(var, 0.0)

    return stats


def global_divergence(series, margin=GLOBAL_MARGIN):
    # D(m) between [1, m] and [m+1, T], for m from margin * T to (1 - margin) * T.
    values = np.asarray(series, dtype=float)
    size = len(values)
    margin = max(int(margin * size), 2)
    if size < 2 * margin:
        raise ValueError(f"Need at least {2 * margin} samples, got {size}")
    stats = block_stats(values)
    m = np.arange(margin, size - margin + 1)
    mean1, var1 = stats(0, m)
    mean2, var2 = stats(m, size)
    d = symmetric_kl(mean1, var1, mean2, var2)
    return pd.Series(d, index=_index(series, m))


def local_divergence(series, r):
    # D(m) between the r samples ending at m and the r samples starting at m+1,
    # only where r + 1 <= m <= T - r (m is 1-indexed, as in the course).
    values = np.asarray(series, dtype=float)
    size = len(values)
    if r < 2:
        raise ValueError(f"The window needs at least 2 samples, got r={r}")
    if size < 2 * r + 1:
        raise ValueError(f"Need at least {2 * r + 1} samples for r={r}, got {size}")
    stats = block_stats(values)
    m = np.arange(r + 1, size - r + 1)
    mean1, var1 = stats(m - r, m)
    mean2, var2 = stats(m, m + r)
    d = symmetric_kl(mean1, var1, mean2, var2)
    return pd.Series(d, index=_index(series, m))


def _index(series, m):
    # m is 1-indexed: the break falls after sample m, that is at position m - 1.
    if isinstance(series, pd.Series):
        return series.index[m - 1]
    return m


def best_break(curve):
    # m* = argmax D(m)
    return curve.idxmax()


def threshold(r, z=Z):
    # D for a variance ratio rho with equal means is
    # (rho + 1/rho) / 2 - 1 = cosh(ln rho) - 1.
    # Asking ln rho >= z * 2 / sqrt(r) gives the level on D.
    return np.cosh(2 * z / np.sqrt(r)) - 1


def find_breaks(curve, r, level=None, min_spacing=None):
    # Peaks of the local curve above the level, at least min_spacing (default r) samples
    # apart: find_peaks keeps the highest of two peaks that are too close.
    if level is None:
        level = threshold(r)
    if min_spacing is None:
        min_spacing = r
    peaks, _ = find_peaks(curve.to_numpy(), height=level, distance=min_spacing)
    return curve.index[peaks]


def stable_breaks(breaks_by_r, match_days=MATCH_DAYS):
    # Group the breaks of all windows: dates less than match_days apart (chained from
    # one to the next) are the same break. Returns a list of (first date, last date,
    # windows) where windows is the set of r that found it. A break found by every r is
    # stable.
    found = sorted((date, r) for r, dates in breaks_by_r.items() for date in dates)
    groups = []
    for date, r in found:
        if groups and (date - groups[-1][1]).days <= match_days:
            groups[-1][1] = date
            groups[-1][2].add(r)
        else:
            groups.append([date, date, {r}])
    return [tuple(group) for group in groups]


def distance_to_event(breaks, event):
    # Signed distance in calendar days from the event to the nearest break: 0 when a
    # break falls inside the event, negative when the break comes before it.
    start, end = event
    best = None
    for date in breaks:
        if start <= date <= end:
            gap = 0
        elif date < start:
            gap = (date - start).days
        else:
            gap = (date - end).days
        if best is None or abs(gap) < abs(best):
            best = gap
    return best


def main():
    returns, _, _ = dataset.build_dataset()
    for ticker, name in config.TICKERS.items():
        x = returns[ticker]
        print(name)
        m_star = best_break(global_divergence(x))
        print(f"  global argmax D(m): {m_star.date()}")

        breaks_by_r = {r: find_breaks(local_divergence(x, r), r) for r in WINDOWS}
        for r, breaks in breaks_by_r.items():
            print(f"  r={r:<4}" + " ".join(str(d.date()) for d in breaks))

        print("  Stable breaks (window sizes that found them):")
        for first, last, windows in stable_breaks(breaks_by_r):
            if len(windows) == len(WINDOWS):
                span = (
                    str(first.date())
                    if first == last
                    else f"{first.date()} .. {last.date()}"
                )
                print(f"    {span}")

        for event_name, event in EVENTS.items():
            gaps = ", ".join(
                f"r={r}: {distance_to_event(breaks_by_r[r], event):+d} d"
                for r in WINDOWS
                if len(breaks_by_r[r])
            )
            print(f"  {event_name}: {gaps}")
        print()


if __name__ == "__main__":
    main()
