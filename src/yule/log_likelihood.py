"""Change-point detection with the Gaussian log-likelihood.

A segment is modelled by a Gaussian whose mean and variance are the maximum-likelihood
estimates of the segment (covariance in 1/N). Its log-likelihood is then
L = -n/2 * (ln(2 pi var) + 1). A change at m splits the series in two segments, each
with its own Gaussian. As with the KL divergence, returns have a near-zero mean, so the
breaks found are mostly changes of volatility regime.

Run with: uv run python -m yule.log_likelihood
"""

import numpy as np
import pandas as pd

from yule import config, dataset
from yule.kl_divergence import (
    EVENTS,
    GLOBAL_MARGIN,
    MATCH_DAYS,
    WINDOWS,
    Z,
    _index,
    best_break,
    block_stats,
    distance_to_event,
    find_breaks,
    global_divergence,
    local_divergence,
    stable_breaks,
)


def segment_loglik(n, var):
    # Log-likelihood of n samples of a Gaussian with the ML mean and variance:
    # sum of -(ln(2 pi var) + (x - mean)^2 / var) / 2, and the second term sums to
    # n / 2.
    # A constant segment has var = 0: floor it, or the log-likelihood is infinite.
    var = np.maximum(var, np.finfo(float).tiny)
    return -n / 2 * (np.log(2 * np.pi * var) + 1)


def global_loglik(series, margin=GLOBAL_MARGIN):
    # L[m] = L[1, m] + L[m+1, T], for m from margin * T to (1 - margin) * T.
    # The margin is the one of the KL detector: the likelihood of a block of a few
    # samples grows without bound when its variance gets small, so the argmax would
    # land on an edge.
    values = np.asarray(series, dtype=float)
    size = len(values)
    margin = max(int(margin * size), 2)
    if size < 2 * margin:
        raise ValueError(f"Need at least {2 * margin} samples, got {size}")
    stats = block_stats(values)
    m = np.arange(margin, size - margin + 1)
    _, var1 = stats(0, m)
    _, var2 = stats(m, size)
    loglik = segment_loglik(m, var1) + segment_loglik(size - m, var2)
    return pd.Series(loglik, index=_index(series, m))


def local_llr(series, p):
    # Local analysis: p samples on each side of m, for p + 1 <= m <= T - p.
    # The raw log-likelihood of a window depends on the level of the volatility in it,
    # so it cannot be compared from one m to the next. What can be compared is the gain
    # of a change at m: the log-likelihood of the two halves minus the one of the whole
    # window of 2p samples, assumed without change. It is never negative.
    values = np.asarray(series, dtype=float)
    size = len(values)
    if p < 2:
        raise ValueError(f"The window needs at least 2 samples, got p={p}")
    if size < 2 * p + 1:
        raise ValueError(f"Need at least {2 * p + 1} samples for p={p}, got {size}")
    stats = block_stats(values)
    m = np.arange(p + 1, size - p + 1)
    _, var1 = stats(m - p, m)
    _, var2 = stats(m, m + p)
    _, var_all = stats(m - p, m + p)
    split = segment_loglik(p, var1) + segment_loglik(p, var2)
    whole = segment_loglik(2 * p, var_all)
    return pd.Series(split - whole, index=_index(series, m))


def threshold(p, z=Z):
    # Same criterion as the KL detector: a variance ratio at least z standard errors
    # away from 1, that is ln(ratio) = 2 z / sqrt(p). With equal means and variances
    # v1, v2 the gain is p * ln((v1 + v2) / (2 sqrt(v1 v2))), which is
    # p * ln cosh(ln(ratio) / 2). The level is then p * ln cosh(z / sqrt(p)), which
    # tends to z^2 / 2 for a large p.
    return p * np.log(np.cosh(z / np.sqrt(p)))


def detect(series, p):
    return find_breaks(local_llr(series, p), p, level=threshold(p))


def compare_dates(kl_dates, ll_dates, match_days=MATCH_DAYS):
    # Pair each KL break with the nearest LL break at most match_days away.
    # Returns (pairs, only KL, only LL): a pair is (KL date, LL date).
    pairs = []
    unmatched_ll = list(ll_dates)
    only_kl = []
    for date in kl_dates:
        gaps = [abs((date - other).days) for other in unmatched_ll]
        if gaps and min(gaps) <= match_days:
            other = unmatched_ll.pop(int(np.argmin(gaps)))
            pairs.append((date, other))
        else:
            only_kl.append(date)
    return pairs, only_kl, unmatched_ll


def main():
    returns, _, _ = dataset.build_dataset()
    for ticker, name in config.TICKERS.items():
        x = returns[ticker]
        print(name)
        ll_global = best_break(global_loglik(x))
        kl_global = best_break(global_divergence(x))
        print(
            f"  global argmax: log-likelihood {ll_global.date()}, KL {kl_global.date()}"
        )

        ll_by_p = {p: detect(x, p) for p in WINDOWS}
        for p in WINDOWS:
            kl = find_breaks(local_divergence(x, p), p)
            pairs, only_kl, only_ll = compare_dates(kl, ll_by_p[p])
            print(f"  p={p}")
            for kl_date, ll_date in pairs:
                print(f"    KL {kl_date.date()}   LL {ll_date.date()}")
            for date in only_kl:
                print(f"    KL {date.date()}   LL -")
            for date in only_ll:
                print(f"    KL -            LL {date.date()}")

        print("  Stable log-likelihood breaks:")
        for first, last, windows in stable_breaks(ll_by_p):
            if len(windows) == len(WINDOWS):
                span = (
                    str(first.date())
                    if first == last
                    else f"{first.date()} .. {last.date()}"
                )
                print(f"    {span}")
        for event_name, event in EVENTS.items():
            gaps = ", ".join(
                f"p={p}: {distance_to_event(ll_by_p[p], event):+d} d"
                for p in WINDOWS
                if len(ll_by_p[p])
            )
            print(f"  {event_name}: {gaps}")
        print()


if __name__ == "__main__":
    main()
