"""Change-point detection on the joint vector of the K returns.

Same detectors as the univariate ones (symmetric KL divergence and Gaussian
log-likelihood), with a K-dimensional Gaussian on each side of the candidate date m.
Both volatilities and correlations can change, which a stock-by-stock analysis cannot
see. The fusion baseline keeps the stock-by-stock detections and aggregates their dates.

Run with: uv run python -m yule.multivariate
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

from yule import config, dataset, kl_divergence, log_likelihood
from yule.kl_divergence import EVENTS, GLOBAL_MARGIN, MATCH_DAYS, WINDOWS, Z

# Added to every covariance matrix: Sigma + EPS * I. The returns are standardised, so
# the variances are about 1 and 1e-6 changes nothing in practice. It only matters when a
# window gives a (nearly) singular matrix, for instance two stocks moving as one, where
# the inverse and the determinant would blow up.
EPS = 1e-6

# A break farther than this from an event (calendar days) is not attributed to it.
EVENT_TOLERANCE = 90


def standardise(returns):
    # Zero mean and unit variance for every column, over the whole sample.
    return (returns - returns.mean()) / returns.std()


def block_stats(values):
    # Mean (n, K) and covariance (n, K, K) of the blocks [start, end), from cumulative
    # sums of x and of x x^T. Covariance in 1/N (maximum likelihood), as in 1D.
    size, k = values.shape
    total = np.vstack([np.zeros((1, k)), np.cumsum(values, axis=0)])
    outer = np.einsum("ti,tj->tij", values, values)
    total2 = np.concatenate([np.zeros((1, k, k)), np.cumsum(outer, axis=0)])

    def stats(start, end, eps=EPS):
        start, end = np.broadcast_arrays(start, end)
        n = end - start
        # A covariance estimated on r <= K points is singular
        if n.min() <= k:
            raise ValueError(f"Blocks need more than K={k} samples, got {n.min()}")
        mean = (total[end] - total[start]) / n[:, None]
        cov = (total2[end] - total2[start]) / n[:, None, None]
        cov = cov - mean[:, :, None] * mean[:, None, :]
        cov = (cov + np.swapaxes(cov, 1, 2)) / 2  # symmetric despite rounding
        return mean, cov + eps * np.eye(k)

    return stats


def symmetric_kl(mean1, cov1, mean2, cov2):
    # KL(1||2) + KL(2||1) between two K-dimensional Gaussians. The log-determinants
    # cancel: D = (tr(S2^-1 S1) + tr(S1^-1 S2) + dm' (S1^-1 + S2^-1) dm - 2K) / 2.
    k = mean1.shape[1]
    inv1, inv2 = np.linalg.inv(cov1), np.linalg.inv(cov2)
    dm = mean1 - mean2
    traces = np.einsum("tij,tji->t", inv2, cov1) + np.einsum("tij,tji->t", inv1, cov2)
    quad = np.einsum("ti,tij,tj->t", dm, inv1 + inv2, dm)
    return (traces + quad - 2 * k) / 2


def segment_loglik(n, cov):
    # -n/2 * (K ln(2 pi) + ln det(cov) + K), with the ML mean and covariance.
    k = cov.shape[1]
    logdet = np.linalg.slogdet(cov)[1]
    return -n / 2 * (k * np.log(2 * np.pi) + logdet + k)


def _setup(returns):
    values = np.asarray(returns, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return values, block_stats(values)


def _index(returns, m):
    if isinstance(returns, pd.DataFrame | pd.Series):
        return returns.index[m - 1]
    return m


def _global_blocks(returns, margin):
    values, stats = _setup(returns)
    size = len(values)
    margin = max(int(margin * size), 2)
    if size < 2 * margin:
        raise ValueError(f"Need at least {2 * margin} samples, got {size}")
    m = np.arange(margin, size - margin + 1)
    return m, size, stats(0, m), stats(m, size)


def _local_blocks(returns, r):
    values, stats = _setup(returns)
    size = len(values)
    if size < 2 * r + 1:
        raise ValueError(f"Need at least {2 * r + 1} samples for r={r}, got {size}")
    m = np.arange(r + 1, size - r + 1)
    return m, stats(m - r, m), stats(m, m + r), stats(m - r, m + r)


def global_divergence(returns, margin=GLOBAL_MARGIN):
    m, _, (mean1, cov1), (mean2, cov2) = _global_blocks(returns, margin)
    return pd.Series(symmetric_kl(mean1, cov1, mean2, cov2), index=_index(returns, m))


def global_loglik(returns, margin=GLOBAL_MARGIN):
    m, size, (_, cov1), (_, cov2) = _global_blocks(returns, margin)
    loglik = segment_loglik(m, cov1) + segment_loglik(size - m, cov2)
    return pd.Series(loglik, index=_index(returns, m))


def local_divergence(returns, r):
    m, (mean1, cov1), (mean2, cov2), _ = _local_blocks(returns, r)
    return pd.Series(symmetric_kl(mean1, cov1, mean2, cov2), index=_index(returns, m))


def local_llr(returns, p):
    # Gain of a change at m: the two halves minus the whole window without change.
    m, (_, cov1), (_, cov2), (_, cov_all) = _local_blocks(returns, p)
    gain = (
        segment_loglik(p, cov1)
        + segment_loglik(p, cov2)
        - segment_loglik(2 * p, cov_all)
    )
    return pd.Series(gain, index=_index(returns, m))


def threshold(r, k, method):
    # The univariate level (K = 1) is a variance ratio 6 standard errors from 1. For K
    # variables a change has K (K + 3) / 2 parameters (means and covariance) instead of
    # 2, and the detection statistic follows a chi-square with that many degrees of
    # freedom. The level is scaled so that the false-alarm probability stays the one of
    # the univariate level, exp(-Z^2 / 2) for the 2 degrees of freedom of K = 1.
    base = {"kl": kl_divergence.threshold, "ll": log_likelihood.threshold}[method](r)
    q = np.exp(-(Z**2) / 2)
    return base * chi2.isf(q, k * (k + 3) / 2) / chi2.isf(q, 2)


def detect(returns, r, method="ll"):
    # Local breaks of the joint vector, with the method "kl" or "ll"
    curve = (local_divergence if method == "kl" else local_llr)(returns, r)
    k = 1 if np.ndim(returns) == 1 else np.shape(returns)[1]
    return kl_divergence.find_breaks(curve, r, level=threshold(r, k, method))


def fuse_dates(dates):
    # Mean date and spread (standard deviation, in days) of the dates of the K stocks
    series = pd.Series(pd.to_datetime(list(dates)))
    mean = series.mean()
    spread = ((series - mean).dt.total_seconds() / 86400).std(ddof=0)
    return mean.normalize(), spread


def fusion(breaks_by_stock, match_days=MATCH_DAYS):
    # Aggregate the breaks of the K stocks: dates less than match_days apart (chained)
    # form one group, summarised by its mean date and spread. Returns a list of
    # (mean date, spread in days, number of stocks in the group).
    found = sorted((d, s) for s, dates in breaks_by_stock.items() for d in dates)
    groups = []
    for date, stock in found:
        if groups and (date - groups[-1][-1][0]).days <= match_days:
            groups[-1].append((date, stock))
        else:
            groups.append([(date, stock)])
    result = []
    for group in groups:
        mean, spread = fuse_dates([d for d, _ in group])
        result.append((mean, spread, len({s for _, s in group})))
    return result


def offset(breaks, event):
    # Signed distance to the event, or None when no break is close enough to it
    gap = kl_divergence.distance_to_event(list(breaks), event)
    if gap is None or abs(gap) > EVENT_TOLERANCE:
        return None
    return gap


def _show(gap):
    return "-" if gap is None else f"{gap:+d}"


def fusion_text(groups, event, k):
    # The group closest to the event: offset of its mean date, spread, stocks involved
    gap = offset([g[0] for g in groups], event)
    if gap is None:
        return "-"
    for mean, spread, n in groups:
        if offset([mean], event) == gap:
            return f"{gap:+d} (±{spread:.0f}, {n}/{k})"


def main():
    returns, _, _ = dataset.build_dataset()
    joint = standardise(returns)
    k = joint.shape[1]
    print(f"Joint vector of {k} stocks, eps = {EPS}")
    print(
        f"Global argmax, joint: log-likelihood "
        f"{kl_divergence.best_break(global_loglik(joint)).date()}, "
        f"KL {kl_divergence.best_break(global_divergence(joint)).date()}"
    )
    argmax_dates = [
        kl_divergence.best_break(log_likelihood.global_loglik(returns[ticker]))
        for ticker in config.TICKERS
    ]
    mean, spread = fuse_dates(argmax_dates)
    print(f"Global argmax, fusion of the stocks: {mean.date()} (±{spread:.0f} days)")
    print(f"Offsets in days to the event, '-' if none within {EVENT_TOLERANCE} days\n")
    names = [name.split()[0][:8] for name in config.TICKERS.values()]
    header = f"{'':<7}{'joint LL':>9}{'joint KL':>9}{'fusion':>17}" + "".join(
        f"{name:>10}" for name in names
    )
    for r in WINDOWS:
        joint_ll, joint_kl = detect(joint, r, "ll"), detect(joint, r, "kl")
        per_stock = {
            ticker: kl_divergence.find_breaks(
                kl_divergence.local_divergence(returns[ticker], r), r
            )
            for ticker in config.TICKERS
        }
        groups = fusion(per_stock)
        print(f"r = {r}")
        print(f"  joint LL breaks: {' '.join(str(d.date()) for d in joint_ll)}")
        print(f"  joint KL breaks: {' '.join(str(d.date()) for d in joint_kl)}")
        print("  " + header)
        for event_name, event in EVENTS.items():
            row = (
                f"{_show(offset(joint_ll, event)):>9}"
                f"{_show(offset(joint_kl, event)):>9}"
                f"{fusion_text(groups, event, k):>17}"
                + "".join(f"{_show(offset(b, event)):>10}" for b in per_stock.values())
            )
            print(f"  {event_name[:7]:<7}{row}")
        print()


if __name__ == "__main__":
    main()
