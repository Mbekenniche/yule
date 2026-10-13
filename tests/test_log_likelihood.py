import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from yule import kl_divergence, log_likelihood


def variance_break(n=1000, m0=500, seed=0):
    # White noise whose standard deviation goes from 1 to 3 after sample m0
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, m0), rng.normal(0, 3, n - m0)])


def test_segment_loglik_matches_the_gaussian_density():
    x = np.random.default_rng(0).normal(2, 3, 200)

    # Maximum-likelihood estimators: covariance in 1/N, which is np.var's default
    expected = norm.logpdf(x, x.mean(), x.std()).sum()

    assert log_likelihood.segment_loglik(len(x), x.var()) == pytest.approx(expected)


def test_a_constant_segment_has_a_finite_loglik():
    assert np.isfinite(log_likelihood.segment_loglik(10, 0.0))


def test_global_curve_is_the_sum_of_the_two_segments():
    x = np.random.default_rng(1).normal(size=100)
    m = 40

    expected = (
        norm.logpdf(x[:m], x[:m].mean(), x[:m].std()).sum()
        + norm.logpdf(x[m:], x[m:].mean(), x[m:].std()).sum()
    )

    curve = log_likelihood.global_loglik(x, margin=0.1)
    assert curve[m] == pytest.approx(expected)


def test_global_argmax_finds_the_break():
    curve = log_likelihood.global_loglik(variance_break())

    assert abs(kl_divergence.best_break(curve) - 500) <= 10


def test_local_argmax_finds_the_break():
    curve = log_likelihood.local_llr(variance_break(), 50)

    assert abs(kl_divergence.best_break(curve) - 500) <= 10


def test_global_argmax_finds_a_mean_break():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(0, 1, 600), rng.normal(4, 1, 400)])

    assert abs(kl_divergence.best_break(log_likelihood.global_loglik(x)) - 600) <= 10


def test_local_curve_only_exists_where_both_windows_fit():
    x = np.random.default_rng(0).normal(size=200)

    curve = log_likelihood.local_llr(x, 20)

    # p + 1 <= m <= T - p
    assert curve.index[0] == 21
    assert curve.index[-1] == 180


def test_local_gain_is_never_negative():
    x = np.random.default_rng(3).standard_t(3, 500)

    assert np.all(log_likelihood.local_llr(x, 25) >= -1e-9)


def test_local_gain_is_zero_when_both_sides_are_alike():
    # A periodic signal: every window of one period has the same mean and variance
    x = np.tile(np.random.default_rng(4).normal(size=20), 6)

    assert np.allclose(log_likelihood.local_llr(x, 20), 0, atol=1e-9)


def test_threshold_is_the_gain_of_the_expected_variance_ratio():
    p, z = 60, 6
    v1, v2 = 1.0, np.exp(2 * z / np.sqrt(p))  # equal means
    gain = (
        log_likelihood.segment_loglik(p, v1)
        + log_likelihood.segment_loglik(p, v2)
        - log_likelihood.segment_loglik(2 * p, (v1 + v2) / 2)
    )

    assert log_likelihood.threshold(p, z) == pytest.approx(gain)


def test_dates_are_kept_as_the_index():
    dates = pd.bdate_range("2020-01-01", periods=300)
    series = pd.Series(variance_break(300, 150), index=dates)

    curve = log_likelihood.local_llr(series, 30)

    assert abs(dates.get_loc(curve.idxmax()) - 149) <= 10


def test_several_breaks_are_found_and_the_noise_is_not():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, s, 400) for s in (1, 4, 1, 5)])

    breaks = log_likelihood.detect(x, 60)

    assert len(breaks) == 3
    for found, truth in zip(breaks, (400, 800, 1200), strict=True):
        assert abs(found - truth) <= 10


def test_no_break_in_stationary_noise():
    x = np.random.default_rng(4).normal(size=1500)

    assert len(log_likelihood.detect(x, 60)) == 0


def test_agrees_with_the_kl_detector_on_a_known_break():
    x = variance_break()

    ll = log_likelihood.detect(x, 60)
    kl = kl_divergence.find_breaks(kl_divergence.local_divergence(x, 60), 60)

    assert list(ll) == list(kl)


def test_compare_dates_pairs_the_close_ones():
    d = pd.Timestamp
    kl = [d("2020-02-19"), d("2022-01-20")]
    ll = [d("2020-03-01"), d("2023-06-01")]

    pairs, only_kl, only_ll = log_likelihood.compare_dates(kl, ll)

    assert pairs == [(d("2020-02-19"), d("2020-03-01"))]
    assert only_kl == [d("2022-01-20")]
    assert only_ll == [d("2023-06-01")]


def test_errors_on_a_series_too_short():
    with pytest.raises(ValueError):
        log_likelihood.local_llr(np.ones(10), 20)
    with pytest.raises(ValueError):
        log_likelihood.global_loglik(np.ones(3))
