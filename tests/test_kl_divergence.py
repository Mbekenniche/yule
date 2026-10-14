import numpy as np
import pandas as pd
import pytest

from yule import kl_divergence


def variance_break(n=1000, m0=500, seed=0):
    # White noise whose standard deviation goes from 1 to 3 after sample m0
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, m0), rng.normal(0, 3, n - m0)])


def test_divergence_is_never_negative():
    rng = np.random.default_rng(1)
    mean1, mean2 = rng.normal(size=1000), rng.normal(size=1000)
    var1, var2 = rng.uniform(0.1, 5, 1000), rng.uniform(0.1, 5, 1000)

    assert np.all(kl_divergence.symmetric_kl(mean1, var1, mean2, var2) >= 0)


def test_divergence_is_zero_for_identical_parameters():
    assert kl_divergence.symmetric_kl(0.3, 2.0, 0.3, 2.0) == pytest.approx(0)


def test_divergence_is_unchanged_when_the_blocks_are_swapped():
    d12 = kl_divergence.symmetric_kl(0.1, 1.0, -0.2, 4.0)
    d21 = kl_divergence.symmetric_kl(-0.2, 4.0, 0.1, 1.0)

    assert d12 == pytest.approx(d21)


def test_divergence_matches_the_known_gaussian_formula():
    # Two zero-mean Gaussians with variances 1 and 4: KL(1||2) + KL(2||1)
    kl12 = np.log(2) + 1 / 8 - 0.5
    kl21 = np.log(1 / 2) + 4 / 2 - 0.5
    assert kl_divergence.symmetric_kl(0, 1, 0, 4) == pytest.approx(kl12 + kl21)


def test_global_argmax_finds_the_break():
    curve = kl_divergence.global_divergence(variance_break())

    assert abs(kl_divergence.best_break(curve) - 500) <= 10


def test_local_argmax_finds_the_break():
    curve = kl_divergence.local_divergence(variance_break(), 50)

    assert abs(kl_divergence.best_break(curve) - 500) <= 10


def test_local_curve_only_exists_where_both_windows_fit():
    curve = kl_divergence.local_divergence(
        np.random.default_rng(0).normal(size=200), 20
    )

    # r + 1 <= m <= T - r
    assert curve.index[0] == 21
    assert curve.index[-1] == 180


def test_curves_match_a_direct_computation():
    x = np.random.default_rng(2).normal(size=100)
    m = 40
    left, right = x[:m], x[m:]
    expected = kl_divergence.symmetric_kl(
        left.mean(), left.var(), right.mean(), right.var()
    )

    curve = kl_divergence.global_divergence(x, margin=0.1)

    assert curve[m] == pytest.approx(expected)


def test_dates_are_kept_as_the_index():
    dates = pd.bdate_range("2020-01-01", periods=300)
    series = pd.Series(variance_break(300, 150), index=dates)

    curve = kl_divergence.local_divergence(series, 30)

    # The break after sample 150 is at the 150th date (position 149)
    assert abs(dates.get_loc(curve.idxmax()) - 149) <= 10


def test_several_breaks_are_found_and_the_noise_is_not():
    rng = np.random.default_rng(3)
    x = np.concatenate(
        [rng.normal(0, s, 400) for s in (1, 4, 1, 5)]
    )  # breaks after 400, 800 and 1200

    breaks = kl_divergence.find_breaks(kl_divergence.local_divergence(x, 60), 60)

    assert len(breaks) == 3
    for found, truth in zip(breaks, (400, 800, 1200), strict=True):
        assert abs(found - truth) <= 10


def test_no_break_in_stationary_noise():
    x = np.random.default_rng(4).normal(size=1500)

    assert (
        len(kl_divergence.find_breaks(kl_divergence.local_divergence(x, 60), 60)) == 0
    )


def test_breaks_closer_than_the_spacing_are_merged():
    curve = pd.Series(np.zeros(300))
    curve[100] = 10.0
    curve[130] = 8.0

    breaks = kl_divergence.find_breaks(curve, 60, level=1.0)

    assert list(breaks) == [100]


def test_stable_breaks_group_the_windows():
    d = pd.Timestamp
    breaks = {
        30: [d("2020-02-19")],
        60: [d("2020-01-24"), d("2022-01-20")],
        120: [d("2020-02-11")],
    }

    groups = kl_divergence.stable_breaks(breaks)

    assert groups[0][2] == {30, 60, 120}
    assert groups[1][2] == {60}


def test_distance_to_event():
    d = pd.Timestamp
    event = (d("2020-02-01"), d("2020-03-31"))

    assert kl_divergence.distance_to_event([d("2020-02-19")], event) == 0
    assert kl_divergence.distance_to_event([d("2020-01-24")], event) == -8
    assert kl_divergence.distance_to_event([d("2020-04-10")], event) == 10


def test_errors_on_a_series_too_short():
    with pytest.raises(ValueError):
        kl_divergence.local_divergence(np.ones(10), 20)
