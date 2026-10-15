import numpy as np
import pandas as pd
import pytest

from yule import breaks, kl_divergence, multivariate


def returns_with_a_break(n=600, m0=300):
    # Two stocks whose volatility triples after the day m0
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n)
    values = np.vstack([rng.normal(0, 0.01, (m0, 2)), rng.normal(0, 0.03, (n - m0, 2))])
    return pd.DataFrame(values, index=dates, columns=["A", "B"])


def test_local_univariate_matches_the_kl_module():
    returns = returns_with_a_break()

    result = breaks.kl_breaks(returns, "local", 60, joint=False)

    assert list(result.curves.columns) == ["A", "B"]
    expected = kl_divergence.find_breaks(
        kl_divergence.local_divergence(returns["A"], 60), 60
    )
    assert list(result.breaks["A"]) == list(expected)
    assert result.level == pytest.approx(kl_divergence.threshold(60))


def test_the_known_break_is_found_on_every_stock():
    returns = returns_with_a_break()
    truth = returns.index[299]

    result = breaks.kl_breaks(returns, "local", 60)

    for dates in result.breaks.values():
        assert len(dates) == 1
        assert abs(returns.index.get_loc(dates[0]) - returns.index.get_loc(truth)) <= 10


def test_global_gives_one_break_per_curve_and_no_level():
    returns = returns_with_a_break()

    result = breaks.kl_breaks(returns, "global")

    assert result.level is None
    for column, dates in result.breaks.items():
        assert list(dates) == [result.curves[column].idxmax()]


def test_joint_gives_a_single_curve_from_the_multivariate_module():
    returns = returns_with_a_break()

    result = breaks.kl_breaks(returns, "local", 60, joint=True)

    assert list(result.curves.columns) == [breaks.JOINT]
    expected = multivariate.local_divergence(multivariate.standardise(returns), 60)
    assert np.allclose(result.curves[breaks.JOINT], expected)
    assert result.level == pytest.approx(multivariate.threshold(60, 2, "kl"))
    assert len(result.breaks[breaks.JOINT]) == 1


def test_a_period_too_short_raises():
    with pytest.raises(ValueError):
        breaks.kl_breaks(returns_with_a_break(n=100, m0=50), "local", 60)


def test_unknown_analysis_raises():
    with pytest.raises(ValueError):
        breaks.kl_breaks(returns_with_a_break(), "both")
