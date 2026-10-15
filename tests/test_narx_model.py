import numpy as np
import pandas as pd
import pytest

from yule import config, narx_model


def test_make_lags_uses_the_past():
    dates = pd.date_range("2025-07-01", periods=5)
    target = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates)
    vix = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=dates)

    table = narx_model.make_lags(target, vix, 2, 2)

    # First complete row: the third day
    first = table.iloc[0]
    assert first["target"] == 3.0
    assert first["y_lag1"] == 2.0
    assert first["y_lag2"] == 1.0
    assert first["vix_lag0"] == 30.0
    assert first["vix_lag1"] == 20.0


def test_nar_has_no_vix_inputs():
    target = pd.Series(
        [1.0, 2.0, 3.0, 4.0], index=pd.date_range("2025-07-01", periods=4)
    )

    table = narx_model.make_lags(target, None, 2, 2)

    assert list(table.columns) == ["y_lag1", "y_lag2", "target"]


def test_network_forecast_covers_the_test_period_and_is_reproducible():
    # 300 working days ending two months after TEST_START, with some memory
    end = pd.Timestamp(config.TEST_START) + pd.Timedelta(days=60)
    dates = pd.bdate_range(end=end, periods=300)
    noise = np.random.default_rng(0).normal(size=301)
    target = pd.Series(noise[1:] + noise[:-1], index=dates)

    first = narx_model.network_forecast(target, None, 2, 1)
    second = narx_model.network_forecast(target, None, 2, 1)

    assert (first.index >= pd.Timestamp(config.TEST_START)).all()
    assert len(first) == (dates >= pd.Timestamp(config.TEST_START)).sum()
    assert first.equals(second)


def volatility_and_vix(days_after_test_start=60, n=400):
    # A positive volatility whose log has some memory, and a VIX, on the same dates
    end = pd.Timestamp(config.TEST_START) + pd.Timedelta(days=days_after_test_start)
    dates = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(0)
    log_vol = np.zeros(n)
    for k in range(1, n):
        log_vol[k] = 0.6 * log_vol[k - 1] + 0.3 * rng.normal()
    vol = pd.Series(0.01 * np.exp(log_vol), index=dates)
    vix = pd.Series(20 * np.exp(0.2 * rng.normal(size=n)), index=dates)
    return vol, vix


def test_compare_forecasts_the_test_period_with_every_model():
    vol, vix = volatility_and_vix()

    result = narx_model.compare(vol, vix)

    assert list(result.forecasts.columns) == ["actual", *narx_model.MODELS]
    assert (result.forecasts.index >= pd.Timestamp(config.TEST_START)).all()
    assert np.allclose(result.forecasts["actual"], np.log(vol[result.forecasts.index]))
    assert result.p >= 1
    assert result.vix_lags == narx_model.VIX_LAGS


def test_metrics_table():
    vol, vix = volatility_and_vix()
    forecasts = narx_model.compare(vol, vix).forecasts

    table = narx_model.metrics(forecasts)

    assert list(table.index) == narx_model.MODELS
    assert list(table.columns) == ["RMSE", "MAE"]
    expected = np.sqrt(np.mean((forecasts["actual"] - forecasts["AR"]) ** 2))
    assert table.loc["AR", "RMSE"] == pytest.approx(expected)
    # On a series with memory, the AR beats tomorrow = today
    assert table.loc["AR", "RMSE"] < table.loc["naive", "RMSE"]


def test_compare_needs_a_test_period():
    vol, vix = volatility_and_vix(days_after_test_start=-30)

    with pytest.raises(ValueError):
        narx_model.compare(vol, vix)
