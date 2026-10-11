import numpy as np
import pandas as pd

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
