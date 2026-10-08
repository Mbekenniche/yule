import numpy as np
import pandas as pd
import pytest

from yule import config, dataset


def test_log_returns_add_up_to_the_log_of_the_price_ratio():
    close = pd.DataFrame(
        {"A": [100.0, 110.0, 99.0, 105.0]},
        index=pd.to_datetime(["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-04"]),
    )

    returns = dataset.log_returns(close)

    assert len(returns) == 3  # the first day has no return
    assert returns["A"].sum() == pytest.approx(np.log(105.0 / 100.0))


def test_no_date_is_in_both_train_and_test():
    # Two days on each side of TEST_START, and TEST_START itself
    start = pd.Timestamp(config.TEST_START)
    dates = pd.date_range(start - pd.Timedelta(days=2), start + pd.Timedelta(days=2))
    table = pd.DataFrame({"A": range(5)}, index=dates)

    train, test = dataset.split(table)

    assert train.index.intersection(test.index).empty
    assert len(train) + len(test) == len(table)


def test_vix_comes_from_an_earlier_date():
    # Week of 4 July 2025: no US session on Friday 4 July.
    # Each VIX value is its day of the month, to see which day was used.
    vix_close = pd.Series(
        [1.0, 2.0, 3.0, 7.0, 8.0],
        index=pd.to_datetime(
            ["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-07", "2025-07-08"]
        ),
    )
    swiss_days = pd.to_datetime(
        ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-07", "2025-07-08"]
    )

    vix = dataset.vix_previous_day(vix_close, swiss_days)

    assert list(vix) == [1.0, 2.0, 3.0, 3.0, 7.0]
