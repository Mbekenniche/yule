import datetime

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from yule import config, dataset

APP = str(config.ROOT_DIR / "src" / "yule" / "app.py")


def write_fake_data(folder, n=300, start="2020-01-01"):
    # Synthetic prices for the four stocks and the VIX
    rng = np.random.default_rng(0)
    dates = pd.bdate_range(start, periods=n, name="Date")
    for name in [*config.TICKERS, "VIX"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        # A daily range that changes, so the volatility is not constant
        spread = np.exp(rng.normal(np.log(0.01), 0.3, n))
        table = pd.DataFrame(
            {"Close": close, "High": close * (1 + spread), "Low": close * (1 - spread)},
            index=dates,
        )
        table.to_csv(folder / (name + ".csv"))


@pytest.fixture(autouse=True)
def fresh_cache():
    # cache_data lives as long as the process: start every test from scratch
    st.cache_data.clear()


def run(monkeypatch, folder):
    # The dataset module read PATH_DATA at import: patch it there
    monkeypatch.setattr(dataset, "PATH_DATA", folder)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_missing_data_is_reported_with_the_download_command(monkeypatch, tmp_path):
    app = run(monkeypatch, tmp_path)

    assert not app.exception
    assert "missing" in app.error[0].value
    assert "yule.download_data" in app.code[0].value
    assert len(app.tabs) == 0


def test_partly_missing_data_names_the_missing_files(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    (tmp_path / "VIX.csv").unlink()

    app = run(monkeypatch, tmp_path)

    assert "VIX.csv" in app.error[0].value
    assert "NESN.SW.csv" not in app.error[0].value


def test_app_shows_the_three_views(monkeypatch, tmp_path):
    write_fake_data(tmp_path)

    app = run(monkeypatch, tmp_path)

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Detected breaks",
        "Spectral view",
        "Forecasts",
    ]
    assert len(app.sidebar.multiselect[0].value) == 4


def test_the_period_narrows_the_data(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)
    full = app.caption[0].value

    app.sidebar.date_input[0].set_value(
        (datetime.date(2020, 3, 2), datetime.date(2020, 3, 31))
    ).run()

    assert not app.exception
    assert app.caption[0].value != full
    assert "2020-03-02" in app.caption[0].value


def test_no_stock_selected_asks_for_one(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)

    app.sidebar.multiselect[0].set_value([]).run()

    assert not app.exception
    assert "at least one stock" in app.warning[0].value
    assert len(app.tabs) == 0


def test_moving_a_widget_does_not_reload_the_data(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    calls = []
    real = dataset.build_dataset
    monkeypatch.setattr(dataset, "build_dataset", lambda: calls.append(1) or real())
    app = run(monkeypatch, tmp_path)

    app.sidebar.multiselect[0].set_value(["NESN.SW"]).run()
    app.sidebar.multiselect[0].set_value(["UBSG.SW", "NOVN.SW"]).run()

    assert len(calls) == 1


def test_select_keeps_the_stocks_and_the_days_asked():
    dates = pd.bdate_range("2020-01-01", periods=10)
    returns = pd.DataFrame({"A": range(10), "B": range(10)}, index=dates)
    vix = pd.Series(range(10), index=dates)

    r, v, x = dataset.select(returns, returns, vix, ["B"], dates[2], dates[5])

    assert list(r.columns) == ["B"]
    assert list(r.index) == list(dates[2:6])
    assert len(x) == 4


def test_missing_files_lists_what_is_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "PATH_DATA", tmp_path)
    (tmp_path / "VIX.csv").write_text("Date\n")

    names = [path.name for path in dataset.missing_files()]

    assert "VIX.csv" not in names
    assert len(names) == len(config.TICKERS)


def test_breaks_view_draws_the_chart_and_the_table(monkeypatch, tmp_path):
    write_fake_data(tmp_path)

    app = run(monkeypatch, tmp_path)

    assert not app.exception
    assert len(app.tabs[0].get("plotly_chart")) == 1
    assert len(app.tabs[0].dataframe) == 1
    assert "Local analysis" in app.caption[1].value


def test_breaks_view_controls(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)

    app.radio(key="breaks_analysis").set_value("global").run()
    assert not app.exception
    assert "Global analysis" in app.caption[1].value
    # One break per stock with the global analysis
    assert len(app.dataframe[0].value) == 4

    app.radio(key="breaks_analysis").set_value("local").run()
    app.slider(key="breaks_r").set_value(30).run()
    app.toggle(key="breaks_joint").set_value(True).run()
    assert not app.exception
    assert set(app.dataframe[0].value["Series"]) <= {"Joint"}


def test_breaks_view_warns_when_the_period_is_too_short(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)

    app.sidebar.date_input[0].set_value(
        (datetime.date(2020, 3, 2), datetime.date(2020, 3, 31))
    ).run()

    assert not app.exception
    assert "too short" in app.warning[0].value


def test_spectral_view_shows_returns_and_volatility(monkeypatch, tmp_path):
    write_fake_data(tmp_path)

    app = run(monkeypatch, tmp_path)

    assert not app.exception
    spectral_tab = app.tabs[1]
    assert len(spectral_tab.get("plotly_chart")) == 2
    titles = [header.value for header in spectral_tab.subheader]
    assert titles == ["Log-returns: Nestlé", "Volatility: Nestlé"]


def test_spectral_view_controls(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)

    app.selectbox(key="spectral_stock").set_value("UBSG.SW").run()
    app.slider(key="spectral_window").set_value(128).run()
    app.slider(key="spectral_lags").set_value(20).run()

    assert not app.exception
    assert app.tabs[1].subheader[0].value == "Log-returns: UBS"


def test_spectral_view_warns_when_the_window_is_too_long(monkeypatch, tmp_path):
    write_fake_data(tmp_path)
    app = run(monkeypatch, tmp_path)

    app.slider(key="spectral_window").set_value(512).run()  # 300 days of data

    assert not app.exception
    assert any("too short" in w.value for w in app.tabs[1].warning)


def test_forecast_view_warns_without_a_test_period(monkeypatch, tmp_path):
    write_fake_data(tmp_path)  # 2020 only, before TEST_START

    app = run(monkeypatch, tmp_path)

    assert not app.exception
    assert any("tested after" in w.value for w in app.tabs[2].warning)


def test_forecast_view_shows_chart_metrics_and_settings(monkeypatch, tmp_path):
    # About 300 days before TEST_START and 60 after
    write_fake_data(tmp_path, n=360, start="2024-08-01")

    app = run(monkeypatch, tmp_path)

    assert not app.exception
    tab = app.tabs[2]
    assert len(tab.get("plotly_chart")) == 1
    table = tab.dataframe[0].value
    assert list(table.index) == ["naive", "AR", "NAR", "NARX"]
    assert list(table.columns) == ["RMSE", "MAE"]
    labels = [metric.label for metric in tab.metric]
    assert any("order p" in label for label in labels)
    assert any("VIX lags" in label for label in labels)
