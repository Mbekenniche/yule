"""The three views of the dashboard, plugged into the tabs of app.py.

Each view receives the data already filtered by the sidebar: the log-returns and the
volatility (one column per stock) and the VIX of the previous day. The views only draw:
the computations are in the package.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from yule import breaks, config, narx_model, spectral
from yule.kl_divergence import EVENTS

# One colour per stock, the same in every panel, and white for the joint detector
# (black vanishes on Streamlit's dark theme).
COLOURS = dict(zip(config.TICKERS, qualitative.Plotly, strict=False))
COLOURS[breaks.JOINT] = "white"


@st.cache_data(show_spinner="Detecting the breaks")
def cached_kl_breaks(returns, analysis, r, joint):
    return breaks.kl_breaks(returns, analysis, r, joint)


def _name(column):
    return config.TICKERS.get(column, column)


def break_figure(returns, vol, result):
    # Returns, volatility and D(m) on three rows sharing the time axis. Breaks are
    # vertical lines in the colour of their series, the events grey bands.
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.3, 0.3, 0.4],
        subplot_titles=("Log-returns", "Volatility (Parkinson)", "KL divergence D(m)"),
    )
    for row, table in ((1, returns), (2, vol)):
        for column in table.columns:
            fig.add_trace(
                go.Scatter(
                    x=table.index,
                    y=table[column],
                    name=_name(column),
                    legendgroup=column,
                    showlegend=row == 1,
                    line={"color": COLOURS.get(column), "width": 1},
                ),
                row=row,
                col=1,
            )
    for column in result.curves.columns:
        fig.add_trace(
            go.Scatter(
                x=result.curves.index,
                y=result.curves[column],
                name=f"D(m) {_name(column)}",
                legendgroup=column,
                showlegend=column == breaks.JOINT,
                line={"color": COLOURS.get(column), "width": 1.5},
            ),
            row=3,
            col=1,
        )
    if result.level is not None:
        fig.add_hline(
            y=result.level, line={"dash": "dot", "color": "grey"}, row=3, col=1
        )

    for column, dates in result.breaks.items():
        for date in dates:
            fig.add_vline(
                x=date,
                line={"color": COLOURS.get(column), "dash": "dash", "width": 1.5},
                row="all",
            )

    first, last = returns.index[0], returns.index[-1]
    for event_name, (start, end) in EVENTS.items():
        if end < first or start > last:
            continue  # outside the selected period
        if start == end:
            fig.add_vline(x=start, line={"color": "grey", "width": 6}, opacity=0.3)
        else:
            fig.add_vrect(x0=start, x1=end, fillcolor="grey", opacity=0.2, line_width=0)
        # Plain annotation: add_vline's own label fails on dates in some plotly versions
        fig.add_annotation(
            x=start,
            y=0,
            yref="paper",
            yshift=-25,
            text=event_name,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={"color": "grey"},
        )
    fig.update_layout(
        height=750,
        margin={"t": 60, "b": 50},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    return fig


def break_table(result):
    rows = [
        {"Series": _name(column), "Break": date.date()}
        for column, dates in result.breaks.items()
        for date in dates
    ]
    return pd.DataFrame(rows, columns=["Series", "Break"])


def render_breaks(returns, vol, vix):
    left, middle, right = st.columns(3)
    analysis = left.radio(
        "Analysis", ["local", "global"], horizontal=True, key="breaks_analysis"
    )
    r = middle.slider(
        "Window r (trading days)",
        min_value=10,
        max_value=250,
        value=60,
        step=5,
        disabled=analysis == "global",
        key="breaks_r",
    )
    joint = right.toggle(
        "Multivariate (joint covariance)",
        disabled=returns.shape[1] < 2,
        key="breaks_joint",
    )
    joint = joint and returns.shape[1] >= 2

    try:
        result = cached_kl_breaks(returns, analysis, r, joint)
    except ValueError as error:
        # Raised by the detectors when the period is too short for the window
        st.warning(f"Period too short for this analysis: {error}")
        return

    st.plotly_chart(break_figure(returns, vol, result), width="stretch")
    if analysis == "global":
        how = (
            "Global analysis: one break per curve, m* = argmax D(m), searched between "
            "10 % and 90 % of the period."
        )
    else:
        how = (
            f"Local analysis: peaks of D(m) above the dotted level "
            f"({result.level:.2f}), at least r = {r} days apart."
        )
    st.caption(
        how + " Dashed lines: detected breaks. Grey: Covid (February-March 2020) and "
        "the Credit Suisse takeover (19 March 2023)."
    )
    st.dataframe(break_table(result), hide_index=True)


@st.cache_data(show_spinner="Computing the spectra")
def cached_spectral(series, max_lag, nperseg_spectrogram):
    return spectral.analyse(series, max_lag, nperseg_spectrogram=nperseg_spectrogram)


def spectral_figure(result, colour):
    # ACF and PACF on top (with the 95 % band), PSD and spectrogram below.
    # Lag 0 is left out: it is always 1 and would flatten the other lags.
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.2,
        horizontal_spacing=0.08,
        subplot_titles=(
            "ACF",
            "PACF",
            "Power spectral density (Welch)",
            "Spectrogram: log10 of the power, frequency on the y axis",
        ),
    )
    for col, name, values in ((1, "ACF", result.acf), (2, "PACF", result.pacf)):
        fig.add_trace(
            go.Bar(
                x=result.lags[1:],
                y=values[1:],
                name=name,
                marker_color=colour,
                width=0.4,
            ),
            row=1,
            col=col,
        )
        fig.add_hrect(
            y0=-result.band,
            y1=result.band,
            fillcolor="grey",
            opacity=0.25,
            line_width=0,
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text="lag (trading days)", row=1, col=col)

    fig.add_trace(
        go.Scatter(
            x=result.frequencies, y=result.power, name="PSD", line={"color": colour}
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_xaxes(title_text="frequency (cycles per trading day)", row=2, col=1)

    fig.add_trace(
        go.Heatmap(
            x=result.spectrogram_dates,
            y=result.spectrogram_frequencies,
            z=result.spectrogram_log_power,
            colorscale="Viridis",
            colorbar={"len": 0.42, "y": 0.2, "thickness": 12},
        ),
        row=2,
        col=2,
    )
    fig.update_layout(height=650, showlegend=False, margin={"t": 40, "b": 20})
    return fig


def render_spectral(returns, vol, vix):
    left, middle, right = st.columns(3)
    ticker = left.selectbox(
        "Stock", list(returns.columns), format_func=_name, key="spectral_stock"
    )
    nperseg = middle.slider(
        "Spectrogram window (trading days)",
        min_value=16,
        max_value=512,
        value=64,
        step=16,
        key="spectral_window",
    )
    max_lag = right.slider(
        "Lags of the ACF and PACF", 10, 100, 40, step=5, key="spectral_lags"
    )

    colour = COLOURS.get(ticker)
    for title, series in (
        ("Log-returns", returns[ticker]),
        ("Volatility", vol[ticker]),
    ):
        st.subheader(f"{title}: {_name(ticker)}")
        try:
            result = cached_spectral(series, max_lag, nperseg)
        except ValueError as error:
            st.warning(f"Period too short for this analysis: {error}")
            return
        st.plotly_chart(spectral_figure(result, colour), width="stretch")
    st.caption(
        "Grey band: 95 % confidence band, ±1.96/√N; a lag outside it is significantly "
        "different from zero. The PSD uses Welch windows of 256 days (about a year), "
        "fewer if the period is shorter. The spectrogram slides the chosen window over "
        "the period: short windows "
        "follow the dates closely, long ones resolve the frequencies better."
    )


@st.cache_data(show_spinner="Fitting the AR, NAR and NARX models")
def cached_forecasts(vol, vix):
    return narx_model.compare(vol, vix)


# Line style of each model on the forecast chart
FORECAST_STYLES = {
    "actual": {"color": "white", "width": 1.5},
    "naive": {"color": "grey", "width": 1, "dash": "dot"},
    "AR": {"color": qualitative.Plotly[0], "width": 1.5},
    "NAR": {"color": qualitative.Plotly[2], "width": 1.5},
    "NARX": {"color": qualitative.Plotly[1], "width": 1.5},
}


def forecast_figure(forecasts):
    # The models work on the log-volatility: exp brings them back to the volatility
    fig = go.Figure()
    for column, style in FORECAST_STYLES.items():
        fig.add_trace(
            go.Scatter(
                x=forecasts.index,
                y=np.exp(forecasts[column]),
                name=column,
                line=style,
                # The naive forecast is yesterday's value: hidden at first, click the
                # legend to show it
                visible="legendonly" if column == "naive" else True,
            )
        )
    fig.update_layout(
        height=450,
        margin={"t": 30, "b": 20},
        hovermode="x unified",
        yaxis_title="daily volatility (Parkinson)",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    return fig


def render_forecast(returns, vol, vix):
    ticker = st.selectbox(
        "Stock", list(vol.columns), format_func=_name, key="forecast_stock"
    )
    try:
        result = cached_forecasts(vol[ticker], vix)
    except ValueError as error:
        st.warning(
            "The models are fitted before "
            f"{config.TEST_START} and tested after it: the period must cover both. "
            f"{error}"
        )
        return

    forecasts = result.forecasts
    columns = st.columns(4)
    columns[0].metric("AR order p", result.p)
    columns[1].metric("Volatility lags (NAR, NARX)", result.p)
    columns[2].metric("VIX lags (NARX)", result.vix_lags)
    columns[3].metric(
        "Hidden neurons", " + ".join(str(n) for n in narx_model.HIDDEN_LAYERS)
    )

    st.plotly_chart(forecast_figure(forecasts), width="stretch")

    table = narx_model.metrics(forecasts)
    st.dataframe(
        table.style.format("{:.3f}").highlight_min(axis=0, color="#2e7d32"),
        width="content",
    )
    st.caption(
        f"Test period: {forecasts.index[0].date()} to {forecasts.index[-1].date()} "
        f"({len(forecasts)} days); the models are fitted on the days before. "
        "One-day-ahead forecasts, always from the true past values. Errors on the "
        "log-volatility, lowest in green. p is chosen by BIC on the Yule-Walker fits. "
        "Naive: tomorrow = today. The VIX lags are "
        "the VIX of the previous US session and of the one before."
    )
