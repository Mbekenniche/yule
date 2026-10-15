"""The three views of the dashboard, plugged into the tabs of app.py.

Each view receives the data already filtered by the sidebar: the log-returns and the
volatility (one column per stock) and the VIX of the previous day. The views only draw:
the computations are in the package.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from yule import breaks, config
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


def render_spectral(returns, vol, vix):
    st.info("ACF, PACF and power spectral density: ticket #13.")


def render_forecast(returns, vol, vix):
    st.info("Volatility forecasts, AR against NARX against actual: ticket #14.")
