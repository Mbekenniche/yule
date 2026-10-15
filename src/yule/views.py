"""The three views of the dashboard, plugged into the tabs of app.py.

Each view receives the data already filtered by the sidebar: the log-returns and the
volatility (one column per stock) and the VIX of the previous day. They are empty for
now; the tickets named below fill them, without touching app.py.
"""

import streamlit as st


def render_breaks(returns, vol, vix):
    st.info("Series with the detected breaks: ticket #12.")


def render_spectral(returns, vol, vix):
    st.info("ACF, PACF and power spectral density: ticket #13.")


def render_forecast(returns, vol, vix):
    st.info("Volatility forecasts, AR against NARX against actual: ticket #14.")
