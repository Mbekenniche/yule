"""Streamlit dashboard: the structure that the three views plug into.

The app holds no modelling or detection logic: it calls the package. Run with:
uv run streamlit run src/yule/app.py   (once the data is downloaded)
"""

import streamlit as st

from yule import config, dataset, views

DOWNLOAD_COMMAND = "uv run python -m yule.download_data"

# Tab title and the function that draws it. A view is added or changed in views.py.
VIEWS = {
    "Detected breaks": views.render_breaks,
    "Spectral view": views.render_spectral,
    "Forecasts": views.render_forecast,
}


# Reading the files and building the dataset takes a moment: done once, then reused
# whatever the widgets say. Heavy computations of the views get the same decorator,
# with the sidebar choices as arguments, so that moving a widget only recomputes what
# changed.
@st.cache_data(show_spinner="Loading the data")
def load_data():
    return dataset.build_dataset()


def sidebar(returns):
    st.sidebar.header("Selection")
    tickers = st.sidebar.multiselect(
        "Stocks",
        options=list(config.TICKERS),
        default=list(config.TICKERS),
        format_func=config.TICKERS.get,
    )
    first, last = returns.index[0].date(), returns.index[-1].date()
    period = st.sidebar.date_input(
        "Period", value=(first, last), min_value=first, max_value=last
    )
    return tickers, period


def main():
    st.set_page_config(page_title="yule", layout="wide")
    st.title("Volatility regimes of Swiss blue chips")

    missing = dataset.missing_files()
    if missing:
        st.error(
            "The data is missing: "
            + ", ".join(path.name for path in missing)
            + f" not found in {config.PATH_DATA}. Download it with:"
        )
        st.code(DOWNLOAD_COMMAND, language="bash")
        return

    returns, vol, vix = load_data()
    tickers, period = sidebar(returns)
    if not tickers:
        st.warning("Pick at least one stock in the sidebar.")
        return
    if len(period) != 2:  # the user has clicked the first date only
        st.info("Pick the last day of the period.")
        return

    returns, vol, vix = dataset.select(returns, vol, vix, tickers, *period)
    if returns.empty:
        st.warning("No trading day in this period.")
        return

    st.caption(
        f"{len(returns)} trading days, from {returns.index[0].date()} "
        f"to {returns.index[-1].date()}"
    )
    for tab, render in zip(st.tabs(list(VIEWS)), VIEWS.values(), strict=True):
        with tab:
            render(returns, vol, vix)


main()
