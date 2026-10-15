# yule

Characterising, forecasting and detecting regime changes in the volatility of four Swiss
blue-chip stocks.

Named after the Yule-Walker equations that fit its autoregressive models.

## Scope

- **Data**: daily prices of UBS, Nestlé, Novartis and Zurich Insurance from October 2016 to
  September 2026, and the VIX.
- **Characterisation**: ACF, PACF and power spectral density of returns and volatility.
- **Forecasting**: next-day volatility, with an AR(p) model fitted with Yule-Walker, compared
  with a NARX model that also takes the VIX.
- **Change-point detection**: Kullback-Leibler divergence and local-vs-global log-likelihood
  ratio, univariate and multivariate, checked against known crises (Covid 2020, the Credit
  Suisse takeover in 2023).
- **Dashboard** (`src/yule/app.py`, views in `src/yule/views.py`): a Streamlit app showing
  series with detected breaks, spectral views, and volatility forecasts (AR vs NARX vs
  actual).

## Data sources

Stock prices and the VIX come from [Yahoo Finance](https://finance.yahoo.com), through
`yfinance`.

The VIX is the exogenous input of the NARX model: it measures the stress of the world markets
every day. The SNB rate and the Swiss inflation were considered first and dropped. The SARON
barely moves over the period (around -0.74 % from 2016 to 2021, less than 0.01 point of change
on 77 % of days), and the inflation is monthly, too coarse for a daily model.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                             # install dependencies
uv run python -m yule.download_data # download the raw data into data/raw/
uv run python -m yule.figures       # draw the ACF, PACF and spectra into figures/
uv run python -m yule.ar_model      # fit the AR models and compare them to a naive forecast
uv run python -m yule.narx_model    # compare the naive, AR, NAR and NARX forecasts
uv run python -m yule.kl_divergence # detect volatility breaks with the KL divergence
uv run python -m yule.log_likelihood # same with the Gaussian log-likelihood, compared with KL
uv run python -m yule.multivariate # joint detection on the 4 stocks, compared with fusion
uv run streamlit run src/yule/app.py # start the dashboard (after downloading the data)
uv run pytest                       # run the tests
uv run ruff check                   # lint
uv run ruff format                  # format
```

The package lives in `src/yule/`, the tests in `tests/`. What the figures show is written in
[docs/caracterisation.md](docs/caracterisation.md) and the breaks found in
[docs/ruptures.md](docs/ruptures.md).

## Authors

Mohamed Bekenniche and Brewen Pelisse, for the DATA731 course at Polytech Annecy-Chambéry.

## License

MIT. See [LICENSE](LICENSE).
