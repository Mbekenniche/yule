# yule

Forecasting and regime-change detection on Swiss blue-chip stocks (SMI).

Named after the Yule-Walker equations that fit its autoregressive models.

## Scope

- **Data**: about 10 years of history for UBS, Nestlé, Novartis and Zurich Insurance.
- **Forecasting**: AR(p) fitted with Yule-Walker, compared with a NARX model driven by an
  exogenous variable (SNB policy rate, Swiss inflation).
- **Spectral analysis**: ACF, PACF and power spectral density.
- **Change-point detection**: Kullback-Leibler divergence and local-vs-global log-likelihood
  ratio, univariate and multivariate, checked against known crises (Covid 2020, the Credit
  Suisse takeover in 2023).
- **Dashboard**: a Streamlit app showing series with detected breaks, spectrograms, and
  forecasts (AR vs NARX vs actual).

## Data sources

- Stock prices: [Yahoo Finance](https://finance.yahoo.com), through `yfinance`.
- Policy rate, SARON and CPI: the [SNB data portal](https://data.snb.ch).

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # install dependencies
uv run pytest            # run the tests
uv run ruff check        # lint
uv run ruff format       # format
```

The package lives in `src/yule/`, the tests in `tests/`.

## Authors

Mohamed Bekenniche and Brewen Pelisse, for the DATA731 course at Polytech Annecy-Chambéry.

## License

MIT. See [LICENSE](LICENSE).
