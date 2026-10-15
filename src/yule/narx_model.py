from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from yule import ar_model, config, dataset

VIX_LAGS = 2

# One hidden layer of 10 neurons
HIDDEN_LAYERS = (10,)


def make_lags(target, exog, p, q):
    # Inputs of the network: the p previous days of the target and, for the NARX,
    # the q last values of the exogenous series. exog[t] is already the VIX of the
    # previous US session, known before the Swiss day t.
    table = pd.DataFrame(index=target.index)
    for i in range(1, p + 1):
        table[f"y_lag{i}"] = target.shift(i)
    if exog is not None:
        for i in range(q):
            table[f"vix_lag{i}"] = exog.shift(i)
    table["target"] = target
    return table.dropna()


def network_forecast(target, exog, p, q):
    # Train a small neural network on the train period, then forecast each day
    # of the test period from its true past values
    table = make_lags(target, exog, p, q)
    train, test = dataset.split(table)
    inputs = [column for column in table.columns if column != "target"]

    network = MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYERS,
        max_iter=2000,
        early_stopping=True,
        random_state=0,
    )
    network.fit(train[inputs], train["target"])
    return pd.Series(network.predict(test[inputs]), index=test.index)


@dataclass
class ForecastComparison:
    # Log-volatility on the test period: the actual one and the four forecasts
    forecasts: pd.DataFrame  # columns actual, naive, AR, NAR, NARX
    p: int  # AR order, also the number of past days of volatility in the networks
    vix_lags: int  # VIX values given to the NARX: the previous day's and before


MODELS = ["naive", "AR", "NAR", "NARX"]


def compare(vol, vix):
    # Fit the AR, NAR and NARX models of one stock on the train period and forecast
    # each day of the test period. vol is the Parkinson volatility of the stock, vix
    # the VIX of the previous day, on the same dates.
    log_vol = np.log(vol)
    train, test = dataset.split(log_vol)
    if test.empty or len(train) < 2 * ar_model.MAX_ORDER:
        raise ValueError(
            f"Need train days before {config.TEST_START} and test days after it, got "
            f"{len(train)} and {len(test)}"
        )

    # The VIX goes from about 9 to 83: take its log and standardise it with the
    # train period only, so the network gets inputs of similar sizes
    log_vix = np.log(vix)
    vix_train, _ = dataset.split(log_vix)
    vix_scaled = (log_vix - vix_train.mean()) / vix_train.std()

    # Yule-Walker assumes a zero-mean series: centre with the train mean only
    mean = train.mean()
    centred = log_vol - mean

    p = ar_model.choose_order(train - mean, ar_model.MAX_ORDER)
    a, sigma2 = ar_model.yule_walker(train - mean, p)

    forecasts = pd.DataFrame(
        {
            "actual": centred[test.index],
            "naive": centred.shift(1)[test.index],  # tomorrow = today
            "AR": ar_model.forecast(centred, a)[test.index],
            # NAR: the network with the past volatility only. NARX: with the VIX too.
            "NAR": network_forecast(centred, None, p, VIX_LAGS),
            "NARX": network_forecast(centred, vix_scaled, p, VIX_LAGS),
        }
    )
    # Back to the level of the log-volatility; the errors do not change
    return ForecastComparison(forecasts + mean, p, VIX_LAGS)


def metrics(forecasts):
    # RMSE and MAE of each model against the actual log-volatility
    actual = forecasts["actual"]
    return pd.DataFrame(
        {
            "RMSE": [ar_model.rmse(actual, forecasts[m]) for m in MODELS],
            "MAE": [ar_model.mae(actual, forecasts[m]) for m in MODELS],
        },
        index=MODELS,
    )


def main():
    returns, vol, vix = dataset.build_dataset()

    tables = {}
    orders = {}
    for ticker, name in config.TICKERS.items():
        result = compare(vol[ticker], vix)
        tables[name] = metrics(result.forecasts)
        orders[name] = result.p

    for title in ["RMSE", "MAE"]:
        print(f"{title} on the test period, in log-volatility")
        print("Stock               p   naive      AR     NAR    NARX")
        for name, table in tables.items():
            print(
                f"{name:<18}{orders[name]:>3}"
                + "".join(f"{value:>8.3f}" for value in table[title])
            )
        print()


if __name__ == "__main__":
    main()
