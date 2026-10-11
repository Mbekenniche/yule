import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from yule import ar_model, config, dataset

VIX_LAGS = 2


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
        hidden_layer_sizes=(10,), max_iter=2000, early_stopping=True, random_state=0
    )
    network.fit(train[inputs], train["target"])
    return pd.Series(network.predict(test[inputs]), index=test.index)


def main():
    returns, vol, vix = dataset.build_dataset()
    log_vol = np.log(vol)

    # The VIX goes from about 9 to 83: take its log and standardise it with the
    # train period only, so the network gets inputs of similar sizes
    log_vix = np.log(vix)
    vix_train, vix_test = dataset.split(log_vix)
    vix_scaled = (log_vix - vix_train.mean()) / vix_train.std()

    rmse_rows = []
    mae_rows = []
    for ticker, name in config.TICKERS.items():
        train, test = dataset.split(log_vol[ticker])
        mean = train.mean()
        centred = log_vol[ticker] - mean
        actual = centred[test.index]

        naive = centred.shift(1)[test.index]  # tomorrow = today

        p = ar_model.choose_order(train - mean, ar_model.MAX_ORDER)
        a, sigma2 = ar_model.yule_walker(train - mean, p)
        ar = ar_model.forecast(centred, a)[test.index]

        # NAR: the network with the past volatility only. NARX: with the VIX too.
        nar = network_forecast(centred, None, p, VIX_LAGS)
        narx = network_forecast(centred, vix_scaled, p, VIX_LAGS)

        forecasts = [naive, ar, nar, narx]
        rmse_rows.append(
            f"{name:<18}{p:>3}"
            + "".join(f"{ar_model.rmse(actual, f):>8.3f}" for f in forecasts)
        )
        mae_rows.append(
            f"{name:<18}{p:>3}"
            + "".join(f"{ar_model.mae(actual, f):>8.3f}" for f in forecasts)
        )

    for title, rows in [("RMSE", rmse_rows), ("MAE", mae_rows)]:
        print(f"{title} on the test period, in log-volatility")
        print("Stock               p   naive      AR     NAR    NARX")
        for row in rows:
            print(row)
        print()


if __name__ == "__main__":
    main()
