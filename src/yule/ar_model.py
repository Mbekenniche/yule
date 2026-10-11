"""AR(p) model of the log-volatility, fitted with Yule-Walker.

Run with: uv run python -m yule.ar_model
"""

import numpy as np
from scipy.linalg import solve, toeplitz

from yule import config, dataset, spectral

MAX_ORDER = 20


def yule_walker(series, p):
    # Course convention: y[k] + a1*y[k-1] + ... + ap*y[k-p] = z[k]
    series = np.asarray(series)

    # Autocorrelations rho[0] = 1, rho[1], ..., rho[p]
    rho = spectral.acf(series, p)

    # Yule-Walker system: R a = -r
    # R is the p x p matrix of the autocorrelations, r = [rho[1], ..., rho[p]]
    R = toeplitz(rho[:p])
    r = rho[1 : p + 1]
    a = solve(R, -r)

    # Variance of the noise z
    sigma2 = np.var(series) * (1 + np.dot(a, r))
    return a, sigma2


def choose_order(series, max_p):
    # BIC = n*log(sigma2) + p*log(n): the smaller, the better.
    # Like the AIC, but it penalises large orders more, so the model stays small.
    n = len(series)
    best_p = 1
    best_bic = None
    for p in range(1, max_p + 1):
        a, sigma2 = yule_walker(series, p)
        bic = n * np.log(sigma2) + p * np.log(n)
        if best_bic is None or bic < best_bic:
            best_p = p
            best_bic = bic
    return best_p


def forecast(series, a):
    # One-step-ahead forecast: y_hat[k] = -a1*y[k-1] - ... - ap*y[k-p],
    # always computed from the true past values
    prediction = 0
    for i in range(len(a)):
        prediction = prediction - a[i] * series.shift(i + 1)
    return prediction


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def main():
    returns, vol, vix = dataset.build_dataset()
    # The volatility is positive and very skewed: its log is closer to a Gaussian,
    # which is what the AR model assumes
    log_vol = np.log(vol)

    print("Errors on the test period, in log-volatility")
    print("Stock               p  RMSE AR  RMSE naive  MAE AR  MAE naive")
    for ticker, name in config.TICKERS.items():
        train, test = dataset.split(log_vol[ticker])

        # Yule-Walker assumes a zero-mean series: centre with the train mean only
        mean = train.mean()
        centred = log_vol[ticker] - mean
        p = choose_order(train - mean, MAX_ORDER)
        a, sigma2 = yule_walker(train - mean, p)

        actual = centred[test.index]
        prediction = forecast(centred, a)[test.index]
        naive = centred.shift(1)[test.index]  # tomorrow = today

        print(
            f"{name:<18}{p:>3}"
            f"{rmse(actual, prediction):>9.3f}{rmse(actual, naive):>12.3f}"
            f"{mae(actual, prediction):>8.3f}{mae(actual, naive):>11.3f}"
        )


if __name__ == "__main__":
    main()
