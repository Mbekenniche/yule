import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import yule_walker as statsmodels_yule_walker

from yule import ar_model


def simulate_tp3_ar2(n):
    # AR(2) of TP3: y[k] + b1*y[k-1] + b2*y[k-2] = z[k], [b1, b2] = [-1.6674, 0.9025]
    z = np.random.default_rng(0).normal(size=n)
    y = np.zeros(n)
    for k in range(2, n):
        y[k] = z[k] + 1.6674 * y[k - 1] - 0.9025 * y[k - 2]
    return y


def test_yule_walker_recovers_the_tp3_ar2():
    a, sigma2 = ar_model.yule_walker(simulate_tp3_ar2(10000), 2)

    assert abs(a[0] - (-1.6674)) < 0.05
    assert abs(a[1] - 0.9025) < 0.05


def test_yule_walker_matches_statsmodels():
    series = simulate_tp3_ar2(10000)

    a, sigma2 = ar_model.yule_walker(series, 2)
    # statsmodels uses the opposite sign and gives the standard deviation of the noise
    rho, sigma = statsmodels_yule_walker(
        series, order=2, method="mle", result_object=False
    )

    assert np.allclose(a, -rho, atol=1e-8)
    assert np.isclose(sigma2, sigma**2, atol=1e-8)


def test_forecast_uses_the_previous_day():
    # AR(1) with a1 = -0.5: y_hat[k] = 0.5 * y[k-1]
    series = pd.Series([1.0, 2.0, 3.0])

    prediction = ar_model.forecast(series, [-0.5])

    assert np.isnan(prediction[0])
    assert list(prediction[1:]) == [0.5, 1.0]
