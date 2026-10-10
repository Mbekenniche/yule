import numpy as np
from statsmodels.tsa.stattools import acf as statsmodels_acf

from yule import spectral


def test_acf_matches_statsmodels():
    # A series with a non-zero mean and some memory (each value shares a noise
    # term with the next one), so the test checks the centring and the lags
    noise = np.random.default_rng(0).normal(size=501)
    series = 3 + noise[1:] + noise[:-1]

    ours = spectral.acf(series, 20)
    theirs = statsmodels_acf(series, nlags=20)

    assert np.allclose(ours, theirs, atol=1e-8)
