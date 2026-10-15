import numpy as np
import pandas as pd
import pytest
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


def dated(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)))


def test_analyse_gives_every_panel():
    series = dated(np.random.default_rng(0).normal(size=600))

    result = spectral.analyse(series, max_lag=30, nperseg_spectrogram=64)

    assert len(result.acf) == len(result.pacf) == len(result.lags) == 31
    assert result.acf[0] == pytest.approx(1)
    assert result.band == pytest.approx(1.96 / np.sqrt(600))
    assert len(result.frequencies) == 256 // 2 + 1
    assert result.spectrogram_log_power.shape == (
        len(result.spectrogram_frequencies),
        len(result.spectrogram_dates),
    )
    assert result.spectrogram_dates.isin(series.index).all()


def test_the_spectrogram_window_sets_the_frequency_resolution():
    series = dated(np.random.default_rng(0).normal(size=600))

    short = spectral.analyse(series, nperseg_spectrogram=32)
    long = spectral.analyse(series, nperseg_spectrogram=128)

    # A longer window: more frequencies, fewer dates
    assert len(short.spectrogram_frequencies) == 17
    assert len(long.spectrogram_frequencies) == 65
    assert len(long.spectrogram_dates) < len(short.spectrogram_dates)


def test_the_psd_window_shrinks_on_a_short_series():
    series = dated(np.random.default_rng(0).normal(size=200))

    result = spectral.analyse(series, max_lag=20, nperseg_spectrogram=64)

    assert len(result.frequencies) == 200 // 2 + 1


def test_analyse_refuses_a_window_longer_than_the_series():
    series = dated(np.random.default_rng(0).normal(size=100))

    with pytest.raises(ValueError):
        spectral.analyse(series, max_lag=20, nperseg_spectrogram=128)
    with pytest.raises(ValueError):
        spectral.analyse(series, max_lag=60, nperseg_spectrogram=32)
