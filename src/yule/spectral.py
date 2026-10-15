from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import spectrogram, welch
from statsmodels.tsa import stattools


def acf(series, maxlag):
    # How much the series looks like itself m days earlier, for m = 0 to maxlag
    series = np.asarray(series)
    series = series - series.mean()
    N = len(series)
    R = np.array([np.sum(series[: N - m] * series[m:]) / N for m in range(maxlag + 1)])
    return R / R[0]


def pacf(series, maxlag):
    # Direct link between today and m days ago, once the days in between are
    # taken into account. "ywm" uses the autocovariance in 1/N, like acf above.
    return stattools.pacf(series, nlags=maxlag, method="ywm")


def psd(series, nperseg):
    # Power spectral density (Welch), frequencies in cycles per trading day
    series = np.asarray(series)
    return welch(series, fs=1, nperseg=nperseg)


def spectrogram_series(series, nperseg):
    # Power spectral density on sliding windows, to see how it changes over time
    series = np.asarray(series)
    return spectrogram(series, nperseg=nperseg, fs=1)


@dataclass
class SpectralAnalysis:
    lags: np.ndarray
    acf: np.ndarray
    pacf: np.ndarray
    band: float  # lags inside +-band are not significantly different from zero
    frequencies: np.ndarray  # PSD, cycles per trading day
    power: np.ndarray
    spectrogram_dates: pd.DatetimeIndex
    spectrogram_frequencies: np.ndarray
    spectrogram_log_power: np.ndarray  # log10, frequencies x dates


def analyse(series, max_lag=40, nperseg_psd=256, nperseg_spectrogram=64):
    # Everything the spectral view of the dashboard shows, for one series with dates.
    # The PSD window is shortened when the series is shorter than it; the spectrogram
    # window is the user's choice and must fit in the series.
    size = len(series)
    if nperseg_spectrogram > size:
        raise ValueError(
            f"The spectrogram window ({nperseg_spectrogram}) is longer than the "
            f"series ({size} days)"
        )
    if max_lag >= size // 2:
        raise ValueError(f"Need at least {2 * max_lag + 2} days for {max_lag} lags")
    frequencies, power = psd(series, min(nperseg_psd, size))
    spec_frequencies, times, spec_power = spectrogram_series(
        series, nperseg_spectrogram
    )
    return SpectralAnalysis(
        lags=np.arange(max_lag + 1),
        acf=acf(series, max_lag),
        pacf=pacf(series, max_lag),
        band=1.96 / np.sqrt(size),
        frequencies=frequencies,
        power=power,
        # times are positions in the series (window centres): turn them into dates
        spectrogram_dates=series.index[times.astype(int)],
        spectrogram_frequencies=spec_frequencies,
        spectrogram_log_power=np.log10(spec_power),
    )
