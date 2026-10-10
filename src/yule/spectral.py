import numpy as np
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
