"""Draw the ACF, PACF, power spectral density and spectrogram of the returns
and of the volatility of each stock.

Run with: uv run python -m yule.figures
"""

import matplotlib.pyplot as plt
import numpy as np

from yule import config, dataset, spectral

MAX_LAG = 40
NPERSEG_PSD = 256  # about one year of trading days
NPERSEG_SPECTROGRAM = 64  # about three months


def plot_analysis(series, title, path):
    # Lags inside this band are not significantly different from zero
    band = 1.96 / np.sqrt(len(series))
    lags = np.arange(MAX_LAG + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].stem(lags, spectral.acf(series, MAX_LAG))
    axes[0, 0].axhspan(-band, band, alpha=0.2)
    axes[0, 0].set_title("ACF")
    axes[0, 0].set_xlabel("lag (trading days)")

    axes[0, 1].stem(lags, spectral.pacf(series, MAX_LAG))
    axes[0, 1].axhspan(-band, band, alpha=0.2)
    axes[0, 1].set_title("PACF")
    axes[0, 1].set_xlabel("lag (trading days)")

    frequencies, power = spectral.psd(series, NPERSEG_PSD)
    axes[1, 0].semilogy(frequencies, power)
    axes[1, 0].set_title("Power spectral density")
    axes[1, 0].set_xlabel("frequency (cycles per trading day)")

    frequencies, times, power = spectral.spectrogram_series(series, NPERSEG_SPECTROGRAM)
    # times are positions in the series: turn them into dates for the x axis
    dates = series.index[times.astype(int)]
    axes[1, 1].pcolormesh(dates, frequencies, np.log10(power), shading="auto")
    axes[1, 1].set_title("Spectrogram (log10 of the power)")
    axes[1, 1].set_ylabel("frequency (cycles per trading day)")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    returns, vol, vix = dataset.build_dataset()
    config.FIGURES_DIR.mkdir(exist_ok=True)

    for ticker, name in config.TICKERS.items():
        plot_analysis(
            returns[ticker],
            f"{name}: daily log-returns",
            config.FIGURES_DIR / f"{ticker}_returns.png",
        )
        plot_analysis(
            vol[ticker],
            f"{name}: daily volatility (Parkinson)",
            config.FIGURES_DIR / f"{ticker}_volatility.png",
        )

    print(f"{2 * len(config.TICKERS)} figures written to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
