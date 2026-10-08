"""Download the daily data of the four stocks and of the VIX from Yahoo Finance.

Run with: uv run python -m yule.download_data
"""

from datetime import timedelta

import yfinance as yf

from yule import config


def download(symbol):
    # yfinance does not include the end date, so we add one day.
    data = yf.download(
        symbol,
        start=config.DATE_START,
        end=config.DATE_END + timedelta(days=1),
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
    )
    if data.empty:
        raise RuntimeError(f"Download failed for {symbol}")
    return data


def save(all_data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # Write every file under a temporary name first, then rename them,
    # so a crash never leaves a half-written CSV
    for name, data in all_data.items():
        data.to_csv(folder / f"{name}.csv.tmp")
    for name in all_data:
        (folder / f"{name}.csv.tmp").replace(folder / f"{name}.csv")


def main():
    symbols = list(config.TICKERS) + [config.VIX]

    # Download everything before writing anything. If one download fails,
    # no file is changed
    all_data = {}
    for symbol in symbols:
        name = symbol.replace("^", "")  # "^VIX" -> "VIX"
        all_data[name] = download(symbol)

    save(all_data, config.PATH_DATA)
    print(f"{len(all_data)} files written to {config.PATH_DATA}")


if __name__ == "__main__":
    main()
