import math

import numpy as np
import pandas as pd

from yule.config import PATH_DATA, TEST_START, TICKERS


def read_raw(name):
    data = pd.read_csv(PATH_DATA / (name + ".csv"), index_col="Date", parse_dates=True)
    return data


def missing_files():
    # The raw files that python -m yule.download_data should have written
    paths = [PATH_DATA / (name + ".csv") for name in [*TICKERS, "VIX"]]
    return [path for path in paths if not path.exists()]


def load_prices(column):
    prices_list = []
    if column not in ["Close", "High", "Low"]:
        raise ValueError(f"Accepted column names are Close, High or Low, not {column}")
    for ticker in list(TICKERS):
        data = read_raw(ticker)
        prices_list.append(data[column])
    # join="inner" keeps only the days where every stock has a price
    prices = pd.concat(prices_list, axis=1, keys=list(TICKERS), join="inner")
    return prices


def log_returns(close):
    returns = np.log(close).diff().iloc[1:]
    return returns


def volatility(high, low):
    # Parkinson estimator: the volatility of a day from its high and low.
    # Less noisy than the absolute return, and no overlapping windows like a
    # rolling standard deviation. It misses what happens overnight.
    vol = (np.log(high / low)) / (2 * math.sqrt(np.log(2)))
    # Drop the first day to get the same dates as the returns. A zero range is a day
    # Yahoo filled with the previous close: treat it as missing, use the day before.
    vol = vol.iloc[1:].replace(0, np.nan).ffill()
    return vol


def vix_previous_day(vix_close, dates):
    # The VIX closes in New York after the Swiss market, so for each Swiss day
    # we take the last VIX close strictly before that day
    swiss_days = pd.DataFrame({"Date": dates})
    vix = pd.DataFrame({"Date": vix_close.index, "VIX": vix_close.values})
    merged = pd.merge_asof(swiss_days, vix, on="Date", allow_exact_matches=False)
    return merged.set_index("Date")["VIX"]


def split(table):
    cutoff = pd.Timestamp(TEST_START)
    train = table[table.index < cutoff]
    test = table[table.index >= cutoff]
    return train, test


def build_dataset():
    close = load_prices("Close")
    high = load_prices("High")
    low = load_prices("Low")
    returns = log_returns(close)
    vol = volatility(high, low)
    vix_raw = read_raw("VIX")
    vix_close = vix_raw["Close"]
    vix = vix_previous_day(vix_close, returns.index)
    return returns, vol, vix


def select(returns, vol, vix, tickers, start, end):
    # Keep the chosen stocks and the days from start to end, both included
    days = slice(pd.Timestamp(start), pd.Timestamp(end))
    return returns.loc[days, tickers], vol.loc[days, tickers], vix.loc[days]
