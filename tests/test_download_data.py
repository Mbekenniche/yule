from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from yule import config, download_data

SAMPLE = Path(__file__).parent / "fixtures" / "NESN.SW.csv"


def read_sample():
    return pd.read_csv(SAMPLE, index_col="Date", parse_dates=True)


def test_download_includes_the_last_day(monkeypatch):
    calls = []

    def fake_yf_download(symbol, **kwargs):
        calls.append(kwargs)
        return read_sample()

    monkeypatch.setattr(download_data.yf, "download", fake_yf_download)
    download_data.download("NESN.SW")

    assert calls[0]["end"] == config.DATE_END + timedelta(days=1)


def test_download_fails_when_yahoo_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        download_data.yf, "download", lambda symbol, **kwargs: pd.DataFrame()
    )

    with pytest.raises(RuntimeError):
        download_data.download("NESN.SW")


def test_save_writes_one_csv_per_symbol(tmp_path):
    sample = read_sample()
    download_data.save({"NESN.SW": sample, "VIX": sample}, tmp_path)

    assert sorted(f.name for f in tmp_path.iterdir()) == ["NESN.SW.csv", "VIX.csv"]
    saved = pd.read_csv(tmp_path / "NESN.SW.csv", index_col="Date", parse_dates=True)
    assert saved.equals(sample)


def test_nothing_is_written_when_one_download_fails(tmp_path, monkeypatch):
    def fake_download(symbol):
        if symbol == config.VIX:
            raise RuntimeError("Download failed")
        return read_sample()

    monkeypatch.setattr(download_data, "download", fake_download)
    monkeypatch.setattr(config, "PATH_DATA", tmp_path)

    with pytest.raises(RuntimeError):
        download_data.main()
    assert list(tmp_path.iterdir()) == []
