"""Trade-print -> 1-minute bars in the NQ_1min.csv convention (synthetic fixtures only)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from futures_foundation.flow_data_ext import bars as B

T0 = int(datetime(2021, 1, 5, 15, 0, tzinfo=timezone.utc).timestamp() * 1_000_000)   # 10:00 ET Tue


def _bars():
    ts = np.array([T0, T0 + 1, T0 + 30_000_000, T0 + 59_999_999, T0 + 60_000_000, T0 + 61_000_000])
    price = np.array([100.0, 101.0, 99.0, 100.5, 102.0, 101.75])
    vol = np.array([1.0, 2, 3, 1, 4, 1])
    return B.minute_bars(ts, price, vol)


def test_minute_bars_open_labelled_first_max_min_last_sum():
    b = _bars()
    assert list(b["t_ms"]) == [T0 // 1000, T0 // 1000 + 60_000]
    assert b["ohlcv"][0].tolist() == [100.0, 101.0, 99.0, 100.5, 7.0]
    assert b["ohlcv"][1].tolist() == [102.0, 102.0, 101.75, 101.75, 5.0]


def test_minute_bars_refuses_unsorted():
    with pytest.raises(ValueError):
        B.minute_bars(np.array([2, 1]), np.array([1.0, 1]), np.array([1.0, 1]))


def test_globex_mask_break_weekend_and_closed_dates():
    ms = lambda y, m, d, h, mi: int(datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp() * 1000)
    t = np.array([ms(2021, 1, 5, 22, 30),    # 17:30 ET break
                  ms(2021, 1, 5, 23, 0),     # 18:00 ET Tue evening
                  ms(2021, 1, 9, 15, 0),     # Saturday
                  ms(2021, 1, 10, 22, 0),    # Sun 17:00 ET
                  ms(2021, 1, 10, 23, 0),    # Sun 18:00 ET
                  ms(2020, 12, 24, 23, 30)])  # evening of closed 12-25
    assert B.globex_mask(t, frozenset({"2020-12-25"})).tolist() == [False, True, False, False, True, False]


def test_offsets_chain_back_with_manifest_sign():
    rolls = [{"from": "Z20", "to": "H21", "at": "2020-12-10", "spread": -1.5},
             {"from": "H21", "to": "M21", "at": "2021-03-11", "spread": -10.5}]
    assert B.offsets_from_spreads("M21", 3336.25, rolls) == {"M21": 3336.25, "H21": 3325.75, "Z20": 3324.25}


def test_apply_segments_and_compare():
    b = _bars()
    seg = B.Segment("H21", datetime(2021, 1, 1, tzinfo=timezone.utc), datetime(2021, 2, 1, tzinfo=timezone.utc), 10.0)
    adj, code = B.apply_segments(b, [seg])
    assert adj["ohlcv"][0, :4].tolist() == [110.0, 111.0, 109.0, 110.5] and adj["ohlcv"][0, 4] == 7.0
    assert list(code) == ["H21", "H21"]
    ref = {"t_ms": adj["t_ms"].copy(), "ohlcv": adj["ohlcv"].copy()}
    ref["ohlcv"][1, 0] += 0.5                       # one open two ticks off
    r = B.compare_bars(adj, ref)
    assert r["bars_common"] == 2 and r["ohlc_exact"] == 0.5 and r["ohlc_within_1_tick"] == 0.5
    off = B.offset_by_contract(b, ref, np.array(["H21", "H21"]))
    assert off["H21"]["median"] == 10.0


def test_csv_text_format():
    line = B.to_csv_rows({"t_ms": np.array([T0 // 1000]), "ohlcv": np.array([[17256.0, 17256.0, 17242.75, 17252.75, 466.0]])})
    assert line == ["2021-01-05 15:00:00+00:00,17256.0,17256.0,17242.75,17252.75,466.0"]
