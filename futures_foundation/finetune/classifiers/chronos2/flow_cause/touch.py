"""L1 touch sizes per minute from the raw L1 parquet (torch-free).

Reads exactly the row group the store assigned to the ET day (``days/<date>``),
keeps only rows inside the day's Globex session ranges (the store's row rule)
and proves parity with the store's ``l1Kept`` count. Quote state resets at each
session range start, as the store's engine does. Only sizes are used; the touch
price is never an input.

Per minute ``[m, m+60s)`` four raw channels are produced: the time-weighted
mean bid and ask size (sampled each second) and the bid and ask size in force
at the minute's end. A minute with no quote in force is NaN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

L1_BID, L1_ASK = 0, 1
TOUCH_CHANNELS = ("bid_twm", "ask_twm", "bid_end", "ask_end")


def _state_at(times_ms: np.ndarray, values: np.ndarray, query_ms: np.ndarray,
              range_start_ms: float, *, strictly_before: bool) -> np.ndarray:
    if len(times_ms) == 0:
        return np.full(query_ms.shape, np.nan, dtype=np.float64)
    side = "left" if strictly_before else "right"
    index = np.searchsorted(times_ms, query_ms, side=side) - 1
    out = np.full(query_ms.shape, np.nan, dtype=np.float64)
    ok = index >= 0
    out[ok] = values[index[ok]]
    # A state set before the session range began does not carry (reset).
    stale = ok & (times_ms[np.clip(index, 0, None)] < range_start_ms)
    out[stale] = np.nan
    return out


def touch_from_rows(ts_us: np.ndarray, kind: np.ndarray, vol: np.ndarray,
                    sessions_ms: list[list[int]], grid_start_ms: int,
                    minutes: int) -> tuple[np.ndarray, int]:
    """Return ``[minutes, 4]`` touch channels and the in-session row count."""
    ts_ms = ts_us.astype(np.float64) / 1000.0
    in_session = np.zeros(len(ts_ms), dtype=bool)
    for start, end in sessions_ms:
        in_session |= (ts_ms >= start) & (ts_ms < end)
    kept = int(in_session.sum())
    grid_end = grid_start_ms + minutes * 60_000
    containing = [r for r in sessions_ms if r[0] <= grid_start_ms < r[1]]
    out = np.full((minutes, 4), np.nan, dtype=np.float64)
    if not containing:
        return out, kept
    range_start, range_end = containing[0]
    seconds = grid_start_ms + 1000.0 * np.arange(minutes * 60) + 500.0
    ends = grid_start_ms + 60_000.0 * (np.arange(minutes) + 1)
    live = (seconds < range_end).reshape(minutes, 60)
    for column, code in ((0, L1_BID), (1, L1_ASK)):
        select = in_session & (kind == code) & (ts_ms < grid_end)
        times, values = ts_ms[select], vol[select].astype(np.float64)
        sampled = _state_at(times, values, seconds, range_start, strictly_before=False)
        sampled = sampled.reshape(minutes, 60)
        sampled[~live] = np.nan
        with np.errstate(invalid="ignore"):
            count = np.isfinite(sampled).sum(1)
            mean = np.where(count > 0, np.nansum(sampled, 1) / np.maximum(count, 1), np.nan)
        out[:, column] = mean
        end_state = _state_at(times, values, ends, range_start, strictly_before=True)
        end_state[ends > range_end] = np.nan
        out[:, column + 2] = end_state
    return out, kept


def read_touch_day(parquet_root: str | Path, day_file: dict, grid_start_ms: int,
                   minutes: int) -> tuple[np.ndarray, dict]:
    """Touch channels for one ET day plus a parity record against the store."""
    import pyarrow.parquet as pq

    ref = day_file["l1"]
    handle = pq.ParquetFile(Path(parquet_root) / ref["file"])
    table = handle.read_row_group(int(ref["rowGroup"]), columns=["ts", "type", "vol"])
    if table.num_rows != int(ref["rows"]):
        raise RuntimeError(
            f"{day_file['date']}: L1 row group has {table.num_rows} rows, store says {ref['rows']}")
    ts = table.column("ts").to_numpy().astype("datetime64[us]").astype(np.int64)
    kind = table.column("type").to_numpy()
    vol = table.column("vol").to_numpy()
    if (np.diff(ts) < 0).any():
        order = np.argsort(ts, kind="stable")
        ts, kind, vol = ts[order], kind[order], vol[order]
    touch, kept = touch_from_rows(ts, kind, vol, day_file["sessions"], grid_start_ms, minutes)
    parity = {"kept": kept, "store_kept": int(ref["kept"]), "ok": kept == int(ref["kept"])}
    return touch, parity
