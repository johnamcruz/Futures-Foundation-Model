"""1-minute NQ bars from L1 trade prints, in the ``NQ_1min.csv`` convention (torch-free).

Convention of ``NQ_1min.csv`` (``databento/build_continuous.py``, schema ``ffm_continuous_contract_v1``):
rows labelled by the bar's open minute in UTC (``YYYY-MM-DD HH:MM:SS+00:00``), OHLCV of one outright
contract, only minutes that traded (``resample(...).dropna()``), every Globex hour, back-adjusted onto the
newest contract: at each roll every earlier price gets ``+= spread`` (new minus old).

Here the source is the vendor L1 stream (``nq_l2_parquet/l1``, type 2 = trade, ``ts`` UTC), which carries
one contract at a time and switches at 00:00 ET (the reviewed roll table of the replay store). A bar is
the first/max/min/last price and the summed size of the trade prints whose ``ts`` falls in its minute, in
file order.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
TICK = 0.25
MIN_US = 60_000_000
TRADE = 2
COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Segment:
    """The raw stream is on ``contract`` for ``start_utc <= t < end_utc``; its bars get ``+ offset``."""
    contract: str
    start_utc: datetime
    end_utc: datetime
    offset: float


def months_between(start_utc: datetime, end_utc: datetime) -> list[str]:
    """``YYYYMM`` files whose ET days can hold ``[start, end)`` (one month either side is cheap and safe)."""
    lo = (start_utc - timedelta(days=1)).replace(day=1)
    out, cur = [], datetime(lo.year, lo.month, 1)
    stop = end_utc.replace(tzinfo=None) + timedelta(days=1)
    while cur < stop:
        out.append(f"{cur.year}{cur.month:02d}")
        cur = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    return out


def read_trades(parquet_root: str | Path, start_utc: datetime, end_utc: datetime) -> dict:
    """Trade prints ``start <= ts < end`` (UTC), file order, as ``ts_us``/``price``/``vol`` arrays."""
    import pyarrow.parquet as pq

    naive = [t.astimezone(timezone.utc).replace(tzinfo=None) for t in (start_utc, end_utc)]
    parts = []
    for month in months_between(*naive):
        path = Path(parquet_root) / "l1" / f"{month}.parquet"
        if not path.is_file():
            continue
        table = pq.read_table(path, columns=["ts", "type", "price", "vol"],
                              filters=[("type", "=", TRADE), ("ts", ">=", naive[0]), ("ts", "<", naive[1])])
        if table.num_rows:
            parts.append(table)
    if not parts:
        return {"ts_us": np.zeros(0, np.int64), "price": np.zeros(0), "vol": np.zeros(0)}
    ts = np.concatenate([p.column("ts").cast("int64").to_numpy() for p in parts])
    price = np.concatenate([p.column("price").to_numpy() for p in parts]).astype(np.float64)
    vol = np.concatenate([p.column("vol").to_numpy() for p in parts]).astype(np.float64)
    order = np.argsort(ts, kind="stable")          # files are ascending; stable keeps same-ts file order
    return {"ts_us": ts[order], "price": price[order], "vol": vol[order]}


def minute_bars(ts_us: np.ndarray, price: np.ndarray, vol: np.ndarray) -> dict:
    """OHLCV per traded minute (open-labelled); ``t_ms`` ascending, minutes with no print absent."""
    if len(ts_us) == 0:
        return {"t_ms": np.zeros(0, np.int64), "ohlcv": np.zeros((0, 5))}
    if (np.diff(ts_us) < 0).any():
        raise ValueError("trade timestamps must be sorted")
    minute = ts_us // MIN_US
    starts = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
    ends = np.r_[starts[1:], len(minute)] - 1
    ohlcv = np.column_stack([
        price[starts], np.maximum.reduceat(price, starts), np.minimum.reduceat(price, starts),
        price[ends], np.add.reduceat(vol, starts)])
    return {"t_ms": minute[starts].astype(np.int64) * 60_000, "ohlcv": ohlcv}


def globex_mask(t_ms: np.ndarray, closed_trade_dates: frozenset[str] = frozenset()) -> np.ndarray:
    """Minutes inside CME Globex hours (Sun 18:00 ET -> Fri 17:00 ET, daily 17:00-18:00 ET break), not on a
    closed trade date (whose session is the evening before from 18:00 ET plus the day itself)."""
    out = np.zeros(len(t_ms), dtype=bool)
    for i, t in enumerate(t_ms):
        local = datetime.fromtimestamp(t / 1000, tz=timezone.utc).astimezone(ET)
        minute = local.hour * 60 + local.minute
        dow = local.weekday()                    # Mon 0 .. Sun 6
        evening = minute >= 18 * 60
        if 17 * 60 <= minute < 18 * 60 or dow == 5 or (dow == 6 and not evening) or (dow == 4 and evening):
            continue
        trade_date = (local + timedelta(days=1)).date() if evening else local.date()
        out[i] = trade_date.isoformat() not in closed_trade_dates
    return out


def apply_segments(bars: dict, segments: list[Segment]) -> tuple[dict, np.ndarray]:
    """Back-adjust: each bar gets its segment's offset (bars outside every segment are dropped).

    Returns the adjusted bars and the per-bar contract code.
    """
    t = bars["t_ms"]
    keep = np.zeros(len(t), dtype=bool)
    offset = np.zeros(len(t))
    code = np.empty(len(t), dtype=object)
    for seg in segments:
        lo, hi = (int(x.timestamp() * 1000) for x in (seg.start_utc, seg.end_utc))
        inside = (t >= lo) & (t < hi)
        if (keep & inside).any():
            raise ValueError(f"segments overlap at {seg.contract}")
        keep |= inside
        offset[inside] = seg.offset
        code[inside] = seg.contract
    out = bars["ohlcv"][keep].copy()
    out[:, :4] += offset[keep][:, None]
    return {"t_ms": t[keep], "ohlcv": out}, code[keep]


def offsets_from_spreads(anchor_contract: str, anchor_offset: float, rolls: list[dict]) -> dict[str, float]:
    """Contract -> additive offset, walking back from ``anchor_contract``: ``off_old = off_new + spread``
    (``spread`` = new minus old at the roll, the manifest's sign)."""
    offsets = {anchor_contract: float(anchor_offset)}
    for roll in sorted(rolls, key=lambda r: r["at"], reverse=True):
        if roll["to"] not in offsets:
            raise ValueError(f"roll {roll['from']}->{roll['to']} is not chained to {anchor_contract}")
        offsets[roll["from"]] = offsets[roll["to"]] + float(roll["spread"])
    return offsets


def rth_mask(t_ms: np.ndarray) -> np.ndarray:
    """Bars opening 09:30 <= ET < 16:00 on weekdays."""
    out = np.zeros(len(t_ms), dtype=bool)
    for i, t in enumerate(t_ms):
        local = datetime.fromtimestamp(t / 1000, tz=timezone.utc).astimezone(ET)
        minute = local.hour * 60 + local.minute
        out[i] = local.weekday() < 5 and 570 <= minute < 960
    return out


def compare_bars(ours: dict, ref: dict, mask_ms=None) -> dict:
    """Bar-by-bar agreement on the minutes both have (optionally restricted by ``mask_ms(t_ms) -> bool``)."""
    common, i_ours, i_ref = np.intersect1d(ours["t_ms"], ref["t_ms"], return_indices=True)
    only_ours = np.setdiff1d(ours["t_ms"], ref["t_ms"])
    only_ref = np.setdiff1d(ref["t_ms"], ours["t_ms"])
    if mask_ms is not None:
        keep = mask_ms(common)
        common, i_ours, i_ref = common[keep], i_ours[keep], i_ref[keep]
        only_ours, only_ref = only_ours[mask_ms(only_ours)], only_ref[mask_ms(only_ref)]
    a, b = ours["ohlcv"][i_ours], ref["ohlcv"][i_ref]
    diff = np.abs(a[:, :4] - b[:, :4])
    worst = diff.max(axis=1) if len(diff) else np.zeros(0)
    vol_a, vol_b = a[:, 4], b[:, 4]

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")

    lag = {}
    for k in (-1, 1):                       # label check: ours shifted by k minutes against the reference
        shifted = {"t_ms": ours["t_ms"] + k * 60_000, "ohlcv": ours["ohlcv"]}
        c2, j_o, j_r = np.intersect1d(shifted["t_ms"], ref["t_ms"], return_indices=True)
        if mask_ms is not None:
            keep2 = mask_ms(c2)
            j_o, j_r = j_o[keep2], j_r[keep2]
        lag[str(k)] = corr(shifted["ohlcv"][j_o, 4], ref["ohlcv"][j_r, 4])
    n = len(common)
    return {
        "bars_common": int(n), "bars_only_ours": int(len(only_ours)), "bars_only_ref": int(len(only_ref)),
        "ohlc_exact": float((worst == 0).mean()) if n else float("nan"),
        "ohlc_within_1_tick": float((worst <= TICK + 1e-9).mean()) if n else float("nan"),
        "per_field_exact": {name: float((diff[:, j] == 0).mean()) for j, name in enumerate(COLUMNS[:4])} if n else {},
        "close_within_1_tick": float((diff[:, 3] <= TICK + 1e-9).mean()) if n else float("nan"),
        "hl_within_1_tick": float((diff[:, 1:3].max(axis=1) <= TICK + 1e-9).mean()) if n else float("nan"),
        "volume_corr": corr(vol_a, vol_b), "volume_corr_lag": lag,
        "volume_exact": float((vol_a == vol_b).mean()) if n else float("nan"),
        "volume_ratio_median": float(np.median(vol_b / np.maximum(vol_a, 1))) if n else float("nan"),
        "worst_ohlc_ticks_p99": float(np.quantile(worst, 0.99) / TICK) if n else float("nan"),
    }


def offset_by_contract(ours_raw: dict, ref: dict, contract_of_ours: np.ndarray) -> dict:
    """Per raw contract: median and modal share of (reference close - raw close) on common minutes."""
    common, i_ours, i_ref = np.intersect1d(ours_raw["t_ms"], ref["t_ms"], return_indices=True)
    delta = ref["ohlcv"][i_ref, 3] - ours_raw["ohlcv"][i_ours, 3]
    out = {}
    for code in sorted(set(contract_of_ours[i_ours])):
        d = delta[contract_of_ours[i_ours] == code]
        med = float(np.median(d))
        out[code] = {"median": med, "share_at_median": float(np.mean(d == med)), "n": int(len(d))}
    return out


def to_csv_rows(bars: dict) -> list[str]:
    """CSV lines in the ``NQ_1min.csv`` text format (pandas ``to_csv`` of float64 columns)."""
    lines = []
    for t, row in zip(bars["t_ms"], bars["ohlcv"]):
        stamp = datetime.fromtimestamp(int(t) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")
        lines.append(stamp + "," + ",".join(repr(float(v)) for v in row))
    return lines
