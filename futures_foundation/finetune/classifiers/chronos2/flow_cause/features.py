"""Per-day raw flow channels, price-sorted ladders and the feature cache.

Raw channels only (M7): aggressor volume, trades, print-size volume by fine
size bin, the price-sorted ``vap`` ladder, L1 touch sizes and the store flags.
No share, ratio, OFI or recent-normal channel is built here; per-fold fitted
quantities live in :mod:`.normalize`.

Time grid: one ET day is the minute grid 08:00-16:00 ET (480 minute opens).
A decision time ``t`` is a minute boundary; minute ``m`` (open ``t_m``) is
usable at ``t_m + 60 s``. Decisions run 09:35..16:00 (grid boundaries 95..480).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from . import store as flow_store
from .touch import read_touch_day

GRID_START = "08:00"
GRID_MINUTES = 480                 # opens 08:00 .. 15:59 ET
RTH_START_INDEX = 90               # 09:30 ET
FIRST_DECISION = 95                # 09:35 ET (first full hidden window)
LAST_DECISION = 480                # 16:00 ET
DECISIONS = np.arange(FIRST_DECISION, LAST_DECISION + 1)  # 386 boundaries
HIDDEN = 5
CONTEXT = 59                       # context minutes (t-64, t-5]
SIGMA_BARS = 64
SCALAR_NAMES = ("bv", "sv", "volume", "trades", "vwap", "high", "low",
                "sideless", "auction", "l1Events")
SC = {name: i for i, name in enumerate(SCALAR_NAMES)}
# Fine print-size bins (lower edges, contracts); per-fold buckets merge them.
SIZE_FINE_EDGES = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 200)
LADDER_CHANNELS = ("buy_at_p", "sell_at_p", "sell_at_p_minus_1")
FEATURES_VERSION = "chronos2_flow_cause_features_v1"


def _ladder_lookup(span: int = 400) -> np.ndarray:
    """Tick offset -> bin: overflow | 4t to -64 | 2t to -32 | 1t +-16 | 2t | 4t | overflow."""
    offsets = np.arange(-span, span + 1)
    bins = np.empty(len(offsets), dtype=np.int64)
    for i, k in enumerate(offsets):
        a = abs(int(k))
        if a <= 16:
            b = 25 + (k + 16)                      # 25..57
        elif a <= 32:
            j = (a - 17) // 2                      # 0..7
            b = 58 + j if k > 0 else 24 - j        # 58..65 / 17..24
        elif a <= 64:
            j = (a - 33) // 4
            b = 66 + j if k > 0 else 16 - j        # 66..73 / 9..16
        else:
            b = 74 if k > 0 else 8
        bins[i] = b
    # compact to 0..66 (bins 8..74 used)
    return bins - 8, span


_LOOKUP, _SPAN = _ladder_lookup()
LADDER_BINS = int(_LOOKUP.max() + 1)   # 67


def ladder_bin(offset_ticks: np.ndarray) -> np.ndarray:
    clipped = np.clip(offset_ticks, -_SPAN, _SPAN)
    return _LOOKUP[clipped + _SPAN]


def build_ladder(vap: np.ndarray, centre_price: float) -> np.ndarray:
    """``[3, LADDER_BINS]`` ladder of a price-sorted vap block around a centre."""
    out = np.zeros((3, LADDER_BINS), dtype=np.float64)
    if not len(vap) or not np.isfinite(centre_price):
        return out
    centre = int(round(centre_price / flow_store.TICK))
    ticks = np.rint(vap[:, 0] / flow_store.TICK).astype(np.int64)
    np.add.at(out[0], ladder_bin(ticks - centre), vap[:, flow_store.VAP_BUY])
    np.add.at(out[1], ladder_bin(ticks - centre), vap[:, flow_store.VAP_SELL])
    # sell-aggressor volume at p-1 aligned at p: the diagonal comparison
    np.add.at(out[2], ladder_bin(ticks + 1 - centre), vap[:, flow_store.VAP_SELL])
    return out


def merge_vap(blocks: list[np.ndarray]) -> np.ndarray:
    blocks = [block for block in blocks if len(block)]
    if not blocks:
        return np.zeros((0, 3))
    stacked = np.concatenate(blocks)
    ticks = np.rint(stacked[:, 0] / flow_store.TICK).astype(np.int64)
    unique, inverse = np.unique(ticks, return_inverse=True)
    out = np.zeros((len(unique), 3))
    out[:, 0] = unique * flow_store.TICK
    np.add.at(out[:, 1], inverse, stacked[:, 1])
    np.add.at(out[:, 2], inverse, stacked[:, 2])
    return out


def size_fine(rows) -> np.ndarray:
    out = np.zeros((2, len(SIZE_FINE_EDGES)), dtype=np.float64)
    if not rows:
        return out
    array = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    index = np.searchsorted(np.asarray(SIZE_FINE_EDGES), array[:, 0], side="right") - 1
    index = np.clip(index, 0, len(SIZE_FINE_EDGES) - 1)
    np.add.at(out[0], index, array[:, 1])
    np.add.at(out[1], index, array[:, 2])
    return out


def load_csv_bars(path: str | Path, end_exclusive: str) -> dict:
    """Load NQ 1-min bars (bar-open UTC) strictly before ``end_exclusive``.

    Read in chunks and stopped at the first chunk past the boundary, so bars
    on or after it (the sealed 2026 data) are never retained.
    """
    import pandas as pd

    cutoff = pd.Timestamp(end_exclusive, tz="UTC")
    parts = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        stamp = pd.to_datetime(chunk["datetime"], utc=True)
        keep = stamp < cutoff
        chunk = chunk.loc[keep]
        if len(chunk):
            epoch_ms = (stamp[keep] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
            parts.append((epoch_ms.to_numpy(np.int64),
                          chunk[["open", "high", "low", "close", "volume"]].to_numpy(np.float64)))
        if not keep.all():
            break
    times = np.concatenate([p[0] for p in parts])
    values = np.concatenate([p[1] for p in parts])
    if (np.diff(times) <= 0).any():
        raise RuntimeError("CSV timestamps not strictly increasing")
    if not np.isfinite(values).all():
        raise RuntimeError("non-finite CSV OHLCV")
    return {"t_ms": times, "ohlcv": values}


def csv_grid(bars: dict, grid_start_ms: int) -> np.ndarray:
    out = np.full((GRID_MINUTES, 5), np.nan)
    lo = np.searchsorted(bars["t_ms"], grid_start_ms)
    hi = np.searchsorted(bars["t_ms"], grid_start_ms + GRID_MINUTES * 60_000)
    index = (bars["t_ms"][lo:hi] - grid_start_ms) // 60_000
    out[index.astype(np.int64)] = bars["ohlcv"][lo:hi]
    return out


@dataclass(frozen=True)
class BuildPaths:
    store_root: str
    parquet_root: str


def build_day(day: str, paths: BuildPaths, csv_block: np.ndarray) -> dict:
    """All raw per-minute arrays of one ET day on the 08:00-16:00 grid."""
    store = flow_store.StoreIndex.open(paths.store_root)
    flow = flow_store.read_flow_day(store.flow_path(day))
    day_file = flow_store.read_day_file(store.day_path(day))
    grid0 = flow_store.et_minute_ms(date.fromisoformat(day), GRID_START)
    m = GRID_MINUTES
    present = np.zeros(m, dtype=bool)
    scal = np.full((m, len(SCALAR_NAMES)), np.nan)
    sizes = np.zeros((m, 2, len(SIZE_FINE_EDGES)), dtype=np.float32)
    ladder = np.zeros((m, 3, LADDER_BINS), dtype=np.float32)
    vaps: list[np.ndarray] = [np.zeros((0, 3))] * m
    index = (flow["t"] - grid0) // 60_000
    on_grid = np.flatnonzero((index >= 0) & (index < m) & ((flow["t"] - grid0) % 60_000 == 0))
    for row in on_grid:
        i = int(index[row])
        present[i] = True
        for name in SCALAR_NAMES:
            value = flow[name][row]
            scal[i, SC[name]] = np.nan if value is None else float(value)
        sizes[i] = size_fine(flow["sizes"][row])
        vaps[i] = flow["vap"][row]
        ladder[i] = build_ladder(vaps[i], scal[i, SC["vwap"]])
    touch, parity = read_touch_day(paths.parquet_root, day_file, grid0, m)
    decisions = len(DECISIONS)
    agg_ladder = np.zeros((decisions, 3, LADDER_BINS), dtype=np.float32)
    agg = np.full((decisions, 4), np.nan)        # vwap, high, low, volume
    for j, t in enumerate(DECISIONS):
        window = slice(t - HIDDEN, t)
        if not present[window].all():
            continue
        volume = scal[window, SC["volume"]]
        if volume.sum() <= 0:
            continue
        vwap = float((scal[window, SC["vwap"]] * volume).sum() / volume.sum())
        agg[j] = (vwap, scal[window, SC["high"]].max(), scal[window, SC["low"]].min(), volume.sum())
        agg_ladder[j] = build_ladder(merge_vap(vaps[t - HIDDEN:t]), vwap)
    rth = slice(RTH_START_INDEX, m)
    both = present[rth] & np.isfinite(csv_block[rth, 1])
    flow_range = (scal[rth, SC["high"]] - scal[rth, SC["low"]])[both]
    csv_range = (csv_block[rth, 1] - csv_block[rth, 2])[both]
    ratio = csv_block[rth, 4][both] / np.maximum(scal[rth, SC["volume"]][both], 1)
    clock = {
        "rth_minutes_both": int(both.sum()),
        "range_match": float(np.mean(np.abs(flow_range - csv_range) <= flow_store.TICK + 1e-9)) if both.any() else 0.0,
        "volume_ratio_median": float(np.median(ratio)) if both.any() else 0.0,
    }
    return {
        "date": day, "present": present, "scal": scal, "sizes": sizes,
        "ladder": ladder, "touch": touch.astype(np.float32), "csv": csv_block,
        "agg_ladder": agg_ladder, "agg": agg,
        "meta": {"parity": parity, "clock": clock, "identity": flow["identity"],
                 "contract": day_file.get("contract")},
    }


def _build_one(args):
    day, paths, csv_block, out_dir = args
    target = Path(out_dir) / f"{day}.npz"
    meta_path = Path(out_dir) / f"{day}.meta.json"
    if target.is_file() and meta_path.is_file():
        return day, json.loads(meta_path.read_text())
    result = build_day(day, paths, csv_block)
    meta = result.pop("meta")
    result.pop("date")
    tmp_meta = meta_path.with_name(f".{day}.meta.tmp")
    tmp_meta.write_text(json.dumps(meta, sort_keys=True))
    tmp_meta.replace(meta_path)                      # meta first; the npz marks the day done
    temporary = target.with_name(f".{day}.tmp.npz")
    np.savez(temporary, **result)
    temporary.replace(target)
    return day, meta


def build_feature_cache(days: list[str], paths: BuildPaths, bars: dict,
                        out_dir: str | Path, workers: int = 6) -> dict:
    """Build (or reuse) one ``.npz`` per day; returns ``{day: meta}``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for day in days:
        grid0 = flow_store.et_minute_ms(date.fromisoformat(day), GRID_START)
        jobs.append((day, paths, csv_grid(bars, grid0), str(out_dir)))
    metas = {}
    if workers <= 1:
        for job in jobs:
            day, meta = _build_one(job)
            metas[day] = meta
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for day, meta in pool.map(_build_one, jobs, chunksize=4):
                metas[day] = meta
    return metas


def feature_identity(*, store_manifest_sha: str, csv_sha: str, code_sha: str, days: list[str]) -> str:
    payload = json.dumps({
        "version": FEATURES_VERSION, "store": store_manifest_sha, "csv": csv_sha,
        "code": code_sha, "days": days, "grid": [GRID_START, GRID_MINUTES],
        "ladder_bins": LADDER_BINS, "size_fine": SIZE_FINE_EDGES,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def code_identity(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()
