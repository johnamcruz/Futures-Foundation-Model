"""Raw per-minute order-book depth arrays on the 08:00-16:00 ET grid, plus per-span aggregates.

Built once per ET day from the reconstructed book (:mod:`.depth_book`) and cached beside the v2
feature cache. Raw sizes only (no ratio, imbalance or indicator). Minute ``m`` covers events with
``t_m <= ts < t_m + 60 s``; every snapshot is the state after the events with ``ts <`` its time.

Per minute (``m`` = 0..479):

- ``book_end [2, 67]``: resting size per side (bid, ask) per ladder bin at the minute's end, the
  touch included, centred on the minute's own vwap (the v2 per-minute ladder's frame and bins).
- ``obs_end [2, 67]``: the observed fraction of each bin's ticks (the view reaches about ten levels
  behind the touch; beyond it nothing is observed, which is not zero).
- ``book_rel_end [2, 16]``: resting size by tick distance 0..15 from the same side's touch
  (frame-free: no price location).
- ``touch_off_end [2]``: each side's touch offset from the minute vwap in ticks (cached for
  frame changes; not an input of the v3 contracts).
- ``flux [4, 67]``: size added and removed per side per bin during the minute (bid add, bid remove,
  ask add, ask remove), minute-vwap frame: changes at persisting levels plus level births and
  deaths inside the view; visibility edges and touch<->L2 migrations excluded. L2 removes do not
  separate cancels from fills; fills are in the trade ladder.
- ``flux_rel [4, 16]``: the same four channels for persisting levels only (no birth or death), by
  tick distance from the same side's touch at the event (frame-free, invariant to where price went).
- ``touch [12, 10]``: 5-second steps: bid size and ask size at the step end, same-level size added
  and removed at the bid and ask touch, bid and ask touch-level changes (counts, unsigned), buy and
  sell aggressor volume (quote rule: at or above the ask is a buy, at or below the bid a sell).
- ``valid``: centre known, both touches present and >= 5 visible levels per side at the end.

Per decision boundary and span s in SPANS: ``agg_sp [386, 4, 4]`` (vwap, high, low, volume) and
``agg_ladder_sp [386, 4, 3, 67]``, the order-free aggregate trade ladder of the span's minutes
centred on the span vwap (s = 5 equals the v2 cache's ``agg``/``agg_ladder``).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from . import depth_book as db
from . import features as fx
from . import store as flow_store

SPANS = (1, 2, 3, 5)
REL = 16
STEPS, STEP_US = 12, 5_000_000
TOUCH_SERIES = ("bid_size", "ask_size", "bid_add", "bid_rem", "ask_add", "ask_rem",
                "bid_changes", "ask_changes", "buy_vol", "sell_vol")
TS = {name: i for i, name in enumerate(TOUCH_SERIES)}
MIN_LEVELS = 5
DEPTH_VERSION = "chronos2_flow_cause_depth_v1"
KEYS = ("valid", "book_end", "obs_end", "book_rel_end", "touch_off_end", "flux", "flux_rel", "touch",
        "agg_sp", "agg_ladder_sp")

_OFFSETS = np.arange(-fx._SPAN, fx._SPAN + 1)
_BIN_OF = fx.ladder_bin(_OFFSETS)
_BIN_TICKS = np.bincount(_BIN_OF, minlength=fx.LADDER_BINS).astype(np.float64)


def observed_fraction(lo: int, hi: int) -> np.ndarray:
    """Share of each bin's ticks inside the observed offset interval [lo, hi] (ticks from centre)."""
    lo, hi = max(lo, -fx._SPAN), min(hi, fx._SPAN)
    if hi < lo:
        return np.zeros(fx.LADDER_BINS)
    seen = np.bincount(_BIN_OF[lo + fx._SPAN:hi + fx._SPAN + 1], minlength=fx.LADDER_BINS)
    return seen / _BIN_TICKS


def _bin(offset: int) -> int:
    return int(_BIN_OF[min(max(offset, -fx._SPAN), fx._SPAN) + fx._SPAN])


def span_aggregates(present: np.ndarray, scal: np.ndarray, vaps: list) -> tuple[np.ndarray, np.ndarray]:
    """Per decision and span: (vwap, high, low, volume) and the span's aggregate ladder (v2 rule)."""
    n_dec = len(fx.DECISIONS)
    agg = np.full((n_dec, len(SPANS), 4), np.nan)
    lad = np.zeros((n_dec, len(SPANS), 3, fx.LADDER_BINS), dtype=np.float32)
    for j, t in enumerate(fx.DECISIONS):
        for k, s in enumerate(SPANS):
            window = slice(t - s, t)
            if not present[window].all():
                continue
            volume = scal[window, fx.SC["volume"]]
            if volume.sum() <= 0:
                continue
            vwap = float((scal[window, fx.SC["vwap"]] * volume).sum() / volume.sum())
            agg[j, k] = (vwap, scal[window, fx.SC["high"]].max(), scal[window, fx.SC["low"]].min(), volume.sum())
            lad[j, k] = fx.build_ladder(fx.merge_vap(vaps[t - s:t]), vwap)
    return agg, lad


class _Acc:
    """Per-minute accumulators driven by the merged event loop."""

    def __init__(self, grid0_us: int, centres: np.ndarray):
        m = fx.GRID_MINUTES
        self.grid0, self.centres = grid0_us, centres
        self.book_end = np.zeros((m, 2, fx.LADDER_BINS), np.float32)
        self.obs_end = np.zeros((m, 2, fx.LADDER_BINS), np.float32)
        self.book_rel_end = np.zeros((m, 2, REL), np.float32)
        self.touch_off_end = np.full((m, 2), np.nan, np.float32)
        self.flux = np.zeros((m, 4, fx.LADDER_BINS), np.float32)
        self.flux_rel = np.zeros((m, 4, REL), np.float32)
        self.touch = np.zeros((m, STEPS, len(TOUCH_SERIES)), np.float32)
        self.valid = np.zeros(m, bool)
        self.next_step = 0                  # global step index (minute*12 + k)

    def minute_of(self, t: int) -> int:
        return (t - self.grid0) // 60_000_000

    def close_steps_before(self, t: int, book: db.Book) -> None:
        """Record step-end touch sizes and minute-end snapshots for every boundary <= t."""
        last = fx.GRID_MINUTES * STEPS
        while self.next_step < last and self.grid0 + (self.next_step + 1) * STEP_US <= t:
            m, k = divmod(self.next_step, STEPS)
            for side, ch in ((db.BID, TS["bid_size"]), (db.ASK, TS["ask_size"])):
                touch = book.touch[side]
                self.touch[m, k, ch] = 0 if touch is None else touch[1]
            if k == STEPS - 1:
                self.snapshot(m, book)
            self.next_step += 1

    def snapshot(self, m: int, book: db.Book) -> None:
        centre = self.centres[m]
        ok = np.isfinite(centre)
        for side in (db.BID, db.ASK):
            lv = book.levels(side)
            if len(lv) < MIN_LEVELS:
                ok = False
            if not lv:
                continue
            tp = lv[0][0]
            for p, v in lv:
                d = abs(p - tp)
                if d < REL:
                    self.book_rel_end[m, side, d] += v
            if not np.isfinite(centre):
                continue
            c = int(centre)
            for p, v in lv:
                self.book_end[m, side, _bin(p - c)] += v
            lo, hi = sorted((lv[0][0] - c, lv[-1][0] - c))
            self.obs_end[m, side] = observed_fraction(lo, hi)
            self.touch_off_end[m, side] = tp - c
        self.valid[m] = bool(ok)

    def change(self, t: int, side: int, price: int, delta: int, kind: int, book: db.Book) -> None:
        m = self.minute_of(t)
        if not 0 <= m < fx.GRID_MINUTES or kind == db.VIS or delta == 0:
            return
        ch = 2 * side + (0 if delta > 0 else 1)
        centre = self.centres[m]
        if np.isfinite(centre):
            self.flux[m, ch, _bin(price - int(centre))] += abs(delta)
        if kind == db.SAME:
            touch = book.touch[side]
            if touch is not None:
                dist = abs(price - touch[0])
                if dist < REL:
                    self.flux_rel[m, ch, dist] += abs(delta)
                if dist == 0:
                    k = ((t - self.grid0) % 60_000_000) // STEP_US
                    name = ("bid_" if side == db.BID else "ask_") + ("add" if delta > 0 else "rem")
                    self.touch[m, k, TS[name]] += abs(delta)

    def series(self, t: int, name: str, amount: float) -> None:
        m = self.minute_of(t)
        if 0 <= m < fx.GRID_MINUTES:
            self.touch[m, ((t - self.grid0) % 60_000_000) // STEP_US, TS[name]] += amount


def depth_from_rows(l1: dict, l2: dict, grid0_us: int, centres: np.ndarray) -> dict:
    """Replay the merged streams (from the day's start) and fill the per-minute arrays."""
    acc = _Acc(grid0_us, centres)
    book = db.Book()
    ts, src, row = db.merged_order(l1, l2)
    l1t, l1p, l1v = l1["type"].tolist(), l1["price"].tolist(), l1["vol"].tolist()
    l2s, l2p, l2v, l2d, l2a = (l2[k].tolist() for k in ("side", "price", "vol", "depth", "act"))
    for t, s, r in zip(ts.tolist(), src.tolist(), row.tolist()):
        if t >= grid0_us:
            acc.close_steps_before(t, book)
        if s == 0:
            kind = l1t[r]
            if kind == 2:                                   # trade print: aggressor by quote rule
                if t >= grid0_us:
                    bid, ask = book.touch
                    if ask is not None and l1p[r] >= ask[0]:
                        acc.series(t, "buy_vol", l1v[r])
                    elif bid is not None and l1p[r] <= bid[0]:
                        acc.series(t, "sell_vol", l1v[r])
                continue
            old = book.touch[kind]
            book.l1(kind, l1p[r], l1v[r], t)
            if t >= grid0_us and old is not None and old[0] != l1p[r]:
                acc.series(t, "bid_changes" if kind == db.BID else "ask_changes", 1)
        else:
            book.l2(l2s[r], l2p[r], l2v[r], l2d[r], l2a[r], t)
        if book.changes:
            if t >= grid0_us:
                for change in book.changes:
                    acc.change(*change, book)
            book.changes.clear()
    acc.close_steps_before(grid0_us + fx.GRID_MINUTES * 60_000_000, book)
    return {"valid": acc.valid, "book_end": acc.book_end, "obs_end": acc.obs_end,
            "book_rel_end": acc.book_rel_end, "touch_off_end": acc.touch_off_end,
            "flux": acc.flux, "flux_rel": acc.flux_rel, "touch": acc.touch}


_ROW_GROUPS: dict = {}


def build_depth_day(day: str, store_root: str, parquet_root: str) -> dict:
    import pyarrow.parquet as pq

    store = flow_store.StoreIndex.open(store_root)
    flow = flow_store.read_flow_day(store.flow_path(day))
    day_file = flow_store.read_day_file(store.day_path(day))
    grid0_ms = flow_store.et_minute_ms(date.fromisoformat(day), fx.GRID_START)
    m = fx.GRID_MINUTES
    present = np.zeros(m, bool)
    scal = np.full((m, len(fx.SCALAR_NAMES)), np.nan)
    vaps = [np.zeros((0, 3))] * m
    index = (flow["t"] - grid0_ms) // 60_000
    for r in np.flatnonzero((index >= 0) & (index < m) & ((flow["t"] - grid0_ms) % 60_000 == 0)):
        i = int(index[r])
        present[i] = True
        for name in fx.SCALAR_NAMES:
            value = flow[name][r]
            scal[i, fx.SC[name]] = np.nan if value is None else float(value)
        vaps[i] = flow["vap"][r]
    centres = np.rint(scal[:, fx.SC["vwap"]] / flow_store.TICK)
    agg, agg_ladder = span_aggregates(present, scal, vaps)
    grid0_us = grid0_ms * 1000
    end_us = grid0_us + m * 60_000_000
    d = date.fromisoformat(day)
    l2_file = Path(parquet_root) / "l2" / f"{d.year}{d.month:02d}.parquet"
    handle2 = pq.ParquetFile(l2_file)
    if str(l2_file) not in _ROW_GROUPS:
        _ROW_GROUPS[str(l2_file)] = db.l2_row_group_index(handle2)
    meta = {"day": day, "l2_row_group": _ROW_GROUPS[str(l2_file)].get(day)}
    if meta["l2_row_group"] is None:
        out = {k: v for k, v in depth_from_rows(*_empty_rows(), grid0_us, np.full(m, np.nan)).items()}
        out["valid"][:] = False
        meta["reason"] = "no L2 row group"
    else:
        ref = day_file["l1"]
        l1 = db.read_l1_rows(pq.ParquetFile(Path(parquet_root) / ref["file"]), int(ref["rowGroup"]), end_us)
        l2 = db.read_l2_rows(handle2, meta["l2_row_group"], end_us)
        out = depth_from_rows(l1, l2, grid0_us, centres)
        meta.update({"l1_rows": int(len(l1["ts"])), "l2_rows": int(len(l2["ts"]))})
    out["agg_sp"], out["agg_ladder_sp"] = agg.astype(np.float64), agg_ladder
    meta["valid_minutes"] = int(out["valid"].sum())
    return out, meta


def _empty_rows():
    e = np.zeros(0, np.int64)
    return ({"ts": e, "type": e, "price": e, "vol": e},
            {"ts": e, "side": e, "price": e, "vol": e, "depth": e, "act": e})


def _build_one(args):
    day, store_root, parquet_root, out_dir = args
    target = Path(out_dir) / f"{day}.npz"
    meta_path = Path(out_dir) / f"{day}.meta.json"
    if target.is_file() and meta_path.is_file():
        return day, json.loads(meta_path.read_text())
    out, meta = build_depth_day(day, store_root, parquet_root)
    tmp_meta = meta_path.with_name(f".{day}.meta.tmp")
    tmp_meta.write_text(json.dumps(meta, sort_keys=True))
    tmp_meta.replace(meta_path)
    tmp = target.with_name(f".{day}.tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(target)
    return day, meta


def build_depth_cache(days: list[str], store_root: str, parquet_root: str, out_dir: str | Path,
                      workers: int = 4, log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(day, str(store_root), str(parquet_root), str(out_dir)) for day in days]
    metas = {}
    if workers <= 1:
        for job in jobs:
            day, meta = _build_one(job)
            metas[day] = meta
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, (day, meta) in enumerate(pool.map(_build_one, jobs, chunksize=1)):
                metas[day] = meta
                if n % 50 == 0:
                    log(f"depth cache: {n + 1}/{len(jobs)} days")
    return metas


def depth_identity(*, store_manifest_sha: str, code_sha: str, days: list[str]) -> str:
    payload = json.dumps({"version": DEPTH_VERSION, "store": store_manifest_sha, "code": code_sha,
                          "days": days, "spans": SPANS, "rel": REL, "steps": STEPS,
                          "ladder_bins": fx.LADDER_BINS}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_depth(cache_dir: str | Path, days) -> dict:
    arrays = {k: [] for k in KEYS}
    for day in days:
        with np.load(Path(cache_dir) / f"{day}.npz") as data:
            for k in KEYS:
                arrays[k].append(data[k])
    return {k: np.stack(v) for k, v in arrays.items()}


def code_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    return [here / "depth_features.py", here / "depth_book.py", here / "features.py", here / "store.py"]


def ensure_depth_cache(work_dir: str | Path, store_root: str | Path, parquet_root: str | Path,
                       days: list[str], workers: int = 4, log=print) -> Path:
    """Build (or reuse) the depth cache for ``days`` under ``<work_dir>/cache/depth/<identity>``."""
    store = flow_store.StoreIndex.open(store_root)
    ident = depth_identity(store_manifest_sha=store.manifest_sha256,
                           code_sha=fx.code_identity(code_paths()), days=list(days))
    out = Path(work_dir) / "cache" / "depth" / ident
    done = out / "metas.json"
    if done.is_file():
        return out
    log(f"depth cache: {len(days)} days -> {out}")
    metas = build_depth_cache(list(days), str(store_root), str(parquet_root), out, workers=workers, log=log)
    tmp = done.with_name(".metas.json.tmp")
    tmp.write_text(json.dumps(metas, sort_keys=True))
    tmp.replace(done)
    return out
