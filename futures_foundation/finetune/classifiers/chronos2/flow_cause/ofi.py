"""Order-flow imbalance (OFI) and average touch depth (AD) per minute, from the L1 quote stream (torch-free).

Cont, Kukanov & Stoikov (2014), "The price impact of order book events" (arXiv 1011.6402). Contract v3 uses
OFI and AD **only as baselines and targets**, never as model inputs (inputs stay raw).

Quote stream: the store day file's L1 row group (the rows the depth replay reads), quotes (type 0 bid, 1 ask)
forward-filled into the best bid (Pb, qb) and best ask (Pa, qa); trades are ignored. For each quote event n
after both sides are known (eq. 2 of the paper):

    e_n = 1{Pb_n >= Pb_{n-1}} qb_n - 1{Pb_n <= Pb_{n-1}} qb_{n-1}
        - 1{Pa_n <= Pa_{n-1}} qa_n + 1{Pa_n >= Pa_{n-1}} qa_{n-1}

OFI of minute m (grid 08:00-16:00 ET) = sum of e_n over events with t_m <= ts < t_m + 60 s. AD of minute m =
the time-weighted mean of (qb + qa) / 2, sampled each second at t_m + k + 0.5 s (state of events with ts <=
the sample time, so no event at or after the minute's end). A minute with no event has OFI 0; a minute with
no two-sided quote in force has AD NaN.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from . import features as fx
from . import store as flow_store

OFI_VERSION = "chronos2_flow_cause_ofi_v1"
BID, ASK = 0, 1
MIN_US, SEC_US = 60_000_000, 1_000_000


def _ffill(kind: np.ndarray, side: int, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.where(kind == side, np.arange(len(kind)), -1)
    last = np.maximum.accumulate(idx) if len(idx) else idx
    out = np.where(last >= 0, values[np.clip(last, 0, None)], np.nan).astype(np.float64)
    return out, last >= 0


def quote_state(ts: np.ndarray, kind: np.ndarray, price: np.ndarray, vol: np.ndarray) -> dict:
    """Best bid/ask price and size after every quote event (trades dropped)."""
    q = (kind == BID) | (kind == ASK)
    ts, kind, price, vol = ts[q], kind[q], price[q], vol[q]
    pb, okb = _ffill(kind, BID, price)
    qb, _ = _ffill(kind, BID, vol)
    pa, oka = _ffill(kind, ASK, price)
    qa, _ = _ffill(kind, ASK, vol)
    return {"ts": ts, "pb": pb, "qb": qb, "pa": pa, "qa": qa, "ok": okb & oka}


def event_ofi(st: dict) -> np.ndarray:
    """e_n per event (0 for the first event and while either side is unknown)."""
    pb, qb, pa, qa, ok = st["pb"], st["qb"], st["pa"], st["qa"], st["ok"]
    e = np.zeros(len(pb))
    if len(pb) < 2:
        return e
    with np.errstate(invalid="ignore"):
        v = ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
             - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])
    e[1:] = np.where(ok[1:] & ok[:-1], v, 0.0)
    return e


def ofi_from_rows(ts: np.ndarray, kind: np.ndarray, price: np.ndarray, vol: np.ndarray, grid0_us: int,
                  minutes: int = fx.GRID_MINUTES) -> dict:
    """Per minute: ``ofi``, ``ad`` and ``events`` (quote events counted in the minute)."""
    st = quote_state(np.asarray(ts, np.int64), np.asarray(kind), np.asarray(price, np.float64),
                     np.asarray(vol, np.float64))
    e = event_ofi(st)
    m = (st["ts"] - grid0_us) // MIN_US
    inside = (st["ts"] >= grid0_us) & (m < minutes)
    ofi = np.bincount(m[inside], weights=e[inside], minlength=minutes)[:minutes]
    events = np.bincount(m[inside], minlength=minutes)[:minutes]
    samples = grid0_us + SEC_US * np.arange(minutes * 60) + SEC_US // 2
    j = np.searchsorted(st["ts"], samples, side="right") - 1
    depth = np.full(len(samples), np.nan)
    have = j >= 0
    jj = j[have]
    depth[have] = np.where(st["ok"][jj], (st["qb"][jj] + st["qa"][jj]) / 2.0, np.nan)
    depth = depth.reshape(minutes, 60)
    count = np.isfinite(depth).sum(1)
    ad = np.where(count > 0, np.nansum(depth, 1) / np.maximum(count, 1), np.nan)
    return {"ofi": ofi.astype(np.float64), "ad": ad, "events": events.astype(np.int64)}


def build_ofi_day(day: str, store_root: str, parquet_root: str) -> tuple[dict, dict]:
    import pyarrow.parquet as pq
    from . import depth_book as db
    store = flow_store.StoreIndex.open(store_root)
    ref = flow_store.read_day_file(store.day_path(day))["l1"]
    grid0_us = flow_store.et_minute_ms(date.fromisoformat(day), fx.GRID_START) * 1000
    end_us = grid0_us + fx.GRID_MINUTES * MIN_US
    l1 = db.read_l1_rows(pq.ParquetFile(Path(parquet_root) / ref["file"]), int(ref["rowGroup"]), end_us)
    out = ofi_from_rows(l1["ts"], l1["type"], l1["price"], l1["vol"], grid0_us)
    return out, {"day": day, "l1_rows": int(len(l1["ts"])), "ad_minutes": int(np.isfinite(out["ad"]).sum())}


def _build_one(args):
    day, store_root, parquet_root, out_dir = args
    target, meta_path = Path(out_dir) / f"{day}.npz", Path(out_dir) / f"{day}.meta.json"
    if target.is_file() and meta_path.is_file():
        return day, json.loads(meta_path.read_text())
    out, meta = build_ofi_day(day, store_root, parquet_root)
    tmp = target.with_name(f".{day}.tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(target)
    tmp_meta = meta_path.with_name(f".{day}.meta.tmp")
    tmp_meta.write_text(json.dumps(meta, sort_keys=True))
    tmp_meta.replace(meta_path)
    return day, meta


def code_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    return [here / "ofi.py", here / "depth_book.py", here / "store.py", here / "features.py"]


def ofi_identity(*, store_manifest_sha: str, code_sha: str, days: list[str]) -> str:
    payload = json.dumps({"version": OFI_VERSION, "store": store_manifest_sha, "code": code_sha, "days": days,
                          "minutes": fx.GRID_MINUTES, "start": fx.GRID_START}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def ensure_ofi_cache(work_dir: str | Path, store_root: str | Path, parquet_root: str | Path, days: list[str],
                     workers: int = 4, log=print) -> Path:
    """Build (or reuse) the OFI cache for ``days`` under ``<work_dir>/cache/ofi/<identity>``."""
    store = flow_store.StoreIndex.open(store_root)
    ident = ofi_identity(store_manifest_sha=store.manifest_sha256, code_sha=fx.code_identity(code_paths()),
                         days=list(days))
    out = Path(work_dir) / "cache" / "ofi" / ident
    done = out / "metas.json"
    if done.is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(d, str(store_root), str(parquet_root), str(out)) for d in days]
    metas = {}
    log(f"ofi cache: {len(days)} days -> {out}")
    if workers <= 1:
        for job in jobs:
            day, meta = _build_one(job)
            metas[day] = meta
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, (day, meta) in enumerate(pool.map(_build_one, jobs, chunksize=4)):
                metas[day] = meta
                if n % 100 == 0:
                    log(f"ofi cache: {n + 1}/{len(jobs)} days")
    tmp = done.with_name(".metas.json.tmp")
    tmp.write_text(json.dumps(metas, sort_keys=True))
    tmp.replace(done)
    return out


def load_ofi(cache_dir: str | Path, days) -> dict:
    days = list(days)
    out = {"ofi": np.empty((len(days), fx.GRID_MINUTES)), "ad": np.empty((len(days), fx.GRID_MINUTES))}
    for i, day in enumerate(days):
        with np.load(Path(cache_dir) / f"{day}.npz") as data:
            out["ofi"][i], out["ad"][i] = data["ofi"], data["ad"]
    return out
