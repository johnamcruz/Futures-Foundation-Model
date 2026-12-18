"""Format-5 NQ flow store reader (torch-free).

The replay store (``data/derived/NQ``) is built by the broker replay server.
Prices are the raw front contract; ``vap`` keeps first-trade order, so this
reader always sorts it by price. The ``end`` block (end-of-day book state) is
never read as an input.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
FLOW_FORMAT = 5
TICK = 0.25
MINUTE_MS = 60_000
# vap rows are [price, bid-side (sell-aggressor) vol, ask-side (buy-aggressor) vol];
# verified: column sums equal sv and bv of the same minute.
VAP_SELL, VAP_BUY = 1, 2
FLOW_COLUMNS = (
    "t", "bv", "sv", "volume", "trades", "vwap", "high", "low", "maxPrint",
    "sizes", "vap", "sideless", "auction", "l1Events",
)
# Read but never used as an input (dropped in v2: M1, M7).
EXCLUDED_COLUMNS = ("ofiQuote", "imbalance")


def et_minute_ms(day: date, hhmm: str) -> int:
    """UTC epoch ms of an ET wall-clock minute on ``day`` (DST-aware)."""
    hour, minute = (int(part) for part in hhmm.split(":"))
    local = datetime.combine(day, time(hour, minute), tzinfo=ET)
    return int(local.astimezone(timezone.utc).timestamp() * 1000)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_contract_code(symbol: str) -> str:
    """``NQU1`` -> ``U21`` (store convention). Years 2020-2029."""
    if len(symbol) != 4 or not symbol.startswith("NQ") or not symbol[3].isdigit():
        raise ValueError(f"unexpected CSV contract symbol {symbol!r}")
    return f"{symbol[2]}2{symbol[3]}"


@dataclass(frozen=True)
class StoreIndex:
    root: Path
    manifest: dict
    manifest_sha256: str

    @classmethod
    def open(cls, root: str | Path) -> "StoreIndex":
        root = Path(root)
        path = root / "manifest.json"
        manifest = json.loads(path.read_text())
        flow = manifest.get("flow") or {}
        if int(flow.get("format", -1)) != FLOW_FORMAT:
            raise RuntimeError(f"flow store format {flow.get('format')} != {FLOW_FORMAT}")
        if abs(float(flow.get("tick", 0)) - TICK) > 1e-12:
            raise RuntimeError("flow store tick is not 0.25")
        return cls(root, manifest, sha256_file(path))

    @property
    def flow_days(self) -> tuple[str, ...]:
        return tuple(self.manifest["flow"]["days"])

    def contract(self, day: str) -> str | None:
        return (self.manifest.get("days", {}).get(day) or {}).get("contract")

    def l1_gaps(self) -> frozenset[str]:
        return frozenset(self.manifest.get("gaps", {}).get("l1", ()))

    def l2_gaps(self) -> frozenset[str]:
        return frozenset(self.manifest.get("gaps", {}).get("l2", ()))

    def flow_path(self, day: str) -> Path:
        return self.root / "flow" / f"{day}.json.gz"

    def day_path(self, day: str) -> Path:
        return self.root / "days" / f"{day}.json.gz"


def read_flow_day(path: str | Path) -> dict:
    """Return the format-5 minute columns plus identity; never the ``end`` block."""
    with gzip.open(path, "rt") as source:
        payload = json.load(source)
    if int(payload.get("format", -1)) != FLOW_FORMAT:
        raise RuntimeError(f"{path}: flow format {payload.get('format')} != {FLOW_FORMAT}")
    minutes = payload["minutes"]
    missing = [name for name in FLOW_COLUMNS if name not in minutes]
    if missing:
        raise RuntimeError(f"{path}: missing flow columns {missing}")
    count = len(minutes["t"])
    if any(len(minutes[name]) != count for name in FLOW_COLUMNS):
        raise RuntimeError(f"{path}: ragged flow columns")
    t = np.asarray(minutes["t"], dtype=np.int64)
    if count and (np.diff(t) <= 0).any():
        raise RuntimeError(f"{path}: minute times not strictly increasing")
    out = {name: minutes[name] for name in FLOW_COLUMNS}
    out["t"] = t
    out["vap"] = [sort_vap(rows) for rows in minutes["vap"]]
    out["identity"] = {
        "date": payload.get("date"),
        "startHash": payload.get("startHash"),
        "endHash": payload.get("endHash"),
        "l1": payload.get("l1"),
        "sessions": payload.get("sessions"),
    }
    return out


def sort_vap(rows) -> np.ndarray:
    """vap rows sorted by price (the store keeps first-trade order)."""
    array = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    if len(array):
        array = array[np.argsort(array[:, 0], kind="stable")]
        if (np.diff(array[:, 0]) <= 0).any():
            raise RuntimeError("duplicate vap price levels")
    return array


def read_day_file(path: str | Path) -> dict:
    with gzip.open(path, "rt") as source:
        payload = json.load(source)
    return {
        "date": payload["date"],
        "contract": payload.get("contract"),
        "sessions": payload["sessions"],
        "l1": {key: payload["l1"][key] for key in ("file", "rowGroup", "rows", "kept")},
    }


def csv_contract_at(roll_adjustments: list[dict], when_utc: datetime) -> str:
    """Contract the back-adjusted CSV holds at ``when_utc`` (store convention)."""
    rolls = sorted(roll_adjustments, key=lambda item: item["switch_timestamp"])
    current = csv_contract_code(rolls[0]["old_symbol"])
    for item in rolls:
        switch = datetime.fromisoformat(item["switch_timestamp"])
        if switch <= when_utc:
            current = csv_contract_code(item["new_symbol"])
    return current


def roll_mismatch_days(store: StoreIndex, roll_adjustments: list[dict],
                       days: list[str]) -> set[str]:
    """Sessions whose store contract differs from the CSV contract (minor 1).

    Both roll tables are read; no fixed Thursday->Sunday rule is assumed.
    """
    mismatched = set()
    for day in days:
        store_contract = store.contract(day)
        reference = datetime.fromtimestamp(
            et_minute_ms(date.fromisoformat(day), "12:00") / 1000, tz=timezone.utc)
        if store_contract is None or store_contract != csv_contract_at(roll_adjustments, reference):
            mismatched.add(day)
    return mismatched


def trading_weekdays(days, start: str, end: str) -> list[str]:
    lo, hi = date.fromisoformat(start), date.fromisoformat(end)
    return sorted(
        day for day in days
        if lo <= date.fromisoformat(day) <= hi and date.fromisoformat(day).weekday() < 5)


def add_days(day: str, count: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=count)).isoformat()
