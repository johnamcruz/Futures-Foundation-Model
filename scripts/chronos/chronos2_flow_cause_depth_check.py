#!/usr/bin/env python3
"""Positive control of the order-book reconstruction (flow_cause.depth_book.reconcile).

For each ET day: replay L1 quotes and L2 depth from 00:00 ET, then score, inside RTH
(09:30-16:00 ET), the rank check (an L2 update's depth equals its price's rank behind the touch)
and the handoff check (when the touch retreats onto a price, the L1 size equals the reconstructed
L2 size there), raw and stratified by quietness. Writes one JSON with every day's numbers.

    python -I scripts/chronos/chronos2_flow_cause_depth_check.py --parquet <nq_l2_parquet> \
        --days 2021-03-11 2022-01-18 2022-06-07 2023-11-13 2025-09-09 --out depth_check.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timezone
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ET = ZoneInfo("America/New_York")


def _us(day: date, hh: int, mm: int) -> int:
    return int(datetime.combine(day, time(hh, mm), tzinfo=ET).astimezone(timezone.utc).timestamp() * 1_000_000)


def check_day(args) -> dict:
    import pyarrow.parquet as pq
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_book as db
    root, day = args
    d = date.fromisoformat(day)
    month = f"{d.year}{d.month:02d}"
    h1, h2 = pq.ParquetFile(Path(root) / "l1" / f"{month}.parquet"), pq.ParquetFile(Path(root) / "l2" / f"{month}.parquet")
    g1, g2 = db.l2_row_group_index(h1), db.l2_row_group_index(h2)
    if day not in g1 or day not in g2:
        return {"day": day, "error": "no L1 or L2 row group"}
    end = _us(d, 16, 0)
    l1 = db.read_l1_rows(h1, g1[day], end)
    l2 = db.read_l2_rows(h2, g2[day], end)
    out = db.reconcile(l1, l2, window_us=(_us(d, 9, 30), end))
    out["day"] = day
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(check_day, [(a.parquet, d) for d in a.days]))
    Path(a.out).write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        if "error" in r:
            print(r["day"], r["error"])
            continue
        print(r["day"], "rank raw %.4f (n=%d) quiet20ms %.4f | handoff raw %.4f (n=%d) quiet20ms %.4f quiet200ms %.4f" % (
            r["rank"]["0"]["match"], r["rank"]["0"]["n"], r["rank"]["20"]["match"],
            r["handoff"]["0"]["match"], r["handoff"]["0"]["n"], r["handoff"]["20"]["match"], r["handoff"]["200"]["match"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
