"""Spec-driven bar extension: validate on the base CSV overlap, then build the extended CSV (torch-free).

The spec (JSON, kept with the data) names the start, the anchor window, the rolls (vendor switch, CSV-convention
switch, spread), the closed trade dates and the validation window and gate. Paths are arguments.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from . import bars as B
from . import layout as L


def _ms(text: str) -> int:
    return int(L.utc(text).timestamp() * 1000)


def read_csv_window(csv_path: str | Path, lo: datetime, hi: datetime) -> dict:
    """Base CSV rows with ``lo <= t < hi`` (stops reading past ``hi``)."""
    import pandas as pd

    times, values = [], []
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        stamp = pd.to_datetime(chunk["datetime"], utc=True)
        keep = (stamp >= pd.Timestamp(lo)) & (stamp < pd.Timestamp(hi))
        times.append(((stamp[keep] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(np.int64))
        values.append(chunk.loc[keep, list(B.COLUMNS)].to_numpy(np.float64))
        if stamp.iloc[-1] >= pd.Timestamp(hi):
            break
    return {"t_ms": np.concatenate(times), "ohlcv": np.concatenate(values)}


def raw_bars(parquet_root, lo: datetime, hi: datetime, closed: frozenset[str]) -> dict:
    trades = B.read_trades(parquet_root, lo, hi)
    bars = B.minute_bars(trades["ts_us"], trades["price"], trades["vol"])
    keep = B.globex_mask(bars["t_ms"], closed)
    return {"t_ms": bars["t_ms"][keep], "ohlcv": bars["ohlcv"][keep], "outside_globex": int((~keep).sum()),
            "prints": int(len(trades["ts_us"]))}


def validate(spec: dict, parquet_root, base_csv) -> dict:
    """Bar-by-bar comparison on the overlap; offsets per raw contract from the same-contract minutes."""
    v = spec["validate"]
    lo, hi = (L.utc(x) for x in v["window_utc"])
    raw = raw_bars(parquet_root, lo, hi, frozenset(spec["closed_trade_dates"]))
    ref = read_csv_window(base_csv, lo, hi)
    switch = _ms(v["contracts"][0]["data_until_utc"])
    csv_switch = _ms(v["csv_switch_utc"])
    first, second = v["contracts"][0]["contract"], v["contracts"][1]["contract"]
    code = np.where(raw["t_ms"] < switch, first, second)
    same = lambda t: (t < switch) | (t >= csv_switch)
    keep = same(raw["t_ms"])
    offsets = B.offset_by_contract({"t_ms": raw["t_ms"][keep], "ohlcv": raw["ohlcv"][keep]}, ref, code[keep])
    segs = [B.Segment(first, lo, L.utc(v["contracts"][0]["data_until_utc"]), offsets[first]["median"]),
            B.Segment(second, L.utc(v["contracts"][0]["data_until_utc"]), hi, offsets[second]["median"])]
    adj, _ = B.apply_segments(raw, segs)
    rth = B.rth_mask
    out = {
        "window_utc": v["window_utc"], "offsets": offsets,
        "offset_step": offsets[first]["median"] - offsets[second]["median"],
        "same_contract_rth": B.compare_bars(adj, ref, lambda t: same(t) & rth(t)),
        "same_contract_all_hours": B.compare_bars(adj, ref, same),
        "roll_window_rth": B.compare_bars(adj, ref, lambda t: ~same(t) & rth(t)),
    }
    gate, got = v["gate"], out["same_contract_rth"]
    checks = {"hl_within_1_tick": got["hl_within_1_tick"] >= gate["hl_within_1_tick"],
              "close_within_1_tick": got["close_within_1_tick"] >= gate["close_within_1_tick"],
              "volume_corr": got["volume_corr"] >= gate["volume_corr"],
              "ohlc_within_1_tick_accepted": got["ohlc_within_1_tick"] >= gate["ohlc_within_1_tick_accepted"]}
    out["gate"] = {"thresholds": gate, "checks": checks, "pass": all(checks.values()), "acceptance": v.get("acceptance")}
    return out


def build(spec: dict, parquet_root, base_csv, base_manifest_path, out_csv, log=print) -> dict:
    """Validate, then write ``out_csv`` and ``<out_csv>.manifest.json``; refuses when the gate fails."""
    report = validate(spec, parquet_root, base_csv)
    log(json.dumps({k: report["same_contract_rth"][k] for k in
                    ("ohlc_within_1_tick", "hl_within_1_tick", "close_within_1_tick", "volume_corr")}))
    if not report["gate"]["pass"]:
        raise RuntimeError(f"bar validation gate failed: {report['gate']['checks']}")
    base_manifest = json.loads(Path(base_manifest_path).read_text())
    if L.sha256_file(base_csv) != base_manifest["output_sha256"]:
        raise RuntimeError("base CSV sha256 does not match its manifest")
    lo, hi = L.utc(spec["start_utc"]), L.first_csv_timestamp(base_csv)
    a = spec["anchor"]
    alo, ahi = (L.utc(x) for x in a["window_utc"])
    anchor_raw = raw_bars(parquet_root, alo, ahi, frozenset(spec["closed_trade_dates"]))
    anchor_ref = read_csv_window(base_csv, alo, ahi)
    anchor = B.offset_by_contract(anchor_raw, anchor_ref, np.full(len(anchor_raw["t_ms"]), a["contract"], object))
    rolls = [{"from": r["from"], "to": r["to"], "at": r["data_switch_utc"], "spread": r["spread"]} for r in spec["rolls"]]
    offsets = B.offsets_from_spreads(a["contract"], anchor[a["contract"]]["median"], rolls)
    edges = [lo] + [L.utc(r["data_switch_utc"]) for r in sorted(spec["rolls"], key=lambda r: r["data_switch_utc"])] + [hi]
    chain = [r["from"] for r in sorted(spec["rolls"], key=lambda r: r["data_switch_utc"])] + [a["contract"]]
    segments = [B.Segment(c, edges[i], edges[i + 1], offsets[c]) for i, c in enumerate(chain)]
    raw = raw_bars(parquet_root, lo, hi, frozenset(spec["closed_trade_dates"]))
    ext, codes = B.apply_segments(raw, segments)
    written = L.write_ext_csv(out_csv, base_csv, ext)
    per_contract = {c: int((codes == c).sum()) for c in chain}
    ext_rolls = [{"old_symbol": r["old_symbol"], "new_symbol": r["new_symbol"], "spread": r["spread"],
                  "switch_timestamp": L.utc(r["csv_switch_utc"]).isoformat(),
                  "data_switch_timestamp": L.utc(r["data_switch_utc"]).isoformat(),
                  "spread_method": r["spread_method"], "spread_uncertainty": r["spread_uncertainty"]}
                 for r in sorted(spec["rolls"], key=lambda r: r["data_switch_utc"])]
    extra = {
        "schema": "ffm_continuous_contract_ext_v1",
        "method": ("1-minute bars from vendor L1 trade prints (type 2, ts UTC), open-labelled, first/max/min/last price and "
                   "summed size per minute, Globex hours only, closed trade dates dropped; one contract at a time as the "
                   "vendor stream carries it (switch at 00:00 ET); back-adjusted onto the base CSV basis: offset(anchor) from "
                   "the overlap, offset(old) = offset(new) + spread"),
        "source": "nq_l2_parquet l1 (vendor L1, trade prints)", "spec": spec, "anchor": anchor,
        "offsets": offsets, "rows_by_contract": per_contract, "prints": raw["prints"],
        "outside_globex_dropped": raw["outside_globex"], "validation": report,
        "note": ("bars change contract at data_switch_timestamp; switch_timestamp is the CSV-convention session "
                 "boundary the runner's roll-mismatch mask reads (the thin vendor roll Thursday/Friday stay masked)"),
        **written,
    }
    manifest = L.ext_manifest(base_manifest, out_csv=out_csv, base_csv=base_csv, ext_rolls=ext_rolls, extra=extra)
    path = Path(str(out_csv) + ".manifest.json")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return manifest
