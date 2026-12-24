#!/usr/bin/env python3
"""Embed NQ days with a flow-cause checkpoint (price + flow up to each decision boundary t).

Writes one table per run: ``<out>.npz`` (timestamps_ms, day index, z_price, z_flow|z_hist,
z_joint, ...) and ``<out>.manifest.json`` (checkpoint and report sha256, source hashes,
output shapes). The checkpoint is authenticated against its report before any row is built.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx  # noqa: E402
from futures_foundation.finetune.classifiers.chronos2.flow_cause import store as fs  # noqa: E402
from futures_foundation.finetune.classifiers.chronos2.flow_cause.inference import FlowCauseEncoder  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--base-snapshot", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="dir with NQ_1min.csv and derived/NQ")
    p.add_argument("--l1-parquet", type=Path, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    enc = FlowCauseEncoder.load(args.checkpoint, args.report, args.base_snapshot, device=args.device)
    store = fs.StoreIndex.open(args.data_dir / "derived" / "NQ")
    end_exclusive = fs.add_days(args.end, 1)
    bars = fx.load_csv_bars(args.data_dir / "NQ_1min.csv", max(end_exclusive, "2000-01-01"))
    days = [d for d in fs.trading_weekdays(store.flow_days, args.start, args.end) if store.day_path(d).is_file()]
    roll = json.loads((args.data_dir / "NQ_1min.csv.manifest.json").read_text())["roll_adjustments"]
    parts, skipped = [], []
    for k, day in enumerate(days):
        try:
            out = enc.embed_day(day, store_root=args.data_dir / "derived" / "NQ", parquet_root=args.l1_parquet, bars=bars,
                                roll_adjustments=roll)
        except (OSError, RuntimeError, ValueError) as error:
            skipped.append({"day": day, "reason": repr(error)})
            continue
        out["day_index"] = np.full(len(out["timestamps_ms"]), k, np.int32)
        parts.append(out)
    keys = [k for k in parts[0] if isinstance(parts[0][k], np.ndarray)] if parts else []
    table = {k: np.concatenate([x[k] for x in parts]) for k in keys}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out.with_suffix(".npz"), **table)
    manifest = {
        "schema": "ffm_chronos2_flow_cause_embeddings_v1",
        "checkpoint_sha256": enc.report["checkpoint"]["sha256"],
        "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
        "stage": enc.report["stage"], "days": days, "skipped": skipped,
        "csv_sha256": fs.sha256_file(args.data_dir / "NQ_1min.csv"), "store_manifest_sha256": store.manifest_sha256,
        "shapes": {k: list(v.shape) for k, v in table.items()},
        "table_sha256": fs.sha256_file(args.out.with_suffix(".npz")),
        "timestamps": "decision boundary t, UTC epoch ms; inputs closed at or before t",
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": int(len(table.get("timestamps_ms", []))), "skipped": len(skipped)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
