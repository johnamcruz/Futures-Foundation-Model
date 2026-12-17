#!/usr/bin/env python3
"""Extend the flow-cause corpus backward with your own order-book parquet (every path is an argument).

  bars     --spec S --parquet P --base-csv C --out-csv O      validate on the overlap, write O + O.manifest.json
  store    --base-store B --ext-store E --out-store O --months 202012 ...   merge two replay stores (clones)
  datadir  --csv O --store O_STORE --out-dir D                 D/NQ_1min.csv(+manifest) and D/derived/NQ links
  caches   --data-dir D --parquet P --out-root R --data-start 2020-12-01 --data-end 2025-11-30
           [--seed-root R0 ...] [--workers 6] [--kinds features depth ofi]
  price    --data-dir D --out-root R --data-start ... --data-end ... --parent DIR --base-snapshot DIR
           [--seed-dir OLD_PRICE_CACHE] [--device cpu]

The runner then reads it unchanged: ``--data-dir D --reuse-cache-dir R`` (the data dir holds the CSV, its
manifest and ``derived/NQ``), or ``--price-csv O --store-root O_STORE`` where the runner has those options.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("bars", "store", "datadir", "caches", "price"))
    p.add_argument("--spec", type=Path)
    p.add_argument("--parquet", type=Path)
    p.add_argument("--base-csv", type=Path)
    p.add_argument("--out-csv", type=Path)
    p.add_argument("--base-store", type=Path)
    p.add_argument("--ext-store", type=Path)
    p.add_argument("--out-store", type=Path)
    p.add_argument("--months", nargs="*", default=[])
    p.add_argument("--csv", type=Path)
    p.add_argument("--store", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out-root", type=Path)
    p.add_argument("--seed-root", type=Path, action="append", default=[])
    p.add_argument("--seed-dir", type=Path)
    p.add_argument("--data-start")
    p.add_argument("--data-end")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--kinds", nargs="*", default=["features", "depth", "ofi"])
    p.add_argument("--parent", type=Path)
    p.add_argument("--base-snapshot", type=Path)
    p.add_argument("--base-revision")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.command == "bars":
        from futures_foundation.flow_data_ext import build
        spec = json.loads(a.spec.read_text())
        manifest = build.build(spec, a.parquet, a.base_csv, Path(str(a.base_csv) + ".manifest.json"), a.out_csv)
        print(json.dumps({k: manifest[k] for k in ("rows", "start", "output_sha256")}))
    elif a.command == "store":
        from futures_foundation.flow_data_ext import layout
        note = {"base_store_manifest_sha256": layout.sha256_file(a.base_store / "manifest.json"),
                "ext_store_manifest_sha256": layout.sha256_file(a.ext_store / "manifest.json")}
        print(json.dumps(layout.merge_store(a.base_store, a.ext_store, a.out_store, list(a.months), note)))
    elif a.command == "datadir":
        out = a.out_dir
        (out / "derived").mkdir(parents=True, exist_ok=True)
        links = {out / "NQ_1min.csv": a.csv.resolve(),
                 out / "NQ_1min.csv.manifest.json": Path(str(a.csv.resolve()) + ".manifest.json"),
                 out / "derived" / "NQ": a.store.resolve()}
        for link, target in links.items():
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(target, link)
        print(json.dumps({str(k): str(v) for k, v in links.items()}))
    elif a.command == "caches":
        from futures_foundation.flow_data_ext import caches
        print(json.dumps(caches.build_caches(a.data_dir, a.parquet, a.out_root, a.data_start, a.data_end,
                                             seed_roots=a.seed_root, workers=a.workers, kinds=a.kinds), indent=1))
    else:
        from futures_foundation.flow_data_ext import caches
        print(json.dumps(caches.build_price(a.data_dir, a.out_root, a.data_start, a.data_end, parent=a.parent,
                                            base_snapshot=a.base_snapshot, base_revision=a.base_revision,
                                            device=a.device, seed_dir=a.seed_dir), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
