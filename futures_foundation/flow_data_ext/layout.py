"""The extended data layout the flow-cause runner reads unchanged (torch-free).

- the extended bar CSV: our trade-print bars before the base CSV's first row, then the base CSV's rows
  byte for byte, with a manifest in the base manifest's schema (``output_sha256``, ``roll_adjustments``);
- the merged replay store: the base store's day and flow files plus the new months' (cloned, never
  rewritten), with one merged ``manifest.json``;
- the cache seeding: per-day files of an existing cache cloned into the directory of a new identity
  (a per-day file depends only on that day's store files, its CSV rows and the code, all unchanged).

Every path is an argument.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from . import bars as B

STORE_SUBDIRS = ("days", "flow")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clone(src: Path, dst: Path) -> None:
    """Copy-on-write clone where the filesystem supports it (APFS ``cp -c``), else a plain copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        subprocess.run(["cp", "-c", str(src), str(dst)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        shutil.copy2(src, dst)


def first_csv_timestamp(csv_path: str | Path) -> datetime:
    with Path(csv_path).open() as source:
        header = source.readline().strip()
        if header != "datetime,open,high,low,close,volume":
            raise ValueError(f"unexpected CSV header {header!r}")
        return datetime.fromisoformat(source.readline().split(",", 1)[0])


def write_ext_csv(out_csv: str | Path, base_csv: str | Path, ext_bars: dict) -> dict:
    """``ext_bars`` (strictly before the base CSV's first row) then every base row unchanged."""
    first = first_csv_timestamp(base_csv)
    limit = int(first.timestamp() * 1000)
    if len(ext_bars["t_ms"]) and int(ext_bars["t_ms"].max()) >= limit:
        raise ValueError("extension bars overlap the base CSV")
    if (np.diff(ext_bars["t_ms"]) <= 0).any():
        raise ValueError("extension bars not strictly increasing")
    out_csv = Path(out_csv)
    tmp = out_csv.with_name(f".{out_csv.name}.tmp")
    with tmp.open("w") as sink, Path(base_csv).open() as source:
        sink.write(source.readline())
        for line in B.to_csv_rows(ext_bars):
            sink.write(line + "\n")
        shutil.copyfileobj(source, sink, 1 << 24)
    os.replace(tmp, out_csv)
    return {"ext_rows": int(len(ext_bars["t_ms"])), "base_first": first.isoformat()}


def ext_manifest(base_manifest: dict, *, out_csv: str | Path, base_csv: str | Path, ext_rolls: list[dict],
                 extra: dict) -> dict:
    """The base manifest's schema for the extended CSV: new rolls first, new start, rows and sha."""
    out_csv = Path(out_csv)
    rows = sum(1 for _ in out_csv.open()) - 1
    with out_csv.open() as source:
        source.readline()
        start = source.readline().split(",", 1)[0]
    manifest = dict(base_manifest)
    manifest.update({
        "output_path": out_csv.name, "output_sha256": sha256_file(out_csv), "rows": rows,
        "start": datetime.fromisoformat(start).isoformat(),
        "roll_adjustments": list(ext_rolls) + list(base_manifest["roll_adjustments"]),
        "extension": dict(extra, base_csv_name=Path(base_csv).name, base_csv_sha256=sha256_file(base_csv),
                          base_output_sha256=base_manifest.get("output_sha256")),
    })
    return manifest


def merge_store_manifest(base: dict, ext: dict, ext_months: list[str], note: dict) -> dict:
    """Base manifest plus ``ext_months`` of the extension build (the base wins on every other day)."""
    in_ext = lambda day: day[:7].replace("-", "") in ext_months
    if set(ext_months) & set(base["months"]):
        raise ValueError("extension months overlap the base store")
    out = json.loads(json.dumps(base))
    out["months"] = sorted(set(base["months"]) | set(ext_months))
    out["days"] = {**{d: v for d, v in ext["days"].items() if in_ext(d)}, **base["days"]}
    out["days"] = dict(sorted(out["days"].items()))
    gaps = {}
    for key in set(base.get("gaps", {})) | set(ext.get("gaps", {})):
        b, e = base.get("gaps", {}).get(key, []), ext.get("gaps", {}).get(key, [])
        if all(isinstance(x, str) for x in b + e):
            gaps[key] = sorted(set(b) | {x for x in e if in_ext(x)})
        else:                                          # minute runs etc.: keep the extension's for its months
            gaps[key] = [x for x in e if in_ext(str(x.get("from", x.get("date", ""))
                                                    if isinstance(x, dict) else x)[:10])] + list(b)
    out["gaps"] = gaps
    out["contracts"] = {**{k: v for k, v in ext.get("contracts", {}).items() if k not in base["contracts"]},
                        **base["contracts"]}
    flow_days = sorted({d for d in ext["flow"]["days"] if in_ext(d)} | set(base["flow"]["days"]))
    if {k: v for k, v in ext["flow"].items() if k != "days"} != {k: v for k, v in base["flow"].items() if k != "days"}:
        raise ValueError("flow format/tick/levels/grouping differ between base and extension")
    out["flow"] = dict(base["flow"], days=flow_days)
    out["rollTable"] = ext["rollTable"]
    out.pop("tape", None)                              # the trade tape is not carried (flow-cause never reads it)
    out["extension"] = dict(note, months=ext_months, ext_roll_table_hash=ext["rollTable"].get("hash"))
    return out


def merge_store(base_root: str | Path, ext_root: str | Path, out_root: str | Path, ext_months: list[str],
                note: dict) -> dict:
    """Clone the day and flow files of both stores into ``out_root`` and write the merged manifest."""
    base_root, ext_root, out_root = Path(base_root), Path(ext_root), Path(out_root)
    base = json.loads((base_root / "manifest.json").read_text())
    ext = json.loads((ext_root / "manifest.json").read_text())
    merged = merge_store_manifest(base, ext, ext_months, note)
    counts = {}
    for sub in STORE_SUBDIRS:
        n = 0
        for root, pick in ((base_root, lambda d: d[:7].replace("-", "") not in ext_months),
                           (ext_root, lambda d: d[:7].replace("-", "") in ext_months)):
            for src in sorted((root / sub).glob("*.json.gz")):
                if pick(src.name[:10]):
                    clone(src, out_root / sub / src.name)
                    n += 1
        counts[sub] = n
    tmp = out_root / ".manifest.json.tmp"
    tmp.write_text(json.dumps(merged, indent=1))
    os.replace(tmp, out_root / "manifest.json")
    return counts


def trading_weekdays(days, start: str, end: str) -> list[str]:
    lo, hi = date.fromisoformat(start), date.fromisoformat(end)
    return sorted(d for d in days if lo <= date.fromisoformat(d) <= hi and date.fromisoformat(d).weekday() < 5)


def seed_cache(src_dir: str | Path, dst_dir: str | Path, days: list[str], suffixes=(".npz", ".meta.json")) -> int:
    """Clone ``<day><suffix>`` files of ``days`` present in ``src_dir`` into ``dst_dir``; returns days seeded."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    seeded = 0
    for day in days:
        files = [src_dir / f"{day}{s}" for s in suffixes]
        if all(f.is_file() for f in files):
            for f in files:
                clone(f, dst_dir / f.name)
            seeded += 1
    return seeded


def utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
