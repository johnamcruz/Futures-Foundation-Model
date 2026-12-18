"""Flow-cause caches for an extended universe, keyed exactly as the runner keys them.

Each cache lives at ``<out_root>/<kind>/<identity>`` (a ``--reuse-cache-dir`` root). The identity is the
repo's own (``features.feature_identity``, ``depth_features.depth_identity``, ``ofi.ofi_identity``,
``price_cache.identity``) over the extended store manifest, the extended CSV and the full day list, so a
runner with ``universe.data_start`` at the extension's start finds them. Per-day files of existing caches are
cloned in first (``--seed-root``), then the repo's builders fill the missing days.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np

from . import layout as L

FLOW_CAUSE = "futures_foundation.finetune.classifiers.chronos2.flow_cause"


def _lib():
    import importlib
    store = importlib.import_module(f"{FLOW_CAUSE}.store")
    return Path(store.__file__).resolve().parent


def candidate_days(store_root, data_start: str, data_end: str) -> list[str]:
    """The runner's ``candidate_days``: store flow days that are weekdays in range and have a day file."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import store as S
    store = S.StoreIndex.open(store_root)
    days = S.trading_weekdays(store.flow_days, data_start, data_end)
    return [d for d in days if store.day_path(d).is_file()]


def identities(data_dir, data_start: str, data_end: str) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import (
        depth_features as dfx, features as fx, ofi as fo, store as S)
    lib = _lib()
    store_root = Path(data_dir) / "derived" / "NQ"
    store = S.StoreIndex.open(store_root)
    days = candidate_days(store_root, data_start, data_end)
    csv_sha = S.sha256_file(Path(data_dir) / "NQ_1min.csv")
    return {
        "days": days, "store_manifest_sha256": store.manifest_sha256, "csv_sha256": csv_sha,
        "features": fx.feature_identity(store_manifest_sha=store.manifest_sha256, csv_sha=csv_sha,
                                        code_sha=fx.code_identity([lib / "features.py", lib / "touch.py", lib / "store.py"]),
                                        days=days),
        "depth": dfx.depth_identity(store_manifest_sha=store.manifest_sha256,
                                    code_sha=fx.code_identity(dfx.code_paths()), days=days),
        "ofi": fo.ofi_identity(store_manifest_sha=store.manifest_sha256,
                               code_sha=fx.code_identity(fo.code_paths()), days=days),
    }


def _seed(kind: str, out: Path, days: list[str], seed_roots) -> int:
    seeded = 0
    for root in seed_roots:
        for src in sorted((Path(root) / kind).glob("*")):
            if src.is_dir() and (src / "metas.json").is_file():
                seeded += L.seed_cache(src, out, [d for d in days if not (out / f"{d}.npz").is_file()])
    return seeded


def build_caches(data_dir, parquet_root, out_root, data_start: str, data_end: str, *, seed_roots=(),
                 workers: int = 6, kinds=("features", "depth", "ofi"), log=print) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import (
        depth_features as dfx, features as fx, ofi as fo)
    ids = identities(data_dir, data_start, data_end)
    days = ids["days"]
    store_root = str(Path(data_dir) / "derived" / "NQ")
    report = {"days": len(days), "first": days[0], "last": days[-1]}
    for kind in kinds:
        out = Path(out_root) / kind / ids[kind]
        if (out / "metas.json").is_file():
            report[kind] = {"dir": str(out), "reused": True}
            continue
        out.mkdir(parents=True, exist_ok=True)
        seeded = _seed(kind, out, days, seed_roots)
        t0 = time.time()
        log(f"{kind}: {len(days)} days, {seeded} seeded -> {out}")
        if kind == "features":
            bars = fx.load_csv_bars(Path(data_dir) / "NQ_1min.csv", "2025-12-01")
            metas = fx.build_feature_cache(days, fx.BuildPaths(store_root, str(parquet_root)), bars, out, workers=workers)
        elif kind == "depth":
            metas = dfx.build_depth_cache(days, store_root, str(parquet_root), out, workers=workers, log=log)
        else:
            from concurrent.futures import ProcessPoolExecutor
            jobs = [(d, store_root, str(parquet_root), str(out)) for d in days]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                metas = dict(pool.map(fo._build_one, jobs, chunksize=4))
        tmp = out / ".metas.json.tmp"
        tmp.write_text(json.dumps(metas, sort_keys=True))
        os.replace(tmp, out / "metas.json")
        report[kind] = {"dir": str(out), "seeded": seeded, "built": len(days) - seeded,
                        "seconds": round(time.time() - t0, 1)}
    return report


def usable_days(data_dir, data_start: str, data_end: str, feature_dir) -> dict:
    """The runner's ``sessions`` masks (roll mismatch, L1 gap, parity, RTH clock, no day file)."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import store as S
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.sessions import session_mask_reasons
    store_root = Path(data_dir) / "derived" / "NQ"
    store = S.StoreIndex.open(store_root)
    calendar = S.trading_weekdays(store.flow_days, data_start, data_end)
    candidates = [d for d in calendar if store.day_path(d).is_file()]
    metas = json.loads((Path(feature_dir) / "metas.json").read_text())
    manifest = json.loads((Path(data_dir) / "NQ_1min.csv.manifest.json").read_text())
    roll = S.roll_mismatch_days(store, manifest["roll_adjustments"], candidates)
    gaps = store.l1_gaps()
    reasons = {}
    for day in calendar:
        why = ["no store day file (quarantine) or not built"] if day not in metas else \
            session_mask_reasons(metas[day], in_l1_gaps=day in gaps, roll_mismatch=day in roll)
        if why:
            reasons[day] = why
    return {"calendar": calendar, "usable": [d for d in calendar if d not in reasons], "masked": reasons}


def build_price(data_dir, out_root, data_start: str, data_end: str, *, parent, base_snapshot, base_revision,
                device: str = "cpu", seed_dir=None, batch: int = 96, log=print) -> dict:
    """The price cache over the usable days; rows of ``seed_dir`` (an older cache of the same windows) are copied
    by day, the rest embedded with the repo's ``anchor_windows`` + ``embed_windows``."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx, price_cache as pc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset import N_ANCHORS
    from futures_foundation.finetune.classifiers.chronos2.ssl_stages import tree_sha256
    lib = _lib()
    ids = identities(data_dir, data_start, data_end)
    sess = usable_days(data_dir, data_start, data_end, Path(out_root) / "features" / ids["features"])
    days = sess["usable"]
    adapter = L.sha256_file(Path(parent) / "adapter_model.safetensors")
    ident = pc.identity(csv_sha=ids["csv_sha256"], parent_tree_sha=tree_sha256(parent), adapter_sha=adapter,
                        base_revision=base_revision, days=days,
                        code_sha=fx.code_identity([lib / "price_cache.py", lib / "dataset.py"]))
    out = Path(out_root) / "price" / ident["sha256"]
    if (out / "complete.json").is_file():
        return {"dir": str(out), "reused": True, "days": len(days)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "identity.json").write_text(json.dumps(ident, indent=2, sort_keys=True))
    shape = (len(days), N_ANCHORS, pc.EMB_DIM)
    emb = np.memmap(out / "emb.f16", dtype=np.float16, mode="w+", shape=shape)
    valid = np.zeros(shape[:2], dtype=bool)
    bars = fx.load_csv_bars(Path(data_dir) / "NQ_1min.csv", "2025-12-01")
    copied = set()
    if seed_dir is not None:
        old = json.loads((Path(seed_dir) / "identity.json").read_text())
        old_emb = np.memmap(Path(seed_dir) / "emb.f16", dtype=np.float16, mode="r",
                            shape=(len(old["days"]), N_ANCHORS, pc.EMB_DIM))
        old_valid = np.load(Path(seed_dir) / "valid.npy")
        where = {d: i for i, d in enumerate(old["days"])}
        for i, day in enumerate(days):
            if day in where:
                windows, ok = pc.anchor_windows(bars, day)
                if not np.array_equal(ok, old_valid[where[day]]):
                    continue                              # different windows: embed it again
                emb[i] = old_emb[where[day]]
                valid[i] = ok
                copied.add(day)
    _, base = pc.load_price_model(parent, device, base_revision, base_snapshot)
    t0, todo = time.time(), [i for i, d in enumerate(days) if d not in copied]
    for n, i in enumerate(todo):
        windows, ok = pc.anchor_windows(bars, days[i])
        block = np.zeros((N_ANCHORS, pc.EMB_DIM), dtype=np.float32)
        for lo in range(0, N_ANCHORS, batch):
            block[lo:lo + batch] = pc.embed_windows(base, windows[lo:lo + batch], device)
        if not np.isfinite(block).all():
            raise RuntimeError(f"non-finite price embedding on {days[i]}")
        emb[i] = block.astype(np.float16)
        valid[i] = ok
        if n % 10 == 9:
            log(f"price: {n + 1}/{len(todo)} embedded, {(n + 1) * N_ANCHORS / (time.time() - t0):.0f} windows/s")
    emb.flush()
    np.save(out / "valid.npy", valid)
    (out / "progress.json").write_text(json.dumps({"next": len(days)}))
    (out / "complete.json").write_text(json.dumps({"sessions": len(days), "copied": len(copied),
                                                   "embedded": len(todo), "device": device}))
    return {"dir": str(out), "days": len(days), "copied": len(copied), "embedded": len(todo),
            "seconds": round(time.time() - t0, 1)}
