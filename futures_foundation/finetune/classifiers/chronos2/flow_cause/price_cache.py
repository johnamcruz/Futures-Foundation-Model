"""Frozen ``de8dc18e`` REG cache of NQ 1-min price windows (the effect side).

``e(T)`` is the ordered five-variate REG concatenation (5 x 512) of the 256
one-minute OHLCV bars whose close is at or before anchor ``T``, computed with
``_load_trainable_adapter`` + ``_standardize`` + ``_reg_embeddings_concat``
in eval mode under ``no_grad``. No gradient ever reaches Chronos and the
incumbent adapter file is only read. The cache is fold-independent; its
identity covers the CSV bytes, the parent tree and adapter hashes, the base
revision, the anchors and this code; it never includes the whitening.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import ANCHOR0, N_ANCHORS
from .features import GRID_START
from .store import et_minute_ms, sha256_file

EMB_DIM = 2560
CONTEXT_BARS = 256
VERSION = "chronos2_flow_cause_price_cache_v1"


def anchor_windows(bars: dict, day: str) -> tuple[np.ndarray, np.ndarray]:
    """``[N_ANCHORS, 5, 256]`` raw OHLCV windows and their validity for one day."""
    grid0 = et_minute_ms(date.fromisoformat(day), GRID_START)
    anchors = grid0 + 60_000 * (ANCHOR0 + np.arange(N_ANCHORS))
    last = np.searchsorted(bars["t_ms"], anchors - 60_000, side="right") - 1
    valid = (last >= CONTEXT_BARS - 1)
    # the last bar must be recent: closed within 5 minutes before the anchor
    valid &= bars["t_ms"][np.clip(last, 0, None)] >= anchors - 6 * 60_000
    index = np.clip(last, CONTEXT_BARS - 1, None)[:, None] - np.arange(CONTEXT_BARS - 1, -1, -1)[None, :]
    windows = bars["ohlcv"][index].transpose(0, 2, 1).astype(np.float32)
    return windows, valid


def identity(*, csv_sha: str, parent_tree_sha: str, adapter_sha: str, base_revision: str,
             days: list[str], code_sha: str) -> dict:
    payload = {
        "version": VERSION, "csv_sha256": csv_sha, "parent_tree_sha256": parent_tree_sha,
        "adapter_sha256": adapter_sha, "base_revision": base_revision, "days": days,
        "anchor0": ANCHOR0, "n_anchors": N_ANCHORS, "context_bars": CONTEXT_BARS,
        "grid_start": GRID_START, "code_sha256": code_sha,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def load_price_model(parent: str | Path, device: str, base_revision: str, base_snapshot: str | Path):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.ssl_stages import _load_trainable_adapter

    model, base = _load_trainable_adapter(
        parent, device, base_revision=base_revision, base_snapshot=base_snapshot)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, base


def embed_windows(base, windows: np.ndarray, device: str) -> np.ndarray:
    import torch
    from futures_foundation.finetune.classifiers.chronos2.ssl_stages import (
        _reg_embeddings_concat, _standardize,
    )

    with torch.no_grad():
        x = torch.from_numpy(windows).to(device)
        z, finite = _standardize(x)
        out = _reg_embeddings_concat(base, z, finite)
    return out.float().cpu().numpy()


def build_price_cache(out_dir: str | Path, days: list[str], bars: dict, ident: dict, *,
                      parent: str | Path, device: str, base_revision: str,
                      base_snapshot: str | Path, batch: int = 96, log=print) -> Path:
    """Resumable: sessions are written in order and ``progress.json`` marks the next one."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_path = out_dir / "identity.json"
    if id_path.is_file():
        if json.loads(id_path.read_text())["sha256"] != ident["sha256"]:
            raise RuntimeError(f"price cache identity mismatch in {out_dir}; use a fresh directory")
    else:
        id_path.write_text(json.dumps(ident, indent=2, sort_keys=True))
    shape = (len(days), N_ANCHORS, EMB_DIM)
    emb_path, valid_path, progress_path = out_dir / "emb.f16", out_dir / "valid.npy", out_dir / "progress.json"
    mode = "r+" if emb_path.is_file() else "w+"
    emb = np.memmap(emb_path, dtype=np.float16, mode=mode, shape=shape)
    valid = np.load(valid_path) if valid_path.is_file() else np.zeros(shape[:2], dtype=bool)
    start = json.loads(progress_path.read_text())["next"] if progress_path.is_file() else 0
    if start >= len(days):
        return out_dir
    _, base = load_price_model(parent, device, base_revision, base_snapshot)
    import time
    clock = time.time()
    for index in range(start, len(days)):
        windows, ok = anchor_windows(bars, days[index])
        out = np.zeros((N_ANCHORS, EMB_DIM), dtype=np.float32)
        for lo in range(0, N_ANCHORS, batch):
            out[lo:lo + batch] = embed_windows(base, windows[lo:lo + batch], device)
        if not np.isfinite(out).all():
            raise RuntimeError(f"non-finite price embedding on {days[index]}")
        emb[index] = out.astype(np.float16)
        valid[index] = ok
        if index % 20 == 19 or index == len(days) - 1:
            emb.flush()
            tmp_valid = out_dir / ".valid.tmp.npy"
            np.save(tmp_valid, valid)
            tmp_valid.replace(valid_path)
            progress_path.write_text(json.dumps({"next": index + 1}))
            rate = (index + 1 - start) * N_ANCHORS / max(time.time() - clock, 1e-9)
            log(f"price cache {index + 1}/{len(days)} sessions, {rate:.0f} windows/s")
    (out_dir / "complete.json").write_text(json.dumps({"sessions": len(days)}))
    return out_dir


def open_price_cache(out_dir: str | Path, days: list[str], ident: dict):
    out_dir = Path(out_dir)
    stored = json.loads((out_dir / "identity.json").read_text())
    if stored["sha256"] != ident["sha256"] or not (out_dir / "complete.json").is_file():
        raise RuntimeError("price cache identity mismatch or incomplete")
    emb = np.memmap(out_dir / "emb.f16", dtype=np.float16, mode="r", shape=(len(days), N_ANCHORS, EMB_DIM))
    return emb, np.load(out_dir / "valid.npy")


def retention_fixture() -> np.ndarray:
    """A fixed synthetic ``[1, 5, 256]`` OHLCV window (deterministic)."""
    rng = np.random.default_rng(20261216)
    close = 15000 + np.cumsum(rng.normal(0, 2.0, 256))
    open_ = close + rng.normal(0, 0.5, 256)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 1.0, 256))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 1.0, 256))
    volume = rng.integers(100, 2000, 256).astype(np.float64)
    return np.stack([open_, high, low, close, volume])[None].astype(np.float32)


def retention_check(parent, base_revision, base_snapshot, reference: dict, tol: float = 1e-5) -> dict:
    """Adapter file hash plus a CPU fixture embedding within ``tol`` (minor 6)."""
    adapter = Path(parent) / "adapter_model.safetensors"
    adapter_sha = sha256_file(adapter)
    _, base = load_price_model(parent, "cpu", base_revision, base_snapshot)
    value = embed_windows(base, retention_fixture(), "cpu")[0]
    ref = np.asarray(reference["embedding"], dtype=np.float32)
    max_abs = float(np.max(np.abs(value - ref)))
    return {"adapter_sha256": adapter_sha, "adapter_ok": adapter_sha == reference["adapter_sha256"],
            "fixture_max_abs": max_abs, "fixture_ok": max_abs <= tol,
            "ok": adapter_sha == reference["adapter_sha256"] and max_abs <= tol}
