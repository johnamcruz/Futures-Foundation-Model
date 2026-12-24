"""Inference for contract v3 / v3.1 / v3.2 flow-cause checkpoints: order flow and L2 depth, both directions (torch).

``inference.FlowCauseEncoder.load`` stays the one entry point: it reads ``flow/flow_config.json`` and hands a checkpoint
with a ``v3`` block to this class. The row rule, builders, normalizer, whitening and scales are the training ones.

    enc = FlowCauseEncoder.load(checkpoint_dir, report_path, base_snapshot, device="mps")
    out = enc.embed_day("2024-03-05", store_root=..., parquet_root=..., bars=..., roll_adjustments=[...])

Per decision boundary ``t`` (``timestamps_ms``; every input closed at or before t), for the last ``span`` minutes:

- ``z_flow``, ``z_rev``: the encoder on the forward view (flow kept, the span's price and depth hidden) and on the
  reverse view (the span's flow and depth hidden);
- ``q``: 13 quantiles of the span's price move given its flow, in ``sigma`` units, beside the move itself ``r0``;
- ``rev``: the span's flow and depth totals expected from its price path, beside the totals themselves ``rev_y``
  (standardized; order ``rev_targets``);
- ``z_price``, ``z_price_w``, ``z_joint``: as in stage A v2 (z_price_w is Zw(t - span)).

These describe the span that just closed. None of them is a forecast.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np

from . import dataset as ds
from . import dataset3 as ds3
from . import features as fx
from .inference import SessionMasked
from .normalize import FoldNormalizer
from .sessions import session_mask_reasons
from .store import et_minute_ms

ARM = "FLOWD"
VERSIONS = ("v3", "v3.1", "v3.2")
TABLES = ("mu", "W", "depth_bin_scale", "depth_rel_scale", "depth_touch_scale", "rev_mean", "rev_std")


def is_v3(checkpoint: str | Path) -> bool:
    return "v3" in json.loads((Path(checkpoint) / "flow" / "flow_config.json").read_text())


def model_options(config: dict) -> dict | None:
    """The checkpoint's own model options; an unknown version, or options that do not fit it, is refused."""
    v3 = config["v3"]
    version, options = v3.get("contract_version"), v3.get("model_options")
    if version not in VERSIONS or (options is None) != (version == "v3"):
        raise ValueError(f"flow-cause checkpoint: contract {version!r} with model options {options!r} is not supported")
    return options


def day_depth(day: str, store_root, parquet_root) -> dict:
    """One session's depth and OFI arrays from the raw book, as the training caches hold them."""
    from .depth_features import build_depth_day
    from .ofi import build_ofi_day
    arrays, _ = build_depth_day(day, str(store_root), str(parquet_root))
    ofi, _ = build_ofi_day(day, str(store_root), str(parquet_root))
    out = {k: arrays[k][None] for k in ds3.DEPTH_KEYS}
    out.update(day=day, ofi=ofi["ofi"][None], ad=ofi["ad"][None])
    return out


class FlowCauseEncoder3:
    stage = "A"

    def __init__(self, model, normalizer, tables, options, price_base, device, report):
        self.model, self.norm, self.tables, self.options = model, normalizer, tables, options
        self.price_base, self.device, self.report = price_base, device, report
        self.fold_outcome = report.get("fold_outcome")

    @classmethod
    def from_verified(cls, checkpoint: Path, report: dict, base_snapshot, device: str) -> "FlowCauseEncoder3":
        """``report``: what ``artifact.verify_checkpoint`` returned for this directory."""
        from functools import partial
        from safetensors.torch import load_file
        from .model import load_flow_backbone
        from .model3 import build_model3, lora_config
        from .price_cache import load_price_model
        from .train import _load_trainable
        flow = Path(checkpoint) / "flow"
        options = model_options(json.loads((flow / "flow_config.json").read_text()))
        with np.load(flow / "tables.npz", allow_pickle=False) as data:
            tables = {k: data[k] for k in data.files}
        need = TABLES + (("delta_scale",) if (options or {}).get("token_linear_delta") else ())
        missing = [k for k in need if k not in tables]
        if missing:
            raise ValueError(f"flow-cause checkpoint tables lack {missing}")
        lora = lora_config(options)
        saved = json.loads((flow / "adapter_config.json").read_text())
        if (saved["r"], saved["lora_alpha"]) != (lora["r"], lora["lora_alpha"]):
            raise ValueError(f"flow LoRA r {saved['r']} / alpha {saved['lora_alpha']} is not the model options' "
                             f"{lora['r']} / {lora['lora_alpha']}")
        revision = report["base_revision"]
        _, price_base = load_price_model(Path(checkpoint), device, revision, base_snapshot)
        model = build_model3(ARM, partial(load_flow_backbone, checkpoint, "cpu", revision, base_snapshot, lora), "cpu",
                             options)
        state = {f"enc.lora.{k}": v for k, v in load_file(str(flow / "adapter_model.safetensors")).items()}
        state.update({f"enc.{k}": v for k, v in load_file(str(flow / "modules.safetensors")).items()})
        state.update({f"m.{k}": v for k, v in load_file(str(flow / "heads.safetensors")).items()})
        absent = {f"enc.{k}" for k in model.encoder.flow_state()} - set(state)     # PEFT ignores missing LoRA keys
        if absent:
            raise ValueError(f"flow-cause checkpoint lacks {sorted(absent)[:3]} ({len(absent)} keys)")
        _load_trainable(model, state)
        model.to(device).eval()
        return cls(model, FoldNormalizer.from_json((flow / "normalizer.json").read_text()), tables, options, price_base,
                   device, report)

    # -------------------------------------------------------------------- API
    def embed_day(self, day: str, *, store_root, parquet_root, bars: dict, roll_adjustments: list, depth: dict | None = None,
                  span: int = 1, batch: int = 256) -> dict:
        """Every valid decision boundary of one ET day. ``depth``: the day's :func:`day_depth`, if already built (the
        raw book replay is the slow part). A session training masks or leaves out raises ``SessionMasked``."""
        from .price_cache import anchor_windows, embed_windows
        from .store import StoreIndex, roll_mismatch_days
        if depth is not None and depth.get("day") != day:
            raise ValueError(f"depth is for {depth.get('day')}, not {day}")
        store = StoreIndex.open(store_root)
        grid0 = et_minute_ms(date.fromisoformat(day), fx.GRID_START)
        built = fx.build_day(day, fx.BuildPaths(str(store_root), str(parquet_root)), fx.csv_grid(bars, grid0))
        reasons = session_mask_reasons(built["meta"], in_l1_gaps=day in store.l1_gaps(),
                                       roll_mismatch=bool(roll_mismatch_days(store, roll_adjustments, [day])))
        reasons += ["L2 gap"] if day in store.l2_gaps() else []
        if reasons:
            raise SessionMasked(f"{day}: {reasons}")
        corpus = ds.Corpus(days=np.asarray([day]), **{k: built[k][None] for k in
                           ("present", "scal", "sizes", "ladder", "touch", "csv", "agg_ladder", "agg")})
        windows, emb_valid = anchor_windows(bars, day)
        emb = np.concatenate([embed_windows(self.price_base, windows[lo:lo + 96], self.device)
                              for lo in range(0, len(windows), 96)]).astype(np.float32)
        # training whitened the float16 price cache; round the same way
        zw = ((emb.astype(np.float16).astype(np.float32) - self.tables["mu"]) @ self.tables["W"]).astype(np.float32)
        depth = day_depth(day, store_root, parquet_root) if depth is None else depth
        out = self.predict_session(corpus, depth, emb_valid[None], zw[None], span=span, batch=batch)
        out["timestamps_ms"] = (grid0 + 60_000 * out["valid_boundaries"]).astype(np.int64)
        out["z_price"] = emb[out["valid_boundaries"] - ds3.ANCHOR0]
        return out

    def predict_session(self, corpus: ds.Corpus, depth: dict, emb_valid: np.ndarray, zw: np.ndarray, *, span: int = 1,
                        batch: int = 256) -> dict:
        """The model's outputs on one session's arrays (a one-session corpus)."""
        import torch
        from .train import to_device
        if corpus.n != 1:
            raise ValueError("predict_session takes one session")
        own, targets = ds3.valid_rows3(corpus, depth, emb_valid)
        j = np.flatnonzero(own[0])
        s, t = np.zeros(len(j), np.int64), ds3.DECISIONS[j]
        rows = {"s": s, "t": t, "donor": s, "r0_sp": targets["r0"][0, j], "sigma_sp": targets["sigma"][0, j]}
        tb = self.tables
        tables = ds3.FoldTables3(
            norm=self.norm, zw=zw, rows={"infer": rows}, donors={"infer": {}}, options=self.options,
            depth_scale={k: tb[f"depth_{k}_scale"] for k in ("bin", "rel", "touch")},
            rev_stats={"mean": tb["rev_mean"], "std": tb["rev_std"]},
            delta_scale=float(tb["delta_scale"][0]) if "delta_scale" in tb else None)
        builder = ds3.Builder3(corpus, depth, tables)
        z_dim, n_q = self.model.encoder.z_dim, self.model.head.n_q
        parts = {"z_flow": [np.zeros((0, z_dim), np.float32)], "z_rev": [np.zeros((0, z_dim), np.float32)],
                 "q": [np.zeros((0, n_q), np.float32)], "rev": [np.zeros((0, ds3.N_REV), np.float32)],
                 "rev_y": [np.zeros((0, ds3.N_REV), np.float32)], "z_joint": [np.zeros((0, 256), np.float32)]}
        with torch.inference_mode():
            for lo in range(0, len(j), batch):
                b = to_device(builder.batch("infer", np.arange(lo, min(lo + batch, len(j))), ARM, spans=span), self.device)
                q, _, zf, rev, zr = self.model.both(b, return_zr=True)
                joint = self.model.head.f[:4](torch.cat([b["z0"], b["price"], zf], -1))
                for key, value in (("z_flow", zf), ("z_rev", zr), ("q", q), ("rev", rev), ("rev_y", b["rev_y"]),
                                   ("z_joint", joint)):
                    parts[key].append(value.float().cpu().numpy())
        k = ds3.SPANS.index(span)
        return {"valid_boundaries": t, "r0": rows["r0_sp"][:, k], "sigma": rows["sigma_sp"][:, k],
                "z_price_w": zw[0, t - span - ds3.ANCHOR0], **{key: np.concatenate(v) for key, v in parts.items()},
                "rev_targets": list(ds3.REV_TARGETS), "checkpoint_sha256": self.report["checkpoint"]["sha256"]}
