"""Inference contract for flow-cause checkpoints (torch).

The checkpoint directory is a superset of the Mask checkpoint: its top-level PEFT adapter
is the incumbent Mask adapter, so every existing OHLCV path
(``_embed_worker.embed_window_chunks(checkpoint=<dir>)``, ffm-strategies'
``load_chronos2_encoder_spec``) loads it unchanged and returns the Mask REG embedding.
Order flow adds ``flow/``; this module is the one entry point that reads it (a contract v3 or later
checkpoint, with depth, is returned as ``inference3.FlowCauseEncoder3``).

    enc = FlowCauseEncoder.load(checkpoint_dir, report_path, base_snapshot, device="mps")
    out = enc.embed_day("2024-03-05", store_root=..., parquet_root=..., bars=load_csv_bars(...))
    out["timestamps_ms"], out["z_price"], out["z_flow"] (A) / out["z_hist"] (C), out["z_joint"]

Every output row is computed from data available at its decision boundary ``t``
(``timestamps_ms``, UTC epoch ms): flow minutes with open + 60 s <= t and price bars
closing at or before t. Rows whose window has an absent, incomplete or L1-less minute
are left out (``valid`` lists the kept boundaries). The code path is the training path
(same builders, normalizer and whitening from the checkpoint), so embeddings match training.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np

from . import dataset as ds
from . import features as fx
from .artifact import verify_checkpoint
from .normalize import FoldNormalizer
from .sessions import session_mask_reasons
from .store import et_minute_ms


class SessionMasked(ValueError):
    """The day is one training masks; no embedding is returned for it."""


class FlowCauseEncoder:
    def __init__(self, stage, model, normalizer, tables, price_base, device, report):
        self.stage, self.model, self.norm, self.tables = stage, model, normalizer, tables
        self.price_base, self.device, self.report = price_base, device, report

    @classmethod
    def load(cls, checkpoint: str | Path, report_path: str | Path, base_snapshot: str | Path,
             *, device: str = "cpu") -> "FlowCauseEncoder":
        import torch
        from safetensors.torch import load_file
        from .model import ArmModel, FlowEncoder, load_flow_backbone
        from .price_cache import load_price_model
        checkpoint = Path(checkpoint)
        report = verify_checkpoint(checkpoint, report_path)
        from .inference3 import FlowCauseEncoder3, is_v3
        if is_v3(checkpoint):                   # flow + depth (contract v3 and later): its own encoder and inputs
            if cls is not FlowCauseEncoder:     # a subclass's overrides would be silently ignored
                raise ValueError(f"{cls.__name__} does not support contract v3 checkpoints")
            return FlowCauseEncoder3.from_verified(checkpoint, report, base_snapshot, device)
        revision = report["base_revision"]
        stage = "A" if report["stage"] == "flow_cause_masked" else "C"
        # price side: the checkpoint's own top-level adapter (byte copy of the Mask adapter)
        _, price_base = load_price_model(checkpoint, device, revision, base_snapshot)
        backbone = load_flow_backbone(checkpoint, device, revision, base_snapshot)
        encoder = FlowEncoder(backbone)
        lora = load_file(str(checkpoint / "flow" / "adapter_model.safetensors"))
        modules = load_file(str(checkpoint / "flow" / "modules.safetensors"))
        state = {f"lora.{k}": v for k, v in lora.items()}
        state.update({k: v for k, v in modules.items() if not k.startswith("temporal.")})
        encoder.load_flow_state(state)
        heads = load_file(str(checkpoint / "flow" / "heads.safetensors"))
        if stage == "A":
            model = ArmModel("FLOW", encoder)
        else:
            from .temporal_model import HistoryModel
            model = HistoryModel("FLOW-history", encoder)
        own = {k[len("temporal."):]: v for k, v in modules.items() if k.startswith("temporal.")}
        own.update(heads)
        result = model.load_state_dict(own, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith("encoder.")]
        if missing or result.unexpected_keys:
            raise ValueError(f"flow-cause head/temporal state mismatch: {missing} {result.unexpected_keys}")
        model.to(device).eval()
        normalizer = FoldNormalizer.from_json((checkpoint / "flow" / "normalizer.json").read_text())
        with np.load(checkpoint / "flow" / "tables.npz", allow_pickle=False) as data:
            tables = {k: data[k] for k in data.files}
        encoder_obj = cls(stage, model, normalizer, tables, price_base, device, report)
        encoder_obj.fold_outcome = report.get("fold_outcome")
        return encoder_obj

    # ------------------------------------------------------------------ helpers
    def _price_embeddings(self, bars: dict, day: str) -> tuple[np.ndarray, np.ndarray]:
        from .price_cache import anchor_windows, embed_windows
        windows, valid = anchor_windows(bars, day)
        out = np.concatenate([embed_windows(self.price_base, windows[lo:lo + 96], self.device)
                              for lo in range(0, len(windows), 96)])
        return out.astype(np.float32), valid

    def _zw(self, emb: np.ndarray) -> np.ndarray:
        # training whitened the float16 price cache; round the same way
        return ((emb.astype(np.float16).astype(np.float32) - self.tables["mu"]) @ self.tables["W"]).astype(np.float32)

    def _joint(self, batch_t, zf):
        import torch
        head = self.model.head if self.stage == "A" else self.model
        if self.stage == "A":
            parts = [batch_t["z0"], batch_t["price"], zf]
        else:
            parts = [batch_t["z0"], batch_t["orient"], batch_t["price"], zf]
        return head.f[:4](torch.cat(parts, -1))

    # -------------------------------------------------------------------- API
    def embed_day(self, day: str, *, store_root, parquet_root, bars: dict, roll_adjustments: list,
                  batch: int = 256) -> dict:
        """Embeddings for every valid decision boundary of one ET day.

        Sessions that training masks (roll mismatch, L1 gap, L1 parity, RTH clock check) raise
        ``SessionMasked`` with the reasons; ``roll_adjustments`` is the CSV manifest's list.
        """
        import torch
        from .store import StoreIndex, roll_mismatch_days
        from .train import to_device
        paths = fx.BuildPaths(str(store_root), str(parquet_root))
        grid0 = et_minute_ms(date.fromisoformat(day), fx.GRID_START)
        built = fx.build_day(day, paths, fx.csv_grid(bars, grid0))
        store = StoreIndex.open(store_root)
        reasons = session_mask_reasons(built["meta"], in_l1_gaps=day in store.l1_gaps(),
                                          roll_mismatch=bool(roll_mismatch_days(store, roll_adjustments, [day])))
        if reasons:
            raise SessionMasked(f"{day}: {reasons}")
        with torch.inference_mode():
            return self._embed_built(day, built, grid0, bars, batch, to_device)

    def _embed_built(self, day, built, grid0, bars, batch, to_device) -> dict:
        corpus = ds.Corpus(days=np.asarray([day]), **{k: built[k][None] for k in
                           ("present", "scal", "sizes", "ladder", "touch", "csv", "agg_ladder", "agg")})
        emb, emb_valid = self._price_embeddings(bars, day)
        zw = self._zw(emb)[None]
        if self.stage == "A":
            builder, rows = self._rows_a(corpus, emb_valid[None], zw)
        else:
            builder, rows = self._rows_c(corpus, emb_valid[None], zw)
        z_out, joint = [], []
        index = np.arange(len(rows["s"]))
        for lo in range(0, len(index), batch):
            b = to_device(builder.batch("infer", index[lo:lo + batch], "FLOW" if self.stage == "A" else "FLOW-history"),
                          self.device)
            if self.stage == "A":
                zf = self.model.encoder(b["tok"], b["lad"])
            else:
                zf = self.model.history(b)
            z_out.append(zf.float().cpu().numpy())
            joint.append(self._joint(b, zf).float().cpu().numpy())
        t = rows["t"]
        key = "z_flow" if self.stage == "A" else "z_hist"
        out = {
            "timestamps_ms": (grid0 + 60_000 * t).astype(np.int64), "valid_boundaries": t,
            "z_price": emb[t - ds.ANCHOR0], key: np.concatenate(z_out) if z_out else np.zeros((0, 128), np.float32),
            "z_joint": np.concatenate(joint) if joint else np.zeros((0, 256), np.float32),
            "checkpoint_sha256": self.report["checkpoint"]["sha256"],
        }
        if self.stage == "A":
            out["z_price_w"] = zw[0, t - ds.HIDDEN - ds.ANCHOR0]
        else:
            out["orientation"] = builder.orient(rows, np.arange(len(t)))
        return out

    def _rows_a(self, corpus, emb_valid, zw):
        fv = ds.flow_valid(corpus)
        pt = ds.price_valid_and_targets(corpus, emb_valid)
        j = np.flatnonzero(fv[0] & pt["ok"][0])
        s = np.zeros(len(j), np.int64)
        t = fx.DECISIONS[j]
        h = ds.hidden_flow_scalars(corpus, s, t)
        rows = {"s": s, "t": t, "r0": pt["r0"][0, j], "sigma": pt["sigma"][0, j], "A": h["A"], "V": h["V"],
                "day": corpus.days[s]}
        tables = ds.FoldTables(norm=self.norm, zw=zw, rows={"infer": rows}, donors={"infer": {}}, lin_stats=None)
        return ds.BatchBuilder(corpus, tables), rows

    def _rows_c(self, corpus, emb_valid, zw):
        from . import temporal as tc
        ok_min = tc.minute_ok(corpus)
        csum = np.concatenate([np.zeros((1, 1), np.int64), np.cumsum(ok_min, 1)], 1)
        t_all = tc.DECISIONS_C
        keep = (csum[0, t_all] - csum[0, t_all - tc.WIN * tc.N_WIN]) == tc.WIN * tc.N_WIN
        for k in range(tc.N_WIN):
            keep &= np.isfinite(corpus.agg[0, t_all - tc.WIN * k - fx.DECISIONS[0], 0])
        sigma = ds.sigma_points(corpus.csv, t_all[None])[0]
        keep &= np.isfinite(sigma) & (sigma > 0) & emb_valid[0, t_all - ds.ANCHOR0]
        t = t_all[keep]
        s = np.zeros(len(t), np.int64)
        minutes = (t - tc.WIN * tc.N_WIN)[:, None] + np.arange(tc.WIN * tc.N_WIN)[None, :]
        pressure = (corpus.scal[0, minutes, fx.SC["bv"]] - corpus.scal[0, minutes, fx.SC["sv"]]).sum(1)
        rows = {"s": s, "t": t, "sigma": sigma[keep], "pressure": pressure,
                "side": np.where(pressure >= 0, 1.0, -1.0), "day": corpus.days[s],
                "y": np.full((len(t), 6), np.nan, np.float32)}       # later responses are unknown at t
        tables = tc.CTables(norm=self.norm, zw=zw, rows={"infer": rows},
                            donors={"infer": {}}, price_scale={"mean": self.tables["price_mean"], "std": self.tables["price_std"]},
                            lin_stats=None, size_stats=(float(self.tables["size_mean"]), float(self.tables["size_std"])))
        builder = tc.TemporalBuilder(corpus, tables)
        return builder, rows
