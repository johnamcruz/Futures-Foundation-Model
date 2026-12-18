"""Stage C v3 model family (torch): Stage A's flow encoder over the 60-minute history -> later-move quantiles.

``y = g(Zw(t), price, side) + tanh(alpha) f(Zw(t), price, side, z_f)`` -> 13 quantiles of each of the 8 targets
(d_1..d_30, m_1..m_30). ``z_f`` is Stage A v3.2's ``FlowEncoder3`` (LoRA ``flow`` on the frozen Chronos-2 encoder with
the Mask adapter merged and frozen) over the 60 history tokens, warm-started from Stage A's encoder of the same fold,
arm and seed. PRICE-history is ``g`` alone (no encoder); LIN-history is the deterministic linear quantile unit.
Training loss: the mean pinball over the 8 targets plus VICReg on ``z_f`` (the contract's weights)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import QUANTILES, assert_only_flow_trainable, mlp, monotone_quantiles, pinball, vicreg
from .temporal3 import (A_ARM, DEPTH_ARMS_C3, F_ARMS_C3, LIN_ARM, N_T, PRICE_C_DIM, PRIMARY, SWAP_OF, Z_DIM,
                        readout_features_c3, readout_target_c3)

NQ = len(QUANTILES)


class HistoryModel3(nn.Module):
    def __init__(self, arm: str, encoder=None, *, z_dim: int = Z_DIM, alpha_init: float = 1.0):
        super().__init__()
        self.arm, self.encoder = arm, encoder
        base = z_dim + PRICE_C_DIM + 1
        self.g = mlp(base, N_T * NQ)
        if encoder is not None:
            self.f = mlp(base + encoder.z_dim, N_T * NQ)
            self.alpha = nn.Parameter(torch.full((), float(alpha_init)))
            if hasattr(encoder, "attach_depth"):
                encoder.attach_depth()             # after the heads: FLOW and FLOWD share every other initial weight

    def forward(self, batch):
        base = torch.cat([batch["z0"], batch["price"], batch["side"]], -1)
        y = self.g(base)
        zf = None
        if self.encoder is not None:
            zf = self.encoder(*(batch.get(k) for k in ("tok", "lad", "types", "dbin", "drel", "dtouch")))
            y = y + torch.tanh(self.alpha) * self.f(torch.cat([base, zf], -1))
        # (quantiles, dz, z_f): the generic loop's convention (train.infer / readout_mse); stage C has no dZ target
        return monotone_quantiles(y.reshape(-1, N_T, NQ)), y.new_zeros(len(y), 1), zf


def build_history_model(arm: str, backbone_factory, device: str, options: dict | None = None) -> HistoryModel3:
    from .model3 import FlowEncoder3, check_model_options, depth_touch_channels
    opts = check_model_options(options) if options is not None else {"alpha_init": 1.0, "token_linear_delta": False}
    encoder = None
    if arm in F_ARMS_C3:
        from .dataset3 import TOKEN_DIM
        encoder = FlowEncoder3(backbone_factory(), use_depth=arm in DEPTH_ARMS_C3, defer_depth=True,
                               token_dim=TOKEN_DIM + (1 if opts["token_linear_delta"] else 0),
                               touch_channels=depth_touch_channels(opts), dropout=float(opts.get("dropout", 0.0)),
                               depth_width=float(opts.get("depth_width", 1.0)))
    model = HistoryModel3(arm, encoder, alpha_init=float(opts["alpha_init"])).to(device)
    assert_only_flow_trainable(model)
    return model


def warm_encoder_state_c3(runner, fold_id: str, arm: str, seed: int) -> dict | None:
    """Stage A's trained encoder of the same fold, arm and seed (``flow_encoder.pt``); refused if missing."""
    if arm not in A_ARM:
        return None
    path = runner.run_dir / "stage_A" / f"fold_{fold_id}" / f"{A_ARM[arm]}_seed{seed}" / "flow_encoder.pt"
    if not path.is_file():
        from futures_foundation.orchestration.flow_cause import Refused
        raise Refused(f"stage C v3 needs stage A's {A_ARM[arm]} encoder for fold {fold_id} seed {seed}: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)["state"]


@torch.no_grad()
def infer_c3(model, builder, block: str, index: np.ndarray, arm: str, device: str, *, batch: int = 512,
             depth_from: str | None = None) -> dict:
    from .train import to_device
    model.eval()
    qs, zs = [], []
    for lo in range(0, len(index), batch):
        b = to_device(builder.batch(block, index[lo:lo + batch], arm, depth_from=depth_from), device)
        q, _, zf = model(b)
        qs.append(q.float().cpu().numpy())
        if zf is not None:
            zs.append(zf.float().cpu().numpy())
    out = {"q": np.concatenate(qs)}
    if zs:
        out["zf"] = np.concatenate(zs)
    return out


def primary_rows(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row primary loss: pinball of d_15 plus pinball of m_15."""
    from .stats import pinball_rows
    return sum(pinball_rows(q[:, k], y[:, k]) for k in PRIMARY)


class StageC3Family:
    lin_arm = LIN_ARM
    occlusion_arm = None

    @staticmethod
    def build(arm, backbone_factory, device, options=None):
        return build_history_model(arm, backbone_factory, device, options)

    @staticmethod
    def terms(model, batch, weights, *, train: bool):
        q, _, zf = model(batch)
        terms = {"pinball": pinball(q, batch["y"]).mean()}
        total = weights["pinball"] * terms["pinball"]
        if train and zf is not None:
            var_loss, cov_loss = vicreg(zf, weights.get("vicreg_std_target", 1.0))
            terms["vicreg_var"], terms["vicreg_cov"] = var_loss, cov_loss
            total = total + weights["vicreg_var"] * var_loss + weights["vicreg_cov"] * cov_loss
        terms["total"] = total
        return terms

    readout_features = staticmethod(readout_features_c3)
    readout_target = staticmethod(readout_target_c3)

    @staticmethod
    def fit_lin(builder, out_dir, seed, budget, identity):
        return fit_lin_c3(builder, Path(out_dir), seed, identity)

    @staticmethod
    def predict_and_save(model, builder, out_dir, arm, device, fit_idx, family):
        from .train import _atomic_npz
        rows = builder.tab.rows
        arrays = {}
        for block in ("validation", "test"):
            if rows.get(block) is None:
                continue
            out = infer_c3(model, builder, block, np.arange(len(rows[block]["s"])), arm, device)
            arrays[f"{block}_q"] = out["q"]
            if block == "test" and "zf" in out:
                arrays["test_zf"] = out["zf"]
        if arm in SWAP_OF and rows.get("test") is not None:          # the depth swap: the donor's depth, same model
            arrays["test_q_swap"] = infer_c3(model, builder, "test", np.arange(len(rows["test"]["s"])), arm, device,
                                             depth_from="donor")["q"]
        if model.encoder is not None:
            fit = infer_c3(model, builder, "train", fit_idx, arm, device)
            arrays["fit_zf"], arrays["fit_index"], arrays["fit_q"] = fit["zf"], fit_idx, fit["q"]
        _atomic_npz(Path(out_dir) / "pred.npz", **arrays)

    @staticmethod
    @torch.no_grad()
    def epoch_curves(model, builder, arm, device, train_idx, val_idx) -> dict:
        """Learning curves (report only): the primary loss on fixed training rows and on the validation rows."""
        out = {}
        for block, idx in (("train", train_idx), ("validation", val_idx)):
            q = infer_c3(model, builder, block, idx, arm, device)["q"]
            out[f"{block}_pinball_s1"] = float(primary_rows(q, builder.tab.rows[block]["y"][idx]).mean())
        return out


def fit_lin_c3(builder, out_dir: Path, seed: int, identity: str) -> dict:
    """LIN-history: one linear quantile model per target on the training rows (deterministic)."""
    from .lin import fit_lin, predict_lin
    from .train import _atomic_json, _atomic_npz
    rows = builder.tab.rows

    def inputs(block):
        idx = np.arange(len(rows[block]["s"]))
        return np.concatenate([builder.batch(block, idx[lo:lo + 8192], LIN_ARM)["lin"] for lo in range(0, len(idx), 8192)])
    x = inputs("train")
    params = [fit_lin(x, rows["train"]["y"][:, k], seed=0) for k in range(N_T)]
    arrays = {}
    for block in ("validation", "test"):
        if rows.get(block) is not None:
            xb = inputs(block)
            arrays[f"{block}_q"] = np.stack([predict_lin(p, xb) for p in params], 1)
    _atomic_npz(out_dir / "pred.npz", **arrays)
    summary = {"arm": LIN_ARM, "seed": seed, "identity": identity, "deterministic": True,
               "converged": all(bool(p["converged"]) for p in params),
               "heldout_pinball": [p["heldout_pinball"] for p in params]}
    _atomic_json(out_dir / "report.json", summary)
    _atomic_json(out_dir / "done.json", summary)
    return summary
