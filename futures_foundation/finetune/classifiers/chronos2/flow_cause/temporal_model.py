"""Stage C model family (torch): F per window -> causal temporal module -> heads."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import FlowEncoder, assert_only_flow_trainable, mlp, monotone_quantiles, pinball, vicreg, QUANTILES
from .temporal import (F_ARMS_C, N_WIN, ORACLE_C_DIM, PRICE_C_DIM, PRIMARY, SUMMARY_DIM, TARGETS, TemporalBuilder)

N_T = len(TARGETS)
NQ = len(QUANTILES)


class HistoryModel(nn.Module):
    def __init__(self, arm: str, encoder: FlowEncoder | None, *, z_dim: int = 128, d: int = 128):
        super().__init__()
        self.arm, self.encoder = arm, encoder
        token_in = (encoder.z_dim if encoder is not None else SUMMARY_DIM) + 5
        self.uses_history = arm in F_ARMS_C or arm == "PRICE-history"
        if self.uses_history:
            self.window = nn.Linear(token_in, d)
            self.pos = nn.Parameter(torch.zeros(N_WIN, d))
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(layer, 2)
            self.register_buffer("causal", torch.triu(torch.full((N_WIN, N_WIN), float("-inf")), 1))
        base = z_dim + 2 + PRICE_C_DIM + (ORACLE_C_DIM if arm == "ORACLE-history" else 0)
        self.out = N_T * NQ + z_dim
        self.g = mlp(base, self.out)
        if self.uses_history:
            self.f = mlp(z_dim + 2 + PRICE_C_DIM + d, self.out)
            self.alpha = nn.Parameter(torch.zeros(()))
        self.z_dim = d

    def history(self, batch):
        bsz = batch["wgeom"].shape[0]
        if self.encoder is not None:
            z = self.encoder(batch["tok"], batch["lad"]).reshape(bsz, N_WIN, -1)
        else:
            z = batch["summ"]
        h = self.window(torch.cat([z, batch["wgeom"]], -1)) + self.pos
        return self.temporal(h, mask=self.causal)[:, -1]

    def forward(self, batch):
        parts = [batch["z0"], batch["orient"], batch["price"]]
        if self.arm == "ORACLE-history":
            parts.append(batch["oracle"])
        y = self.g(torch.cat(parts, -1))
        zh = None
        if self.uses_history:
            zh = self.history(batch)
            y = y + torch.tanh(self.alpha) * self.f(torch.cat(parts[:3] + [zh], -1))
        q = monotone_quantiles(y[..., :N_T * NQ].reshape(-1, N_T, NQ))
        return q, y[..., N_T * NQ:], zh


def warm_encoder_state(runner, fold_id: str, arm: str, seed: int) -> dict:
    a_arm = F_ARMS_C[arm]
    path = runner.run_dir / "stage_A" / f"fold_{fold_id}" / f"{a_arm}_seed{seed}" / "flow_encoder.pt"
    if not path.is_file():
        from futures_foundation.orchestration.flow_cause import Refused
        raise Refused(f"stage C needs stage A's {a_arm} encoder for fold {fold_id} seed {seed}: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)["state"]


class StageCFamily:
    lin_arm = "LIN-history"
    occlusion_arm = None

    @staticmethod
    def build(arm, backbone_factory, device):
        encoder = None
        if arm in F_ARMS_C:
            scalar = F_ARMS_C[arm] == "SCALAR"
            encoder = FlowEncoder(backbone_factory(), use_ladder=not scalar, use_sizes=not scalar)
        model = HistoryModel(arm, encoder).to(device)
        assert_only_flow_trainable(model)
        return model

    @staticmethod
    def terms(model, batch, weights, *, train: bool):
        q, dz, zh = model(batch)
        terms = {"pinball": pinball(q, batch["y"]).mean(), "dz": nn.functional.mse_loss(dz, batch["dz"])}
        total = weights["pinball"] * terms["pinball"] + weights["dz"] * terms["dz"]
        if train and zh is not None:
            var_loss, cov_loss = vicreg(zh, weights.get("vicreg_std_target", 1.0))
            terms["vicreg_var"], terms["vicreg_cov"] = var_loss, cov_loss
            total = total + weights["vicreg_var"] * var_loss + weights["vicreg_cov"] * cov_loss
        terms["total"] = total
        return terms

    @staticmethod
    def readout_features(builder: TemporalBuilder, block, index, z):
        rows = builder.tab.rows[block]
        s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma"][index]
        return np.concatenate([builder.zw(s, t), builder.orient(rows, index), builder.price(s, t, sigma), z], 1)

    @staticmethod
    def readout_target(builder, block, index):
        return builder.tab.rows[block]["y"][index, PRIMARY]

    @staticmethod
    def fit_lin(builder, out_dir, seed, budget, identity):
        from .lin import fit_lin, predict_lin
        from .train import _atomic_json, _atomic_npz
        rows = builder.tab.rows
        idx = np.arange(len(rows["train"]["s"]))
        x = np.concatenate([builder.batch("train", idx[lo:lo + 8192], "LIN-history")["lin"]
                            for lo in range(0, len(idx), 8192)])
        params = [fit_lin(x, rows["train"]["y"][:, k], seed=0) for k in range(N_T)]
        arrays = {}
        for block in ("validation", "test"):
            if rows.get(block) is None:
                continue
            bi = np.arange(len(rows[block]["s"]))
            xb = np.concatenate([builder.batch(block, bi[lo:lo + 8192], "LIN-history")["lin"]
                                 for lo in range(0, len(bi), 8192)])
            arrays[f"{block}_q"] = np.stack([predict_lin(p, xb) for p in params], 1)
        _atomic_npz(Path(out_dir) / "pred.npz", **arrays)
        summary = {"arm": "LIN-history", "seed": seed, "identity": identity, "deterministic": True,
                   "converged": all(p["converged"] for p in params),
                   "heldout_pinball": [p["heldout_pinball"] for p in params]}
        _atomic_json(Path(out_dir) / "report.json", summary)
        _atomic_json(Path(out_dir) / "done.json", summary)
        return summary
