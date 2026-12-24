"""Stage B infrastructure: matched-negative contrastive learning (DESIGN PENDING).

Built per v2.2 but refused by the orchestrator until a redesigned contract is
frozen (DESIGN-REVIEW-2 B-1: the specified negatives cannot be supplied; B-2:
anchor and candidate share exact geometry and volume). What is here:

* :func:`info_nce` — InfoNCE over K explicit negatives (no in-batch negatives);
* :func:`negative_supply` — counts the matched negatives available per anchor
  inside one block, so a redesign can show its supply on fit data first;
* :class:`StageBHooks` — refuses to run.

Negatives never use a realized outcome: matching reads only inputs (time of
day, geometry, flow scalars, the starting embedding).
"""
from __future__ import annotations

import numpy as np


def info_nce(anchor, positive, negatives, temperature: float = 0.1):
    """``anchor [B,D]``, ``positive [B,D]``, ``negatives [B,K,D]`` (L2-normalised) -> mean loss."""
    import torch
    import torch.nn.functional as F
    pos = (anchor * positive).sum(-1, keepdim=True)
    neg = torch.einsum("bd,bkd->bk", anchor, negatives)
    logits = torch.cat([pos, neg], -1) / temperature
    return F.cross_entropy(logits, torch.zeros(len(anchor), dtype=torch.long, device=anchor.device))


def negative_supply(rows: dict, z: np.ndarray, geom: np.ndarray, cut_abs_a, cut_volume, *,
                    tod_minutes: int = 30, geom_ticks: float = 2.0, z_top: float = 0.01,
                    max_anchors: int = 2000, seed: int = 0) -> dict:
    """Matched negatives per anchor inside one block (inputs only; no outcome)."""
    rng = np.random.default_rng(seed)
    n = len(rows["s"])
    anchors = rng.choice(n, min(n, max_anchors), replace=False)
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    sample = rng.integers(0, n, (20000, 2))
    z_cut = np.quantile((zn[sample[:, 0]] * zn[sample[:, 1]]).sum(1), 1 - z_top)
    dec_a = np.searchsorted(cut_abs_a, np.abs(rows["A"]))
    dec_v = np.searchsorted(cut_volume, rows["V"])
    sign = np.sign(rows["A"])
    counts_pre, counts = [], []
    for i in anchors:
        ok = ((rows["day"] != rows["day"][i]) & (np.abs(rows["t"] - rows["t"][i]) <= tod_minutes)
              & (np.abs(geom - geom[i]) <= geom_ticks).all(1) & (sign == sign[i])
              & (dec_a == dec_a[i]) & (dec_v == dec_v[i]))
        counts_pre.append(int(ok.sum()))
        counts.append(int((ok & ((zn @ zn[i]) >= z_cut)).sum()))
    counts_pre, counts = np.asarray(counts_pre), np.asarray(counts)
    return {"anchors": int(len(anchors)), "mean_before_z": float(counts_pre.mean()),
            "mean_after_z": float(counts.mean()), "share_with_8": float((counts >= 8).mean())}


class StageBHooks:
    def __getattr__(self, name):
        from futures_foundation.orchestration.flow_cause import Refused
        raise Refused("stage B is design pending (DESIGN-REVIEW-2 B-1, B-2); "
                      "it runs only after a redesigned contract is frozen")
