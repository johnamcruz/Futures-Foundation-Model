"""Label-free checks of the artifact z_f (§3.7) — fail-fast sanity gates only.

Effective rank and per-dimension std are optimized directly by VICReg, so
passing them says little (Review 2 N5); the promotion evidence is the S6 ridge
readout in :mod:`.decision`. Cross-seed CKA and a fixed-fixture z_f hash are
reported.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .stats import effective_rank, linear_cka


def collapse_check(zf: np.ndarray, *, rank_min: float, std_min: float, std_frac: float) -> dict:
    std = zf.std(0)
    rank = effective_rank(zf)
    frac = float((std > std_min).mean())
    return {"effective_rank": rank, "std_frac_above": frac,
            "ok": bool(rank >= rank_min and frac >= std_frac)}


def cross_seed_cka(zfs: list[np.ndarray]) -> list[float]:
    return [linear_cka(zfs[i], zfs[j]) for i in range(len(zfs)) for j in range(i + 1, len(zfs))]


def fixture_tokens(seed: int = 20261216, token_dim: int | None = None):
    from .dataset import TOKEN_DIM, CONTEXT
    from .features import LADDER_BINS
    rng = np.random.default_rng(seed)
    tok = rng.normal(size=(4, 64, TOKEN_DIM if token_dim is None else token_dim)).astype(np.float32)
    tok[:, :, -2] = 0
    tok[:, CONTEXT:, -2] = 1
    lad = np.abs(rng.normal(size=(4, 65, 3, LADDER_BINS))).astype(np.float32)
    lad[:, CONTEXT:64] = 0
    return tok, lad


def zf_fixture_hash(encoder) -> dict:
    """z_f of a fixed fixture on CPU, rounded, hashed (determinism record)."""
    import copy
    import torch
    enc = copy.deepcopy(encoder).to("cpu").eval()
    tok, lad = fixture_tokens(token_dim=getattr(encoder, "token_dim", None))
    with torch.no_grad():
        z = enc(torch.from_numpy(tok), torch.from_numpy(lad)).numpy()
    return {"sha256": hashlib.sha256(np.round(z, 4).tobytes()).hexdigest(),
            "first": z[0, :4].tolist()}
