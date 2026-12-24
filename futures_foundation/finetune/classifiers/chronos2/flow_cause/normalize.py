"""Per-fold fitted transforms, refit for every fold on training sessions only.

Fitted here (never shared across folds): ``N_slot`` (train median volume per
ET minute slot), the 6 print-size buckets (volume quantiles of print size over
the fine bins), log1p winsor limits and channel statistics, ladder scales,
price-shaped scales, the PCA whitening of the frozen price embedding, and the
input-defined cutpoints used by the pass rule (|A| deciles and terciles,
volume terciles). Realized-response cutpoints for the evaluation grids are
fitted in :mod:`.report`, never here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from .features import SC, SIZE_FINE_EDGES

SIZE_BUCKETS = 6
WINSOR = (0.001, 0.999)
# raw per-minute flow channels standardized as log1p (order matters: the model's input layout)
FLOW_CHANNELS = ("bv", "sv", "trades") + tuple(
    f"size_{side}_{k}" for side in ("buy", "sell") for k in range(SIZE_BUCKETS)
) + ("touch_bid_twm", "touch_ask_twm", "touch_bid_end", "touch_ask_end", "n_slot")
FLAG_CHANNELS = ("auction",)
SIZE_SLICE = slice(3, 3 + 2 * SIZE_BUCKETS)
TOUCH_SLICE = slice(3 + 2 * SIZE_BUCKETS, 3 + 2 * SIZE_BUCKETS + 4)


@dataclass
class FoldNormalizer:
    fold: str
    train_sessions_sha256: str
    n_slot: list            # 480 medians (contracts)
    size_bucket_of_fine: list   # fine-bin index -> bucket
    size_bucket_edges: list     # bucket lower edges (contracts)
    log_mean: list
    log_std: list
    log_lo: list
    log_hi: list
    ladder_scale: list      # per ladder channel, std of log1p over train minutes
    trades_per_contract: float
    size_profile: list      # [2, SIZE_BUCKETS] mean volume share per side (PROXY)
    touch_mean: list        # raw mean touch sizes (PROXY)
    price_scale: dict       # name -> std (price-shaped inputs)
    cut_abs_a: list         # |A| deciles (9 cut points)
    cut_abs_a_terciles: list
    cut_a: list             # signed A deciles (positive control)
    cut_volume_terciles: list

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text: str) -> "FoldNormalizer":
        return cls(**json.loads(text))


def sessions_sha(sessions) -> str:
    return hashlib.sha256(json.dumps(sorted(sessions)).encode()).hexdigest()


def fit_size_buckets(sizes_fine_total: np.ndarray) -> tuple[list, list]:
    """Merge fine size bins into SIZE_BUCKETS by cumulative train volume."""
    share = sizes_fine_total / max(sizes_fine_total.sum(), 1.0)
    cumulative = np.cumsum(share)
    targets = np.arange(1, SIZE_BUCKETS) / SIZE_BUCKETS
    boundaries = []
    for target in targets:
        index = int(np.searchsorted(cumulative, target)) + 1
        last = boundaries[-1] if boundaries else 0
        index = min(max(index, last + 1), len(share) - (SIZE_BUCKETS - 1 - len(boundaries)))
        boundaries.append(index)
    bucket = np.zeros(len(share), dtype=np.int64)
    for b in boundaries:
        bucket[b:] += 1
    edges = [SIZE_FINE_EDGES[0]] + [SIZE_FINE_EDGES[b] for b in boundaries]
    return bucket.tolist(), edges


def bucket_sizes(sizes_fine: np.ndarray, bucket_of_fine) -> np.ndarray:
    """``[..., 2, F] -> [..., 2*SIZE_BUCKETS]`` (buy buckets then sell buckets)."""
    mapping = np.zeros((len(bucket_of_fine), SIZE_BUCKETS), dtype=np.float32)
    mapping[np.arange(len(bucket_of_fine)), np.asarray(bucket_of_fine)] = 1.0
    merged = sizes_fine.astype(np.float32) @ mapping
    return merged.reshape(*merged.shape[:-2], 2 * SIZE_BUCKETS)


def raw_minute_channels(corpus, rows_s: np.ndarray, rows_m: np.ndarray,
                        bucket_of_fine, n_slot: np.ndarray) -> np.ndarray:
    """Raw (pre-log) per-minute channel matrix in FLOW_CHANNELS order."""
    scal = corpus.scal[rows_s, rows_m]
    sizes = bucket_sizes(corpus.sizes[rows_s, rows_m], bucket_of_fine)
    touch = corpus.touch[rows_s, rows_m]
    slot = n_slot[rows_m][:, None]
    return np.concatenate([
        scal[:, [SC["bv"], SC["sv"], SC["trades"]]], sizes, touch, slot,
    ], axis=1)


def fit_normalizer(corpus, fold: str, train_index: np.ndarray, rows: dict) -> FoldNormalizer:
    """Fit every per-fold quantity from training sessions ``train_index`` only.

    ``rows`` holds the training decision rows (session index, decision t) and
    their hidden-window scalars ``A`` and ``volume`` for the cutpoints.
    """
    present = corpus.present[train_index] & (corpus.scal[train_index, :, SC["sideless"]] == 0)
    volume = np.where(present, corpus.scal[train_index, :, SC["volume"]], np.nan)
    with np.errstate(all="ignore"):
        n_slot = np.nanmedian(volume, axis=0)
    n_slot = np.where(np.isfinite(n_slot), n_slot, np.nanmedian(n_slot))
    s_idx, m_idx = np.nonzero(present)
    s_idx = train_index[s_idx]
    fine_total = corpus.sizes[s_idx, m_idx].sum(axis=(0, 1)).astype(np.float64)
    bucket_of_fine, edges = fit_size_buckets(fine_total)
    raw = raw_minute_channels(corpus, s_idx, m_idx, bucket_of_fine, n_slot)
    finite = np.isfinite(raw).all(1)
    logged = np.log1p(np.maximum(raw[finite], 0))
    lo = np.quantile(logged, WINSOR[0], axis=0)
    hi = np.quantile(logged, WINSOR[1], axis=0)
    clipped = np.clip(logged, lo, hi)
    mean, std = clipped.mean(0), np.maximum(clipped.std(0), 1e-6)
    ladder = np.log1p(corpus.ladder[s_idx, m_idx].astype(np.float64))
    ladder_scale = np.maximum(ladder.reshape(len(ladder), 3, -1).std(axis=(0, 2)), 1e-6)
    scal = corpus.scal[s_idx, m_idx]
    trades_per_contract = float(scal[:, SC["trades"]].sum() / max(scal[:, SC["volume"]].sum(), 1))
    sizes = bucket_sizes(corpus.sizes[s_idx, m_idx], bucket_of_fine).reshape(-1, 2, SIZE_BUCKETS)
    per_side = sizes.sum(0)
    size_profile = per_side / np.maximum(per_side.sum(1, keepdims=True), 1)
    touch_mean = np.nanmean(corpus.touch[s_idx, m_idx].astype(np.float64), axis=0)
    a, vol = rows["A"], rows["volume"]
    return FoldNormalizer(
        fold=fold,
        train_sessions_sha256=sessions_sha(corpus.days[train_index]),
        n_slot=n_slot.tolist(),
        size_bucket_of_fine=bucket_of_fine,
        size_bucket_edges=edges,
        log_mean=mean.tolist(), log_std=std.tolist(),
        log_lo=lo.tolist(), log_hi=hi.tolist(),
        ladder_scale=ladder_scale.tolist(),
        trades_per_contract=trades_per_contract,
        size_profile=size_profile.tolist(),
        touch_mean=touch_mean.tolist(),
        price_scale=fit_price_scale(rows["price"]),
        cut_abs_a=np.quantile(np.abs(a), np.arange(1, 10) / 10).tolist(),
        cut_abs_a_terciles=np.quantile(np.abs(a), [1 / 3, 2 / 3]).tolist(),
        cut_a=np.quantile(a, np.arange(1, 10) / 10).tolist(),
        cut_volume_terciles=np.quantile(vol, [1 / 3, 2 / 3]).tolist(),
    )


def fit_price_scale(price: np.ndarray) -> dict:
    """Scale of each price-shaped input column (no centering for offsets)."""
    finite = np.where(np.isfinite(price), price, np.nan)
    return {
        "mean": np.nanmean(finite, 0).tolist(),
        "std": np.maximum(np.nanstd(finite, 0), 1e-6).tolist(),
    }


def transform_channels(raw: np.ndarray, norm: FoldNormalizer) -> np.ndarray:
    logged = np.log1p(np.maximum(np.nan_to_num(raw, nan=0.0), 0))
    clipped = np.clip(logged, norm.log_lo, norm.log_hi)
    return ((clipped - np.asarray(norm.log_mean)) / np.asarray(norm.log_std)).astype(np.float32)


def fit_whitening(embeddings: np.ndarray, dim: int, seed: int = 0, max_rows: int = 200_000) -> dict:
    """PCA whitening ``Z = (e - mu) W`` to ``dim`` unit-variance components."""
    rng = np.random.default_rng(seed)
    if len(embeddings) > max_rows:
        embeddings = embeddings[np.sort(rng.choice(len(embeddings), max_rows, replace=False))]
    x = embeddings.astype(np.float64)
    mu = x.mean(0)
    cov = np.cov(x - mu, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:dim]
    values, vectors = values[order], vectors[:, order]
    signs = np.sign(vectors[np.abs(vectors).argmax(0), np.arange(dim)])
    vectors = vectors * signs
    w = vectors / np.sqrt(np.maximum(values, 1e-12))
    return {"mu": mu.astype(np.float32), "W": w.astype(np.float32),
            "explained": float(values.sum() / max(np.trace(cov), 1e-12))}


def apply_whitening(embeddings: np.ndarray, whitening: dict) -> np.ndarray:
    return ((embeddings.astype(np.float32) - whitening["mu"]) @ whitening["W"]).astype(np.float32)


def fit_whitening_rows(emb, sessions: np.ndarray, anchors: np.ndarray, dim: int, *, max_rows: int = 100_000,
                       seed: int = 0, chunk: int = 10_000) -> dict:
    """PCA whitening fitted on at most ``max_rows`` training rows, read from the memmap in
    chunks with the covariance accumulated in float64 (bounded memory)."""
    rng = np.random.default_rng(seed)
    pick = np.arange(len(sessions)) if len(sessions) <= max_rows else rng.choice(len(sessions), max_rows, replace=False)
    pick = pick[np.lexsort((anchors[pick], sessions[pick]))]
    d = emb.shape[-1]
    total, outer, n = np.zeros(d), np.zeros((d, d)), 0
    for lo in range(0, len(pick), chunk):
        idx = pick[lo:lo + chunk]
        x = np.asarray(emb[sessions[idx], anchors[idx]], dtype=np.float64)
        total += x.sum(0)
        outer += x.T @ x
        n += len(x)
    mu = total / n
    cov = (outer - n * np.outer(mu, mu)) / max(n - 1, 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:dim]
    values, vectors = values[order], vectors[:, order]
    signs = np.sign(vectors[np.abs(vectors).argmax(0), np.arange(dim)])
    vectors = vectors * signs
    w = vectors / np.sqrt(np.maximum(values, 1e-12))
    return {"mu": mu.astype(np.float32), "W": w.astype(np.float32),
            "explained": float(values.sum() / max(np.trace(cov), 1e-12)), "rows": int(n)}


def whitening_sha(whitening: dict) -> str:
    digest = hashlib.sha256()
    digest.update(whitening["mu"].tobytes())
    digest.update(whitening["W"].tobytes())
    return digest.hexdigest()
