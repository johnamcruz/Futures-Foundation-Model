"""Decision rows, targets and arm-specific inputs for stage A (torch-free).

Every arm sees the same rows and the same price-shaped inputs (``price``):
log sigma in ticks, the hidden window's geometry (high-vwap, vwap-low; ticks
and sigma units), and the 59 context minutes' geometry (vwap, high and low
offsets from the anchor, sigma units). Review 2, N1. Only the flow content
differs between FLOW, SCALAR, PROXY and SHUF. Nothing in ``price`` or in the
flow tokens is taken from the hidden window's price path: the hidden window
contributes only its order-free aggregate ladder (centred on its own vwap)
and its two geometry scalars.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import features as fx
from .features import SC, DECISIONS, HIDDEN, CONTEXT, LADDER_BINS, SIGMA_BARS
from .normalize import (
    FLOW_CHANNELS, SIZE_BUCKETS, FoldNormalizer, bucket_sizes, transform_channels,
)
from .store import TICK

ANCHOR0 = fx.RTH_START_INDEX          # anchor grid boundary 90 (09:30) .. 480
N_ANCHORS = fx.LAST_DECISION - ANCHOR0 + 1   # 391
WINDOW = HIDDEN + CONTEXT             # 64 minutes of flow per decision
PRICE_DIM = 5 + 3 * CONTEXT
TOKEN_DIM = len(FLOW_CHANNELS) + 2    # + is_hidden + auction flag
ORACLE_DIM = 5 * HIDDEN


@dataclass
class Corpus:
    days: np.ndarray
    present: np.ndarray
    scal: np.ndarray
    sizes: np.ndarray
    ladder: np.ndarray
    touch: np.ndarray
    csv: np.ndarray
    agg_ladder: np.ndarray
    agg: np.ndarray

    @property
    def n(self) -> int:
        return len(self.days)

    def index_of(self, days) -> np.ndarray:
        lookup = {d: i for i, d in enumerate(self.days)}
        return np.asarray([lookup[d] for d in days], dtype=np.int64)


def load_corpus(cache_dir: str | Path, days: list[str]) -> Corpus:
    arrays = {key: [] for key in ("present", "scal", "sizes", "ladder", "touch", "csv", "agg_ladder", "agg")}
    for day in days:
        with np.load(Path(cache_dir) / f"{day}.npz") as data:
            for key in arrays:
                arrays[key].append(data[key])
    return Corpus(days=np.asarray(days), **{k: np.stack(v) for k, v in arrays.items()})


def flow_valid(corpus: Corpus) -> np.ndarray:
    """``[S, len(DECISIONS)]``: every one of the 64 minutes present, complete, with L1."""
    ok_min = (corpus.present & (np.nan_to_num(corpus.scal[..., SC["sideless"]], nan=1) == 0)
              & (np.nan_to_num(corpus.scal[..., SC["l1Events"]], nan=0) > 0)
              & np.isfinite(corpus.touch).all(-1) & np.isfinite(corpus.scal[..., SC["vwap"]]))
    csum = np.concatenate([np.zeros((corpus.n, 1), np.int64), np.cumsum(ok_min, 1)], 1)
    full = (csum[:, DECISIONS] - csum[:, DECISIONS - WINDOW]) == WINDOW
    return full & np.isfinite(corpus.agg[..., 0])


def sigma_points(csv: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Median 1-min high-low over the 64 bars with opens ``end-64 .. end-1`` (grid index).

    ``end`` is ``[S, K]`` grid boundaries; at least 48 of the 64 bars must exist.
    """
    ranges = csv[..., 1] - csv[..., 2]
    windows = np.lib.stride_tricks.sliding_window_view(ranges, SIGMA_BARS, axis=1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(windows, axis=-1)          # [S, 480-64+1], index = end-64
    count = np.isfinite(windows).sum(-1)
    med = np.where(count >= 48, med, np.nan)
    start = end - SIGMA_BARS
    ok = (start >= 0) & (start < med.shape[1])
    rows = np.broadcast_to(np.arange(csv.shape[0])[:, None], end.shape)
    out = np.full(end.shape, np.nan)
    out[ok] = med[rows[ok], start[ok]]
    return out


def price_valid_and_targets(corpus: Corpus, emb_valid: np.ndarray) -> dict:
    """r0, sigma and validity per ``[S, decision]``; emb_valid is ``[S, N_ANCHORS]``."""
    s = np.arange(corpus.n)[:, None]
    t = DECISIONS[None, :].repeat(corpus.n, 0)
    sigma = sigma_points(corpus.csv, t - HIDDEN)
    close_t = corpus.csv[s, t - 1, 3]
    close_a = corpus.csv[s, t - HIDDEN - 1, 3]
    r0 = (close_t - close_a) / sigma
    emb_ok = emb_valid[s, t - HIDDEN - ANCHOR0] & emb_valid[s, t - ANCHOR0]
    hidden_bars = np.stack([corpus.csv[s, t - HIDDEN + k] for k in range(HIDDEN)], 2)
    ok = (np.isfinite(r0) & (sigma > 0) & emb_ok & np.isfinite(hidden_bars).all((-1, -2)))
    return {"r0": r0, "sigma": sigma, "ok": ok}


def price_inputs(corpus: Corpus, s: np.ndarray, t: np.ndarray, sigma_pts: np.ndarray) -> np.ndarray:
    """Raw price-shaped inputs shared by every arm, ``[B, PRICE_DIM]`` (unscaled)."""
    sigma_ticks = sigma_pts / TICK
    vwap, high, low = (corpus.agg[s, t - DECISIONS[0], k] for k in range(3))
    geom_hi = (high - vwap) / TICK
    geom_lo = (vwap - low) / TICK
    anchor = corpus.scal[s, t - HIDDEN - 1, SC["vwap"]]
    minutes = (t - WINDOW)[:, None] + np.arange(CONTEXT)[None, :]
    ctx = np.stack([
        (corpus.scal[s[:, None], minutes, SC[name]] - anchor[:, None]) / TICK
        for name in ("vwap", "high", "low")
    ], 2) / sigma_ticks[:, None, None]
    return np.concatenate([
        np.stack([np.log(sigma_ticks), geom_hi, geom_lo, geom_hi / sigma_ticks, geom_lo / sigma_ticks], 1),
        ctx.reshape(len(s), -1),
    ], 1)


def hidden_flow_scalars(corpus: Corpus, s: np.ndarray, t: np.ndarray) -> dict:
    minutes = (t - HIDDEN)[:, None] + np.arange(HIDDEN)[None, :]
    bv = corpus.scal[s[:, None], minutes, SC["bv"]]
    sv = corpus.scal[s[:, None], minutes, SC["sv"]]
    vol = corpus.scal[s[:, None], minutes, SC["volume"]]
    return {"bv": bv, "sv": sv, "volume": vol, "A": (bv - sv).sum(1), "V": vol.sum(1)}


def derangement(sessions: np.ndarray, weekday: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Map each session to another session of the same block (no fixed points).

    Donors share the weekday; a weekday with a single session in the block is
    pooled with the other singletons (or the largest group) so the map stays a
    derangement inside the block.
    """
    groups = [np.flatnonzero(weekday == day) for day in np.unique(weekday)]
    singles = [g for g in groups if len(g) < 2]
    groups = [g for g in groups if len(g) >= 2]
    if singles:
        pooled = np.concatenate(singles)
        if len(pooled) >= 2:
            groups.append(pooled)
        elif groups:
            largest = int(np.argmax([len(g) for g in groups]))
            groups[largest] = np.concatenate([groups[largest], pooled])
        else:
            raise RuntimeError("SHUF needs at least two sessions inside a block")
    donor = np.empty(len(sessions), dtype=np.int64)
    for group in groups:
        order = group[rng.permutation(len(group))]
        donor[order] = sessions[np.roll(order, -1)]
    if (donor == sessions).any():
        raise RuntimeError("derangement left a fixed point")
    return donor


class CumulativeTicks:
    """Uniform-volume ladder over a tick interval (PROXY), via cumulative bin counts."""

    def __init__(self):
        offsets = np.arange(-fx._SPAN, fx._SPAN + 1)
        onehot = np.zeros((len(offsets), LADDER_BINS))
        onehot[np.arange(len(offsets)), fx.ladder_bin(offsets)] = 1
        self.cum = np.concatenate([np.zeros((1, LADDER_BINS)), np.cumsum(onehot, 0)], 0)

    def counts(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo = np.clip(lo, -fx._SPAN, fx._SPAN) + fx._SPAN
        hi = np.clip(hi, -fx._SPAN, fx._SPAN) + fx._SPAN
        return self.cum[hi + 1] - self.cum[lo]


_CUM = CumulativeTicks()


def proxy_ladder(vwap, high, low, volume) -> np.ndarray:
    """Hidden-or-minute volume spread uniformly over the real support, 50/50 by side."""
    centre = np.rint(vwap / TICK)
    lo = (np.rint(low / TICK) - centre).astype(np.int64)
    hi = (np.rint(high / TICK) - centre).astype(np.int64)
    n_ticks = np.maximum(hi - lo + 1, 1)[..., None]
    per = (np.nan_to_num(volume) / 2.0)[..., None] / n_ticks
    side = _CUM.counts(lo, hi) * per
    diag = _CUM.counts(lo + 1, hi + 1) * per
    return np.stack([side, side, diag], -2)


@dataclass
class FoldTables:
    """Per-fold views: rows per block, donor maps, scaled inputs' statistics."""
    norm: FoldNormalizer
    zw: np.ndarray                  # [S, N_ANCHORS, D] whitened price embedding
    rows: dict                      # block -> dict(s, t, r0, sigma, A, V, day)
    donors: dict                    # block -> {session index: donor index}
    lin_stats: dict


class BatchBuilder:
    """Builds the per-arm numpy inputs for a set of rows."""

    def __init__(self, corpus: Corpus, tables: FoldTables):
        self.c = corpus
        self.tab = tables
        norm = tables.norm
        self.n_slot = np.asarray(norm.n_slot, dtype=np.float64)
        self.price_mean = np.asarray(norm.price_scale["mean"])
        self.price_std = np.asarray(norm.price_scale["std"])
        self.ladder_scale = np.asarray(norm.ladder_scale)[None, None, :, None]

    def price(self, s, t, sigma):
        raw = price_inputs(self.c, s, t, sigma)
        return ((raw - self.price_mean) / self.price_std).astype(np.float32)

    def _flow_source(self, s, block, arm):
        if arm == "SHUF":
            donors = self.tab.donors[block]
            return np.asarray([donors[int(x)] for x in s])
        return s

    def tokens(self, s, t, *, arm: str, block: str):
        """Minute tokens ``[B, 64, TOKEN_DIM]`` and ladders ``[B, 65, 3, BINS]``."""
        c, norm = self.c, self.tab.norm
        src = self._flow_source(s, block, arm)
        minutes = (t - WINDOW)[:, None] + np.arange(WINDOW)[None, :]
        ss, mm = np.broadcast_to(src[:, None], minutes.shape), minutes
        flat_s, flat_m = ss.reshape(-1), mm.reshape(-1)
        if arm == "PROXY":
            real_s = np.broadcast_to(s[:, None], minutes.shape).reshape(-1)
            scal = c.scal[real_s, flat_m]
            vol = np.nan_to_num(scal[:, SC["volume"]])
            profile = np.asarray(norm.size_profile)
            raw = np.concatenate([
                np.stack([vol / 2, vol / 2, vol * norm.trades_per_contract], 1),
                (profile[0][None] * (vol / 2)[:, None]), (profile[1][None] * (vol / 2)[:, None]),
                np.broadcast_to(np.asarray(norm.touch_mean), (len(vol), 4)),
                self.n_slot[flat_m][:, None],
            ], 1)
            ladders = proxy_ladder(scal[:, SC["vwap"]], scal[:, SC["high"]], scal[:, SC["low"]], vol)
            auction = (np.nan_to_num(scal[:, SC["auction"]]) > 0).astype(np.float64)   # session clock, as FLOW
        else:
            scal = c.scal[flat_s, flat_m]
            sizes = bucket_sizes(c.sizes[flat_s, flat_m], norm.size_bucket_of_fine)
            raw = np.concatenate([
                scal[:, [SC["bv"], SC["sv"], SC["trades"]]], sizes, c.touch[flat_s, flat_m],
                self.n_slot[flat_m][:, None],
            ], 1)
            ladders = c.ladder[flat_s, flat_m].astype(np.float64)
            auction = (np.nan_to_num(scal[:, SC["auction"]]) > 0).astype(np.float64)
        chan = transform_channels(raw, norm).reshape(len(s), WINDOW, -1)
        hidden_flag = np.zeros((len(s), WINDOW, 1), np.float32)
        hidden_flag[:, CONTEXT:] = 1
        tok = np.concatenate([chan, hidden_flag, auction.reshape(len(s), WINDOW, 1).astype(np.float32)], 2)
        ladders = ladders.reshape(len(s), WINDOW, 3, LADDER_BINS)
        ladders[:, CONTEXT:] = 0.0          # hidden minutes: no per-minute ladder (order-free aggregate only)
        j = t - DECISIONS[0]
        if arm == "PROXY":
            agg = c.agg[s, j]
            agg_ladder = proxy_ladder(agg[:, 0], agg[:, 1], agg[:, 2], agg[:, 3])
        else:
            agg_ladder = c.agg_ladder[src, j].astype(np.float64)
        lad = np.concatenate([ladders, agg_ladder[:, None]], 1)
        lad = (np.log1p(lad) / self.ladder_scale).astype(np.float32)
        return tok.astype(np.float32), lad

    def oracle(self, s, t, sigma):
        bars = np.stack([self.c.csv[s, t - HIDDEN + k] for k in range(HIDDEN)], 1)
        anchor = self.c.csv[s, t - HIDDEN - 1, 3]
        rel = (bars[..., :4] - anchor[:, None, None]) / sigma[:, None, None]
        vol = np.log1p(bars[..., 4:5]) - 6.0
        return np.concatenate([rel, vol], 2).reshape(len(s), -1).astype(np.float32)

    def lin_raw(self, s, t, sigma):
        h = hidden_flow_scalars(self.c, s, t)
        slot = self.n_slot[(t - HIDDEN)[:, None] + np.arange(HIDDEN)[None, :]].sum(1)
        delta = h["A"]
        return np.concatenate([
            np.log1p(h["bv"]), np.log1p(h["sv"]),
            np.stack([np.log1p(h["bv"].sum(1)), np.log1p(h["sv"].sum(1)), np.log1p(h["V"]),
                      np.log1p(slot), delta, np.sign(delta) * np.sqrt(np.abs(delta)), delta / slot,
                      h["bv"].sum(1), h["sv"].sum(1), sigma / TICK], 1),
        ], 1)

    def lin(self, s, t, sigma):
        raw = self.lin_raw(s, t, sigma)
        st = self.tab.lin_stats
        flow = (raw - st["mean"]) / st["std"]
        return np.concatenate([self.zw(s, t - HIDDEN), self.price(s, t, sigma), flow], 1).astype(np.float32)

    def zw(self, s, anchor_t):
        return self.tab.zw[s, anchor_t - ANCHOR0]

    def batch(self, block: str, index: np.ndarray, arm: str) -> dict:
        rows = self.tab.rows[block]
        s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma"][index]
        z0 = self.zw(s, t - HIDDEN)
        out = {"z0": z0, "dz": self.zw(s, t) - z0, "price": self.price(s, t, sigma),
               "r0": rows["r0"][index].astype(np.float32)}
        if arm in ("FLOW", "SCALAR", "PROXY", "SHUF"):
            out["tok"], out["lad"] = self.tokens(s, t, arm=arm, block=block)
        if arm == "ORACLE":
            out["oracle"] = self.oracle(s, t, sigma)
        if arm == "LIN":
            out["lin"] = self.lin(s, t, sigma)
        return out


def build_rows(corpus: Corpus, split, *, emb_valid: np.ndarray, eval_stride: int,
               seed: int = 0) -> tuple[dict, dict]:
    """Rows per block and SHUF donor maps; rows are valid for every arm.

    Training rows use stride 1; validation and test rows use the
    non-overlapping evaluation stride (09:35, 09:40, ...).
    """
    fv = flow_valid(corpus)
    pt = price_valid_and_targets(corpus, emb_valid)
    weekday = np.asarray([np.datetime64(d).astype("datetime64[D]").astype(int) % 7 for d in corpus.days])
    rng = np.random.default_rng(seed)
    rows, donors = {}, {}
    for block in ("train", "validation", "test"):
        sessions = corpus.index_of(getattr(split, block))
        if len(sessions) == 0:
            rows[block], donors[block] = None, {}
            continue
        donor = derangement(sessions, weekday[sessions], rng)
        donors[block] = dict(zip(sessions.tolist(), donor.tolist()))
        stride = 1 if block == "train" else eval_stride
        cols = np.arange(0, len(DECISIONS), stride)
        ok = fv[sessions][:, cols] & fv[donor][:, cols] & pt["ok"][sessions][:, cols]
        si, ci = np.nonzero(ok)
        s, j = sessions[si], cols[ci]
        t = DECISIONS[j]
        h = hidden_flow_scalars(corpus, s, t)
        rows[block] = {
            "s": s, "t": t, "r0": pt["r0"][s, j], "sigma": pt["sigma"][s, j],
            "A": h["A"], "V": h["V"], "day": corpus.days[s],
        }
        assert_rows_inside(rows[block], getattr(split, block))
    return rows, donors


def assert_rows_inside(rows: dict, block_days) -> None:
    """Inputs and target reserve of every row stay inside its block (minor 5).

    The 64-minute flow window, the 256-bar price window and the hidden target
    all lie inside the row's own RTH session day (08:00-16:00 ET grid and the
    preceding bars of the same calendar day/overnight), and the session itself
    is in the block; sessions of different blocks are separated by the purge.
    """
    allowed = set(block_days)
    if not set(np.unique(rows["day"]).tolist()) <= allowed:
        raise RuntimeError("row from outside its split block")
    if (rows["t"] - WINDOW < 0).any() or (rows["t"] > fx.LAST_DECISION).any():
        raise RuntimeError("row window outside the session grid")


def fit_lin_stats(builder: BatchBuilder, rows: dict) -> dict:
    raw = builder.lin_raw(rows["s"], rows["t"], rows["sigma"])
    return {"mean": raw.mean(0), "std": np.maximum(raw.std(0), 1e-6)}


def rows_price_raw(corpus: Corpus, rows: dict) -> np.ndarray:
    return price_inputs(corpus, rows["s"], rows["t"], rows["sigma"])


def save_rows(path: Path, rows: dict) -> None:
    np.savez(path, **{k: v for k, v in rows.items()})


def describe_rows(rows: dict) -> dict:
    return {"rows": int(len(rows["s"])), "sessions": int(len(np.unique(rows["s"])))}


def json_safe(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
