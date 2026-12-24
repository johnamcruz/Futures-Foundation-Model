"""Stage A v3 rows, targets and inputs: flow + depth <-> price at spans of 1, 2, 3 and 5 minutes (torch-free).

Contract ``chronos2_flow_cause_stage_a_v3``. A row is a decision boundary ``t`` of one session; the token
window is always the 64 minutes ``t-64 .. t-1`` and its last ``s`` minutes (the span, opens
``t-s .. t-1``) are hidden from the price side. Every arm sees the same rows (paired) and the same
price-shaped inputs (v2 layout with HIDDEN replaced by ``s``).

What a hidden minute keeps (forward view), and why (leak rule): its v2 raw flow channels (aggressor
volume, trades, print sizes, L1 touch sizes, N_slot) and the span's order-free aggregate trade ladder
centred on the span vwap. **No depth input of a hidden minute reaches the forward view** (pre-registered
gate, owner decision 2026-12-16): levels behind the touch are consumed *because* price traverses them, so
flux at distance >= 1 is the effect showing up in the inputs (fold-0 fit sessions: R^2 0.38 of r0_1 alone);
the distance-0 channels (refills and fills at the touch, the cause we want) had to pass a measured gate
(standalone R^2 < 0.05 and gain < 0.01 over delta + 5-second aggressor volumes) and did not (0.46, +0.076),
so every hidden-minute depth block is zeroed. FLOWD's depth is the context minutes' depth, including the
book at the span start (the last context minute's ``book_end``). In the reverse direction the span's depth
stays a target.

The reverse view of the same row masks every hidden minute's flow and depth (and the aggregate token),
gives those tokens the 4th token type ("masked") and asks a second head for the span's flow and depth
totals from the price side (``Zw(t)``, the price inputs and the span's price path).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from . import dataset as ds
from . import depth_features as dfx
from .features import DECISIONS, LADDER_BINS, SC
from .normalize import FoldNormalizer, bucket_sizes, fit_normalizer, transform_channels
from .store import TICK

SPANS = tuple(dfx.SPANS)                    # (1, 2, 3, 5)
MAX_SPAN = max(SPANS)
WINDOW = ds.WINDOW                          # 64 token minutes
PRICE_CONTEXT = ds.CONTEXT                  # 59 context minutes in the price inputs
PRICE_DIM = ds.PRICE_DIM                    # 182
TOKEN_DIM = ds.TOKEN_DIM
ANCHOR0 = ds.ANCHOR0
TYPE_CONTEXT, TYPE_HIDDEN, TYPE_AGG, TYPE_MASKED = 0, 1, 2, 3
N_TYPES = 4
REL, STEPS = dfx.REL, dfx.STEPS
BIN_CHANNELS = ("book_bid", "book_ask", "obs_bid", "obs_ask",
                "flux_bid_add", "flux_bid_rem", "flux_ask_add", "flux_ask_rem")
REL_CHANNELS = ("book_rel_bid", "book_rel_ask", "flux_rel_bid_add", "flux_rel_bid_rem",
                "flux_rel_ask_add", "flux_rel_ask_rem")
TOUCH_CHANNELS = tuple(dfx.TOUCH_SERIES)
HIDDEN_DEPTH_KEPT = ()                      # gate outcome: nothing of a hidden minute's depth is an input
GATE_RESULT = {"sessions": "fold-0 fit 2021-05-03..2021-12-31, chronological 70/30 inner split (101 / 45 sessions)",
               "flux_rel_d1plus_alone_r2": 0.3840, "d0_standalone_r2": 0.4645, "d0_gain_over_delta_aggressor": 0.0755,
               "rule": "keep d0 iff standalone < 0.05 and gain < 0.01", "branch": "zero all hidden depth",
               # the same gate, same split, applied after the review to the other span-derived inputs
               "aggregate_trade_ladder_span1": {"standalone_r2": 0.5987, "gain": 0.0521, "branch": "zero"},
               "span_geometry": {"standalone_r2": 0.2716, "gain": 0.0439, "branch": "zero"},
               # measured, kept (review round 2): trade aggression by print size is the cause under study
               "hidden_print_size_buckets": {"standalone_r2": 0.4453, "gain": 0.0263, "branch": "keep (cause)"}}
SPAN_GEOMETRY_INPUT = False      # gate: the span's high-vwap / vwap-low columns are zero (layout kept, PRICE_DIM 182)
AGG_LADDER_INPUT = False         # gate: the aggregate token's trade ladder is zero in the forward view
CONTEXT_TOUCH_SUMS = ("bid_add", "bid_rem", "ask_add", "ask_rem")
PATH_DIM = 5 * MAX_SPAN                     # (open, high, low, close - anchor close) / sigma + flag, x 5
REV_TARGETS = ("log1p_buy_volume", "log1p_sell_volume", "log1p_trades",
               "log1p_flux_rel_bid_add", "log1p_flux_rel_bid_rem", "log1p_flux_rel_ask_add",
               "log1p_flux_rel_ask_rem", "depth_change_bid", "depth_change_ask", "ofi")
N_REV = len(REV_TARGETS)
F_ARMS3 = ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF")
DEPTH_ARMS = ("FLOWD", "DEPTH_SHUF", "SHUF")
HEAD_ARMS3 = ("GEOM", "PRICE")
ARMS3 = ("LIN", "FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF", "GEOM", "PRICE")
DEPTH_KEYS = ("valid", "book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch", "agg_sp", "agg_ladder_sp")
LIN_DIM = 2 * MAX_SPAN + 10
VIEW_REL = 10                               # the L2 view: about ten levels; beyond it nothing is observed
LIND_EXTRA = 4 + 4 + 2 * VIEW_REL
# Linear baselines in the deterministic LIN unit: name -> pred.npz key prefix. The *_P (parity) variants use only
# what the forward view gives FLOWD (in-span trades and aggressor volumes, the per-minute L1 touch sizes of the
# tokens, the span-start state); LIN_OFI / LIN_OFI_DEPTH use the paper's OFI with in-span touch price and queue
# events, which FLOWD cannot see: a reference ceiling, never in the pass rule.
LINEAR_BASELINES = {"LIN": "", "LIND": "lind_", "LIN_OFI": "lin_ofi_", "LIN_OFI_DEPTH": "lin_ofi_depth_",
                    "LIN_OFI_P": "lin_ofi_p_", "LIN_OFI_DEPTH_P": "lin_ofi_depth_p_"}
LINEAR_EXTRA = {"LIN": 0, "LIND": LIND_EXTRA, "LIN_OFI": 1, "LIN_OFI_DEPTH": 3, "LIN_OFI_P": 1, "LIN_OFI_DEPTH_P": 4}


def span_index(spans) -> np.ndarray:
    lookup = {s: i for i, s in enumerate(SPANS)}
    return np.asarray([lookup[int(s)] for s in np.ravel(spans)], dtype=np.int64).reshape(np.shape(spans))


def load_depth_arrays(cache_dir: str | Path, days, keys=DEPTH_KEYS) -> dict:
    """Depth arrays for ``days`` (preallocated, one read per day; ``touch_off_end`` is not an input)."""
    days = list(days)
    out = {}
    for i, day in enumerate(days):
        with np.load(Path(cache_dir) / f"{day}.npz") as data:
            if not out:
                out = {k: np.empty((len(days),) + data[k].shape, data[k].dtype) for k in keys}
            for k in keys:
                out[k][i] = data[k]
    return out


# ------------------------------------------------------------------ validity and targets
def depth_window_valid(depth: dict) -> np.ndarray:
    """``[S, len(DECISIONS)]``: depth valid at every one of the 64 token minutes."""
    valid = depth["valid"].astype(np.int64)
    csum = np.concatenate([np.zeros((len(valid), 1), np.int64), np.cumsum(valid, 1)], 1)
    return (csum[:, DECISIONS] - csum[:, DECISIONS - WINDOW]) == WINDOW


def span_targets(corpus: ds.Corpus, depth: dict, emb_valid: np.ndarray) -> dict:
    """Per session, decision and span: r0_s, sigma_s and validity (every span valid).

    r0_s = (close_t - close_{t-s}) / sigma_s with closes from the 1-min CSV (``csv[t-1]`` vs
    ``csv[t-s-1]``) and sigma_s the median 1-min range of the 64 bars before the anchor ``t-s``.
    A row needs every span valid (training draws any span): sigma > 0, finite r0, the whitened
    embedding valid at ``t`` and ``t-s``, the span's bars finite and its trade aggregate present.
    """
    n, n_dec = corpus.n, len(DECISIONS)
    srow = np.arange(n)[:, None]
    t = np.broadcast_to(DECISIONS[None, :], (n, n_dec))
    close_t = corpus.csv[srow, t - 1, 3]
    r0 = np.full((n, n_dec, len(SPANS)), np.nan)
    sigma = np.full((n, n_dec, len(SPANS)), np.nan)
    ok = emb_valid[srow, t - ANCHOR0].copy()
    for k, s in enumerate(SPANS):
        sig = ds.sigma_points(corpus.csv, t - s)
        with np.errstate(all="ignore"):
            r = (close_t - corpus.csv[srow, t - s - 1, 3]) / sig
        bars = np.stack([corpus.csv[srow, t - s + i] for i in range(s)], 2)
        agg = depth["agg_sp"][:, :, k]
        ok &= (np.isfinite(r) & (np.nan_to_num(sig) > 0) & emb_valid[srow, t - s - ANCHOR0]
               & np.isfinite(bars).all((-1, -2)) & np.isfinite(agg).all(-1) & (np.nan_to_num(agg[..., 3]) > 0))
        r0[..., k], sigma[..., k] = r, sig
    return {"r0": r0, "sigma": sigma, "ok": ok}


def span_flow_scalars(corpus: ds.Corpus, s: np.ndarray, t: np.ndarray, spans: np.ndarray) -> dict:
    """Signed aggression A, volume V, buy and sell volume summed over each row's own span."""
    k = np.arange(MAX_SPAN)[None, :]
    on = k < spans[:, None]
    m = np.where(on, t[:, None] - spans[:, None] + k, t[:, None] - 1)
    take = lambda name: np.where(on, np.nan_to_num(corpus.scal[s[:, None], m, SC[name]]), 0.0)
    bv, sv, vol = take("bv"), take("sv"), take("volume")
    return {"bv": bv, "sv": sv, "volume": vol, "on": on, "minutes": m,
            "A": (bv - sv).sum(1), "V": vol.sum(1)}


def valid_rows3(corpus: ds.Corpus, depth: dict, emb_valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """``[S, len(DECISIONS)]``: the decisions a session can serve on its own data (training and inference share this
    rule; a row also needs its session outside the L2 gaps), and the span targets it was read from."""
    pt = span_targets(corpus, depth, emb_valid)
    own = ds.flow_valid(corpus) & pt["ok"] & depth_window_valid(depth)
    if "ad" in depth:                       # OFI baselines and targets: AD > 0 over the longest span
        ad_ok = np.stack([np.nan_to_num(depth["ad"][:, DECISIONS - k]) > 0 for k in range(1, MAX_SPAN + 1)], 0).all(0)
        own &= ad_ok & np.isfinite(depth["ofi"][:, DECISIONS - 1])
    return own, pt


def build_rows3(corpus: ds.Corpus, depth: dict, split, *, emb_valid: np.ndarray, l2_gap_days,
                eval_stride: int = 1, seed: int = 0) -> tuple[dict, dict]:
    """Rows per block and donor maps; a row is valid for every arm (paired).

    Valid: v2 ``flow_valid`` (64 minutes present, complete, L1, touch), every span's price target
    (:func:`span_targets`), depth valid at all 64 minutes, the session not an L2-gap day, and the same
    for the donor at the same decision. Donors (DEPTH_SHUF, SHUF) are a same-weekday derangement inside
    the block over the sessions that have at least one valid row of their own (v2 ``derangement``).
    """
    own, pt = valid_rows3(corpus, depth, emb_valid)
    own &= ~np.isin(corpus.days, sorted(l2_gap_days))[:, None]
    weekday = np.asarray([np.datetime64(d).astype("datetime64[D]").astype(int) % 7 for d in corpus.days])
    rng = np.random.default_rng(seed)
    rows, donors = {}, {}
    for block in ("train", "validation", "test"):
        sessions = corpus.index_of(getattr(split, block))
        sessions = sessions[own[sessions].any(1)] if len(sessions) else sessions
        if len(sessions) < 2:
            rows[block], donors[block] = None, {}
            continue
        donor = ds.derangement(sessions, weekday[sessions], rng)
        donors[block] = dict(zip(sessions.tolist(), donor.tolist()))
        stride = 1 if block == "train" else eval_stride
        cols = np.arange(0, len(DECISIONS), stride)
        ok = own[sessions][:, cols] & own[donor][:, cols]
        si, ci = np.nonzero(ok)
        s, j = sessions[si], cols[ci]
        t = DECISIONS[j]
        per_span = [span_flow_scalars(corpus, s, t, np.full(len(s), sp)) for sp in SPANS]
        r0_sp, sigma_sp = pt["r0"][s, j], pt["sigma"][s, j]
        rows[block] = {
            "s": s, "t": t, "j": j, "day": corpus.days[s], "donor": donor[si],
            "r0_sp": r0_sp, "sigma_sp": sigma_sp,
            "A_sp": np.stack([h["A"] for h in per_span], 1), "V_sp": np.stack([h["V"] for h in per_span], 1),
            # span-1 views (the headline span) under the v2 names the shared code reads
            "r0": r0_sp[:, 0], "sigma": sigma_sp[:, 0], "A": per_span[0]["A"], "V": per_span[0]["V"],
        }
        ds.assert_rows_inside(rows[block], getattr(split, block))
    return rows, donors


def zero_move_share(rows: dict) -> float:
    """Share of rows with r0_1 == 0 exactly (tick discreteness at one minute)."""
    return float(np.mean(rows["r0_sp"][:, 0] == 0)) if rows is not None and len(rows["r0_sp"]) else float("nan")


# ------------------------------------------------------------------ price-side inputs
def price_inputs3(corpus: ds.Corpus, depth: dict, s, t, spans, sigma) -> np.ndarray:
    """Raw price inputs for span s (v2 layout, HIDDEN replaced by s): log sigma ticks, the span's
    geometry (high-vwap, vwap-low; ticks and sigma units) and the 59 context minutes before the span
    (``t-s-59 .. t-s-1``) as vwap/high/low offsets from the anchor vwap ``scal[t-s-1]`` (sigma units)."""
    k = span_index(spans)
    sigma_ticks = sigma / TICK
    agg = depth["agg_sp"][s, t - DECISIONS[0], k]
    vwap, high, low = agg[:, 0], agg[:, 1], agg[:, 2]
    geom_hi, geom_lo = (high - vwap) / TICK, (vwap - low) / TICK
    if not SPAN_GEOMETRY_INPUT:      # pre-registered gate (GATE_RESULT): the span's range is hidden-move information
        geom_hi, geom_lo = np.zeros_like(geom_hi), np.zeros_like(geom_lo)
    anchor = corpus.scal[s, t - spans - 1, SC["vwap"]]
    minutes = (t - spans - PRICE_CONTEXT)[:, None] + np.arange(PRICE_CONTEXT)[None, :]
    ctx = np.stack([(corpus.scal[s[:, None], minutes, SC[name]] - anchor[:, None]) / TICK
                    for name in ("vwap", "high", "low")], 2) / sigma_ticks[:, None, None]
    return np.concatenate([
        np.stack([np.log(sigma_ticks), geom_hi, geom_lo, geom_hi / sigma_ticks, geom_lo / sigma_ticks], 1),
        ctx.reshape(len(s), -1)], 1)


def span_path(corpus: ds.Corpus, s, t, spans, sigma) -> np.ndarray:
    """Reverse-head price path ``[B, 25]``: per span minute (open, high, low, close - anchor close) /
    sigma, padded to 5 minutes, with a present flag. No volume (volume is flow, a reverse target)."""
    anchor = corpus.csv[s, t - spans - 1, 3]
    out = np.zeros((len(s), MAX_SPAN, 5))
    for i in range(MAX_SPAN):
        on = i < spans
        m = np.where(on, t - spans + i, t - 1)
        rel = (corpus.csv[s, m, :4] - anchor[:, None]) / sigma[:, None]
        out[:, i, :4] = np.where(on[:, None], rel, 0.0)
        out[:, i, 4] = on
    return out.reshape(len(s), -1)


def hidden_mask(spans) -> np.ndarray:
    """``[B, 64]``: token minute k is hidden iff k >= 64 - s (minute index t-64+k >= t-s)."""
    return np.arange(WINDOW)[None, :] >= (WINDOW - np.asarray(spans))[:, None]


def reverse_view(inputs: dict, spans) -> dict:
    """The reverse view of a forward batch: every hidden minute's flow and depth zeroed, the
    aggregate token zeroed, those tokens typed ``masked``; context minutes unchanged."""
    hidden = hidden_mask(spans)
    out = {}
    tok = inputs["tok"].copy()
    tok[hidden] = 0.0
    lad = inputs["lad"].copy()
    lad[:, :WINDOW][hidden] = 0.0
    lad[:, WINDOW] = 0.0
    types = inputs["types"].copy()
    types[:, :WINDOW][hidden] = TYPE_MASKED
    types[:, WINDOW] = TYPE_MASKED
    out.update(tok=tok, lad=lad, types=types)
    for key in ("dbin", "drel", "dtouch"):
        if key in inputs:
            x = inputs[key].copy()
            x[hidden] = 0.0
            out[key] = x
    return out


# ------------------------------------------------------------------ fold tables
@dataclass
class FoldTables3:
    norm: FoldNormalizer
    zw: np.ndarray
    rows: dict
    donors: dict
    depth_scale: dict | None = None
    rev_stats: dict | None = None
    lin_stats: dict | None = None
    export_tables: dict | None = None
    options: dict | None = None          # contract v3.1 ``model.options`` (None: contract v3, unchanged)
    delta_scale: float | None = None     # v3.1 token_linear_delta: train std of per-minute (bv - sv) / N_slot

    def fitted_sha256(self) -> str:
        """Every fitted quantity of the fold (normalizer, depth scales, reverse-target and LIN scales; v3.1:
        the model options and the delta-channel scale, added only when set so a v3 fold's sha is unchanged)."""
        fields = {"norm": self.norm.sha256(), "depth_scale": self.depth_scale,
                  "rev_stats": self.rev_stats, "lin_stats": self.lin_stats}
        if self.options is not None:
            fields.update(options=self.options, delta_scale=self.delta_scale)
        payload = json.dumps(fields, sort_keys=True, default=lambda o: np.asarray(o).tolist())
        return hashlib.sha256(payload.encode()).hexdigest()


def _std_log(x: np.ndarray, axes) -> np.ndarray:
    return np.maximum(np.log1p(np.maximum(np.nan_to_num(x.astype(np.float64)), 0)).std(axis=axes), 1e-6)


REL_KEYS = {"book_end": -1, "flux": -1, "book_rel_end": -1, "flux_rel": -1, "touch": -2}   # key -> bin / step axis
REL_FLOOR, REL_CAP = 1e-3, 1e3
LIN_REL_CAP = 20.0                    # linear relative best-level size: capped at 20x its trailing level
TS_IDX = dfx.TS


def relative_denominators(depth: dict, minutes: int) -> dict:
    """Contract v3.2 ``depth_relative_minutes`` = W: per session, minute and channel, the causal trailing mean (over
    the valid minutes in [m - W + 1, m]) of the channel's mean level across its bins (touch: across its 5-second
    steps). Minute m's denominator reads no minute after m, and nothing from another session, so it fits nothing
    and needs no training data; hidden minutes are zeroed after scaling as before."""
    valid = depth["valid"].astype(np.float64)                                 # [S, M]
    cnt = np.concatenate([np.zeros((len(valid), 1)), np.cumsum(valid, 1)], 1)
    m = np.arange(valid.shape[1])
    lo = np.maximum(m - minutes + 1, 0)
    n = np.maximum(cnt[:, m + 1] - cnt[:, lo], 1.0)
    out = {}
    for key, axis in REL_KEYS.items():
        x = np.maximum(np.nan_to_num(depth[key].astype(np.float64)), 0)
        level = x.mean(axis) * valid[..., None]                               # [S, M, C]
        cs = np.concatenate([np.zeros((len(valid), 1, level.shape[-1])), np.cumsum(level, 1)], 1)
        out[key] = ((cs[:, m + 1] - cs[:, lo]) / n[..., None]).astype(np.float32)
    return out


def depth_log(key: str, x: np.ndarray, den: np.ndarray | None) -> np.ndarray:
    """log1p of a depth size block, absolute (v3 / v3.1) or over its causal trailing level (v3.2 relative): ``den``
    has the block's leading shape plus its channel axis (broadcast over the bins / steps)."""
    x = np.maximum(np.nan_to_num(x.astype(np.float64)), 0)
    if den is not None:
        d = np.maximum(den.astype(np.float64), REL_FLOOR)
        d = d[..., None] if REL_KEYS[key] == -1 else d[..., None, :]
        x = np.minimum(x / d, REL_CAP)
    return np.log1p(x)


def fit_depth_scale(depth: dict, train_idx: np.ndarray, *, max_minutes: int = 100_000, seed: int = 0,
                    rel_den: dict | None = None) -> dict:
    """Per-channel std of log1p(size) over valid minutes of the fold's training sessions only
    (like v2 ``ladder_scale``); the observed mask is raw (scale 1). v3.2 relative depth: the std of the relative
    values (``rel_den``)."""
    s_idx, m_idx = np.nonzero(depth["valid"][train_idx])
    if len(s_idx) == 0:
        raise RuntimeError("no valid depth minute in the training sessions")
    if len(s_idx) > max_minutes:
        pick = np.sort(np.random.default_rng(seed).choice(len(s_idx), max_minutes, replace=False))
        s_idx, m_idx = s_idx[pick], m_idx[pick]
    s_idx = train_idx[s_idx]
    if rel_den is not None:
        sd = lambda key, axes: np.maximum(depth_log(key, depth[key][s_idx, m_idx], rel_den[key][s_idx, m_idx])
                                          .std(axis=axes), 1e-6)
        return {"bin": np.concatenate([sd("book_end", (0, 2)), [1.0, 1.0], sd("flux", (0, 2))]).tolist(),
                "rel": np.concatenate([sd("book_rel_end", (0, 2)), sd("flux_rel", (0, 2))]).tolist(),
                "touch": sd("touch", (0, 1)).tolist(), "relative_minutes": True}
    book = _std_log(depth["book_end"][s_idx, m_idx], (0, 2))
    flux = _std_log(depth["flux"][s_idx, m_idx], (0, 2))
    rel_book = _std_log(depth["book_rel_end"][s_idx, m_idx], (0, 2))
    rel_flux = _std_log(depth["flux_rel"][s_idx, m_idx], (0, 2))
    touch = _std_log(depth["touch"][s_idx, m_idx], (0, 1))
    return {"bin": np.concatenate([book, [1.0, 1.0], flux]).tolist(),
            "rel": np.concatenate([rel_book, rel_flux]).tolist(), "touch": touch.tolist()}


class Builder3:
    """Per-arm numpy inputs of contract v3 for a set of rows and a span per row."""

    def __init__(self, corpus: ds.Corpus, depth: dict, tables: FoldTables3):
        self.c, self.d, self.tab = corpus, depth, tables
        norm = tables.norm
        self.n_slot = np.asarray(norm.n_slot, dtype=np.float64)
        self.price_mean = np.asarray(norm.price_scale["mean"])
        self.price_std = np.asarray(norm.price_scale["std"])
        self.ladder_scale = np.asarray(norm.ladder_scale)[None, None, :, None]
        w = int((tables.options or {}).get("depth_relative_minutes", 0))
        self.rel_den = relative_denominators(depth, w) if w > 0 else None     # v3.2 relative depth (causal)
        opts = tables.options or {}
        self.depth_levels = int(opts.get("depth_levels", 0))                  # v3.2: 0 = every bin and distance
        wl = int(opts.get("depth_linear_relative_minutes", 0))
        self.lin_den = relative_denominators(depth, wl)["touch"] if wl > 0 else None   # v3.2 linear best-level sizes
        if opts.get("hidden_touch_queue", False) is not False:    # lever Q: measured, adjudicated out (fail closed)
            raise ValueError("hidden_touch_queue must be false: every hidden-minute depth input stays zero")
        if tables.depth_scale is not None:
            sc = tables.depth_scale
            self.bin_scale = np.asarray(sc["bin"])[None, None, :, None]
            self.rel_scale = np.asarray(sc["rel"])[None, None, :, None]
            self.touch_scale = np.asarray(sc["touch"])[None, None, :, None]

    @property
    def model_options(self) -> dict | None:
        """Contract v3.1 model options (alpha_init, token_linear_delta); None under contract v3."""
        return self.tab.options

    @property
    def linear_delta(self) -> bool:
        return bool((self.tab.options or {}).get("token_linear_delta", False))

    def token_dim(self) -> int:
        return TOKEN_DIM + (1 if self.linear_delta else 0)

    def minute_delta(self, src, minutes) -> np.ndarray:
        """Per-minute signed aggression (bv - sv) / N_slot(minute), raw (linear in the delta, unscaled)."""
        sc = self.c.scal[src, minutes]
        slot = np.maximum(self.n_slot[minutes], 1.0)        # a zero-median slot never divides by zero (review)
        return (np.nan_to_num(sc[..., SC["bv"]]) - np.nan_to_num(sc[..., SC["sv"]])) / slot

    # -------------------------------------------------------------- shared pieces
    def zw(self, s, anchor_t):
        return self.tab.zw[s, anchor_t - ANCHOR0]

    def _rows(self, block, index, spans):
        rows = self.tab.rows[block]
        s, t = rows["s"][index], rows["t"][index]
        spans = np.ones(len(s), np.int64) if spans is None else np.broadcast_to(np.asarray(spans, np.int64), s.shape)
        sigma = rows["sigma_sp"][index, span_index(spans)]
        return rows, s, t, spans, sigma

    def price(self, s, t, spans, sigma):
        raw = price_inputs3(self.c, self.d, s, t, spans, sigma)
        return ((raw - self.price_mean) / self.price_std).astype(np.float32)

    def tokens(self, src, t, spans):
        """Minute tokens ``[B, 64, TOKEN_DIM]``, ladders ``[B, 65, 3, BINS]`` and token types ``[B, 65]``
        (per row: the span varies by row) from session ``src`` (own or donor)."""
        c, norm = self.c, self.tab.norm
        b = len(t)
        minutes = (t - WINDOW)[:, None] + np.arange(WINDOW)[None, :]
        flat_s = np.broadcast_to(src[:, None], minutes.shape).reshape(-1)
        flat_m = minutes.reshape(-1)
        scal = c.scal[flat_s, flat_m]
        sizes = bucket_sizes(c.sizes[flat_s, flat_m], norm.size_bucket_of_fine)
        raw = np.concatenate([scal[:, [SC["bv"], SC["sv"], SC["trades"]]], sizes, c.touch[flat_s, flat_m],
                              self.n_slot[flat_m][:, None]], 1)
        chan = transform_channels(raw, norm).reshape(b, WINDOW, -1)
        hidden = hidden_mask(spans)
        auction = (np.nan_to_num(scal[:, SC["auction"]]) > 0).astype(np.float32).reshape(b, WINDOW, 1)
        parts = [chan]
        if self.linear_delta:        # v3.1: one linear-scale delta channel, before the hidden/auction flags
            parts.append((self.minute_delta(src[:, None], minutes) / self.tab.delta_scale)[..., None])
        tok = np.concatenate(parts + [hidden[..., None].astype(np.float32), auction], 2).astype(np.float32)
        ladders = c.ladder[flat_s, flat_m].astype(np.float64).reshape(b, WINDOW, 3, LADDER_BINS)
        ladders[hidden] = 0.0             # hidden minutes: no per-minute ladder (order-free aggregate only)
        agg = self.d["agg_ladder_sp"][src, t - DECISIONS[0], span_index(spans)].astype(np.float64)
        if not AGG_LADDER_INPUT:     # pre-registered gate (GATE_RESULT): at span 1 it is the hidden minute's ladder
            agg = np.zeros_like(agg)
        lad = (np.log1p(np.concatenate([ladders, agg[:, None]], 1)) / self.ladder_scale).astype(np.float32)
        types = np.full((b, WINDOW + 1), TYPE_CONTEXT, np.int64)
        types[:, :WINDOW][hidden] = TYPE_HIDDEN
        types[:, WINDOW] = TYPE_AGG
        return tok, lad, types

    def depth_inputs(self, src, t, spans):
        """Depth blocks per token minute of session ``src``: bins ``[B, 64, 8, 67]``, distance from the
        touch ``[B, 64, 6, 16]`` and the 5-second touch series ``[B, 64, 10, 12]`` (channel-major); every
        block is zero in hidden minutes (``HIDDEN_DEPTH_KEPT`` is empty: the pre-registered gate)."""
        d = self.d
        minutes = (t - WINDOW)[:, None] + np.arange(WINDOW)[None, :]
        # v3.2 diagnostic only (the shifted swap): the same session's depth from ``depth_shift`` minutes earlier
        minutes = np.maximum(minutes - int(getattr(self, "depth_shift", 0)), 0)
        take = lambda key: d[key][src[:, None], minutes].astype(np.float64)
        den = (lambda key: None) if self.rel_den is None else (lambda key: self.rel_den[key][src[:, None], minutes])
        log = lambda key: depth_log(key, take(key), den(key))
        dbin = np.concatenate([log("book_end"), np.nan_to_num(take("obs_end")), log("flux")], 2)
        dbin = dbin / self.bin_scale
        drel = np.concatenate([log("book_rel_end"), log("flux_rel")], 2) / self.rel_scale
        dtouch = log("touch").transpose(0, 1, 3, 2) / self.touch_scale
        if self.lin_den is not None:     # v3.2: best-level bid and ask sizes over their causal trailing level, linear
            sizes = np.maximum(np.nan_to_num(take("touch")[..., [TS_IDX["bid_size"], TS_IDX["ask_size"]]]), 0)
            den = np.maximum(self.lin_den[src[:, None], minutes][..., [TS_IDX["bid_size"], TS_IDX["ask_size"]]], REL_FLOOR)
            lin = np.minimum(sizes / den[:, :, None, :], LIN_REL_CAP).transpose(0, 1, 3, 2)
            dtouch = np.concatenate([dtouch, lin], 2)
        if self.depth_levels:            # v3.2: the first K levels per side from the touch, and the touch series only
            dbin = np.zeros_like(dbin)
            drel[:, :, :, self.depth_levels:] = 0.0
        hidden = hidden_mask(spans)[:, :, None, None]
        dbin, drel, dtouch = (np.where(hidden, 0.0, x) for x in (dbin, drel, dtouch))
        return dbin.astype(np.float32), drel.astype(np.float32), dtouch.astype(np.float32)

    # -------------------------------------------------------------- reverse targets
    def rev_raw(self, s, t, spans) -> np.ndarray:
        """The span's flow and depth totals (raw, before the fold's standardization)."""
        h = span_flow_scalars(self.c, s, t, spans)
        trades = np.where(h["on"], np.nan_to_num(self.c.scal[s[:, None], h["minutes"], SC["trades"]]), 0.0).sum(1)
        flux = np.where(h["on"][:, :, None], self.d["flux_rel"][s[:, None], h["minutes"]].sum(-1), 0.0).sum(1)
        start = self.d["book_rel_end"][s, t - spans - 1].sum(-1)
        end = self.d["book_rel_end"][s, t - 1].sum(-1)
        return np.concatenate([np.log1p(np.stack([h["bv"].sum(1), h["sv"].sum(1), trades], 1)),
                               np.log1p(np.maximum(flux, 0)), (end - start),
                               self.span_ofi(s, t, spans)[:, None]], 1).astype(np.float64)

    # -------------------------------------------------------------- OFI and AD (baselines and targets only)
    def span_ofi(self, s, t, spans) -> np.ndarray:
        """The paper's OFI summed over the span's minutes (in-span touch price and queue events)."""
        h = span_flow_scalars(self.c, s, t, spans)
        return np.where(h["on"], self.d["ofi"][s[:, None], h["minutes"]], 0.0).sum(1)

    def span_ad(self, s, t, spans) -> np.ndarray:
        """Mean of the span minutes' AD (time-weighted (qb + qa) / 2)."""
        h = span_flow_scalars(self.c, s, t, spans)
        return np.where(h["on"], self.d["ad"][s[:, None], h["minutes"]], 0.0).sum(1) / spans

    def parity_terms(self, s, t, spans) -> dict:
        """Parity OFI terms from the forward view's own inputs only (pinned by a test): the trade-signed
        flow (span delta of the aggressor volumes, the tokens' bv - sv), the L1 queue change at the touch from
        the tokens' end-of-minute touch sizes (bid_end and ask_end, minute t-1 vs the span start t-s-1;
        sizes only, no price), and the span-start depth AD_P = mean of the last context minute's
        time-weighted bid and ask touch sizes (the tokens' twm channels)."""
        touch = self.c.touch                       # v2 token channels: bid_twm, ask_twm, bid_end, ask_end
        start, end = t - spans - 1, t - 1
        qofi = (touch[s, end, 2] - touch[s, start, 2]) - (touch[s, end, 3] - touch[s, start, 3])
        ad_p = np.maximum((touch[s, start, 0] + touch[s, start, 1]) / 2.0, 1.0)
        return {"delta": span_flow_scalars(self.c, s, t, spans)["A"], "qofi": qofi.astype(np.float64), "ad": ad_p}

    def rev_targets(self, s, t, spans) -> np.ndarray:
        st = self.tab.rev_stats
        k = span_index(spans)
        mean, std = np.asarray(st["mean"])[k], np.asarray(st["std"])[k]
        return ((self.rev_raw(s, t, spans) - mean) / std).astype(np.float32)

    def rev_unscale(self, y: np.ndarray, span: int) -> np.ndarray:
        st = self.tab.rev_stats
        k = SPANS.index(span)
        return y * np.asarray(st["std"])[k] + np.asarray(st["mean"])[k]

    # -------------------------------------------------------------- linear baselines
    def lin_raw(self, s, t, spans, sigma) -> np.ndarray:
        """v2 LIN inputs generalised to span s: per-minute log1p bv/sv of the span zero-padded to 5, span
        sums, log1p volume and N_slot, raw delta, sign*sqrt|delta|, delta/N_slot, raw bv/sv sums, sigma ticks."""
        h = span_flow_scalars(self.c, s, t, spans)
        slot = np.where(h["on"], self.n_slot[h["minutes"]], 0.0).sum(1)
        bv, sv = h["bv"].sum(1), h["sv"].sum(1)
        delta = h["A"]
        return np.concatenate([
            np.log1p(h["bv"]), np.log1p(h["sv"]),
            np.stack([np.log1p(bv), np.log1p(sv), np.log1p(h["V"]), np.log1p(slot), delta,
                      np.sign(delta) * np.sqrt(np.abs(delta)), delta / slot, bv, sv, sigma / TICK], 1)], 1)

    def lind_extra(self, s, t, spans) -> np.ndarray:
        """LIND additions, context only (FLOWD's depth information; no hidden-minute depth): the last context
        minute's flux_rel totals per channel (4), its same-level touch add/rem (4) and its book_rel_end inside
        the view (2 x 10; distances >= 10 are unobserved and near-constant, which a standardized linear input
        turns into 200-sigma outliers), all log1p."""
        last = t - spans - 1
        flux = self.d["flux_rel"][s, last].sum(-1)
        cols = [dfx.TS[n] for n in CONTEXT_TOUCH_SUMS]
        touch = self.d["touch"][s, last][:, :, cols].sum(1)
        book = self.d["book_rel_end"][s, last][:, :, :VIEW_REL].reshape(len(s), -1)
        return np.log1p(np.maximum(np.concatenate([flux, touch, book], 1).astype(np.float64), 0))

    def linear_raw(self, name: str, s, t, spans, sigma) -> np.ndarray:
        """Raw inputs of a linear baseline (before the fold's standardization): LIN's plus its extras."""
        raw = self.lin_raw(s, t, spans, sigma)
        if name == "LIN":
            return raw
        if name == "LIND":
            return np.concatenate([raw, self.lind_extra(s, t, spans)], 1)
        if name in ("LIN_OFI", "LIN_OFI_DEPTH"):
            o = self.span_ofi(s, t, spans)
            cols = [o]
            if name == "LIN_OFI_DEPTH":
                ad = np.maximum(self.span_ad(s, t, spans), 1.0)
                cols += [o / ad, o * np.abs(o) / ad]
            return np.concatenate([raw, np.stack(cols, 1)], 1)
        if name in ("LIN_OFI_P", "LIN_OFI_DEPTH_P"):
            p = self.parity_terms(s, t, spans)
            cols = [p["qofi"]]
            if name == "LIN_OFI_DEPTH_P":
                cols += [p["delta"] / p["ad"], p["delta"] * np.abs(p["delta"]) / p["ad"], p["qofi"] / p["ad"]]
            return np.concatenate([raw, np.stack(cols, 1)], 1)
        raise ValueError(name)

    def lin_inputs(self, s, t, spans, sigma, *, name: str = "LIN", depth: bool | None = None) -> np.ndarray:
        name = ("LIND" if depth else "LIN") if depth is not None else name
        raw = self.linear_raw(name, s, t, spans, sigma)
        st = self.tab.lin_stats[name][str(int(spans[0]))]
        flow = (raw - np.asarray(st["mean"])) / np.asarray(st["std"])
        return np.concatenate([self.zw(s, t - spans), self.price(s, t, spans, sigma), flow], 1).astype(np.float32)

    def rev_lin_features(self, s, t, spans, sigma) -> np.ndarray:
        """REV_LIN: price inputs, span price path, log sigma, the last context minute's v2 channels
        (bv, sv, trades) and its flux_rel totals (log1p), and Zw(t) (parity with the reverse head, which reads
        Zw(t): the embedding of OHLCV bars including the span's volume bar)."""
        last = t - spans - 1
        flow = np.nan_to_num(self.c.scal[s, last][:, [SC["bv"], SC["sv"], SC["trades"]]])
        flux = self.d["flux_rel"][s, last].sum(-1)
        return np.concatenate([self.price(s, t, spans, sigma), span_path(self.c, s, t, spans, sigma),
                               np.log(sigma / TICK)[:, None], np.log1p(np.maximum(flow, 0)),
                               np.log1p(np.maximum(flux, 0)), self.zw(s, t)], 1)

    def rev_price_features(self, s, t, spans) -> np.ndarray:
        """REV_PRICE: the price-only embedding readout [Zw(t), Zw(t-s)]."""
        return np.concatenate([self.zw(s, t), self.zw(s, t - spans)], 1)

    def adjacent_depth_features(self, s, t) -> np.ndarray:
        """Leak diagnostic (span 1): the depth FLOWD sees nearest the span, i.e. the last context minute
        (t-2) flux_rel and touch series, log1p (no hidden-minute depth is an input)."""
        m = t - 2
        return np.log1p(np.maximum(np.concatenate([self.d["flux_rel"][s, m].reshape(len(s), -1),
                                                   self.d["touch"][s, m].reshape(len(s), -1)], 1), 0))

    # -------------------------------------------------------------- batches
    def batch(self, block: str, index: np.ndarray, arm: str, spans=None, reverse: bool = True) -> dict:
        """One batch; ``spans`` per row (default 1, the headline span). Flow-encoder arms carry the
        forward view and, if ``reverse``, the reverse view and its head inputs and targets."""
        rows, s, t, spans, sigma = self._rows(block, index, spans)
        z0 = self.zw(s, t - spans)
        out = {"z0": z0, "dz": self.zw(s, t) - z0, "price": self.price(s, t, spans, sigma),
               "r0": rows["r0_sp"][index, span_index(spans)].astype(np.float32), "span": spans.astype(np.int64)}
        if arm in F_ARMS3:
            donor = rows["donor"][index]
            src_flow = donor if arm == "SHUF" else s
            out["tok"], out["lad"], out["types"] = self.tokens(src_flow, t, spans)
            if arm in DEPTH_ARMS:
                src_depth = donor if arm in ("DEPTH_SHUF", "SHUF") else s
                out["dbin"], out["drel"], out["dtouch"] = self.depth_inputs(src_depth, t, spans)
            if reverse:
                out.update({f"{k}_r": v for k, v in reverse_view(out, spans).items()})
                out["zt"] = self.zw(s, t)
                out["path"] = span_path(self.c, s, t, spans, sigma).astype(np.float32)
                out["rev_y"] = self.rev_targets(s, t, spans)
        elif arm in LINEAR_BASELINES:
            if len(np.unique(spans)) != 1:
                raise ValueError("LIN batches take one span (one linear model per span)")
            out["lin"] = self.lin_inputs(s, t, spans, sigma, name=arm)
        elif arm not in HEAD_ARMS3:
            raise ValueError(f"unknown v3 arm {arm}")
        return out

    def chunks(self, block, index, arm, spans=None, size: int = 8192, key: str = "lin"):
        return np.concatenate([self.batch(block, index[lo:lo + size], arm, spans)[key]
                               for lo in range(0, len(index), size)])

    # -------------------------------------------------------------- per-fold fits (training rows only)
    def fit_rev_stats(self, max_rows: int = 200_000, seed: int = 0) -> dict:
        tr = self.tab.rows["train"]
        idx = _subset(len(tr["s"]), max_rows, seed)
        mean, std = [], []
        for span in SPANS:
            raw = self.rev_raw(tr["s"][idx], tr["t"][idx], np.full(len(idx), span))
            mean.append(raw.mean(0))
            std.append(np.maximum(raw.std(0), 1e-6))
        return {"mean": np.asarray(mean).tolist(), "std": np.asarray(std).tolist(), "targets": list(REV_TARGETS)}

    def fit_lin_stats(self, max_rows: int = 400_000, seed: int = 0) -> dict:
        tr = self.tab.rows["train"]
        idx = _subset(len(tr["s"]), max_rows, seed)
        names = [n for n in LINEAR_BASELINES if "OFI" not in n or "ofi" in self.d]
        out = {name: {} for name in names}
        for span in SPANS:
            spans = np.full(len(idx), span)
            sigma = tr["sigma_sp"][idx, SPANS.index(span)]
            for name in names:
                x = self.linear_raw(name, tr["s"][idx], tr["t"][idx], spans, sigma)
                out[name][str(span)] = {"mean": x.mean(0).tolist(), "std": np.maximum(x.std(0), 1e-6).tolist()}
        return out


def _subset(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


def rows_price_raw_all_spans(corpus, depth, rows: dict, max_rows: int = 50_000, seed: int = 0) -> np.ndarray:
    """Training rows' raw price inputs at every span (subsampled): one column scale for every span
    the model sees (the training mix), fitted on training rows only."""
    idx = _subset(len(rows["s"]), max_rows, seed)
    return np.concatenate([price_inputs3(corpus, depth, rows["s"][idx], rows["t"][idx], np.full(len(idx), sp),
                                         rows["sigma_sp"][idx, k]) for k, sp in enumerate(SPANS)])


def fit_fold3(corpus, depth, rows: dict, donors: dict, train_idx: np.ndarray, fold: str, zw: np.ndarray,
              options: dict | None = None) -> Builder3:
    """Every fitted quantity of a v3 fold, from training sessions and rows only: the v2 normalizer
    (cutpoints from span-1 A and V, price scale over all spans), depth scales, reverse-target and LIN
    standardization per span; v3.1 with ``token_linear_delta``: the delta channel's scale (training rows'
    token minutes only)."""
    tr = rows["train"]
    norm = fit_normalizer(corpus, str(fold), train_idx,
                          {"A": tr["A"], "volume": tr["V"], "price": rows_price_raw_all_spans(corpus, depth, tr)})
    tables = FoldTables3(norm=norm, zw=zw, rows=rows, donors=donors,
                         depth_scale=fit_depth_scale(depth, train_idx, rel_den=_rel_den(depth, options)),
                         options=None if options is None else dict(options))
    builder = Builder3(corpus, depth, tables)
    if builder.linear_delta:
        tables.delta_scale = fit_delta_scale(builder, tr)
    tables.rev_stats = builder.fit_rev_stats()
    tables.lin_stats = builder.fit_lin_stats()
    return builder


def _rel_den(depth: dict, options: dict | None) -> dict | None:
    w = int((options or {}).get("depth_relative_minutes", 0))
    return relative_denominators(depth, w) if w > 0 else None


def fit_delta_scale(builder: Builder3, train_rows: dict, max_rows: int = 20_000, seed: int = 0) -> float:
    """Std of the per-minute (bv - sv) / N_slot over the 64 token minutes of (a sample of) training rows."""
    idx = _subset(len(train_rows["s"]), max_rows, seed)
    s, t = train_rows["s"][idx], train_rows["t"][idx]
    minutes = (t - WINDOW)[:, None] + np.arange(WINDOW)[None, :]
    x = builder.minute_delta(s[:, None], minutes)
    return float(max(np.std(x), 1e-6))


def readout_features3(builder: Builder3, block: str, index: np.ndarray, z: np.ndarray) -> np.ndarray:
    """S6 / native readout features: frozen [Zw(t-1), price inputs at span 1, z_f]."""
    rows = builder.tab.rows[block]
    s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma_sp"][index, 0]
    return np.concatenate([builder.zw(s, t - 1), builder.price(s, t, np.ones(len(s), np.int64), sigma), z], 1)


def readout_target3(builder: Builder3, block: str, index: np.ndarray) -> np.ndarray:
    return builder.tab.rows[block]["r0_sp"][index, 0]


def describe_rows3(rows: dict) -> dict:
    return {"rows": int(len(rows["s"])), "sessions": int(len(np.unique(rows["s"]))),
            "zero_move_share_span1": zero_move_share(rows)}
