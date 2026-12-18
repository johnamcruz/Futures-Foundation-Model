"""Stage C v3: flow + depth history -> the later move (temporal predictive SSL; torch-free).

Contract ``chronos2_flow_cause_stage_c_v3``. A row is a decision boundary ``t`` (a minute close) of one RTH session,
10:30..15:30 ET. Inputs, all from minutes ``< t``:

- the history: the 60 one-minute flow + depth tokens ``t-60 .. t-1`` built by Stage A v3.2's fold builder (the same
  normalizer, depth scales and token layout the warm-started encoder was trained on), every minute of type context,
  no hidden minute and no depth or ladder from minute ``t`` on (leak rule); the aggregate slot stays zero, as it always
  was in Stage A (``dataset3.AGG_LADDER_INPUT`` is False);
- the price side every arm shares: the whitened Mask embedding ``Zw(t)`` (bars through ``t-1``), log sigma_t in ticks,
  the minute of the day, the trailing 60-minute realised range and path length (sigma units) and the 60 history
  minutes' vwap / high / low offsets from the vwap of minute ``t-1`` (sigma units): so no arm wins on "volume
  predicts volatility";
- the pressure side ``side(t) = sign`` of the 60-minute summed delta (bv - sv): the frame the targets are measured in.
  Every arm gets the sign; PRICE-history gets nothing else of the flow.

Targets (self-supervised, no labels, no direction call): with ``move_h = (close[t+h-1] - close[t-1]) / sigma_t`` at
``h`` = 1, 5, 15, 30 minutes inside the same session, ``d_h = side * move_h`` (the response along (+) or against (-)
the built-up pressure) and ``m_h = |move_h|`` (its size). The primary loss of the pass rule is the per-row sum of the
pinball losses of ``d_15`` and ``m_15``; every horizon is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from . import dataset as ds
from . import dataset3 as ds3
from .depth_features import TS
from .features import DECISIONS, SC
from .store import TICK

HIST = 60                           # history minutes t-60 .. t-1
Z_DIM = 128                         # the whitened Mask embedding the heads read (contract features.whiten_dim)
T_FIRST, T_LAST = 150, 450          # 10:30 .. 15:30 ET on the 08:00 grid (60 RTH history minutes; t+29 inside RTH)
HORIZONS = (1, 5, 15, 30)
TARGETS = tuple(f"d{h}" for h in HORIZONS) + tuple(f"m{h}" for h in HORIZONS)
N_T = len(TARGETS)
PRIMARY = (TARGETS.index("d15"), TARGETS.index("m15"))
DECISIONS_C = np.arange(T_FIRST, T_LAST + 1)
PRICE_C_DIM = 4 + 3 * HIST
LIN_BINS = 6                        # 10-minute history bins for LIN-history
LIN_C_DIM = 2 * LIN_BINS + 7
A_ARM = {"FLOWD-history": "FLOWD", "FLOW-history": "FLOW", "DEPTH_SHUF-history": "DEPTH_SHUF",
         "SHUF-history": "SHUF"}     # the Stage A arm each flow-encoder arm is warm-started from (same fold, seed)
F_ARMS_C3 = tuple(A_ARM)
DEPTH_ARMS_C3 = ("FLOWD-history", "DEPTH_SHUF-history", "SHUF-history")
LIN_ARM, PRICE_ARM, CANDIDATE = "LIN-history", "PRICE-history", "FLOWD-history"
ARMS_C3 = (LIN_ARM, PRICE_ARM) + F_ARMS_C3
SWAP_OF = {"FLOWD-history": "DEPTH_SHUF-history"}     # the depth swap: FLOWD-history's model fed the donor's depth
LATE = 15                           # pressure states: the last 15 history minutes vs the 45 before


def pressure_side(corpus: ds.Corpus, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``side`` = sign of the summed delta over the 60 history minutes and its size ``log1p |delta|``."""
    minutes = (t - HIST)[:, None] + np.arange(HIST)[None, :]
    sc = corpus.scal[s[:, None], minutes]
    delta = (np.nan_to_num(sc[..., SC["bv"]]) - np.nan_to_num(sc[..., SC["sv"]])).sum(1)
    return np.sign(delta), np.log1p(np.abs(delta))


def targets(corpus: ds.Corpus, s: np.ndarray, t: np.ndarray, sigma: np.ndarray, side: np.ndarray) -> dict:
    """``y`` ``[B, 8]`` (d_1..d_30, m_1..m_30) and the signed moves ``[B, 4]`` (sigma units), from closes only."""
    base = corpus.csv[s, t - 1, 3]
    move = np.stack([(corpus.csv[s, t + h - 1, 3] - base) / sigma for h in HORIZONS], 1)
    return {"y": np.concatenate([side[:, None] * move, np.abs(move)], 1).astype(np.float32), "move": move}


def build_rows_c3(corpus: ds.Corpus, depth: dict, split, *, emb_valid: np.ndarray, l2_gap_days,
                  eval_stride: int = 1, seed: int = 0) -> tuple[dict, dict]:
    """Rows per block and donor maps; a row is valid for every arm (paired).

    Valid: Stage A's 64-minute flow and depth validity at ``t`` (a superset of the 60 history minutes), the embedding
    at ``t``, sigma_t > 0, a nonzero 60-minute summed delta (the side), finite closes at ``t-1`` and ``t+h-1`` for every
    horizon (inside the session grid), not an L2-gap day; the same for the donor at the same decision."""
    j_all = DECISIONS_C - DECISIONS[0]
    s_all = np.arange(corpus.n)[:, None]
    tt = DECISIONS_C[None, :].repeat(corpus.n, 0)
    fv = ds.flow_valid(corpus)[:, j_all] & ds3.depth_window_valid(depth)[:, j_all]
    sigma = ds.sigma_points(corpus.csv, tt)
    closes = np.stack([corpus.csv[s_all, tt - 1, 3]] + [corpus.csv[s_all, tt + h - 1, 3] for h in HORIZONS], -1)
    emb_ok = emb_valid[s_all, tt - ds.ANCHOR0]
    flat_s, flat_t = np.repeat(np.arange(corpus.n), len(DECISIONS_C)), np.tile(DECISIONS_C, corpus.n)
    side = pressure_side(corpus, flat_s, flat_t)[0].reshape(corpus.n, -1)
    gap = np.isin(corpus.days, sorted(l2_gap_days))
    own = fv & emb_ok & np.isfinite(sigma) & (sigma > 0) & np.isfinite(closes).all(-1) & (side != 0) & ~gap[:, None]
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
        cols = np.arange(0, len(DECISIONS_C), stride)
        ok = own[sessions][:, cols] & own[donor][:, cols]
        si, ci = np.nonzero(ok)
        s, t = sessions[si], DECISIONS_C[cols[ci]]
        sg = sigma[s, cols[ci]]
        sd, size = pressure_side(corpus, s, t)
        tg = targets(corpus, s, t, sg, sd)
        rows[block] = {"s": s, "t": t, "day": corpus.days[s], "donor": donor[si], "sigma": sg,
                       "side": sd.astype(np.float32), "side_size": size, "y": tg["y"], "move": tg["move"]}
        ds.assert_rows_inside(rows[block], getattr(split, block))
    return rows, donors


# ------------------------------------------------------------------ price side and LIN-history (raw, then fold-scaled)
def price_raw_c(corpus: ds.Corpus, s, t, sigma) -> np.ndarray:
    """``[B, 184]``: log sigma ticks, minute of the day, the 60-minute realised range and path length (sigma units)
    and the 60 history minutes' vwap / high / low offsets from the vwap of minute ``t-1`` (sigma units)."""
    minutes = (t - HIST)[:, None] + np.arange(HIST)[None, :]
    sc = corpus.scal[s[:, None], minutes]
    anchor = corpus.scal[s, t - 1, SC["vwap"]]
    sig = sigma[:, None, None]
    ctx = np.stack([sc[..., SC[k]] - anchor[:, None] for k in ("vwap", "high", "low")], 2) / sig
    closes = corpus.csv[s[:, None], minutes, 3]
    rng = (np.nanmax(sc[..., SC["high"]], 1) - np.nanmin(sc[..., SC["low"]], 1)) / sigma
    path = np.nansum(np.abs(np.diff(closes, axis=1)), 1) / sigma
    head = np.stack([np.log(sigma / TICK), (t - ds.ANCHOR0) / 390.0, rng, path], 1)
    return np.concatenate([head, ctx.reshape(len(s), -1)], 1)


def lin_raw_c(builder_a: ds3.Builder3, s, t, sigma, side) -> np.ndarray:
    """LIN-history flow inputs: per 10-minute bin log1p bv and sv (6 x 2), the 60-minute delta, sign*sqrt|delta|,
    delta / N_slot, log1p volume and N_slot, sigma ticks and the side."""
    c = builder_a.c
    minutes = (t - HIST)[:, None] + np.arange(HIST)[None, :]
    sc = c.scal[s[:, None], minutes]
    bv, sv = np.nan_to_num(sc[..., SC["bv"]]), np.nan_to_num(sc[..., SC["sv"]])
    binned = lambda x: x.reshape(len(s), LIN_BINS, -1).sum(-1)
    delta = (bv - sv).sum(1)
    slot = np.maximum(builder_a.n_slot[minutes].sum(1), 1.0)
    return np.concatenate([np.log1p(binned(bv)), np.log1p(binned(sv)),
                           np.stack([delta, np.sign(delta) * np.sqrt(np.abs(delta)), delta / slot,
                                     np.log1p(bv.sum(1) + sv.sum(1)), np.log1p(slot), sigma / TICK, side], 1)], 1)


def pressure_features(builder_a: ds3.Builder3, s, t, side) -> dict:
    """Report-only pressure descriptors from minutes ``< t``: the aggression trend (side-signed delta of the last
    ``LATE`` minutes minus the per-``LATE`` mean of the 45 before), and the defending side's passive refills (adds)
    and consumption (removals minus adds) at the touch (ask when buyers press, bid when sellers press)."""
    c, d = builder_a.c, builder_a.d
    minutes = (t - HIST)[:, None] + np.arange(HIST)[None, :]
    sc = c.scal[s[:, None], minutes]
    delta = (np.nan_to_num(sc[..., SC["bv"]]) - np.nan_to_num(sc[..., SC["sv"]])) * side[:, None]
    late, early = delta[:, -LATE:].sum(1), delta[:, :-LATE].sum(1) * LATE / (HIST - LATE)
    touch = np.nan_to_num(d["touch"][s[:, None], minutes].sum(2))       # [B, 60, channels] summed over the 5-s steps
    buy = side > 0
    add = np.where(buy[:, None], touch[..., TS["ask_add"]], touch[..., TS["bid_add"]])
    rem = np.where(buy[:, None], touch[..., TS["ask_rem"]], touch[..., TS["bid_rem"]])
    add_late, add_early = add[:, -LATE:].sum(1), add[:, :-LATE].sum(1) * LATE / (HIST - LATE)
    return {"aggression_trend": (late - early).astype(np.float64),
            "refill_trend": (np.log1p(np.maximum(add_late, 0)) - np.log1p(np.maximum(add_early, 0))),
            "consumption_late": (rem[:, -LATE:].sum(1) - add_late).astype(np.float64)}


def fit_pressure_thresholds(feat: dict) -> dict:
    """Training-row terciles of the aggression and refill trends (report-only states)."""
    q = lambda x, p: float(np.quantile(x, p))
    return {"aggression_lo": q(feat["aggression_trend"], 1 / 3), "aggression_hi": q(feat["aggression_trend"], 2 / 3),
            "refill_hi": q(feat["refill_trend"], 2 / 3)}


def pressure_state(feat: dict, thr: dict) -> np.ndarray:
    """``buildup`` (rising aggression with the defending book consumed), ``exhaustion`` (falling aggression with
    rising passive refills) or ``neutral``."""
    build = (feat["aggression_trend"] > thr["aggression_hi"]) & (feat["consumption_late"] > 0)
    exhaust = (feat["aggression_trend"] < thr["aggression_lo"]) & (feat["refill_trend"] > thr["refill_hi"])
    return np.where(build, "buildup", np.where(exhaust, "exhaustion", "neutral"))


def _stats(x: np.ndarray) -> dict:
    return {"mean": x.mean(0).tolist(), "std": np.maximum(x.std(0), 1e-6).tolist()}


def _subset(n: int, cap: int, seed: int = 0) -> np.ndarray:
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


@dataclass
class TablesC3:
    rows: dict
    donors: dict
    zw: np.ndarray
    norm: object
    options: dict | None
    price_stats: dict
    lin_stats: dict
    pressure_thresholds: dict
    parent_fitted_sha256: str
    lin_stats_by_target: dict = field(default_factory=dict)

    def fitted_sha256(self) -> str:
        payload = json.dumps({"parent": self.parent_fitted_sha256, "price": self.price_stats, "lin": self.lin_stats,
                              "pressure": self.pressure_thresholds}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


class BuilderC3:
    """Per-arm numpy inputs of Stage C v3 rows, on top of the Stage A v3.2 fold builder ``base`` (tokens, depth,
    normalizer and whitening are the parent's, so the warm-started encoder sees its own scaling)."""

    def __init__(self, base: ds3.Builder3, tables: TablesC3):
        self.base, self.tab = base, tables
        self.c, self.d = base.c, base.d
        self.depth_shift = 0          # diagnostic hook (kept at 0: no shifted swap in stage C)

    @property
    def model_options(self) -> dict | None:
        return self.base.model_options

    def zw(self, s, t):
        return self.base.zw(s, t)

    def price(self, s, t, sigma) -> np.ndarray:
        st = self.tab.price_stats
        return ((price_raw_c(self.c, s, t, sigma) - np.asarray(st["mean"])) / np.asarray(st["std"])).astype(np.float32)

    def history(self, src, t) -> tuple:
        """The 60 history minutes as Stage A tokens with no hidden minute: ``tok [B, 60, D]``, ``lad [B, 61, 3, BINS]``
        and ``types [B, 61]`` (the aggregate slot last, zero as in Stage A)."""
        zero = np.zeros(len(t), np.int64)
        tok, lad, types = self.base.tokens(src, t, zero)
        cut = ds3.WINDOW - HIST
        return tok[:, cut:], lad[:, cut:], types[:, cut:]

    def depth(self, src, t) -> tuple:
        dbin, drel, dtouch = self.base.depth_inputs(src, t, np.zeros(len(t), np.int64))
        cut = ds3.WINDOW - HIST
        return dbin[:, cut:], drel[:, cut:], dtouch[:, cut:]

    def lin(self, s, t, sigma, side) -> np.ndarray:
        st = self.tab.lin_stats
        flow = (lin_raw_c(self.base, s, t, sigma, side) - np.asarray(st["mean"])) / np.asarray(st["std"])
        return np.concatenate([self.zw(s, t), self.price(s, t, sigma), flow], 1).astype(np.float32)

    def batch(self, block: str, index: np.ndarray, arm: str, depth_from: str | None = None) -> dict:
        """One batch. ``depth_from`` ``"donor"`` feeds a depth arm the donor's depth (the swap test)."""
        rows = self.tab.rows[block]
        s, t, sigma, side = rows["s"][index], rows["t"][index], rows["sigma"][index], rows["side"][index]
        out = {"z0": self.zw(s, t), "price": self.price(s, t, sigma), "side": side[:, None].astype(np.float32),
               "y": rows["y"][index]}
        if arm in F_ARMS_C3:
            donor = rows["donor"][index]
            src_flow = donor if arm == "SHUF-history" else s
            out["tok"], out["lad"], out["types"] = self.history(src_flow, t)
            if arm in DEPTH_ARMS_C3:
                own_depth = arm == "FLOWD-history" and depth_from != "donor"
                src_depth = s if own_depth else donor
                out["dbin"], out["drel"], out["dtouch"] = self.depth(src_depth, t)
        elif arm == LIN_ARM:
            out["lin"] = self.lin(s, t, sigma, side)
        elif arm != PRICE_ARM:
            raise ValueError(f"unknown stage C v3 arm {arm}")
        return out

    def pressure(self, block: str, index: np.ndarray | None = None) -> dict:
        rows = self.tab.rows[block]
        index = np.arange(len(rows["s"])) if index is None else index
        return pressure_features(self.base, rows["s"][index], rows["t"][index], rows["side"][index])


def fit_fold_c3(base: ds3.Builder3, rows: dict, donors: dict, max_rows: int = 200_000) -> BuilderC3:
    """Stage C's own fitted quantities, from training rows only: the price-side and LIN-history scales and the
    report-only pressure-state terciles; everything else is the parent fold's."""
    tr = rows["train"]
    idx = _subset(len(tr["s"]), max_rows)
    s, t, sg, sd = tr["s"][idx], tr["t"][idx], tr["sigma"][idx], tr["side"][idx]
    tables = TablesC3(rows=rows, donors=donors, zw=base.tab.zw, norm=base.tab.norm, options=base.tab.options,
                      price_stats=_stats(price_raw_c(base.c, s, t, sg)), lin_stats=_stats(lin_raw_c(base, s, t, sg, sd)),
                      pressure_thresholds=fit_pressure_thresholds(pressure_features(base, s, t, sd)),
                      parent_fitted_sha256=base.tab.fitted_sha256())
    return BuilderC3(base, tables)


def readout_features_c3(builder: BuilderC3, block: str, index: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Native readout features: frozen [Zw(t), price side, side, z_f]."""
    rows = builder.tab.rows[block]
    s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma"][index]
    return np.concatenate([builder.zw(s, t), builder.price(s, t, sigma), rows["side"][index][:, None], z], 1)


def readout_target_c3(builder: BuilderC3, block: str, index: np.ndarray) -> np.ndarray:
    """The readout target: m_15 (the size of the 15-minute move)."""
    return builder.tab.rows[block]["y"][index, TARGETS.index("m15")]


def describe_rows_c3(rows: dict) -> dict:
    return {"n": int(len(rows["s"])), "sessions": int(len(np.unique(rows["s"]))),
            "long_share": float(np.mean(rows["side"] > 0)), "first_day": str(rows["day"].min()),
            "last_day": str(rows["day"].max())}


# ------------------------------------------------------------------ the pre-registered pre-check (decision only)
def stage_a_carries_forward(skills: dict, *, primary: int = 15) -> dict:
    """``stage_c_needed`` pre-check: does a ridge on Stage A's FROZEN embedding (plus the price side) predict the
    later ``|move|`` better than the price side alone? ``skills``: horizon -> {point, lower} (lower = the one-sided 5%
    bound, i.e. the lower end of the 90% interval). ``stage_a_carries_forward`` is True iff the lower bound is > 0 at h15 AND at least one other horizon.
    False -> run Stage C (it is needed). True -> Stage C is skipped by default, recorded with these numbers, and runs
    only if the owner chooses. Fails closed: a missing or non-finite horizon counts as not carried."""
    ok = {}
    for h in HORIZONS:
        lower = (skills.get(h) or skills.get(str(h)) or {}).get("lower")
        ok[h] = bool(isinstance(lower, (int, float)) and not isinstance(lower, bool) and np.isfinite(lower) and lower > 0)
    carries = ok[primary] and any(ok[h] for h in HORIZONS if h != primary)
    return {"stage_a_carries_forward": bool(carries), "horizons_positive": {str(h): v for h, v in ok.items()},
            "action": "skip Stage C by default (owner may choose to run it); recorded with these numbers" if carries
            else "run Stage C (Stage A's frozen embedding does not carry the later move beyond price)"}


def precheck_skills(fit: dict, test: dict, days: np.ndarray, *, draws: int = 2000) -> dict:
    """Per horizon: ridge (penalty by the fit rows' chronological CV) of m_h on the price side alone (``base``) and
    on the price side plus the frozen ``zf``; skill = 1 - MSE(with) / MSE(base) on the test rows, day-block
    bootstrap one-sided 5% lower bound. ``fit`` / ``test``: {"base": X, "zf": Z, "y": [n, 8]}."""
    from .stats import paired_skill, ridge_fit_cv, ridge_predict
    out = {}
    for h in HORIZONS:
        k = TARGETS.index(f"m{h}")
        err = {}
        for name, cols in (("base", lambda d: d["base"]), ("with_zf", lambda d: np.concatenate([d["base"], d["zf"]], 1))):
            model = ridge_fit_cv(cols(fit), fit["y"][:, k])
            err[name] = (ridge_predict(model, cols(test)) - test["y"][:, k]) ** 2
        t = paired_skill([err["with_zf"]], [err["base"]], days, draws=draws)
        out[h] = {"point": t["point"], "lower": t["lower"], "upper": t["upper"], "n_rows": t["n_rows"]}
    return out
