"""Synthetic corpus for the chronos2_flow_cause tests (no real data, no torch)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
from futures_foundation.finetune.classifiers.chronos2.flow_cause.normalize import fit_normalizer, fit_whitening, apply_whitening
from futures_foundation.finetune.classifiers.chronos2.flow_cause.folds import make_fold


def weekdays(start: str, count: int) -> list[str]:
    out, d = [], date.fromisoformat(start)
    while len(out) < count:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def make_corpus(n_sessions: int = 40, seed: int = 0) -> ds.Corpus:
    rng = np.random.default_rng(seed)
    m = fx.GRID_MINUTES
    days = np.asarray(weekdays("2021-05-03", n_sessions))
    scal = np.zeros((n_sessions, m, len(fx.SCALAR_NAMES)))
    price = 14000 + np.cumsum(rng.normal(0, 1.0, (n_sessions, m)), 1)
    price = np.round(price / 0.25) * 0.25
    bv = rng.integers(50, 500, (n_sessions, m)).astype(float)
    sv = rng.integers(50, 500, (n_sessions, m)).astype(float)
    scal[..., fx.SC["bv"]] = bv
    scal[..., fx.SC["sv"]] = sv
    scal[..., fx.SC["volume"]] = bv + sv
    scal[..., fx.SC["trades"]] = (bv + sv) * 0.8
    scal[..., fx.SC["vwap"]] = price + 0.1
    scal[..., fx.SC["high"]] = price + 2.0
    scal[..., fx.SC["low"]] = price - 2.0
    scal[..., fx.SC["l1Events"]] = 1000
    sizes = rng.integers(0, 50, (n_sessions, m, 2, len(fx.SIZE_FINE_EDGES))).astype(np.float32)
    ladder = rng.integers(0, 30, (n_sessions, m, 3, fx.LADDER_BINS)).astype(np.float32)
    touch = rng.integers(1, 10, (n_sessions, m, 4)).astype(np.float32)
    csv = np.stack([price, price + 2, price - 2, price + rng.normal(0, 0.5, price.shape), bv + sv], -1)
    j = len(fx.DECISIONS)
    agg = np.zeros((n_sessions, j, 4))
    for k, t in enumerate(fx.DECISIONS):
        w = slice(t - 5, t)
        agg[:, k, 0] = scal[:, w, fx.SC["vwap"]].mean(1)
        agg[:, k, 1] = scal[:, w, fx.SC["high"]].max(1)
        agg[:, k, 2] = scal[:, w, fx.SC["low"]].min(1)
        agg[:, k, 3] = scal[:, w, fx.SC["volume"]].sum(1)
    agg_ladder = rng.integers(0, 60, (n_sessions, j, 3, fx.LADDER_BINS)).astype(np.float32)
    return ds.Corpus(days=days, present=np.ones((n_sessions, m), bool), scal=scal, sizes=sizes,
                     ladder=ladder, touch=touch, csv=csv, agg_ladder=agg_ladder, agg=agg)


def fold_record() -> dict:
    return {"id": "t", "fit_start": "2021-05-03", "fit_end": "2021-06-11",
            "test_start": "2021-06-12", "test_end": "2021-07-30"}


def make_builder(corpus: ds.Corpus, *, seed: int = 0):
    calendar = corpus.days.tolist()
    split = make_fold(fold_record(), calendar, set(calendar), purge=2, val_fraction=0.2)
    emb_valid = np.ones((corpus.n, ds.N_ANCHORS), bool)
    rows, donors = ds.build_rows(corpus, split, emb_valid=emb_valid, eval_stride=5, seed=seed)
    tables = ds.FoldTables(norm=None, zw=None, rows=rows, donors=donors, lin_stats=None)
    train_idx = corpus.index_of(split.train)
    norm = fit_normalizer(corpus, "t", train_idx, {"A": rows["train"]["A"], "volume": rows["train"]["V"],
                                                   "price": ds.rows_price_raw(corpus, rows["train"])})
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(corpus.n, ds.N_ANCHORS, 32)).astype(np.float32)
    whitening = fit_whitening(emb[train_idx].reshape(-1, 32), 8)
    tables.norm = norm
    tables.zw = apply_whitening(emb.reshape(-1, 32), whitening).reshape(corpus.n, ds.N_ANCHORS, 8)
    builder = ds.BatchBuilder(corpus, tables)
    tables.lin_stats = ds.fit_lin_stats(builder, rows["train"])
    return builder, split


def make_builder_c(corpus: ds.Corpus):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal as tc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.normalize import fit_price_scale
    split = make_fold(fold_record(), corpus.days.tolist(), set(corpus.days.tolist()), purge=2, val_fraction=0.2)
    rows, donors = tc.build_rows_c(corpus, split, emb_valid=np.ones((corpus.n, ds.N_ANCHORS), bool))
    tables = tc.CTables(norm=None, zw=None, rows=rows, donors=donors, price_scale=None, lin_stats=None, size_stats=None)
    b = tc.TemporalBuilder.__new__(tc.TemporalBuilder)
    b.c, b.tab = corpus, tables
    tr = rows["train"]
    tables.norm = fit_normalizer(corpus, "t", corpus.index_of(split.train),
                                 {"A": tr["pressure"], "volume": tr["V"], "price": np.zeros((len(tr["s"]), 1))})
    b.n_slot = np.asarray(tables.norm.n_slot)
    b.ladder_scale = np.asarray(tables.norm.ladder_scale)[None, None, :, None]
    emb = np.random.default_rng(1).normal(size=(corpus.n, ds.N_ANCHORS, 16)).astype(np.float32)
    w = fit_whitening(emb.reshape(-1, 16), 8)
    tables.zw = apply_whitening(emb.reshape(-1, 16), w).reshape(corpus.n, ds.N_ANCHORS, 8)
    tables.price_scale = fit_price_scale(b.price_raw(tr["s"], tr["t"], tr["sigma"]))
    size = np.log1p(np.abs(tr["pressure"]))
    tables.size_stats = (float(size.mean()), float(size.std()))
    raw = b.lin_raw(tr["s"], tr["t"], tr["sigma"])
    tables.lin_stats = {"mean": raw.mean(0), "std": np.maximum(raw.std(0), 1e-6)}
    return b, split


# ------------------------------------------------------------------ contract v3 (depth)
def make_depth(corpus: ds.Corpus, seed: int = 5) -> dict:
    """Synthetic per-minute depth arrays (the depth cache's shapes); span 5 aggregates equal the v2 ones."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_features as dfx
    rng = np.random.default_rng(seed)
    n, m, j = corpus.n, fx.GRID_MINUTES, len(fx.DECISIONS)
    bins = fx.LADDER_BINS
    depth = {
        "valid": np.ones((n, m), bool),
        "book_end": rng.integers(0, 40, (n, m, 2, bins)).astype(np.float32),
        "obs_end": (rng.random((n, m, 2, bins)) < 0.7).astype(np.float32),
        "book_rel_end": rng.integers(1, 60, (n, m, 2, dfx.REL)).astype(np.float32),
        "flux": rng.integers(0, 20, (n, m, 4, bins)).astype(np.float32),
        "flux_rel": rng.integers(0, 20, (n, m, 4, dfx.REL)).astype(np.float32),
        "touch": rng.integers(0, 15, (n, m, dfx.STEPS, len(dfx.TOUCH_SERIES))).astype(np.float32),
    }
    agg = np.zeros((n, j, len(dfx.SPANS), 4))
    lad = rng.integers(0, 60, (n, j, len(dfx.SPANS), 3, bins)).astype(np.float32)
    for k, s in enumerate(dfx.SPANS):
        for jj, t in enumerate(fx.DECISIONS):
            w = slice(t - s, t)
            agg[:, jj, k] = np.stack([corpus.scal[:, w, fx.SC["vwap"]].mean(1), corpus.scal[:, w, fx.SC["high"]].max(1),
                                      corpus.scal[:, w, fx.SC["low"]].min(1), corpus.scal[:, w, fx.SC["volume"]].sum(1)], 1)
    k5 = dfx.SPANS.index(5)
    agg[:, :, k5] = corpus.agg
    lad[:, :, k5] = corpus.agg_ladder
    depth["agg_sp"], depth["agg_ladder_sp"] = agg, lad
    # OFI and AD (ofi.py's per-minute arrays): OFI tracks the signed aggression, plus noise
    a = corpus.scal[..., fx.SC["bv"]] - corpus.scal[..., fx.SC["sv"]]
    depth["ofi"] = 0.8 * a + rng.normal(0, 40, (n, m))
    depth["ad"] = rng.gamma(4.0, 5.0, (n, m)) + 1.0
    return depth


def make_builder3(corpus: ds.Corpus, depth: dict, *, l2_gap_days=(), seed: int = 0, emb_valid=None, options=None):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    calendar = corpus.days.tolist()
    split = make_fold(fold_record(), calendar, set(calendar), purge=2, val_fraction=0.2)
    emb_valid = np.ones((corpus.n, ds.N_ANCHORS), bool) if emb_valid is None else emb_valid
    rows, donors = ds3.build_rows3(corpus, depth, split, emb_valid=emb_valid, l2_gap_days=set(l2_gap_days),
                                   eval_stride=1, seed=seed)
    train_idx = corpus.index_of(split.train)
    emb = np.random.default_rng(1).normal(size=(corpus.n, ds.N_ANCHORS, 32)).astype(np.float32)
    whitening = fit_whitening(emb[train_idx].reshape(-1, 32), 8)
    zw = apply_whitening(emb.reshape(-1, 32), whitening).reshape(corpus.n, ds.N_ANCHORS, 8)
    return ds3.fit_fold3(corpus, depth, rows, donors, train_idx, "t", zw, options=options), split
