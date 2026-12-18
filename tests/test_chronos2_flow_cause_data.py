"""Leakage, split, normalization and control tests for the flow-cause data path."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from flow_cause_synthetic import make_builder, make_corpus
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
from futures_foundation.finetune.classifiers.chronos2.flow_cause import normalize as fn
from futures_foundation.finetune.classifiers.chronos2.flow_cause import store as fs
from futures_foundation.finetune.classifiers.chronos2.flow_cause.folds import make_fold
from futures_foundation.finetune.classifiers.chronos2.flow_cause.touch import touch_from_rows

F_ARMS = ("FLOW", "SCALAR", "PROXY", "SHUF")


@pytest.fixture(scope="module")
def built():
    corpus = make_corpus()
    builder, split = make_builder(corpus)
    return corpus, builder, split


# ---------------------------------------------------------------- store/features
def test_vap_sorted_by_price():
    rows = [[100.5, 1, 2], [100.0, 3, 4], [100.25, 5, 6]]
    out = fs.sort_vap(rows)
    assert out[:, 0].tolist() == [100.0, 100.25, 100.5]
    assert out[:, 1].tolist() == [3, 5, 1]


def test_ladder_bins_and_diagonal():
    assert fx.LADDER_BINS == 67
    vap = fs.sort_vap([[100.0, 7, 3], [100.25, 0, 5]])      # [price, sell, buy]
    lad = fx.build_ladder(vap, 100.0)
    centre = int(fx.ladder_bin(np.array([0]))[0])
    assert lad[0, centre] == 3 and lad[1, centre] == 7
    assert lad[2, centre + 1] == 7                          # sell at p-1 aligned at p
    assert lad.sum(1).tolist() == [8, 7, 7]
    assert fx.ladder_bin(np.array([-400]))[0] == 0 and fx.ladder_bin(np.array([400]))[0] == 66


def test_hidden_aggregate_ladder_is_order_free_and_vwap_centred():
    a = fs.sort_vap([[100.0, 1, 2], [100.5, 3, 0]])
    b = fs.sort_vap([[100.25, 4, 4], [100.0, 0, 6]])
    one = fx.build_ladder(fx.merge_vap([a, b]), 100.25)
    two = fx.build_ladder(fx.merge_vap([b, a]), 100.25)
    assert np.array_equal(one, two)
    shifted = fx.build_ladder(fx.merge_vap([a, b]), 100.5)
    assert not np.array_equal(one, shifted)


def test_roll_mismatch_uses_both_tables():
    rolls = [{"old_symbol": "NQM1", "new_symbol": "NQU1", "switch_timestamp": "2021-06-13T22:00:00+00:00"}]
    before = datetime(2021, 6, 11, 16, tzinfo=timezone.utc)
    after = datetime(2021, 6, 14, 16, tzinfo=timezone.utc)
    assert fs.csv_contract_at(rolls, before) == "M21"
    assert fs.csv_contract_at(rolls, after) == "U21"


def test_touch_parity_and_session_reset():
    grid0 = 1_000_000_000_000
    ts_us = np.array([grid0 - 5_000, grid0 + 10_000, grid0 + 30_000, grid0 + 70_000], dtype=np.int64) * 1000
    kind = np.array([0, 1, 0, 2], dtype=np.int8)
    vol = np.array([9, 4, 6, 1])
    sessions = [[grid0, grid0 + 120_000]]
    touch, kept = touch_from_rows(ts_us, kind, vol, sessions, grid0, 2)
    assert kept == 3                       # the row before the session range is not kept
    # bid: nothing before 30 s (the pre-session 9 does not carry), 6 after
    assert touch[0, 2] == 6 and touch[1, 2] == 6
    assert abs(touch[0, 0] - 6.0) < 1e-9   # mean over seconds with a bid in force
    assert touch[0, 3] == 4


# ---------------------------------------------------------------------- folds
def test_fold_purge_and_order():
    days = [f"2021-05-{d:02d}" for d in range(3, 32)]
    record = {"id": "x", "fit_start": "2021-05-03", "fit_end": "2021-05-20",
              "test_start": "2021-05-21", "test_end": "2021-05-31"}
    split = make_fold(record, days, set(days), purge=2, val_fraction=0.2)
    assert max(split.train) < min(split.validation) < min(split.test)
    assert split.test[0] == "2021-05-23"           # first two test days purged
    gap = days.index(split.validation[0]) - days.index(split.train[-1])
    assert gap == 3                                  # two purged days between train and validation


# -------------------------------------------------------------- normalization
def test_normalizer_uses_train_sessions_only(built):
    corpus, builder, split = built
    other = make_corpus()
    test_idx = other.index_of(split.test)
    other.scal[test_idx] *= 7.0
    other.sizes[test_idx] *= 3.0
    other.ladder[test_idx] += 9.0
    b2, _ = make_builder(other)
    assert b2.tab.norm.sha256() == builder.tab.norm.sha256()


def test_normalizer_refits_per_fold(built):
    corpus, builder, split = built
    other = make_corpus()
    other.scal[other.index_of(split.train)[:3]] *= 5.0
    b2, _ = make_builder(other)
    assert b2.tab.norm.sha256() != builder.tab.norm.sha256()


def test_no_ratio_share_or_ofi_channel():
    names = " ".join(fn.FLOW_CHANNELS).lower()
    for banned in ("share", "ratio", "ofi", "imbalance", "delta", "recent"):
        assert banned not in names
    assert "ofiQuote" in fs.EXCLUDED_COLUMNS and "ofiQuote" not in fs.FLOW_COLUMNS


# -------------------------------------------------------------------- leakage
def _batch(builder, block, arm, n=40):
    return builder.batch(block, np.arange(n), arm)


def test_future_mutation_never_changes_inputs(built):
    """Everything at or after t — minutes, bars, windows ending after t, anchors after t-5 — is mutated."""
    corpus, builder, split = built
    rows = builder.tab.rows["test"]
    i = 7
    t = int(rows["t"][i])
    j = t - fx.DECISIONS[0]
    before = {arm: builder.batch("test", np.array([i]), arm) for arm in F_ARMS + ("LIN", "GEOM", "PRICE", "ORACLE")}
    names = ("scal", "ladder", "sizes", "touch", "csv", "agg", "agg_ladder")
    saved = {n: getattr(corpus, n).copy() for n in names}
    zw_saved = builder.tab.zw.copy()
    corpus.scal[:, t:] *= 3.0
    corpus.ladder[:, t:] += 5
    corpus.sizes[:, t:] += 5
    corpus.touch[:, t:] += 5
    corpus.csv[:, t:] += 50
    corpus.agg[:, j + 1:] += 9                 # windows ending after t
    corpus.agg_ladder[:, j + 1:] += 9
    builder.tab.zw[:, t - 5 - ds.ANCHOR0 + 1:] += 3.0   # every anchor after t-5
    try:
        for arm, b in before.items():
            after = builder.batch("test", np.array([i]), arm)
            for key in b:
                if key == "dz":                # the target Z(t) - Z(t-5) legitimately changes
                    continue
                assert np.array_equal(b[key], after[key]), (arm, key)
    finally:
        for n in names:
            getattr(corpus, n)[:] = saved[n]
        builder.tab.zw[:] = zw_saved


def test_price_inputs_identical_across_arms_context_and_hidden(built):
    corpus, builder, split = built
    ref = _batch(builder, "test", "FLOW")["price"]
    for arm in ("SCALAR", "PROXY", "SHUF", "GEOM", "ORACLE"):
        assert np.array_equal(_batch(builder, "test", arm)["price"], ref), arm
    lin = _batch(builder, "test", "LIN")["lin"]
    z_dim = builder.tab.zw.shape[-1]
    assert np.array_equal(lin[:, z_dim:z_dim + ds.PRICE_DIM], ref)
    assert ds.PRICE_DIM == 5 + 3 * ds.CONTEXT     # sigma, hidden geometry, 59 context minutes x 3


def test_lin_has_raw_delta_and_sigma_ticks(built):
    corpus, builder, split = built
    rows = builder.tab.rows["test"]
    raw = builder.lin_raw(rows["s"][:5], rows["t"][:5], rows["sigma"][:5])
    assert np.allclose(raw[:, 14], rows["A"][:5])                 # raw summed delta
    assert np.allclose(raw[:, -1], rows["sigma"][:5] / 0.25)        # sigma in ticks


def test_hidden_price_path_does_not_reach_flow_inputs(built):
    """The hidden minutes' own vwap/high/low (the path) and closes are permuted; inputs are unchanged.

    Only the order-free aggregate (window vwap, high, low, volume) may reach the inputs.
    """
    corpus, builder, split = built
    rows = builder.tab.rows["test"]
    i = 3
    s, t = int(rows["s"][i]), int(rows["t"][i])
    before = {arm: builder.batch("test", np.array([i]), arm) for arm in F_ARMS + ("LIN", "GEOM")}
    saved_scal, saved_csv = corpus.scal.copy(), corpus.csv.copy()
    hidden = slice(t - 5, t)
    for name in ("vwap", "high", "low"):
        corpus.scal[s, hidden, fx.SC[name]] = corpus.scal[s, hidden, fx.SC[name]][::-1] + 1.25
    corpus.csv[s, hidden, :4] = corpus.csv[s, hidden, :4][::-1] + 7
    try:
        for arm, b in before.items():
            after = builder.batch("test", np.array([i]), arm)
            for key in ("tok", "lad", "price", "z0", "lin"):
                if key in b:
                    assert np.array_equal(b[key], after[key]), (arm, key)
    finally:
        corpus.scal[:], corpus.csv[:] = saved_scal, saved_csv


def test_proxy_has_no_close_location_and_real_support(built):
    corpus, builder, split = built
    rows = builder.tab.rows["test"]
    i = 4
    s, t = int(rows["s"][i]), int(rows["t"][i])
    agg = corpus.agg[s, t - fx.DECISIONS[0]]
    lad = ds.proxy_ladder(agg[0], agg[1], agg[2], agg[3])
    lo = int(np.rint(agg[2] / 0.25) - np.rint(agg[0] / 0.25))
    hi = int(np.rint(agg[1] / 0.25) - np.rint(agg[0] / 0.25))
    support = np.flatnonzero(lad[0] > 0)
    assert support.min() == fx.ladder_bin(np.array([lo]))[0] and support.max() == fx.ladder_bin(np.array([hi]))[0]
    assert np.allclose(lad[0], lad[1])                       # 50/50 by side
    assert abs(lad[0].sum() - agg[3] / 2) < 1e-6
    before = builder.batch("test", np.array([i]), "PROXY")
    saved, saved_scal = corpus.csv.copy(), corpus.scal.copy()
    corpus.csv[s, :, 3] = np.random.default_rng(0).permutation(corpus.csv[s, :, 3])
    hidden = slice(t - 5, t)
    corpus.scal[s, hidden, fx.SC["vwap"]] = corpus.scal[s, hidden, fx.SC["vwap"]][::-1]   # where inside the window
    try:
        after = builder.batch("test", np.array([i]), "PROXY")
        for key in ("tok", "lad", "price"):
            assert np.array_equal(before[key], after[key])
    finally:
        corpus.csv[:], corpus.scal[:] = saved, saved_scal


def test_shuf_donors_inside_block_without_fixed_points(built):
    corpus, builder, split = built
    for block in ("train", "validation", "test"):
        donors = builder.tab.donors[block]
        block_idx = set(corpus.index_of(getattr(split, block)).tolist())
        assert set(donors.values()) <= block_idx
        assert all(k != v for k, v in donors.items())


def test_rows_inside_their_block(built):
    corpus, builder, split = built
    for block in ("train", "validation", "test"):
        days = set(builder.tab.rows[block]["day"].tolist())
        assert days <= set(getattr(split, block))
    with pytest.raises(RuntimeError):
        ds.assert_rows_inside({"day": np.array(["2099-01-01"]), "t": np.array([100])}, ["2021-05-03"])


def test_eval_rows_are_non_overlapping(built):
    corpus, builder, split = built
    rows = builder.tab.rows["test"]
    for s in np.unique(rows["s"]):
        t = np.sort(rows["t"][rows["s"] == s])
        assert (np.diff(t) >= 5).all()


def test_hidden_minutes_have_no_per_minute_ladder(built):
    corpus, builder, split = built
    b = _batch(builder, "test", "FLOW")
    assert np.all(b["lad"][:, ds.CONTEXT:ds.WINDOW] == 0)
    assert np.all(b["tok"][:, ds.CONTEXT:, -2] == 1) and np.all(b["tok"][:, :ds.CONTEXT, -2] == 0)


def test_sigma_uses_the_64_bars_before_the_anchor():
    csv = np.full((1, fx.GRID_MINUTES, 5), np.nan)
    csv[0, :, 1] = np.arange(fx.GRID_MINUTES) + 2.0      # high - low = 2 + i/1 ... make range = index
    csv[0, :, 2] = 2.0
    out = ds.sigma_points(csv, np.array([[100]]))
    assert out[0, 0] == np.median(np.arange(36, 100) + 2.0 - 2.0)    # bars 36..99, nothing at or after 100


def test_price_window_closes_at_or_before_the_anchor():
    from datetime import date
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
    day = "2024-03-05"
    grid0 = fs.et_minute_ms(date.fromisoformat(day), "08:00")
    t_ms = grid0 + 60_000 * np.arange(-400, 480)
    minute = (t_ms - grid0) // 60_000                    # grid index of each bar open
    bars = {"t_ms": t_ms, "ohlcv": np.stack([minute.astype(float)] * 5, 1)}
    windows, valid = pc.anchor_windows(bars, day)
    assert valid.all()
    assert windows.shape == (ds.N_ANCHORS, 5, 256)
    last_open = windows[:, 0, -1]
    anchors = ds.ANCHOR0 + np.arange(ds.N_ANCHORS)
    assert np.array_equal(last_open, anchors - 1)         # the last bar opened one minute before the anchor
    assert np.array_equal(windows[:, 0, 0], anchors - 256)


def test_positive_control_detects_monotone_and_flat():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import positive_control
    class N:
        cut_a = list(np.linspace(-90, 90, 9))
        cut_volume_terciles = [100, 200]
    rng = np.random.default_rng(0)
    a = rng.uniform(-100, 100, 3000)
    v = rng.uniform(0, 300, 3000)
    assert positive_control(a / 50, a, v, N, 0.9)["ok"]
    assert not positive_control(rng.normal(size=3000), a, v, N, 0.9)["ok"]
