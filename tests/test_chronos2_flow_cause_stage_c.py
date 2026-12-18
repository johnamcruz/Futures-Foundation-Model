"""Stage C leakage, orientation and fairness tests on the synthetic corpus (torch-free)."""
from __future__ import annotations

import numpy as np
import pytest

from flow_cause_synthetic import make_builder_c, make_corpus
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal as tc
from futures_foundation.finetune.classifiers.chronos2.flow_cause.folds import make_fold
from futures_foundation.finetune.classifiers.chronos2.flow_cause.normalize import (
    fit_normalizer, fit_price_scale, fit_whitening, apply_whitening)


@pytest.fixture(scope="module")
def built():
    corpus = make_corpus()
    b, split = make_builder_c(corpus)
    return corpus, b, split


def test_targets_after_t_and_inside_session(built):
    corpus, b, split = built
    for block in ("train", "validation", "test"):
        rows = b.tab.rows[block]
        assert (rows["t"] >= tc.T_FIRST).all() and (rows["t"] + 30 <= 480).all()
        assert set(rows["day"].tolist()) <= set(getattr(split, block))


def test_future_mutation_never_changes_inputs(built):
    corpus, b, split = built
    i = 2
    rows = b.tab.rows["test"]
    t = int(rows["t"][i])
    arms = ("FLOW-history", "SCALAR-history", "PROXY-history", "SHUF-history", "PRICE-history", "LIN-history")
    before = {arm: b.batch("test", np.array([i]), arm) for arm in arms}
    saved = (corpus.scal.copy(), corpus.ladder.copy(), corpus.csv.copy(), corpus.agg.copy(), corpus.agg_ladder.copy())
    corpus.scal[:, t:] *= 2.0
    corpus.ladder[:, t:] += 3
    corpus.csv[:, t:] += 40
    corpus.agg[:, t - 95 + 1:] += 7          # aggregates of windows ending after t
    corpus.agg_ladder[:, t - 95 + 1:] += 3
    try:
        for arm, bt in before.items():
            after = b.batch("test", np.array([i]), arm)
            for key in bt:
                if key in ("y", "r0", "dz"):
                    continue
                assert np.array_equal(bt[key], after[key]), (arm, key)
    finally:
        corpus.scal[:], corpus.ladder[:], corpus.csv[:], corpus.agg[:], corpus.agg_ladder[:] = saved


def test_orientation_and_price_inputs_shared_by_every_arm(built):
    corpus, b, split = built
    idx = np.arange(10)
    ref = b.batch("test", idx, "FLOW-history")
    for arm in ("SCALAR-history", "PROXY-history", "SHUF-history", "PRICE-history", "ORACLE-history"):
        other = b.batch("test", idx, arm)
        for key in ("orient", "price", "wgeom", "z0"):
            assert np.array_equal(ref[key], other[key]), (arm, key)


def test_d_h_is_relative_to_pressure_side_and_m_h_unsigned(built):
    corpus, b, split = built
    rows = b.tab.rows["test"]
    assert np.allclose(np.abs(rows["y"][:, :3]), rows["y"][:, 3:])
    assert set(np.unique(rows["side"]).tolist()) <= {-1.0, 1.0}


def test_window_order_oldest_first():
    ends = tc.window_ends(np.array([200]))
    assert ends[0, 0] == 145 and ends[0, -1] == 200


def test_temporal_builder_accepts_a_tables_object_before_the_normalizer(built):
    corpus, b, split = built
    tables = tc.CTables(norm=None, zw=None, rows=b.tab.rows, donors=b.tab.donors, price_scale=None,
                        lin_stats=None, size_stats=None)
    builder = tc.TemporalBuilder(corpus, tables)              # the production fold_builder_c path
    assert builder.n_slot is None
    raw = builder.price_raw(b.tab.rows["train"]["s"][:3], b.tab.rows["train"]["t"][:3], b.tab.rows["train"]["sigma"][:3])
    assert raw.shape == (3, tc.PRICE_C_DIM)
