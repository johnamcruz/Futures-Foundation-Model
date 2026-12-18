"""Order-book reconstruction (L1 touch + price-keyed L2 behind it) on hand-built fixtures."""
from __future__ import annotations

import numpy as np

from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_book as db

BID, ASK = 0, 1
ADD, UPD, REM = 0, 1, 2


def test_l2_is_price_keyed_behind_the_touch():
    b = db.Book()
    b.l1(BID, 100, 5)
    b.l1(ASK, 101, 4)
    # L2 depth 1 is the first level behind the touch, depth 2 the second
    b.l2(BID, 99, 7, 1, ADD)
    b.l2(BID, 98, 9, 2, ADD)
    b.l2(ASK, 102, 3, 1, ADD)
    assert b.levels(BID) == [(100, 5), (99, 7), (98, 9)]
    assert b.levels(ASK) == [(101, 4), (102, 3)]
    # update is an upsert by price, whatever depth it names (depth is only the rank)
    b.l2(BID, 98, 11, 2, UPD)
    assert b.levels(BID)[2] == (98, 11)
    b.l2(BID, 99, 0, 1, REM)
    assert b.levels(BID) == [(100, 5), (98, 11)]


def test_touch_improvement_seeds_old_touch_and_retreat_drops_stale_levels():
    b = db.Book()
    b.l1(BID, 100, 5)
    b.l2(BID, 99, 7, 1, ADD)
    b.l1(BID, 101, 2)                         # new better bid: old touch 100 x5 moves behind it
    assert b.levels(BID)[:3] == [(101, 2), (100, 5), (99, 7)]
    b.l1(BID, 100, 5)                         # 101 emptied: touch retreats onto 100
    assert b.levels(BID)[:2] == [(100, 5), (99, 7)]
    assert 101 not in b.side_l2(BID)
    # a late L2 message at/through the touch is ignored (the touch is L1's)
    b.l2(BID, 100, 99, 1, UPD)
    assert b.levels(BID)[0] == (100, 5)


def test_changes_classify_same_birth_death_visibility_and_migration():
    b = db.Book()
    b.l1(BID, 100, 5); b.l1(ASK, 101, 5)
    for k in range(1, 10):
        b.l2(BID, 100 - k, 10, k, ADD)
    b.drain()
    b.l2(BID, 97, 14, 3, UPD)                 # +4 at a persisting level
    b.l2(BID, 96, 0, 4, REM)                  # a level deleted inside the view: death -10
    b.l2(BID, 89, 6, 10, ADD)                 # entering the view at the far edge: visibility
    b.l2(BID, 91, 0, 9, REM)                  # leaving the view: visibility
    b.l1(BID, 100, 8)                         # +3 at the touch (same level)
    b.l1(BID, 101, 1)                         # birth inside the spread (touch improves)
    ch = b.drain()
    kinds = [(c[1], c[2], c[3], c[4]) for c in ch]
    assert (BID, 97, 4, db.SAME) in kinds
    assert (BID, 96, -10, db.DEATH) in kinds
    assert (BID, 89, 6, db.VIS) in kinds
    assert (BID, 91, -10, db.VIS) in kinds
    assert (BID, 100, 3, db.SAME) in kinds
    assert (BID, 101, 1, db.BIRTH) in kinds
    # touch retreat: the 101 level dies (its size removed); 100 migrates back, not an event
    b.l1(BID, 100, 8)
    ch = b.drain()
    assert [(c[1], c[2], c[3], c[4]) for c in ch] == [(BID, 101, -1, db.DEATH)]


def test_visible_view_keeps_ten_levels_and_observed_range():
    b = db.Book()
    b.l1(ASK, 200, 1)
    for k in range(1, 14):
        b.l2(ASK, 200 + k, k, min(k, 10), ADD)
    lv = b.levels(ASK)
    assert len(lv) == 10 and lv[-1] == (209, 9)
    assert b.observed_range(ASK) == (200, 209)


def test_reconcile_counts_rank_and_handoff_on_a_consistent_fixture():
    # L1/L2 streams generated from one true book: every check must match
    rng = np.random.default_rng(0)
    l1, l2 = db.synthetic_streams(rng, n_steps=400)
    out = db.reconcile(l1, l2, taus_us=(0, 5_000))
    assert out["rank"]["0"]["n"] > 50 and out["rank"]["0"]["match"] == 1.0
    assert out["handoff"]["0"]["n"] > 20 and out["handoff"]["0"]["match"] == 1.0


def test_reconcile_detects_a_wrong_semantics():
    rng = np.random.default_rng(0)
    l1, l2 = db.synthetic_streams(rng, n_steps=400)
    l2 = dict(l2)
    l2["depth"] = np.clip(l2["depth"] + 1, 1, 10)        # off-by-one depth: rank must fail
    out = db.reconcile(l1, l2, taus_us=(0,))
    assert out["rank"]["0"]["match"] < 0.5
