"""OFI and AD per minute (Cont, Kukanov & Stoikov 2014): the paper's e_n, window alignment, no lookahead."""
from __future__ import annotations

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import ofi

G = 1_000_000_000_000
S = 1_000_000
BID, ASK, TRADE = 0, 1, 2


def _rows(events):
    ts, kind, price, vol = (np.asarray(x) for x in zip(*events))
    return ts.astype(np.int64), kind.astype(np.int8), price.astype(np.int64), vol.astype(np.int64)


EVENTS = [
    (G - 10 * S, BID, 100, 10),
    (G - 9 * S, ASK, 102, 8),       # both sides known from here (its own e is 0: the previous state was one-sided)
    (G + 1 * S, BID, 100, 15),      # bid same price, size up:       +15 - 10 = +5
    (G + 2 * S, BID, 101, 4),       # bid improves:                   +4      = +4
    (G + 2 * S + 1, TRADE, 101, 7),  # trades are not quote events
    (G + 3 * S, BID, 100, 6),       # bid retreats:                   -4      = -4
    (G + 4 * S, ASK, 102, 3),       # ask same price, size down:      -3 + 8  = +5
    (G + 5 * S, ASK, 101, 2),       # ask improves (down):            -2      = -2
    (G + 6 * S, ASK, 102, 9),       # ask retreats (up):              +2      = +2
    (G + 60 * S, BID, 100, 1),      # exactly at minute 1's open:     +1 - 6  = -5 (minute 1)
]


def test_the_four_indicator_cases_by_hand():
    out = ofi.ofi_from_rows(*_rows(EVENTS), G, minutes=3)
    assert out["ofi"][0] == 5 + 4 - 4 + 5 - 2 + 2
    assert out["ofi"][1] == -5 and out["ofi"][2] == 0
    assert out["events"][0] == 6 and out["events"][1] == 1
    expected_ad0 = (9 + 11.5 + 6 + 7 + 4.5 + 4 + 54 * 7.5) / 60
    assert out["ad"][0] == pytest.approx(expected_ad0)
    assert out["ad"][1] == pytest.approx((60 * (1 + 9) / 2) / 60)


def _brute(events, grid0, minutes):
    """The paper's definition, event by event (reference)."""
    pb = qb = pa = qa = None
    sums = np.zeros(minutes)
    for t, k, p, v in sorted(events, key=lambda e: e[0]):
        if k not in (BID, ASK):
            continue
        prev = (pb, qb, pa, qa)
        if k == BID:
            pb, qb = p, v
        else:
            pa, qa = p, v
        if None in prev or None in (pb, pa):
            continue
        ppb, pqb, ppa, pqa = prev
        e = (pb >= ppb) * qb - (pb <= ppb) * pqb - (pa <= ppa) * qa + (pa >= ppa) * pqa
        m = (t - grid0) // (60 * S)
        if t >= grid0 and m < minutes:
            sums[m] += e
    return sums


def test_matches_the_definition_on_random_streams():
    rng = np.random.default_rng(0)
    for trial in range(5):
        n = 3000
        t = np.sort(rng.integers(G - 30 * S, G + 300 * S, n))
        kind = rng.integers(0, 3, n)
        mid = 1000 + np.cumsum(rng.integers(-1, 2, n))
        price = np.where(kind == BID, mid - rng.integers(0, 2, n), mid + 1 + rng.integers(0, 2, n))
        vol = rng.integers(1, 50, n)
        events = list(zip(t.tolist(), kind.tolist(), price.tolist(), vol.tolist()))
        out = ofi.ofi_from_rows(t, kind, price, vol, G, minutes=5)
        np.testing.assert_allclose(out["ofi"], _brute(events, G, 5), err_msg=str(trial))


def test_no_lookahead_and_window_alignment():
    base = ofi.ofi_from_rows(*_rows(EVENTS), G, minutes=3)
    later = EVENTS + [(G + 2 * 60 * S, BID, 103, 50), (G + 2 * 60 * S + 5, ASK, 104, 1)]
    out = ofi.ofi_from_rows(*_rows(later), G, minutes=3)
    np.testing.assert_array_equal(out["ofi"][:2], base["ofi"][:2])
    np.testing.assert_array_equal(out["ad"][:2], base["ad"][:2])
    # an event one microsecond before minute 1 belongs to minute 0 and moves only its last AD sample
    moved = [e for e in EVENTS if e[0] != G + 60 * S] + [(G + 60 * S - 1, BID, 100, 1)]
    m = ofi.ofi_from_rows(*_rows(moved), G, minutes=3)
    assert m["ofi"][0] == base["ofi"][0] - 5 and m["ofi"][1] == 0
    assert m["ad"][0] == pytest.approx(base["ad"][0])          # sample at 59.5 s precedes it


def test_no_two_sided_quote_gives_nan_depth_and_zero_ofi():
    out = ofi.ofi_from_rows(*_rows([(G + S, BID, 100, 5), (G + 2 * S, BID, 100, 7)]), G, minutes=2)
    assert np.isnan(out["ad"]).all() and (out["ofi"] == 0).all()


def test_depth_is_sampled_at_half_seconds_including_an_event_at_the_sample():
    events = [(G - S, BID, 100, 10), (G - S, ASK, 102, 10),
              (G + 1_300_000, BID, 100, 20),        # between samples 0.5 s and 1.5 s
              (G + 30_500_000, ASK, 102, 30)]       # exactly at sample 30.5 s: in force there
    out = ofi.ofi_from_rows(*_rows(events), G, minutes=1)
    assert out["ad"][0] == pytest.approx((10 + 29 * 15 + 30 * 25) / 60)
