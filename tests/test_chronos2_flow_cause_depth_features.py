"""Per-minute depth arrays: window alignment, no lookahead, frame-free hidden-span channels."""
from __future__ import annotations

import numpy as np

from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_book as db
from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_features as dfx
from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx

G0 = 1_000_000_000_000          # grid start (us)
MIN = 60_000_000


class Streams:
    def __init__(self):
        self.l1 = {"ts": [], "type": [], "price": [], "vol": []}
        self.l2 = {"ts": [], "side": [], "price": [], "vol": [], "depth": [], "act": []}

    def q(self, t, side, p, v):
        for k, x in zip(("ts", "type", "price", "vol"), (t, side, p, v)):
            self.l1[k].append(x)

    def d(self, t, side, p, v, depth, act):
        for k, x in zip(("ts", "side", "price", "vol", "depth", "act"), (t, side, p, v, depth, act)):
            self.l2[k].append(x)

    def arrays(self):
        return ({k: np.asarray(v, np.int64) for k, v in self.l1.items()},
                {k: np.asarray(v, np.int64) for k, v in self.l2.items()})


def base_book(s: Streams, t0: int, bid: int, shift: int = 0):
    s.q(t0, db.BID, bid + shift, 10)
    s.q(t0, db.ASK, bid + 1 + shift, 10)
    for k in range(1, 10):
        s.d(t0 + 1, db.BID, bid - k + shift, 20 + k, k, db.ADD)
        s.d(t0 + 1, db.ASK, bid + 1 + k + shift, 30 + k, k, db.ADD)


def run(s: Streams, centre: float):
    l1, l2 = s.arrays()
    return dfx.depth_from_rows(l1, l2, G0, np.full(fx.GRID_MINUTES, centre))


def test_event_on_the_minute_boundary_belongs_to_the_next_minute_and_snapshots_exclude_it():
    s = Streams()
    base_book(s, G0 - 10_000_000, 1000)
    s.d(G0 + MIN - 1, db.BID, 997, 50, 3, db.UPD)        # last microsecond of minute 0: +27
    s.d(G0 + MIN, db.BID, 996, 99, 4, db.UPD)            # exactly at minute 1's open: +75
    out = run(s, 1000.0)
    b997, b996 = dfx._bin(-3), dfx._bin(-4)
    assert out["flux"][0, 0, b997] == 27 and out["flux"][0, 0, b996] == 0
    assert out["flux"][1, 0, b996] == 75
    # minute 0's end snapshot is the state strictly before G0 + 60 s: 996 still has its old size
    assert out["book_end"][0, 0, b996] == 24 and out["book_end"][1, 0, b996] == 99
    assert out["book_rel_end"][0, 0, 3] == 50


def test_events_after_a_minute_never_change_that_minute():
    s = Streams()
    base_book(s, G0 - 10_000_000, 1000)
    s.d(G0 + 10_000_000, db.BID, 998, 40, 2, db.UPD)
    ref = run(s, 1000.0)
    s.d(G0 + 3 * MIN + 5, db.BID, 995, 500, 5, db.UPD)    # a later event
    s.q(G0 + 3 * MIN + 9, db.ASK, 1003, 7)
    out = run(s, 1000.0)
    for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch", "valid"):
        np.testing.assert_array_equal(out[key][:3], ref[key][:3], err_msg=key)


def test_touch_series_steps_and_same_level_refills():
    s = Streams()
    base_book(s, G0 - 10_000_000, 1000)
    s.q(G0 + 2_000_000, db.ASK, 1001, 4)          # ask touch depleted by 6 in step 0
    s.q(G0 + 7_000_000, db.ASK, 1001, 12)         # refilled by 8 in step 1
    s.q(G0 + 7_500_000, 2, 1001, 3)               # a buy print at the ask
    s.q(G0 + 8_000_000, 2, 1000, 2)               # a sell print at the bid
    out = run(s, 1000.0)
    ts = out["touch"][0]
    assert ts[0, dfx.TS["ask_rem"]] == 6 and ts[1, dfx.TS["ask_add"]] == 8
    assert ts[0, dfx.TS["ask_size"]] == 4 and ts[1, dfx.TS["ask_size"]] == 12
    assert ts[1, dfx.TS["buy_vol"]] == 3 and ts[1, dfx.TS["sell_vol"]] == 2
    assert out["flux_rel"][0, 2, 0] == 8 and out["flux_rel"][0, 3, 0] == 6


def test_observed_mask_marks_bins_beyond_the_view():
    s = Streams()
    base_book(s, G0 - 10_000_000, 1000)
    out = run(s, 1000.0)
    obs = out["obs_end"][0]
    assert obs[0, dfx._bin(0)] == 1 and obs[0, dfx._bin(-9)] == 1
    assert obs[0, dfx._bin(-40)] == 0 and obs[1, dfx._bin(40)] == 0
    assert out["valid"][0]


def _move(direction: int, shift: int = 0) -> Streams:
    """Same start book and same persisting-level changes; the touch then walks k ticks up or down."""
    s = Streams()
    base_book(s, G0 - 10_000_000, 1000, shift)
    t = G0 + 1_000_000
    for k in range(4):                         # persisting-level size changes, relative to the touch
        s.d(t, db.BID, 1000 - 3 + shift, 40 + k, 3, db.UPD); t += 100_000
        s.d(t, db.ASK, 1001 + 2 + shift, 50 - k, 2, db.UPD); t += 100_000
    bid, ask = 1000 + shift, 1001 + shift
    for _ in range(5):                         # walk: birth on one side, death on the other
        if direction > 0:
            ask += 1; bid += 1
            s.q(t, db.ASK, ask, 9); t += 50_000
            s.q(t, db.BID, bid, 3); t += 50_000
        else:
            bid -= 1; ask -= 1
            s.q(t, db.BID, bid, 9); t += 50_000
            s.q(t, db.ASK, ask, 3); t += 50_000
    return s


def test_hidden_span_channels_are_invariant_to_where_price_went():
    """flux_rel and the same-level touch flows do not tell +k from -k (or any rigid shift)."""
    up, down = run(_move(+1), 1000.0), run(_move(-1), 1000.0)
    np.testing.assert_array_equal(up["flux_rel"][0], down["flux_rel"][0])
    for name in ("bid_add", "bid_rem", "ask_add", "ask_rem", "buy_vol", "sell_vol", "bid_changes", "ask_changes"):
        np.testing.assert_array_equal(up["touch"][0, :, dfx.TS[name]], down["touch"][0, :, dfx.TS[name]], err_msg=name)
    # the vwap-frame channels do see it (they are context-only inputs)
    assert not np.array_equal(up["book_end"][0], down["book_end"][0])
    shifted = run(_move(+1, shift=7), 1007.0)
    for key in ("flux_rel", "book_rel_end", "touch", "flux", "book_end"):
        np.testing.assert_array_equal(shifted[key][0], up[key][0], err_msg=key)


def test_span_aggregates_match_the_v2_rule():
    rng = np.random.default_rng(0)
    m = fx.GRID_MINUTES
    present = np.ones(m, bool)
    scal = np.zeros((m, len(fx.SCALAR_NAMES)))
    vaps = []
    for i in range(m):
        p = 14000 + 0.25 * rng.integers(-8, 8, 4)
        rows = np.stack([np.unique(p), rng.integers(1, 9, len(np.unique(p))), rng.integers(1, 9, len(np.unique(p)))], 1).astype(float)
        vaps.append(rows)
        vol = rows[:, 1:].sum()
        scal[i, fx.SC["volume"]] = vol
        scal[i, fx.SC["vwap"]] = (rows[:, 0] * rows[:, 1:].sum(1)).sum() / vol
        scal[i, fx.SC["high"]], scal[i, fx.SC["low"]] = rows[:, 0].max(), rows[:, 0].min()
    agg, lad = dfx.span_aggregates(present, scal, vaps)
    j, t = 10, fx.DECISIONS[10]
    k5 = dfx.SPANS.index(5)
    vol = scal[t - 5:t, fx.SC["volume"]]
    vwap = (scal[t - 5:t, fx.SC["vwap"]] * vol).sum() / vol.sum()
    np.testing.assert_allclose(agg[j, k5, 0], vwap)
    np.testing.assert_array_equal(lad[j, k5], fx.build_ladder(fx.merge_vap(vaps[t - 5:t]), vwap).astype(np.float32))
    k1 = dfx.SPANS.index(1)
    np.testing.assert_array_equal(lad[j, k1], fx.build_ladder(vaps[t - 1], scal[t - 1, fx.SC["vwap"]]).astype(np.float32))
