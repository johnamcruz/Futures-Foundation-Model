"""Contract v3 (stage A, depth, 1 minute, both directions): rows, inputs and leak rules (torch-free)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from flow_cause_synthetic import make_builder, make_builder3, make_corpus, make_depth
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_features as dfx
from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx

FORWARD_KEYS = ("z0", "price", "tok", "lad", "types", "dbin", "drel", "dtouch")
REVERSE_INPUT_KEYS = ("tok_r", "lad_r", "types_r", "dbin_r", "drel_r", "dtouch_r", "zt", "price")


@pytest.fixture(scope="module")
def built():
    corpus = make_corpus()
    depth = make_depth(corpus)
    builder, split = make_builder3(corpus, depth)
    return corpus, depth, builder, split


def _rebuild(builder, corpus, depth):
    return ds3.Builder3(corpus, depth, builder.tab)


def _pick(builder, block="test", n=6):
    rows = builder.tab.rows[block]
    return np.linspace(0, len(rows["s"]) - 1, n).astype(int)


def test_rows_are_valid_for_every_span_and_the_donor(built):
    corpus, depth, b, _ = built
    for block in ("train", "validation", "test"):
        r = b.tab.rows[block]
        assert np.isfinite(r["r0_sp"]).all() and (r["sigma_sp"] > 0).all()
        assert (r["donor"] != r["s"]).all()
        assert set(b.tab.donors[block].items()) >= set(zip(r["s"].tolist(), r["donor"].tolist()))
    assert len(b.tab.rows["test"]["s"]) > 1000                     # eval stride 1


def test_depth_invalid_minute_l2_gap_and_donor_drop_rows():
    corpus = make_corpus()
    depth = make_depth(corpus)
    b0, split = make_builder3(corpus, depth)
    test = b0.tab.rows["test"]
    s0, t0 = int(test["s"][100]), int(test["t"][100])
    depth = copy.deepcopy(depth)
    depth["valid"][s0, t0 - 30] = False                         # one token minute without depth
    gap_day = corpus.days[int(test["s"][-1])]
    b1, _ = make_builder3(corpus, depth, l2_gap_days={gap_day})
    t1 = b1.tab.rows["test"]
    own = (t1["s"] == s0) & (t1["t"] > t0 - 30) & (t1["t"] <= t0 - 30 + 64)
    assert not own.any()
    assert not (t1["day"] == gap_day).any()
    donor_hit = (t1["donor"] == s0) & (t1["t"] > t0 - 30) & (t1["t"] <= t0 - 30 + 64)
    assert not donor_hit.any()                                  # the donor must be valid too
    assert ((t1["s"] == s0) & (t1["t"] == t0 - 30)).any()       # the minute only covers windows that read it


def test_quiet_minute_r0_is_zero_and_flat_sigma_is_masked():
    corpus = make_corpus()
    s0, t0 = 3, 200
    corpus.csv[s0, t0 - 1, 3] = corpus.csv[s0, t0 - 2, 3]       # flat minute: close unchanged
    corpus.csv[s0, 300:480, 1] = corpus.csv[s0, 300:480, 2]     # high == low: sigma 0 after 64 flat bars
    depth = make_depth(corpus)
    pt = ds3.span_targets(corpus, depth, np.ones((corpus.n, ds.N_ANCHORS), bool))
    j = t0 - fx.DECISIONS[0]
    assert pt["r0"][s0, j, 0] == 0.0 and pt["sigma"][s0, j, 0] > 0 and pt["ok"][s0, j]
    j_flat = 400 - fx.DECISIONS[0]
    assert pt["sigma"][s0, j_flat, 0] == 0 and not pt["ok"][s0, j_flat]
    rows = {"r0_sp": pt["r0"][s0][pt["ok"][s0]]}
    assert 0 < ds3.zero_move_share(rows) < 1


def test_token_minute_k_is_minute_t_minus_64_plus_k(built):
    corpus, depth, b, _ = built
    depth = copy.deepcopy(depth)
    corpus = copy.deepcopy(corpus)
    minutes = np.arange(fx.GRID_MINUTES, dtype=np.float32)
    depth["flux_rel"][..., 0, 0] = minutes[None, :]
    depth["book_end"][..., 0, 10] = minutes[None, :]
    corpus.ladder[..., 0, 5] = minutes[None, :]
    b2 = _rebuild(b, corpus, depth)
    idx = _pick(b2)
    out = b2.batch("test", idx, "FLOWD", spans=np.full(len(idx), 3))
    t = b2.tab.rows["test"]["t"][idx]
    want = t[:, None] - 64 + np.arange(64)[None, :]
    got = np.rint(np.expm1(out["drel"][:, :61, 2, 0] * b2.rel_scale[0, 0, 2, 0])).astype(int)
    np.testing.assert_array_equal(got, want[:, :61])
    assert (out["drel"][:, 61:] == 0).all()                      # no hidden-minute depth (pre-registered gate)
    ctx = np.rint(np.expm1(out["dbin"][:, :61, 0, 10] * b2.bin_scale[0, 0, 0, 0])).astype(int)
    np.testing.assert_array_equal(ctx, want[:, :61])
    assert (out["dbin"][:, 61:] == 0).all()                      # bins zeroed in the 3 hidden minutes
    lad = np.rint(np.expm1(out["lad"][:, :61, 0, 5] * b2.ladder_scale[0, 0, 0, 0])).astype(int)
    np.testing.assert_array_equal(lad, want[:, :61])


def test_no_lookahead_minutes_at_or_after_t_never_reach_a_row(built):
    corpus, depth, b, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    ref = {arm: b.batch("test", idx, arm, spans=np.full(len(idx), 2)) for arm in ("FLOWD", "SHUF", "LIN", "LIND")}
    corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
    start = {}                                  # per session read by a row (own or donor): the latest t
    for s, d, t in zip(rows["s"][idx], rows["donor"][idx], rows["t"][idx]):
        for x in (int(s), int(d)):
            start[x] = max(start.get(x, 0), int(t))
    for s_, t in start.items():
        corpus2.scal[s_, t:] *= 3.0
        corpus2.ladder[s_, t:] += 7
        corpus2.sizes[s_, t:] += 5
        corpus2.touch[s_, t:] += 9
        corpus2.csv[s_, t:] += 11.0
        for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            depth2[key][s_, t:] = depth2[key][s_, t:] * 2 + 1
    b2 = _rebuild(b, corpus2, depth2)
    for arm, want in ref.items():
        got = b2.batch("test", idx, arm, spans=np.full(len(idx), 2))
        for key in want:
            np.testing.assert_array_equal(got[key], want[key], err_msg=f"{arm}/{key}")


def test_hidden_span_price_never_reaches_forward_inputs(built):
    """Shift the hidden span's prices (bars, minute vwap/high/low, the span's trade aggregates) by
    k ticks: every forward input is unchanged; only the target moves."""
    corpus, depth, b, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    span = 3
    ref = b.batch("test", idx, "FLOWD", spans=np.full(len(idx), span))
    corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
    k = ds3.SPANS.index(span)
    for s, t in zip(rows["s"][idx], rows["t"][idx]):
        corpus2.csv[s, t - span:t, :4] += 2.5
        for name in ("vwap", "high", "low"):
            corpus2.scal[s, t - span:t, fx.SC[name]] += 2.5
        depth2["agg_sp"][s, t - fx.DECISIONS[0], k, :3] += 2.5
    got = _rebuild(b, corpus2, depth2).batch("test", idx, "FLOWD", spans=np.full(len(idx), span))
    for key in FORWARD_KEYS:
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    emb_ok = np.ones((corpus.n, ds.N_ANCHORS), bool)
    j = rows["t"][idx] - fx.DECISIONS[0]
    before = ds3.span_targets(corpus, depth, emb_ok)["r0"][rows["s"][idx], j, k]
    after = ds3.span_targets(corpus2, depth2, emb_ok)["r0"][rows["s"][idx], j, k]
    assert (np.abs(after - before) > 0).all()                   # only the target moved


def test_hidden_span_price_shape_never_reaches_forward_inputs(built):
    """Change the span's SHAPE, not just its level: move only its close and high (bars, minute high/vwap, the
    span's trade aggregate high and vwap) and its aggregate trade ladder; every forward input is unchanged."""
    corpus, depth, b, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    for span in (1, 3):
        ref = b.batch("test", idx, "FLOWD", spans=np.full(len(idx), span))
        corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
        k = ds3.SPANS.index(span)
        for s, t in zip(rows["s"][idx], rows["t"][idx]):
            corpus2.csv[s, t - 1, 3] += 7.5                      # the close moves, the open does not
            corpus2.csv[s, t - 1, 1] += 9.0
            corpus2.scal[s, t - 1, fx.SC["high"]] += 9.0
            corpus2.scal[s, t - 1, fx.SC["vwap"]] += 1.25
            depth2["agg_sp"][s, t - fx.DECISIONS[0], k, 1] += 9.0
            depth2["agg_sp"][s, t - fx.DECISIONS[0], k, 0] += 1.25
            depth2["agg_ladder_sp"][s, t - fx.DECISIONS[0], k] = np.roll(depth2["agg_ladder_sp"][s, t - fx.DECISIONS[0], k], 3, -1)
        got = _rebuild(b, corpus2, depth2).batch("test", idx, "FLOWD", spans=np.full(len(idx), span))
        for key in FORWARD_KEYS:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=f"{span}/{key}")


def test_hidden_span_depth_from_up_and_down_moves_gives_identical_forward_inputs(built):
    from test_chronos2_flow_cause_depth_features import _move, run
    corpus, depth, b, _ = built
    up, down = run(_move(+1), 1000.0), run(_move(-1), 1000.0)
    assert not np.array_equal(up["book_end"][0], down["book_end"][0])      # the raw arrays do differ
    assert not np.array_equal(up["touch"][0], down["touch"][0])
    idx = _pick(b, n=1)
    rows = b.tab.rows["test"]
    s, t = int(rows["s"][idx[0]]), int(rows["t"][idx[0]])
    out = {}
    for name, src in (("up", up), ("down", down)):
        d2 = copy.deepcopy(depth)
        for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            d2[key][s, t - 1] = src[key][0]
        out[name] = _rebuild(b, corpus, d2).batch("test", idx, "FLOWD", spans=np.ones(1, int))
    for key in ("dbin", "drel", "dtouch"):
        np.testing.assert_array_equal(out["up"][key], out["down"][key], err_msg=key)
    for key in ("dbin", "drel", "dtouch"):                     # nothing of the hidden minute's depth
        assert not out["up"][key][0, 63].any(), key


def test_flow_and_scalar_have_no_depth_path_and_share_flowd_tokens(built):
    _, _, b, _ = built
    idx = _pick(b)
    flowd, flow, scalar = (b.batch("test", idx, arm) for arm in ("FLOWD", "FLOW", "SCALAR"))
    for key in ("dbin", "drel", "dtouch", "dbin_r"):
        assert key in flowd and key not in flow and key not in scalar
    for key in ("tok", "lad", "types", "price", "z0", "r0", "tok_r", "rev_y", "path", "zt"):
        np.testing.assert_array_equal(flowd[key], flow[key], err_msg=key)


def test_token_types_are_per_row(built):
    _, _, b, _ = built
    idx = _pick(b, n=4)
    out = b.batch("test", idx, "FLOWD", spans=np.asarray([1, 5, 2, 3]))
    hidden = (out["types"][:, :64] == ds3.TYPE_HIDDEN).sum(1)
    np.testing.assert_array_equal(hidden, [1, 5, 2, 3])
    assert (out["types"][:, 64] == ds3.TYPE_AGG).all()
    np.testing.assert_array_equal(out["tok"][:, :, -2].sum(1), [1, 5, 2, 3])


def test_depth_shuf_takes_donor_depth_and_own_flow_and_shuf_takes_both(built):
    _, _, b, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    spans = np.full(len(idx), 1)
    own = b.batch("test", idx, "FLOWD", spans=spans)
    dsh = b.batch("test", idx, "DEPTH_SHUF", spans=spans)
    shuf = b.batch("test", idx, "SHUF", spans=spans)
    donor, t = rows["donor"][idx], rows["t"][idx]
    for key, arr in zip(("dbin", "drel", "dtouch"), b.depth_inputs(donor, t, spans)):
        np.testing.assert_array_equal(dsh[key], arr)
        np.testing.assert_array_equal(shuf[key], arr)
        assert not np.array_equal(own[key], arr)
    np.testing.assert_array_equal(dsh["tok"], own["tok"])
    np.testing.assert_array_equal(shuf["tok"], b.tokens(donor, t, spans)[0])
    for key in ("price", "z0", "r0", "rev_y", "path"):
        np.testing.assert_array_equal(shuf[key], own[key])       # price and targets stay real


def test_reverse_view_masks_exactly_the_span_minutes(built):
    corpus, depth, b, _ = built
    idx = _pick(b)
    spans = np.asarray([1, 2, 3, 5, 1, 5])
    out = b.batch("test", idx, "FLOWD", spans=spans)
    hidden = ds3.hidden_mask(spans)
    for key in ("tok", "dbin", "drel", "dtouch"):
        np.testing.assert_array_equal(out[f"{key}_r"][~hidden], out[key][~hidden], err_msg=key)
        assert (out[f"{key}_r"][hidden] == 0).all(), key
    assert (out["lad_r"][:, 64] == 0).all() and (out["types_r"][:, 64] == ds3.TYPE_MASKED).all()
    assert ((out["types_r"][:, :64] == ds3.TYPE_MASKED) == hidden).all()
    # bit-identical when everything inside the span (flow, touch, depth, aggregate ladder) changes
    rows = b.tab.rows["test"]
    corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
    for s, t, sp in zip(rows["s"][idx], rows["t"][idx], spans):
        corpus2.scal[s, t - sp:t, :4] *= 1.7
        corpus2.sizes[s, t - sp:t] += 3
        corpus2.touch[s, t - sp:t] += 4
        corpus2.ladder[s, t - sp:t] += 2
        for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            depth2[key][s, t - sp:t] += 5
        depth2["agg_ladder_sp"][s, t - fx.DECISIONS[0]] += 6
    got = _rebuild(b, corpus2, depth2).batch("test", idx, "FLOWD", spans=spans)
    for key in REVERSE_INPUT_KEYS + ("path",):
        np.testing.assert_array_equal(got[key], out[key], err_msg=key)
    assert not np.array_equal(got["rev_y"], out["rev_y"])        # the targets are what changed


def test_span_path_has_no_volume_and_pads_with_a_flag(built):
    corpus, depth, b, _ = built
    idx = _pick(b, n=3)
    rows = b.tab.rows["test"]
    s, t, sig = rows["s"][idx], rows["t"][idx], rows["sigma"][idx]
    spans = np.asarray([1, 3, 5])
    path = ds3.span_path(corpus, s, t, spans, sig).reshape(3, 5, 5)
    np.testing.assert_array_equal(path[:, :, 4], [[1, 0, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    c2 = copy.deepcopy(corpus)
    c2.csv[..., 4] *= 9
    np.testing.assert_array_equal(ds3.span_path(c2, s, t, spans, sig), path.reshape(3, -1))
    np.testing.assert_allclose(path[1, 2, 3], (corpus.csv[s[1], t[1] - 1, 3] - corpus.csv[s[1], t[1] - 4, 3]) / sig[1])


def test_span5_inputs_equal_the_v2_inputs(built):
    """At span 5 the v3 price inputs and FLOW tokens are the v2 ones (same rows)."""
    corpus, depth, b, split = built
    v2, _ = make_builder(corpus)
    rows = b.tab.rows["test"]
    idx = _pick(b)
    s, t = rows["s"][idx], rows["t"][idx]
    sig5 = rows["sigma_sp"][idx, ds3.SPANS.index(5)]
    p3 = ds3.price_inputs3(corpus, depth, s, t, np.full(len(s), 5), sig5)
    p2 = ds.price_inputs(corpus, s, t, sig5)
    keep = np.ones(p2.shape[1], bool)
    keep[1:5] = False                                            # the span geometry: zero by the gate in v3
    np.testing.assert_allclose(p3[:, keep], p2[:, keep])
    assert (p3[:, 1:5] == 0).all() and (p2[:, 1:5] != 0).any()
    v2.tab.norm = b.tab.norm                                     # same train sessions -> same channel stats
    tok2, lad2 = v2.tokens(s, t, arm="FLOW", block="test")
    tok3, lad3, _ = b.tokens(s, t, np.full(len(s), 5))
    np.testing.assert_array_equal(tok3, tok2)
    np.testing.assert_array_equal(lad3[:, :64], lad2[:, :64])
    assert (lad3[:, 64] == 0).all() and lad2[:, 64].any()       # the aggregate ladder: zero by the gate in v3


def test_fitted_quantities_use_training_sessions_only(built):
    corpus, depth, b, split = built
    test_idx = corpus.index_of(split.test + split.validation)
    corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
    corpus2.scal[test_idx] *= 5
    corpus2.sizes[test_idx] += 9
    corpus2.ladder[test_idx] += 9
    corpus2.touch[test_idx] += 9
    corpus2.csv[test_idx] *= 1.01
    for key in ("book_end", "book_rel_end", "flux", "flux_rel", "touch"):
        depth2[key][test_idx] = depth2[key][test_idx] * 3 + 1
    train_idx = corpus.index_of(split.train)
    b2 = ds3.fit_fold3(corpus2, depth2, b.tab.rows, b.tab.donors, train_idx, "t", b.tab.zw)
    assert b2.tab.fitted_sha256() == b.tab.fitted_sha256()
    depth2["flux_rel"][train_idx[0]] += 1                        # and a training session does count
    b3 = ds3.fit_fold3(corpus2, depth2, b.tab.rows, b.tab.donors, train_idx, "t", b.tab.zw)
    assert b3.tab.fitted_sha256() != b.tab.fitted_sha256()


def test_cutpoints_come_from_span1_effort(built):
    _, _, b, _ = built
    a1 = b.tab.rows["train"]["A_sp"][:, 0]
    np.testing.assert_allclose(b.tab.norm.cut_abs_a, np.quantile(np.abs(a1), np.arange(1, 10) / 10))
    np.testing.assert_array_equal(b.tab.rows["test"]["A"], b.tab.rows["test"]["A_sp"][:, 0])


def test_lin_and_lind_inputs(built):
    _, _, b, _ = built
    idx = _pick(b)
    lin = b.batch("test", idx, "LIN")["lin"]
    lind = b.batch("test", idx, "LIND")["lin"]
    zdim = b.tab.zw.shape[-1]
    assert lin.shape[1] == zdim + ds3.PRICE_DIM + ds3.LIN_DIM
    assert lind.shape[1] == lin.shape[1] + ds3.LIND_EXTRA
    np.testing.assert_array_equal(lind[:, :lin.shape[1]], lin)
    with pytest.raises(ValueError):
        b.batch("test", idx, "LIN", spans=np.asarray([1, 5, 1, 1, 1, 1]))
    raw = b.lin_raw(b.tab.rows["test"]["s"][idx], b.tab.rows["test"]["t"][idx], np.ones(len(idx), int),
                    b.tab.rows["test"]["sigma"][idx])
    assert (raw[:, 1:5] == 0).all() and (raw[:, 6:10] == 0).all()   # span 1: four padded minutes


def test_reverse_targets_are_the_span_totals(built):
    corpus, depth, b, _ = built
    idx = _pick(b, n=2)
    rows = b.tab.rows["test"]
    s, t = rows["s"][idx], rows["t"][idx]
    raw = b.rev_raw(s, t, np.asarray([1, 3]))
    sc = corpus.scal
    np.testing.assert_allclose(raw[1, 0], np.log1p(sc[s[1], t[1] - 3:t[1], fx.SC["bv"]].sum()))
    np.testing.assert_allclose(raw[0, 3], np.log1p(depth["flux_rel"][s[0], t[0] - 1, 0].sum()))
    np.testing.assert_allclose(raw[1, 8], depth["book_rel_end"][s[1], t[1] - 1, 1].sum()
                               - depth["book_rel_end"][s[1], t[1] - 4, 1].sum())
    y = b.rev_targets(s, t, np.asarray([1, 3]))
    np.testing.assert_allclose(b.rev_unscale(y[1], 3), raw[1], rtol=1e-5, atol=1e-4)


def test_no_hidden_minute_depth_reaches_any_depth_arm(built):
    """Pins the pre-registered gate's outcome: every depth block of every hidden minute is zero (flux_rel at
    distance >= 1 and the distance-0 channels included); context minutes keep their depth."""
    corpus, depth, b, _ = built
    idx = _pick(b, n=4)
    spans = np.asarray([1, 2, 3, 5])
    hidden = ds3.hidden_mask(spans)
    assert ds3.HIDDEN_DEPTH_KEPT == () and ds3.GATE_RESULT["branch"] == "zero all hidden depth"
    for arm in ("FLOWD", "DEPTH_SHUF", "SHUF"):
        out = b.batch("test", idx, arm, spans=spans)
        for key in ("dbin", "drel", "dtouch"):
            assert (out[key][hidden] == 0).all(), (arm, key)
            assert out[key][~hidden].any(), (arm, key)
    # a hidden-minute change of any depth array moves no input (and does move the reverse target)
    rows = b.tab.rows["test"]
    d2 = copy.deepcopy(depth)
    for s, t, sp in zip(rows["s"][idx], rows["t"][idx], spans):
        for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            d2[key][s, t - sp:t] = d2[key][s, t - sp:t] * 3 + 2
    ref = b.batch("test", idx, "FLOWD", spans=spans)
    got = _rebuild(b, corpus, d2).batch("test", idx, "FLOWD", spans=spans)
    for key in ("dbin", "drel", "dtouch", "tok", "lad", "price"):
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    assert not np.array_equal(got["rev_y"], ref["rev_y"])


def test_parity_baselines_read_only_what_the_forward_view_gives_flowd(built):
    """LIN_OFI_P / LIN_OFI_DEPTH_P: changing everything FLOWD's forward view does not see (the OFI cache, the
    hidden minutes' depth, the span's bars) leaves their inputs unchanged; the paper-OFI reference moves."""
    corpus, depth, b, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    spans = np.full(len(idx), 3)
    ref = {arm: b.batch("test", idx, arm, spans=spans)["lin"]
           for arm in ("LIN_OFI_P", "LIN_OFI_DEPTH_P", "LIN_OFI", "LIN_OFI_DEPTH")}
    flowd = b.batch("test", idx, "FLOWD", spans=spans)
    corpus2, depth2 = copy.deepcopy(corpus), copy.deepcopy(depth)
    depth2["ofi"] = depth2["ofi"] * 3 + 17
    depth2["ad"] = depth2["ad"] * 2
    for s, t in zip(rows["s"][idx], rows["t"][idx]):
        corpus2.csv[s, t - 3:t, :4] += 4.0
        for key in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            depth2[key][s, t - 3:t] = depth2[key][s, t - 3:t] * 3 + 1
    b2 = _rebuild(b, corpus2, depth2)
    got2 = b2.batch("test", idx, "FLOWD", spans=spans)
    for key in ("tok", "lad", "dbin", "drel", "dtouch", "price", "z0"):
        np.testing.assert_array_equal(got2[key], flowd[key], err_msg=key)      # the forward view did not move
    for arm in ("LIN_OFI_P", "LIN_OFI_DEPTH_P"):
        np.testing.assert_array_equal(b2.batch("test", idx, arm, spans=spans)["lin"], ref[arm], err_msg=arm)
    for arm in ("LIN_OFI", "LIN_OFI_DEPTH"):
        assert not np.array_equal(b2.batch("test", idx, arm, spans=spans)["lin"], ref[arm]), arm
    # and the parity terms move with the token inputs they come from (touch sizes, aggressor volumes)
    corpus3 = copy.deepcopy(corpus)
    for s, t in zip(rows["s"][idx], rows["t"][idx]):
        corpus3.touch[s, t - 1, 2] += 50
    b3 = _rebuild(b, corpus3, depth)
    assert not np.array_equal(b3.batch("test", idx, "LIN_OFI_P", spans=spans)["lin"], ref["LIN_OFI_P"])
    assert not np.array_equal(b3.batch("test", idx, "FLOWD", spans=spans)["tok"], flowd["tok"])


def test_ofi_target_and_baseline_terms(built):
    corpus, depth, b, _ = built
    idx = _pick(b, n=2)
    rows = b.tab.rows["test"]
    s, t = rows["s"][idx], rows["t"][idx]
    np.testing.assert_allclose(b.span_ofi(s, t, np.asarray([1, 5])),
                               [depth["ofi"][s[0], t[0] - 1], depth["ofi"][s[1], t[1] - 5:t[1]].sum()])
    np.testing.assert_allclose(b.span_ad(s, t, np.asarray([1, 5]))[1], depth["ad"][s[1], t[1] - 5:t[1]].mean())
    raw = b.rev_raw(s, t, np.asarray([1, 5]))
    assert raw.shape[1] == ds3.N_REV == 10
    np.testing.assert_allclose(raw[:, 9], b.span_ofi(s, t, np.asarray([1, 5])))


def test_impact_curve_rule(built):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
    _, _, b, _ = built
    y = b.tab.rows["test"]["r0_sp"][:, 0]
    rows = b.tab.rows["test"]
    ofi1 = b.span_ofi(rows["s"], rows["t"], np.ones(len(y), np.int64))
    planted = y + 0.002 * ofi1                                  # the realized move carries OFI impact
    rows_r0 = rows["r0_sp"].copy()
    rows["r0_sp"][:, 0] = planted
    try:
        assert evaluate3.impact_curve(b, planted)["outcome"] == "PASS"          # the model is the truth
        assert evaluate3.impact_curve(b, -planted)["outcome"] == "FAIL"         # wrong sign
        assert evaluate3.impact_curve(b, 3 * planted)["outcome"] == "FAIL"      # 3x too steep: |log 3| > log 2
        out = evaluate3.impact_curve(b, 1.5 * planted)
        assert out["outcome"] == "PASS" and abs(out["median_abs_log_ratio"] - np.log(1.5)) < 1e-6
        assert len(out["bins"]) == 5 and len(out["ad_cutpoints_fit"]) == 4
    finally:
        rows["r0_sp"][:] = rows_r0


def test_learned_it_reads_ofi_and_depth_from_z_beyond_the_price_embedding(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
    _, _, b, _ = built
    tr, te = b.tab.rows["train"], b.tab.rows["test"]
    rng = np.random.default_rng(0)
    fit_idx = np.sort(rng.choice(len(tr["s"]), 600, replace=False))
    one = lambda r, i: np.ones(len(i), np.int64)
    tgt = lambda r, i: np.stack([b.span_ofi(r["s"][i], r["t"][i], one(r, i)), b.span_ad(r["s"][i], r["t"][i], one(r, i))], 1)
    ti = np.arange(len(te["s"]))
    (tmp_path / "LIN_seed0").mkdir()
    np.savez(tmp_path / "LIN_seed0" / "pred.npz", rev_price_test=rng.normal(size=(len(ti), 10)).astype(np.float32))
    for informative, outcome in ((True, "PASS"), (False, "FAIL")):
        for k in (0, 1):
            d = tmp_path / f"FLOWD_seed{k}"
            d.mkdir(exist_ok=True)
            # 128 dims like Zw(t) (the control), so the ridges have equal capacity
            z = lambda x: np.concatenate([x / x.std(0) if informative else rng.normal(size=x.shape),
                                          rng.normal(size=(len(x), 126))], 1) + 0.1 * rng.normal(size=(len(x), 128))
            rev = rng.normal(size=(len(ti), 10)).astype(np.float32)
            if informative:
                ofi_true = b.span_ofi(te["s"], te["t"], one(te, ti))
                st = b.tab.rev_stats
                rev[:, 9] = (ofi_true - st["mean"][0][9]) / st["std"][0][9]
            np.savez(d / "pred.npz", fit_index=fit_idx, fit_zf=z(tgt(tr, fit_idx)), test_zf=z(tgt(te, ti)),
                     fit_zr=z(tgt(tr, fit_idx)), test_zr=z(tgt(te, ti)), test_rev=rev)
        out = evaluate3.learned_it(tmp_path, b, {}, [0, 1], draws=200)
        assert set(out) - {"reported", "gating"} == set(evaluate3.LEARNED)
        assert out["gating"] == list(evaluate3.LEARNED)              # contract v3: every item gates
        gating = {k: v for k, v in out.items() if k not in ("reported", "gating")}
        assert {v["outcome"] for v in gating.values()} == {outcome}, {k: (v["outcome"], v["lower"]) for k, v in gating.items()}
        assert {"ofi_from_zrev_vs_Zw(t-1)", "ad_from_zrev_vs_Zw(t-1)"} <= set(out["reported"])
