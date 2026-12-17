"""Contract v3.1 (stage A): the audit pins (z0 = Zw(t-s), sigma's window), the model options (alpha init, the
linear-scale delta channel), the pre-fold smoke gate (fail closed) and the learned-it gating (torch-free)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision3, evaluate3
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import (
    StageA31Hooks, StageA3Hooks, smoke_gate_reasons)
from futures_foundation.finetune.classifiers.chronos2.flow_cause.store import TICK

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3.json"
V31 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_1.json"
OPTIONS_ON = {"alpha_init": 1.0, "token_linear_delta": True}


def _build(corpus, depth, options=None):
    return make_builder3(corpus, depth, options=options)


@pytest.fixture(scope="module")
def built():
    corpus = make_corpus()
    depth = make_depth(corpus)
    plain, split = _build(corpus, depth)
    on, _ = _build(corpus, depth, OPTIONS_ON)
    return corpus, depth, plain, on, split


def _pick(builder, block="test", n=8):
    rows = builder.tab.rows[block]
    return np.linspace(0, len(rows["s"]) - 1, n).astype(int)


# ------------------------------------------------------------------ audit pins
@pytest.mark.parametrize("span", ds3.SPANS)
def test_z0_is_the_embedding_at_the_span_start(built, span):
    """z0 = Zw(t-s) (and dZ = Zw(t) - Zw(t-s)) for every span; Zw(t-1) or Zw(t) would fail (the mutations)."""
    _, _, b, _, _ = built
    idx = _pick(b)
    rows = b.tab.rows["test"]
    s, t = rows["s"][idx], rows["t"][idx]
    batch = b.batch("test", idx, "FLOWD", spans=span)
    start = b.tab.zw[s, t - span - ds3.ANCHOR0]
    np.testing.assert_array_equal(batch["z0"], start)
    np.testing.assert_array_equal(batch["dz"], b.tab.zw[s, t - ds3.ANCHOR0] - start)
    assert not np.allclose(batch["z0"], b.tab.zw[s, t - ds3.ANCHOR0])            # not Zw(t)
    if span > 1:
        assert not np.allclose(batch["z0"], b.tab.zw[s, t - 1 - ds3.ANCHOR0])    # not Zw(t-1)
    lin = b.batch("test", idx, "LIN", spans=span)["lin"]
    np.testing.assert_array_equal(lin[:, :start.shape[1]], start)                 # LIN reads the same anchor


@pytest.mark.parametrize("span", ds3.SPANS)
def test_sigma_is_the_median_range_of_the_64_bars_before_the_span(built, span):
    """sigma_s = median 1-min high-low of the bars with opens t-s-64 .. t-s-1. Ranges grow by minute, so the
    median moves with the window: a window ending at t (reading the hidden span's bars) or at t-1 fails."""
    corpus, depth, _, _, _ = built
    ramp = copy.deepcopy(corpus)
    minute = np.arange(ramp.csv.shape[1])[None, :]
    ramp.csv[..., 1] = ramp.csv[..., 2] + TICK * (1 + minute)
    emb_valid = np.ones((corpus.n, ds.N_ANCHORS), bool)
    sigma = ds3.span_targets(ramp, depth, emb_valid)["sigma"]
    k = ds3.SPANS.index(span)
    for s in (0, 7):
        for j in (0, 50, 200, len(fx_decisions()) - 1):
            t = int(fx_decisions()[j])
            bars = ramp.csv[s, t - span - 64:t - span]
            assert sigma[s, j, k] == pytest.approx(np.median(bars[:, 1] - bars[:, 2]))


def fx_decisions():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.features import DECISIONS
    return DECISIONS


# ------------------------------------------------------------------ v3.1 inputs
def test_v3_tokens_and_fitted_sha_are_unchanged_without_options(built):
    corpus, depth, plain, on, _ = built
    idx = _pick(plain)
    assert plain.model_options is None and not plain.linear_delta and plain.token_dim() == ds3.TOKEN_DIM
    assert plain.batch("test", idx, "FLOWD")["tok"].shape[-1] == ds3.TOKEN_DIM
    again, _ = _build(corpus, depth)
    assert again.tab.fitted_sha256() == plain.tab.fitted_sha256()
    assert on.tab.fitted_sha256() != plain.tab.fitted_sha256()      # options and the delta scale are fitted identity


@pytest.mark.parametrize("arm", ["FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF"])
def test_linear_delta_channel_is_the_minute_delta_over_n_slot(built, arm):
    """One extra channel before the hidden/auction flags, for every flow arm (paired), linear in bv - sv; the
    v2 channels and both flags are the plain builder's."""
    corpus, _, plain, on, _ = built
    idx = _pick(on)
    rows = on.tab.rows["test"]
    a, b = on.batch("test", idx, arm, spans=2), plain.batch("test", idx, arm, spans=2)
    assert a["tok"].shape[-1] == ds3.TOKEN_DIM + 1 == on.token_dim()
    np.testing.assert_array_equal(a["tok"][..., :ds3.TOKEN_DIM - 2], b["tok"][..., :ds3.TOKEN_DIM - 2])
    np.testing.assert_array_equal(a["tok"][..., -2:], b["tok"][..., -2:])          # hidden flag, auction flag
    src = rows["donor"][idx] if arm == "SHUF" else rows["s"][idx]
    minutes = (rows["t"][idx] - ds3.WINDOW)[:, None] + np.arange(ds3.WINDOW)[None, :]
    sc = corpus.scal[src[:, None], minutes]
    want = (sc[..., ds.SC["bv"]] - sc[..., ds.SC["sv"]]) / on.n_slot[minutes] / on.tab.delta_scale
    np.testing.assert_allclose(a["tok"][..., ds3.TOKEN_DIM - 2], want, rtol=1e-5, atol=1e-6)


def test_linear_delta_is_masked_in_the_reverse_view(built):
    _, _, _, on, _ = built
    idx = _pick(on)
    batch = on.batch("test", idx, "FLOWD", spans=3)
    hidden = ds3.hidden_mask(np.full(len(idx), 3))
    assert (batch["tok_r"][hidden] == 0).all()
    assert (batch["tok"][hidden][:, ds3.TOKEN_DIM - 2] != 0).any()                 # the forward view keeps it
    np.testing.assert_array_equal(batch["tok_r"][~hidden], batch["tok"][~hidden])


def test_delta_scale_is_fitted_on_training_rows_only(built):
    corpus, depth, _, on, split = built
    moved = copy.deepcopy(corpus)
    test_s = corpus.index_of(split.test)
    moved.scal[test_s, :, ds.SC["bv"]] *= 7.0                     # test sessions only
    again, _ = _build(moved, depth, OPTIONS_ON)
    assert again.tab.delta_scale == on.tab.delta_scale
    train_s = corpus.index_of(split.train)
    moved.scal[train_s, :, ds.SC["bv"]] *= 7.0
    assert _build(moved, depth, OPTIONS_ON)[0].tab.delta_scale != on.tab.delta_scale


def test_model_options_are_checked_fail_closed():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    assert check_model_options(dict(OPTIONS_ON)) == OPTIONS_ON
    for bad in ({}, {"alpha_init": 1.0}, {**OPTIONS_ON, "extra": 1}, {**OPTIONS_ON, "alpha_init": float("nan")},
                {**OPTIONS_ON, "alpha_init": True}, {**OPTIONS_ON, "token_linear_delta": 1},
                {**OPTIONS_ON, "alpha_init": "1"}):
        with pytest.raises(ValueError):
            check_model_options(bad)


# ------------------------------------------------------------------ the smoke gate
def _power(point=0.01, rank=20.0, ok=True):
    return {"tests": {"LIN": {"point": point}}, "collapse_FLOWD_seed0": {"effective_rank": rank, "ok": ok}}


def test_smoke_gate_passes_only_a_non_negative_skill_with_an_uncollapsed_z():
    c = load_contract(V31)
    assert smoke_gate_reasons(c, _power()) == []
    assert smoke_gate_reasons(c, _power(point=0.0)) == []
    assert any("less of r0_1 than LIN" in r for r in smoke_gate_reasons(c, _power(point=-1e-6)))
    assert any("collapsed" in r for r in smoke_gate_reasons(c, _power(rank=15.99)))
    assert any("collapsed" in r for r in smoke_gate_reasons(c, _power(ok=False)))
    assert len(smoke_gate_reasons(c, _power(point=-0.2, rank=10))) == 2


@pytest.mark.parametrize("power", [
    _power(point=float("nan")), _power(rank=float("nan")), _power(ok=None), _power(ok="True"),
    {"tests": {}}, {"tests": {"LIN": {"point": 0.1}}}, {}, None,
    {"tests": {"LIN": {"point": "x"}}, "collapse_FLOWD_seed0": {"effective_rank": 20.0, "ok": True}},
])
def test_smoke_gate_fails_closed(power):
    assert smoke_gate_reasons(load_contract(V31), power)


@pytest.mark.parametrize("mutate", [
    lambda c: c["decision"].pop("smoke_gate"), lambda c: c["decision"]["smoke_gate"].update(enabled=False),
    lambda c: c["decision"]["smoke_gate"].pop("enabled"), lambda c: c["evaluation"]["collapse"].pop("effective_rank_min"),
])
def test_smoke_gate_contract_keys_are_required(mutate):
    c = copy.deepcopy(load_contract(V31))
    mutate(c)
    assert smoke_gate_reasons(c, _power())


def test_v3_has_no_smoke_gate_and_v31_hooks_are_selected():
    from futures_foundation.orchestration.flow_cause_cli import hooks_for
    assert not hasattr(StageA3Hooks, "smoke_gate")
    assert isinstance(hooks_for("A", "v3_1"), StageA31Hooks) and type(hooks_for("A", "v3")) is StageA3Hooks


def test_v31_builder_refuses_a_contract_without_its_keys():
    c = copy.deepcopy(load_contract(V31))
    c["model"].pop("options")
    with pytest.raises(RuntimeError):
        StageA31Hooks.builder(None, c, "0", None)


def _runner(tmp_path, name="v31"):
    from futures_foundation.orchestration.flow_cause import Paths, Runner
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    runner = Runner(paths, name, device="cpu", contract_versions={"A": "v3_1"})
    runner.preflight = lambda contract: {}
    runner.ensure_features = lambda contract: None
    runner.sessions = lambda contract: {}
    runner.ensure_price_cache = lambda contract: None
    runner.check_code = lambda: None
    runner.smoke = lambda contract, stage_dir, hooks: {"budget": {}, "span_weights": {}, "quick": False}
    return runner


@pytest.mark.parametrize("smoke_only", [True, False])
def test_a_failed_smoke_gate_stops_before_any_fold_and_stays_stopped(tmp_path, monkeypatch, smoke_only):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path)
    runner.power = lambda contract, stage_dir, budget, hooks: _power(point=-0.05, rank=12.0)
    folds = []
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: folds.append(a) or {"outcome": "PASS", "reasons": []})
    assert runner.run_stage("A", StageA31Hooks(), smoke_only=smoke_only) == "STOP"
    assert folds == [] and runner.done("A/pre_fold_stop")["outcome"] == "STOP"
    summary = json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())
    assert any("smoke gate" in r for r in summary["reasons"])
    runner.power = lambda *a: _power()                           # a resume never gets past it
    assert runner.run_stage("A", StageA31Hooks()) == "STOP" and folds == []


def test_a_passed_smoke_gate_lets_the_folds_run(tmp_path, monkeypatch):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path)
    runner.power = lambda contract, stage_dir, budget, hooks: _power() | {"underpowered": []}
    assert runner.run_stage("A", StageA31Hooks(), smoke_only=True) == "SMOKE_OK"
    folds = []
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: folds.append(a[2]) or {"outcome": "STOP", "reasons": ["x"]})
    assert runner.run_stage("A", StageA31Hooks()) == "STOP" and folds == ["0"]


# ------------------------------------------------------------------ learned-it gating and the contract
def test_learned_gating_by_contract():
    assert evaluate3.learned_gating(load_contract(V3)) == evaluate3.LEARNED
    assert evaluate3.learned_gating(load_contract(V31)) == ("ofi_from_zf", "reverse_head_ofi")
    c = copy.deepcopy(load_contract(V31))
    c["evaluation"]["learned_it"]["ad_from_zf"] = "off"
    with pytest.raises(ValueError):
        evaluate3.learned_gating(c)


def _passing_metrics():
    from test_chronos2_flow_cause_v3_rules import GOOD, REPORTS, _contract, loss_fixture, metrics_from
    m = metrics_from(loss_fixture(1, GOOD), _contract())
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "PASS"
    return m, REPORTS


def test_ad_from_zf_gates_under_v3_and_is_reported_only_under_v31():
    m, reports = _passing_metrics()
    m["learned_it"]["ad_from_zf"]["outcome"] = "FAIL"
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "FAIL"              # v3 metrics: no gating key
    m["contract_version"], m["learned_it"]["gating"] = "v3.1", list(evaluate3.LEARNED_V31)
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "PASS"
    m["learned_it"]["ofi_from_zf"]["outcome"] = "FAIL"
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "FAIL"              # the rest still gate


@pytest.mark.parametrize("gating", [[], ["ofi_from_zf"], ["reverse_head_ofi"], ["ofi_from_zf", "bogus"]])
def test_an_unknown_learned_gating_set_is_stop(gating):
    m, reports = _passing_metrics()
    m["learned_it"]["gating"] = gating
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "STOP"


def test_v31_changes_only_the_recorded_training_and_model_keys():
    """No pass rule weakened: every evaluation and decision key equals v3's, except the ad_from_zf mode (reported:
    a vacuous item) and the added smoke gate (stricter); observation, data, splits and arms are v3's."""
    v3, v31 = load_contract(V3), load_contract(V31)
    assert v31["name"] == "chronos2_flow_cause_stage_a_v3_1" and v31["status"] == "frozen"
    for key in ("observation", "data", "splits", "arms", "universe", "parent", "features"):
        assert v31[key] == v3[key], key
    ev = copy.deepcopy(v31["evaluation"])
    assert ev["learned_it"].pop("ad_from_zf") == "reported"
    assert ev == v3["evaluation"]
    dec = copy.deepcopy(v31["decision"])
    gate = dec.pop("smoke_gate")
    assert gate["enabled"] is True
    assert dec == v3["decision"]
    assert set(v31["model"]["options"]) == {"alpha_init", "token_linear_delta"}
    assert v31["objective"]["quantiles"] == v3["objective"]["quantiles"]
    assert v31["training"]["seeds"] == v3["training"]["seeds"]
    assert v31["training"]["fail_fast"] == v3["training"]["fail_fast"]
    assert v31["training"]["span_weights"] == v3["training"]["span_weights"]


FROZEN_OPTIONS = {"alpha_init": 1.0, "token_linear_delta": True}
FROZEN_WEIGHTS_CHANGED = {"vicreg_var": 0.3, "vicreg_cov": 0.03}


def test_v31_frozen_values_are_pinned():
    """The chosen configuration (docs, v3.1 attempts): options and every objective weight, each change with its
    reason; weights not listed here are v3's."""
    v3, v31 = load_contract(V3), load_contract(V31)
    assert v31["model"]["options"] == FROZEN_OPTIONS
    assert v31["objective"]["weights"] == v3["objective"]["weights"] | FROZEN_WEIGHTS_CHANGED
    for key in ("batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "budget_hours_per_run",
                "steps_per_epoch_bounds", "val_rows", "readout_rows", "val_fraction", "selection"):
        assert v31["training"][key] == v3["training"][key], key
    changes = v31["v31_changes"]
    assert changes and all({"change", "reason"} <= set(c) for c in changes)
    assert v31["decision"]["smoke_gate"]["rule"] and v31["decision"]["smoke_gate"]["disclosure"]


@pytest.mark.parametrize("name", [
    "test_token_minute_k_is_minute_t_minus_64_plus_k", "test_no_lookahead_minutes_at_or_after_t_never_reach_a_row",
    "test_hidden_span_price_never_reaches_forward_inputs", "test_hidden_span_price_shape_never_reaches_forward_inputs",
    "test_hidden_span_depth_from_up_and_down_moves_gives_identical_forward_inputs",
    "test_reverse_view_masks_exactly_the_span_minutes", "test_no_hidden_minute_depth_reaches_any_depth_arm",
    "test_parity_baselines_read_only_what_the_forward_view_gives_flowd",
])
def test_v3_leak_and_lookahead_tests_hold_with_the_v31_options(built, name):
    """The v3 leak, lookahead and masking tests, rerun on a builder with the delta channel on."""
    import test_chronos2_flow_cause_v3_data as v3data
    corpus, depth, _, on, split = built
    getattr(v3data, name)((corpus, depth, on, split))


@pytest.mark.parametrize("version,gating", [("v3", evaluate3.LEARNED_V31), ("v3.1", evaluate3.LEARNED),
                                            ("v4", evaluate3.LEARNED_V31)])
def test_a_gating_set_from_another_contract_is_stop(version, gating):
    """Review: a v3 run's metrics cannot carry the v3.1 (shorter) gating set, nor the reverse."""
    m, reports = _passing_metrics()
    m["contract_version"], m["learned_it"]["gating"] = version, list(gating)
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "STOP"


def test_a_zero_median_slot_never_gives_an_infinite_delta(built):
    corpus, _, _, on, _ = built
    b = ds3.Builder3(corpus, on.d, on.tab)
    b.n_slot = b.n_slot.copy()
    b.n_slot[:] = 0.0
    assert np.isfinite(b.batch("test", _pick(b), "FLOWD")["tok"]).all()
