"""Stage C v3 (flow + depth history -> the later move): rows, targets, inputs, the leak rule, fitted scales, pressure
states and the pre-registered pre-check (torch-free; synthetic data only)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal3 as tc


@pytest.fixture(scope="module")
def built():
    corpus = make_corpus()
    depth = make_depth(corpus)
    base, split = make_builder3(corpus, depth)
    emb_valid = np.ones((corpus.n, 391), bool)
    rows, donors = tc.build_rows_c3(corpus, depth, split, emb_valid=emb_valid, l2_gap_days=set(), eval_stride=7)
    return corpus, depth, base, split, tc.fit_fold_c3(base, rows, donors)


def test_rows_targets_are_the_later_closes_in_the_pressure_frame(built):
    corpus, _, _, _, b = built
    r = b.tab.rows["test"]
    assert r["t"].min() >= tc.T_FIRST and r["t"].max() <= tc.T_LAST and r["t"].max() + 30 - 1 < corpus.csv.shape[1]
    assert set(np.unique(r["side"])) <= {-1.0, 1.0} and np.all(r["donor"] != r["s"])
    k = np.arange(0, len(r["s"]), 97)
    s, t = r["s"][k], r["t"][k]
    minutes = (t - 60)[:, None] + np.arange(60)[None, :]
    delta = (corpus.scal[s[:, None], minutes, 0] - corpus.scal[s[:, None], minutes, 1]).sum(1)
    assert np.array_equal(np.sign(delta), r["side"][k])
    # sigma: the median 1-min range of the 64 bars before t (bars with varying ranges, so a shifted window shows)
    _, depth, _, split, _ = built
    cv = copy.deepcopy(corpus)
    cv.csv[..., 1] += np.random.default_rng(2).gamma(2.0, 3.0, cv.csv.shape[:2])
    rv = tc.build_rows_c3(cv, depth, split, emb_valid=np.ones((cv.n, 391), bool), l2_gap_days=set(), eval_stride=7)[0]["test"]
    kk = np.arange(0, len(rv["s"]), 97)
    bars = (rv["t"][kk] - 64)[:, None] + np.arange(64)[None, :]
    want = np.median(cv.csv[rv["s"][kk][:, None], bars, 1] - cv.csv[rv["s"][kk][:, None], bars, 2], 1)
    assert np.allclose(rv["sigma"][kk], want)
    for i, h in enumerate(tc.HORIZONS):
        move = (corpus.csv[s, t + h - 1, 3] - corpus.csv[s, t - 1, 3]) / r["sigma"][k]
        assert np.allclose(r["y"][k, i], r["side"][k] * move, atol=1e-5)
        assert np.allclose(r["y"][k, 4 + i], np.abs(move), atol=1e-5)
    assert tc.TARGETS[tc.PRIMARY[0]] == "d15" and tc.TARGETS[tc.PRIMARY[1]] == "m15"


def test_arm_inputs_and_shapes(built):
    *_, b = built
    idx = np.arange(5)
    batches = {arm: b.batch("test", idx, arm) for arm in tc.ARMS_C3}
    for arm, x in batches.items():
        assert np.array_equal(x["price"], batches["PRICE-history"]["price"]) and x["price"].shape[1] == tc.PRICE_C_DIM
        assert np.array_equal(x["z0"], batches["PRICE-history"]["z0"]) and np.array_equal(x["side"], batches["LIN-history"]["side"])
    assert set(batches["PRICE-history"]) == {"z0", "price", "side", "y"}                 # no flow at all
    assert "tok" in batches["FLOW-history"] and "dbin" not in batches["FLOW-history"]
    tok, lad, types = (batches["FLOWD-history"][k] for k in ("tok", "lad", "types"))
    assert tok.shape[1] == 60 and lad.shape[1] == 61 and types.shape[1] == 61
    assert (types[:, :60] == ds3.TYPE_CONTEXT).all() and (types[:, 60] == ds3.TYPE_AGG).all()
    assert (tok[..., -2] == 0).all() and (lad[:, 60] == 0).all()                         # no hidden flag, empty agg slot
    assert batches["FLOWD-history"]["dbin"].shape[1] == 60
    swap = b.batch("test", idx, "FLOWD-history", depth_from="donor")
    assert np.array_equal(swap["dbin"], batches["DEPTH_SHUF-history"]["dbin"])          # the swap = the donor's depth
    assert np.array_equal(swap["tok"], batches["FLOWD-history"]["tok"])
    assert not np.array_equal(batches["SHUF-history"]["tok"], batches["FLOWD-history"]["tok"])
    assert batches["LIN-history"]["lin"].shape[1] == batches["LIN-history"]["z0"].shape[1] + tc.PRICE_C_DIM + tc.LIN_C_DIM


def test_no_input_reads_minute_t_or_later(built):
    """Leak rule: perturbing every flow, depth, ladder, size and bar value at minutes >= t (own session and donor)
    leaves every arm's inputs unchanged; only the targets move."""
    corpus, depth, base, _, b = built
    r = b.tab.rows["test"]
    i = 3
    s, t, donor = r["s"][i], r["t"][i], r["donor"][i]
    c2, d2 = copy.deepcopy(corpus), {k: v.copy() for k, v in depth.items()}
    rng = np.random.default_rng(9)
    for ses in (s, donor):
        for arr in (c2.scal, c2.sizes, c2.ladder, c2.touch, c2.csv):
            arr[ses, t:] = arr[ses, t:] + rng.integers(1, 5, arr[ses, t:].shape)
        for k in ("book_end", "obs_end", "book_rel_end", "flux", "flux_rel", "touch"):
            d2[k][ses, t:] = d2[k][ses, t:] + 3
    base2 = copy.copy(base)
    base2.c, base2.d = c2, d2
    b2 = tc.BuilderC3(base2, b.tab)
    for arm in tc.ARMS_C3:
        x1, x2 = b.batch("test", np.array([i]), arm), b2.batch("test", np.array([i]), arm)
        for key in x1:
            if key != "y":
                assert np.array_equal(x1[key], x2[key]), (arm, key)
    f1, f2 = b.pressure("test", np.array([i])), b2.pressure("test", np.array([i]))
    assert all(np.array_equal(f1[k], f2[k]) for k in f1)
    # the row quantities are rebuilt on the perturbed corpus: the side and sigma of the row are unchanged
    _, _, _, split, _ = built
    rows2, _ = tc.build_rows_c3(c2, d2, split, emb_valid=np.ones((corpus.n, 391), bool), l2_gap_days=set(), eval_stride=7)
    r2 = rows2["test"]
    j = np.flatnonzero((r2["s"] == s) & (r2["t"] == t))
    assert len(j) == 1 and r2["side"][j[0]] == r["side"][i] and r2["sigma"][j[0]] == r["sigma"][i]
    assert r2["side_size"][j[0]] == r["side_size"][i]


def test_scales_and_thresholds_come_from_training_rows_only(built):
    corpus, depth, base, split, b = built
    test_sessions = corpus.index_of(split.test)
    c2 = copy.deepcopy(corpus)
    c2.scal[test_sessions] *= 1.7
    c2.csv[test_sessions] += 50.0
    base2 = copy.copy(base)
    base2.c = c2
    b2 = tc.fit_fold_c3(base2, b.tab.rows, b.tab.donors)
    assert b2.tab.price_stats == b.tab.price_stats and b2.tab.lin_stats == b.tab.lin_stats
    assert b2.tab.pressure_thresholds == b.tab.pressure_thresholds
    assert b.tab.fitted_sha256() == b2.tab.fitted_sha256()


def test_pressure_states_are_buildup_exhaustion_or_neutral(built):
    *_, b = built
    thr = b.tab.pressure_thresholds
    feat = {"aggression_trend": np.array([thr["aggression_hi"] + 1, thr["aggression_hi"] + 1,
                                          thr["aggression_lo"] - 1, thr["aggression_lo"] - 1, 0.0]),
            "consumption_late": np.array([5.0, -5.0, 0.0, 0.0, 0.0]),
            "refill_trend": np.array([0.0, 0.0, thr["refill_hi"] + 1, thr["refill_hi"] - 1, 0.0])}
    states = tc.pressure_state(feat, thr)
    assert states[:4].tolist() == ["buildup", "neutral", "exhaustion", "neutral"]
    real = tc.pressure_state(b.pressure("test"), thr)
    assert set(np.unique(real)) <= {"buildup", "exhaustion", "neutral"}


def test_the_pre_check_decision_both_branches_and_fail_closed():
    yes = {1: {"lower": 0.01}, 5: {"lower": -0.01}, 15: {"lower": 0.02}, 30: {"lower": -0.1}}
    out = tc.stage_a_carries_forward(yes)
    assert out["stage_a_carries_forward"] is True and out["action"].startswith("skip Stage C by default")
    for no in ({1: {"lower": 0.01}, 5: {"lower": 0.01}, 15: {"lower": -0.001}, 30: {"lower": 0.3}},   # h15 fails
               {1: {"lower": -0.01}, 5: {"lower": 0.0}, 15: {"lower": 0.05}, 30: {"lower": -0.1}},   # h15 alone
               {15: {"lower": 0.05}, 5: {"lower": float("nan")}, 1: {"lower": True}},                  # malformed
               {}):
        out = tc.stage_a_carries_forward(no)
        assert out["stage_a_carries_forward"] is False and out["action"].startswith("run Stage C")


# ------------------------------------------------------------------ metrics, decision, fail-fast (synthetic predictions)
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract  # noqa: E402
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import QUANTILES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C3 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_c_v3.json"
torch_only = pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1")


def _quantiles(y, noise, rng):
    """Quantile predictions around ``y + noise`` (a better arm has less noise)."""
    z = np.asarray(QUANTILES)
    centre = y + rng.normal(0, noise, y.shape)
    return (centre[..., None] + (z - 0.5)[None, None, :]).astype(np.float32)


def _write(fold_dir, arm, seed, **arrays):
    d = fold_dir / f"{arm}_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "pred.npz", **arrays)


def _fold(tmp_path, b, *, flowd=0.2, price=0.6, lin=0.25, swap=0.5, seeds=(0, 1, 2), zf_rank=40):
    rng = np.random.default_rng(3)
    y = b.tab.rows["test"]["y"]
    n = len(y)
    for k in seeds:
        _write(tmp_path, "FLOWD-history", k, test_q=_quantiles(y, flowd, rng), test_q_swap=_quantiles(y, swap, rng),
               test_zf=rng.normal(size=(n, zf_rank)).astype(np.float32))
        _write(tmp_path, "PRICE-history", k, test_q=_quantiles(y, price, rng))
        _write(tmp_path, "FLOW-history", k, test_q=_quantiles(y, 0.3, rng))
    _write(tmp_path, "LIN-history", 0, test_q=_quantiles(y, lin, rng))
    for arm in ("DEPTH_SHUF-history", "SHUF-history"):
        _write(tmp_path, arm, 0, test_q=_quantiles(y, 0.5, rng))
    return tmp_path


def _contract():
    c = copy.deepcopy(load_contract(C3))
    c["evaluation"]["bootstrap_draws"] = 200
    return c


def _reports(seeds=(0, 1, 2), n5=False, converged=True):
    out = {"LIN-history_seed0": {"converged": converged}}
    out |= {f"FLOWD-history_seed{k}": {"representation_not_improved": n5} for k in seeds}
    return out


def test_a_flow_model_that_beats_price_on_both_sides_passes(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3, stage_c3_fold
    *_, b = built
    m = fold_metrics_c3(_fold(tmp_path, b), b, _contract())
    assert m["over_price"]["lower"] > 0 and m["depth_swap"]["all_seeds_positive"] and set(m["sides"]) == {
        "long_pressure", "short_pressure"}
    assert set(m["horizons"]) == set(tc.TARGETS) and m["reported"]["FLOW-history"] is not None
    d = stage_c3_fold(m, _reports())
    assert d["outcome"] == "PASS", d
    assert stage_c3_fold(m, _reports(n5=True))["outcome"] == "STOP"
    assert stage_c3_fold(m, _reports(converged=False))["outcome"] == "STOP"
    assert stage_c3_fold(m, {})["outcome"] == "STOP"                          # missing reports: fail closed


def test_non_inferiority_to_price_is_not_enough(built, tmp_path):
    """Equal to PRICE-history (a model that only learned price's volatility): superiority fails."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3, stage_c3_fold
    *_, b = built
    m = fold_metrics_c3(_fold(tmp_path, b, flowd=0.4, price=0.4, lin=0.6), b, _contract())
    d = stage_c3_fold(m, _reports())
    assert d["outcome"] == "FAIL" and any("not superior to PRICE-history" in r for r in d["reasons"])


def test_one_sided_skill_and_a_dead_swap_fail(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3, stage_c3_fold
    *_, b = built
    m = fold_metrics_c3(_fold(tmp_path / "s", b, swap=0.2), b, _contract())
    d = stage_c3_fold(m, _reports())
    assert d["outcome"] == "FAIL" and any("depth swap fails" in r for r in d["reasons"])
    m = fold_metrics_c3(_fold(tmp_path / "o", b), b, _contract())
    m["sides"]["short_pressure"]["point"] = -0.01
    assert any(r.startswith("one-sided: short_pressure") for r in stage_c3_fold(m, _reports())["reasons"])
    m["months_vs_lin"][0]["upper"] = -0.01
    assert any("loses to LIN-history in month" in r for r in stage_c3_fold(m, _reports())["reasons"])


def test_fail_fast_plan_and_stops(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast_c3 as ffc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import StageC3Hooks
    *_, b = built
    c = _contract()
    plan = ffc.plan(c, StageC3Hooks())
    assert plan[0] == ("LIN-history", 0) and ("SHUF-history", 0) in plan and ("SHUF-history", 1) not in plan
    assert [p for p in plan if p[0] == "PRICE-history"] == [("PRICE-history", k) for k in (0, 1, 2)]
    assert plan.index(("FLOWD-history", 1)) < plan.index(("PRICE-history", 1))
    good = _fold(tmp_path / "g", b)
    assert ffc.after_run(c, StageC3Hooks(), good, b, "PRICE-history", 0)[0] == []
    assert ffc.after_run(c, StageC3Hooks(), good, b, "FLOWD-history", 0)[0] == []
    bad = _fold(tmp_path / "b", b, flowd=0.6, price=0.2, swap=0.1)
    assert ffc.after_run(c, StageC3Hooks(), bad, b, "PRICE-history", 0)[0][0].startswith("fail-fast")
    assert any("depth swap" in r for r in ffc.after_run(c, StageC3Hooks(), bad, b, "FLOWD-history", 0)[0])
    c["training"]["fail_fast"]["secondary_seeds"] = [0, 1]
    with pytest.raises(RuntimeError):
        ffc.plan(c, StageC3Hooks())


# ------------------------------------------------------------------ contract, hooks, CLI wiring
def test_the_contract_pins_the_rule_and_refuses_a_placeholder_parent():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import PLACEHOLDER, check_parent
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import fold_plan_v32
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import check_stability
    c = load_contract(C3)
    parent = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json")
    assert c["decision"]["fold_pass_numbers"] == {"ni_margin_lin": 0.005, "swap_sesoi": 0.005}
    assert "lower bound > 0 and every seed positive (superiority" in c["decision"]["fold_pass"]
    assert fold_plan_v32(c) == (("A", "B"), ("0",)) and check_stability(c["training"])
    assert c["splits"] == parent["splits"] and c["training"]["max_epochs"] == parent["training"]["max_epochs"]
    pending = copy.deepcopy(c)
    pending["parent_stage_a"]["contract_sha256"] = PLACEHOLDER
    with pytest.raises(RuntimeError, match="not set"):
        check_parent(pending, parent)
    ok = copy.deepcopy(c)
    ok["parent_stage_a"]["contract_sha256"] = parent["_sha256"]
    check_parent(ok, parent)
    other = copy.deepcopy(parent)
    other["_sha256"] = "f" * 64
    with pytest.raises(RuntimeError, match="not the recorded parent"):
        check_parent(ok, other)
    pre = c["pre_check"]
    assert "stage_a_carries_forward" in pre["output"] and pre["decision"].startswith("false -> run Stage C")


def test_smoke_gate_and_hooks_wiring():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import StageC3Hooks, smoke_gate_reasons_c3
    from futures_foundation.orchestration.flow_cause_cli import hooks_for
    good = {"collapse_FLOWD_seed0": {"ok": True}, "depth_swap": {"point": 0.02},
            "tests": {"PRICE-history": {"point": 0.03}}}
    assert smoke_gate_reasons_c3(good) == []
    for key, val in (("depth_swap", {"point": 0.0}), ("depth_swap", {"point": float("nan")}),
                     ("collapse_FLOWD_seed0", {"ok": False}), ("tests", {"PRICE-history": {"point": -0.1}})):
        assert smoke_gate_reasons_c3(good | {key: val}), key
    assert smoke_gate_reasons_c3({})
    h = hooks_for("C", "v3")
    assert isinstance(h, StageC3Hooks) and h.exports is False and h.timing_arm == "FLOWD-history"
    assert h.deterministic("LIN-history") and not h.deterministic("PRICE-history")
    with pytest.raises(ValueError):
        hooks_for("C", "v4")


def test_the_cli_accepts_stage_c_v3_only_with_the_v32_parent():
    import subprocess
    import sys
    script = ROOT / "scripts/chronos/chronos2_ssl_flow_cause.py"
    for extra in (["run", "--stage", "C", "--stage-c-version", "v3"],                         # no v3_2 parent
                  ["run", "--stage", "A", "--contract-version", "v3_2", "--stage-c-version", "v3"],
                  ["run-all", "--contract-version", "v3_2", "--stage-c-version", "v3"]):
        out = subprocess.run([sys.executable, str(script), *extra, "--run-id", "x", "--work-dir", "/nonexistent-c3"],
                             capture_output=True, text=True)
        assert out.returncode == 4 and "REFUSED" in out.stdout, extra
    text = script.read_text()
    assert 'hooks_for(args.stage, c_version if stage_c3 else version)' in text
    flow = (ROOT / "futures_foundation/orchestration/flow_cause.py").read_text()
    assert 'if getattr(hooks, "exports", True) is False:' in flow


# ------------------------------------------------------------------ the pre-check statistic and the reports
def test_precheck_skills_see_an_informative_embedding_only():
    rng = np.random.default_rng(0)
    n = 3000
    base = rng.normal(size=(n, 4))
    signal = rng.normal(size=(n, 1))
    y = np.zeros((n, tc.N_T))
    for h in tc.HORIZONS:
        y[:, tc.TARGETS.index(f"m{h}")] = base[:, 0] + 2.0 * signal[:, 0] + rng.normal(0, 0.5, n)
    days = np.repeat(np.arange(n // 50), 50).astype(str)
    fit = {"base": base[:2000], "zf": signal[:2000], "y": y[:2000]}
    test = {"base": base[2000:], "zf": signal[2000:], "y": y[2000:]}
    sk = tc.precheck_skills(fit, test, days[2000:], draws=200)
    assert all(sk[h]["lower"] > 0.3 for h in tc.HORIZONS) and tc.stage_a_carries_forward(sk)["stage_a_carries_forward"]
    noise = {"base": base[:2000], "zf": rng.normal(size=(2000, 1)), "y": y[:2000]}
    sk0 = tc.precheck_skills(noise, {**test, "zf": rng.normal(size=(1000, 1))}, days[2000:], draws=200)
    assert not tc.stage_a_carries_forward(sk0)["stage_a_carries_forward"]


def test_reports_calibration_by_state_and_curves(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_temporal3 as rt
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3, stage_c3_fold
    *_, b = built
    fold = _fold(tmp_path, b)
    c = _contract()
    m = fold_metrics_c3(fold, b, c)
    d = stage_c3_fold(m, _reports())
    rep = rt.build_report_c3(fold, b, c, m, d)
    l2 = rep["layer2"]
    assert set(l2["calibration_by_state"]) == {"all", "long_pressure", "short_pressure"}
    assert set(l2["calibration_by_state"]["all"]) == set(rt.STATES)
    cal = [v["15"] for v in l2["calibration_by_state"]["all"].values() if v["15"].get("n")]
    assert cal and all(0 <= x["coverage_10_90"] <= 1 for x in cal)
    assert len(l2["buildup_displacement"]["by_side"]["long_pressure"]) == 5
    assert json.loads((fold / "report.json").read_text())["layer2"]["version"] == "c3"
    md = rt.markdown_c3("A", m, d, rep)
    assert "over PRICE-history" in md and "calibration m_15" in md
    y = np.array([[0.0] * 8, [1.0] * 8])
    q = np.repeat(np.linspace(-1, 2, len(QUANTILES))[None, None, :], 2, 0).repeat(8, 1)
    out = rt.calibration(q, y, np.array([True, True]))
    assert out["15"]["n"] == 2 and 0 <= out["15"]["below_median"] <= 1


# ------------------------------------------------------------------ the model family through the generic loop (torch)
def _fake_family(token_dim):
    import torch
    import torch.nn as nn
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal_model3 import HistoryModel3, StageC3Family

    class FakeEncoder(nn.Module):
        """Stands in for stage A's FlowEncoder3 (no snapshot): z_f from the history tokens (+ depth)."""
        z_dim = 16

        def __init__(self, token_dim, depth):
            super().__init__()
            self.token_dim, self.depth = token_dim, depth
            self.backbone = nn.Identity()           # the loop keeps the frozen backbone in eval mode
            self.tok = nn.Linear(token_dim, 16)
            if depth:
                self.dep = nn.Linear(1, 16)

        def forward(self, tok, lad, types=None, dbin=None, drel=None, dtouch=None):
            z = self.tok(tok.mean(1))
            if self.depth and dbin is not None:
                z = z + self.dep(dbin.mean((1, 2, 3))[:, None])
            return z

        def flow_state(self):
            return {k: v.detach().clone() for k, v in self.state_dict().items()}

        def load_flow_state(self, state):
            self.load_state_dict(state)

    class Fam(StageC3Family):
        @staticmethod
        def build(arm, backbone_factory, device, options=None):
            torch.manual_seed(0)
            enc = FakeEncoder(token_dim, arm in tc.DEPTH_ARMS_C3) if arm in tc.F_ARMS_C3 else None
            return HistoryModel3(arm, enc, z_dim=8)
    return Fam


@torch_only
def test_the_family_trains_scores_swaps_and_decides_through_the_generic_loop(built, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import load_preds
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3, stage_c3_fold
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import carry
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    *_, b = built
    c = _contract()
    budget = carry({"batch_size": 16, "learning_rate": 1e-3, "weight_decay": 0.0, "max_epochs": 2, "patience": 8,
                    "steps_per_epoch": 3, "val_rows": 50, "readout_rows": 60, "curve_rows": 40}, c["training"],
                   required=True)
    fam = _fake_family(b.base.token_dim())
    reports = {}
    for arm, seed in [("LIN-history", 0)] + [(a, k) for k in (0, 1, 2) for a in ("FLOWD-history", "PRICE-history")]:
        reports[f"{arm}_seed{seed}"] = train_arm(arm=arm, seed=seed, builder=b, out_dir=tmp_path / f"{arm}_seed{seed}",
                                                 budget=budget, weights=c["objective"]["weights"], device="cpu",
                                                 identity="t", family=fam, log=lambda *_: None)
    n = len(b.tab.rows["test"]["s"])
    p = load_preds(tmp_path, "FLOWD-history", [0])[0]
    assert p["test_q"].shape == (n, tc.N_T, 13) and p["test_q_swap"].shape == p["test_q"].shape
    assert not np.array_equal(p["test_q_swap"], p["test_q"]) and p["test_zf"].shape == (n, 16)
    assert "test_q_swap" not in load_preds(tmp_path, "PRICE-history", [0])[0]
    assert reports["FLOWD-history_seed0"]["epochs_run"] == 2 and "readout_val_mse_best" in reports["FLOWD-history_seed0"]
    c["evaluation"]["collapse"]["effective_rank_min"] = 1
    m = fold_metrics_c3(tmp_path, b, c)
    assert m["reported"]["FLOW-history"] is None and stage_c3_fold(m, reports)["outcome"] in ("PASS", "FAIL", "STOP")


@torch_only
def test_the_real_encoder_warm_starts_from_stage_a_and_reads_60_tokens():
    """Stage A's FLOWD / FLOW encoder state loads into the stage C model of the same arm, and the encoder runs on the
    60-token history (needs the pinned snapshot and the Mask parent, as the v3 pipeline tests)."""
    import torch
    from test_chronos2_flow_cause_v3_pipeline import SNAP, _factory
    if not (SNAP / "model.safetensors").is_file():
        pytest.skip("pinned base snapshot not available")
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import build_model3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal_model3 import build_history_model
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import to_device
    opts = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json")["model"]["options"]
    corpus = make_corpus()
    depth = make_depth(corpus)
    base, split = make_builder3(corpus, depth, options=opts)
    base.tab.zw = np.concatenate([base.tab.zw, np.zeros(base.tab.zw.shape[:2] + (120,), np.float32)], -1)   # whiten 128
    rows, donors = tc.build_rows_c3(corpus, depth, split, emb_valid=np.ones((corpus.n, 391), bool),
                                    l2_gap_days=set(), eval_stride=7)
    b = tc.fit_fold_c3(base, rows, donors)
    factory = _factory()
    for a_arm, c_arm in (("FLOWD", "FLOWD-history"), ("FLOW", "FLOW-history")):
        torch.manual_seed(1)
        state = build_model3(a_arm, factory, "cpu", opts).encoder.flow_state()
        c = build_history_model(c_arm, factory, "cpu", opts)
        c.encoder.load_flow_state(state)
        assert all(torch.equal(state[k], v) for k, v in c.encoder.flow_state().items())
        q, _, zf = c(to_device(b.batch("test", np.arange(4), c_arm), "cpu"))
        assert q.shape == (4, tc.N_T, 13) and zf.shape == (4, c.encoder.z_dim) and torch.isfinite(q).all()


# ------------------------------------------------------------------ the decision, one rule at a time (review round 1)
def _passing_metrics():
    ok = {"point": 0.05, "lower": 0.02, "upper": 0.08, "per_seed": [0.05, 0.04, 0.06], "all_seeds_positive": True}
    return {"rule": {"ni_margin_lin": 0.005, "swap_sesoi": 0.005}, "seeds": [0, 1, 2],
            "over_price": dict(ok), "over_lin": {**ok, "lower": -0.001}, "depth_swap": dict(ok),
            "sides": {"long_pressure": {**ok, "n_rows": 10}, "short_pressure": {**ok, "n_rows": 10}},
            "months_vs_lin": [{"window": "2023-01", **ok}, {"window": "2023-02", **ok}],
            "collapse": {str(k): {"ok": True} for k in (0, 1, 2)}}


@pytest.mark.parametrize("mutate,outcome,text", [
    (lambda m: m["over_price"].update(per_seed=[0.05, -0.01, 0.06]), "FAIL", "not superior"),
    (lambda m: m["over_price"].update(lower=0.0), "FAIL", "not superior"),
    (lambda m: m["over_price"].update(lower=-0.04), "FAIL", "not superior"),
    (lambda m: m["sides"]["short_pressure"].update(point=0.0), "FAIL", "one-sided: short_pressure"),
    (lambda m: m["sides"]["long_pressure"].update(point=-0.01), "FAIL", "one-sided: long_pressure"),
    (lambda m: m["over_lin"].update(lower=-0.006), "FAIL", "inferior to LIN"),
    (lambda m: m["depth_swap"].update(point=0.004), "FAIL", "depth swap"),
    (lambda m: m["depth_swap"].update(lower=0.0), "FAIL", "depth swap"),
    (lambda m: m["depth_swap"].update(per_seed=[0.05, 0.05, -0.001]), "FAIL", "depth swap"),
    (lambda m: m["months_vs_lin"][1].update(upper=-0.001), "FAIL", "loses to LIN-history in month"),
    (lambda m: m["collapse"]["2"].update(ok=False), "STOP", "collapsed"),
    (lambda m: m.update(seeds=[]), "STOP", "malformed"),
    (lambda m: m["sides"].pop("short_pressure"), "STOP", "malformed"),
    (lambda m: m.update(months_vs_lin=[]), "STOP", "malformed"),
    (lambda m: m["months_vs_lin"][0].update(upper=float("nan")), "STOP", "malformed"),
    (lambda m: m["over_price"].update(per_seed=[0.05, 0.04]), "STOP", "malformed"),
    (lambda m: m["depth_swap"].update(point=None), "STOP", "malformed"),
])
def test_each_pass_rule_flips_the_outcome_on_its_own(mutate, outcome, text):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import stage_c3_fold
    assert stage_c3_fold(_passing_metrics(), _reports())["outcome"] == "PASS"
    m = _passing_metrics()
    mutate(m)
    d = stage_c3_fold(m, _reports())
    assert d["outcome"] == outcome and any(text in r for r in d["reasons"]), d
    assert stage_c3_fold(_passing_metrics(), _reports(seeds=(0, 1)))["outcome"] == "STOP"       # a seed's report missing


def test_metrics_pair_sides_and_swap_seeds_correctly(built, tmp_path):
    """Long rows good and short rows bad shows up on the short side only; a swap that hurts only seed 2 shows only
    in per_seed[2]."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate_c3 import fold_metrics_c3
    *_, b = built
    rng = np.random.default_rng(4)
    y = b.tab.rows["test"]["y"]
    long = b.tab.rows["test"]["side"] > 0
    fold = _fold(tmp_path, b)
    for k in (0, 1, 2):
        noise = np.where(long[:, None], 0.05, 1.2)
        q = (y + rng.normal(0, 1, y.shape) * noise)[..., None] + (np.asarray(QUANTILES) - 0.5)[None, None, :]
        real = q.astype(np.float32)
        swap = real if k < 2 else _quantiles(y, 2.0, rng)
        _write(fold, "FLOWD-history", k, test_q=real, test_q_swap=swap,
               test_zf=rng.normal(size=(len(y), 40)).astype(np.float32))
    m = fold_metrics_c3(fold, b, _contract())
    assert m["sides"]["long_pressure"]["point"] > 0 > m["sides"]["short_pressure"]["point"]
    ps = m["depth_swap"]["per_seed"]
    assert abs(ps[0]) < 1e-9 and abs(ps[1]) < 1e-9 and ps[2] > 0.3


# ------------------------------------------------------------------ refusals before the contract is pinned
class _Runner:
    def __init__(self, run_dir, parent):
        self.run_dir, self._parent = run_dir, parent

    def contract(self, stage):
        assert stage == "A"
        return self._parent


def test_before_contract_refuses_until_parent_mirrors_and_pre_check_hold(tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import StageC3Hooks
    from futures_foundation.orchestration.flow_cause import Refused
    parent = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json")
    c = load_contract(C3)
    c["parent_stage_a"]["contract_sha256"] = parent["_sha256"]
    r = _Runner(tmp_path, parent)
    with pytest.raises(Refused, match="pre-check first"):
        StageC3Hooks.before_contract(r, c)
    out = tmp_path / "stage_C" / "stage_c_needed.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"stage_a_carries_forward": False, "parent_contract_sha256": parent["_sha256"]}))
    StageC3Hooks.before_contract(r, c)                                      # all hold: no refusal
    out.write_text(json.dumps({"stage_a_carries_forward": True, "parent_contract_sha256": parent["_sha256"]}))
    with pytest.raises(Refused, match="skipped by the pre-registered pre-check"):
        StageC3Hooks.before_contract(r, c)
    over = copy.deepcopy(c)
    over["pre_check"]["owner_override"] = True
    StageC3Hooks.before_contract(r, over)                                   # the owner's choice
    out.write_text(json.dumps({"stage_a_carries_forward": False, "parent_contract_sha256": "0" * 64}))
    with pytest.raises(Refused, match="another stage A contract"):
        StageC3Hooks.before_contract(r, c)
    for bad in ({"parent_contract_sha256": parent["_sha256"]},                                   # result missing
                {"stage_a_carries_forward": "false", "parent_contract_sha256": parent["_sha256"]}, [1, 2]):
        out.write_text(json.dumps(bad))
        with pytest.raises(Refused):
            StageC3Hooks.before_contract(r, c)
    out.write_text(json.dumps({"stage_a_carries_forward": False, "parent_contract_sha256": parent["_sha256"]}))
    missing = copy.deepcopy(c)
    missing["training"].pop("ema_tau_epochs")
    with pytest.raises(Refused):                                             # a missing mirrored key: REFUSED, not ERROR
        StageC3Hooks.before_contract(r, missing)
    out.write_text(json.dumps({"stage_a_carries_forward": False, "parent_contract_sha256": parent["_sha256"]}))
    for mutate in (lambda x: x["training"].update(learning_rate=1e-4), lambda x: x["splits"].update(purge_trading_days=3),
                   lambda x: x["decision"]["smoke_gate"].update(inner_test_trading_days=90),
                   lambda x: x["objective"]["weights"].update(vicreg_var=0.9),
                   lambda x: x["parent_stage_a"].update(contract_sha256="PENDING_STAGE_A_CONFIRM")):
        bad = copy.deepcopy(c)
        mutate(bad)
        with pytest.raises(Refused):
            StageC3Hooks.before_contract(r, bad)


def test_stage_c_builds_its_backbone_from_the_parent_and_runner_guards(tmp_path, monkeypatch):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import model as fc_model
    from futures_foundation.orchestration.flow_cause import Paths, Runner
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parent=tmp_path, parquet_root=tmp_path, base_snapshot=tmp_path,
                  work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    runner = Runner(paths, "c3", device="cpu", contract_versions={"A": "v3_2", "C": "v3"})
    parent = runner.contract("A")
    parent_opts = dict(parent["model"]["options"], lora_rank=16)
    runner.contract = lambda stage: {**parent, "model": {**parent["model"], "options": parent_opts}}
    seen = {}
    monkeypatch.setattr(fc_model, "load_flow_backbone", lambda *a, lora=None: seen.setdefault("lora", lora))
    runner.backbone_factory(load_contract(C3))()
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import lora_config
    assert seen["lora"] == lora_config(parent_opts)
    flow = (ROOT / "futures_foundation/orchestration/flow_cause.py").read_text()
    assert 'folds[fold_id] = {"outcome": "NOT_RUN", "reasons": [str(refused)], "gating": False}' in flow
    assert "before(self, fc_contract.load_contract(self.paths.contracts_dir / self.contract_file(stage)))" in flow
    pre = (ROOT / "scripts/chronos/chronos2_flow_cause_stage_c_needed.py").read_text()
    assert 'runner.contract("C")' not in pre and "runner.lock()" in pre
