"""Fail-fast run order (contract v2), torch-free.

The real orchestrator runs each fold's sequence; a fake trainer writes each arm's predictions
from a fixture; the fold's pass metrics are the real ``evaluate.primary_and_slices``,
``positive_control`` and ``collapse_check``, and the decision is the real
``decision.stage_a_fold`` (only the S6 ridge readout, which needs torch, is stubbed as passing).
The property test runs every fixture with fail-fast off (v1 order) and on: a fail-fast stop must
never happen on a fold that passes without it.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast as ff
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import StageAHooks
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import paired_skill, pinball_rows
from futures_foundation.orchestration.flow_cause import Paths, Runner
from test_chronos2_flow_cause_layer2 import make_fixture

ROOT = Path(__file__).resolve().parents[1]
Z = np.asarray([NormalDist().inv_cdf(q) for q in (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)])
ARMS_A = ("FLOW", "SCALAR", "PROXY", "SHUF", "GEOM", "PRICE", "ORACLE")


def param_fixture(kappa: float, seed: int, n_days: int = 100, per_day: int = 48):
    """r0 = lam*A*(1 - 0.6 z) + 1.5 w sign + noise (day shock). FLOW knows z and w on a ``kappa``
    share of rows; every other arm knows neither; each arm's seed k scales its location by its own
    1 + 0.03 N(0, 1). kappa = 0 is no effect; small kappa gives folds that pass by a small margin."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day = np.repeat(np.asarray([f"2022-{1 + d // 28:02d}-{1 + d % 28:02d}" for d in range(n_days)]), per_day)
    a = rng.standard_t(4, n) * 200.0
    v = rng.gamma(2.0, 400.0, n)
    shock = np.exp(0.3 * rng.normal(size=n_days)).repeat(per_day)
    z = rng.random(n) < 0.3
    lo = np.abs(a) <= np.quantile(np.abs(a), 1 / 3)
    w = (rng.random(n) < 0.2) & lo
    sgn = np.sign(rng.normal(size=n))
    lam, sd, absorb, vac = 0.004, 0.5, 0.6, 1.5
    r0 = lam * a * (1 - absorb * z) + vac * w * sgn + sd * shock * rng.normal(size=n)
    knows = rng.random(n) < kappa
    base_loc = lam * a * (1 - absorb * 0.3)
    base_scale = np.sqrt(sd ** 2 + (lam * a * absorb) ** 2 * 0.21 + vac ** 2 * 0.2 * lo)
    flow_loc = np.where(knows, lam * a * (1 - absorb * z), base_loc)
    flow_scale = np.where(knows, np.sqrt(sd ** 2 + vac ** 2 * w), base_scale)
    quant = lambda loc, scale: loc[:, None] + scale[:, None] * Z[None]
    preds = {}
    for j, arm in enumerate(ARMS_A):
        loc, scale = (flow_loc, flow_scale) if arm == "FLOW" else (base_loc, base_scale)
        preds[arm] = [quant(loc * (1 + 0.03 * np.random.default_rng([seed, k, j]).normal()), scale)
                      for k in range(3)]
    preds["LIN"] = [quant(base_loc, base_scale)]
    norm = SimpleNamespace(cut_a=np.quantile(a, np.arange(1, 10) / 10).tolist(),
                           cut_abs_a=np.quantile(np.abs(a), np.arange(1, 10) / 10).tolist(),
                           cut_abs_a_terciles=np.quantile(np.abs(a), [1 / 3, 2 / 3]).tolist(),
                           cut_volume_terciles=np.quantile(v, [1 / 3, 2 / 3]).tolist())
    return {"A": a, "V": v, "r0": r0, "day": day}, norm, preds


class FakeNorm(SimpleNamespace):
    def to_json(self):
        return json.dumps(self.__dict__)


class FakeHooks(StageAHooks):
    """Stage A hooks: fixture builder, fake trainer, the real pass metrics and decision."""

    def __init__(self, fixture, crash_after=None, collapsed=(), lin_unconverged=False, readout_flat=()):
        rows, norm, preds = fixture
        self.rows, self.norm = rows, FakeNorm(**norm.__dict__)
        self.preds = dict(preds)
        for arm in ARMS_A:
            self.preds.setdefault(arm, preds.get("GEOM"))
        self.calls, self.crash_after, self.collapsed = [], crash_after, set(collapsed)
        self.lin_unconverged, self.readout_flat = lin_unconverged, set(readout_flat)
        self.trainer = self._train

    def builder(self, runner, contract, fold_id, override):
        b = SimpleNamespace(tab=SimpleNamespace(rows={"test": self.rows}, norm=self.norm))
        return b, None, {"normalizer_sha256": "n", "rows": {}, "whitening_sha256": "w"}, self.norm

    def warm(self, runner, contract, fold_id, arm, seed):
        return None

    def _train(self, *, arm, seed, builder, out_dir, log=print, **_):
        if self.crash_after is not None and len(self.calls) >= self.crash_after:
            self.crash_after = None
            raise RuntimeError("simulated crash mid-sequence")
        self.calls.append((arm, seed))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        q = self.preds[arm][seed if len(self.preds[arm]) > 1 else 0]
        zf = np.random.default_rng(seed).normal(size=(len(q), 32)).astype(np.float32)
        if (arm, seed) in self.collapsed:
            zf = np.repeat(zf[:, :1], 32, 1) * 1e-3
        np.savez(out_dir / "pred.npz", test_q=q, test_zf=zf)
        hist = [{"epoch": e, "val_ssl": 1.0 - 0.01 * e} for e in range(3)]
        report = {"history": hist, "converged": not (arm == "LIN" and self.lin_unconverged),
                  "representation_not_improved": (arm, seed) in self.readout_flat, "readout_val_mse_init": 1.0}
        (out_dir / "report.json").write_text(json.dumps(report))
        return {k: v for k, v in report.items() if k != "history"}

    def metrics(self, fold_dir, builder, contract):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import (
            load_preds, positive_control, primary_and_slices)
        ev, seeds = contract["evaluation"], contract["training"]["seeds"]
        y, days = self.rows["r0"], self.rows["day"]
        flow = load_preds(fold_dir, "FLOW", seeds)
        loss = lambda arm, ss: [pinball_rows(p["test_q"], y) for p in load_preds(fold_dir, arm, ss)]
        primary, slices = primary_and_slices(loss("FLOW", seeds), loss("LIN", [0]) * len(seeds),
                                             loss("SCALAR", seeds), days, self.rows, self.norm, ev)
        col = ev["collapse"]
        lin_converged = json.loads((Path(fold_dir) / "LIN_seed0" / "report.json").read_text())["converged"]
        return {"primary": primary, "departure_slices": slices, "lin_converged": lin_converged, "secondary": {},
                "positive_control": positive_control(np.mean([p["test_q"][:, 6] for p in flow], 0), self.rows["A"],
                                                     self.rows["V"], self.norm, ev["positive_control_spearman"]),
                "collapse": [collapse_check(p["test_zf"], rank_min=col["effective_rank_min"], std_min=col["std_min"],
                                            std_frac=col["std_frac"]) for p in flow],
                "readout_S6": {"point": 1.0, "lower": 1.0, "all_seeds_positive": True, "outcome": "PASS"}}

    def decide(self, metrics, reports):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.decision import stage_a_fold
        return stage_a_fold(metrics, reports)

    def report(self, runner, fold_dir, *a, **k):
        (Path(fold_dir) / "report.json").write_text("{}")
        return {}

    def markdown(self, *a, **k):
        return "# report\n"


def _contract(runner, version="v2", draws=200):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    c = copy.deepcopy(load_contract(ROOT / f"configs/flow_cause/chronos2_flow_cause_stage_a_{version}.json"))
    c["evaluation"]["bootstrap_draws"] = draws
    return c


def _runner(tmp_path, monkeypatch, name="ff"):
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    monkeypatch.setattr(Runner, "_safe_export", lambda self, *a, **k: None)
    runner = Runner(paths, name, device="cpu")
    return runner, _contract(runner)


def _stage(runner, contract, hooks, monkeypatch):
    for name in ("preflight", "ensure_features", "sessions", "ensure_price_cache", "retention_after"):
        monkeypatch.setattr(runner, name, lambda *a, **k: {})
    monkeypatch.setattr(runner, "contract", lambda stage: contract)
    runner.mark("smoke_A", {"budget": {}, "estimated_hours_per_flow_run_upper": 0.8})     # as the smoke records it
    monkeypatch.setattr(runner, "power", lambda *a, **k: {"underpowered": []})
    return runner.run_stage("A", hooks)


def _fold(runner, contract, hooks, fold_id="0"):
    return runner.run_fold(contract, runner.run_dir / "stage_A", fold_id, {}, hooks)


@pytest.fixture(scope="module")
def planted():
    return param_fixture(0.2, 2)


@pytest.fixture(scope="module")
def null():
    return make_fixture(effect=False, flow_sees_driver=True, seed=3)


# ------------------------------------------------------------------ the property
PROPERTY_CASES = [(k, s) for k in (0.0, 0.02, 0.05, 0.1, 0.2) for s in (1, 2, 3)]


@pytest.fixture(scope="module")
def property_results(tmp_path_factory):
    """Every case run with fail-fast off (v1 order, every arm and seed) and on; the real decision."""
    mp = pytest.MonkeyPatch()
    out = []
    try:
        for kappa, seed in PROPERTY_CASES:
            fixture = param_fixture(kappa, seed)
            row = {"case": (kappa, seed)}
            for version in ("v1", "v2"):
                runner, _ = _runner(tmp_path_factory.mktemp(f"p{kappa}_{seed}_{version}"), mp, f"p-{version}")
                hooks = FakeHooks(fixture)
                result = _fold(runner, _contract(runner, version), hooks)
                row[version] = result["outcome"]
                row[f"{version}_calls"] = len(hooks.calls)
                row[f"{version}_reasons"] = result["reasons"]
            out.append(row)
    finally:
        mp.undo()
    return out


def test_fail_fast_never_stops_a_fold_that_passes_without_it(property_results):
    for row in property_results:
        if row["v1"] == "PASS":
            assert row["v2"] == "PASS", row                    # a passable fold is never stopped
        if row["v2"] == "STOP" and any(r.startswith("fail-fast") for r in row["v2_reasons"]):
            assert row["v1"] != "PASS", row                    # every fail-fast stop is a non-pass under v1
        if row["v2"] == "PASS":
            assert row["v1"] == "PASS", row                    # never turns a fail into a pass


def test_property_cases_are_informative(property_results):
    """The cases include narrow passes (seed margins below 0.02 and interim lower bounds below 0.01),
    folds that fail-fast stops early, and folds that fail only at the end."""
    outcomes = {(r["v1"], r["v2"]) for r in property_results}
    assert ("PASS", "PASS") in outcomes
    stopped = [r for r in property_results if r["v2"] == "STOP"]
    assert stopped and any(r["v2_calls"] < 12 for r in stopped)
    assert any(r["v1"] not in ("PASS",) and r["v2"] != "STOP" for r in property_results)
    narrow = [r for r in property_results if r["v1"] == "PASS" and r["case"][0] <= 0.05]
    assert len(narrow) >= 2


# ------------------------------------------------------------------ targeted stops
def test_no_effect_fixture_stops_after_flow_seed0(tmp_path, monkeypatch, null):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(null)
    assert _stage(runner, contract, hooks, monkeypatch) == "STOP"
    assert hooks.calls == [("LIN", 0), ("FLOW", 0)]
    fold = runner.run_dir / "stage_A" / "fold_0"
    decision = json.loads((fold / "decision.json").read_text())
    assert decision["fail_fast"] and decision["reasons"][0].startswith("fail-fast: FLOW seed 0")
    assert "INCONCLUSIVE" in decision["v1_outcome"]
    c = decision["compute"]
    assert (c["trained"], c["v1_planned"], c["v2_planned"], c["flow_runs_saved"]) == (2, 22, 12, 11)
    report = (fold / "REPORT.md").read_text()
    assert "fail-fast" in report and "Learning curves so far" in report and "## Compute" in report
    assert (fold / "layer2_learning_curves.png").is_file()
    assert not (runner.run_dir / "stage_A" / "fold_1").exists()           # the stage stopped at fold 0
    summary = (runner.run_dir / "stage_A" / "SUMMARY.md").read_text()
    assert "trained 2 runs where v1 would have trained 22" in summary
    assert "flow-encoder runs saved: 11, about 8.8 h" in summary          # only the stopped fold, vs v1
    assert runner.dev_outcome("A") == "STOP"


def test_planted_fixture_runs_every_arm_and_seed_and_passes(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted)
    assert _stage(runner, contract, hooks, monkeypatch) == "PASS"
    assert hooks.calls == ff.plan(contract, StageAHooks) * 3                # folds 0, 1, 2 in order
    total = json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())["compute"]["total"]
    assert (total["trained"], total["v1_planned"], total["flow_runs_saved"]) == (36, 66, 12)


def test_collapsed_flow_seed_stops(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted, collapsed={("FLOW", 1)})
    result = _fold(runner, contract, hooks)
    assert result["outcome"] == "STOP" and hooks.calls[-1] == ("FLOW", 1) and "collapsed" in result["reasons"][0]


def test_slice_only_stop(tmp_path, monkeypatch, planted):
    """FLOW beats LIN and SCALAR overall but loses to SCALAR inside the strong-effort slice."""
    rows, norm, preds = planted
    strong = np.abs(rows["A"]) > norm.cut_abs_a[-1]
    flow = [np.where(strong[:, None], q + 0.45, q) for q in preds["FLOW"]]         # worse only in the slice
    y, days = rows["r0"], rows["day"]
    sk = lambda a, b, m: paired_skill([pinball_rows(a[m], y[m])], [pinball_rows(b[m], y[m])], days[m],
                                      draws=50)["point"]
    every = np.ones(len(y), bool)
    assert sk(flow[0], preds["SCALAR"][0], every) > 0 and sk(flow[0], preds["LIN"][0], every) > 0
    assert sk(flow[0], preds["SCALAR"][0], strong) < 0
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks((rows, norm, dict(preds, FLOW=flow)))
    result = _fold(runner, contract, hooks)
    assert result["outcome"] == "STOP" and hooks.calls == [("LIN", 0), ("FLOW", 0), ("SCALAR", 0)]
    assert "departure slice strong_effort_top_decile" in result["reasons"][0]


def test_seed_pairing_flow_k_with_scalar_k(tmp_path, monkeypatch, planted):
    """SCALAR seed 1 is the best model here: FLOW seed 1 loses to it, though not to SCALAR seed 0."""
    rows, norm, preds = planted
    weaker = param_fixture(0.1, 2)[2]["FLOW"]          # same rows (kappa is drawn last), FLOW knows less
    flow = [preds["FLOW"][0], weaker[1], preds["FLOW"][2]]
    scalar = [preds["SCALAR"][0], preds["FLOW"][1], preds["SCALAR"][2]]
    y, days = rows["r0"], rows["day"]
    sk = lambda a, b: paired_skill([pinball_rows(a, y)], [pinball_rows(b, y)], days, draws=50)["point"]
    assert sk(flow[1], preds["LIN"][0]) > 0 and sk(flow[1], scalar[0]) > 0 > sk(flow[1], scalar[1])
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks((rows, norm, dict(preds, SCALAR=scalar, FLOW=flow)))
    result = _fold(runner, contract, hooks)
    assert result["outcome"] == "STOP" and hooks.calls[-1] == ("SCALAR", 1)
    assert "below SCALAR seed 1" in result["reasons"][0]


def test_insufficient_slice_stops_before_any_training(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    contract["evaluation"]["min_slice_n"] = 10 ** 6
    hooks = FakeHooks(planted)
    result = _fold(runner, contract, hooks)
    assert result["outcome"] == "STOP" and hooks.calls == [] and "INSUFFICIENT" in result["reasons"][0]


def test_fold3_runs_its_full_plan_without_stops(tmp_path, monkeypatch, null):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(null)
    result = _fold(runner, contract, hooks, fold_id="3")
    assert hooks.calls == ff.plan(contract, StageAHooks) and result["outcome"] != "PASS"
    assert not any(r.startswith("fail-fast") for r in result["reasons"])


@pytest.mark.parametrize("flag", ["lin", "readout"])
def test_fold3_runs_past_the_v1_early_stops(tmp_path, monkeypatch, planted, flag):
    """On fold 3 the v1 early stops do not break the plan (stage C's look needs every A encoder);
    the decision still STOPs. On a development fold they stop at once, as in v1."""
    kw = {"lin_unconverged": True} if flag == "lin" else {"readout_flat": {("FLOW", 0)}}
    runner, contract = _runner(tmp_path / "f3", monkeypatch)
    hooks = FakeHooks(planted, **kw)
    result = _fold(runner, contract, hooks, fold_id="3")
    assert hooks.calls == ff.plan(contract, StageAHooks) and result["outcome"] == "STOP"
    runner, contract = _runner(tmp_path / "f0", monkeypatch)
    hooks = FakeHooks(planted, **kw)
    result = _fold(runner, contract, hooks, fold_id="0")
    assert result["outcome"] == "STOP" and len(hooks.calls) == (1 if flag == "lin" else 2)


def test_report_regenerated_after_a_crash_between_decision_and_report(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted)
    assert _fold(runner, contract, hooks)["outcome"] == "PASS"
    fold = runner.run_dir / "stage_A" / "fold_0"
    (fold / "report.json").unlink()
    (fold / "REPORT.md").unlink()
    assert _fold(Runner(runner.paths, "ff", device="cpu"), contract, hooks)["outcome"] == "PASS"
    assert (fold / "report.json").is_file() and (fold / "REPORT.md").is_file()
    assert len(hooks.calls) == 12                                            # nothing retrained


def test_refused_keeps_a_finished_summary(tmp_path, monkeypatch, null):
    runner, contract = _runner(tmp_path, monkeypatch)
    assert _stage(runner, contract, FakeHooks(null), monkeypatch) == "STOP"
    stage_dir = runner.run_dir / "stage_A"
    before = (stage_dir / "summary.json").read_text()
    runner._finish(stage_dir, "A", "REFUSED", ["code changed"], {})
    assert (stage_dir / "summary.json").read_text() == before and "code changed" in (stage_dir / "refused.log").read_text()


def test_quick_smoke_is_not_resumed_as_a_full_run(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    runner.mark("smoke_A", {"budget": {}, "quick": True})
    for name in ("preflight", "ensure_features", "sessions", "ensure_price_cache"):
        monkeypatch.setattr(runner, name, lambda *a, **k: {})
    monkeypatch.setattr(runner, "contract", lambda stage: contract)
    monkeypatch.setattr(runner, "power", lambda *a, **k: {"underpowered": []})
    hooks = FakeHooks(planted)
    assert runner.run_stage("A", hooks) == "REFUSED" and hooks.calls == []


def test_quick_smoke_never_reaches_fold3_or_final(tmp_path, monkeypatch):
    from futures_foundation.orchestration import flow_cause_cli as cli
    runner, _ = _runner(tmp_path, monkeypatch)
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
    runner.mark("A/retention_after", {"ok": True})
    runner.mark("C/pre_fold_stop", {"outcome": "STOP", "reasons": ["x"]})
    runner.mark("smoke_A", {"budget": {}, "quick": True})
    assert cli.fold3(runner) == "REFUSED"
    assert not (runner.paths.work_dir / "fold3_ledger.json").exists()       # no look recorded
    runner.run_dir.mkdir(parents=True, exist_ok=True)
    (runner.run_dir / "fold3_summary.json").write_text(json.dumps({"outcomes": {"A": "PASS"}}))
    assert cli.final(runner, "A") == "REFUSED"


def test_final_refuses_changed_code(tmp_path, monkeypatch):
    from futures_foundation.orchestration import flow_cause_cli as cli
    runner, _ = _runner(tmp_path, monkeypatch)
    (runner.run_dir).mkdir(parents=True, exist_ok=True)
    (runner.run_dir / "fold3_summary.json").write_text(json.dumps({"outcomes": {"A": "PASS"}}))
    runner.state["code_sha256"] = "0" * 64
    called = []
    monkeypatch.setattr(runner, "train_unit", lambda *a, **k: called.append(1))
    assert cli.final(runner, "A") == "REFUSED" and not called


def test_resume_mid_sequence(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted, crash_after=5)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _fold(runner, contract, hooks)
    assert hooks.calls == ff.plan(contract, StageAHooks)[:5]
    resumed = Runner(runner.paths, "ff", device="cpu")
    assert _fold(resumed, contract, hooks)["outcome"] == "PASS"
    assert hooks.calls == ff.plan(contract, StageAHooks)                    # nothing trained twice
    assert _fold(Runner(runner.paths, "ff", device="cpu"), contract, hooks)["outcome"] == "PASS"
    assert len(hooks.calls) == 12


def test_v1_contract_keeps_its_order_and_output(tmp_path, monkeypatch, planted):
    runner, _ = _runner(tmp_path, monkeypatch)
    contract = _contract(runner, "v1")
    hooks = FakeHooks(planted)
    assert _stage(runner, contract, hooks, monkeypatch) == "PASS"
    assert hooks.calls == ff.v1_plan(contract, StageAHooks) * 3
    decision = json.loads((runner.run_dir / "stage_A" / "fold_0" / "decision.json").read_text())
    assert "interim" not in decision and "compute" not in decision
    assert "Compute (fail-fast)" not in (runner.run_dir / "stage_A" / "SUMMARY.md").read_text()
    assert "compute" not in json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())


# ------------------------------------------------------------------ plan and contracts
def test_plan_order_and_v1_compatibility():
    contract = json.loads((ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v2.json").read_text())
    runs = ff.plan(contract, StageAHooks)
    assert runs[:3] == [("LIN", 0), ("FLOW", 0), ("SCALAR", 0)]
    assert runs[3:8] == [("PROXY", 0), ("SHUF", 0), ("GEOM", 0), ("PRICE", 0), ("ORACLE", 0)]
    assert runs[8:] == [("FLOW", 1), ("SCALAR", 1), ("FLOW", 2), ("SCALAR", 2)]
    v1 = json.loads((ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v1.json").read_text())
    old = [(arm, seed) for seed in (0, 1, 2) for arm in StageAHooks.arms if not (arm == "LIN" and seed)]
    assert ff.plan(v1, StageAHooks) == old == ff.v1_plan(contract, StageAHooks)
    assert ff.stops_apply(contract, "0") and not ff.stops_apply(contract, "3") and not ff.stops_apply(v1, "0")


def test_v2_changes_only_run_order_and_early_stopping():
    a1, a2 = (json.loads((ROOT / f"configs/flow_cause/chronos2_flow_cause_stage_{s}.json").read_text())
              for s in ("a_v1", "a_v2"))
    for key in ("objective", "splits", "evaluation", "features", "observation", "arms", "parent", "model"):
        assert a1[key] == a2[key], key
    assert {k: v for k, v in a2["training"].items() if k != "fail_fast"} == a1["training"]
    assert {k: v for k, v in a2["decision"].items() if k != "fail_fast"} == a1["decision"]
    assert "INCONCLUSIVE" in a2["decision"]["fail_fast"]["v1_inconclusive"]


def test_interim_check_is_the_folds_own_per_seed_number(planted):
    """The fail-fast point for seed k equals per_seed[k] of the fold's primary test."""
    rows, _, preds = planted
    y, days = rows["r0"], rows["day"]
    flow = [pinball_rows(q, y) for q in preds["FLOW"]]
    lin = pinball_rows(preds["LIN"][0], y)
    full = paired_skill(flow, [lin] * 3, days, draws=50)
    for k in range(3):
        assert paired_skill([flow[k]], [lin], days, draws=50)["point"] == pytest.approx(full["per_seed"][k])


def test_fail_fast_never_reaches_reports_or_labels():
    from test_chronos2_flow_cause_no_labels import FORBIDDEN, _closure
    closure = _closure("fail_fast")
    assert not {"report", "report_temporal", "report_learning", "report_plot"} & closure
    externals = {x[4:] for x in closure if x.startswith("ext:")}
    assert not any(e == b or e.startswith(b + ".") for b in FORBIDDEN[1:] for e in externals)


def test_stage_c_plan_and_hooks():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c import StageCHooks
    contract = json.loads((ROOT / "configs/flow_cause/chronos2_flow_cause_stage_c_v2.json").read_text())
    runs = ff.plan(contract, StageCHooks)
    assert runs[:3] == [("LIN-history", 0), ("FLOW-history", 0), ("SCALAR-history", 0)]
    assert runs[-4:] == [("FLOW-history", 1), ("SCALAR-history", 1), ("FLOW-history", 2), ("SCALAR-history", 2)]
    assert {a for a, s in runs if s} == {"FLOW-history", "SCALAR-history"}
