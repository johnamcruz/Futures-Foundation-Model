"""Fail-fast run order (contract v2), torch-free: a fake trainer writes each arm's predictions
from the layer-2 planted / no-effect fixtures, the real orchestrator runs the fold sequence.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast as ff
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import StageAHooks
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import classify, paired_skill, pinball_rows
from futures_foundation.orchestration.flow_cause import Paths, Runner
from test_chronos2_flow_cause_layer2 import make_fixture

ROOT = Path(__file__).resolve().parents[1]


class FakeNorm(SimpleNamespace):
    def to_json(self):
        return json.dumps(self.__dict__)


class FakeHooks(StageAHooks):
    """Stage A hooks with a fixture builder, a fake trainer and a minimal pass rule."""

    def __init__(self, fixture, crash_after=None):
        rows, norm, preds = fixture
        self.rows, self.norm = rows, FakeNorm(**norm.__dict__)
        self.preds = dict(preds, PRICE=preds["GEOM"], ORACLE=preds["GEOM"])
        self.calls, self.crash_after = [], crash_after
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
        np.savez(out_dir / "pred.npz", test_q=q, test_zf=zf)
        hist = [{"epoch": e, "val_ssl": 1.0 - 0.01 * e} for e in range(3)]
        report = {"history": hist, "converged": True, "representation_not_improved": False,
                  "readout_val_mse_init": 1.0}
        (out_dir / "report.json").write_text(json.dumps(report))
        return {k: v for k, v in report.items() if k != "history"}

    def metrics(self, fold_dir, builder, contract):
        y, days = self.rows["r0"], self.rows["day"]
        loss = lambda arm, seeds: [pinball_rows(np.load(Path(fold_dir) / f"{arm}_seed{s}" / "pred.npz")["test_q"], y)
                                   for s in seeds]
        seeds = contract["training"]["seeds"]
        flow = loss("FLOW", seeds)
        return {"primary": {"LIN": classify(paired_skill(flow, loss("LIN", [0]) * 3, days, draws=200), 0.02),
                            "SCALAR": classify(paired_skill(flow, loss("SCALAR", seeds), days, draws=200), 0.01)}}

    def decide(self, metrics, reports):
        bad = [k for k, t in metrics["primary"].items() if t["outcome"] != "PASS"]
        return {"outcome": "FAIL" if bad else "PASS", "reasons": bad}

    def report(self, *a, **k):
        return {}

    def markdown(self, *a, **k):
        return "# report\n"


def _runner(tmp_path, monkeypatch):
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    runner = Runner(paths, "ff", device="cpu")
    monkeypatch.setattr(Runner, "_safe_export", lambda self, *a, **k: None)
    contract = copy.deepcopy(runner.contract("A"))
    contract["evaluation"]["bootstrap_draws"] = 200
    return runner, contract


def _stage(runner, contract, hooks, monkeypatch):
    for name in ("preflight", "ensure_features", "sessions", "ensure_price_cache", "retention_after"):
        monkeypatch.setattr(runner, name, lambda *a, **k: {})
    monkeypatch.setattr(runner, "contract", lambda stage: contract)
    runner.mark("smoke_A", {"budget": {}, "estimated_hours_per_flow_run_upper": 0.8})     # as the smoke records it
    monkeypatch.setattr(runner, "power", lambda *a, **k: {"underpowered": []})
    return runner.run_stage("A", hooks)


@pytest.fixture(scope="module")
def planted():
    return make_fixture(effect=True, flow_sees_driver=True)


@pytest.fixture(scope="module")
def null():
    return make_fixture(effect=False, flow_sees_driver=True, seed=3)


def test_plan_order_and_v1_compatibility():
    contract = json.loads((ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v2.json").read_text())
    runs = ff.plan(contract, StageAHooks)
    assert runs[:3] == [("LIN", 0), ("FLOW", 0), ("SCALAR", 0)]
    assert runs[3:8] == [("PROXY", 0), ("SHUF", 0), ("GEOM", 0), ("PRICE", 0), ("ORACLE", 0)]
    assert runs[8:] == [("FLOW", 1), ("SCALAR", 1), ("FLOW", 2), ("SCALAR", 2)]
    v1 = json.loads((ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v1.json").read_text())
    old = [(arm, seed) for seed in (0, 1, 2) for arm in StageAHooks.arms if not (arm == "LIN" and seed)]
    assert ff.plan(v1, StageAHooks) == old and ff.v1_plan_size(contract, StageAHooks) == len(old) == 22


def test_v2_changes_only_run_order_and_early_stopping():
    a1, a2 = (json.loads((ROOT / f"configs/flow_cause/chronos2_flow_cause_stage_{s}.json").read_text())
              for s in ("a_v1", "a_v2"))
    for key in ("objective", "splits", "evaluation", "features", "observation", "arms", "parent", "model"):
        assert a1[key] == a2[key], key
    assert {k: v for k, v in a2["training"].items() if k != "fail_fast"} == a1["training"]
    assert {k: v for k, v in a2["decision"].items() if k != "fail_fast"} == a1["decision"]


def test_interim_check_is_the_folds_own_per_seed_number(planted):
    """The fail-fast point for seed k equals per_seed[k] of the fold's primary test, so a stop
    (point < 0) implies 'every seed positive' fails: never a passable fold."""
    rows, _, preds = planted
    y, days = rows["r0"], rows["day"]
    flow = [pinball_rows(q, y) for q in preds["FLOW"]]
    lin = pinball_rows(preds["LIN"][0], y)
    full = paired_skill(flow, [lin] * 3, days, draws=50)
    for k in range(3):
        assert paired_skill([flow[k]], [lin], days, draws=50)["point"] == pytest.approx(full["per_seed"][k])


def test_no_effect_fixture_stops_after_flow_seed0(tmp_path, monkeypatch, null):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(null)
    assert _stage(runner, contract, hooks, monkeypatch) == "STOP"
    assert hooks.calls == [("LIN", 0), ("FLOW", 0)]
    fold = runner.run_dir / "stage_A" / "fold_0"
    decision = json.loads((fold / "decision.json").read_text())
    assert decision["fail_fast"] and decision["reasons"][0].startswith("fail-fast: FLOW seed 0")
    assert decision["compute"]["trained"] == 2 and decision["compute"]["flow_runs_skipped"] == 7
    report = (fold / "REPORT.md").read_text()
    assert "fail-fast" in report and "Learning curves so far" in report and "## Compute" in report
    assert (fold / "layer2_learning_curves.png").is_file()
    assert not (runner.run_dir / "stage_A" / "fold_1").exists()           # the stage stopped at fold 0
    summary = (runner.run_dir / "stage_A" / "SUMMARY.md").read_text()
    assert "## Compute (fail-fast)" in summary and "trained 2 of 36 planned runs" in summary
    assert "(v1 order would plan 66)" in summary and "about 18.4 h saved" in summary   # 7 + 8 + 8 flow runs x 0.8 h
    assert runner.dev_outcome("A") == "STOP"


def test_planted_fixture_runs_every_arm_and_seed_and_passes(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted)
    assert _stage(runner, contract, hooks, monkeypatch) == "PASS"
    assert hooks.calls == ff.plan(contract, StageAHooks) * 3                # folds 0, 1, 2 in order
    summary = json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())
    total = summary["compute"]["total"]
    assert total["trained"] == total["planned"] == 36 and total["flow_runs_skipped"] == 0
    decision = json.loads((runner.run_dir / "stage_A" / "fold_0" / "decision.json").read_text())
    assert decision["outcome"] == "PASS" and decision["interim"]["FLOW_s2_vs_SCALAR_s2"]["point"] > 0


def test_resume_mid_sequence(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks(planted, crash_after=5)
    with pytest.raises(RuntimeError, match="simulated crash"):
        runner.run_fold(contract, runner.run_dir / "stage_A", "0", {}, hooks)
    first = list(hooks.calls)
    assert first == ff.plan(contract, StageAHooks)[:5]
    resumed = Runner(runner.paths, "ff", device="cpu")
    result = resumed.run_fold(contract, resumed.run_dir / "stage_A", "0", {}, hooks)
    assert result["outcome"] == "PASS"
    assert hooks.calls == ff.plan(contract, StageAHooks)                    # nothing trained twice
    again = Runner(runner.paths, "ff", device="cpu").run_fold(contract, resumed.run_dir / "stage_A", "0", {}, hooks)
    assert again["outcome"] == "PASS" and len(hooks.calls) == 12


def test_insufficient_slice_stops_before_any_training(tmp_path, monkeypatch, planted):
    runner, contract = _runner(tmp_path, monkeypatch)
    contract["evaluation"]["min_slice_n"] = 10 ** 6
    hooks = FakeHooks(planted)
    result = runner.run_fold(contract, runner.run_dir / "stage_A", "0", {}, hooks)
    assert result["outcome"] == "STOP" and hooks.calls == [] and "INSUFFICIENT" in result["reasons"][0]


def test_flow_below_scalar_stops_after_scalar_seed0(tmp_path, monkeypatch, planted):
    rows, norm, preds = planted
    runner, contract = _runner(tmp_path, monkeypatch)
    hooks = FakeHooks((rows, norm, dict(preds, FLOW=preds["SCALAR"], SCALAR=preds["FLOW"])))
    contract["evaluation"]["bootstrap_draws"] = 100
    result = runner.run_fold(contract, runner.run_dir / "stage_A", "0", {}, hooks)
    # FLOW (here the scalar model) still beats LIN on the planted data, so it stops at SCALAR seed 0
    assert result["outcome"] == "STOP" and hooks.calls == [("LIN", 0), ("FLOW", 0), ("SCALAR", 0)]
    assert "below SCALAR seed 0" in result["reasons"][0]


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
