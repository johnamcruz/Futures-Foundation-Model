"""The simple walk-forward: which models train, in which order, what passes, and what may be reused."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from futures_foundation.orchestration import flow_cause_simple as sw
from futures_foundation.orchestration.flow_cause import Refused

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/flow_cause/simple_walk_forward.json"


def _metrics():
    t = {"point": 0.05, "lower": 0.02, "upper": 0.08, "outcome": "PASS", "delta": 0.01}
    return {"lin_converged": True, "noninferiority_baseline_converged": True, "representation_not_improved": False,
            "collapse_FLOWD_seed0": {"ok": True, "effective_rank": 22.0}, "tests": {"LIN": dict(t), "GEOM": dict(t)},
            "reverse_REV_PRICE": dict(t), "noninferiority": {"forward": dict(t), "reverse": dict(t)},
            "depth_swap": {"forward": dict(t), "reverse": dict(t)},
            "generalization_FLOWD_seed0": {"underfit": False, "best_at_cap": False, "oot_ratio_over_lin": 1.07}}


def test_a_good_year_passes():
    assert sw.fold_reasons(_metrics()) == []


@pytest.mark.parametrize("path, value", [
    (("lin_converged",), None), (("noninferiority_baseline_converged",), False),
    (("representation_not_improved",), True), (("representation_not_improved",), None),
    (("collapse_FLOWD_seed0", "ok"), False),
    (("tests", "LIN", "lower"), 0.0), (("tests", "GEOM", "lower"), -0.01), (("tests", "GEOM", "lower"), float("nan")),
    (("reverse_REV_PRICE", "lower"), -0.01),
    (("noninferiority", "forward", "outcome"), "INCONCLUSIVE"), (("noninferiority", "reverse", "outcome"), "FAIL"),
    (("depth_swap", "forward", "outcome"), "FAIL"), (("depth_swap", "reverse", "outcome"), "FAIL"),
    (("generalization_FLOWD_seed0", "underfit"), True), (("generalization_FLOWD_seed0", "best_at_cap"), True),
    (("generalization_FLOWD_seed0", "best_at_cap"), None)])
def test_every_rule_can_stop_a_year(path, value):
    m = _metrics()
    node = m
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert len(sw.fold_reasons(m)) == 1


@pytest.mark.parametrize("key", sorted(_metrics()))
def test_a_missing_value_stops_a_year(key):
    m = _metrics()
    del m[key]
    assert sw.fold_reasons(m)


def test_the_plan_is_fixed(tmp_path):
    plan = sw.load_plan(PLAN)
    for change in ({"folds": ["A", "B"]}, {"arms": ["LIN", "FLOWD"]}, {"extra": 1}, {"checkpoint": "A"}):
        path = tmp_path / "plan.json"
        path.write_text(json.dumps({**plan, **change}))
        with pytest.raises(ValueError):
            sw.load_plan(path)


class _Runner:
    def __init__(self, run_dir, contract_sha="c", code="k"):
        self.run_dir, self.state, self.log_lines, self.trained = Path(run_dir), {"units": {}}, [], []
        self.state_path = self.run_dir / "state.json"
        self._c, self._k = contract_sha, code
        self.retention = 0

    log = lambda self, m: self.log_lines.append(m)
    done = lambda self, u: self.state["units"].get(u)
    code_sha = lambda self: self._k
    check_code = preflight = lambda self, *a: None
    sessions = lambda self, c: {"calendar": []}

    def mark(self, u, r):
        self.state["units"][u] = r

    def contract(self, stage):
        return {"_sha256": self._c, "training": {"budget_hours_per_run": 16.0}}

    def retention_after(self, contract):
        self.retention += 1

    def train_unit(self, contract, stage_dir, fold_id, arm, seed, builder, budget, info, trainer=None):
        assert contract["training"]["budget_hours_per_run"] == 16.0      # the contract itself is untouched
        self.trained.append((fold_id, arm, seed))


def _hooks(seen):
    norm = SimpleNamespace(to_json=lambda: "{}")
    return SimpleNamespace(
        builder=lambda r, c, f, o: (seen.append((f, o)) or "b", None, {}, norm), budget=lambda s: {},
        fold_budget=lambda b, bl, c: {"steps_per_epoch": 1, "hours_upper": c["training"]["budget_hours_per_run"]},
        trainer=None, inner_split=lambda c, cal: {"id": "Ainner"}, smoke_gate=lambda c, m: m.get("gate", []))


def _go(tmp_path, monkeypatch, by_fold):
    r, seen = _Runner(tmp_path), []
    r.state["units"]["smoke_A"] = {"quick": False}
    monkeypatch.setattr(sw, "score", lambda d, *a: by_fold.get(Path(d).name[5:], _metrics()))
    return r, seen, sw.run_simple(r, _hooks(seen), PLAN)


def test_the_years_run_in_order_with_three_models_each(tmp_path, monkeypatch):
    r, seen, outcome = _go(tmp_path, monkeypatch, {})
    assert outcome == "PASS" and r.retention == 1
    assert seen == [("Ainner", {"id": "Ainner"}), ("A", None), ("B", None), ("C", None)]
    assert r.trained == [(f, a, 0) for f in ("Ainner", "A", "B", "C") for a in ("LIN", "FLOWD", "GEOM")]


def test_a_failed_2023_ends_the_run_before_2024(tmp_path, monkeypatch):
    bad = _metrics()
    bad["tests"]["GEOM"]["lower"] = -0.01
    r, seen, outcome = _go(tmp_path, monkeypatch, {"A": bad})
    assert outcome == "STOP" and [f for f, _ in seen] == ["Ainner", "A"]


def test_the_checkpoint_uses_the_smoke_gate_and_only_reports_the_year_rule(tmp_path, monkeypatch):
    weak = _metrics()
    weak["tests"]["GEOM"]["lower"] = -0.01
    r, _, outcome = _go(tmp_path / "a", monkeypatch, {"Ainner": weak})
    assert outcome == "PASS" and r.done("simple/Ainner")["reported_fold_rule"]
    r, seen, outcome = _go(tmp_path / "b", monkeypatch, {"Ainner": {**_metrics(), "gate": ["no"]}})
    assert outcome == "STOP" and len(seen) == 1


def test_a_resumed_run_repeats_nothing_and_refuses_a_changed_plan(tmp_path, monkeypatch):
    r, seen, _ = _go(tmp_path, monkeypatch, {})
    seen2 = []
    assert sw.run_simple(r, _hooks(seen2), PLAN) == "PASS" and seen2 == []
    r.state["simple_plan"] = {**r.state["simple_plan"], "seed": 1}
    with pytest.raises(Refused):
        sw.run_simple(r, _hooks([]), PLAN)


def _source(tmp_path, **change):
    src = tmp_path / "src"
    units = {k: {} for k in sw.SHARED_UNITS} | {"smoke_A": {"quick": False}}
    for arm in ("LIN", "FLOWD"):
        units[f"A/Ainner/{arm}/0"] = {"arm": arm}
        d = src / "stage_A/fold_Ainner" / f"{arm}_seed0"
        d.mkdir(parents=True)
        (d / "pred.npz").write_text(arm)
    (src / "state.json").write_text(json.dumps({"contract_sha_A": "c", "code_sha256": "k", "units": units} | change))
    return src


def test_finished_models_are_reused_only_from_the_same_contract_and_code(tmp_path):
    plan, src = sw.load_plan(PLAN), _source(tmp_path)
    r = _Runner(tmp_path / "run")
    sw.reuse_finished(r, src, plan)
    assert r.done("A/Ainner/FLOWD/0") == {"arm": "FLOWD"}
    assert (r.run_dir / "stage_A/fold_Ainner/FLOWD_seed0/pred.npz").read_text() == "FLOWD"
    for other in (_Runner(tmp_path / "r2", contract_sha="x"), _Runner(tmp_path / "r3", code="x")):
        with pytest.raises(Refused):
            sw.reuse_finished(other, src, plan)


def test_an_unfinished_model_is_not_reused(tmp_path):
    src = _source(tmp_path)
    state = json.loads((src / "state.json").read_text())
    del state["units"]["A/Ainner/FLOWD/0"]
    (src / "state.json").write_text(json.dumps(state))
    with pytest.raises(KeyError):
        sw.reuse_finished(_Runner(tmp_path / "run"), src, sw.load_plan(PLAN))


def _days(n=1200):
    import numpy as np
    return np.busday_offset("2020-12-01", np.arange(n), roll="forward").astype(str).tolist()


def test_the_full_training_learns_every_year_and_keeps_spread_days_for_early_stopping():
    days = _days()
    usable = set(days) - {days[5]}
    rec = {"id": "final", "fit_start": days[0], "fit_end": days[-1]}
    s = sw.spread_split(rec, days, usable, purge=5, val_fraction=0.1)
    assert set(s.train) | set(s.validation) == usable and not set(s.train) & set(s.validation)
    assert s.test == s.validation and 0.04 < len(s.validation) / len(usable) < 0.06
    assert {d[:4] for d in s.validation} == {d[:4] for d in days} == {d[:4] for d in s.train}
    import datetime as dt
    assert {dt.date.fromisoformat(d).weekday() for d in s.validation} == {0, 1, 2, 3, 4}
    assert s.train[-1] == days[-1]
    with pytest.raises(ValueError):
        sw.spread_split(rec, days[:100], usable)


def _final(tmp_path, monkeypatch, outcomes):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import folds as fc_folds
    r = _Runner(tmp_path)
    r.state["simple_plan"] = sw.load_plan(PLAN)
    r.state["units"] = {f"simple/{f}": {"outcome": o} for f, o in outcomes.items()} | {"smoke_A": {}}
    r.exported, used = [], []
    train = r.train_unit
    monkeypatch.setattr(r, "train_unit", lambda *a, **k: train(*a, **k) or {"representation_not_improved": False})
    r.export_fold_checkpoints = lambda c, d, f, *a: r.exported.append(f) or ["ckpt"]
    hooks = _hooks([])
    norm = SimpleNamespace(to_json=lambda: "{}")
    hooks.builder = lambda run, c, f, o: (used.append((f, fc_folds.make_fold)) or "b", None, {"split": {}}, norm)
    original = fc_folds.make_fold
    out = sw.run_final(r, hooks, PLAN)
    assert used == [("final", sw.spread_split)] and fc_folds.make_fold is original
    return r, out


def test_the_full_training_runs_only_after_every_year_passed(tmp_path, monkeypatch):
    ok = dict.fromkeys(("Ainner", "A", "B", "C"), "PASS")
    r, out = _final(tmp_path, monkeypatch, ok)
    assert out == "PASS" and r.trained == [("final", "FLOWD", 0)] and r.exported == ["final"]
    for bad in ({**ok, "C": "STOP"}, {k: v for k, v in ok.items() if k != "B"}):
        with pytest.raises(Refused):
            _final(tmp_path, monkeypatch, bad)
