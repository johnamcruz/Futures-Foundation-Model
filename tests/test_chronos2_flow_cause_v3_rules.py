"""Contract v3: pass rule (both directions, fail closed), fail-fast order and stops, orchestration (torch-free)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision3, evaluate3, fail_fast3
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import departure_slices
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA3Hooks
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import classify, paired_skill
from futures_foundation.orchestration.flow_cause import Paths, Runner

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3.json"


def _contract(draws=200):
    c = copy.deepcopy(load_contract(V3))
    c["evaluation"]["bootstrap_draws"] = draws
    return c


# ------------------------------------------------------------------ loss fixtures
def loss_fixture(seed: int, gains: dict, n_days: int = 60, per_day: int = 40, slice_gain: float | None = None):
    """Per-row losses per arm and seed: loss = base * (1 - gain + 0.01 N(0,1) per seed) * row noise."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day = np.repeat(np.asarray([f"2022-{1 + d // 28:02d}-{1 + d % 28:02d}" for d in range(n_days)]), per_day)
    base = rng.gamma(2.0, 0.5, n) * np.exp(0.2 * rng.normal(size=n_days)).repeat(per_day)
    a = rng.standard_t(4, n) * 100
    norm = SimpleNamespace(cut_abs_a=np.quantile(np.abs(a), np.arange(1, 10) / 10).tolist(),
                           cut_abs_a_terciles=np.quantile(np.abs(a), [1 / 3, 2 / 3]).tolist())
    out = {"day": day, "A": a, "norm": norm}

    def arm(gain, seeds, tag):
        r = [np.random.default_rng([seed, k, sum(map(ord, tag))]) for k in seeds]
        return [base * (1 - gain + 0.01 * g.normal()) * np.exp(0.05 * g.normal(size=n)) for g in r]

    for name in ("FLOWD", "FLOW", "SCALAR"):
        out[name] = arm(gains.get(name, 0.0), range(3), name)
    for name in ("LIN", "DEPTH_SHUF", "SHUF", "GEOM", "PRICE"):
        out[name] = arm(gains.get(name, 0.0), range(1), name)
    if slice_gain is not None:                  # FLOWD loses to FLOW inside the strong-effort slice
        strong = np.abs(a) > norm.cut_abs_a[-1]
        out["FLOWD"] = [np.where(strong, x * (1 + slice_gain), x) for x in out["FLOWD"]]
    rbase = rng.gamma(2.0, 0.5, n)
    for name in ("rev_FLOWD", "REV_LIN", "REV_PRICE"):
        g = gains.get(name, 0.0)
        k = 3 if name == "rev_FLOWD" else 1
        out[name] = [rbase * (1 - g + 0.01 * np.random.default_rng([seed, j, 7]).normal()) for j in range(k)]
    return out


def metrics_from(fx: dict, contract: dict) -> dict:
    ev = contract["evaluation"]
    seeds = contract["training"]["seeds"]
    rep = lambda v: v * len(seeds) if len(v) == 1 else v
    draws, days = ev["bootstrap_draws"], fx["day"]
    cl = lambda c, k, name: classify(paired_skill(c, rep(k), days, draws=draws), ev["sesoi"][name], ev["power_min"])
    fwd = {name: cl(fx["FLOWD"], fx[name], name) for name in evaluate3.FORWARD_PRIMARY}
    rev = {name: cl(fx["rev_FLOWD"], fx[name], name) for name in evaluate3.REVERSE_PRIMARY}
    slices = {}
    for name, sel in departure_slices({"A": fx["A"]}, fx["norm"]).items():
        t = paired_skill([x[sel] for x in fx["FLOWD"]], [x[sel] for x in fx["FLOW"]], days[sel], draws=draws)
        slices[name] = {**t, "n": int(sel.sum()), "outcome": "PASS" if t["lower"] > 0 and t["all_seeds_positive"] else "FAIL"}
    return {"seeds": seeds, "positive_control": {"ok": True}, "collapse": [{"ok": True}] * len(seeds),
            "lin_converged": True, "primary_forward": fwd, "primary_reverse": rev, "departure_slices": slices,
            "readout_S6": {"outcome": "PASS"},
            "secondary": {name: {"p_one_sided": 0.5} for name in evaluate3.HOLM_FAMILY}}


REPORTS = {f"FLOWD_seed{k}": {"representation_not_improved": False} for k in (0, 1, 2)}
GOOD = {"FLOWD": 0.10, "FLOW": 0.06, "SCALAR": 0.04, "rev_FLOWD": 0.2}


@pytest.fixture(scope="module")
def passing():
    contract = _contract()
    fx = loss_fixture(1, GOOD)
    m = metrics_from(fx, contract)
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "PASS", decision3.stage_a3_fold(m, REPORTS)
    return m


# ------------------------------------------------------------------ the pass rule
@pytest.mark.parametrize("path,value", [
    (("positive_control", "ok"), False), (("collapse",), [{"ok": True}, {"ok": False}, {"ok": True}]),
    (("collapse",), [{"ok": True}] * 2), (("lin_converged",), False), (("lin_converged",), None),
    (("seeds",), []),
])
def test_pipeline_conditions_stop(passing, path, value):
    m = copy.deepcopy(passing)
    target = m
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "STOP"


@pytest.mark.parametrize("drop", ["positive_control", "collapse", "lin_converged", "primary_forward", "primary_reverse",
                                  "departure_slices", "readout_S6", "secondary", "seeds"])
def test_a_missing_metric_is_stop(passing, drop):
    m = copy.deepcopy(passing)
    del m[drop]
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "STOP"


@pytest.mark.parametrize("block,name", [("primary_forward", n) for n in evaluate3.FORWARD_PRIMARY]
                         + [("primary_reverse", n) for n in evaluate3.REVERSE_PRIMARY]
                         + [("departure_slices", n) for n in decision3.SLICES])
def test_a_missing_primary_or_slice_is_stop(passing, block, name):
    m = copy.deepcopy(passing)
    del m[block][name]
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "STOP"


def test_run_reports_fail_closed(passing):
    assert decision3.stage_a3_fold(passing, {})["outcome"] == "STOP"
    for seed in (0, 1, 2):
        reports = copy.deepcopy(REPORTS)
        del reports[f"FLOWD_seed{seed}"]["representation_not_improved"]
        assert decision3.stage_a3_fold(passing, reports)["outcome"] == "STOP"
        reports[f"FLOWD_seed{seed}"]["representation_not_improved"] = None
        assert decision3.stage_a3_fold(passing, reports)["outcome"] == "STOP"
        reports[f"FLOWD_seed{seed}"]["representation_not_improved"] = True
        assert decision3.stage_a3_fold(passing, reports)["outcome"] == "STOP"
    # a FLOW run that did not improve is a control: it does not stop; a run named FLOWD_x does not count
    other = dict(REPORTS, FLOW_seed0={"representation_not_improved": True})
    assert decision3.stage_a3_fold(passing, other)["outcome"] == "PASS"


@pytest.mark.parametrize("block,name", [("primary_forward", n) for n in evaluate3.FORWARD_PRIMARY]
                         + [("primary_reverse", n) for n in evaluate3.REVERSE_PRIMARY])
def test_each_failing_primary_blocks_pass(passing, block, name):
    for outcome in ("FAIL", "INCONCLUSIVE"):
        m = copy.deepcopy(passing)
        m[block][name]["outcome"] = outcome
        result = decision3.stage_a3_fold(m, REPORTS)
        assert result["outcome"] == outcome, result
    m = copy.deepcopy(passing)
    m[block][name]["outcome"] = "INVALID"
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "STOP"


@pytest.mark.parametrize("which", ["slice", "readout"])
def test_slices_and_readout_block_pass_and_inconclusive(passing, which):
    m = copy.deepcopy(passing)
    if which == "slice":
        m["departure_slices"]["weak_effort_bottom_tercile"]["outcome"] = "INSUFFICIENT"
    else:
        m["readout_S6"]["outcome"] = "FAIL"
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "FAIL"
    m["primary_reverse"]["REV_LIN"]["outcome"] = "INCONCLUSIVE"        # an underpowered primary does not excuse it
    assert decision3.stage_a3_fold(m, REPORTS)["outcome"] == "FAIL"


def test_holm_family_is_the_contracts():
    c = _contract()
    assert c["evaluation"]["holm_family"] == list(evaluate3.HOLM_FAMILY)
    assert set(c["evaluation"]["sesoi"]) == set(evaluate3.FORWARD_PRIMARY) | set(evaluate3.REVERSE_PRIMARY)


# ------------------------------------------------------------------ fail-fast
class FixtureHooks(StageA3Hooks):
    """v3 hooks over a loss fixture (no files): what fail-fast reads."""

    def __init__(self, fx):
        self.fx = fx

    def primary_loss(self, fold_dir, builder, arm, seed):
        return self.fx[arm][seed if len(self.fx[arm]) > 1 else 0]

    def reverse_loss(self, fold_dir, builder, arm, seed):
        key = "rev_FLOWD" if arm == "FLOWD" else arm
        return self.fx[key][seed if len(self.fx[key]) > 1 else 0]

    def candidate_z(self, fold_dir, arm, seed):
        return np.random.default_rng(seed).normal(size=(500, 32))

    def departure_slices(self, builder):
        return departure_slices({"A": self.fx["A"]}, self.fx["norm"])


def _builder(fx):
    return SimpleNamespace(tab=SimpleNamespace(rows={"test": {"day": fx["day"], "A": fx["A"]}}, norm=fx["norm"]))


def run_plan(contract, fx):
    hooks = FixtureHooks(fx)
    builder = _builder(fx)
    done = []
    for arm, seed in fail_fast3.plan(contract, hooks):
        done.append((arm, seed))
        reasons, _ = fail_fast3.after_run(contract, hooks, None, builder, arm, seed)
        if reasons:
            return done, reasons
    return done, []


def test_plan_order():
    c = _contract()
    assert fail_fast3.plan(c, StageA3Hooks) == [
        ("LIN", 0), ("FLOWD", 0), ("FLOW", 0), ("SCALAR", 0), ("DEPTH_SHUF", 0), ("SHUF", 0), ("GEOM", 0),
        ("PRICE", 0), ("FLOWD", 1), ("FLOW", 1), ("SCALAR", 1), ("FLOWD", 2), ("FLOW", 2), ("SCALAR", 2)]
    assert set(fail_fast3.plan(c, StageA3Hooks)) <= set(fail_fast3.v1_plan(c, StageA3Hooks))


@pytest.mark.parametrize("gains,last,needle", [
    ({"FLOWD": -0.02, "LIN": 0.0}, ("FLOWD", 0), "less of r0_1 than LIN"),
    ({**GOOD, "REV_PRICE": 0.3}, ("FLOWD", 0), "worse than REV_PRICE"),
    ({**GOOD, "REV_LIN": 0.3}, ("FLOWD", 0), "worse than REV_LIN"),
    ({**GOOD, "FLOW": 0.12}, ("FLOW", 0), "explains less than FLOW seed 0"),
    ({**GOOD, "SCALAR": 0.12}, ("SCALAR", 0), "explains less than SCALAR seed 0"),
    ({**GOOD, "DEPTH_SHUF": 0.12}, ("DEPTH_SHUF", 0), "DEPTH_SHUF"),
])
def test_targeted_stops(gains, last, needle):
    done, reasons = run_plan(_contract(), loss_fixture(2, gains))
    assert done[-1] == last and needle in reasons[0], (done, reasons)
    assert reasons[0].startswith("fail-fast")


def test_slice_stop_after_flow():
    done, reasons = run_plan(_contract(), loss_fixture(2, GOOD, slice_gain=0.4))
    assert done[-1] == ("FLOW", 0) and "departure slice strong_effort_top_decile" in reasons[0]


def test_nan_loss_fails_closed():
    fx = loss_fixture(2, GOOD)
    fx["FLOWD"][0] = fx["FLOWD"][0].copy()
    fx["FLOWD"][0][3] = np.nan
    done, reasons = run_plan(_contract(), fx)
    assert done[-1] == ("FLOWD", 0) and reasons


CASES = [(s, g) for s in range(4) for g in (0.0, 0.005, 0.02, 0.05)]


def test_fail_fast_never_stops_a_passable_fold():
    """Every fixture: a fail-fast stop implies the full plan's decision is not PASS; a PASS never stops."""
    contract = _contract()
    seen = set()
    for seed, g in CASES:
        gains = {"FLOWD": 0.05 + g, "FLOW": 0.05, "SCALAR": 0.03 + g / 2, "DEPTH_SHUF": 0.05 + g / 3,
                 "rev_FLOWD": 0.05 + g, "REV_LIN": 0.04, "REV_PRICE": 0.04 + g / 2}
        fx = loss_fixture(10 + seed, gains)
        _, reasons = run_plan(contract, fx)
        outcome = decision3.stage_a3_fold(metrics_from(fx, contract), REPORTS)["outcome"]
        seen.add((bool(reasons), outcome))
        if reasons:
            assert outcome != "PASS", (seed, g, reasons)
        if outcome == "PASS":
            assert not reasons
    assert (False, "PASS") in seen and any(stopped for stopped, _ in seen)


# ------------------------------------------------------------------ orchestration
def _runner(tmp_path, name="v3", versions=None):
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    return Runner(paths, name, device="cpu", contract_versions=versions)


def test_runner_loads_the_v3_contract_and_a_v3_run_id_refuses_v2(tmp_path):
    from futures_foundation.orchestration.flow_cause import Refused
    runner = _runner(tmp_path, versions={"A": "v3"})
    assert runner.contract("A")["name"] == "chronos2_flow_cause_stage_a_v3"
    again = _runner(tmp_path)
    with pytest.raises(Refused):
        again.contract("A")                       # same run id, v2 contract: refused (stage C/fold3 included)


class FoldHooks(FixtureHooks):
    """The real orchestrator's run_fold with a fake trainer, the v3 fail-fast module and decision."""
    trainer = None

    def __init__(self, fx):
        super().__init__(fx)
        self.calls = []
        self.trainer = self._train

    def builder(self, runner, contract, fold_id, override):
        norm = SimpleNamespace(to_json=lambda: "{}", **self.fx["norm"].__dict__)
        return _builder(self.fx), None, {"normalizer_sha256": "n", "rows": {}}, norm

    def _train(self, *, arm, seed, out_dir, **_):
        self.calls.append((arm, seed))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        rep = {"converged": True} if arm == "LIN" else {"representation_not_improved": False}
        (Path(out_dir) / "report.json").write_text(json.dumps(rep))
        return rep

    def metrics(self, fold_dir, builder, contract):
        return metrics_from(self.fx, contract)

    def report(self, runner, fold_dir, *a, **k):
        (Path(fold_dir) / "report.json").write_text("{}")
        return {}

    def markdown(self, *a, **k):
        return "# report\n"


def _fold(runner, contract, hooks, monkeypatch):
    monkeypatch.setattr(Runner, "_safe_export", lambda self, *a, **k: None)
    return runner.run_fold(contract, runner.run_dir / "stage_A", "0", {}, hooks)


def test_run_fold_uses_the_v3_plan_and_stops(tmp_path, monkeypatch):
    contract = _contract()
    hooks = FoldHooks(loss_fixture(2, {**GOOD, "FLOW": 0.12}))
    result = _fold(_runner(tmp_path), contract, hooks, monkeypatch)
    assert hooks.calls == [("LIN", 0), ("FLOWD", 0), ("FLOW", 0)] and result["outcome"] == "STOP"
    decision = json.loads((tmp_path / "work/runs/v3/stage_A/fold_0/decision.json").read_text())
    assert decision["fail_fast"] and decision["compute"]["v2_planned"] == 14


def test_run_fold_passes_with_the_full_v3_plan(tmp_path, monkeypatch):
    contract = _contract()
    hooks = FoldHooks(loss_fixture(1, GOOD))
    result = _fold(_runner(tmp_path), contract, hooks, monkeypatch)
    assert hooks.calls == fail_fast3.plan(contract, StageA3Hooks) and result["outcome"] == "PASS", result


def test_flowd_readout_not_improved_stops_right_after_that_run(tmp_path, monkeypatch):
    contract = _contract()
    hooks = FoldHooks(loss_fixture(1, GOOD))
    train = hooks._train
    hooks.trainer = lambda **kw: (train(**kw), {"representation_not_improved": True})[1] if kw["arm"] == "FLOWD" \
        else train(**kw)
    result = _fold(_runner(tmp_path), contract, hooks, monkeypatch)
    assert hooks.calls == [("LIN", 0), ("FLOWD", 0)] and result["outcome"] == "STOP"


@pytest.mark.parametrize("argv", [["run", "--stage", "C"], ["run-all"], ["fold3"], ["final", "--stage", "A"]])
def test_cli_refuses_v3_outside_stage_a_run(tmp_path, monkeypatch, argv):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("fc_cli3", ROOT / "scripts/chronos/chronos2_ssl_flow_cause.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["x"] + argv + ["--run-id", "v3x", "--contract-version", "v3",
                                                      "--work-dir", str(tmp_path)])
    assert module.main() == 4


def test_reuse_roots_are_read_only_and_refuse_an_incomplete_cache(tmp_path):
    from futures_foundation.orchestration.flow_cause import Refused
    root = tmp_path / "shared"
    (root / "depth" / "abc").mkdir(parents=True)
    runner = _runner(tmp_path)
    runner.paths.reuse_cache_dirs = (root,)
    with pytest.raises(Refused):
        runner.reuse("depth", "abc", "metas.json")            # being built: never start a second builder
    (root / "depth" / "abc" / "metas.json").write_text("{}")
    assert runner.reuse("depth", "abc", "metas.json") == root / "depth" / "abc"
    assert runner.reuse("depth", "other", "metas.json") is None


def test_v3_contract_has_every_key_the_orchestrator_reads():
    c = load_contract(V3)
    tr = c["training"]
    for key in ("seeds", "batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "val_fraction",
                "val_rows", "readout_rows", "budget_hours_per_run", "steps_per_epoch_bounds", "span_weights"):
        assert key in tr, key
    assert abs(sum(tr["span_weights"].values()) - 1) < 1e-9 and set(tr["span_weights"]) == {"1", "2", "3", "5"}
    assert tr["fail_fast"]["secondary_seeds"] == [0]
    assert c["splits"]["eval_stride_minutes"] == 1 and c["objective"]["weights"]["reverse"] == 1.0
    v2 = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v2.json")
    for key in ("universe", "parent"):
        assert c[key] == v2[key], key                # same sessions -> the v2 feature and price caches are reused
    assert c["splits"]["folds"] == v2["splits"]["folds"]
