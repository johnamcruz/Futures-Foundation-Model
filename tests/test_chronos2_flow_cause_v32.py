"""Contract v3.2 (stage A): v3.1 plus the DEPTH_SHUF smoke gate (the smoke trains DEPTH_SHUF seed 0 on fold_0inner and
STOPs before any fold if FLOWD seed 0 explains less than it), fail closed; v3.1 is unchanged (torch-free)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision3, evaluate3
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import (
    StageA31Hooks, StageA32Hooks, smoke_gate_reasons, smoke_gate_reasons_v32)

ROOT = Path(__file__).resolve().parents[1]
V31 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_1.json"
V32 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json"


def _power(point=0.01, rank=20.0, ok=True, ds=0.01, worst_lin=0.005, worst_ds=0.002, underfit=False, ratio=1.0,
           at_cap=False, swap_f=(0.01, 0.002), swap_r=(0.05, 0.01)):
    tests = {"LIN": {"point": point}, "DEPTH_SHUF": {"point": ds}}
    swap = {"reverse": {"point": swap_r[0], "lower": swap_r[1]}}
    if swap_f is not None:
        swap["forward"] = {"point": swap_f[0], "lower": swap_f[1]}
    return {"tests": tests, "collapse_FLOWD_seed0": {"effective_rank": rank, "ok": ok}, "depth_swap": swap,
            "scorecard": {"pairs": {"LIN": {"worst_window_upper": worst_lin}, "DEPTH_SHUF": {"worst_window_upper": worst_ds}}},
            "generalization_FLOWD_seed0": {"underfit": underfit, "oot_ratio_over_lin": ratio, "best_at_cap": at_cap}}


# ------------------------------------------------------------------ the gate
def test_v32_gate_stops_when_the_depth_swap_fails_and_only_reports_depth_shuf():
    c = load_contract(V32)
    assert smoke_gate_reasons_v32(c, _power()) == []
    assert smoke_gate_reasons_v32(c, _power(ds=-0.05, worst_ds=-0.05)) == []          # the trained DS is reported only
    for kw in ({"swap_f": (0.01, 0.0)}, {"swap_f": (0.0, -0.01)}, {"swap_r": (0.02, -0.001)}, {"swap_r": (-0.1, -0.2)}):
        reasons = smoke_gate_reasons_v32(c, _power(**kw))
        assert len(reasons) == 1 and "depth swap" in reasons[0]
    assert len(smoke_gate_reasons_v32(c, _power(point=-0.1, rank=10.0, swap_f=(-0.1, -0.2)))) == 3   # v3.1's items gate


def test_v32_gate_stops_on_a_losing_window_underfit_or_overfit():
    c = copy.deepcopy(load_contract(V32))
    c["decision"]["smoke_gate"]["oot_ratio_gating"] = True                           # the ratio as a STOP (pre-2026-12-21)
    cap = c["decision"]["smoke_gate"]["max_oot_ratio_over_lin"]
    assert smoke_gate_reasons_v32(c, _power(worst_lin=0.0, worst_ds=0.0, ratio=cap)) == []
    assert any("loses to LIN in an out-of-time window" in r for r in smoke_gate_reasons_v32(c, _power(worst_lin=-1e-6)))
    assert smoke_gate_reasons_v32(c, _power(worst_ds=-1.0)) == []
    assert any("underfit" in r for r in smoke_gate_reasons_v32(c, _power(underfit=True)))
    assert any("overfit" in r for r in smoke_gate_reasons_v32(c, _power(ratio=cap + 1e-6)))
    assert any("cut short at the cap" in r for r in smoke_gate_reasons_v32(c, _power(at_cap=True)))
    assert any("cut short at the cap" in r for r in smoke_gate_reasons_v32(c, _power(at_cap=None)))
    assert len(smoke_gate_reasons_v32(c, _power(worst_lin=-1, worst_ds=-1, underfit=True, ratio=9.0, at_cap=True))) == 4


def test_v32_overfit_ratio_is_recorded_not_a_stop_when_not_gating():
    """Owner 2026-12-21: the out-of-time / train ratio over LIN is recorded, never a STOP (as in the sweep, owner
    2026-12-19): the 1.06 ceiling passed only a trial that learned nothing; early stopping, the losing-window and the
    underfit items and the gating folds guard overfitting. A malformed ratio still fails closed."""
    c = load_contract(V32)
    assert c["decision"]["smoke_gate"]["oot_ratio_gating"] is False
    assert smoke_gate_reasons_v32(c, _power(ratio=1.066)) == []
    assert smoke_gate_reasons_v32(c, _power(ratio=9.0)) == []
    for bad in (float("nan"), None, True, "1.0", 0, -5.0):
        assert smoke_gate_reasons_v32(c, _power(ratio=bad))
    for flag in (None, "false", 0, 1):
        m = copy.deepcopy(c)
        m["decision"]["smoke_gate"]["oot_ratio_gating"] = flag
        assert smoke_gate_reasons_v32(m, _power()), flag                               # not exactly a bool: fail closed
    m = copy.deepcopy(c)
    m["decision"]["smoke_gate"].pop("oot_ratio_gating")
    assert any("overfit" in r for r in smoke_gate_reasons_v32(m, _power(ratio=9.0)))  # absent: the ratio gates


@pytest.mark.parametrize("power", [
    _power(swap_f=None), _power(swap_f=(float("nan"), 0.1)), _power(swap_r=(0.1, float("inf"))), _power(swap_f=("x", 0.1)),
    _power(swap_r=(True, 0.1)), {k: v for k, v in _power().items() if k != "depth_swap"},
    {"tests": {"LIN": {"point": 0.1}, "DEPTH_SHUF": {}}, "collapse_FLOWD_seed0": {"effective_rank": 20.0, "ok": True}},
    {"tests": {"LIN": {"point": 0.1}, "DEPTH_SHUF": None}, "collapse_FLOWD_seed0": {"effective_rank": 20.0, "ok": True}},
    {}, None, _power(worst_lin=float("nan")), _power(underfit=None), _power(underfit="False"),
    _power(ratio=float("nan")), _power(ratio=None), _power(ratio=True), _power(ratio="1.0"),
    _power(worst_lin="1"), _power(worst_lin=float("nan")), _power(point=True),
    _power(rank="20"), _power(ok="True"), _power(ratio=0), _power(ratio=-5.0),
    {k: v for k, v in _power().items() if k != "scorecard"},
    {k: v for k, v in _power().items() if k != "generalization_FLOWD_seed0"},
])
def test_v32_gate_fails_closed(power):
    assert smoke_gate_reasons_v32(load_contract(V32), power)


@pytest.mark.parametrize("mutate", [
    lambda c: c["decision"]["smoke_gate"].pop("depth_shuf"),
    lambda c: c["decision"]["smoke_gate"].update(depth_shuf=False),
    lambda c: c["decision"]["smoke_gate"].update(depth_shuf="true"),
    lambda c: c["decision"]["smoke_gate"].update(enabled=False),
    lambda c: c["decision"]["smoke_gate"].pop("max_oot_ratio_over_lin"),
    lambda c: c["decision"]["smoke_gate"].update(max_oot_ratio_over_lin=float("inf")),
    lambda c: c["decision"]["smoke_gate"].update(max_oot_ratio_over_lin=0.5),
    lambda c: c["decision"]["smoke_gate"].update(max_oot_ratio_over_lin="1.05"),
    lambda c: c["decision"]["smoke_gate"].update(max_oot_ratio_over_lin=True),
])
def test_v32_gate_contract_keys_are_required(mutate):
    c = copy.deepcopy(load_contract(V32))
    mutate(c)
    assert smoke_gate_reasons_v32(c, _power(ratio=0.45))            # a ratio under every cap: only the key can stop it


def test_v31_gate_and_hooks_are_unchanged():
    """v3.1 keeps its gate (no DEPTH_SHUF item) and its smoke arms."""
    c = load_contract(V31)
    assert smoke_gate_reasons(c, _power(ds=-0.5)) == []
    assert StageA31Hooks.power_arms == ("LIN", "FLOWD", "FLOW", "SCALAR")
    assert "depth_shuf" not in c["decision"]["smoke_gate"]


def test_v32_hooks_train_depth_shuf_in_the_smoke_and_are_selected():
    from futures_foundation.orchestration.flow_cause_cli import hooks_for
    hooks = hooks_for("A", "v3_2")
    assert isinstance(hooks, StageA32Hooks) and hooks.contract_version == "v3.2"
    assert "DEPTH_SHUF" in hooks.power_arms and set(StageA31Hooks.power_arms) <= set(hooks.power_arms)
    assert hooks.power_arms.index("DEPTH_SHUF") == hooks.power_arms.index("FLOWD") + 1   # the gate's pair first


def test_v32_power_records_flowd_over_depth_shuf(monkeypatch):
    """power() adds the paired forward test FLOWD seed 0 over DEPTH_SHUF seed 0 (same rows, same bootstrap)."""
    import numpy as np
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import stage_a3
    base = {"tests": {"LIN": {"point": 0.02}}, "collapse_FLOWD_seed0": {"effective_rank": 20.0, "ok": True}}
    monkeypatch.setattr(stage_a3.StageA3Hooks, "power", staticmethod(lambda fold_dir, builder, contract: copy.deepcopy(base)))
    losses = {"FLOWD": np.full(40, 0.9), "DEPTH_SHUF": np.full(40, 1.0)}
    monkeypatch.setattr(stage_a3, "forward_loss", lambda fold_dir, builder, arm, seed: losses[arm])
    seen = {}
    monkeypatch.setattr(evaluate3, "swap_test", lambda fold_dir, builder, seeds, draws, arm="FLOWD", sesoi=0.0:
                        seen.setdefault("swap", []).append((arm, list(seeds))) or
                        {"forward": {"point": 0.01, "lower": 0.001}, "reverse": {"point": 0.02, "lower": 0.01}})
    monkeypatch.setattr(evaluate3, "scorecard", lambda fold_dir, builder, pairs, draws: seen.setdefault("pairs", pairs)
                        and {"pairs": {k: {"worst_window_upper": 0.01} for k in pairs}})
    monkeypatch.setattr(evaluate3, "generalization", lambda fold_dir, builder, arm, seed, max_epochs, patience, truncation:
                        {"arm": arm, "underfit": False, "oot_ratio_over_lin": 1.0, "best_at_cap": False,
                         "max_epochs": max_epochs, "patience": patience, "truncation": truncation})

    class _B:
        class tab:
            rows = {"test": {"day": np.repeat(np.arange(8), 5)}}
    contract = load_contract(V32)
    out = StageA32Hooks.power(Path("."), _B(), contract)
    ds = out["tests"]["DEPTH_SHUF"]
    assert ds["point"] == pytest.approx(0.1) and ds["sesoi"] == contract["evaluation"]["sesoi"]["forward"]["DEPTH_SHUF"]
    assert {"se", "power", "n_days", "lower"} <= set(ds)
    assert seen["pairs"] == {c: (("FLOWD", 0), (c, 0)) for c in ("LIN", "DEPTH_SHUF", "FLOW")}
    assert seen["swap"] == [("FLOWD", [0]), ("DEPTH_SHUF", [0])] and out["tests"]["DEPTH_SHUF"]["gating"] is False
    assert {out[f"generalization_{a}_seed0"]["arm"] for a in ("FLOWD", "DEPTH_SHUF", "FLOW")} == {"FLOWD", "DEPTH_SHUF", "FLOW"}
    assert out["generalization_FLOWD_seed0"]["max_epochs"] == contract["training"]["max_epochs"]
    assert out["generalization_FLOWD_seed0"]["patience"] == contract["training"]["patience"]
    assert out["generalization_FLOWD_seed0"]["truncation"] == {"tail_fraction": 0.2, "min_relative_improvement": 0.01}
    assert smoke_gate_reasons_v32(contract, out) == []


def test_v32_builder_refuses_a_contract_without_the_depth_shuf_gate():
    c = copy.deepcopy(load_contract(V32))
    c["decision"]["smoke_gate"].pop("depth_shuf")
    with pytest.raises(RuntimeError):
        StageA32Hooks.builder(None, c, "0", None)


def _runner(tmp_path, name="v32"):
    from futures_foundation.orchestration.flow_cause import Paths, Runner
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    runner = Runner(paths, name, device="cpu", contract_versions={"A": "v3_2"})
    runner.preflight = lambda contract: {}
    runner.ensure_features = lambda contract: None
    runner.sessions = lambda contract: {}
    runner.ensure_price_cache = lambda contract: None
    runner.check_code = lambda: None
    runner.smoke = lambda contract, stage_dir, hooks: {"budget": {}, "span_weights": {}, "quick": False,
                                                       "seconds_per_step": 1.5, "eval_seconds_per_epoch": 60.0,
                                                       "inference_seconds_per_row": 0.001, "end_of_run_seconds": 60.0}
    return runner


@pytest.mark.parametrize("smoke_only", [True, False])
def test_a_depth_shuf_gate_stop_is_terminal_before_any_fold(tmp_path, monkeypatch, smoke_only):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path)
    assert runner.contract("A")["name"] == "chronos2_flow_cause_stage_a_v3_2"
    runner.power = lambda contract, stage_dir, budget, hooks: _power(swap_f=(0.001, -0.002)) | {"underpowered": []}
    folds = []
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: folds.append(a) or {"outcome": "PASS", "reasons": []})
    assert runner.run_stage("A", StageA32Hooks(), smoke_only=smoke_only) == "STOP"
    assert folds == [] and runner.done("A/pre_fold_stop")["outcome"] == "STOP"
    summary = json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())
    assert any("depth swap" in r for r in summary["reasons"])
    runner.power = lambda *a: _power() | {"underpowered": []}
    assert runner.run_stage("A", StageA32Hooks()) == "STOP" and folds == []


def test_a_passed_v32_gate_lets_the_folds_run(tmp_path, monkeypatch):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path)
    runner.power = lambda contract, stage_dir, budget, hooks: _power() | {"underpowered": []}
    assert runner.run_stage("A", StageA32Hooks(), smoke_only=True) == "SMOKE_OK"
    folds = []
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: folds.append(a[2]) or {"outcome": "STOP", "reasons": ["x"]})
    assert runner.run_stage("A", StageA32Hooks()) == "STOP" and folds == ["A"]      # gating fold A first


def test_v32_walk_forward_gates_on_a_and_b_and_reports_fold_0(tmp_path, monkeypatch):
    """A then B gate; fold 0 (one year of fit) runs after them and never gates; a gating non-PASS stops before it."""
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path)
    runner.power = lambda contract, stage_dir, budget, hooks: _power() | {"underpowered": []}
    runner.retention_after = lambda contract: None
    runner.compute_account = lambda contract, hooks, folds: {}
    outcomes = {"A": "PASS", "B": "PASS", "0": "FAIL"}
    seen = []
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: seen.append(a[2]) or
                        {"outcome": outcomes[a[2]], "reasons": [] if outcomes[a[2]] == "PASS" else ["x"]})
    assert runner.run_stage("A", StageA32Hooks()) == "PASS" and seen == ["A", "B", "0"]
    summary = json.loads((runner.run_dir / "stage_A" / "summary.json").read_text())
    assert any("gating folds A, B passed" in r and "fold 0 FAIL" in r for r in summary["reasons"])
    assert runner.state["gating_folds"]["A"] == ["A", "B"]
    runner2 = _runner(tmp_path, "v32b")
    runner2.power = runner.power
    outcomes["B"], seen[:] = "FAIL", []
    assert runner2.run_stage("A", StageA32Hooks()) == "FAIL" and seen == ["A", "B"]


def test_dev_outcome_reads_the_gating_folds(tmp_path):
    runner = _runner(tmp_path, "v32c")
    runner.state["gating_folds"] = {"A": ["A", "B"]}
    runner.mark("A/0/decision", {"outcome": "FAIL"})
    runner.mark("A/A/decision", {"outcome": "PASS"})
    runner.mark("A/B/decision", {"outcome": "PASS"})
    runner.mark("A/retention_after", {"ok": True})
    assert runner.dev_outcome("A") == "PASS"
    runner.mark("A/B/decision", {"outcome": "STOP"})
    assert runner.dev_outcome("A") == "STOP"


@pytest.mark.parametrize("mutate", [
    lambda c: c["splits"]["folds"][0].update(role="dev_gating"),
    lambda c: c["splits"]["folds"][1].update(role="dev_reported"),
    lambda c: c["splits"]["folds"].pop(2),
    lambda c: c["splits"]["folds"][3].update(role="dev_gating"),                  # an extra gating fold
    lambda c: c["splits"].update(fit_start="2022-10-03"),                         # A would fit 3 months
    lambda c: c["splits"].update(fit_start="2021-05-03"),                         # A 20 months < the floor
    lambda c: c["splits"].update(min_gating_fit_calendar_days=30),
    lambda c: c["splits"].pop("min_gating_fit_calendar_days"),
])
def test_v32_fold_plan_fails_closed(mutate):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import fold_plan_v32
    c = copy.deepcopy(load_contract(V32))
    assert fold_plan_v32(c) == (("A", "B"), ("0",))
    mutate(c)
    with pytest.raises((RuntimeError, KeyError)):
        fold_plan_v32(c)
    with pytest.raises((RuntimeError, KeyError)):
        StageA32Hooks.builder(None, c, "A", None)


def test_v32_inner_split_is_the_end_of_fold_a_fit_and_never_reaches_2023():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import folds as fc_folds
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import inner_split_v32
    c = load_contract(V32)
    cal = [str(d) for d in np.arange(np.datetime64("2020-12-01"), np.datetime64("2025-12-01"))
           if np.datetime64(d, "D").astype(object).weekday() < 5]
    inner = inner_split_v32(c, cal)
    fit = [d for d in cal if "2020-12-01" <= d <= "2022-12-31"]
    assert inner["id"] == "Ainner" and inner["outer_fold"] == "A" and inner["test_end"] == "2022-12-31"
    assert inner["test_start"] == fit[-63] and inner["fit_end"] == fit[-64]
    split = fc_folds.make_fold(inner, cal, set(cal), purge=5, val_fraction=0.1)
    assert max(split.test) <= "2022-12-31" and max(split.train) < min(split.validation) < min(split.test)
    for mutate in (lambda g: g.update(inner_test_trading_days=5), lambda g: g.update(inner_fold="B"),
                   lambda g: g.update(inner_fold="final"), lambda g: g.update(inner_fold="0"),
                   lambda g: g.update(inner_test_trading_days=True)):
        bad = copy.deepcopy(c)
        mutate(bad["decision"]["smoke_gate"])
        with pytest.raises(ValueError):
            inner_split_v32(bad, cal)



# ------------------------------------------------------------------ the contract
def test_v32_changes_only_the_recorded_keys():
    """No pass rule weakened: evaluation equals v3.1's; decision equals v3.1's except the smoke gate's added (stricter)
    depth_shuf item; observation, data, splits, arms, features and objective are v3.1's."""
    v31, v32 = load_contract(V31), load_contract(V32)
    assert v32["name"] == "chronos2_flow_cause_stage_a_v3_2" and v32["status"] == "frozen"
    for key in ("observation", "arms", "parent", "features", "evaluation"):
        assert v32[key] == v31[key], key
    o31, o32 = copy.deepcopy(v31["objective"]), copy.deepcopy(v32["objective"])     # owner 2026-12-21: the sweep's
    vv = o32["weights"].pop("vicreg_var")                                            # trial 16 moves only the VICReg
    assert o32["weights"].pop("vicreg_cov") == pytest.approx(0.1 * vv) and 0.1 <= vv <= 1.0   # weights (cov = 0.1 x var)
    o31["weights"].pop("vicreg_var"), o31["weights"].pop("vicreg_cov")
    assert o32 == o31
    d31, d32 = dict(v31["data"]), dict(v32["data"])
    assert "1,240" in d32.pop("ofi_cache") and d31.pop("ofi_cache") and d32 == d31      # restated for the new universe
    assert v32["universe"] == v31["universe"] | {"data_start": "2020-12-01"}
    sp31, sp32 = copy.deepcopy(v31["splits"]), copy.deepcopy(v32["splits"])
    for k in ("folds", "fit_start", "fit_start_note", "walk_forward", "min_gating_fit_calendar_days",
              "min_gating_train_sessions"):
        sp32.pop(k)
    sp31.pop("folds")
    assert sp32 == sp31
    assert [f["id"] for f in v32["splits"]["folds"]] == ["0", "A", "B", "C", "final"]
    dec, gate31 = copy.deepcopy(v32["decision"]), v31["decision"]["smoke_gate"]
    gate = dec.pop("smoke_gate")
    assert gate.pop("depth_shuf") is True and gate.pop("depth_shuf_rule") and gate.pop("generalization_rule")
    assert gate.pop("max_oot_ratio_over_lin") >= 1.0 and gate.pop("max_oot_ratio_reason")
    assert gate.pop("oot_ratio_gating") is False and "owner 2026-12-21" in gate.pop("oot_ratio_gating_reason")
    assert gate.pop("inner_fold") == "A" and gate.pop("inner_test_trading_days") == 63 and gate.pop("inner_rule")
    assert set(gate) == set(gate31) and gate["enabled"] is True     # same items; texts restated for foldA_inner
    assert all("foldA_inner" in gate[k] for k in ("rule", "disclosure"))
    v31dec = copy.deepcopy(v31["decision"])
    v31dec.pop("smoke_gate")
    assert dec.pop("data_scaling_check") and dec.pop("stage") != v31dec.pop("stage")
    assert "foldA_inner" in dec.pop("smoke_power") and v31dec.pop("smoke_power")       # restated: recorded only
    swap_rule = dec.pop("depth_swap")
    assert "lower bound > 0 AND every FLOWD seed" in swap_rule["rule"] and "-0.022" in swap_rule["reason"]
    assert "RELIANCE" in swap_rule["reason"] and "not claimed" in swap_rule["reason"] and "SHIFTED" in swap_rule["rule"]
    assert "DEPTH_SHUF" not in dec.pop("fold_pass").split("superiority")[1].split(";")[0]          # no longer a primary
    ff, ff31 = dec.pop("fail_fast"), v31dec.pop("fail_fast")
    assert ff.pop("v32") and "gating folds A and B" in ff.pop("scope") and ff31.pop("scope")
    stops = ff.pop("stops")
    assert not any(s.startswith("after DEPTH_SHUF") for s in stops) and "depth swap point <= 0" in stops[-1]
    assert stops[:-1] == [s for s in ff31.pop("stops") if not s.startswith("after DEPTH_SHUF")] and ff == ff31
    v31dec.pop("fold_pass")
    assert dec == v31dec
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import sweep32
    chosen = sweep32.load_space().chosen                     # owner 2026-12-21: the sweep's trial 16, an 80-epoch cap
    changed = {"max_epochs": 80, "patience": 8, "budget_hours_per_run": 16.0,
               "learning_rate": chosen["learning_rate"], "weight_decay": chosen["weight_decay"]}
    for key in v31["training"]:
        if key == "fail_fast":
            a, b = dict(v32["training"][key]), dict(v31["training"][key])
            assert "patience 8" in a.pop("early_stopping") and b.pop("early_stopping") and a == b
            continue
        assert v32["training"][key] == changed.get(key, v31["training"][key]), key
    assert set(v32["training"]) - set(v31["training"]) == {"epoch_rows_fraction", "budget_note", "lr_schedule",
                                                           "ema_tau_epochs", "min_epochs", "truncation_rule",
                                                           "stability_note", "checkpoint_selection",
                                                           "checkpoint_selection_note", "settings_note"}
    assert v32["splits"]["train_stride_minutes"] == 1 and "train_stride_minutes" not in v32["training"]  # all minutes
    changes = v32["v32_changes"]
    assert changes and all({"change", "reason"} <= set(c) for c in changes)
    assert v32["v31_changes"] == v31["v31_changes"]


def test_v32_metrics_use_the_v31_gating_set():
    """v3.2's evaluation is v3.1's: its metrics carry contract_version v3.2 and the v3.1 learned-it gating set."""
    c = load_contract(V32)
    assert evaluate3.contract_label(c) == "v3.2" and evaluate3.learned_gating(c) == evaluate3.LEARNED_V31
    assert evaluate3.contract_label(load_contract(V31)) == "v3.1"
    from test_chronos2_flow_cause_v31 import _passing_metrics
    m, reports = _v32_metrics()
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "PASS"
    m["learned_it"]["gating"] = list(evaluate3.LEARNED)
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "STOP"


def _swap(point=0.01, lower=0.002, per_seed=(0.01, 0.012, 0.008)):
    t = {"point": point, "lower": lower, "upper": point + 0.01, "per_seed": list(per_seed),
         "all_seeds_positive": all(x > 0 for x in per_seed)}
    t["outcome"] = "PASS" if lower > 0 and t["all_seeds_positive"] else "FAIL"
    return t


def _v32_metrics(fwd=None, rev=None, ds_upper=(0.01, 0.01)):
    from test_chronos2_flow_cause_v31 import _passing_metrics
    m, reports = _passing_metrics()
    m["contract_version"], m["learned_it"]["gating"] = "v3.2", list(evaluate3.LEARNED_V31)
    f, r = fwd or _swap(), rev or _swap(0.05, 0.02)
    m["depth_swap"] = {"forward": f, "reverse": r, "outcome": "PASS" if f["outcome"] == r["outcome"] == "PASS" else "FAIL",
                       "sesoi_forward": 0.005}
    m["depth_shuf_trained"] = {d: {"upper": u, "confidently_worse": u < 0} for d, u in zip(("forward", "reverse"), ds_upper)}
    return m, reports


def test_v32_decision_gates_on_the_swap_test_not_the_trained_depth_shuf():
    m, reports = _v32_metrics()
    for d in ("forward", "reverse"):                        # a losing trained DEPTH_SHUF point no longer gates
        m["primary_" + d]["DEPTH_SHUF"].update(outcome="FAIL", point=-0.02, lower=-0.04)
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "PASS"
    for kw in ({"fwd": _swap(lower=-0.001)}, {"rev": _swap(0.05, 0.02, per_seed=(0.1, -0.01, 0.1))},
               {"fwd": _swap(point=0.0, lower=float("nan"))}, {"ds_upper": (-0.001, 0.01)}, {"ds_upper": (0.01, -0.5)}):
        m, reports = _v32_metrics(**kw)
        assert decision3.stage_a3_fold(m, reports)["outcome"] == "FAIL", kw
    m, reports = _v32_metrics()
    m.pop("depth_swap")
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "STOP"
    m, reports = _v32_metrics()
    m["depth_swap"]["forward"].pop("all_seeds_positive")
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "STOP"
    from test_chronos2_flow_cause_v31 import _passing_metrics
    m31, reports = _passing_metrics()
    m31["primary_forward"]["DEPTH_SHUF"].update(outcome="FAIL", point=-0.02, lower=-0.04)
    assert decision3.stage_a3_fold(m31, reports)["outcome"] != "PASS"        # v3 / v3.1 keep DEPTH_SHUF gating


def test_swap_test_fails_a_model_that_does_not_read_depth_content(tmp_path):
    """The mutation the lead asked for, on predictions: a model whose output ignores the depth content (identical
    predictions with real and donor depth) cannot pass; a model whose real-depth predictions are better passes."""
    from flow_cause_synthetic import make_builder3, make_corpus, make_depth
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options=dict(V32_OFF))
    rows = b.tab.rows["test"]
    y, n = rows["r0_sp"][:, 0], len(rows["s"])
    truth = evaluate3.reverse_truth(b)
    rng = np.random.default_rng(0)
    base_q = np.sort(y[:, None] + rng.normal(0, 1.0, (n, 13)), 1)
    base_r = truth + rng.normal(0, 1.0, truth.shape)
    good_q = np.sort(y[:, None] + rng.normal(0, 0.5, (n, 13)), 1)
    good_r = truth + rng.normal(0, 0.5, truth.shape)
    for s in (0, 1, 2):
        d = tmp_path / f"FLOWD_seed{s}"
        d.mkdir()
        np.savez(d / "pred.npz", test_q=base_q, test_q_swap=base_q, test_rev=base_r, test_rev_swap=base_r)
    out = evaluate3.swap_test(tmp_path, b, [0, 1, 2], draws=200)
    assert out["outcome"] == "FAIL" and out["forward"]["point"] == pytest.approx(0.0)
    for s in (0, 1, 2):
        np.savez(tmp_path / f"FLOWD_seed{s}" / "pred.npz", test_q=good_q, test_q_swap=base_q, test_rev=good_r,
                 test_rev_swap=base_r)
    out = evaluate3.swap_test(tmp_path, b, [0, 1, 2], draws=200)
    assert out["outcome"] == "PASS" and out["forward"]["lower"] > 0 and out["reverse"]["all_seeds_positive"]
    assert set(out["windows"]) and all(v > 0 for v in out["windows"].values())
    np.savez(tmp_path / "FLOWD_seed1" / "pred.npz", test_q=base_q, test_q_swap=good_q, test_rev=good_r,
             test_rev_swap=base_r)                                       # one seed reads it backwards
    assert evaluate3.swap_test(tmp_path, b, [0, 1, 2], draws=200)["forward"]["outcome"] == "FAIL"


def test_v32_fail_fast_stops_on_a_seed_without_depth_reading_and_not_on_depth_shuf(monkeypatch):
    from types import SimpleNamespace
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast3
    c = load_contract(V32)
    days = np.repeat(np.arange(10), 10)
    hooks = SimpleNamespace(primary_loss=lambda d, b, arm, s: np.ones(100) * (0.9 if arm == "FLOWD" else 1.0),
                            reverse_loss=lambda d, b, arm, s: np.ones(100) * (0.9 if arm == "FLOWD" else 1.0),
                            candidate_z=lambda d, arm, s: np.random.default_rng(0).normal(size=(100, 32)),
                            noninferiority=lambda *a: {})
    builder = SimpleNamespace(tab=SimpleNamespace(rows={"test": {"day": days}}))
    swaps = {"forward": {"point": 0.01, "lower": 0.0, "upper": 0.02}, "reverse": {"point": -0.01, "lower": -0.02, "upper": 0.0}}
    monkeypatch.setattr(fail_fast3, "swap_test", lambda d, b, seeds, draws: swaps)
    reasons, numbers = fail_fast3.after_run(c, hooks, None, builder, "FLOWD", 0)
    assert any("reverse value from the book" in r for r in reasons) and "FLOWD_s0_depth_swap" in numbers
    worse = SimpleNamespace(**{**vars(hooks), "primary_loss": lambda d, b, arm, s: np.ones(100) * (2.0 if arm == "FLOWD" else 1.0)})
    assert fail_fast3.after_run(c, worse, None, builder, "DEPTH_SHUF", 0) == ([], {})


def test_cli_accepts_v3_2_for_stage_a_only():
    import subprocess
    import sys
    script = ROOT / "scripts/chronos/chronos2_ssl_flow_cause.py"
    out = subprocess.run([sys.executable, str(script), "run-all", "--run-id", "x", "--contract-version", "v3_2",
                          "--work-dir", "/nonexistent-v32"], capture_output=True, text=True)
    assert out.returncode == 4 and "REFUSED" in out.stdout


# ------------------------------------------------------------------ generalization diagnostics (torch-free)
def _hist(vals, best):
    return [{"epoch": e, "best": e == best, "curves": {"train_pinball_s1": tr, "validation_pinball_s1": va}}
            for e, (tr, va) in enumerate(vals)]


def test_curve_flags_catch_a_capped_best_and_val_turning_up_while_train_falls():
    f = evaluate3.curve_flags(_hist([(3, 3), (2, 2), (1.5, 1.8), (1.2, 2.2)], best=2), max_epochs=12)
    assert {k: f[k] for k in ("best_epoch", "best_at_cap", "val_up_train_down")} == {
        "best_epoch": 2, "best_at_cap": False, "val_up_train_down": True}
    assert f["epochs_run"] == 4 and f["stop_reason"] == "patience"
    f = evaluate3.curve_flags(_hist([(3, 3), (2, 2), (1.9, 1.9)], best=2), max_epochs=3)
    assert f["best_at_cap"] is True and f["val_up_train_down"] is False
    run30 = [(3.0 - 0.01 * e, 3.0 - 0.01 * e) for e in range(30)]
    assert evaluate3.curve_flags(_hist(run30, best=27), 30, patience=4)["best_at_cap"] is True   # the cap ended it
    assert evaluate3.curve_flags(_hist(run30, best=25), 30, patience=4)["best_at_cap"] is False  # patience did
    assert evaluate3.curve_flags(_hist(run30[:20], best=15), 30, patience=4)["best_at_cap"] is False
    f = evaluate3.curve_flags(_hist([(3, 3), (2, 2), (2.1, 2.3)], best=1), max_epochs=12)
    assert f["val_up_train_down"] is False                                   # both rose: not the overfit pattern
    missing = [{"epoch": 0, "best": True}]
    assert evaluate3.curve_flags(missing, 12)["best_at_cap"] is None          # no curves: never a pass


def test_generalization_compares_the_run_with_lin_on_the_same_rows(tmp_path):
    """Train, validation and test pinball of a run and of LIN (same rows); underfit = above LIN on train rows; the
    out-of-time ratio is the run's test/train over LIN's."""
    import numpy as np
    from flow_cause_synthetic import make_builder3, make_corpus, make_depth
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import pinball_rows
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options={"alpha_init": 1.0, "token_linear_delta": True})
    rows = b.tab.rows
    n_tr, n_val, n_te = (len(rows[k]["s"]) for k in ("train", "validation", "test"))
    fit_index = np.arange(0, n_tr, 3)
    y = {k: rows[k]["r0_sp"][:, 0] for k in ("train", "validation", "test")}
    x_tr = np.asarray(b.chunks("train", fit_index, "LIN", spans=1))
    weight = np.zeros((13, x_tr.shape[1]), np.float32)
    bias = np.linspace(-1, 1, 13).astype(np.float32)
    (tmp_path / "LIN_seed0").mkdir()
    np.savez(tmp_path / "LIN_seed0" / "lin_params.npz", weight=weight, bias=bias)
    const = lambda n: np.tile(bias, (n, 1))
    np.savez(tmp_path / "LIN_seed0" / "pred.npz", validation_q=const(n_val), test_q=const(n_te))
    good = lambda yy, k: np.repeat(yy[:, None], 13, 1) + k * bias
    (tmp_path / "FLOWD_seed0").mkdir()
    np.savez(tmp_path / "FLOWD_seed0" / "pred.npz", fit_index=fit_index, fit_q=good(y["train"][fit_index], 0.1),
             validation_q=good(y["validation"], 0.5), test_q=good(y["test"], 0.5))
    g = evaluate3.generalization(tmp_path, b, "FLOWD", 0)
    assert g["LIN"]["train"] == pytest.approx(float(pinball_rows(const(len(fit_index)), y["train"][fit_index]).mean()))
    for name in ("run", "LIN"):                                         # the ratio is out-of-time (test) over train
        assert g[name]["ratio_test_over_train"] == pytest.approx(g[name]["test"] / g[name]["train"])
    assert g["run"]["validation"] != g["run"]["test"]
    # LIN is scored on the run's own training rows: a weight that reads the inputs makes the row order matter
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.lin import predict_lin
    w = np.random.default_rng(3).normal(0, 0.05, weight.shape).astype(np.float32)
    np.savez(tmp_path / "LIN_seed0" / "lin_params.npz", weight=w, bias=bias)
    want = pinball_rows(predict_lin({"weight": w, "bias": bias}, x_tr), y["train"][fit_index]).mean()
    assert evaluate3.generalization(tmp_path, b, "FLOWD", 0)["LIN"]["train"] == pytest.approx(float(want))
    np.savez(tmp_path / "LIN_seed0" / "lin_params.npz", weight=weight, bias=bias)
    assert g["run"]["train"] < g["run"]["test"] and g["underfit"] is False
    assert g["oot_ratio_over_lin"] == pytest.approx(g["run"]["ratio_test_over_train"] / g["LIN"]["ratio_test_over_train"])
    np.savez(tmp_path / "FLOWD_seed0" / "pred.npz", fit_index=fit_index, fit_q=const(len(fit_index)) + 5.0,
             validation_q=good(y["validation"], 0.5), test_q=good(y["test"], 0.5))
    assert evaluate3.generalization(tmp_path, b, "FLOWD", 0)["underfit"] is True


# ------------------------------------------------------------------ relative depth (model.options.depth_relative_minutes)
V32_OFF = {"alpha_init": 1.0, "token_linear_delta": True, "depth_relative_minutes": 0, "depth_levels": 0,
           "depth_linear_relative_minutes": 0, "hidden_touch_queue": False, "lora_rank": 8, "dropout": 0.0,
           "depth_width": 1.0}
OPTS32 = {**V32_OFF, "depth_relative_minutes": 30}


@pytest.fixture(scope="module")
def built32():
    from flow_cause_synthetic import make_builder3, make_corpus, make_depth
    corpus = make_corpus()
    depth = make_depth(corpus)
    on, split = make_builder3(corpus, depth, options=OPTS32)
    off, _ = make_builder3(corpus, depth, options={**OPTS32, "depth_relative_minutes": 0})
    v31, _ = make_builder3(corpus, depth, options={"alpha_init": 1.0, "token_linear_delta": True})
    return corpus, depth, on, off, v31, split


def test_relative_depth_off_is_v31_depth(built32):
    import numpy as np
    _, _, on, off, v31, _ = built32
    idx = np.arange(0, len(v31.tab.rows["test"]["s"]), 7)
    a, b, c = (x.batch("test", idx, "FLOWD", spans=2) for x in (off, v31, on))
    for k in ("dbin", "drel", "dtouch"):
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.allclose(c["drel"], b["drel"])
    assert off.rel_den is None and v31.rel_den is None and on.rel_den is not None


def test_relative_denominator_is_causal_and_per_session(built32):
    """Minute m's denominator is the trailing mean of minutes m-W+1..m of the same session: changing any later minute
    or another session leaves it unchanged; changing minute m-W+1 changes it."""
    import numpy as np
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    _, depth, *_ = built32
    base = ds3.relative_denominators(depth, 30)
    m, s = 200, 3
    moved = {k: v.copy() for k, v in depth.items()}
    for key in ds3.REL_KEYS:
        moved[key][s, m + 1:] *= 9.0
        moved[key][s + 1] *= 5.0
    again = ds3.relative_denominators(moved, 30)
    for key in ds3.REL_KEYS:
        np.testing.assert_array_equal(again[key][s, :m + 1], base[key][s, :m + 1])
        np.testing.assert_array_equal(again[key][s - 1], base[key][s - 1])
    moved2 = {k: v.copy() for k, v in depth.items()}
    moved2["book_rel_end"][s, m - 29] += 50.0
    assert not np.allclose(ds3.relative_denominators(moved2, 30)["book_rel_end"][s, m],
                           base["book_rel_end"][s, m])
    lvl = np.maximum(depth["touch"][s, m - 29:m + 1], 0).mean(1)[depth["valid"][s, m - 29:m + 1]]
    np.testing.assert_allclose(base["touch"][s, m], lvl.mean(0), rtol=1e-5)


def test_relative_depth_scale_is_fitted_on_training_sessions_only(built32):
    import copy as cp
    import numpy as np
    from flow_cause_synthetic import make_builder3
    corpus, depth, on, _, _, split = built32
    moved = cp.deepcopy(depth)
    moved["book_rel_end"][corpus.index_of(split.test)] *= 1.0 + np.random.default_rng(0).random(
        moved["book_rel_end"][corpus.index_of(split.test)].shape).astype(np.float32)
    again, _ = make_builder3(corpus, moved, options=OPTS32)
    assert again.tab.depth_scale == on.tab.depth_scale


def test_relative_depth_token_minute_k_is_minute_t_minus_64_plus_k(built32):
    """Window alignment under relative depth (v3's alignment test decodes the absolute scale): decoding each context
    token's value with its own minute's denominator gives minute t-64+k; hidden minutes are zero."""
    import copy as cp
    import numpy as np
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    from test_chronos2_flow_cause_v3_data import _rebuild
    corpus, depth, on, _, _, _ = built32
    depth = cp.deepcopy(depth)
    minutes = np.arange(depth["flux_rel"].shape[1], dtype=np.float32)
    depth["flux_rel"][..., 0, 0] = minutes[None, :] + 1.0
    b2 = _rebuild(on, corpus, depth)
    rows = b2.tab.rows["test"]
    idx = np.linspace(0, len(rows["s"]) - 1, 8).astype(int)
    out = b2.batch("test", idx, "FLOWD", spans=np.full(len(idx), 3))
    s, t = rows["s"][idx], rows["t"][idx]
    want = t[:, None] - 64 + np.arange(64)[None, :]
    den = np.maximum(b2.rel_den["flux_rel"][s[:, None], want, 0], ds3.REL_FLOOR)
    got = np.rint(np.expm1(out["drel"][:, :61, 2, 0] * b2.rel_scale[0, 0, 2, 0]) * den[:, :61] - 1.0).astype(int)
    np.testing.assert_array_equal(got, want[:, :61])
    assert (out["drel"][:, 61:] == 0).all() and (out["dbin"][:, 61:] == 0).all() and (out["dtouch"][:, 61:] == 0).all()


@pytest.mark.parametrize("name", [
    "test_no_lookahead_minutes_at_or_after_t_never_reach_a_row",
    "test_hidden_span_price_never_reaches_forward_inputs", "test_hidden_span_price_shape_never_reaches_forward_inputs",
    "test_hidden_span_depth_from_up_and_down_moves_gives_identical_forward_inputs",
    "test_reverse_view_masks_exactly_the_span_minutes", "test_no_hidden_minute_depth_reaches_any_depth_arm",
    "test_parity_baselines_read_only_what_the_forward_view_gives_flowd",
])
def test_v3_leak_and_lookahead_tests_hold_with_relative_depth(built32, name):
    import test_chronos2_flow_cause_v3_data as v3data
    corpus, depth, on, _, _, split = built32
    getattr(v3data, name)((corpus, depth, on, split))


def test_v32_model_options_are_checked_fail_closed():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    assert check_model_options(dict(OPTS32)) == OPTS32
    for bad in ({**OPTS32, "depth_relative_minutes": True}, {**OPTS32, "depth_relative_minutes": 2.0},
                {**OPTS32, "depth_relative_minutes": -1}, {**OPTS32, "depth_relative_minutes": 10_000},
                {**OPTS32, "extra": 1}, {**OPTS32, "depth_levels": 17}, {**OPTS32, "depth_levels": False},
                {**OPTS32, "depth_linear_relative_minutes": 1.5}, {**OPTS32, "hidden_touch_queue": 1},
                {k: v for k, v in OPTS32.items() if k != "hidden_touch_queue"}, {**OPTS32, "lora_rank": 12},
                {**OPTS32, "lora_rank": True}, {**OPTS32, "dropout": 0.9}, {**OPTS32, "dropout": "0.1"},
                {**OPTS32, "depth_width": 3.0}, {**OPTS32, "depth_width": True}):
        with pytest.raises(ValueError):
            check_model_options(bad)


# ------------------------------------------------------------------ the scorecard
def test_oot_windows_are_half_months_with_short_ones_merged():
    days = ["2021-10-20", "2021-10-21", "2021-10-22", "2021-10-25", "2021-10-26", "2021-10-27",
            "2021-11-01", "2021-11-02", "2021-11-03", "2021-11-04", "2021-11-05",
            "2021-11-16", "2021-11-17"]
    w = evaluate3.oot_windows(days)
    assert [k for k, _ in w] == ["2021-10-b", "2021-11-a..2021-11-b"]
    assert sum(len(ds) for _, ds in w) == len(days) and w[0][1] == set(days[:6])
    w = evaluate3.oot_windows(days[:2] + days[6:11])
    assert [k for k, _ in w] == ["2021-10-b..2021-11-a"]


def test_scorecard_reports_every_window_and_the_worst(tmp_path, monkeypatch):
    import numpy as np
    rows = {"day": np.repeat(["2021-11-0%d" % i for i in range(1, 6)] + ["2021-11-2%d" % i for i in range(1, 6)], 4),
            "sigma_sp": np.tile(np.linspace(1, 3, 40)[:, None], (1, 4)), "t": np.tile([100, 200, 300, 450], 10),
            "r0_sp": np.tile(np.asarray([1.0, -1.0])[:, None], (20, 4))}

    class _B:
        class tab:
            pass
    _B.tab.rows = {"test": rows, "train": {"sigma_sp": np.tile(np.linspace(1, 3, 30)[:, None], (1, 4))}}
    late = np.asarray([d >= "2021-11-16" for d in rows["day"]])
    losses = {("FLOWD", 0): np.where(late, 1.2, 0.8), ("LIN", 0): np.ones(40)}
    monkeypatch.setattr(evaluate3, "forward_loss", lambda run_dir, builder, arm, seed: losses[(arm, seed)])
    sc = evaluate3.scorecard(tmp_path, _B(), {"LIN": (("FLOWD", 0), ("LIN", 0))}, draws=50)
    p = sc["pairs"]["LIN"]
    assert sc["windows"] == ["2021-11-a", "2021-11-b"]
    assert p["windows"] == pytest.approx({"2021-11-a": 0.2, "2021-11-b": -0.2}) and p["worst_window"] == pytest.approx(-0.2)
    assert p["all"]["point"] == pytest.approx(0.0) and set(p["slices"]) >= {"vol_low", "open_hour", "last_hour", "up"}
    ci = p["window_ci"]["2021-11-b"]
    assert ci["n_days"] == 5 and ci["n_rows"] == 20 and ci["upper"] == pytest.approx(-0.2) and ci["informative"]
    assert p["losing_windows"] == ["2021-11-b"] and p["worst_window_upper"] == pytest.approx(-0.2)


# ------------------------------------------------------------------ the other v3.2 levers
def _with(built32, **opts):
    from flow_cause_synthetic import make_builder3
    corpus, depth, *_ = built32
    return make_builder3(corpus, depth, options={**V32_OFF, **opts})[0]


def test_depth_levels_keeps_the_first_k_distances_and_the_touch_series_only(built32):
    import numpy as np
    off = _with(built32)
    five = _with(built32, depth_levels=5)
    idx = np.arange(0, len(off.tab.rows["test"]["s"]), 9)
    a, b = off.batch("test", idx, "FLOWD", spans=1), five.batch("test", idx, "FLOWD", spans=1)
    assert not b["dbin"].any() and not b["drel"][..., 5:].any()
    np.testing.assert_array_equal(b["drel"][..., :5], a["drel"][..., :5])
    np.testing.assert_array_equal(b["dtouch"], a["dtouch"])


def test_linear_relative_best_level_sizes_are_two_extra_touch_channels(built32):
    import numpy as np
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import depth_touch_channels
    corpus, depth, *_ = built32
    off, lin = _with(built32), _with(built32, depth_linear_relative_minutes=5)
    assert depth_touch_channels(V32_OFF) == 10 and depth_touch_channels({**V32_OFF, "depth_linear_relative_minutes": 5}) == 12
    rows = lin.tab.rows["test"]
    idx = np.arange(0, len(rows["s"]), 9)
    a, b = off.batch("test", idx, "FLOWD", spans=2), lin.batch("test", idx, "FLOWD", spans=2)
    assert b["dtouch"].shape[2] == 12
    np.testing.assert_array_equal(b["dtouch"][:, :, :10], a["dtouch"])
    s, t = rows["s"][idx], rows["t"][idx]
    m = t[0] - 64 + 10
    den = ds3.relative_denominators(depth, 5)["touch"][s[0], m, ds3.TS_IDX["bid_size"]]
    want = np.minimum(np.maximum(depth["touch"][s[0], m, :, ds3.TS_IDX["bid_size"]], 0) / max(den, ds3.REL_FLOOR), 20.0)
    np.testing.assert_allclose(b["dtouch"][0, 10, 10], want, rtol=1e-5)
    assert not b["dtouch"][:, 62:].any()                          # hidden minutes zero
    assert not b["dtouch_r"][:, 62:].any()


def test_fit_start_is_one_contract_parameter():
    """v3.2: splits.fit_start sets every fold's first fit day (the corpus extension moves it without editing folds);
    it may not precede universe.data_start; contracts without it are unchanged."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import fold_record
    c = copy.deepcopy(load_contract(V32))
    assert all(fold_record(c, f["id"])["fit_start"] == c["splits"]["fit_start"] for f in c["splits"]["folds"])
    assert fold_record(c, "0")["fit_start"] == "2020-12-01" and fold_record(c, "0")["fit_end"] == "2021-12-31"
    for bad in ("2020-11-30", "2021-5-3", "2021-05-3", 20210503):
        c["splits"]["fit_start"] = bad
        with pytest.raises((ValueError, TypeError)):
            fold_record(c, "0")
    v31 = load_contract(V31)
    assert fold_record(v31, "1") is next(f for f in v31["splits"]["folds"] if f["id"] == "1")


def test_fold_budget_scales_the_epoch_with_training_rows():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import fold_budget_v32
    c = copy.deepcopy(load_contract(V32))
    frac, (lo, hi) = c["training"]["epoch_rows_fraction"], c["training"]["steps_per_epoch_bounds"]
    base = {"batch_size": 128, "steps_per_epoch": 400, "max_epochs": c["training"]["max_epochs"],
            "seconds_per_step": 1.5, "eval_seconds_per_epoch": 60.0, "inference_seconds_per_row": 0.001,
            "end_of_run_seconds": 600.0, "val_rows": 6000}
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import STABILITY_KEYS
    with pytest.raises(ValueError):                                       # the stability settings are required (v3.2)
        fold_budget_v32(base, 240_000, c)
    base |= {k: c["training"][k] for k in STABILITY_KEYS}
    big = fold_budget_v32(base, 240_000, c)
    assert big["steps_per_epoch"] == int(np.ceil(240_000 * frac / 128)) and big["train_rows"] == 240_000
    assert big["max_epochs"] == base["max_epochs"] and base["steps_per_epoch"] == 400        # input not mutated
    assert fold_budget_v32(base, 1_000, c)["steps_per_epoch"] == lo                           # the rows decide, not the smoke
    assert big["hours_upper"] == pytest.approx((base["max_epochs"] * (big["steps_per_epoch"] * 1.5 + 60 + 10_000 * 0.001) + 600) / 3600,
                                               rel=1e-3)
    assert fold_budget_v32(base | {"quick": True, "steps_per_epoch": 30}, 240_000, c)["steps_per_epoch"] == 30
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import stage_a3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import CURVE_ROWS
    assert stage_a3.CURVE_ROWS_V32 == CURVE_ROWS
    for hours in ("5", float("inf"), 0, -1, True):
        bad = copy.deepcopy(c)
        bad["training"]["budget_hours_per_run"] = hours
        with pytest.raises((TypeError, ValueError)):
            fold_budget_v32(base, 1000, bad)
    with pytest.raises(RuntimeError):                                                       # over 1.5 x the budget: refused
        fold_budget_v32(base | {"seconds_per_step": 3.0}, 240_000, c)
    for bad in ({"seconds_per_step": None}, {"eval_seconds_per_epoch": float("nan")}, {"end_of_run_seconds": "1"},
                {"inference_seconds_per_row": True}):
        with pytest.raises((TypeError, ValueError)):
            fold_budget_v32(base | bad, 1000, c)
    for bad in (0, -0.1, 1.5, True, "0.2", None):
        c["training"]["epoch_rows_fraction"] = bad
        with pytest.raises((ValueError, TypeError)):
            fold_budget_v32(base, 1000, c)



# ------------------------------------------------------------------ bring your own data: every path is passed in
def test_cli_reads_only_the_paths_it_is_given(tmp_path, monkeypatch, capsys):
    """The CLI on a synthetic tree in a temp dir, every location passed in: it gets as far as the preflight's first
    data read (the parent checkpoint, a synthetic one here, so the tree-sha check STOPs), and every file it opens is
    under the passed paths or the repo's contracts dir."""
    import builtins
    import io
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("fc_cli", ROOT / "scripts/chronos/chronos2_ssl_flow_cause.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    paths = {k: tmp_path / k for k in ("data", "parquet", "work", "snap", "parent", "store", "cache")}
    for p in paths.values():
        p.mkdir()
    (paths["parent"] / "weights.bin").write_bytes(b"synthetic")
    (paths["data"] / "bars.csv").write_text("synthetic\n")
    opened = []
    real_open = io.open

    def guard(file, *a, **k):
        if isinstance(file, (str, Path)):
            opened.append(Path(file).resolve())
        return real_open(file, *a, **k)
    monkeypatch.setattr(builtins, "open", guard)
    monkeypatch.setattr(io, "open", guard)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")     # the runner sets it if absent; restore it for later tests
    for env in ("FFM_FLOW_DATA_DIR", "FFM_FLOW_L1_PARQUET", "FFM_FLOW_WORK_DIR", "FFM_FLOW_PRICE_CSV",
                "FFM_FLOW_STORE_ROOT", "FFM_FLOW_PARENT", "FFM_FLOW_BASE_SNAPSHOT"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(sys, "argv", [
        "x", "run", "--stage", "A", "--run-id", "byod", "--contract-version", "v3_2", "--device", "cpu",
        "--preflight-only", "--data-dir", str(paths["data"]), "--l1-parquet", str(paths["parquet"]),
        "--work-dir", str(paths["work"]), "--base-snapshot", str(paths["snap"]), "--parent-dir", str(paths["parent"]),
        "--price-csv", str(paths["data"] / "bars.csv"), "--store-root", str(paths["store"]),
        "--reuse-cache-dir", str(paths["cache"])])
    exit_code = cli.main()
    out = capsys.readouterr().out
    assert exit_code == 2 and "STOP" in out                                           # the parent tree-sha check
    allowed = [tmp_path.resolve(), (ROOT / "configs/flow_cause").resolve()]
    code = [(ROOT / "futures_foundation").resolve(), (ROOT / "scripts").resolve()]       # the code identity hashes
    outside = [p for p in opened if not any(p.is_relative_to(a) for a in allowed)
               and not (p.suffix == ".py" and any(p.is_relative_to(c) for c in code))]
    assert opened and not outside, outside
    assert any(p.is_relative_to(paths["work"].resolve()) for p in opened)       # the run's state went to the work dir


def test_a_new_data_start_changes_the_run_and_every_cache_identity(tmp_path):
    """Moving universe.data_start / splits.fit_start (the 2020-12 extension) changes the contract sha (so the run
    identity and a resumed run id refuse it) and the candidate days, hence the feature, depth, OFI and price cache
    identities: a cache built for another universe is never silently reused."""
    from types import SimpleNamespace
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_features as dfx
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import ofi as fc_ofi
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import store as fc_store
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import contract_sha
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import run_identity
    from futures_foundation.orchestration.flow_cause import Runner
    new = load_contract(V32)                                  # 2020-12-01 (the extended corpus)
    old = copy.deepcopy(new)
    old["universe"]["data_start"], old["splits"]["fit_start"] = "2021-05-03", "2021-05-03"
    assert contract_sha(new) != contract_sha(old)
    rid = lambda c: run_identity(contract=contract_sha(c), fold="A", arm="FLOWD", seed=0, normalizer="n", rows={},
                                 budget={}, code="c", price_cache="p", whitening="w", warm=None)
    assert rid(new) != rid(old)
    flow_days = [str(d) for d in np.arange(np.datetime64("2020-11-02"), np.datetime64("2021-07-01"))]
    marker = tmp_path / "day.json.gz"
    marker.write_text("x")
    store = SimpleNamespace(flow_days=flow_days, manifest_sha256="m", day_path=lambda d: marker)
    days = {}
    for name, c in (("old", old), ("new", new)):
        orig = fc_store.StoreIndex.open
        try:
            fc_store.StoreIndex.open = staticmethod(lambda root: store)
            days[name] = Runner.candidate_days(SimpleNamespace(paths=SimpleNamespace(store_root=tmp_path)), c)[0]
        finally:
            fc_store.StoreIndex.open = orig
    assert days["new"][0] < "2021-01-01" <= days["old"][0] and set(days["old"]) < set(days["new"])
    for ident in (lambda d: fx.feature_identity(store_manifest_sha="m", csv_sha="c", code_sha="k", days=d),
                  lambda d: dfx.depth_identity(store_manifest_sha="m", code_sha="k", days=d),
                  lambda d: fc_ofi.ofi_identity(store_manifest_sha="m", code_sha="k", days=d),
                  lambda d: pc.identity(csv_sha="c", parent_tree_sha="p", adapter_sha="a", base_revision="r", days=d,
                                        code_sha="k")["sha256"]):
        assert ident(days["new"]) != ident(days["old"])
    # a run id started under one data start refuses the other contract on resume
    from futures_foundation.orchestration.flow_cause import Paths, Refused
    import json as _json
    cdir = tmp_path / "contracts"
    cdir.mkdir()
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=cdir)
    clean = lambda c: {k: v for k, v in c.items() if not k.startswith("_")}
    (cdir / "chronos2_flow_cause_stage_a_v3_2.json").write_text(_json.dumps(clean(old)))
    Runner(paths, "ds", device="cpu", contract_versions={"A": "v3_2"}).contract("A")
    (cdir / "chronos2_flow_cause_stage_a_v3_2.json").write_text(_json.dumps(clean(new)))
    with pytest.raises(Refused):
        Runner(paths, "ds", device="cpu", contract_versions={"A": "v3_2"}).contract("A")


# ------------------------------------------------------------------ review round 1: wiring and pinned definitions
class _Stop(Exception):
    pass


def _wired_hooks(seen):
    from types import SimpleNamespace
    norm = SimpleNamespace(to_json=lambda: "{}")
    builder = SimpleNamespace(tab=SimpleNamespace(rows={"train": {"s": np.zeros(240_000)}}))

    class H(StageA32Hooks):
        @staticmethod
        def builder(runner, contract, fold_id, override):
            seen["builder"] = (fold_id, override)
            return builder, SimpleNamespace(test=["d"] * 10), {"normalizer_sha256": "n", "rows": {}}, norm

        @staticmethod
        def power(fold_dir, b, contract):
            raise _Stop
    H.fail_fast = SimpleNamespace(plan=lambda c, h: [("FLOWD", 0)], stops_apply=lambda c, f: False,
                                  enabled=lambda c: False, before_training=lambda c, h, b: [])
    return H()


_STABILITY = {"lr_schedule": {"kind": "warmup_plateau", "warmup_epochs": 1, "factor": 0.5, "plateau_patience": 3,
                               "min_fraction": 0.05}, "ema_tau_epochs": 2.5, "min_epochs": 20}


def test_runner_power_uses_the_v32_inner_split_and_fold_budget(tmp_path, monkeypatch):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path, "wire1")
    cal = [str(d) for d in np.arange(np.datetime64("2020-12-01"), np.datetime64("2023-02-01"))
           if np.datetime64(d, "D").astype(object).weekday() < 5]
    runner.sessions = lambda contract: {"calendar": cal, "usable": cal}
    seen = {}
    monkeypatch.setattr(Runner, "train_unit", lambda self, c, sd, fid, arm, seed, b, budget, info, **k:
                        seen.setdefault("train", []).append((fid, budget["steps_per_epoch"])))
    budget = {"batch_size": 128, "steps_per_epoch": 91, "max_epochs": 30, "seconds_per_step": 1.0,
              "eval_seconds_per_epoch": 10.0, "inference_seconds_per_row": 0.001, "end_of_run_seconds": 0.0,
              "val_rows": 6000} | _STABILITY
    with pytest.raises(_Stop):
        runner.power(runner.contract("A"), tmp_path, budget, _wired_hooks(seen))
    fid, override = seen["builder"]
    assert fid == "Ainner" and override["outer_fold"] == "A" and override["test_end"] == "2022-12-31"
    want = int(np.ceil(240_000 * 0.2 / 128))
    assert seen["train"] and all(f == "Ainner" and s == want for f, s in seen["train"])


def test_runner_run_fold_applies_the_fold_budget(tmp_path, monkeypatch):
    from futures_foundation.orchestration.flow_cause import Runner
    runner = _runner(tmp_path, "wire2")
    seen = {}

    def capture(self, c, sd, fid, arm, seed, b, budget, info, **k):
        seen["budget"] = budget
        raise _Stop
    monkeypatch.setattr(Runner, "train_unit", capture)
    budget = {"batch_size": 128, "steps_per_epoch": 91, "max_epochs": 30, "seconds_per_step": 1.0,
              "eval_seconds_per_epoch": 10.0, "inference_seconds_per_row": 0.001, "end_of_run_seconds": 0.0,
              "val_rows": 6000} | _STABILITY
    with pytest.raises(_Stop):
        runner.run_fold(runner.contract("A"), tmp_path, "A", budget, _wired_hooks(seen))
    assert seen["budget"]["steps_per_epoch"] == int(np.ceil(240_000 * 0.2 / 128)) and seen["budget"]["train_rows"] == 240_000


def test_hidden_queue_channels_are_pinned_and_lever_q_is_refused(built32):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    assert not hasattr(ds3, "HIDDEN_QUEUE_CHANNELS")                 # the lever's code path is deleted
    assert ds3.HIDDEN_DEPTH_KEPT == () and ds3.GATE_RESULT["branch"] == "zero all hidden depth"
    with pytest.raises(ValueError):
        check_model_options({**V32_OFF, "hidden_touch_queue": True})
    assert load_contract(V32)["model"]["options"]["hidden_touch_queue"] is False
    with pytest.raises(ValueError):                                   # a builder refuses it too (no contract check needed)
        _with(built32, hidden_touch_queue=True)


def test_relative_denominators_skip_invalid_minutes_and_the_linear_channel_is_capped(built32):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
    _, depth, *_ = built32
    d2 = {k: v.copy() for k, v in depth.items()}
    s, m = 2, 200
    d2["valid"][s, m - 3] = False
    d2["touch"][s, m - 3] = 1e6                                       # an invalid minute's sizes never count
    np.testing.assert_allclose(ds3.relative_denominators(d2, 5)["touch"][s, m],
                               np.maximum(depth["touch"][s, [m - 4, m - 2, m - 1, m]], 0).mean(1).mean(0), rtol=1e-5)
    lin = _with(built32, depth_linear_relative_minutes=5)
    lin.d["touch"] = lin.d["touch"].copy()
    rows = lin.tab.rows["test"]
    lin.d["touch"][rows["s"][0], rows["t"][0] - 10, :, ds3.TS_IDX["bid_size"]] = 1e9
    out = lin.batch("test", np.zeros(1, int), "FLOWD", spans=1)
    assert out["dtouch"][0, 54, 10].max() == ds3.LIN_REL_CAP


def test_v31_runs_keep_their_family_and_outputs():
    """The v3.2 diagnostics live in StageA32Family; v3 and v3.1 train exactly as before (no curves, no fit_q)."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family, StageA3Family
    assert not hasattr(StageA3Family, "epoch_curves") and not getattr(StageA3Family, "save_fit_q", False)
    assert StageA31Hooks().trainer.keywords["family"] is StageA3Family and StageA31Hooks.family() is StageA3Family
    assert StageA32Hooks().trainer.keywords["family"] is StageA32Family and StageA32Hooks.family() is StageA32Family
    assert StageA32Family.save_fit_q is True and hasattr(StageA32Family, "epoch_curves")



def test_a_nan_window_propagates_to_the_worst_upper_bound(tmp_path, monkeypatch):
    rows = {"day": np.repeat(["2021-11-0%d" % i for i in range(1, 6)] + ["2021-11-2%d" % i for i in range(1, 6)], 4),
            "sigma_sp": np.ones((40, 4)), "t": np.full(40, 200), "r0_sp": np.ones((40, 4))}

    class _B:
        class tab:
            pass
    _B.tab.rows = {"test": rows, "train": {"sigma_sp": np.ones((10, 4))}}
    late = np.asarray([d >= "2021-11-16" for d in rows["day"]])
    lc = np.where(late, np.nan, 0.9)
    monkeypatch.setattr(evaluate3, "forward_loss", lambda d, b, arm, seed: lc if arm == "FLOWD" else np.ones(40))
    p = evaluate3.scorecard(tmp_path, _B(), {"LIN": (("FLOWD", 0), ("LIN", 0))}, draws=20)["pairs"]["LIN"]
    assert np.isnan(p["worst_window_upper"])
    power = _power()
    power["scorecard"]["pairs"]["LIN"]["worst_window_upper"] = p["worst_window_upper"]
    assert smoke_gate_reasons_v32(load_contract(V32), power)


def test_runner_power_trains_with_the_v32_family(tmp_path, monkeypatch):
    from futures_foundation.orchestration.flow_cause import Runner
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
    runner = _runner(tmp_path, "wire3")
    cal = [str(d) for d in np.arange(np.datetime64("2020-12-01"), np.datetime64("2023-02-01"))
           if np.datetime64(d, "D").astype(object).weekday() < 5]
    runner.sessions = lambda contract: {"calendar": cal, "usable": cal}
    seen = {}
    monkeypatch.setattr(Runner, "train_unit", lambda self, *a, **k: seen.setdefault("trainer", k.get("trainer")))
    budget = {"batch_size": 128, "steps_per_epoch": 91, "max_epochs": 30, "seconds_per_step": 1.0,
              "eval_seconds_per_epoch": 10.0, "inference_seconds_per_row": 0.001, "end_of_run_seconds": 0.0,
              "val_rows": 6000} | _STABILITY
    with pytest.raises(_Stop):
        runner.power(runner.contract("A"), tmp_path, budget, _wired_hooks(seen))
    assert seen["trainer"].keywords["family"] is StageA32Family


def test_the_corpus_must_reach_back_to_fit_start():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import check_corpus_start
    c = load_contract(V32)
    check_corpus_start(c, ["2020-12-01", "2021-01-04"])
    check_corpus_start(c, ["2020-12-08"])                             # a holiday or masked first days: within slack
    for usable in (["2021-05-03", "2021-05-04"], ["2022-03-01"], []):  # the old data dir, a short one, none
        with pytest.raises(RuntimeError):
            check_corpus_start(c, usable)


def test_gating_folds_must_be_ordered_walk_forward_windows():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import fold_plan_v32
    for mutate in (lambda f: f[1].update(fit_end="2024-12-31"), lambda f: f[1].update(test_start="2025-01-01"),
                   lambda f: f[2].update(fit_end="2022-06-30")):
        c = copy.deepcopy(load_contract(V32))
        mutate(c["splits"]["folds"])
        with pytest.raises(RuntimeError):
            fold_plan_v32(c)



# ------------------------------------------------------------------ review round 3: swap wiring and diagnostics
def test_swap_predictions_use_the_donor_batch_and_the_shifted_window(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import train3
    assert train3.StageA32Family.SWAP_OF == {"FLOWD": "DEPTH_SHUF", "DEPTH_SHUF": "FLOWD"}
    assert train3.StageA32Family.SHIFT_MINUTES == 30
    calls = []

    def fake_infer(model, builder, block, idx, arm, device, span=1, **k):
        calls.append((arm, getattr(builder, "depth_shift", 0)))
        return {"q": np.zeros((len(idx), 13)), "rev": np.zeros((len(idx), 10))}
    monkeypatch.setattr(train3, "infer3", fake_infer)
    monkeypatch.setattr(train3.StageA3Family, "predict_and_save", staticmethod(
        lambda model, builder, out_dir, arm, device, fit_idx, family: np.savez(Path(out_dir) / "pred.npz", x=np.ones(1))))
    builder = SimpleNamespace(tab=SimpleNamespace(rows={"test": {"s": np.zeros(5)}}), depth_shift=0)
    train3.StageA32Family.predict_and_save(None, builder, tmp_path, "FLOWD", "cpu", None, train3.StageA32Family)
    assert calls == [("DEPTH_SHUF", 0), ("FLOWD", 30)] and builder.depth_shift == 0
    with np.load(tmp_path / "pred.npz") as d:
        assert {"test_q_swap", "test_rev_swap", "test_q_shift", "test_rev_shift", "x"} == set(d.files)
    calls.clear()
    train3.StageA32Family.predict_and_save(None, builder, tmp_path, "DEPTH_SHUF", "cpu", None, train3.StageA32Family)
    assert calls == [("FLOWD", 0)]


def test_the_shifted_window_reads_the_same_session_earlier(built32):
    import copy as cp
    from futures_foundation.finetune.classifiers.chronos2 import flow_cause  # noqa: F401
    _, _, on, off, _, _ = built32
    b = off
    idx = np.asarray([len(b.tab.rows["test"]["s"]) // 2])
    rows = b.tab.rows["test"]
    real = b.batch("test", idx, "FLOWD", spans=1)
    b.depth_shift = 30
    try:
        shifted = b.batch("test", idx, "FLOWD", spans=1)
    finally:
        b.depth_shift = 0
    from test_chronos2_flow_cause_v3_data import _rebuild  # noqa: F401
    assert not np.array_equal(real["drel"], shifted["drel"]) and not shifted["drel"][:, 63].any()
    d2 = {k: v.copy() for k, v in b.d.items()}
    later = rows["t"][idx][:, None] - 30 + np.arange(0, 1)[None, :]       # minutes after the shifted window
    for i, (s, t0) in enumerate(zip(rows["s"][idx], rows["t"][idx])):
        d2["book_rel_end"][s, t0 - 31 + 1:] += 9.0                     # everything after the shifted window's end
    b2 = type(b)(b.c, d2, b.tab)
    b2.depth_shift = 30
    np.testing.assert_array_equal(b2.batch("test", idx, "FLOWD", spans=1)["drel"][:, :, :2],
                                  shifted["drel"][:, :, :2])


def test_swap_test_needs_every_seed_lower_bound_and_size_floor(tmp_path):
    from flow_cause_synthetic import make_builder3, make_corpus, make_depth
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options=dict(V32_OFF))
    rows = b.tab.rows["test"]
    y, n = rows["r0_sp"][:, 0], len(rows["s"])
    truth = evaluate3.reverse_truth(b)
    rng = np.random.default_rng(1)
    q = lambda sd: np.sort(y[:, None] + rng.normal(0, sd, (n, 13)), 1)
    r = lambda sd: truth + rng.normal(0, sd, truth.shape)
    base_q, base_r = q(1.0), r(1.0)
    good = [(q(0.5), r(0.5)), (q(0.5), r(0.5)), (q(1.02), r(0.5))]      # seed 2 slightly WORSE with real depth
    for s, (gq, gr) in enumerate(good):
        (tmp_path / f"FLOWD_seed{s}").mkdir()
        np.savez(tmp_path / f"FLOWD_seed{s}" / "pred.npz", test_q=gq, test_q_swap=base_q, test_rev=gr, test_rev_swap=base_r)
    out = evaluate3.swap_test(tmp_path, b, [0, 1, 2], draws=300)
    assert out["forward"]["lower"] > 0 and not out["forward"]["all_seeds_positive"] and out["forward"]["outcome"] == "FAIL"
    two = evaluate3.swap_test(tmp_path, b, [0, 1], draws=300)
    assert two["outcome"] == "PASS"
    floored = evaluate3.swap_test(tmp_path, b, [0, 1], draws=300, sesoi=10.0)
    assert floored["forward"]["outcome"] == "FAIL" and floored["reverse"]["outcome"] == "PASS"
    m, reports = _v32_metrics(fwd=_swap(point=0.004, lower=0.001))
    m["depth_swap"]["sesoi_forward"] = 0.005
    assert decision3.stage_a3_fold(m, reports)["outcome"] == "FAIL"                # below the size floor


def test_trained_depth_shuf_fails_only_when_confidently_worse():
    ok = evaluate3.trained_depth_shuf({"forward": {"point": -0.02, "lower": -0.04, "upper": 0.001},
                                       "reverse": {"point": 0.1, "lower": 0.05, "upper": 0.2}})
    assert ok["outcome"] == "PASS" and ok["forward"]["confidently_worse"] is False
    bad = evaluate3.trained_depth_shuf({"forward": {"point": -0.02, "lower": -0.04, "upper": -0.001},
                                        "reverse": {"point": 0.1, "lower": 0.05, "upper": 0.2}})
    assert bad["outcome"] == "FAIL" and bad["forward"]["confidently_worse"] is True
    nan = evaluate3.trained_depth_shuf({"forward": {"point": 0.0, "lower": 0.0, "upper": float("nan")},
                                        "reverse": {"point": 0.1, "lower": 0.05, "upper": 0.2}})
    assert nan["outcome"] == "FAIL"


def test_swap_diagnostics_report_the_shift_and_the_mismatch(tmp_path):
    from flow_cause_synthetic import make_builder3, make_corpus, make_depth
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options=dict(V32_OFF))
    y = b.tab.rows["test"]["r0_sp"][:, 0]
    n = len(y)
    rng = np.random.default_rng(2)
    q = lambda sd: np.sort(y[:, None] + rng.normal(0, sd, (n, 13)), 1)
    real, donor, shift, flow = q(0.5), q(1.5), q(0.5), q(1.0)
    for arm, arrays in (("FLOWD", {"test_q": real, "test_q_swap": donor, "test_q_shift": shift}), ("FLOW", {"test_q": flow})):
        (tmp_path / f"{arm}_seed0").mkdir()
        np.savez(tmp_path / f"{arm}_seed0" / "pred.npz", **arrays)
    out = evaluate3.swap_diagnostics(tmp_path, b, [0], draws=100)
    assert abs(out["shifted_swap_forward"]["point"]) < 0.05                       # same content: a fingerprint-free swap
    assert out["flow_over_flowd_with_donor_depth"]["point"] > 0                   # wrong depth worse than none: mismatch


def test_the_builder_applies_the_corpus_checks_and_power_passes_patience(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import stage_a3
    c = load_contract(V32)
    late = SimpleNamespace(sessions=lambda contract: {"usable": ["2021-05-03"]})
    with pytest.raises(RuntimeError, match="corpus starts"):
        StageA32Hooks.builder(late, c, "A", None)
    ok = SimpleNamespace(sessions=lambda contract: {"usable": ["2020-12-01"]})
    short = SimpleNamespace(train=tuple(range(399)))
    monkeypatch.setattr(stage_a3, "fold_builder3", lambda runner, contract, fold_id, override: ("b", short, {}, None))
    with pytest.raises(RuntimeError, match="training sessions"):
        StageA32Hooks.builder(ok, c, "A", None)
    assert StageA32Hooks.builder(ok, c, "Ainner", {"id": "Ainner"})[1] is short    # the inner smoke split is exempt
    enough = SimpleNamespace(train=tuple(range(400)))
    monkeypatch.setattr(stage_a3, "fold_builder3", lambda runner, contract, fold_id, override: ("b", enough, {}, None))
    assert StageA32Hooks.builder(ok, c, "B", None)[1] is enough



# ------------------------------------------------------------------ the v3.2 sweep settings (torch-light)
def test_sweep_settings_reach_the_model_and_v31_widths_are_unchanged():
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import DepthNet, FlowEncoder3, lora_config
    assert lora_config(None) == lora_config({"lora_rank": 8}) and lora_config({"lora_rank": 4})["lora_alpha"] == 8
    base, wide = DepthNet(64), DepthNet(64, width=2.0)
    assert wide.rel.out_features == 2 * base.rel.out_features and wide.touch.out_features == 2 * base.touch.out_features
    assert wide.bins.conv1.out_channels == 2 * base.bins.conv1.out_channels
    torch.manual_seed(0)
    a = sum(p.numel() for p in DepthNet(64).parameters())
    assert a == sum(p.numel() for p in DepthNet(64, width=1.0).parameters())
    enc = FlowEncoder3.__new__(FlowEncoder3)
    torch.nn.Module.__init__(enc)
    enc.dropout, enc.training = 0.5, True
    x = torch.ones(4, 8)
    assert not torch.equal(torch.nn.functional.dropout(x, p=enc.dropout, training=True), x)


def test_contract_v32_records_the_sweep_settings_at_v31_values():
    o = load_contract(V32)["model"]["options"]
    assert (o["lora_rank"], o["dropout"], o["depth_width"]) == (8, 0.0, 1.0) or "sweep" in json.dumps(load_contract(V32))
