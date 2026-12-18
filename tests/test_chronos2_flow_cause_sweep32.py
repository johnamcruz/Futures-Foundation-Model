"""Contract v3.2 settings sweep logic (torch-free): the space, how a trial enters the contract, the objective and its
hard constraints, the pick, and the iteration stride."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import sweep32
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract

V32 = Path(__file__).resolve().parents[1] / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json"


class _Trial:
    def __init__(self):
        self.seen = {}

    def suggest_float(self, name, lo, hi, log=False):
        self.seen[name] = ("float", lo, hi, log)
        return lo

    def suggest_categorical(self, name, choices):
        self.seen[name] = ("cat", tuple(choices))
        return choices[-1]


def test_the_space_is_the_lead_spec_around_the_frozen_design():
    t = _Trial()
    p = sweep32.suggest(t)
    assert t.seen["learning_rate"] == ("float", pytest.approx(9e-5), pytest.approx(9e-4), True)
    assert t.seen["lora_rank"] == ("cat", (4, 8, 16)) and t.seen["depth_width"] == ("cat", (0.5, 1.0, 2.0))
    assert t.seen["vicreg_var"][1:3] == (0.1, 1.0) and t.seen["vicreg_cov"][1:3] == (0.01, 0.1)
    assert t.seen["dropout"][1:3] == (0.0, 0.2) and t.seen["span1_weight"][1:3] == (0.4, 0.8)
    c = load_contract(V32)
    cur = sweep32.CURRENT
    assert cur["learning_rate"] == c["training"]["learning_rate"] and cur["lora_rank"] == c["model"]["options"]["lora_rank"]
    assert (cur["vicreg_var"], cur["vicreg_cov"]) == (c["objective"]["weights"]["vicreg_var"], c["objective"]["weights"]["vicreg_cov"])
    assert sweep32.span_weights(cur["span1_weight"]) == pytest.approx(c["training"]["span_weights"])
    assert set(p) == set(sweep32.SPACE)


def test_apply_moves_only_the_settings():
    c = load_contract(V32)
    budget = {"learning_rate": 3e-4, "span_weights": {}, "batch_size": 128}
    params = {"learning_rate": 1e-4, "lora_rank": 16, "vicreg_var": 0.5, "vicreg_cov": 0.05, "dropout": 0.1,
              "depth_width": 2.0, "span1_weight": 0.7}
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    c2, b2 = sweep32.apply(params, c, budget)
    assert c["model"]["options"]["lora_rank"] == 8 and budget["learning_rate"] == 3e-4          # inputs not mutated
    check_model_options(c2["model"]["options"])
    assert (c2["model"]["options"]["lora_rank"], c2["model"]["options"]["dropout"], c2["model"]["options"]["depth_width"]) == (16, 0.1, 2.0)
    assert b2["learning_rate"] == 1e-4 and b2["span_weights"]["1"] == 0.7 and sum(b2["span_weights"].values()) == pytest.approx(1)
    assert c2["objective"]["weights"]["vicreg_var"] == 0.5 and c2["objective"]["weights"]["pinball"] == c["objective"]["weights"]["pinball"]
    for key in ("observation", "data", "splits", "evaluation", "decision", "arms"):
        assert c2[key] == c[key], key
    with pytest.raises(ValueError):
        sweep32.apply({**params, "max_epochs": 99}, c, budget)
    with pytest.raises(ValueError):
        sweep32.span_weights(1.0)


GATE = {"skill_vs_lin": 0.01, "worst_window_upper_vs_lin": 0.002, "swap_forward_lower": 0.004, "swap_floor": 0.005,
        "swap_reverse_lower": 0.02, "underfit": False, "reverse_vs_rev_price": 0.3}


def _ev(gate=None, **kw):
    base = dict(worst_window_vs_lin=-0.01, swap_forward=0.02, swap_reverse=0.1, rank=20.0, rank_min=16,
                best_at_cap=False, oot_ratio_over_lin=1.02, max_ratio=1.06, gate=dict(GATE, **(gate or {})))
    return sweep32.evaluate(**{**base, **kw})


def test_objective_and_hard_constraints():
    r = _ev()
    assert r["feasible"] and r["value"] == pytest.approx(0.01)
    for kw in ({"rank": 15.9}, {"best_at_cap": True}, {"best_at_cap": None}, {"oot_ratio_over_lin": 1.07},
               {"swap_forward": float("nan")}, {"rank": True}, {"worst_window_vs_lin": None}):
        r = _ev(**kw)
        assert not r["feasible"] and r["value"] == float("-inf"), kw
    assert not _ev(swap_reverse=float("nan"))["feasible"]                      # the reverse swap is a gate item now


@pytest.mark.parametrize("gate", [{"skill_vs_lin": -0.001}, {"worst_window_upper_vs_lin": -0.001},
                                  {"swap_forward_lower": 0.0}, {"swap_floor": 0.03}, {"swap_reverse_lower": 0.0},
                                  {"underfit": True}, {"underfit": None}, {"reverse_vs_rev_price": 0.0},
                                  {"skill_vs_lin": float("nan")}, {"reverse_vs_rev_price": True}])
def test_the_smoke_gate_items_are_constraints(gate):
    r = _ev(gate=gate)
    assert not r["feasible"] and r["value"] == float("-inf")


def test_a_missing_gate_is_infeasible():
    assert not sweep32.evaluate(worst_window_vs_lin=0.0, swap_forward=0.02, swap_reverse=0.1, rank=20.0, rank_min=16,
                                best_at_cap=False, oot_ratio_over_lin=1.0, max_ratio=1.06)["feasible"]
    g = dict(GATE)
    g.pop("underfit")
    assert not sweep32.evaluate(worst_window_vs_lin=0.0, swap_forward=0.02, swap_reverse=0.1, rank=20.0, rank_min=16,
                                best_at_cap=False, oot_ratio_over_lin=1.0, max_ratio=1.06, gate=g)["feasible"]


def test_top_feasible_and_the_pick():
    trials = [{"number": 0, "state": "COMPLETE", "value": 0.01, "attrs": {"feasible": True}},
              {"number": 1, "state": "COMPLETE", "value": 0.05, "attrs": {"feasible": True}},
              {"number": 2, "state": "PRUNED", "value": None, "attrs": {}},
              {"number": 3, "state": "COMPLETE", "value": float("-inf"), "attrs": {"feasible": False}},
              {"number": 4, "state": "COMPLETE", "value": 0.03, "attrs": {"feasible": True}}]
    assert [t["number"] for t in sweep32.top_feasible(trials, 5)] == [1, 4, 0]
    assert sweep32.pick({1: [0.05, -0.01], 4: [0.03, 0.02], 0: [0.01, 0.01]})["number"] == 4
    assert sweep32.pick({1: [0.05, float("-inf")], 0: [0.01, 0.01]})["number"] == 0       # infeasible on seed 1
    assert sweep32.pick({3: [0.02, 0.02], 1: [0.02, 0.02]})["number"] == 1
    with pytest.raises(RuntimeError):
        sweep32.pick({1: [0.05, float("-inf")]})


def test_pruner_value_and_iteration_stride():
    assert sweep32.pruner_value({"curves": {"validation_pinball_s1": 0.11}}) == pytest.approx(-0.11)
    assert sweep32.pruner_value({}) == float("-inf")
    rows = {"day": np.repeat(["2022-01-03", "2022-01-04"], 8), "j": np.tile(np.arange(8), 2), "s": np.arange(16)}
    out = sweep32.iteration_stride(rows, 2)
    assert len(out["s"]) == 8 and all(len(np.unique(out["j"][out["day"] == d] % 2)) == 1 for d in np.unique(out["day"]))
    assert sweep32.iteration_stride(rows, 1) is rows


def test_the_sweep_reads_nothing_after_fold_a_fit():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import inner_split_v32
    c = load_contract(V32)
    cal = [str(d) for d in np.arange(np.datetime64("2020-12-01"), np.datetime64("2025-12-01"))
           if np.datetime64(d, "D").astype(object).weekday() < 5]
    assert inner_split_v32(c, cal)["test_end"] == "2022-12-31"
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "inner_split_v32" in text and "hooks.builder(r, self.contract, inner[\"id\"], inner)" in text


def test_the_contract_preregisters_one_walk_forward_on_the_chosen_settings():
    s = load_contract(V32)["settings_sweep"]
    assert "ONCE" in s["preregistration"] and "no retuning" in s["preregistration"]
    assert "nothing from 2023 on" in s["protocol"] and "seed 2 at stride 1" in s["protocol"]



def test_search_trials_record_the_cap_and_the_rescore_enforces_it():
    assert (sweep32.SEARCH_EPOCHS, sweep32.SEARCH_WARMUP) == (20, 6)
    r = _ev(best_at_cap=True, enforce_cap=False)
    assert r["feasible"] and r["hit_cap"] is True and r["cap_enforced"] is False
    assert not _ev(best_at_cap=True, enforce_cap=True)["feasible"]
    assert not _ev(rank=10.0, enforce_cap=False)["feasible"] and not _ev(oot_ratio_over_lin=1.2, enforce_cap=False)["feasible"]
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "max_epochs=sweep32.SEARCH_EPOCHS" in text and "enforce_cap=False" in text
    s = load_contract(V32)["settings_sweep"]
    assert "20 epochs" in s["protocol"] and "40 epochs / patience 5 (cap enforced)" in s["protocol"] and s["bias"]



def test_rescore_and_confirm_with_fallback():
    top = [{"number": 7, "value": 0.03}, {"number": 2, "value": 0.02}]
    calls = []
    scores = {"2": [0.02, 0.01]}                                  # resumable: 2 already re-scored
    out = sweep32.rescore(top, lambda t: calls.append(t["number"]) or {"value": 0.05}, scores)
    assert calls == [7] and out == {"2": [0.02, 0.01], "7": [0.03, 0.05]}
    chosen = sweep32.pick({int(k): v for k, v in out.items()})
    assert chosen["order"] == [7, 2]
    res = {7: {"value": float("-inf"), "feasible": False, "infeasible_reasons": ["cap"]}, 2: {"value": 0.01, "feasible": True}}
    conf = sweep32.confirm_with_fallback(chosen["order"], lambda n: res[n])
    assert conf["frozen"] == 2 and [x["number"] for x in conf["tried"]] == [7, 2]
    none = sweep32.confirm_with_fallback([7], lambda n: res[7])
    assert none["frozen"] is None and "base design stays" in none["note"]


def test_resume_helpers():
    assert sweep32.sampler_seed(20261217, 0) != sweep32.sampler_seed(20261217, 3)
    assert sweep32.needs_base_trial([])
    assert sweep32.needs_base_trial([{"state": "RUNNING", "params": dict(sweep32.CURRENT)}])     # a crashed trial 0
    assert not sweep32.needs_base_trial([{"state": "PRUNED", "params": dict(sweep32.CURRENT)}])
    assert not sweep32.needs_base_trial([{"state": "WAITING", "params": dict(sweep32.CURRENT)}])


def test_stride_offsets_differ_by_session_and_top_needs_feasible():
    days = [f"2022-01-{d:02d}" for d in range(3, 31)]
    rows = {"day": np.repeat(days, 4), "j": np.tile(np.arange(4), len(days)), "s": np.arange(4 * len(days))}
    out = sweep32.iteration_stride(rows, 4)
    assert len(out["s"]) == len(days) and len(set(out["j"].tolist())) > 1       # offsets vary across sessions
    trials = [{"number": 0, "state": "COMPLETE", "value": 0.5, "attrs": {"feasible": False}}]
    assert sweep32.top_feasible(trials, 5) == []



def test_remaining_constraint_gaps_are_closed():
    assert not _ev(collapse_ok=False)["feasible"] and not _ev(collapse_ok=None)["feasible"]
    assert not _ev(oot_ratio_over_lin=0.0)["feasible"] and not _ev(oot_ratio_over_lin=-1.0)["feasible"]
    assert not _ev(max_ratio=float("inf"))["feasible"] and not _ev(rank_min=None)["feasible"]
    assert not _ev(gate={"swap_floor": 0.0})["feasible"]
