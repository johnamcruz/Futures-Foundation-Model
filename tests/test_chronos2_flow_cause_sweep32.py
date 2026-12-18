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
    assert t.seen["lora_rank"] == ("cat", (4, 8, 16))
    assert t.seen["vicreg_var"][1:3] == (0.1, 1.0) and t.seen["dropout"][1:3] == (0.0, 0.2)
    assert set(t.seen) == set(sweep32.SPACE) == {"learning_rate", "lora_rank", "vicreg_var", "dropout"}   # 2026-12-18
    assert sweep32.N_TRIALS == 16 and sweep32.PRUNING == "none" and sweep32.MAX_SWEEP_HOURS == 72.0
    c = load_contract(V32)
    cur = sweep32.expand(sweep32.CURRENT)                 # the base design, expanded, is the contract's
    assert cur["learning_rate"] == c["training"]["learning_rate"] and cur["lora_rank"] == c["model"]["options"]["lora_rank"]
    assert (cur["vicreg_var"], cur["vicreg_cov"]) == pytest.approx(
        (c["objective"]["weights"]["vicreg_var"], c["objective"]["weights"]["vicreg_cov"]))
    assert cur["depth_width"] == c["model"]["options"]["depth_width"] == 1.0
    assert sweep32.span_weights(cur["span1_weight"]) == pytest.approx(c["training"]["span_weights"])
    assert set(p) == set(sweep32.SPACE)
    e = sweep32.expand({"learning_rate": 1e-4, "lora_rank": 4, "vicreg_var": 0.8, "dropout": 0.1})
    assert e["vicreg_cov"] == pytest.approx(0.08) and (e["depth_width"], e["span1_weight"]) == (1.0, 0.55)
    for bad in ({"learning_rate": 1e-4}, dict(sweep32.CURRENT, depth_width=2.0)):
        with pytest.raises(ValueError):
            sweep32.expand(bad)


def test_apply_moves_only_the_settings():
    c = load_contract(V32)
    budget = {"learning_rate": 3e-4, "span_weights": {}, "batch_size": 128}
    params = {"learning_rate": 1e-4, "lora_rank": 16, "vicreg_var": 0.5, "dropout": 0.1}
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    c2, b2 = sweep32.apply(params, c, budget)
    assert c["model"]["options"]["lora_rank"] == 8 and budget["learning_rate"] == 3e-4          # inputs not mutated
    check_model_options(c2["model"]["options"])
    assert (c2["model"]["options"]["lora_rank"], c2["model"]["options"]["dropout"], c2["model"]["options"]["depth_width"]) == (16, 0.1, 1.0)
    assert b2["learning_rate"] == 1e-4 and b2["span_weights"]["1"] == 0.55 and sum(b2["span_weights"].values()) == pytest.approx(1)
    assert c2["objective"]["weights"]["vicreg_cov"] == pytest.approx(0.05)
    assert c2["objective"]["weights"]["vicreg_var"] == 0.5 and c2["objective"]["weights"]["pinball"] == c["objective"]["weights"]["pinball"]
    for key in ("observation", "data", "splits", "evaluation", "decision", "arms"):
        assert c2[key] == c[key], key
    with pytest.raises(ValueError):
        sweep32.apply({**params, "max_epochs": 99}, c, budget)
    with pytest.raises(ValueError):
        sweep32.span_weights(1.0)


GATE = {"skill_vs_lin": 0.01, "worst_window_upper_vs_lin": 0.002, "swap_forward_lower": 0.004, "swap_floor": 0.005,
        "swap_reverse_lower": 0.02, "underfit": False, "reverse_vs_rev_price": 0.3}


def _card(worst2=0.01, worst=0.0, slice2=0.005, slice1=-0.01, mean=0.02):
    return {"worst2_window": worst2, "worst_window": worst, "mean_window": mean, "worst2_slice": slice2,
            "worst_slice": slice1, "windows": {}, "slices": {}}


def _ev(gate=None, forward=None, reverse=None, **kw):
    base = dict(forward=forward or _card(), reverse=reverse or _card(0.02, 0.01, -0.03, -0.05), swap_forward=0.02,
                swap_reverse=0.1, rank=20.0, rank_min=16, best_at_cap=False, oot_ratio_over_lin=1.02, max_ratio=1.06,
                gate=dict(GATE, **(gate or {})))
    return sweep32.evaluate(**{**base, **kw})


def test_the_objective_is_generalization_in_both_directions_and_always_finite():
    r = _ev()
    # forward: mean of the two worst months 0.01, no regime penalty (worst2 slice +0.005); reverse: 0.02 - 0.03 penalty
    assert r["feasible"] and r["value"] == pytest.approx(0.01 + 0.02 - 0.0 - 0.03)
    assert r["forward_regime_penalty"] == 0 and r["reverse_regime_penalty"] == pytest.approx(0.03)
    assert r["forward_worst_month"] == 0.0 and r["reverse_worst_slice"] == -0.05            # hard minima reported
    bad = _ev(rank=10.0, gate={"underfit": True}, swap_forward=-0.5)
    assert not bad["feasible"] and math.isfinite(bad["value"]) and bad["value"] == pytest.approx(r["value"])
    assert len(bad["constraints"]) == len(sweep32.CONSTRAINT_NAMES)
    con = dict(zip(sweep32.CONSTRAINT_NAMES, bad["constraints"]))
    assert con["rank"] == pytest.approx(6.0 / 16) and con["underfit"] == 1.0 and con["swap_floor"] == pytest.approx(0.505)
    ok = dict(zip(sweep32.CONSTRAINT_NAMES, r["constraints"]))
    assert all(v <= 0 for v in ok.values())
    assert _ev(swap_forward=10.0)["value"] == r["value"]                     # the swap is never rewarded


@pytest.mark.parametrize("kw", [{"rank": 15.9}, {"oot_ratio_over_lin": 1.07}, {"collapse_ok": False},
                                {"collapse_ok": None}, {"gate": {"skill_vs_lin": -0.001}},
                                {"gate": {"worst_window_upper_vs_lin": -0.001}}, {"gate": {"swap_forward_lower": 0.0}},
                                {"gate": {"swap_floor": 0.03}}, {"gate": {"swap_reverse_lower": 0.0}},
                                {"swap_reverse": 0.0}, {"gate": {"underfit": None}}, {"gate": {"reverse_vs_rev_price": 0.0}},
                                {"best_at_cap": True}])
def test_each_constraint_makes_the_run_infeasible_with_a_positive_margin(kw):
    r = _ev(**kw)
    assert not r["feasible"] and math.isfinite(r["value"]) and max(r["constraints"]) > 0


def test_the_cap_is_recorded_in_search_and_enforced_at_40_epochs():
    assert sweep32.SEARCH_EPOCHS is None          # owner 2026-12-18: the contract's max_epochs in every run
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "enforce_cap=False" not in text and '"search_epochs": self.contract["training"]["max_epochs"]' in text
    assert "pruner=optuna.pruners.NopPruner()" in text and "MedianPruner" not in text and "Hyperband" not in text
    assert "sweep32.cost_gate(" in text and "if not cost[\"ok\"] and not args.tiny:" in text
    assert "if params != sweep32.CURRENT and trial.should_prune():" in text       # the base trial is never pruned
    assert "refusal = sweep32.floor_gate(floor, args.tiny)" in text and "raise SystemExit(refusal)" in text
    r = _ev(best_at_cap=True, enforce_cap=False)
    assert r["feasible"] and r["hit_cap"] is True and r["cap_enforced"] is False
    assert not _ev(best_at_cap=True)["feasible"]


def test_the_sweep_script_imports():
    """The script loads (an import error would only show at launch: the other tests pin it by text)."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py"
    spec = importlib.util.spec_from_file_location("flow_cause_sweep_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.STUDY_BASE == "flow_cause_v32_settings_s" and callable(mod.search)
    assert next(a.default for a in mod.parser()._actions if a.dest == "n_trials") == 16


def test_run_hours_count_a_finished_or_resumed_run_in_full():
    history = [{"epoch": e, "seconds": 190.0, "epoch_seconds": 250.0} for e in range(40)]
    assert sweep32.run_hours(history, 360.0) == pytest.approx((40 * 250 + 360) / 3600)   # done.json: eval only now
    assert sweep32.run_hours([{"seconds": 200.0}], 0.0) == pytest.approx(200 / 3600)       # older records
    assert sweep32.run_hours([], 10.0) is None and sweep32.run_hours([{"epoch_seconds": None}], 1.0) is None
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "hours=sweep32.run_hours(history, time.time() - evaluated)" in text


def test_the_cost_gate_bounds_the_sweep_by_the_floor_hours():
    ok = sweep32.cost_gate([2.0, 3.0, 2.5, 2.5], 15)
    assert ok["ok"] and ok["hours_per_trial"] == pytest.approx(2.5) and ok["expected_hours"] == pytest.approx(37.5)
    over = sweep32.cost_gate([5.0, 5.2, 5.1, 5.1], 15)
    assert not over["ok"] and over["expected_hours"] > 72
    for bad in ([], [2.0, None, 2.0, 2.0], [2.0, float("nan"), 2.0, 2.0]):
        assert sweep32.cost_gate(bad, 15)["ok"] is False


@pytest.mark.parametrize("kw", [{"rank": float("nan")}, {"swap_forward": None}, {"gate": {"skill_vs_lin": True}},
                                {"oot_ratio_over_lin": 0.0}, {"max_ratio": float("inf")}, {"rank_min": None},
                                {"gate": {"swap_floor": 0.0}}, {"forward": {"worst2_window": 0.1}}])
def test_a_missing_metric_or_malformed_input_has_no_value(kw):
    r = _ev(**kw)
    assert r["value"] is None and not r["feasible"] and all(c > 0 for c in r["constraints"])


def test_constraints_func_reads_the_margins_and_fails_closed():
    from types import SimpleNamespace
    good = [-1.0] * len(sweep32.CONSTRAINT_NAMES)
    assert sweep32.constraints_func(SimpleNamespace(user_attrs={"constraints": good})) == good
    for attrs in ({}, {"constraints": [0.0]}, {"constraints": [float("nan")] * len(good)}, {"constraints": "x"}):
        assert all(c > 0 for c in sweep32.constraints_func(SimpleNamespace(user_attrs=attrs)))


def test_seed_value_and_the_pick_use_hard_feasibility_and_the_worst_block():
    assert sweep32.seed_value({"value": 0.3, "feasible": False}) == float("-inf")
    assert sweep32.seed_value({"value": 0.3, "feasible": True}) == 0.3
    chosen = sweep32.pick({1: [0.10, -0.01], 4: [0.03, 0.02], 0: [0.01, 0.05]})
    assert chosen["number"] == 4 and chosen["order"] == [4, 0, 1]            # by the minimum over the two blocks
    assert sweep32.pick({1: [0.05, float("-inf")], 0: [0.01, 0.01]})["number"] == 0
    with pytest.raises(RuntimeError):
        sweep32.pick({1: [0.05, float("-inf")]})


def test_top_feasible_needs_hard_feasibility():
    trials = [{"number": 0, "state": "COMPLETE", "value": 0.01, "attrs": {"feasible": True}},
              {"number": 1, "state": "COMPLETE", "value": 0.05, "attrs": {"feasible": True}},
              {"number": 2, "state": "PRUNED", "value": None, "attrs": {}},
              {"number": 3, "state": "COMPLETE", "value": 0.9, "attrs": {"feasible": False}},
              {"number": 4, "state": "COMPLETE", "value": 0.03, "attrs": {"feasible": True}}]
    assert [t["number"] for t in sweep32.top_feasible(trials, 5)] == [1, 4, 0]


def test_noise_floor_discrimination_and_the_fallback_trigger():
    runs = [{"value": 0.01, "forward_worst2_month": 0.0, "reverse_worst2_month": 0.01, "forward_regime_penalty": 0.0,
             "reverse_regime_penalty": 0.0},
            {"value": 0.03, "forward_worst2_month": 0.02, "reverse_worst2_month": 0.01, "forward_regime_penalty": 0.0,
             "reverse_regime_penalty": 0.0}]
    assert sweep32.NOISE_SEEDS == 4
    with pytest.raises(RuntimeError):
        sweep32.noise_floor(runs)                                          # two seeds are not a floor
    runs4 = runs + [dict(runs[0], value=0.02), dict(runs[1], value=0.0)]
    floor = sweep32.noise_floor(runs4)
    assert floor["seed_sd"]["value"] == pytest.approx(np.std([0.01, 0.03, 0.02, 0.0], ddof=1))
    with pytest.raises(RuntimeError):
        sweep32.noise_floor([dict(runs[0])] * 4)                           # a zero SD: seeds not wired
    assert sweep32.discrimination([0.01] * 8, 0.0)["separates"] is False
    outlier = sweep32.discrimination([0.010, 0.011, 0.012, 0.010, 0.011, 0.012, 0.010, -0.24], 0.02)
    assert outlier["separates"] is False                                   # one diverged trial cannot pass it
    sd = floor["seed_sd"]["value"]
    assert sweep32.discrimination([0.0] * 7, sd)["checked"] is False
    flat = sweep32.discrimination([0.010, 0.012, 0.011, 0.009, 0.010, 0.011, 0.012, 0.010], sd)
    assert flat["checked"] and not flat["separates"] and "STOP" in flat["action"]
    wide = sweep32.discrimination([-0.2, -0.1, 0.0, 0.1, 0.2, 0.15, -0.15, 0.05], sd)
    assert wide["spread"] == pytest.approx(1.4826 * np.median(np.abs(np.array([-0.2, -0.1, 0.0, 0.1, 0.2, 0.15, -0.15, 0.05]) - 0.025)))
    assert wide["separates"]
    assert sweep32.fallback_trigger([0.01] * 8, 5, 8, sd)["trigger"] is True
    assert sweep32.fallback_trigger([-0.2, -0.1, 0.0, 0.1, 0.2, 0.15, -0.15, 0.05], 2, 12, sd)["trigger"] is True
    assert sweep32.fallback_trigger([-0.2, -0.1, 0.0, 0.1, 0.2, 0.15, -0.15, 0.05], 3, 12, sd)["trigger"] is False
    assert sweep32.fallback_trigger([0.01] * 8, 5, 8, None)["trigger"] is True             # no floor: fail closed


def test_the_pruning_proxy_uses_both_directions():
    first = {"curves": {"validation_pinball_s1": 0.2, "validation_reverse_s1": 2.0}}
    rec = {"curves": {"validation_pinball_s1": 0.1, "validation_reverse_s1": 1.0}}
    assert sweep32.pruner_value_both(rec, first) == pytest.approx(-1.0)
    assert sweep32.pruner_value_both({"curves": {"validation_pinball_s1": 0.1}}, first) == float("-inf")
    assert sweep32.gap_trend([{"epoch": e, "curves": {"validation_pinball_s1": 0.1 + 0.01 * e,
                                                       "train_pinball_s1": 0.1}} for e in range(4)]) == pytest.approx(0.01)
    assert sweep32.gap_trend([]) is None


def test_sweep_blocks_never_reach_the_untouched_folds():
    c = load_contract(V32)
    p, f = sweep32.sweep_blocks(c, "primary"), sweep32.sweep_blocks(c, "fallback")
    assert p["A"]["test_start"] == "2022-10-01" and p["A"]["test_end"] == "2022-12-31" and p["P"]["test_end"] == "2022-06-30"
    assert f["A"]["test_start"] == "2023-07-01" and f["P"]["fit_end"] == "2022-12-31"
    assert all(b["test_end"] < "2023-01-01" for b in p.values()) and all(b["test_end"] < "2024-01-01" for b in f.values())
    for design, mutate in (("primary", lambda s: s["primary"]["A"].update(test_end="2023-01-15")),
                           ("fallback", lambda s: s["fallback"]["A"].update(test_end="2024-02-01")),
                           ("primary", lambda s: s["primary"].update(first_untouched_fold="0")),
                           ("primary", lambda s: s["primary"]["P"].update(fit_end="x"))):
        bad = copy.deepcopy(c)
        mutate(bad["settings_sweep"]["blocks"])
        with pytest.raises((ValueError, KeyError)):
            sweep32.sweep_blocks(bad, design)


def test_the_contract_preregisters_the_fallback_and_its_walk_forward_consequence():
    s = load_contract(V32)["settings_sweep"]
    assert "fold A (test 2023) becomes REPORTED" in s["fallback"] and "using 2024 in the sweep is not allowed" in s["fallback"]
    assert "worst month, worst regime, worst period" in s["objective"] and "constraint only" in s["objective"]


def test_rescore_runs_both_blocks_and_confirm_falls_back():
    calls = []
    scores = {"2": [0.02, 0.01]}
    run = lambda t, block: calls.append((t["number"], block)) or {"value": 0.05, "feasible": block == "A"}
    out = sweep32.rescore([{"number": 7, "value": 0.03}, {"number": 2, "value": 0.02}], run, scores)
    assert calls == [(7, "A"), (7, "P")] and out["7"] == [0.05, float("-inf")]
    res = {7: {"value": 0.0, "feasible": False, "infeasible_reasons": ["cap"]}, 2: {"value": 0.01, "feasible": True}}
    conf = sweep32.confirm_with_fallback([7, 2], lambda n: res[n])
    assert conf["frozen"] == 2


def test_pruner_value_and_iteration_stride():
    assert sweep32.pruner_value({"curves": {"validation_pinball_s1": 0.11}}) == pytest.approx(-0.11)
    assert sweep32.pruner_value({}) == float("-inf")
    rows = {"day": np.repeat(["2022-01-03", "2022-01-04"], 8), "j": np.tile(np.arange(8), 2), "s": np.arange(16)}
    out = sweep32.iteration_stride(rows, 2)
    assert len(out["s"]) == 8 and all(len(np.unique(out["j"][out["day"] == d] % 2)) == 1 for d in np.unique(out["day"]))
    assert sweep32.iteration_stride(rows, 1) is rows


def test_the_sweep_reads_nothing_after_its_blocks():
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "self.blocks = sweep32.sweep_blocks(self.contract, args.design)" in text
    assert "self.hooks.builder(self.runner, self.contract, rec[\"id\"], rec)" in text and "inner_split" not in text


def test_the_contract_preregisters_one_walk_forward_on_the_chosen_settings():
    s = load_contract(V32)["settings_sweep"]
    assert "ONCE" in s["preregistration"] and "no retuning" in s["preregistration"]
    assert "nothing from 2023 on" in s["protocol"] and "seed 2 at stride 1" in s["protocol"]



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






def test_the_pick_must_beat_the_base_design_above_noise_and_the_trigger_is_sticky(tmp_path):
    chosen = sweep32.pick({4: [0.10, 0.08], 2: [0.03, 0.02]})
    ok = sweep32.pick_over_base(chosen, 0.03, 0.02)
    assert ok["beats_base"] is True and ok["eligible"] == [4]                    # 0.08 - 0.03 >= 0.04; 0.02 - 0.03 < 0.04
    assert sweep32.pick_over_base(chosen, 0.05, 0.02)["eligible"] == []          # 0.03 < 0.04
    assert sweep32.pick_over_base(chosen, 0.0, 0.0)["beats_base"] is False       # no floor: fail closed
    assert sweep32.pick_over_base(chosen, float("nan"), 0.02)["beats_base"] is False   # no base score: fail closed
    inf = sweep32.pick_over_base(chosen, float("-inf"), 0.02)
    assert inf["eligible"] == [4, 2]                                             # an infeasible base: any feasible pick
    with_base = sweep32.pick({4: [0.10, 0.08], 0: [0.09, 0.09]})
    assert 0 not in sweep32.pick_over_base(with_base, -1.0, 0.02, base_number=0)["eligible"]
    (tmp_path / "d.json").write_text('{"checked": true, "trigger": false}')
    assert sweep32.discrimination_passed(tmp_path / "d.json")
    (tmp_path / "e.json").write_text('{"checked": false, "n": 3}')
    assert not sweep32.discrimination_passed(tmp_path / "e.json") and not sweep32.discrimination_passed(tmp_path / "x.json")
    assert sweep32.sticky(tmp_path / "none.json") is None
    (tmp_path / "v.json").write_text('{"trigger": true, "why": "discrimination"}')
    assert sweep32.sticky(tmp_path / "v.json")["why"] == "discrimination"
    (tmp_path / "w.json").write_text('{"trigger": false}')
    assert sweep32.sticky(tmp_path / "w.json") is None
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    rescore_branch = text[text.index('elif args.mode == "rescore":'):text.index("else:                                 # confirm")]
    confirm_branch = text[text.index("else:                                 # confirm"):text.index("def summary(")]
    assert "s.refuse_if_triggered()" in rescore_branch and "s.require_discrimination()" in rescore_branch
    assert "s.refuse_if_triggered()" in confirm_branch and "s.require_discrimination()" in confirm_branch
    assert 'chosen.get("beats_base") is not True or not chosen.get("eligible")' in confirm_branch
    assert 'chosen["eligible"]' in confirm_branch and 'chosen["order"]' not in confirm_branch
    search_fn = text[text.index("def search("):text.index("def main(")]
    assert 'if args.design == "fallback" and sweep32.sticky(' in search_fn and "raise SystemExit" in search_fn
    assert "no base-trial reference for the pruner" in text and "def base_trial(self)" in text
    for needle in ("s.refuse_if_triggered()", "if sweep32.sticky(s.verdict_path()) is None:",
                   "--design fallback needs the primary study's fired trigger", "sweep32.pick_over_base(",
                   "first = dict(self.reference() or {})", "for seed in range(1, sweep32.NOISE_SEEDS)"):
        assert needle in text, needle


def test_the_objective_checks_its_own_inputs_and_drops_thin_slices():
    assert _ev(forward=dict(_card(), worst2_slice=float("nan")))["value"] is None
    assert _ev(reverse=dict(_card(), worst2_window=float("nan")))["value"] is None


def test_primary_blocks_stop_before_2023_even_if_the_untouched_fold_moves():
    c = copy.deepcopy(load_contract(V32))
    c["settings_sweep"]["blocks"]["primary"]["first_untouched_fold"] = "B"
    c["settings_sweep"]["blocks"]["primary"]["A"].update(test_end="2023-02-01")
    with pytest.raises(ValueError):
        sweep32.sweep_blocks(c, "primary")


def test_direction_card_keeps_thin_slices_out_of_the_worst_statistics():
    from types import SimpleNamespace
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
    n = 200
    days = np.repeat([f"2022-10-{d:02d}" for d in range(3, 23)], 10)
    sigma = np.ones((n, 4)); sigma[:5, 0] = 0.01                        # 5 rows (2.5%) in the low-vol tercile
    rows = {"day": days, "sigma_sp": sigma, "t": np.full(n, 200), "r0_sp": np.tile([[1.0], [-1.0]], (100, 4))}
    train = {"sigma_sp": np.tile(np.linspace(0.5, 1.5, 30)[:, None], (1, 4))}
    b = SimpleNamespace(tab=SimpleNamespace(rows={"test": rows, "train": train}))
    lc = np.ones(n); lc[:5] = 100.0                                    # terrible only in the thin slice
    card = evaluate3.direction_card(lc, np.ones(n), b)
    assert "vol_low" in card["all_slices"] and card["all_slices"]["vol_low"] < -10
    assert "vol_low" not in card["slices"] and card["slice_rows"]["vol_low"] == 5



def test_fallback_blocks_stop_before_2024_even_if_the_untouched_fold_moves():
    c = copy.deepcopy(load_contract(V32))
    c["settings_sweep"]["blocks"]["fallback"]["first_untouched_fold"] = "C"
    c["settings_sweep"]["blocks"]["fallback"]["A"].update(test_end="2024-02-01")
    with pytest.raises(ValueError):
        sweep32.sweep_blocks(c, "fallback")
