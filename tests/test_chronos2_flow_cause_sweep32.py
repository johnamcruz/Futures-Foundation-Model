"""Contract v3.2 settings sweep logic (torch-free): the space, how a trial enters the contract, the objective and its
hard constraints, the pick, and the iteration stride."""
from __future__ import annotations

import copy
import json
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
    assert t.seen["vicreg_var"][1:3] == (0.1, 1.0) and t.seen["dropout"][1:3] == (0.0, 0.3)
    assert t.seen["weight_decay"] == ("float", pytest.approx(0.01), pytest.approx(1.0), True)     # 2026-12-18 evening
    assert set(t.seen) == set(sweep32.SPACE) == {"learning_rate", "lora_rank", "vicreg_var", "dropout", "weight_decay",
                                                 "lr_schedule"}                   # patience not searched (20 epochs)
    assert t.seen["lr_schedule"] == ("cat", ("cosine", "linear", "plateau")) and sweep32.CURRENT["lr_schedule"] == "cosine"
    chosen = sweep32.load_space().chosen                     # owner 2026-12-21: the contract carries the sweep's pick
    assert sweep32.SCHEDULES[chosen["lr_schedule"]] == load_contract(V32)["training"]["lr_schedule"]
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import stability
    for name, sched in sweep32.SCHEDULES.items():             # every choice is a valid contract schedule
        tr = {"lr_schedule": sched, "ema_tau_epochs": 2.5, "min_epochs": 20}
        assert stability.check_stability(tr)["lr_schedule"]["kind"] == sched["kind"], name
    assert sweep32.SCHEDULES["plateau"]["min_relative_improvement"] == 0.002
    assert sweep32.CURRENT["weight_decay"] == 0.01                            # the base design (trial 0)
    assert load_contract(V32)["training"]["weight_decay"] == sweep32.load_space().chosen["weight_decay"]
    assert sweep32.N_TRIALS == 20 and sweep32.MAX_SWEEP_HOURS == 96.0
    c = load_contract(V32)
    cur = sweep32.expand(sweep32.load_space().chosen)     # the chosen trial, expanded, is the contract's (2026-12-21)
    assert cur["learning_rate"] == c["training"]["learning_rate"] and cur["lora_rank"] == c["model"]["options"]["lora_rank"]
    assert (cur["vicreg_var"], cur["vicreg_cov"]) == pytest.approx(
        (c["objective"]["weights"]["vicreg_var"], c["objective"]["weights"]["vicreg_cov"]))
    assert cur["depth_width"] == c["model"]["options"]["depth_width"] == 1.0
    assert sweep32.span_weights(cur["span1_weight"]) == pytest.approx(c["training"]["span_weights"])
    assert set(p) == set(sweep32.SPACE)
    e = sweep32.expand({"learning_rate": 1e-4, "lora_rank": 4, "vicreg_var": 0.8, "dropout": 0.1, "weight_decay": 0.05,
                        "lr_schedule": "linear"})
    assert e["vicreg_cov"] == pytest.approx(0.08) and (e["depth_width"], e["span1_weight"]) == (1.0, 0.55)
    for bad in ({"learning_rate": 1e-4}, dict(sweep32.CURRENT, depth_width=2.0)):
        with pytest.raises(ValueError):
            sweep32.expand(bad)


def test_apply_moves_only_the_settings():
    c = load_contract(V32)
    budget = {"learning_rate": 3e-4, "span_weights": {}, "batch_size": 128}
    params = {"learning_rate": 1e-4, "lora_rank": 16, "vicreg_var": 0.5, "dropout": 0.1, "weight_decay": 0.1,
              "lr_schedule": "plateau"}
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import check_model_options
    before = copy.deepcopy(c)
    c2, b2 = sweep32.apply(params, c, budget)
    assert c == before and budget["learning_rate"] == 3e-4                                      # inputs not mutated
    check_model_options(c2["model"]["options"])
    assert (c2["model"]["options"]["lora_rank"], c2["model"]["options"]["dropout"], c2["model"]["options"]["depth_width"]) == (16, 0.1, 1.0)
    assert b2["weight_decay"] == c2["training"]["weight_decay"] == 0.1 != c["training"]["weight_decay"]
    assert c2["training"]["lr_schedule"] == sweep32.SCHEDULES["plateau"]
    c4 = sweep32.apply(dict(params, lr_schedule="linear"), c, budget)[0]
    assert c4["training"]["lr_schedule"] == sweep32.SCHEDULES["linear"] and c["training"]["lr_schedule"]["kind"] == "warmup_plateau"
    b3 = sweep32.apply(params, c, dict(budget, lr_schedule=dict(c["training"]["lr_schedule"])))[1]
    assert b3["lr_schedule"] == sweep32.SCHEDULES["plateau"]          # the frozen budget carries the trial's schedule
    b3["lr_schedule"]["factor"] = 0.9
    assert sweep32.SCHEDULES["plateau"]["factor"] == 0.5               # a copy, never the module's own dict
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


def test_the_cap_is_recorded_not_enforced_in_the_40_epoch_search_and_rescore():
    # 2026-12-18: the cut-short rule is written for 60-epoch runs; the base trial was still learning at 40 (-2.6% over
    # its last 8 epochs) and the cap made it infeasible: in the sweep it is recorded (hit_cap), the 60-epoch run judges
    assert not hasattr(sweep32, "SEARCH_EPOCHS") and sweep32.load_space().max_epochs == 40    # the space file's budget
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert text.count("enforce_cap=False") == 2 and '"search_epochs": self.space.max_epochs' in text
    assert 'res = self.run_trial(params, 0, out, self.args.stride, "A", report, enforce_cap=False)' in text
    assert '"rescore_P", args.stride,\n                                       "P", enforce_cap=False)' in text
    assert "pruner=sweep32.make_pruner(space)" in text and "Hyperband" not in text
    assert "protected = params == self.space.base or params in self.space.corners" in text
    assert "sweep32.cost_gate(" in text and "if not cost[\"ok\"] and not args.tiny:" in text
    assert "if not protected and epoch + 1 < self.space.min_epochs and trial.should_prune():" in text   # epochs 10-19
    assert "optuna.storages.fail_stale_trials(s.study)" in text and "nothing to re-score" in text
    assert "floor_gate(" not in text and "corners_verdict" not in text   # owner 2026-12-19: no gates, no stops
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
    src = Path(mod.__file__).read_text()
    assert "sweep32.make_sampler(space, n)" in src and "RetryHeartbeatStaleTrialCallback(max_retry=1)" in src
    assert "heartbeat_interval=HEARTBEAT_SECONDS" in src and "set_constraint" not in src   # owner 2026-12-19: no gate
    assert next(a.default for a in mod.parser()._actions if a.dest == "n_trials") is None    # the space file's n_trials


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
    over = sweep32.cost_gate([5.0, 5.2, 5.1, 5.1], 19)
    assert not over["ok"] and over["expected_hours"] > 96
    assert sweep32.cost_gate([4.6, 4.6, 4.6, 4.6], 19)["ok"]          # the measured 60-epoch floor fits 20 trials
    for bad in ([], [2.0, None, 2.0, 2.0], [2.0, float("nan"), 2.0, 2.0]):
        assert sweep32.cost_gate(bad, 15)["ok"] is False


@pytest.mark.parametrize("kw", [{"max_ratio": float("inf")}, {"rank_min": None}, {"forward": {"worst2_window": 0.1}}])
def test_a_missing_objective_metric_or_malformed_constant_has_no_value(kw):
    r = _ev(**kw)
    assert r["value"] is None and not r["feasible"] and all(c > 0 for c in r["constraints"])


@pytest.mark.parametrize("kw", [{"rank": float("nan")}, {"swap_forward": None}, {"gate": {"skill_vs_lin": True}},
                                {"oot_ratio_over_lin": 0.0}, {"gate": {"swap_floor": 0.0}}])
def test_a_bad_diagnostic_keeps_the_objective(kw):
    r = _ev(**kw)                                     # review 2026-12-19: recorded only, never a FAIL
    assert r["value"] is not None and math.isfinite(r["value"]) and not r["feasible"]
    assert r["infeasible_reasons"][0].startswith("diagnostic not finite or malformed")


def test_run_value_and_the_pick_use_the_objective_alone_and_the_worst_block():
    # owner 2026-12-19: the objective alone ranks trials; the recorded checks never exclude one
    assert sweep32.run_value({"value": 0.3, "feasible": False}) == 0.3
    assert sweep32.run_value({"value": 0.3, "feasible": True}) == 0.3
    assert sweep32.run_value({"value": None}) == float("-inf") and sweep32.run_value({"value": float("nan")}) == float("-inf")
    chosen = sweep32.pick({1: [0.10, -0.01], 4: [0.03, 0.02], 0: [0.01, 0.05]})
    assert chosen["number"] == 4 and chosen["order"] == [4, 0, 1]            # by the minimum over the two blocks
    assert sweep32.pick({1: [0.05, float("-inf")], 0: [0.01, 0.01]})["number"] == 0
    with pytest.raises(RuntimeError):
        sweep32.pick({1: [0.05, float("-inf")]})


def test_top_trials_rank_by_the_objective_alone():
    trials = [{"number": 0, "state": "COMPLETE", "value": 0.01, "attrs": {"feasible": True}},
              {"number": 1, "state": "COMPLETE", "value": 0.05, "attrs": {"feasible": True}},
              {"number": 2, "state": "PRUNED", "value": None, "attrs": {}},
              {"number": 3, "state": "COMPLETE", "value": 0.9, "attrs": {"feasible": False}},
              {"number": 4, "state": "COMPLETE", "value": 0.03, "attrs": {"feasible": True}}]
    assert [t["number"] for t in sweep32.top_trials(trials, 5)] == [3, 1, 4, 0]
    assert not hasattr(sweep32, "top_feasible") and not hasattr(sweep32, "set_constraints")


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
    assert "nothing from 2023 on" in s["protocol"] and "only SEARCHES" in s["protocol"]
    assert "NO SEED APPROACH" in s["protocol"]



def test_resume_helpers():
    assert sweep32.sampler_seed(20261217, 0) != sweep32.sampler_seed(20261217, 3)


def test_stride_offsets_differ_by_session():
    days = [f"2022-01-{d:02d}" for d in range(3, 31)]
    rows = {"day": np.repeat(days, 4), "j": np.tile(np.arange(4), len(days)), "s": np.arange(4 * len(days))}
    out = sweep32.iteration_stride(rows, 4)
    assert len(out["s"]) == len(days) and len(set(out["j"].tolist())) > 1       # offsets vary across sessions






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


def test_regularization_corners_are_inside_the_space():
    assert len(sweep32.CORNERS) == 2
    for c in sweep32.CORNERS:                                 # inside the space, at its regularized end
        assert set(c) == set(sweep32.SPACE)
        for k, spec in sweep32.SPACE.items():
            if spec[0] == "cat":
                assert c[k] in spec[1]
            else:
                assert spec[1] <= c[k] <= spec[2], k
        assert c["weight_decay"] >= 0.3 and c["dropout"] >= 0.2
        sweep32.expand(c)
    assert max(c["weight_decay"] for c in sweep32.CORNERS) == sweep32.SPACE["weight_decay"][2]
    assert not hasattr(sweep32, "corners_verdict")                     # owner 2026-12-19: recorded, never a stop


def test_the_driver_runs_the_corners_first_and_has_no_stop_rules():
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    search = text[text.index("def search("):text.index("def main(")]
    assert "noise_floor(" not in search and "floor_gate" not in search        # owner: no upfront repeat seeds
    assert search.index("for c in s.space.corners:") < search.index("s.study.optimize(s.objective, n_trials=n_trials - finished()")
    assert "catch=(RuntimeError,)" not in search                       # any failure is recorded, never an abort
    assert "skip_if_exists=not sweep32.interrupted_only(s.trials(), params)" in search
    assert "corners_verdict" not in search and "fallback_trigger" not in search and "callbacks=[stop_on_fails]" in search
    assert "sweep32.corner_results(s.trials(), s.space.corners)" in search              # recorded for the report



# ------------------------------------------------------------------ review round 2: resumable corner stage (real optuna)
# ------------------------------------------------------------------ the search space is config (owner 2026-12-18)
def test_the_shipped_space_file_loads_and_the_contract_carries_its_chosen_trial():
    """Owner 2026-12-21: the sweep stopped at convergence and its trial 16 is the contract's design; the base (trial 0)
    stays the space's record of where the search started."""
    sp = sweep32.load_space()
    assert set(sp.settings) == {"learning_rate", "lr_schedule", "weight_decay", "dropout", "lora_rank", "vicreg_var"}
    assert (sp.max_epochs, sp.min_epochs, sp.n_trials) == (40, 20, 20)           # owner: up to 40, losers pruned
    assert sp.base == {"learning_rate": 3e-4, "lr_schedule": "cosine", "weight_decay": 0.01, "dropout": 0.0,
                       "lora_rank": 8, "vicreg_var": 0.3}
    assert sp.chosen["lr_schedule"] == "plateau" and sp.chosen["lora_rank"] == 4
    assert sp.chosen_source["trial"] == 16 and sp.chosen_source["value"] == pytest.approx(0.4439, abs=1e-4)
    c = load_contract(V32)
    cb, _ = sweep32.apply(sp.chosen, c, {"lr_schedule": {}})
    for path in (("training", "learning_rate"), ("training", "weight_decay"), ("training", "lr_schedule"),
                 ("model", "options", "lora_rank"), ("model", "options", "dropout"),
                 ("objective", "weights", "vicreg_var"), ("objective", "weights", "vicreg_cov")):
        a, b = cb, c
        for k in path:
            a, b = a[k], b[k]
        assert a == b, path
    assert c["training"]["max_epochs"] == 80 and c["training"]["budget_hours_per_run"] == 16.0   # owner: early stopping decides
    assert len(sp.sha256) == 64 and sp.sha256 == sweep32.load_space(str(sweep32.DEFAULT_SPACE_PATH)).sha256


@pytest.mark.parametrize("chosen", [
    {"params": {"learning_rate": 3e-4}, "source": {"trial": 1}},                                   # not every setting
    {"params": dict(sweep32.load_space().base, lora_rank=32), "source": {"trial": 1}},            # out of range
    {"params": dict(sweep32.load_space().base)},                                                   # no source
    "trial 16",
])
def test_a_malformed_chosen_trial_fails_closed(chosen):
    raw = json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    raw["chosen"] = chosen
    with pytest.raises(ValueError):
        sweep32.Space(raw)


def test_a_new_setting_is_a_config_edit_only():
    import copy
    import json
    raw = json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    raw["settings"]["batch_size"] = {"type": "cat", "choices": [64, 128, 256], "base": 128,
                                     "writes": ["training.batch_size", "budget.batch_size"]}
    for corner in raw["corners"]:
        corner["batch_size"] = 128
    raw["chosen"]["params"]["batch_size"] = 128           # the chosen trial sets every setting too
    sp = sweep32.load_space(raw)
    t = _Trial()
    p = sweep32.suggest(t, sp)
    assert t.seen["batch_size"] == ("cat", (64, 128, 256)) and set(p) == set(sp.settings)
    c = load_contract(V32)
    c2, b2 = sweep32.apply(dict(sp.base, batch_size=256), c, {"batch_size": 128}, sp)
    assert c2["training"]["batch_size"] == b2["batch_size"] == 256 and c["training"]["batch_size"] == 128
    assert sp.sha256 != sweep32.load_space().sha256                       # a changed space is a new study
    bad = copy.deepcopy(raw)
    bad["settings"]["batch_size"]["writes"] = ["data.batch_size"]        # outside the allowed roots
    with pytest.raises(ValueError):
        sweep32.load_space(bad)
    typo = copy.deepcopy(raw)
    typo["settings"]["batch_size"]["writes"] = ["training.batchsize"]     # a contract field that does not exist
    with pytest.raises(KeyError):
        sweep32.apply(dict(sweep32.load_space(typo).base), c, {}, sweep32.load_space(typo))


@pytest.mark.parametrize("mutate", [
    lambda r: r["settings"]["dropout"].update(low=0.5, high=0.1),
    lambda r: r["settings"]["learning_rate"].update(low=0.0),
    lambda r: r["settings"]["lora_rank"].update(base=32),
    lambda r: r["settings"]["lr_schedule"]["values"].pop("linear"),
    lambda r: r["settings"]["dropout"].pop("writes"),
    lambda r: r["settings"]["lora_rank"].update(type="int"),
    lambda r: r.pop("search"), lambda r: r["search"].update(min_epochs=90), lambda r: r["search"].update(max_epochs=0),
    lambda r: r["search"].update(n_trials=2.5),
    lambda r: r["corners"][0].pop("dropout"),
    lambda r: r["corners"][0].update(weight_decay=5.0),
    lambda r: r.update(settings={})])
def test_a_malformed_space_fails_closed(mutate):
    import json
    raw = json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    mutate(raw)
    with pytest.raises(ValueError):
        sweep32.load_space(raw)


def test_the_driver_reads_the_space_and_guards_it():
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert '"--space"' in text and "sweep32.load_space(args.space)" in text and '"space_sha256": self.space.sha256' in text
    assert "sweep32.CURRENT" not in text and "sweep32.suggest(trial, self.space)" in text


# ------------------------------------------------------------------ review round 3



# ------------------------------------------------------------------ no seed approach (owner 2026-12-18)
def test_no_seed_machinery_is_left():
    for name in ("noise_floor", "stability_targets", "floor_gate", "seed_fail_fast", "paired_seed_sd", "discrimination",
                 "discrimination_passed", "pick_over_base", "NOISE_SEEDS", "untuned", "seed_value"):
        assert not hasattr(sweep32, name), name
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    for needle in ("seed_sd", "discrimination", "rescore_seed1", "confirm_seed2", "noise.json"):
        assert needle not in text, needle


def test_no_automatic_fallback_or_early_stop_and_a_manual_verdict_stays_sticky(tmp_path):
    import json
    assert not hasattr(sweep32, "fallback_trigger") and not hasattr(sweep32, "EARLY_INFEASIBLE")   # owner 2026-12-19
    f = tmp_path / "v.json"
    for v, expect in (({"trigger": True, "kind": "feasibility"}, True), ({"trigger": True, "kind": "discrimination"}, False),
                      ({"trigger": True}, False), ({"trigger": False}, False)):
        f.write_text(json.dumps(v))
        assert (sweep32.sticky(f) is not None) is expect, v
    assert sweep32.FALLBACK_KINDS == ("feasibility",) and sweep32.sticky(tmp_path / "none.json") is None


def test_rescore_uses_block_a_from_the_search_and_block_p_once():
    calls = []
    t = {"number": 4, "params": {}, "attrs": {"value": 0.12, "feasible": True}}
    bad = {"number": 6, "params": {}, "attrs": {"value": 0.30, "feasible": False}}

    def run(trial):
        calls.append(trial["number"])
        return {"value": 0.08, "feasible": True}
    scores = sweep32.rescore([t, bad], run, {})
    assert scores == {"4": [0.12, 0.08], "6": [0.30, 0.08]} and calls == [4, 6]          # no feasibility gate
    sweep32.rescore([t], run, scores)
    assert calls == [4, 6]                                                       # resumable: not re-run


def test_the_pick_is_the_best_worse_block_and_must_be_above_the_base():
    chosen = sweep32.pick({4: [0.10, 0.08], 2: [0.03, 0.02], 7: [0.2, float("-inf")]})
    assert chosen["order"] == [4, 2] and chosen["value"] == 0.08                 # 7 infeasible on block P: out
    ok = sweep32.over_base(chosen, 0.03)
    assert ok["beats_base"] is True and ok["eligible"] == [4]                    # 0.02 is not above 0.03
    assert sweep32.over_base(chosen, 0.08)["eligible"] == []                     # equal is not above
    assert sweep32.over_base(chosen, float("nan"))["beats_base"] is False         # no base score: fail closed
    assert sweep32.over_base(chosen, None)["beats_base"] is False
    assert sweep32.over_base(chosen, float("-inf"))["eligible"] == [4, 2]         # an infeasible base
    with_base = sweep32.pick({4: [0.10, 0.08], 0: [0.09, 0.09]})
    assert 0 not in sweep32.over_base(with_base, -1.0, base_number=0)["eligible"]


def test_the_driver_rescores_on_block_p_and_has_no_confirm():
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    rescore_branch = text[text.index('elif args.mode == "rescore":'):text.index("def summary(")]
    assert 's.run_trial(t["params"], 0, s.dir / f"trial_{t[\'number\']:03d}" / "rescore_P", args.stride,' in rescore_branch
    assert "sweep32.over_base(chosen, base_min" in rescore_branch and "s.refuse_if_triggered()" in rescore_branch
    assert '"confirm"' not in text and "confirm_with_fallback" not in text and not hasattr(sweep32, "confirm_with_fallback")
    assert 'tr["max_epochs"] = int(self.space.max_epochs)' in text and 'out["min_epochs"] = int(self.space.min_epochs)' in text
    search_fn = text[text.index("def search("):text.index("def main(")]
    assert "fallback_trigger" not in search_fn and "n_trials = args.n_trials or s.space.n_trials" in search_fn
    assert "sweep32.top_trials(s.trials(), args.top)" in rescore_branch


# ------------------------------------------------------------------ Optuna used as designed (2026-12-18)
def test_the_sampler_comes_from_the_space_file():
    optuna = pytest.importorskip("optuna")
    import json
    sp = sweep32.load_space()
    assert sp.sampler["name"] == "tpe" and sp.sampler["n_startup_trials"] == 8
    assert isinstance(sweep32.make_sampler(sp, 0), optuna.samplers.TPESampler)
    raw = json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    raw["sampler"]["name"] = "gp"
    assert isinstance(sweep32.make_sampler(sweep32.load_space(raw), 3), optuna.samplers.GPSampler)
    for bad in ({"name": "cmaes", "n_startup_trials": 8, "seed": 1}, {"name": "gp", "n_startup_trials": 0, "seed": 1},
                {"name": "gp", "n_startup_trials": 8}, None):
        raw["sampler"] = bad
        with pytest.raises(ValueError):
            sweep32.load_space(raw)



def test_crash_versus_interruption_and_corner_results():
    rows = [{"params": {"a": 1}, "state": "FAIL", "attrs": {}},
            {"params": {"b": 2}, "state": "FAIL", "attrs": {"error": "diverged"}},
            {"params": {"c": 3}, "state": "FAIL", "attrs": {}}, {"params": {"c": 3}, "state": "WAITING", "attrs": {}},
            {"params": {"d": 4}, "state": "COMPLETE", "attrs": {"feasible": True}}]
    assert sweep32.interrupted_only(rows, {"a": 1}) is True                  # Ctrl-C: queue again
    assert sweep32.interrupted_only(rows, {"b": 2}) is False                 # a real failure: decided
    assert sweep32.interrupted_only(rows, {"c": 3}) is False                 # already queued again
    assert sweep32.interrupted_only(rows, {"z": 0}) is False                 # never ran: skip_if_exists handles it
    res = sweep32.corner_results(rows, [{"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}, {"z": 0}])
    assert res == [None, {"feasible": False, "infeasible_reasons": ["failed"]}, None, {"feasible": True}, None]


def test_optunas_heartbeat_retries_a_killed_trial(tmp_path):
    optuna = pytest.importorskip("optuna")
    import time
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    url = f"sqlite:///{tmp_path / 'h.db'}"
    mk = lambda: optuna.storages.RDBStorage(url, heartbeat_interval=1, grace_period=1,
                                            heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=1))
    study = optuna.create_study(study_name="h", storage=mk(), direction="maximize")
    corner = dict(sweep32.CORNERS[0])
    study.enqueue_trial(corner, skip_if_exists=True)
    trial = study.ask()                                                      # RUNNING ...
    study._storage.record_heartbeat(trial._trial_id)                         # ... with a heartbeat, then the process dies
    time.sleep(2.5)
    study = optuna.load_study(study_name="h", storage=mk())
    study.enqueue_trial(corner, skip_if_exists=True)                         # no duplicate
    ran = []
    study.optimize(lambda t: ran.append(sweep32.suggest(t)) or 0.1, n_trials=1)
    states = [t.state.name for t in study.trials]
    assert states[0] == "FAIL" and ran == [corner] and states.count("COMPLETE") == 1 and len(states) == 2



def test_the_pruner_short_circuits_losers_but_never_a_learning_trial():
    optuna = pytest.importorskip("optuna")
    import json
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sp = sweep32.load_space()
    assert sp.pruner == {**sp.pruner, "name": "patient_median", "n_startup_trials": 5, "n_warmup_steps": 10, "patience": 3}
    pr = sweep32.make_pruner(sp)
    assert isinstance(pr, optuna.pruners.PatientPruner)
    study = optuna.create_study(direction="maximize", pruner=pr)
    good = lambda e: -1.0 + 0.01 * e                                      # higher is better
    curves = {"good": good, "flat_bad": lambda e: -2.0 - 0.001 * e, "slow_learner": lambda e: -2.0 + 0.02 * e}

    def run(kind):
        def objective(trial):
            for e in range(60):
                trial.report(curves[kind](e), e)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return curves[kind](59)
        study.optimize(objective, n_trials=1)
        return study.trials[-1]
    for _ in range(5):
        assert run("good").state.name == "COMPLETE"                       # start-up trials set the median
    bad = run("flat_bad")
    assert bad.state.name == "PRUNED" and bad.last_step == 10             # behind, no new best in 4 epochs: cut at 10
    learner = run("slow_learner")
    assert learner.state.name == "COMPLETE"                               # behind but still improving: runs all 60
    raw = json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    raw["pruner"] = {"name": "none"}
    assert isinstance(sweep32.make_pruner(sweep32.load_space(raw)), optuna.pruners.NopPruner)
    for bad_cfg in ({"name": "hyperband"}, {"name": "median", "n_startup_trials": 5}, None):
        raw["pruner"] = bad_cfg
        with pytest.raises(ValueError):
            sweep32.load_space(raw)


def test_the_sweep_overfit_ceiling_is_config_and_the_driver_uses_it():
    # owner 2026-12-19: the contract's 1.06 passed only a corner that learned nothing; the sweep's ceiling is 1.15
    import json as _json
    sp = sweep32.load_space()
    assert sp.max_oot_ratio == 1.15
    raw = _json.loads(sweep32.DEFAULT_SPACE_PATH.read_text())
    for bad in (None, True, 0.9, float("nan"), "1.2"):
        r = _json.loads(_json.dumps(raw))
        r["search"]["max_oot_ratio_over_lin"] = bad
        with pytest.raises(ValueError):
            sweep32.load_space(r)
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "max_ratio=self.space.max_oot_ratio" in text and 'smoke_gate"]["max_oot_ratio_over_lin"]' not in text
    assert _ev(oot_ratio_over_lin=1.09, max_ratio=sp.max_oot_ratio)["feasible"]
    assert not _ev(oot_ratio_over_lin=1.16, max_ratio=sp.max_oot_ratio)["feasible"]


# ------------------------------------------------------------------ review 2026-12-19: the sweep runs to completion
def _script():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py"
    spec = importlib.util.spec_from_file_location("flow_cause_sweep_script_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_sweep(tmp_path, objective):
    import types
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sp = sweep32.load_space()
    s = types.SimpleNamespace(space=sp, dir=tmp_path, runner=types.SimpleNamespace(log=lambda *_: None),
                              study=optuna.create_study(direction="maximize", sampler=sweep32.make_sampler(sp, 0)),
                              refuse_if_triggered=lambda: None)
    s.trials = lambda: _script().trial_rows(s.study)
    s.objective = lambda trial: objective(trial, sweep32.suggest(trial, sp))
    return s


def test_search_replaces_failed_trials_until_n_trials_finish(tmp_path):
    import types
    mod = _script()
    calls = {"n": 0}

    def objective(trial, p):
        calls["n"] += 1
        if calls["n"] in (5, 7):                       # any exception type: recorded FAIL, replaced
            raise ValueError("boom") if calls["n"] == 5 else RuntimeError("diverged")
        trial.set_user_attr("hours", 0.01)
        return p["dropout"]
    s = _fake_sweep(tmp_path, objective)
    mod.search(s, types.SimpleNamespace(design="primary", n_trials=10, tiny=False))
    states = [t.state.name for t in s.study.trials]
    assert states.count("COMPLETE") == 10 and states.count("FAIL") == 2       # all 10 finished despite 2 failures
    assert (tmp_path / "corners.json").is_file() and not (tmp_path / "fallback.json").exists()
    import json as _json
    assert _json.loads((tmp_path / "search_done.json").read_text()) == {"finished": 10, "n_trials": 10,
                                                                         "failed_this_run": 2, "complete": True}


def test_search_stops_replacing_after_max_failures(tmp_path):
    import types
    mod = _script()

    def objective(trial, p):
        if p == sweep32.load_space().base:
            trial.set_user_attr("hours", 0.01)
            return 0.1
        raise KeyError("systematic bug")
    s = _fake_sweep(tmp_path, objective)
    mod.search(s, types.SimpleNamespace(design="primary", n_trials=10, tiny=False))
    states = [t.state.name for t in s.study.trials]
    assert states.count("COMPLETE") == 1 and states.count("FAIL") == 2 + mod.MAX_REPLACED_FAILS   # 2 corners + the cap
    import json as _json
    assert _json.loads((tmp_path / "search_done.json").read_text())["complete"] is False


def test_a_non_finite_diagnostic_is_recorded_not_a_failure():
    r = _ev(swap_reverse=float("nan"))
    assert r["value"] is not None and math.isfinite(r["value"]) and "swap_reverse" in r["infeasible_reasons"][0]
    assert _ev(rank=float("inf"))["value"] is not None
    assert _ev(gate={"swap_floor": float("nan")})["value"] is not None
    bad = _ev(forward=dict(_card(), worst2_window=float("nan")))
    assert bad["value"] is None                                       # the objective's own inputs still FAIL a trial


def test_a_failed_block_p_run_scores_minus_inf_and_the_pick_proceeds():
    t4 = {"number": 4, "params": {}, "attrs": {"value": 0.12}}
    t5 = {"number": 5, "params": {}, "attrs": {"value": 0.20}}
    scores = sweep32.rescore([t4, t5], lambda t: {"value": None, "error": "x"} if t["number"] == 5 else {"value": 0.1}, {})
    assert scores == {"4": [0.12, 0.1], "5": [0.20, float("-inf")]}
    assert sweep32.pick({int(k): v for k, v in scores.items()})["number"] == 4
    text = (Path(__file__).resolve().parents[1] / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    branch = text[text.index('elif args.mode == "rescore":'):text.index("def summary(")]
    assert "except Exception as error:" in branch and 'return {"value": None, "error": msg}' in branch
    assert "for attempt in (1, 2):" in branch and 'raise SystemExit(f"the base trial failed on block P twice' in branch
    assert branch.index("base = [t for t") < branch.index("sweep32.rescore([t], run, scores)")


def test_max_sweep_hours_flag_lets_a_longer_search_run(tmp_path):
    """Owner 2026-12-19: 20 trials is not enough. The trial count is a CLI choice (not in the study guard), so the
    expected-time limit is too: without the flag a long search still stops before any search trial; with it, it runs."""
    import types
    mod = _script()
    assert next(a.default for a in mod.parser()._actions if a.dest == "max_sweep_hours") is None

    def objective(trial, p):
        trial.set_user_attr("hours", 10.0)             # 10 h per trial x 17 remaining = 170 h > the 96 h default
        return p["dropout"]
    s = _fake_sweep(tmp_path / "a", objective)
    (tmp_path / "a").mkdir()
    with pytest.raises(SystemExit, match="over the limit"):
        mod.search(s, types.SimpleNamespace(design="primary", n_trials=20, tiny=False, max_sweep_hours=None))
    s2 = _fake_sweep(tmp_path / "b", objective)
    (tmp_path / "b").mkdir()
    mod.search(s2, types.SimpleNamespace(design="primary", n_trials=20, tiny=False, max_sweep_hours=200.0))
    assert [t.state.name for t in s2.study.trials].count("COMPLETE") == 20
