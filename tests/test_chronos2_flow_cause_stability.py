"""Contract v3.2 training stability (lead 2026-12-18): the LR schedule's shape, the EMA weights used for every
evaluation and the saved state, min_epochs before patience, the scheduled-run "cut short" rule, the noise floor's
decomposition and targets. Torch tests are gated by CHRONOS_TORCH_TESTS=1 and import torch in the body."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3, stability, sweep32
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract

ROOT = Path(__file__).resolve().parents[1]
V32 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json"
V31 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_1.json"
torch_only = pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1")


# ------------------------------------------------------------------ contract
def test_the_v32_contract_carries_the_stability_settings():
    tr = load_contract(V32)["training"]
    assert tr["patience"] == 8 and tr["max_epochs"] == 60 and tr["budget_hours_per_run"] == 12.0
    assert stability.check_stability(tr) == {
        "lr_schedule": {"kind": "warmup_plateau", "warmup_epochs": 1.0, "factor": 0.5, "plateau_patience": 3,
                        "min_fraction": 0.05},
        "ema_tau_epochs": 2.5, "min_epochs": 20}
    assert evaluate3.truncation_rule(tr) == {"tail_fraction": 0.2, "min_relative_improvement": 0.01}
    reason = tr["truncation_rule"]["reason"]
    assert "flagged and reported" in reason and "still descending at the end" in reason
    assert "0.143" in tr["stability_note"] and "patience 8" in tr["fail_fast"]["early_stopping"]
    assert "reduce-on-plateau" in tr["stability_note"] and "min_epochs 20" in tr["stability_note"]
    v31 = load_contract(V31)["training"]
    assert not set(stability.STABILITY_KEYS) & set(v31) and evaluate3.truncation_rule(v31) is None


@pytest.mark.parametrize("mutate", [
    lambda t: t.pop("ema_tau_epochs"), lambda t: t.update(ema_tau_epochs=True), lambda t: t.update(ema_tau_epochs=0),
    lambda t: t.update(min_epochs=20.0), lambda t: t.update(min_epochs=-1), lambda t: t.update(min_epochs=True),
    lambda t: t["lr_schedule"].update(kind="warmup_cosine"), lambda t: t["lr_schedule"].update(min_fraction=0),
    lambda t: t["lr_schedule"].update(factor=1.0), lambda t: t["lr_schedule"].update(plateau_patience=0),
    lambda t: t["lr_schedule"].update(plateau_patience=3.0), lambda t: t["lr_schedule"].pop("warmup_epochs"),
    lambda t: t.update(lr_schedule="plateau")])
def test_malformed_stability_settings_fail_closed(mutate):
    tr = copy.deepcopy(load_contract(V32)["training"])
    mutate(tr)
    with pytest.raises(ValueError):
        stability.check_stability(tr)


@pytest.mark.parametrize("mutate", [
    lambda t: t.pop("truncation_rule"), lambda t: t["truncation_rule"].update(min_relative_improvement=0),
    lambda t: t["truncation_rule"].update(tail_fraction=1.0), lambda t: t["truncation_rule"].update(tail_fraction=True)])
def test_a_schedule_without_a_valid_truncation_rule_fails_closed(mutate):
    tr = copy.deepcopy(load_contract(V32)["training"])
    mutate(tr)
    with pytest.raises(ValueError):
        evaluate3.truncation_rule(tr)


def test_the_stability_settings_ride_in_every_budget_that_trains_v32():
    tr32, tr31 = load_contract(V32)["training"], load_contract(V31)["training"]
    b = stability.carry({"batch_size": 128}, tr32)
    assert {k: b[k] for k in stability.STABILITY_KEYS} == {k: tr32[k] for k in stability.STABILITY_KEYS}
    assert stability.carry({"batch_size": 128}, tr31) == {"batch_size": 128}            # older contracts unchanged
    with pytest.raises(ValueError):
        stability.carry({}, tr31, required=True)                                         # the sweep requires them
    with pytest.raises(ValueError):
        stability.carry({}, {"ema_tau_epochs": 2.5})                                     # some but not all
    sweep = (ROOT / "scripts/chronos/chronos2_flow_cause_sweep.py").read_text()
    assert "out = carry(out, tr, required=True)" in sweep and 'STUDY_BASE = "flow_cause_v32_settings_s"' in sweep
    assert "truncation=evaluate3.truncation_rule(contract[\"training\"])" in sweep
    runner = (ROOT / "futures_foundation/orchestration/flow_cause.py").read_text()
    assert "budget = carry(budget, tr)" in runner


# ------------------------------------------------------------------ pure helpers
SCHED = {"kind": "warmup_plateau", "warmup_epochs": 1.0, "factor": 0.5, "plateau_patience": 3, "min_fraction": 0.05}


def test_warmup_is_linear_over_the_first_steps():
    f = [stability.warmup_factor(s, 10) for s in range(15)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0) and f[10:] == [1.0] * 5
    assert np.all(np.diff(f[:10]) > 0) and stability.warmup_factor(0, 0) == 1.0


def test_reduce_on_plateau_halves_after_three_flat_epochs_down_to_the_floor():
    scale, bad, seen = 1.0, 0, []
    for improved in [True, False, False, True, False, False, False] + [False] * 30:
        scale, bad = stability.plateau_update(scale, bad, improved, SCHED)
        seen.append(scale)
    assert seen[:6] == [1.0] * 6                      # an improvement resets the count before it reaches 3
    assert seen[6] == 0.5 and seen[9] == 0.25 and seen[12] == 0.125 and seen[15] == 0.0625
    assert seen[18] == pytest.approx(0.05) and seen[-1] == pytest.approx(0.05)      # floored at min_fraction
    assert stability.at_floor(seen[-1], SCHED) and not stability.at_floor(0.0625, SCHED)
    s2, b2 = stability.plateau_update(0.5, 2, True, SCHED)
    assert (s2, b2) == (0.5, 0)                        # a new best keeps the rate and resets the count


def test_ema_decay_and_the_stop_rule():
    assert stability.ema_decay(2.5, 400) == pytest.approx(0.999)
    assert stability.ema_decay(2.5, 114) == pytest.approx(1 - 1 / 285)
    assert stability.may_stop(19, 8, 8, 20, True) is False     # under min_epochs: keep training
    assert stability.may_stop(20, 8, 8, 20, False) is False    # the rate is not at its floor yet
    assert stability.may_stop(20, 7, 8, 20, True) is False
    assert stability.may_stop(20, 8, 8, 20, True) is True
    assert stability.may_stop(3, 3, 3, 0) is True              # older contracts: patience alone
    assert stability.stop_reason(60, 60) == "cap" and stability.stop_reason(35, 60) == "patience"


# ------------------------------------------------------------------ the scheduled-run "cut short" rule
RULE = {"tail_fraction": 0.2, "min_relative_improvement": 0.01}


def _hist(vals):
    best, out = math.inf, []
    for e, v in enumerate(vals):
        out.append({"epoch": e, "val_ssl": v, "best": v < best - 1e-6,
                    "curves": {"train_pinball_s1": 1.0, "validation_pinball_s1": v}})
        best = min(best, v)
    return out


def test_a_converged_curve_is_not_cut_short():
    vals = [0.9, 0.7, 0.6, 0.55, 0.52, 0.50, 0.49, 0.48, 0.475, 0.47, 0.466, 0.463, 0.461, 0.459, 0.458, 0.457,
            0.4565, 0.4560, 0.4557, 0.4555]                 # tail gain (0.457 - 0.4555) / 0.457 = 0.33%
    f = evaluate3.curve_flags(_hist(vals), 20, patience=8, truncation=RULE)
    assert f["best_epoch"] == 19 and f["stop_reason"] == "cap"
    assert f["tail_improvement"] == pytest.approx((0.457 - 0.4555) / 0.457)
    assert f["best_at_cap"] is False                        # converged: the best lands at the end
    old = evaluate3.curve_flags(_hist(vals), 20, patience=8)
    assert old["best_at_cap"] is True                       # the v3.1 patience-window rule would call it truncated


def test_a_still_descending_curve_is_cut_short():
    vals = [1.0 - 0.03 * e for e in range(20)]              # last 4 epochs: 0.55 -> 0.43, 22% relative
    f = evaluate3.curve_flags(_hist(vals), 20, patience=8, truncation=RULE)
    assert f["tail_improvement"] == pytest.approx((0.55 - 0.43) / 0.55) and f["best_at_cap"] is True


def test_the_one_percent_threshold_is_what_separates_them():
    """A 0.5% tail gain is convergence at 1%; a threshold mutated to 0 would call it truncated."""
    vals = [0.9 - 0.02 * e for e in range(16)] + [0.60, 0.599, 0.598, 0.597]
    vals[15] = 0.6                                          # running best after 16 epochs: 0.6
    f = evaluate3.curve_flags(_hist(vals), 20, patience=8, truncation=RULE)
    assert f["tail_improvement"] == pytest.approx(0.003 / 0.6)
    assert f["best_at_cap"] is False
    assert evaluate3.curve_flags(_hist(vals), 20, patience=8,
                                 truncation=dict(RULE, min_relative_improvement=0.004))["best_at_cap"] is True
    big = vals[:16] + [0.59, 0.58, 0.57, 0.5]                # 16.7%: truncated
    assert evaluate3.curve_flags(_hist(big), 20, patience=8, truncation=RULE)["best_at_cap"] is True


def test_a_patience_stopped_run_is_not_cut_short_and_a_missing_value_fails_closed():
    vals = [1.0 - 0.03 * e for e in range(15)]
    f = evaluate3.curve_flags(_hist(vals), 20, patience=8, truncation=RULE)
    assert f["stop_reason"] == "patience" and f["best_at_cap"] is False and f["tail_improvement"] is None
    h = _hist([1.0 - 0.001 * e for e in range(20)])
    h[3]["val_ssl"] = float("nan")
    assert evaluate3.curve_flags(h, 20, patience=8, truncation=RULE)["best_at_cap"] is True


# ------------------------------------------------------------------ the noise floor
def _run(seed, value, fwd, rev, best_at_cap=False, ran=20, need=12):
    return {"seed": seed, "value": value, "forward_worst2_month": fwd, "reverse_worst2_month": rev,
            "forward_regime_penalty": 0.0, "reverse_regime_penalty": 0.0, "skill_vs_lin": fwd + 0.01,
            "reverse_vs_rev_lin": rev + 0.01, "best_at_cap": best_at_cap, "epochs_run": ran, "min_epochs": need}


def test_the_noise_floor_decomposes_and_checks_the_stability_targets():
    runs = [_run(0, 0.10, 0.02, 0.18), _run(1, 0.12, 0.03, 0.19), _run(2, 0.11, 0.025, 0.17), _run(3, 0.13, 0.02, 0.2)]
    floor = sweep32.noise_floor(runs)
    assert floor["full_block_seed_sd"]["skill_vs_lin"] == pytest.approx(np.std([0.03, 0.04, 0.035, 0.03], ddof=1))
    assert floor["full_block_seed_sd"]["reverse_vs_rev_lin"] == pytest.approx(np.std([0.19, 0.2, 0.18, 0.21], ddof=1))
    assert set(sweep32.SEED_ROW) >= {"best_epoch", "stop_reason", "tail_improvement", "epochs_run", "min_epochs"}
    assert sweep32.STABILITY_TARGETS == {"max_seed_sd": 0.05}
    ok = sweep32.stability_targets(floor, runs)
    assert ok["met"] is True and ok["misses"] == []
    wide = sweep32.noise_floor([dict(r, value=v) for r, v in zip(runs, (0.17, 0.0, 0.25, -0.06))])
    assert sweep32.stability_targets(wide, runs)["met"] is False                     # SD 0.14 > 0.05
    for bad in (dict(best_at_cap=True), dict(best_at_cap=None), dict(epochs_run=11), dict(min_epochs=None)):
        rows = [dict(runs[0], **bad)] + runs[1:]
        assert sweep32.stability_targets(floor, rows)["met"] is False, bad
    d = floor["direction_seed_sd"]
    assert d["forward"] == pytest.approx(np.std([0.02, 0.03, 0.025, 0.02], ddof=1))
    assert d["reverse"] == pytest.approx(np.std([0.18, 0.19, 0.17, 0.2], ddof=1))


def test_a_noisy_reverse_direction_misses_the_targets_even_when_the_objective_does_not():
    runs = [_run(0, 0.10, 0.02, 0.10), _run(1, 0.11, 0.02, 0.22), _run(2, 0.10, 0.025, 0.05), _run(3, 0.11, 0.02, 0.2)]
    floor = sweep32.noise_floor(runs)
    assert floor["seed_sd"]["value"] <= 0.05 and floor["direction_seed_sd"]["forward"] <= 0.05
    out = sweep32.stability_targets(floor, runs)
    assert out["met"] is False and any(m.startswith("reverse seed SD") for m in out["misses"])
    floor.pop("direction_seed_sd")
    assert sweep32.stability_targets(floor, runs)["met"] is False                    # missing: fail closed


def test_the_search_gate_refuses_an_unmet_floor_except_in_tiny_mode():
    assert sweep32.floor_gate({"targets": {"met": True}}, tiny=False) is None
    for floor in ({"targets": {"met": False, "misses": ["x"]}}, {}, {"targets": None}, {"targets": {"met": 1}}, None):
        assert "misses the stability targets" in sweep32.floor_gate(floor, tiny=False)
        assert sweep32.floor_gate(floor, tiny=True) is None


# ------------------------------------------------------------------ the training loop (torch)
class _Builder:
    model_options = None

    class tab:
        rows = {"train": {"s": np.arange(64)}, "validation": {"s": np.arange(8)}}

    @staticmethod
    def batch(block, index, arm):
        return {"x": np.ones((len(index), 1), np.float32)}


def _family(vals, seen):
    import torch

    class Model(torch.nn.Module):
        encoder = None

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    class Family:
        lin_arm = "LIN"

        @staticmethod
        def build(arm, factory, device):
            torch.manual_seed(0)
            seen["model"] = Model()
            return seen["model"]

        @staticmethod
        def terms(model, batch, weights, *, train):
            if train:
                return {"total": ((model.w - 10.0) ** 2).sum() * batch["x"].mean()}
            seen.setdefault("eval_w", []).append(float(model.w))
            return {"total": torch.tensor(vals[len(seen["eval_w"]) - 1])}

        @staticmethod
        def epoch_curves(model, builder, arm, device, train_idx, val_idx):
            return {"w_eval": float(model.w)}

        @staticmethod
        def predict_and_save(model, builder, out_dir, arm, device, fit_idx, family):
            seen["final_w"] = float(model.w)
    return Family


def _budget(**k):
    b = {"learning_rate": 0.05, "weight_decay": 0.0, "max_epochs": 30, "patience": 2, "steps_per_epoch": 4,
         "batch_size": 4, "val_rows": 8, "readout_rows": 8, "curve_rows": 8,
         "lr_schedule": dict(SCHED), "ema_tau_epochs": 1.0, "min_epochs": 6}
    return b | k


def _train(tmp, budget, vals, on_epoch=None, seen=None):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    seen = {} if seen is None else seen
    out = train_arm(arm="FLOWD", seed=0, builder=_Builder, out_dir=tmp, budget=budget, weights={}, device="cpu",
                    identity="t", family=_family(vals, seen), log=lambda *_: None, on_epoch=on_epoch)
    return out, seen


@torch_only
def test_ema_updates_swaps_and_round_trips():
    import torch
    m = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(m.weight)
    ema = stability.Ema(m, 0.9)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema.update(m)                                            # warmup decay min(0.9, 2/11)
    d = 2 / 11
    assert float(ema.shadow["weight"]) == pytest.approx(1 - d)
    ema.swap(m)
    assert float(m.weight) == pytest.approx(1 - d) and float(ema.shadow["weight"]) == 1.0
    ema.swap(m)
    assert float(m.weight) == 1.0
    state = ema.state_dict()
    other = stability.Ema(m, 0.5)
    other.load_state_dict(state)
    assert other.decay == 0.9 and other.updates == 1 and float(other.shadow["weight"]) == pytest.approx(1 - d)
    with pytest.raises(RuntimeError):
        stability.Ema(torch.nn.Linear(1, 2), 0.9).load_state_dict(state)


FLAT = [1.0] + [2.0] * 40           # best at epoch 0, never improves


@torch_only
def test_train_arm_halves_on_plateau_and_stops_only_at_the_floor_after_min_epochs(tmp_path):
    out, _ = _train(tmp_path / "v32", _budget(), FLAT)
    hist = json.loads((tmp_path / "v32" / "history.json").read_text())["history"]
    # plateau x0.5 after epochs 3, 6, 9, 12 and to the 0.05 floor after epoch 15; patience 2 is met from epoch 2
    assert out["epochs_run"] == 16 and out["stop_reason"] == "patience" and out["min_epochs"] == 6
    lrs = [h["lr_end"] for h in hist]
    assert lrs[:4] == pytest.approx([0.05] * 4) and lrs[4:7] == pytest.approx([0.025] * 3)
    assert lrs[13:16] == pytest.approx([0.05 * 0.0625] * 3) and hist[-1]["lr_scale_next"] == pytest.approx(0.05)
    short, _ = _train(tmp_path / "min", _budget(min_epochs=25), FLAT)
    assert short["epochs_run"] == 25                    # at the floor from epoch 16, but not before min_epochs
    old = {k: v for k, v in _budget().items() if k not in stability.STABILITY_KEYS}
    out_old, _ = _train(tmp_path / "old", old, FLAT)
    assert out_old["epochs_run"] == 3 and "min_epochs" not in out_old                         # v3.1 behaviour unchanged
    with pytest.raises(ValueError):
        _train(tmp_path / "partial", {k: v for k, v in _budget().items() if k != "ema_tau_epochs"}, FLAT)


@torch_only
def test_a_resumed_run_keeps_the_plateau_state_and_min_epochs(tmp_path):
    full, _ = _train(tmp_path / "full", _budget(), FLAT)

    class Stop(Exception):
        pass

    def stop_at(epoch, record):
        if epoch == 4:                                  # patience exhausted, the rate halved once, under min_epochs
            raise Stop
    with pytest.raises(Stop):
        _train(tmp_path / "cut", _budget(), FLAT, on_epoch=stop_at)
    resumed, _ = _train(tmp_path / "cut", _budget(), FLAT, seen={"eval_w": [0.0] * 5})
    assert resumed["epochs_run"] == full["epochs_run"] == 16
    h_full = json.loads((tmp_path / "full" / "history.json").read_text())["history"]
    h_cut = json.loads((tmp_path / "cut" / "history.json").read_text())["history"]
    assert [h["lr_end"] for h in h_cut] == pytest.approx([h["lr_end"] for h in h_full])


@torch_only
def test_every_evaluation_and_the_saved_state_read_the_ema_weights(tmp_path):
    vals = [1.0 - 0.01 * e for e in range(30)]               # improves every epoch: the best is the last
    raw = []
    seen = {}
    out, seen = _train(tmp_path / "r", _budget(), vals, on_epoch=lambda e, rec: raw.append(float(seen["model"].w)),
                       seen=seen)
    hist = json.loads((tmp_path / "r" / "history.json").read_text())["history"]
    ema_w = [h["curves"]["w_eval"] for h in hist]
    assert seen["eval_w"] == pytest.approx(ema_w)            # the validation loss saw the same (EMA) weights
    assert all(0 < e < r for e, r in zip(ema_w, raw))         # the EMA lags the raw weights heading to 10
    assert seen["final_w"] == pytest.approx(ema_w[-1])       # the saved / predicted state is the EMA at the best epoch
    assert out["ema_decay"] == pytest.approx(1 - 1 / 4)


@torch_only
def test_a_resumed_run_reproduces_an_uninterrupted_one(tmp_path):
    vals = [1.0 - 0.01 * e for e in range(30)]
    full, s_full = _train(tmp_path / "full", _budget(), vals)

    class Stop(Exception):
        pass

    def stop_at_3(epoch, record):
        if epoch == 3:
            raise Stop
    with pytest.raises(Stop):
        _train(tmp_path / "cut", _budget(), vals, on_epoch=stop_at_3)
    seen = {"eval_w": [0.0] * 4}                             # the scripted validation losses continue at epoch 4
    resumed, seen = _train(tmp_path / "cut", _budget(), vals, seen=seen)
    assert resumed["best_epoch"] == full["best_epoch"] and resumed["epochs_run"] == full["epochs_run"]
    assert seen["final_w"] == pytest.approx(s_full["final_w"], rel=1e-6)
    h_full = json.loads((tmp_path / "full" / "history.json").read_text())["history"]
    h_cut = json.loads((tmp_path / "cut" / "history.json").read_text())["history"]
    assert [h["curves"]["w_eval"] for h in h_cut] == pytest.approx([h["curves"]["w_eval"] for h in h_full], rel=1e-6)
    assert [h["lr_end"] for h in h_cut] == pytest.approx([h["lr_end"] for h in h_full])
