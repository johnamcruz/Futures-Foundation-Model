"""The simple walk-forward of the frozen stage A v3.2 design (configs/flow_cause/simple_walk_forward.json).

One candidate (FLOWD), one linear unit (LIN) and one price-only control (GEOM), one seed: the checkpoint block, then the
test years 2023, 2024 and 2025 in order; the first that does not pass ends the run. Data, folds, training and every
statistic are the full plan's own code and the contract is unchanged; only which models train and which tests decide differ.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
from unittest import mock

from .flow_cause import GateStop, Refused, Runner, _atomic_json

PLAN_KEYS = {"schema", "approved", "contract_version", "checkpoint", "folds", "arms", "seed", "budget_hours_per_run",
             "why_geom", "checkpoint_rule", "fold_rule", "not_run", "no_retuning"}
SHARED_UNITS = ("preflight_A", "features", "sessions", "price_cache", "depth_cache", "ofi_cache", "smoke_A")


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    if set(plan) != PLAN_KEYS or plan["schema"] != "flow_cause_simple_walk_forward_v1":
        raise ValueError("simple walk-forward plan: unknown schema or keys (fail closed)")
    if plan["folds"] != ["A", "B", "C"] or plan["arms"] != ["LIN", "FLOWD", "GEOM"] or plan["checkpoint"] != "Ainner":
        raise ValueError("simple walk-forward plan: folds A, B, C and arms LIN, FLOWD, GEOM are fixed (fail closed)")
    return plan


def reuse_finished(runner: Runner, source: Path, plan: dict) -> None:
    """Start from another run's finished checkpoint models. Only with the same contract and the same code: their
    identity then is this run's own. Files are copied; the source run is never written to."""
    if runner.state["units"]:
        return                                   # resuming
    state = json.loads((Path(source) / "state.json").read_text())
    contract = runner.contract("A")
    if state["contract_sha_A"] != contract["_sha256"] or state["code_sha256"] != runner.code_sha():
        raise Refused("the source run used another contract or other code: its models cannot be reused")
    if state["units"]["smoke_A"].get("quick") is not False:
        raise Refused("the source run's smoke was quick")
    fold = f"fold_{plan['checkpoint']}"
    units = {k: state["units"][k] for k in SHARED_UNITS}
    for arm in ("LIN", "FLOWD"):
        key = f"A/{plan['checkpoint']}/{arm}/{plan['seed']}"
        name = f"{arm}_seed{plan['seed']}"
        units[key] = state["units"][key]         # only a finished unit is in the state
        shutil.copytree(Path(source) / "stage_A" / fold / name, runner.run_dir / "stage_A" / fold / name,
                        dirs_exist_ok=True)
    runner.state["units"] = units
    runner.state["reused_from"] = str(Path(source).name)
    _atomic_json(runner.state_path, runner.state)


def score(fold_dir: Path, builder, contract: dict, seed: int) -> dict:
    """Every number the rules read, from the saved predictions on the test rows."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3 as ev3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import load_preds
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import paired_skill
    ev, tr = contract["evaluation"], contract["training"]
    days, draws, col = builder.tab.rows["test"]["day"], ev["bootstrap_draws"], ev["collapse"]
    flowd = ev3.forward_loss(fold_dir, builder, "FLOWD", seed)
    tests = {arm: paired_skill([flowd], [ev3.forward_loss(fold_dir, builder, arm, seed)], days, draws=draws)
             for arm in ("LIN", "GEOM")}
    reverse = paired_skill([ev3.reverse_loss(fold_dir, builder, "FLOWD", seed)],
                           [ev3.reverse_loss(fold_dir, builder, "REV_PRICE", seed)], days, draws=draws)
    lin = json.loads((Path(fold_dir) / f"LIN_seed{seed}" / "report.json").read_text())
    run = json.loads((Path(fold_dir) / f"FLOWD_seed{seed}" / "report.json").read_text())
    return {
        "tests": tests, "reverse_REV_PRICE": reverse,
        "noninferiority": ev3.noninferiority(fold_dir, builder, contract, [seed]),
        "depth_swap": ev3.swap_test(fold_dir, builder, [seed], draws=draws, sesoi=ev["sesoi"]["forward"]["DEPTH_SHUF"]),
        "collapse_FLOWD_seed0": collapse_check(load_preds(fold_dir, "FLOWD", [seed])[0]["test_zf"],
                                               rank_min=col["effective_rank_min"], std_min=col["std_min"],
                                               std_frac=col["std_frac"]),
        "scorecard": ev3.scorecard(fold_dir, builder, {a: (("FLOWD", seed), (a, seed)) for a in ("LIN", "GEOM")},
                                   draws=draws),
        "generalization_FLOWD_seed0": ev3.generalization(fold_dir, builder, "FLOWD", seed, max_epochs=tr["max_epochs"],
                                                         patience=tr["patience"], truncation=ev3.truncation_rule(tr)),
        "lin_converged": lin.get("converged"),
        "noninferiority_baseline_converged": lin.get("converged_noninferiority_baseline"),
        "representation_not_improved": run.get("representation_not_improved"),
        "best_epoch": run.get("best_epoch"), "epochs_run": run.get("epochs_run"),
    }


def fold_reasons(m: dict) -> list[str]:
    """Why a test year does not pass (empty: PASS). A missing or malformed value is a reason (fail closed)."""
    out = []

    def need(ok, text):
        if ok is not True:
            out.append(text)

    try:
        need(m["lin_converged"], "LIN did not converge")
        need(m["noninferiority_baseline_converged"], "the strong linear baseline did not converge")
        need(m["representation_not_improved"] is False, "FLOWD's features did not improve in training")
        need(m["collapse_FLOWD_seed0"]["ok"], "FLOWD's features collapsed")
        for name, t in (("forward over LIN", m["tests"]["LIN"]), ("forward over price only (GEOM)", m["tests"]["GEOM"]),
                        ("reverse over price only (REV_PRICE)", m["reverse_REV_PRICE"])):
            need(bool(t["lower"] > 0), f"{name}: skill {t['point']:.4f}, lower bound {t['lower']:.4f} not above 0")
        for d in ("forward", "reverse"):
            t, s = m["noninferiority"][d], m["depth_swap"][d]
            need(t["outcome"] == "PASS", f"non-inferiority {d}: {t['outcome']} (lower bound {t['lower']:.4f}, margin "
                                         f"{-t['delta']:.4f})")
            need(s["outcome"] == "PASS", f"depth swap {d}: skill {s['point']:.4f}, lower bound {s['lower']:.4f}")
        gen = m["generalization_FLOWD_seed0"]
        need(gen["underfit"] is False, "FLOWD is underfit (worse than LIN on its own training rows)")
        need(gen["best_at_cap"] is False, "FLOWD was cut short: still improving at the epoch cap")
    except (KeyError, TypeError, ValueError) as error:
        out.append(f"a value is missing or malformed ({error!r}): fail closed")
    return out


def _run_block(runner: Runner, hooks, contract: dict, plan: dict, fold_id: str, override: dict | None) -> dict:
    unit = f"simple/{fold_id}"
    if runner.done(unit):
        return runner.done(unit)
    stage_dir = runner.run_dir / "stage_A"
    fold_dir = stage_dir / f"fold_{fold_id}"
    builder, _, info, norm = hooks.builder(runner, contract, fold_id, override)
    _atomic_json(fold_dir / "fold_info.json", info)
    (fold_dir / "normalizer.json").write_text(norm.to_json())
    timed = copy.deepcopy(contract)              # the time bound only: training never reads it
    timed["training"]["budget_hours_per_run"] = plan["budget_hours_per_run"]
    budget = hooks.fold_budget(hooks.budget(runner.done("smoke_A")), builder, timed)
    runner.log(f"simple {fold_id}: {budget['steps_per_epoch']} steps per epoch, at most {budget['hours_upper']} h per run")
    for arm in plan["arms"]:
        runner.train_unit(contract, stage_dir, fold_id, arm, plan["seed"], builder, budget, info, trainer=hooks.trainer)
    metrics = score(fold_dir, builder, contract, plan["seed"])
    rule = fold_reasons(metrics)
    if fold_id == plan["checkpoint"]:
        reasons, reported = hooks.smoke_gate(contract, metrics), rule
    else:
        reasons, reported = rule, []
    result = {"outcome": "STOP" if reasons else "PASS", "reasons": reasons, "reported_fold_rule": reported}
    _atomic_json(fold_dir / "simple_metrics.json", metrics)
    _atomic_json(fold_dir / "simple_decision.json", result)
    runner.mark(unit, result)
    runner.log(f"simple {fold_id}: {result['outcome']} {reasons}")
    return result


def run_simple(runner: Runner, hooks, plan_path: Path, source: Path | None = None) -> str:
    """PASS: the checkpoint and all three test years passed. Resumable: call again with the same run id."""
    plan = load_plan(plan_path)
    recorded = runner.state.setdefault("simple_plan", plan)
    if recorded != plan:
        raise Refused("the plan changed since this run started; use a new run id")
    if source is not None:
        reuse_finished(runner, source, plan)
    contract = runner.contract("A")
    runner.check_code()
    runner.preflight(contract)
    if not runner.done("smoke_A"):
        raise Refused("no measured budget: start from a finished checkpoint (--reuse-run)")
    try:
        inner = hooks.inner_split(contract, runner.sessions(contract)["calendar"])
        for fold_id in [plan["checkpoint"], *plan["folds"]]:
            result = _run_block(runner, hooks, contract, plan, fold_id, inner if fold_id == plan["checkpoint"] else None)
            if result["outcome"] != "PASS":
                return result["outcome"]
        runner.retention_after(contract)
    except GateStop as stop:
        runner.log(f"stopped: {stop.reasons}")
        return stop.outcome
    return "PASS"


FINAL_HOLD_EVERY = 21          # 21 sessions apart walks through the weekdays (a donor day shares its row's weekday)


def spread_split(fold: dict, calendar, usable, **_):
    """The full training's split: every ``FINAL_HOLD_EVERY``-th usable session of the whole range is kept out for early
    stopping and the learning-rate schedule, every other one trains, so every year is learned. The held-out days sit
    between training days without a purge, unlike the walk-forward's later, purged block: their loss picks the epoch and
    is no out-of-time evidence. The test block repeats them only because the trainer writes predictions for one."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.folds import FoldSplit
    days = [d for d in sorted(calendar) if fold["fit_start"] <= d <= fold["fit_end"] and d in usable]
    held = tuple(days[FINAL_HOLD_EVERY // 2::FINAL_HOLD_EVERY])
    if len(held) < 20:
        raise ValueError(f"full training: only {len(held)} held-out sessions (fail closed)")
    return FoldSplit(fold=str(fold["id"]), train=tuple(d for d in days if d not in set(held)), validation=held, test=held)


def final_reasons(run_dir: Path, contract: dict) -> list[str]:
    """Why the full model is not exported (empty: export): the walk-forward's own health rules that need no baseline."""
    import numpy as np
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate3 import curve_flags, truncation_rule
    report = json.loads((Path(run_dir) / "report.json").read_text())
    col, tr = contract["evaluation"]["collapse"], contract["training"]
    with np.load(Path(run_dir) / "pred.npz") as pred:
        collapse = collapse_check(pred["test_zf"], rank_min=col["effective_rank_min"], std_min=col["std_min"],
                                  std_frac=col["std_frac"])
    curve = curve_flags(report.get("history", []), tr["max_epochs"], tr["patience"], truncation_rule(tr))
    out = []
    if report.get("representation_not_improved") is not False:
        out.append("the features did not improve in training")
    if collapse["ok"] is not True:
        out.append(f"the features collapsed (effective rank {collapse['effective_rank']:.1f})")
    if curve["best_at_cap"] is not False:
        out.append("cut short: still improving at the epoch cap, or its learning curve is missing")
    return out


def run_final(runner: Runner, hooks, plan_path: Path) -> str:
    """The full 2021-2025 model: FLOWD only, after every test year passed in this run id. Resumable."""
    plan = load_plan(plan_path)
    if runner.state.get("simple_plan") != plan:
        raise Refused("this run id has no walk-forward under this plan")
    failed = [f for f in [plan["checkpoint"], *plan["folds"]] if (runner.done(f"simple/{f}") or {}).get("outcome") != "PASS"]
    if failed:
        raise Refused(f"the full training needs every test year passed; not passed: {failed}")
    contract = runner.contract("A")
    runner.check_code()
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import folds as fc_folds
    with mock.patch.object(fc_folds, "make_fold", spread_split):
        builder, _, info, norm = hooks.builder(runner, contract, "final", None)
    stage_dir = runner.run_dir / "stage_A"
    _atomic_json(stage_dir / "fold_final" / "fold_info.json", info)
    (stage_dir / "fold_final" / "normalizer.json").write_text(norm.to_json())
    timed = copy.deepcopy(contract)
    timed["training"]["budget_hours_per_run"] = plan["budget_hours_per_run"]
    budget = hooks.fold_budget(hooks.budget(runner.done("smoke_A")), builder, timed)
    runner.log(f"full training: {info['split']} sessions, {budget['steps_per_epoch']} steps per epoch, at most "
               f"{budget['hours_upper']} h")
    runner.train_unit(contract, stage_dir, "final", "FLOWD", plan["seed"], builder, budget, info, trainer=hooks.trainer)
    reasons = final_reasons(stage_dir / "fold_final" / f"FLOWD_seed{plan['seed']}", contract)
    if reasons:
        runner.log(f"full training: STOP {reasons}; nothing exported")
        return "STOP"
    written = runner.export_fold_checkpoints(contract, stage_dir, "final", builder, norm, info, hooks, None)
    runner.retention_after(contract)
    runner.log(f"full training done: {written}")
    return "PASS"
