"""Fail-fast run order within a fold (contract v2; torch-free). It only ends work early.

Order: LIN, the candidate (FLOW / FLOW-history) seed 0, SCALAR seed 0, the secondary arms
(PROXY, SHUF, the price-only twin, ORACLE) on ``fail_fast.secondary_seeds`` only, then
seeds 1.. of the candidate and SCALAR, the arms the pass rule still needs.

Every stop condition implies the fold **cannot PASS** under the unchanged pass rule
(:mod:`.decision`), so fail-fast never turns a fail into a pass and never stops a fold
that could have passed; it only saves the remaining runs:

- stage A, before training: a departure slice (inputs only) with n < ``min_slice_n`` is
  INSUFFICIENT, which is not PASS;
- after the candidate's seed k: its primary skill over LIN on the test rows has a point
  below 0 (``per_seed[k]`` of the fold's primary test is exactly this number, so "every seed
  positive" fails), or its z collapsed (the decision STOPs on any collapsed seed);
- after SCALAR's seed k: the candidate's seed k over SCALAR's seed k has a point below 0
  (the primary test pairs seed k with seed k), and for stage A the same per departure slice
  with n >= ``min_slice_n``.

The coordinator's "95% upper bound below 0" is reported beside the point but does not stop
on its own: with a non-negative point it does not imply a non-pass.
"""
from __future__ import annotations

from .checks import collapse_check
from .stats import paired_skill


def enabled(contract: dict) -> bool:
    return bool(contract["training"].get("fail_fast"))


def secondary_seeds(contract: dict) -> list:
    ff = contract["training"].get("fail_fast")
    return list(ff["secondary_seeds"]) if ff else list(contract["training"]["seeds"])


def plan(contract: dict, hooks) -> list[tuple[str, int]]:
    """The fold's (arm, seed) runs in order."""
    seeds = list(contract["training"]["seeds"])
    if not enabled(contract):
        return [(arm, seed) for seed in seeds for arm in hooks.arms
                if not (hooks.deterministic(arm) and seed != seeds[0])]
    lin, cand, scal = hooks.lin_arm, hooks.timing_arm, hooks.scalar_arm
    sec = secondary_seeds(contract)
    if seeds[0] not in sec or not set(sec) <= set(seeds):
        raise RuntimeError(f"fail_fast.secondary_seeds {sec} must include seed {seeds[0]} and be within {seeds}")
    order = [(lin, seeds[0]), (cand, seeds[0]), (scal, seeds[0])]
    order += [(arm, s) for s in sec for arm in hooks.arms if arm not in (lin, cand, scal)]
    order += [(arm, s) for s in seeds[1:] for arm in (cand, scal)]
    return order


def v1_plan(contract: dict, hooks) -> list[tuple[str, int]]:
    """The v1 run list (every arm on every seed, the deterministic LIN once): the compute baseline."""
    seeds = contract["training"]["seeds"]
    return [(arm, seed) for seed in seeds for arm in hooks.arms if not (hooks.deterministic(arm) and seed != seeds[0])]


def v1_plan_size(contract: dict, hooks) -> int:
    return len(v1_plan(contract, hooks))


def stops_apply(contract: dict, fold_id: str) -> bool:
    """Fail-fast stops apply to development folds only: fold 3 is the one-shot look and always runs its
    full plan (a stopped A look would leave stage C's look without its warm-start encoders)."""
    return enabled(contract) and str(fold_id) not in ("3", "final")


def before_training(contract: dict, hooks, builder) -> list[str]:
    if not enabled(contract):
        return []
    min_n = contract["evaluation"].get("min_slice_n")
    out = []
    for name, sel in hooks.departure_slices(builder).items():
        if min_n is not None and int(sel.sum()) < min_n:
            out.append(f"fail-fast before training: departure slice {name} has n {int(sel.sum())} < {min_n} "
                       "(INSUFFICIENT is not PASS)")
    return out


def _skill(cand, ctrl, days, draws) -> dict:
    t = paired_skill([cand], [ctrl], days, draws=draws)
    return {k: t[k] for k in ("point", "lower", "upper", "se")}


def after_run(contract: dict, hooks, fold_dir, builder, arm: str, seed: int) -> tuple[list[str], dict]:
    """Stop reasons (each implies the fold cannot pass) and the interim numbers, after one run."""
    if not enabled(contract) or arm not in (hooks.timing_arm, hooks.scalar_arm):
        return [], {}
    ev = contract["evaluation"]
    seeds = contract["training"]["seeds"]
    days = builder.tab.rows["test"]["day"]
    draws = ev["bootstrap_draws"]
    cand = hooks.primary_loss(fold_dir, builder, hooks.timing_arm, seed)
    reasons, numbers = [], {}
    if arm == hooks.timing_arm:
        lin = hooks.primary_loss(fold_dir, builder, hooks.lin_arm, seeds[0])
        t = numbers[f"{arm}_s{seed}_vs_{hooks.lin_arm}"] = _skill(cand, lin, days, draws)
        if t["point"] < 0:
            reasons.append(f"fail-fast: {arm} seed {seed} explains less than {hooks.lin_arm} on the primary target "
                           f"(skill {t['point']:.4f}, 90% interval [{t['lower']:.4f}, {t['upper']:.4f}]); "
                           "every-seed-positive cannot hold, so the fold cannot pass")
        col = ev["collapse"]
        check = collapse_check(hooks.candidate_z(fold_dir, arm, seed), rank_min=col["effective_rank_min"],
                               std_min=col["std_min"], std_frac=col["std_frac"])
        numbers[f"{arm}_s{seed}_collapse"] = check
        if not check["ok"]:
            reasons.append(f"fail-fast: {arm} seed {seed} z collapsed (the decision STOPs on any collapsed seed)")
    else:
        scal = hooks.primary_loss(fold_dir, builder, hooks.scalar_arm, seed)
        t = numbers[f"{hooks.timing_arm}_s{seed}_vs_{arm}_s{seed}"] = _skill(cand, scal, days, draws)
        if t["point"] < 0:
            reasons.append(f"fail-fast: {hooks.timing_arm} seed {seed} explains less than {arm} seed {seed} "
                           f"(skill {t['point']:.4f}, 90% interval [{t['lower']:.4f}, {t['upper']:.4f}]); "
                           "the fold cannot pass")
        min_n = ev.get("min_slice_n", 0)
        for name, sel in hooks.departure_slices(builder).items():
            if int(sel.sum()) < max(min_n, 1):
                continue
            ts = numbers[f"slice_{name}_s{seed}"] = _skill(cand[sel], scal[sel], days[sel], draws)
            if ts["point"] < 0:
                reasons.append(f"fail-fast: departure slice {name}, {hooks.timing_arm} seed {seed} below {arm} seed "
                               f"{seed} (skill {ts['point']:.4f}); the slice cannot pass")
    return reasons, numbers


def compute_account(v1_runs: list, v2_runs: list, done: set, flow_arms, hours_per_flow_run: float | None) -> dict:
    """One started fold: runs trained, against the v1 plan (what v1 would have trained in this fold)
    and the v2 plan; hours saved = v1 flow-encoder runs not trained x the smoke's per-run upper estimate."""
    saved = [(a, s) for a, s in v1_runs if (a, s) not in done]
    flow_saved = [(a, s) for a, s in saved if a in flow_arms]
    return {"v1_planned": len(v1_runs), "v2_planned": len(v2_runs), "trained": len(done),
            "not_trained_vs_v1": [f"{a} seed {s}" for a, s in saved],
            "flow_runs_saved": len(flow_saved),
            "hours_saved_upper": None if hours_per_flow_run is None else float(len(flow_saved) * hours_per_flow_run)}

