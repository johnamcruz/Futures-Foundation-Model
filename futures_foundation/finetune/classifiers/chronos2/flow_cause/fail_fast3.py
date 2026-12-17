"""Contract v3 fail-fast run order within a development fold (torch-free). It only ends work early.

Order: LIN (with LIND, REV_LIN, REV_PRICE in the same deterministic unit) -> FLOWD s0 -> FLOW s0 ->
SCALAR s0 -> DEPTH_SHUF, SHUF, GEOM, PRICE on ``secondary_seeds`` -> seeds 1.. of FLOWD, FLOW, SCALAR.

Every stop implies the fold cannot PASS under :mod:`.decision3` (which pairs FLOWD seed k with FLOW and
SCALAR seed k and with every single-seed control and baseline), so fail-fast never turns a fail into a pass:

- before training: a departure slice (span-1 inputs) with n < ``min_slice_n`` is INSUFFICIENT, not PASS;
- after FLOWD seed k: its forward skill over LIN has point < 0, or its z collapsed, or its reverse skill over
  REV_LIN or over REV_PRICE has point < 0 (``per_seed[k]`` of those primaries: every-seed-positive fails);
- after FLOW seed k: FLOWD k over FLOW k has point < 0, or so has a departure slice with n >= min_slice_n;
- after SCALAR seed k: FLOWD k over SCALAR k has point < 0;
- after DEPTH_SHUF (seed 0): FLOWD seed 0 over DEPTH_SHUF has point < 0.
"""
from __future__ import annotations

from .checks import collapse_check
from .fail_fast import before_training, compute_account, enabled, secondary_seeds, stops_apply, v1_plan  # noqa: F401
from .stats import paired_skill

CANDIDATE, PER_SEED = "FLOWD", ("FLOWD", "FLOW", "SCALAR")
CONTROLS = ("DEPTH_SHUF", "SHUF", "GEOM", "PRICE")


def plan(contract: dict, hooks) -> list[tuple[str, int]]:
    seeds = list(contract["training"]["seeds"])
    if not enabled(contract):
        return v1_plan(contract, hooks)
    sec = secondary_seeds(contract)
    if seeds[0] not in sec or not set(sec) <= set(seeds):
        raise RuntimeError(f"fail_fast.secondary_seeds {sec} must include seed {seeds[0]} and be within {seeds}")
    order = [(hooks.lin_arm, seeds[0])] + [(arm, seeds[0]) for arm in PER_SEED]
    order += [(arm, s) for s in sec for arm in CONTROLS]
    order += [(arm, s) for s in seeds[1:] for arm in PER_SEED]
    return order


def _skill(cand, ctrl, days, draws) -> dict:
    t = paired_skill([cand], [ctrl], days, draws=draws)
    return {k: t[k] for k in ("point", "lower", "upper", "se")}


def _check(reasons, numbers, key, cand, ctrl, days, draws, text):
    t = numbers[key] = _skill(cand, ctrl, days, draws)
    if not t["point"] >= 0:                      # NaN fails closed
        reasons.append(f"fail-fast: {text} (skill {t['point']:.4f}, 90% interval [{t['lower']:.4f}, "
                       f"{t['upper']:.4f}]); every-seed-positive cannot hold, so the fold cannot pass")


def after_run(contract: dict, hooks, fold_dir, builder, arm: str, seed: int) -> tuple[list[str], dict]:
    if not enabled(contract) or arm not in PER_SEED + ("DEPTH_SHUF",):
        return [], {}
    ev = contract["evaluation"]
    days = builder.tab.rows["test"]["day"]
    draws = ev["bootstrap_draws"]
    seed0 = contract["training"]["seeds"][0]
    k = seed if arm in PER_SEED else seed0
    cand = hooks.primary_loss(fold_dir, builder, CANDIDATE, k)
    reasons, numbers = [], {}
    if arm == CANDIDATE:
        _check(reasons, numbers, f"FLOWD_s{k}_vs_LIN", cand, hooks.primary_loss(fold_dir, builder, "LIN", seed0),
               days, draws, f"FLOWD seed {k} explains less of r0_1 than LIN")
        col = ev["collapse"]
        check = collapse_check(hooks.candidate_z(fold_dir, CANDIDATE, k), rank_min=col["effective_rank_min"],
                               std_min=col["std_min"], std_frac=col["std_frac"])
        numbers[f"FLOWD_s{k}_collapse"] = check
        if not check["ok"]:
            reasons.append(f"fail-fast: FLOWD seed {k} z collapsed (the decision STOPs on any collapsed seed)")
        rev = hooks.reverse_loss(fold_dir, builder, CANDIDATE, k)
        for base in ("REV_LIN", "REV_PRICE"):
            _check(reasons, numbers, f"reverse_FLOWD_s{k}_vs_{base}", rev,
                   hooks.reverse_loss(fold_dir, builder, base, seed0), days, draws,
                   f"FLOWD seed {k}'s reverse head recovers the span's flow and depth worse than {base}")
    elif arm == "FLOW":
        flow = hooks.primary_loss(fold_dir, builder, "FLOW", k)
        _check(reasons, numbers, f"FLOWD_s{k}_vs_FLOW_s{k}", cand, flow, days, draws,
               f"FLOWD seed {k} explains less than FLOW seed {k} (depth adds nothing)")
        min_n = ev.get("min_slice_n", 0)
        for name, sel in hooks.departure_slices(builder).items():
            if int(sel.sum()) < max(min_n, 1):
                continue
            _check(reasons, numbers, f"slice_{name}_s{k}", cand[sel], flow[sel], days[sel], draws,
                   f"departure slice {name}, FLOWD seed {k} below FLOW seed {k}")
    elif arm == "SCALAR":
        _check(reasons, numbers, f"FLOWD_s{k}_vs_SCALAR_s{k}", cand, hooks.primary_loss(fold_dir, builder, "SCALAR", k),
               days, draws, f"FLOWD seed {k} explains less than SCALAR seed {k}")
    else:
        _check(reasons, numbers, f"FLOWD_s{k}_vs_DEPTH_SHUF", cand,
               hooks.primary_loss(fold_dir, builder, "DEPTH_SHUF", seed), days, draws,
               f"FLOWD seed {k} explains less than DEPTH_SHUF (another session's depth)")
    return reasons, numbers
