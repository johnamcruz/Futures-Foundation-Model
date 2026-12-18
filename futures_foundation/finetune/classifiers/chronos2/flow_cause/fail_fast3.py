"""Contract v3 fail-fast run order within a development fold (torch-free). It only ends work early.

Order: LIN (with LIND, REV_LIN, REV_PRICE in the same deterministic unit) -> FLOWD s0 -> FLOW s0 ->
SCALAR s0 -> DEPTH_SHUF, SHUF, GEOM, PRICE on ``secondary_seeds`` -> seeds 1.. of FLOWD, FLOW, SCALAR.

Every stop implies the fold cannot PASS under :mod:`.decision3` (which pairs FLOWD seed k with FLOW and
SCALAR seed k and with every single-seed control and baseline), so fail-fast never turns a fail into a pass:

- before training: a departure slice (span-1 inputs) with n < ``min_slice_n`` is INSUFFICIENT, not PASS;
- after FLOWD seed k: its forward skill over LIN or reverse skill over REV_PRICE has point < 0
  (``per_seed[k]`` of a superiority primary: every-seed-positive fails), or its z collapsed; after the last
  FLOWD seed, the fold's own non-inferiority tests (forward vs LIN_OFI_DEPTH_P, reverse vs REV_LIN; same rows,
  seeds, draws and bootstrap seed as the decision) are not PASS;
- after FLOW / SCALAR seed k: FLOWD k over it (forward or reverse) has point < 0; after FLOW also a departure
  slice with n >= min_slice_n;
- after DEPTH_SHUF, SHUF (forward and reverse) and PRICE (forward), seed 0: FLOWD seed 0 over it has point < 0.
Contract v3.2: after FLOWD seed k, its depth swap skill (real vs donor depth, same model) has point <= 0, forward or
reverse (the gating swap test needs every seed positive); the trained DEPTH_SHUF arm stops nothing (reported, failing
only when FLOWD is confidently worse over all seeds, which one seed cannot establish).
"""
from __future__ import annotations

from .checks import collapse_check
from .fail_fast import before_training, compute_account, enabled, secondary_seeds, stops_apply, v1_plan  # noqa: F401
from .evaluate3 import contract_label, swap_test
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
    if not enabled(contract) or arm not in PER_SEED + ("DEPTH_SHUF", "SHUF", "PRICE"):
        return [], {}
    ev = contract["evaluation"]
    days = builder.tab.rows["test"]["day"]
    draws = ev["bootstrap_draws"]
    seeds = list(contract["training"]["seeds"])
    seed0 = seeds[0]
    k = seed if arm in PER_SEED else seed0
    cand = hooks.primary_loss(fold_dir, builder, CANDIDATE, k)
    rev = (lambda: hooks.reverse_loss(fold_dir, builder, CANDIDATE, k))
    reasons, numbers = [], {}

    def forward_vs(ctrl_arm, ctrl_seed, text):
        _check(reasons, numbers, f"FLOWD_s{k}_vs_{ctrl_arm}", cand,
               hooks.primary_loss(fold_dir, builder, ctrl_arm, ctrl_seed), days, draws, text)

    def reverse_vs(ctrl_arm, ctrl_seed, text):
        _check(reasons, numbers, f"reverse_FLOWD_s{k}_vs_{ctrl_arm}", rev(),
               hooks.reverse_loss(fold_dir, builder, ctrl_arm, ctrl_seed), days, draws, text)

    v32 = contract_label(contract) == "v3.2"
    if arm == CANDIDATE:
        forward_vs("LIN", seed0, f"FLOWD seed {k} explains less of r0_1 than LIN")
        if v32:                          # the gating depth swap needs every seed positive, in both directions
            swap = swap_test(fold_dir, builder, [k], draws=draws)
            numbers[f"FLOWD_s{k}_depth_swap"] = {d: {x: swap[d][x] for x in ("point", "lower", "upper")}
                                                 for d in ("forward", "reverse")}
            for d in ("forward", "reverse"):
                if not swap[d]["point"] > 0:             # NaN fails closed
                    reasons.append(f"fail-fast: FLOWD seed {k} reads no {d} value from the book's content (depth swap "
                                   f"skill {swap[d]['point']:.4f}); every-seed-positive cannot hold, so the fold "
                                   "cannot pass")
        col = ev["collapse"]
        check = collapse_check(hooks.candidate_z(fold_dir, CANDIDATE, k), rank_min=col["effective_rank_min"],
                               std_min=col["std_min"], std_frac=col["std_frac"])
        numbers[f"FLOWD_s{k}_collapse"] = check
        if not check["ok"]:
            reasons.append(f"fail-fast: FLOWD seed {k} z collapsed (the decision STOPs on any collapsed seed)")
        reverse_vs("REV_PRICE", seed0, f"FLOWD seed {k}'s reverse head recovers the span worse than REV_PRICE")
        if k == seeds[-1]:
            # every FLOWD seed now exists: the fold's own non-inferiority tests, computed exactly as the decision
            ni = hooks.noninferiority(fold_dir, builder, contract, seeds)
            for direction, t in ni.items():
                numbers[f"noninferiority_{direction}"] = {key: t[key] for key in ("point", "lower", "delta", "outcome")}
                if t["outcome"] in ("FAIL", "INVALID"):   # an underpowered (INCONCLUSIVE) test is left to the decision
                    reasons.append(f"fail-fast: non-inferiority {direction} vs {t['baseline']} is {t['outcome']} "
                                   f"(lower {t['lower']:.4f} vs -delta {-t['delta']:.4f}): the fold's own test, "
                                   "so the fold cannot pass")
    elif arm in ("FLOW", "SCALAR"):
        forward_vs(arm, k, f"FLOWD seed {k} explains less than {arm} seed {k}")
        reverse_vs(arm, k, f"FLOWD seed {k}'s reverse head is worse than {arm} seed {k}'s")
        if arm == "FLOW":
            flow = hooks.primary_loss(fold_dir, builder, "FLOW", k)
            min_n = ev.get("min_slice_n", 0)
            for name, sel in hooks.departure_slices(builder).items():
                if int(sel.sum()) < max(min_n, 1):
                    continue
                _check(reasons, numbers, f"slice_{name}_s{k}", cand[sel], flow[sel], days[sel], draws,
                       f"departure slice {name}, FLOWD seed {k} below FLOW seed {k}")
    elif v32 and arm == "DEPTH_SHUF":    # v3.2: reported; it fails only if FLOWD is confidently worse over all seeds
        return [], {}
    else:                                    # seed-0 controls, paired with every FLOWD seed
        forward_vs(arm, seed, f"FLOWD seed {k} explains less than {arm}")
        if arm in ("DEPTH_SHUF", "SHUF"):
            reverse_vs(arm, seed, f"FLOWD seed {k}'s reverse head is worse than {arm}'s")
    return reasons, numbers
