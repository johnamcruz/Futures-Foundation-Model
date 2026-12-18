"""Stage C v3 run order within a development fold and its fail-fast stops (torch-free). It only ends work early.

Order: LIN-history (deterministic) -> per seed k: FLOWD-history k, PRICE-history k, FLOW-history k; the seed-0 controls
DEPTH_SHUF-history and SHUF-history after seed 0 (Stage A trains its DEPTH_SHUF and SHUF encoders on seed 0 only, so
these arms exist only there). Every stop implies the fold cannot PASS under :mod:`.evaluate_c3`:

- after PRICE-history seed k: FLOWD-history seed k over PRICE-history seed k has point <= 0 (superiority needs every
  seed positive);
- after FLOWD-history seed k: its depth swap skill (own vs the donor's depth, same model) has point <= 0, or its z_f
  collapsed.
"""
from __future__ import annotations

from .checks import collapse_check
from .fail_fast import before_training, compute_account, enabled, secondary_seeds, stops_apply, v1_plan  # noqa: F401
from .stats import paired_skill
from .temporal3 import CANDIDATE, LIN_ARM, PRICE_ARM

PER_SEED = (CANDIDATE, PRICE_ARM, "FLOW-history")
CONTROLS = ("DEPTH_SHUF-history", "SHUF-history")


def plan(contract: dict, hooks) -> list[tuple[str, int]]:
    seeds = list(contract["training"]["seeds"])
    sec = secondary_seeds(contract)
    if sec != [seeds[0]]:
        raise RuntimeError(f"stage C v3: fail_fast.secondary_seeds must be [{seeds[0]}] (stage A's controls exist on "
                           f"seed {seeds[0]} only), got {sec}")
    order = [(LIN_ARM, seeds[0])]
    for k in seeds:
        order += [(arm, k) for arm in PER_SEED]
        if k == seeds[0]:
            order += [(arm, k) for arm in CONTROLS]
    return order


def _primary(fold_dir, builder, arm, seed):
    from .evaluate_c3 import arm_losses, primary
    return primary(arm_losses(fold_dir, builder, arm, [seed])[0])


def after_run(contract: dict, hooks, fold_dir, builder, arm: str, seed: int) -> tuple[list[str], dict]:
    if not enabled(contract) or arm not in (CANDIDATE, PRICE_ARM):
        return [], {}
    days = builder.tab.rows["test"]["day"]
    draws = contract["evaluation"]["bootstrap_draws"]
    reasons, numbers = [], {}
    cand = _primary(fold_dir, builder, CANDIDATE, seed)
    if arm == PRICE_ARM:
        t = paired_skill([cand], [_primary(fold_dir, builder, PRICE_ARM, seed)], days, draws=draws)
        numbers[f"FLOWD_s{seed}_vs_PRICE"] = {k: t[k] for k in ("point", "lower", "upper")}
        if not t["point"] > 0:                       # NaN fails closed
            reasons.append(f"fail-fast: {CANDIDATE} seed {seed} is not better than {PRICE_ARM} seed {seed} (point "
                           f"{t['point']:.4f}); superiority needs every seed positive, so the fold cannot pass")
        return reasons, numbers
    from .evaluate_c3 import arm_losses, primary
    swap = primary(arm_losses(fold_dir, builder, CANDIDATE, [seed], key="test_q_swap")[0])
    t = paired_skill([cand], [swap], days, draws=draws)
    numbers[f"FLOWD_s{seed}_depth_swap"] = {k: t[k] for k in ("point", "lower", "upper")}
    if not t["point"] > 0:
        reasons.append(f"fail-fast: {CANDIDATE} seed {seed} reads no value from the book's content (depth swap "
                       f"{t['point']:.4f}); every-seed-positive cannot hold, so the fold cannot pass")
    from .evaluate import load_preds
    col = contract["evaluation"]["collapse"]
    check = collapse_check(load_preds(fold_dir, CANDIDATE, [seed])[0]["test_zf"], rank_min=col["effective_rank_min"],
                           std_min=col["std_min"], std_frac=col["std_frac"])
    numbers[f"FLOWD_s{seed}_collapse"] = check
    if not check["ok"]:
        reasons.append(f"fail-fast: {CANDIDATE} seed {seed} z_f collapsed (the decision STOPs on any collapsed seed)")
    return reasons, numbers
