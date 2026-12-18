"""Stage C v3 fold metrics and decision (torch-free).

Primary loss per test row: pinball(d_15) + pinball(m_15) (13 quantiles each). Skill of a candidate over a control =
``1 - sum L_cand / sum L_ctrl`` (seed k paired with seed k; a single-seed or deterministic control is repeated),
day-block bootstrap, one-sided 5% bounds (``stats.paired_skill``). The pass rule (contract ``decision.fold_pass``):

- superiority over PRICE-history: lower bound > 0 and every seed positive (flow + depth history carries the later move
  BEYOND price; non-inferiority would pass a model that only learned volatility from price);
- not one-sided: the long-pressure and the short-pressure rows each have a point skill over PRICE-history > 0 (lower
  bounds reported);
- non-inferiority to LIN-history (the linear flow physics): lower bound > -``ni_margin``;
- the depth swap: FLOWD-history fed its own depth vs the donor's depth, same trained model: lower bound > 0, every seed
  positive and the point >= ``swap_sesoi``;
- no informative month lost to LIN-history (a calendar month whose 90% interval is wholly below 0);
- LIN-history converged; z_f not collapsed on any seed; the native readout improved (N5) on every seed.
Reported only: FLOW-history, SHUF-history and DEPTH_SHUF-history, every horizon of d and m, the sides' bounds.
"""
from __future__ import annotations

import numpy as np

from .stats import paired_skill, pinball_rows
from .temporal3 import CANDIDATE, F_ARMS_C3, HORIZONS, LIN_ARM, PRICE_ARM, PRIMARY, TARGETS

REPORTED = ("FLOW-history", "SHUF-history", "DEPTH_SHUF-history")


def target_losses(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``[n, 8]`` per-row pinball of each target."""
    return np.stack([pinball_rows(q[:, k], y[:, k]) for k in range(y.shape[1])], 1)


def primary(losses: np.ndarray) -> np.ndarray:
    return losses[:, list(PRIMARY)].sum(1)


def _load(fold_dir, arm, seed) -> dict:
    from .evaluate import load_preds
    return load_preds(fold_dir, arm, [seed])[0]


def arm_losses(fold_dir, builder, arm: str, seeds, key: str = "test_q") -> list:
    y = builder.tab.rows["test"]["y"]
    return [target_losses(_load(fold_dir, arm, s)[key], y) for s in seeds]


def _skill(cand: list, ctrl: list, days, draws: int, col=None, mask=None) -> dict:
    pick = (lambda x: primary(x)) if col is None else (lambda x: x[:, col])
    c, k = [pick(x) for x in cand], [pick(x) for x in ctrl]
    if mask is not None:
        c, k, days = [x[mask] for x in c], [x[mask] for x in k], days[mask]
    return paired_skill(c, k, days, draws=draws)


def _months(days: np.ndarray) -> list:
    from .evaluate3 import oot_windows
    return oot_windows(days, period="month")


def fold_metrics_c3(fold_dir, builder, contract: dict) -> dict:
    ev, rule = contract["evaluation"], contract["decision"]["fold_pass_numbers"]
    draws = ev["bootstrap_draws"]
    seeds = list(contract["training"]["seeds"])
    sec = list(contract["training"]["fail_fast"]["secondary_seeds"])
    rows = builder.tab.rows["test"]
    days, side = rows["day"], rows["side"]
    cand = arm_losses(fold_dir, builder, CANDIDATE, seeds)
    price = arm_losses(fold_dir, builder, PRICE_ARM, seeds)
    lin = arm_losses(fold_dir, builder, LIN_ARM, [seeds[0]]) * len(seeds)
    out = {"contract_version": "c3", "seeds": seeds, "n_test_rows": int(len(days)), "rule": rule}
    out["over_price"] = _skill(cand, price, days, draws)
    out["over_lin"] = _skill(cand, lin, days, draws)
    out["sides"] = {name: {"n_rows": int(m.sum()), **_skill(cand, price, days, draws, mask=m)}
                    for name, m in (("long_pressure", side > 0), ("short_pressure", side < 0))}
    swap = arm_losses(fold_dir, builder, CANDIDATE, seeds, key="test_q_swap")
    out["depth_swap"] = _skill(cand, swap, days, draws)
    months = []
    for name, sel_days in _months(days):
        m = np.isin(days, list(sel_days))
        months.append({"window": name, "n_days": int(len(set(sel_days))), **_skill(cand, lin, days, draws, mask=m)})
    out["months_vs_lin"] = months
    out["horizons"] = {t: {"over_price": _skill(cand, price, days, draws, col=k)["point"],
                           "over_lin": _skill(cand, lin, days, draws, col=k)["point"]}
                       for k, t in enumerate(TARGETS)}
    out["reported"] = {}
    for arm in REPORTED:
        arm_seeds = seeds if arm == "FLOW-history" else sec
        try:
            ctrl = arm_losses(fold_dir, builder, arm, arm_seeds)
        except FileNotFoundError:
            out["reported"][arm] = None
            continue
        ctrl = ctrl if len(ctrl) == len(seeds) else ctrl * len(seeds)
        out["reported"][arm] = _skill(cand, ctrl, days, draws)
    col = ev["collapse"]
    from .checks import collapse_check
    out["collapse"] = {str(s): collapse_check(_load(fold_dir, CANDIDATE, s)["test_zf"], rank_min=col["effective_rank_min"],
                                              std_min=col["std_min"], std_frac=col["std_frac"]) for s in seeds}
    return out


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def stage_c3_fold(metrics: dict, reports: dict) -> dict:
    """PASS / FAIL / STOP from the fold metrics and the run reports. Fails closed: a missing or malformed metric or
    report, an empty seed list, sides other than exactly long and short pressure, no month, or a non-finite number is
    STOP."""
    reasons, stop = [], []
    try:
        rule, seeds = metrics["rule"], list(metrics["seeds"])
        if not seeds or [int(s) for s in seeds] != seeds:
            raise ValueError(f"seeds {seeds!r}")
        p, lin, sw, sides, months = (metrics["over_price"], metrics["over_lin"], metrics["depth_swap"],
                                     metrics["sides"], metrics["months_vs_lin"])
        if set(sides) != {"long_pressure", "short_pressure"} or not months:
            raise ValueError("sides must be exactly long and short pressure, and at least one month")
        numbers = [p["lower"], lin["lower"], sw["lower"], sw["point"]] + [v["point"] for v in sides.values()] \
            + [m["upper"] for m in months] + list(p["per_seed"]) + list(sw["per_seed"])
        if not all(_finite(x) for x in numbers) or len(p["per_seed"]) != len(seeds) or len(sw["per_seed"]) != len(seeds):
            raise ValueError("a non-finite number or a per-seed list of the wrong length")
        if reports[f"{LIN_ARM}_seed{seeds[0]}"].get("converged") is not True:
            stop.append("LIN-history did not converge")
        for s in seeds:
            if reports[f"{CANDIDATE}_seed{s}"].get("representation_not_improved") is not False:
                stop.append(f"{CANDIDATE} seed {s}: native readout did not improve over init (N5)")
            if metrics["collapse"][str(s)]["ok"] is not True:
                stop.append(f"{CANDIDATE} seed {s}: z_f collapsed")
        if not (p["lower"] > 0 and all(x > 0 for x in p["per_seed"])):
            reasons.append(f"not superior to PRICE-history (lower {p['lower']:.4f}, per seed {p['per_seed']})")
        for name in ("long_pressure", "short_pressure"):
            if not sides[name]["point"] > 0:
                reasons.append(f"one-sided: {name} skill over PRICE-history {sides[name]['point']:.4f} <= 0")
        if not lin["lower"] > -float(rule["ni_margin_lin"]):
            reasons.append(f"inferior to LIN-history (lower {lin['lower']:.4f} <= -{rule['ni_margin_lin']})")
        if not (sw["lower"] > 0 and all(x > 0 for x in sw["per_seed"]) and sw["point"] >= float(rule["swap_sesoi"])):
            reasons.append(f"depth swap fails (point {sw['point']:.4f}, lower {sw['lower']:.4f}, per seed {sw['per_seed']})")
        lost = [m["window"] for m in months if m["upper"] < 0]
        if lost:
            reasons.append(f"loses to LIN-history in month(s) {lost} (90% interval wholly below 0)")
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return {"outcome": "STOP", "reasons": [f"a metric or report is missing or malformed ({error!r}): fail closed"]}
    if stop:
        return {"outcome": "STOP", "reasons": stop}
    return {"outcome": "FAIL" if reasons else "PASS",
            "reasons": reasons or ["superior to PRICE-history on both sides, not inferior to LIN-history, the depth "
                                   "swap passes, no month lost to LIN-history"]}


def horizons_table(metrics: dict) -> list:
    return [{"target": t, **metrics["horizons"][t]} for t in TARGETS]


__all__ = ["F_ARMS_C3", "HORIZONS", "fold_metrics_c3", "stage_c3_fold", "target_losses", "primary"]
