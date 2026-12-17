"""Contract v3 stage A fold rule, both directions (torch-free). Outcomes: PASS, FAIL, INCONCLUSIVE, STOP.

Fails closed: a missing run report, metric or key is STOP, never PASS. STOP also on a failed positive
control, any FLOWD z collapse, any FLOWD run whose native readout did not improve (exact run names
``FLOWD_seed<k>``; a missing flag is not "improved"), LIN not converged (the flag must be exactly True),
or a non-finite primary. PASS needs every primary (forward FLOWD over LIN, SCALAR, FLOW, DEPTH_SHUF;
reverse FLOWD over REV_LIN and REV_PRICE) with one-sided 5% lower bound > 0 and every seed positive, both
departure slices (FLOWD over FLOW) and the S6 readout (FLOWD z over FLOW z). INCONCLUSIVE when every
failing primary lacks power (< power_min at its SESOI) and nothing else failed; otherwise FAIL.
"""
from __future__ import annotations

from .decision import _combine
from .evaluate3 import CANDIDATE, FORWARD_PRIMARY, HOLM_FAMILY, REVERSE_PRIMARY
from .stats import holm

SLICES = ("strong_effort_top_decile", "weak_effort_bottom_tercile")


def _stop(reason: str) -> dict:
    return {"outcome": "STOP", "reasons": [reason]}


def stage_a3_fold(metrics: dict, run_reports: dict) -> dict:
    try:
        return _decide(metrics, run_reports)
    except (KeyError, TypeError, IndexError) as error:
        return _stop(f"required metric or run report missing or malformed ({error!r}): fail closed")


def _decide(metrics: dict, run_reports: dict) -> dict:
    seeds = list(metrics["seeds"])
    if not seeds:
        return _stop("no seeds in the metrics: fail closed")
    if metrics["positive_control"]["ok"] is not True:
        return _stop("positive control failed: pipeline broken")
    collapse = metrics["collapse"]
    if len(collapse) != len(seeds) or not all(c["ok"] is True for c in collapse):
        return _stop(f"{CANDIDATE} z collapse check failed or missing a seed")
    for seed in seeds:
        name = f"{CANDIDATE}_seed{seed}"
        report = run_reports.get(name)
        if report is None:
            return _stop(f"run report {name} missing: fail closed")
        if report["representation_not_improved"] is not False:
            return _stop(f"native representation did not improve over init: {name}")
    if metrics["lin_converged"] is not True:
        return _stop("LIN did not converge (or its flag is missing); FLOWD over LIN would be inflated")
    primary = {}
    for direction, names in (("forward", FORWARD_PRIMARY), ("reverse", REVERSE_PRIMARY)):
        block = metrics[f"primary_{direction}"]
        for name in names:
            primary[f"{direction} {CANDIDATE} vs {name}"] = block[name]
    if any(t["outcome"] == "INVALID" for t in primary.values()):
        return _stop("non-finite primary losses")
    reasons = []
    for name, test in primary.items():
        if test["outcome"] != "PASS":
            reasons.append(f"primary {name}: {test['outcome']} (LB {test['lower']:.4f}, point {test['point']:.4f}, "
                           f"power {test['power_at_sesoi']:.2f})")
    for name in SLICES:
        test = metrics["departure_slices"][name]
        if test["outcome"] != "PASS":
            reasons.append(f"departure slice {name} ({CANDIDATE} vs FLOW): {test['outcome']}")
    if metrics["readout_S6"]["outcome"] != "PASS":
        reasons.append(f"S6 readout {CANDIDATE} z vs FLOW z: FAIL")
    outcome = _combine(reasons, primary, metrics)
    family = {name: metrics["secondary"][name]["p_one_sided"] for name in HOLM_FAMILY}
    return {"outcome": outcome, "reasons": reasons, "holm": holm(family)}
