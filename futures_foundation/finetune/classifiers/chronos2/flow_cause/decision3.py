"""Contract v3 stage A fold rule: "did the model learn the relationship well enough to use it?" (torch-free).

Outcomes: PASS, FAIL, INCONCLUSIVE, STOP. Fails closed: a missing run report, metric or key is STOP.

STOP (pipeline): positive control failed; any FLOWD z collapse; any ``FLOWD_seed<k>`` report missing or its
``representation_not_improved`` not exactly False; LIN or the non-inferiority baseline (LIN_OFI_DEPTH_P) not
converged (flags must be exactly True); a non-finite primary.

PASS needs every one of:
- non-inferiority, forward (FLOWD over LIN_OFI_DEPTH_P) and reverse (FLOWD over REV_LIN): lower bound > -delta;
- superiority (lower bound > 0, every FLOWD seed positive): forward over LIN, FLOW, DEPTH_SHUF, SCALAR, PRICE,
  SHUF; reverse over REV_PRICE, FLOW, DEPTH_SHUF, SHUF, SCALAR;
- departure slices (FLOWD over FLOW) and the S6 readout (FLOWD z over FLOW z);
- learned it: OFI and AD from z_f and from z_rev beat Zw(t) (R^2 difference lower bound > 0), the reverse head's
  OFI beats REV_PRICE's, and the impact slopes by AD quintile match (Spearman >= 0.8, median |log ratio| <= log 2).
INCONCLUSIVE when every failing item is an underpowered primary (superiority or non-inferiority) and nothing
else failed; otherwise FAIL.
"""
from __future__ import annotations

from .decision import _combine
from .evaluate3 import CANDIDATE, HOLM_FAMILY, LEARNED, LEARNED_ALLOWED, LEARNED_V31, primaries_for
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
        return _stop("LIN did not converge (or its flag is missing)")
    if metrics["noninferiority_baseline_converged"] is not True:
        return _stop("the non-inferiority baseline LIN_OFI_DEPTH_P did not converge (or its flag is missing)")
    version = metrics.get("contract_version", "v3")
    forward_primary, reverse_primary = primaries_for(version)
    primary = {f"non-inferiority {d}": metrics["noninferiority"][d] for d in ("forward", "reverse")}
    for direction, names in (("forward", forward_primary), ("reverse", reverse_primary)):
        for name in names:
            primary[f"superiority {direction} {CANDIDATE} over {name}"] = metrics[f"primary_{direction}"][name]
    if any(t["outcome"] == "INVALID" for t in primary.values()):
        return _stop("non-finite primary losses")
    reasons = []
    for name, t in primary.items():
        if t["outcome"] != "PASS":
            margin = f", delta {t['delta']:.4f}" if "delta" in t else f", power {t['power_at_sesoi']:.2f}"
            reasons.append(f"{name}: {t['outcome']} (LB {t['lower']:.4f}, point {t['point']:.4f}{margin})")
    if version == "v3.2":     # the depth claim: the within-model swap test gates; the trained DEPTH_SHUF is reported
        swap = metrics["depth_swap"]
        for direction in ("forward", "reverse"):
            t = swap[direction]
            floor = swap["sesoi_forward"] if direction == "forward" else 0.0
            if not (t["outcome"] == "PASS" and t["lower"] > 0 and t["all_seeds_positive"] is True
                    and t["point"] >= floor):
                reasons.append(f"depth swap {direction} (real vs donor depth, same model): LB {t['lower']:.4f}, "
                               f"per seed {t['per_seed']}: FAIL")
        ds = metrics["depth_shuf_trained"]
        for direction in ("forward", "reverse"):
            if ds[direction]["confidently_worse"] is not False:
                reasons.append(f"{CANDIDATE} confidently worse than the trained DEPTH_SHUF ({direction}, upper "
                               f"{ds[direction].get('upper', float('nan')):.4f}): FAIL")
    for name in SLICES:
        if metrics["departure_slices"][name]["outcome"] != "PASS":
            reasons.append(f"departure slice {name} ({CANDIDATE} vs FLOW): {metrics['departure_slices'][name]['outcome']}")
    if metrics["readout_S6"]["outcome"] != "PASS":
        reasons.append(f"S6 readout {CANDIDATE} z vs FLOW z: FAIL")
    gating = tuple(metrics["learned_it"].get("gating", LEARNED))    # v3 metrics: all three
    if gating not in LEARNED_ALLOWED:
        return _stop(f"learned-it gating items {list(gating)} are not a contract's set: fail closed")
    # the gating set must be its own contract's (review)
    if {"v3": LEARNED, "v3.1": LEARNED_V31, "v3.2": LEARNED_V31}.get(version) != gating:
        return _stop(f"learned-it gating items {list(gating)} do not match contract {version!r}: fail closed")
    for name in gating:
        t = metrics["learned_it"][name]
        if t["outcome"] != "PASS":
            reasons.append(f"learned it, {name}: R^2 {t['r2_candidate']:.4f} vs control {t['r2_control']:.4f} "
                           f"(difference LB {t['lower']:.4f}): FAIL")
    impact = metrics["impact"]
    if impact["outcome"] != "PASS":
        reasons.append(f"impact slopes by AD quintile: Spearman {impact['spearman']:.2f}, median |log ratio| "
                       f"{impact['median_abs_log_ratio']:.2f}: FAIL")
    outcome = _combine(reasons, primary, metrics)
    family = {name: metrics["secondary"][name]["p_one_sided"] for name in HOLM_FAMILY}
    return {"outcome": outcome, "reasons": reasons, "holm": holm(family),
            "bonus_superior_to_noninferiority_baselines": {d: metrics["noninferiority"][d]["superior_bonus"]
                                                           for d in ("forward", "reverse")}}
