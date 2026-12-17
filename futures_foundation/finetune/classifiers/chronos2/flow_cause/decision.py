"""Predeclared pass rules (torch-free). Outcomes: PASS, FAIL, INCONCLUSIVE, STOP.

Stage A fold (v2.2): STOP if the positive control fails, a FLOW z_f collapses,
or any F run failed the native-representation check; otherwise PASS only if
both primary tests (FLOW over LIN, FLOW over SCALAR) pass (lower bound > 0 and
all seeds positive), both input-defined departure slices pass (FLOW over
SCALAR) and the S6 readout passes (FLOW z_f over SCALAR z_f). If not PASS,
INCONCLUSIVE when a failing primary test lacked power (< 80% at its SESOI),
else FAIL. INCONCLUSIVE stops the stage for an iteration decision and never
counts as a pass. Secondaries (Holm family) are reported and gate nothing.
"""
from __future__ import annotations

from .stats import holm


def _candidate_not_improved(run_reports: dict) -> list[str]:
    """The fail-closed native-representation check applies to the candidate artifact (FLOW runs).

    Controls (SHUF, PROXY) are expected not to learn; their readouts are reported, not gated.
    """
    return [name for name, rep in run_reports.items()
            if name.startswith("FLOW") and rep.get("representation_not_improved")]


def stage_a_fold(metrics: dict, run_reports: dict) -> dict:
    reasons = []
    if not metrics["positive_control"]["ok"]:
        return {"outcome": "STOP", "reasons": ["positive control failed: pipeline broken"]}
    if not all(c["ok"] for c in metrics["collapse"]):
        return {"outcome": "STOP", "reasons": ["FLOW z_f collapse check failed"]}
    bad_runs = _candidate_not_improved(run_reports)
    if bad_runs:
        return {"outcome": "STOP",
                "reasons": [f"native representation did not improve over init: {bad_runs}"]}
    primary = metrics["primary"]
    if any(t["outcome"] == "INVALID" for t in primary.values()):
        return {"outcome": "STOP", "reasons": ["non-finite primary losses"]}
    if not metrics.get("lin_converged", True):
        return {"outcome": "STOP", "reasons": ["LIN did not converge; FLOW over LIN would be inflated"]}
    for name, test in primary.items():
        if test["outcome"] != "PASS":
            reasons.append(f"primary FLOW vs {name}: {test['outcome']} (LB {test['lower']:.4f}, "
                           f"point {test['point']:.4f}, power {test['power_at_sesoi']:.2f})")
    for name, test in metrics["departure_slices"].items():
        if test["outcome"] != "PASS":
            reasons.append(f"departure slice {name}: {test['outcome']}")
    if metrics["readout_S6"]["outcome"] != "PASS":
        reasons.append("S6 readout FLOW z_f vs SCALAR z_f: FAIL")
    outcome = _combine(reasons, primary, metrics)
    holm_family = holm({k: v["p_one_sided"] for k, v in metrics["secondary"].items()})
    return {"outcome": outcome, "reasons": reasons, "holm": holm_family}


def stage_c_fold(metrics: dict, run_reports: dict) -> dict:
    if not metrics["positive_control"]["ok"]:
        return {"outcome": "STOP", "reasons": ["C positive control (m_15 vs recent volume/range) failed"]}
    if not all(c["ok"] for c in metrics["collapse"]):
        return {"outcome": "STOP", "reasons": ["FLOW-history z_hist collapse check failed"]}
    bad_runs = _candidate_not_improved(run_reports)
    if bad_runs:
        return {"outcome": "STOP", "reasons": [f"native representation did not improve: {bad_runs}"]}
    if any(t["outcome"] == "INVALID" for t in metrics["primary"].values()):
        return {"outcome": "STOP", "reasons": ["non-finite primary losses"]}
    if not metrics.get("lin_converged", True):
        return {"outcome": "STOP", "reasons": ["LIN-history did not converge"]}
    reasons = [f"primary d_15 FLOW-history vs {name}: {t['outcome']}"
               for name, t in metrics["primary"].items() if t["outcome"] != "PASS"]
    if metrics["readout"]["outcome"] != "PASS":
        reasons.append("readout of d_15 from frozen z_hist, FLOW over SCALAR: FAIL")
    outcome = _combine(reasons, metrics["primary"], metrics)
    return {"outcome": outcome, "reasons": reasons,
            "holm": holm({k: v["p_one_sided"] for k, v in metrics["secondary"].items()})}


def _combine(reasons: list, primary: dict, metrics: dict) -> str:
    """PASS only with no reason; any powered FAIL dominates; INCONCLUSIVE only when every
    non-passing primary test is INCONCLUSIVE and nothing else failed. The smoke power is
    recorded only (v2.2 N2)."""
    statuses = [t["outcome"] for t in primary.values()]
    other_failures = len(reasons) > sum(s != "PASS" for s in statuses)
    if not reasons:
        return "PASS"
    if "FAIL" in statuses or other_failures:
        return "FAIL"
    return "INCONCLUSIVE"


def stage_outcome(fold_outcomes: list[str]) -> str:
    """A stage passes its development folds only if every fold passed."""
    if any(o == "STOP" for o in fold_outcomes):
        return "STOP"
    if any(o == "FAIL" for o in fold_outcomes):
        return "FAIL"
    if any(o == "INCONCLUSIVE" for o in fold_outcomes):
        return "INCONCLUSIVE"
    return "PASS"
