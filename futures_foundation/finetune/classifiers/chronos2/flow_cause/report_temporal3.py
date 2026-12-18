"""Stage C v3 reports (evaluation-only, written after the fold decision; they gate nothing).

Layer 2, from the test rows and minutes ``< t`` only (the realised targets are read only to score):
- buildup -> displacement: the realised d_h and m_h (and FLOWD-history seed 0's predicted median m_h) by quintile of
  the aggression trend, per horizon;
- exhaustion: the realised m_h by pressure state (buildup, exhaustion, neutral; train-row terciles), per horizon;
- the trading read-out: calibration of FLOWD-history seed 0's forward |move| quantiles by pressure state and horizon
  (share of realised m_h below the predicted median, coverage of the 10-90% band, mean predicted vs realised median).
Long and short pressure are reported separately throughout (the side of the 60-minute summed delta).
"""
from __future__ import annotations

import numpy as np

from .stats import QUANTILES
from .temporal3 import CANDIDATE, HORIZONS, TARGETS, pressure_state

Q50, Q10, Q90 = QUANTILES.index(0.5), QUANTILES.index(0.1), QUANTILES.index(0.9)
STATES = ("buildup", "exhaustion", "neutral")


def _m(h):
    return TARGETS.index(f"m{h}")


def _d(h):
    return TARGETS.index(f"d{h}")


def calibration(q: np.ndarray, y: np.ndarray, sel: np.ndarray) -> dict:
    """Per horizon on rows ``sel``: n, share of realised m_h below the predicted median, 10-90% coverage, mean
    predicted median and the realised median."""
    out = {}
    for h in HORIZONS:
        k = _m(h)
        if not sel.any():
            out[str(h)] = {"n": 0}
            continue
        qq, yy = q[sel, k], y[sel, k]
        out[str(h)] = {"n": int(sel.sum()), "below_median": float(np.mean(yy < qq[:, Q50])),
                       "coverage_10_90": float(np.mean((yy >= qq[:, Q10]) & (yy <= qq[:, Q90]))),
                       "predicted_median": float(np.mean(qq[:, Q50])), "realised_median": float(np.median(yy))}
    return out


def buildup_curves(feat: dict, y: np.ndarray, q: np.ndarray | None, side: np.ndarray, bins: int = 5) -> dict:
    """Realised d_h, m_h (and the predicted median m_h) by quintile of the aggression trend, per side."""
    x = feat["aggression_trend"]
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    out = {}
    for name, sm in (("all", np.ones_like(side, bool)), ("long_pressure", side > 0), ("short_pressure", side < 0)):
        rows = []
        for b in range(bins):
            sel = sm & (which == b)
            row = {"bin": b, "n": int(sel.sum())}
            if sel.any():
                for h in HORIZONS:
                    row[f"d{h}"] = float(y[sel, _d(h)].mean())
                    row[f"m{h}"] = float(y[sel, _m(h)].mean())
                    if q is not None:
                        row[f"pred_m{h}_median"] = float(q[sel, _m(h), Q50].mean())
            rows.append(row)
        out[name] = rows
    return {"edges": edges.tolist(), "by_side": out}


def build_report_c3(fold_dir, builder, contract, metrics, decision) -> dict:
    from .evaluate import load_preds
    from .train import _atomic_json
    rows = builder.tab.rows["test"]
    y, side = rows["y"], rows["side"]
    feat = builder.pressure("test")
    states = pressure_state(feat, builder.tab.pressure_thresholds)
    try:
        q = load_preds(fold_dir, CANDIDATE, [contract["training"]["seeds"][0]])[0]["test_q"]
    except FileNotFoundError:
        q = None
    exhaustion = {}
    calib = {}
    for name, sm in (("all", np.ones_like(side, bool)), ("long_pressure", side > 0), ("short_pressure", side < 0)):
        exhaustion[name] = {st: {str(h): (float(y[sm & (states == st), _m(h)].mean()) if (sm & (states == st)).any()
                                         else None) for h in HORIZONS} | {"n": int((sm & (states == st)).sum())}
                            for st in STATES}
        if q is not None:
            calib[name] = {st: calibration(q, y, sm & (states == st)) for st in STATES}
    report = {"decision": decision,
              "layer2": {"version": "c3", "buildup_displacement": buildup_curves(feat, y, q, side),
                         "exhaustion_realised_m": exhaustion, "calibration_by_state": calib,
                         "pressure_thresholds": builder.tab.pressure_thresholds,
                         "state_shares": {st: float(np.mean(states == st)) for st in STATES}}}
    _atomic_json(fold_dir / "report.json", report)
    return report


def markdown_c3(fold_id, metrics, decision, report) -> str:
    p, lin, sw = metrics["over_price"], metrics["over_lin"], metrics["depth_swap"]
    lines = [f"# Stage C v3, fold {fold_id}: {decision['outcome']}", "", "## Decision", ""]
    lines += [f"- {r}" for r in decision["reasons"]]
    lines += ["", "## Primary (pinball of d_15 + m_15; skill = 1 - L(FLOWD-history) / L(control))", "",
              f"- over PRICE-history: {p['point']:.4f} [{p['lower']:.4f}, {p['upper']:.4f}], per seed {p['per_seed']}",
              f"- over LIN-history: {lin['point']:.4f} [{lin['lower']:.4f}, {lin['upper']:.4f}]",
              f"- depth swap (own vs donor depth, same model): {sw['point']:.4f} [{sw['lower']:.4f}, {sw['upper']:.4f}]"]
    for name, s in metrics["sides"].items():
        lines.append(f"- {name} over PRICE-history: {s['point']:.4f} [{s['lower']:.4f}, {s['upper']:.4f}] (n {s['n_rows']})")
    lines += ["", "## Every horizon (point skill)", "", "| target | over PRICE | over LIN |", "|---|---|---|"]
    lines += [f"| {t} | {v['over_price']:.4f} | {v['over_lin']:.4f} |" for t, v in metrics["horizons"].items()]
    l2 = (report or {}).get("layer2") or {}
    if l2:
        lines += ["", "## Layer 2 (report only)", "", f"- pressure state shares: {l2['state_shares']}"]
        ex = l2["exhaustion_realised_m"]["all"]
        lines += [f"- realised m_15 by state: " + ", ".join(f"{st} {ex[st]['15']}" for st in STATES)]
        cal = (l2.get("calibration_by_state") or {}).get("all") or {}
        for st in STATES:
            c = (cal.get(st) or {}).get("15") or {}
            if c.get("n"):
                lines.append(f"- calibration m_15, {st}: below median {c['below_median']:.3f}, 10-90 coverage "
                             f"{c['coverage_10_90']:.3f}, predicted median {c['predicted_median']:.3f} vs realised "
                             f"{c['realised_median']:.3f} (n {c['n']})")
    return "\n".join(lines) + "\n"
