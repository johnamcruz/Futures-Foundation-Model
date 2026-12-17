"""Evaluation-only reports, written after the fold decision (torch-free).

This module is the only place where realized-response cutpoints or
hand-described states appear: the owner's quadrant grid (input-defined effort
crossed with realized response), the vacuum cells, up/down-day and L2-gap
splits, and the effect -> cause tools. Nothing here feeds training,
checkpoint selection or a pass rule; training and selection code never import
it (``tests/test_chronos2_flow_cause_no_labels.py``). Reports describe
"explains", never "causes".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .report_learning import markdown_section, stage_a_layer2
from .stats import paired_skill, pinball_rows


def _layer2(build):
    """Layer-2 measurements; a failure is recorded in the report, never raised (report only)."""
    import traceback
    try:
        return build()
    except Exception:  # noqa: BLE001
        return {"error": traceback.format_exc()}


def layer2_lines(report: dict) -> list[str]:
    l2 = report.get("layer2") or {}
    if "error" in l2 or "candidate" not in l2:
        return ["## Did it learn the relationship? (layer 2; report only, gates nothing)", "",
                "- not available: " + (l2.get("error", "no layer-2 report").strip().splitlines() or [""])[-1], ""]
    try:
        return markdown_section(l2)
    except Exception as exc:  # noqa: BLE001 - a formatting error never loses the rest of REPORT.md
        return ["## Did it learn the relationship? (layer 2; report only, gates nothing)", "",
                f"- not available: formatting failed ({exc!r}); the numbers are in report.json", ""]


def _cell(sel, losses, days, draws):
    n = int(sel.sum())
    out = {"n": n}
    if n < 100:
        out["status"] = "insufficient (n < 100)"
    for name in ("SCALAR", "LIN"):
        if n >= 30:
            test = paired_skill([x[sel] for x in losses["FLOW"]], [x[sel] for x in losses[name]],
                                days[sel], draws=draws)
            out[f"FLOW_vs_{name}"] = {k: test[k] for k in ("point", "lower", "upper", "all_seeds_positive")}
    return out


def quadrant_grid(rows_test: dict, rows_train: dict, norm, preds: dict, losses: dict,
                  draws: int = 1000) -> dict:
    """Owner table: strong buying/selling (top/bottom decile of signed A) x response.

    Effort is input-defined (fit cutpoints). Response uses fit-fold realized r0
    quantiles: rises (r0 >= +median|r0|), flat (|r0| <= 33rd pct |r0|),
    falls (r0 <= -median|r0|); vacuum = weak effort (|A| bottom tercile) with
    |r0| in the top decile. Report only.
    """
    a, r0, days = rows_test["A"], rows_test["r0"], rows_test["day"]
    abs_train = np.abs(rows_train["r0"])
    med, flat, big = np.quantile(abs_train, [0.5, 1 / 3, 0.9])
    buy, sell = a > norm.cut_a[-1], a < norm.cut_a[0]
    weak = np.abs(a) <= norm.cut_abs_a_terciles[0]
    cells = {
        "strong_buying_price_rises (translation up)": buy & (r0 >= med),
        "strong_buying_price_flat (sell-side absorption)": buy & (np.abs(r0) <= flat),
        "strong_buying_price_falls (against)": buy & (r0 <= -med),
        "strong_selling_price_falls (translation down)": sell & (r0 <= -med),
        "strong_selling_price_flat (buy-side absorption)": sell & (np.abs(r0) <= flat),
        "strong_selling_price_rises (against)": sell & (r0 >= med),
        "weak_flow_big_move_up (vacuum)": weak & (r0 >= big),
        "weak_flow_big_move_down (vacuum)": weak & (r0 <= -big),
    }
    median_flow = np.mean([p["test_q"][:, 6] for p in preds["FLOW"]], 0)
    out = {"cutpoints": {"median_abs_r0": float(med), "flat_abs_r0": float(flat), "big_abs_r0": float(big)}}
    for name, sel in cells.items():
        cell = _cell(sel, losses, days, draws)
        cell["realized_mean_r0"] = float(r0[sel].mean()) if sel.any() else None
        cell["flow_mean_pred_median"] = float(median_flow[sel].mean()) if sel.any() else None
        out[name] = cell
    return out


def subset_effects(rows_test: dict, losses: dict, subsets: dict, draws: int = 1000) -> dict:
    out = {}
    for name, sel in subsets.items():
        if sel.sum() < 100:
            out[name] = {"n": int(sel.sum()), "status": "insufficient"}
            continue
        out[name] = {"n": int(sel.sum())}
        for ctrl in ("LIN", "SCALAR"):
            test = paired_skill([x[sel] for x in losses["FLOW"]], [x[sel] for x in losses[ctrl]],
                                rows_test["day"][sel], draws=draws)
            out[name][f"FLOW_vs_{ctrl}"] = {k: test[k] for k in ("point", "lower", "upper")}
    return out


def explained_slope(rows_test, rows_train, preds, lin_pred) -> dict:
    """Regression of (r0 - yhat_GEOM) on (yhat_X - yhat_GEOM) by move-size decile (X = FLOW, LIN)."""
    r0 = rows_test["r0"]
    geom = np.mean([p["test_q"][:, 6] for p in preds["GEOM"]], 0)
    flow = np.mean([p["test_q"][:, 6] for p in preds["FLOW"]], 0)
    edges = np.quantile(np.abs(rows_train["r0"]), np.arange(1, 10) / 10)
    decile = np.searchsorted(edges, np.abs(r0))
    out = []
    for d in range(10):
        sel = decile == d
        row = {"decile": d, "n": int(sel.sum())}
        for name, pred in (("FLOW", flow), ("LIN", lin_pred[:, 6])):
            x, y = pred[sel] - geom[sel], r0[sel] - geom[sel]
            row[f"slope_{name}"] = float((x * y).sum() / max((x * x).sum(), 1e-12)) if sel.sum() > 10 else None
        out.append(row)
    return {"by_move_size_decile": out}


def occlusion(preds: dict, rows_test: dict, norm) -> dict:
    out = {}
    abs_a = np.abs(rows_test["A"])
    slices = {"all": np.ones(len(abs_a), bool), "strong_effort": abs_a > norm.cut_abs_a[-1],
              "weak_effort": abs_a <= norm.cut_abs_a_terciles[0]}
    for key in ("test_q_occ_ladder", "test_q_occ_sizes"):
        if key not in preds["FLOW"][0]:
            continue
        delta = np.mean([np.abs(p[key][:, 6] - p["test_q"][:, 6]) for p in preds["FLOW"]], 0)
        out[key.replace("test_q_occ_", "")] = {k: float(delta[s].mean()) for k, s in slices.items()}
    return out


def stage_a_report(run_dir: Path, builder, contract: dict, metrics: dict, decision: dict,
                   l2_gap_days: set, split_day: str | None = None) -> dict:
    from .evaluate import load_preds
    seeds = contract["training"]["seeds"]
    rows_test, rows_train = builder.tab.rows["test"], builder.tab.rows["train"]
    from .evaluate import seeds_for
    preds = {arm: load_preds(run_dir, arm, seeds_for(contract, arm, ("FLOW", "SCALAR"))) for arm in ("FLOW", "SCALAR", "GEOM")}
    lin = load_preds(run_dir, "LIN", [0])[0]
    y = rows_test["r0"]
    losses = {arm: [pinball_rows(p["test_q"], y) for p in v] for arm, v in preds.items()}
    losses["LIN"] = [pinball_rows(lin["test_q"], y)] * len(seeds)
    corpus = builder.c
    s = rows_test["s"]
    rth_open = corpus.csv[s, 90, 0]
    rth_close = corpus.csv[s, 479, 3]
    subsets = {"up_days": rth_close > rth_open, "down_days": rth_close < rth_open,
               "l2_gap_sessions": np.isin(rows_test["day"], sorted(l2_gap_days)),
               "non_l2_gap_sessions": ~np.isin(rows_test["day"], sorted(l2_gap_days))}
    if split_day:
        subsets["before_" + split_day] = rows_test["day"] < split_day
        subsets["from_" + split_day] = rows_test["day"] >= split_day
    report = {
        "decision": decision,
        "quadrant_grid": quadrant_grid(rows_test, rows_train, builder.tab.norm, preds, losses),
        "subsets": subset_effects(rows_test, losses, subsets),
        "explained_slope": explained_slope(rows_test, rows_train, preds, lin["test_q"]),
        "occlusion": occlusion(preds, rows_test, builder.tab.norm),
    }
    report["layer2"] = _layer2(lambda: stage_a_layer2(run_dir, builder, contract, metrics))
    (Path(run_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def markdown_fold(stage: str, fold: str, metrics: dict, decision: dict, report: dict) -> str:
    p = metrics["primary"]
    lines = [f"# Stage {stage}, fold {fold}: {decision['outcome']}", ""]
    lines += layer2_lines(report)
    lines += ["## Decision", ""]
    lines += [f"- {r}" for r in decision.get("reasons", [])] or ["- every predeclared test passed"]
    lines += ["", "## Primary (relative pinball skill on r0, one-sided 5% lower bound)", "",
              "| Control | Point | Lower | SESOI | Meaningful | Power at SESOI | Seeds | Outcome |",
              "|---|---|---|---|---|---|---|---|"]
    for name, t in p.items():
        lines.append(f"| {name} | {t['point']:.4f} | {t['lower']:.4f} | {t['sesoi']} | {t['meaningful']} | "
                     f"{t['power_at_sesoi']:.2f} | {', '.join(f'{x:.4f}' for x in t['per_seed'])} | {t['outcome']} |")
    lines += ["", "## Departure slices (inputs only; FLOW vs SCALAR)", ""]
    for name, t in metrics["departure_slices"].items():
        lines.append(f"- {name}: n {t['n']}, outcome {t['outcome']}"
                     + (f", point {t['point']:.4f}, lower {t['lower']:.4f}" if "point" in t else ""))
    r = metrics["readout_S6"]
    lines += ["", f"S6 readout (FLOW z_f over SCALAR z_f): point {r['point']:.4f}, lower {r['lower']:.4f}: {r['outcome']}",
              "", "## Positive control (pipeline check)", ""]
    for k, t in enumerate(metrics["positive_control"]["terciles"]):
        lines.append(f"- volume tercile {k}: Spearman {t['spearman']:.3f} (n {t['n']})")
    lines += ["", "## Owner quadrant grid (report only; effort from inputs, response realized)", "",
              "| Cell | n | realized mean r0 | FLOW mean median | FLOW vs SCALAR | FLOW vs LIN |", "|---|---|---|---|---|---|"]
    for name, cell in report["quadrant_grid"].items():
        if name == "cutpoints":
            continue
        fs = cell.get("FLOW_vs_SCALAR", {})
        fl = cell.get("FLOW_vs_LIN", {})
        fmt = lambda t: f"{t['point']:.3f} [{t['lower']:.3f}]" if t else "-"
        rm = cell["realized_mean_r0"]
        pm = cell["flow_mean_pred_median"]
        lines.append(f"| {name} | {cell['n']} | {'-' if rm is None else f'{rm:.2f}'} | "
                     f"{'-' if pm is None else f'{pm:.2f}'} | {fmt(fs)} | {fmt(fl)} |")
    lines += ["", "## Secondary (Holm family; gates nothing)", ""]
    for name, h in decision.get("holm", {}).items():
        t = metrics["secondary"][name]
        lines.append(f"- {name}: point {t['point']:.4f}, lower {t['lower']:.4f}, p_holm {h['p_holm']:.3f}")
    lines += ["", f"dZ0 R2: {json.dumps(metrics['dz_r2'], default=float)}",
              f"S7 matched pairs: {json.dumps(metrics['S7_matched_pairs'], default=float)}",
              f"Cross-seed CKA: {metrics['cross_seed_cka']}", ""]
    return "\n".join(lines)
