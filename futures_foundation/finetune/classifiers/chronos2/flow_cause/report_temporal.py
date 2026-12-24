"""Stage C evaluation-only reports, written after the fold decision (torch-free).

Wording rule (C-4): responses are "along" or "against" the built-up pressure,
always shown with their magnitude m_h; never an up/down call. The slice grid
and the pressure-quintile table use realized outcomes and gate nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import SC
from .report import _layer2, layer2_lines
from .report_learning import stage_c_layer2
from .stats import paired_skill, pinball_rows
from .temporal import N_WIN, PRIMARY, WIN, window_ends


def _history_shape(builder, rows):
    c = builder.c
    s, t, sigma = rows["s"], rows["t"], rows["sigma"]
    ends = window_ends(t)
    minutes = (t - WIN * N_WIN)[:, None] + np.arange(WIN * N_WIN)[None, :]
    net = (c.csv[s, t - 1, 3] - c.csv[s, t - WIN * N_WIN, 0]) / sigma
    hist_range = (c.csv[s[:, None], minutes, 1].max(1) - c.csv[s[:, None], minutes, 2].min(1)) / sigma
    slot = builder.n_slot[minutes].sum(1)
    pressure = np.abs(rows["pressure"]) / slot
    per_window = np.stack([(c.scal[s[:, None], ends[:, k:k + 1] - WIN + np.arange(WIN), SC["bv"]]
                            - c.scal[s[:, None], ends[:, k:k + 1] - WIN + np.arange(WIN), SC["sv"]]).sum(1)
                           for k in range(N_WIN)], 1) * rows["side"][:, None]
    x = np.arange(N_WIN) - (N_WIN - 1) / 2
    slope = (per_window * x).sum(1) / (x * x).sum()
    return {"net": net, "range": hist_range, "pressure": pressure, "slope": slope}


def slice_grid(builder, preds, lin, draws=1000) -> dict:
    train, test = builder.tab.rows["train"], builder.tab.rows["test"]
    ftr, fte = _history_shape(builder, train), _history_shape(builder, test)
    flat_cut = np.quantile(np.abs(ftr["net"]), 0.3)
    range_cut = np.quantile(ftr["range"], 0.5)
    p_top, p_low = np.quantile(ftr["pressure"], 0.8), np.quantile(ftr["pressure"], 1 / 3)
    slope_cut = np.quantile(ftr["slope"], 2 / 3)
    big = np.quantile(train["y"][:, 4], 0.9)
    flat = (np.abs(fte["net"]) <= flat_cut) & (fte["range"] < range_cut)
    build = flat & (fte["pressure"] >= p_top) & (fte["slope"] >= slope_cut)
    none = fte["pressure"] <= p_low
    brk = test["y"][:, 4] >= big
    d15 = test["y"][:, PRIMARY]
    y = test["y"]
    days = test["day"]
    loss_flow = [pinball_rows(p["test_q"][:, PRIMARY], y[:, PRIMARY]) for p in preds["FLOW-history"]]
    loss_lin = [pinball_rows(lin["test_q"][:, PRIMARY], y[:, PRIMARY])] * len(loss_flow)
    from .evaluate import replicate
    loss_price = replicate([pinball_rows(p["test_q"][:, PRIMARY], y[:, PRIMARY]) for p in preds["PRICE-history"]],
                           len(loss_flow))
    cells = {
        "build-up, break along the pressure": build & brk & (d15 > 0),
        "build-up, break against the pressure (absorption won)": build & brk & (d15 < 0),
        "build-up, no break": build & ~brk,
        "no build-up, break along (vacuum)": none & brk & (d15 > 0),
        "no build-up, break against (vacuum)": none & brk & (d15 < 0),
        "no build-up, no break (quiet)": none & ~brk,
    }
    out = {}
    for name, sel in cells.items():
        cell = {"n": int(sel.sum()), "mean_d15_along_pressure": float(d15[sel].mean()) if sel.any() else None,
                "mean_m15": float(y[sel, 4].mean()) if sel.any() else None}
        if sel.sum() < 100:
            cell["status"] = "insufficient (n < 100)"
        if sel.sum() >= 30:
            for ctrl, lc in (("LIN", loss_lin), ("PRICE", loss_price)):
                t = paired_skill([x[sel] for x in loss_flow], [x[sel] for x in lc], days[sel], draws=draws)
                cell[f"FLOW_vs_{ctrl}"] = {k: t[k] for k in ("point", "lower", "upper")}
        out[name] = cell
    return out


def pressure_quintiles(builder, preds) -> dict:
    """C-1 moved here: realized and predicted response along the pressure by pressure quintile (flat history)."""
    train, test = builder.tab.rows["train"], builder.tab.rows["test"]
    ftr, fte = _history_shape(builder, train), _history_shape(builder, test)
    flat = (np.abs(fte["net"]) <= np.quantile(np.abs(ftr["net"]), 0.3)) & (fte["range"] < np.quantile(ftr["range"], 0.5))
    cuts = np.quantile(ftr["pressure"], np.arange(1, 5) / 5)
    q = np.searchsorted(cuts, fte["pressure"])
    med = np.mean([p["test_q"][:, PRIMARY, 6] for p in preds["FLOW-history"]], 0)
    rows = []
    for k in range(5):
        sel = flat & (q == k)
        rows.append({"quintile": k, "n": int(sel.sum()),
                     "realized_mean_d15_along": float(test["y"][sel, PRIMARY].mean()) if sel.any() else None,
                     "realized_mean_m15": float(test["y"][sel, 4].mean()) if sel.any() else None,
                     "flow_pred_median_d15": float(med[sel].mean()) if sel.any() else None})
    return {"flat_history_by_pressure_quintile": rows}


def stage_c_report(fold_dir: Path, builder, contract, metrics, decision) -> dict:
    from .evaluate import load_preds
    seeds = contract["training"]["seeds"]
    from .evaluate import seeds_for
    preds = {arm: load_preds(fold_dir, arm, seeds_for(contract, arm, ("FLOW-history",)))
             for arm in ("FLOW-history", "PRICE-history")}
    lin = load_preds(fold_dir, "LIN-history", [0])[0]
    report = {"decision": decision, "slice_grid": slice_grid(builder, preds, lin),
              "pressure_quintiles": pressure_quintiles(builder, preds)}
    report["layer2"] = _layer2(lambda: stage_c_layer2(fold_dir, builder, contract, metrics))
    (Path(fold_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def markdown_c(fold_id, metrics, decision, report) -> str:
    lines = [f"# Stage C, fold {fold_id}: {decision['outcome']}", ""]
    lines += layer2_lines(report) + ["## Decision", ""]
    lines += [f"- {r}" for r in decision.get("reasons", [])] or ["- every predeclared test passed"]
    lines += ["", "## Primary: response along/against the built-up pressure at 15 min (d_15), pinball skill", "",
              "| Control | Point | Lower | SESOI | Meaningful | Power | Outcome |", "|---|---|---|---|---|---|---|"]
    for name, t in metrics["primary"].items():
        lines.append(f"| {name} | {t['point']:.4f} | {t['lower']:.4f} | {t['sesoi']} | {t['meaningful']} | "
                     f"{t['power_at_sesoi']:.2f} | {t['outcome']} |")
    loc = metrics["location_only_C3"]
    lines += ["", f"Location-only (C-3, reported): FLOW vs SCALAR squared-error skill of the median d_15: "
                  f"{loc['FLOW_vs_SCALAR']['point']:.4f} [{loc['FLOW_vs_SCALAR']['lower']:.4f}]; "
                  f"explained variance {json.dumps(loc['explained_variance_d15'])}",
              f"Magnitude m_15 mean pinball by arm: {json.dumps(metrics['mean_pinball_m15'])}",
              f"Readout of d_15 from frozen z_hist (FLOW over SCALAR): {metrics['readout']['point']:.4f} "
              f"[{metrics['readout']['lower']:.4f}] {metrics['readout']['outcome']}",
              "", "## Positive control (C-1: predicted m_15 vs recent volume and range)", ""]
    for name in ("recent_volume", "recent_range"):
        lines.append(f"- {name}: Spearman {metrics['positive_control'][name]['spearman']:.3f}")
    lines += ["", "## Build-up slice grid (report only; response along/against the built-up pressure)", "",
              "| Cell | n | mean d_15 along | mean m_15 | FLOW vs LIN | FLOW vs PRICE |", "|---|---|---|---|---|---|"]
    fmt = lambda t: f"{t['point']:.3f} [{t['lower']:.3f}]" if t else "-"
    for name, cell in report["slice_grid"].items():
        d = cell["mean_d15_along_pressure"]
        m = cell["mean_m15"]
        lines.append(f"| {name} | {cell['n']} | {'-' if d is None else f'{d:.2f}'} | {'-' if m is None else f'{m:.2f}'} | "
                     f"{fmt(cell.get('FLOW_vs_LIN'))} | {fmt(cell.get('FLOW_vs_PRICE'))} |")
    lines += ["", "## Pressure quintiles in flat-history windows (result, not a gate)", ""]
    for row in report["pressure_quintiles"]["flat_history_by_pressure_quintile"]:
        lines.append(f"- quintile {row['quintile']}: n {row['n']}, realized d_15 along {row['realized_mean_d15_along']}, "
                     f"m_15 {row['realized_mean_m15']}, FLOW predicted median d_15 {row['flow_pred_median_d15']}")
    lines += ["", "## Secondary (Holm; gates nothing)", ""]
    for name, h in decision.get("holm", {}).items():
        t = metrics["secondary"][name]
        lines.append(f"- {name}: point {t['point']:.4f}, lower {t['lower']:.4f}, p_holm {h['p_holm']:.3f}")
    return "\n".join(lines) + "\n"
