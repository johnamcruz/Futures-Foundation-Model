"""Contract v3 layer 2 (report only; written after the fold decision; gates nothing; torch-free).

Headline: did the model learn the relationship well enough to use it? (the decision's non-inferiority,
superiority and learned-it numbers restated, the impact slopes by AD quintile with the 1/depth plot, and the
paper-OFI reference ceiling). Then span 1, FLOWD beside FLOW (and SCALAR, LIN, DEPTH_SHUF, the GEOM floor),
day-block bootstrap with seeds resampled (``report_learning``):

1. Use it: as above.
2. Absorption vs translation: strong-effort slice (|A| above the fit top decile), how well each arm's
   predicted E|r0| ranks the realized |r0| (Spearman, concordance).
3. Vacuum: the weak-effort slice (|A| at or below the fit bottom tercile), the same.
4. Effect -> cause: on rows whose |r0_1| is above the fit top decile, how well the reverse head's recovered
   aggression |bv - sv|, volume bv + sv and depth change rank the actual ones (FLOWD, FLOW, REV_LIN,
   REV_PRICE), and the AUC of recovered aggression separating vacuum moves (actual volume / N_slot in the
   fit bottom tercile) from translation moves (top tercile).
5. Leak diagnostic: ridge R^2 of r0_1 from the hidden minute's kept depth inputs alone vs from the hidden
   minute's delta alone (fit on training rows, scored on test rows).
Claims say "explains", never "causes".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset3 import span_flow_scalars
from .evaluate import load_preds
from .evaluate3 import FORWARD_PRIMARY, LEARNED, REVERSE_PRIMARY, lin_unit, seeds_for3
from .report_learning import (
    DRAWS, expected_abs, input_slices, learning_curves, learning_curves_line, load_histories, slice_discrimination,
)
from .stats import r2, ridge_fit_cv, ridge_predict

ARMS = ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF", "GEOM")
KEEP = ("point", "lower", "upper", "per_seed", "all_seeds_positive", "outcome")


def _keep(t: dict | None) -> dict | None:
    return None if t is None else {k: t[k] for k in KEEP if k in t}


def _recovered(builder, pred: np.ndarray) -> dict:
    u = builder.rev_unscale(pred.astype(np.float64), 1)
    bv, sv = np.expm1(u[:, 0]), np.expm1(u[:, 1])
    return {"aggression": np.abs(bv - sv), "volume": bv + sv, "depth_bid": u[:, 7], "depth_ask": u[:, 8]}


def effect_to_cause(builder, preds: dict, lin: dict, draws: int) -> dict:
    rows, tr = builder.tab.rows["test"], builder.tab.rows["train"]
    y, days = rows["r0_sp"][:, 0], rows["day"]
    big = np.abs(y) > np.quantile(np.abs(tr["r0_sp"][:, 0]), 0.9)
    h = span_flow_scalars(builder.c, rows["s"], rows["t"], np.ones(len(y), np.int64))
    raw = builder.rev_raw(rows["s"], rows["t"], np.ones(len(y), np.int64))
    actual = {"aggression": np.abs(h["A"]), "volume": h["V"], "depth_bid": raw[:, 7], "depth_ask": raw[:, 8]}
    sources = {arm: [_recovered(builder, p["test_rev"]) for p in preds[arm]] for arm in ("FLOWD", "FLOW")}
    sources["REV_LIN"] = [_recovered(builder, lin["rev_lin_test"])]
    sources["REV_PRICE"] = [_recovered(builder, lin["rev_price_test"])]
    out = {"rows": "test rows with |r0_1| above the fit top-decile cut", "n_big": int(big.sum())}
    for key in ("aggression", "volume", "depth_bid", "depth_ask"):
        scores = {arm: [r[key] for r in v] for arm, v in sources.items()}
        out[key] = slice_discrimination(scores, actual[key], days, big, candidate="FLOWD", draws=draws)
    slot = np.asarray(builder.tab.norm.n_slot)
    per_slot = lambda r: r["V_sp"][:, 0] / slot[r["t"] - 1]
    cuts = np.quantile(per_slot(tr), [1 / 3, 2 / 3])
    test_ps = per_slot(rows)
    vacuum, translation = big & (test_ps <= cuts[0]), big & (test_ps > cuts[1])
    label = translation.astype(float)
    sel = vacuum | translation
    scores = {arm: [r["aggression"] for r in v] for arm, v in sources.items()}
    auc = slice_discrimination(scores, label, days, sel, candidate="FLOWD", draws=draws)
    out["vacuum_vs_translation_auc"] = auc | {"n_vacuum": int(vacuum.sum()), "n_translation": int(translation.sum()),
                                              "note": "AUC = concordance with the binary label (translation = 1)"}
    return out


def leak_diagnostic(builder, max_rows: int = 100_000) -> dict:
    tr, te = builder.tab.rows["train"], builder.tab.rows["test"]
    idx = np.arange(len(tr["s"]))
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(17).choice(len(idx), max_rows, replace=False))

    def delta(r, i):
        a = r["A_sp"][i, 0]
        return np.stack([a, np.sign(a) * np.sqrt(np.abs(a))], 1)

    out = {}
    for name, feat in (("adjacent_depth_alone", lambda r, i: builder.adjacent_depth_features(r["s"][i], r["t"][i])),
                       ("hidden_delta_alone", delta)):
        model = ridge_fit_cv(feat(tr, idx), tr["r0_sp"][idx, 0])
        ti = np.arange(len(te["s"]))
        out[name] = r2(te["r0_sp"][:, 0], ridge_predict(model, feat(te, ti)))
    d, a = out["adjacent_depth_alone"], out["hidden_delta_alone"]
    out["hidden_depth_inputs"] = "none (pre-registered gate: every hidden-minute depth block is zeroed)"
    out["reading"] = ("the depth FLOWD sees nearest the span (minute t-2) explains little of r0_1 next to the hidden "
                      "delta: no sign of hidden-move content in the depth inputs" if d <= 0.5 * max(a, 0) else
                      "the depth nearest the span explains a large share of r0_1 relative to the hidden delta: check "
                      "the context depth inputs for a timing leak before reading any depth gain")
    return out


def stage_a3_report(fold_dir: Path, builder, contract: dict, metrics: dict, decision: dict) -> dict:
    seeds = contract["training"]["seeds"]
    draws = contract["evaluation"].get("layer2_bootstrap_draws", DRAWS)
    rows = builder.tab.rows["test"]
    y, days = rows["r0_sp"][:, 0], rows["day"]
    preds = {arm: load_preds(fold_dir, arm, seeds_for3(contract, arm)) for arm in ARMS}
    lin = lin_unit(fold_dir)
    l2 = {"version": 3, "stage": "A", "candidate": "FLOWD", "beside": "FLOW", "floor": "GEOM", "span": 1}
    ni = metrics["noninferiority"]
    l2["use_it"] = {
        "noninferiority": {d: _keep(ni[d]) | {k: ni[d][k] for k in ("delta", "baseline", "formula",
                                                                      "baseline_skill_over_reference", "superior_bonus")}
                           for d in ("forward", "reverse")},
        "superiority_forward": {name: _keep(metrics["primary_forward"][name]) for name in FORWARD_PRIMARY},
        "superiority_reverse": {name: _keep(metrics["primary_reverse"][name]) for name in REVERSE_PRIMARY},
        "learned_it": {name: {k: metrics["learned_it"][name][k] for k in
                              ("r2_candidate", "r2_control", "point", "lower", "upper", "outcome")}
                       for name in metrics["learned_it"].get("gating", LEARNED)},      # the gating items only
        "learned_it_reported": {name: {k: t[k] for k in ("r2_candidate", "r2_control", "point", "lower", "upper")}
                                for name, t in metrics["learned_it"].get("reported", {}).items()},
        "impact": metrics["impact"], "impact_control_PRICE": metrics["impact_control_PRICE"],
        "reference_ceiling": metrics["reference_ceiling"],
        "lind": _keep(metrics["secondary"]["FLOWD_vs_LIND"]),
    }
    l2["impact_plot"] = plot_impact(metrics["impact"], metrics["impact_control_PRICE"],
                                    Path(fold_dir) / "layer2_impact_by_depth.png")
    scores = {arm: [expected_abs(p["test_q"]) for p in v] for arm, v in preds.items()}
    scores["LIN"] = [expected_abs(lin["test_q"])]
    strong, weak = input_slices(rows["A"], builder.tab.norm)
    l2["absorption_vs_translation"] = slice_discrimination(scores, np.abs(y), days, strong, candidate="FLOWD",
                                                           draws=draws) | {"slice": "|A_1| > fit top-decile cut"}
    l2["vacuum"] = slice_discrimination(scores, np.abs(y), days, weak, candidate="FLOWD",
                                        draws=draws) | {"slice": "|A_1| <= fit bottom-tercile cut"}
    l2["effect_to_cause"] = effect_to_cause(builder, preds, lin, draws)
    l2["leak_diagnostic"] = leak_diagnostic(builder)
    hist = load_histories(fold_dir, ARMS, seeds)
    l2["learning_curves"] = learning_curves(hist, candidate="FLOWD", controls=("FLOW", "SCALAR", "DEPTH_SHUF", "SHUF"),
                                            reference="GEOM")
    report = {"decision": decision, "layer2": l2}
    (Path(fold_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def plot_impact(impact: dict, control: dict, path: Path) -> str | None:
    """The 1/depth curve: impact slope (ticks per unit OFI) vs bin mean AD, realized, FLOWD and PRICE."""
    try:
        from .report_plot import COLORS, write_line_png
        x = [b["mean_ad"] for b in impact["bins"]]
        series = [{"label": name, "x": x, "y": [b[key] for b in src["bins"]], "color": COLORS[k], "width": 3 if k == 0 else 2}
                  for k, (name, src, key) in enumerate((("realized", impact, "realized_slope"),
                                                        ("FLOWD", impact, "model_slope"),
                                                        ("PRICE", control, "model_slope")))]
        write_line_png(path, [{"title": "IMPACT SLOPE VS MEAN AD (BLUE REALIZED, ORANGE FLOWD, GREEN PRICE)",
                               "series": series, "hline": 0.0}])
        return str(path)
    except Exception:  # noqa: BLE001 - a plot failure never hides the numbers
        return None


def build_report(fold_dir, builder, contract, metrics, decision) -> dict:
    """Layer 2 never raises: a failure is recorded in the report (it never changes the decision)."""
    import traceback
    try:
        return stage_a3_report(fold_dir, builder, contract, metrics, decision)
    except Exception:  # noqa: BLE001
        report = {"decision": decision, "layer2": {"version": 3, "error": traceback.format_exc()}}
        (Path(fold_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
        return report


# ------------------------------------------------------------------ markdown
def _iv(t, fmt="{:.4f}") -> str:
    if not t or "point" not in t:
        return "-"
    return f"{fmt.format(t['point'])} [{fmt.format(t['lower'])}, {fmt.format(t['upper'])}]"


def _shown(t) -> bool:
    return bool(t) and t.get("lower", -1) > 0 and t.get("all_seeds_positive", False)


def _rank_lines(block: dict, title: str) -> list[str]:
    if "arms" not in block:
        return [f"- {title}: {block.get('status', 'not available')} (n {block.get('n')})"]
    arms = block["arms"]
    lines = [f"- {title} (n {block['n']}, {block['n_days']} days). Spearman: "
             + ", ".join(f"{a} {_iv(arms[a]['spearman'], '{:.3f}')}" for a in arms) + "."]
    for a, d in block["FLOWD_minus"].items():
        lines.append(f"  - FLOWD minus {a}: Spearman {_iv(d['spearman'], '{:.3f}')} "
                     f"({'shown' if _shown(d['spearman']) else 'not shown'}); concordance "
                     f"{_iv(d['concordance'], '{:.3f}')}")
    return lines


def layer2_lines3(report: dict) -> list[str]:
    l2 = report.get("layer2") or {}
    head = ["## Did the model learn the relationship well enough to use it? (layer 2, span 1; report only)", ""]
    if "error" in l2 or "candidate" not in l2:
        return head + ["- not available: " + (l2.get("error", "no layer-2 report").strip().splitlines() or [""])[-1], ""]
    lines = head + ["Intervals: point [5%, 95%], day-block bootstrap with seeds resampled; \"shown\" = 5% bound > 0 "
                    "and every seed positive; descriptive, not adjusted for multiplicity.", ""]
    u = l2["use_it"]
    for d, t in u["noninferiority"].items():
        lines.append(f"- Non-inferiority {d} vs {t['baseline']}: skill {_iv(t, '{:.2%}')}, margin -delta "
                     f"{-t['delta']:.4f} ({t['formula']}; S_b {t['baseline_skill_over_reference']:.4f}): {t['outcome']}"
                     + (" (and better: bonus)" if t["superior_bonus"] else ""))
    for d in ("forward", "reverse"):
        lines.append(f"- Superiority {d}: " + "; ".join(f"over {k} {_iv(v, '{:.2%}')} ({v['outcome']})"
                                                       for k, v in u[f"superiority_{d}"].items()))
    lines.append("- Learned it (R^2 FLOWD vs control, difference [5%, 95%]): " + "; ".join(
        f"{k} {v['r2_candidate']:.3f} vs {v['r2_control']:.3f}, {_iv(v, '{:.3f}')} ({v['outcome']})"
        for k, v in u["learned_it"].items()))
    if u.get("learned_it_reported"):
        lines.append("- Reported, not gating (z_rev vs the context-only Zw(t-1); FLOWD z_f vs FLOW z_f; v3.1: ad_from_zf, "
                     "a near-passthrough): " + "; ".join(
            f"{k} {v['r2_candidate']:.3f} vs {v['r2_control']:.3f}, {_iv(v, '{:.3f}')}"
            for k, v in u["learned_it_reported"].items()))
    im, ic = u["impact"], u["impact_control_PRICE"]
    lines.append(f"- Impact by AD quintile (ticks per unit OFI; realized / FLOWD / PRICE): " + "; ".join(
        f"AD {b['mean_ad']:.0f}: {b['realized_slope']:.4f} / {b['model_slope']:.4f} / {c['model_slope']:.4f}"
        for b, c in zip(im["bins"], ic["bins"]) if b["mean_ad"] is not None)
        + f". FLOWD Spearman {im['spearman']:.2f}, median |log ratio| {im['median_abs_log_ratio']:.2f}: {im['outcome']} "
        f"(PRICE: {ic['spearman']:.2f}, {ic['median_abs_log_ratio']:.2f}). Plot: {l2.get('impact_plot') or 'not written'}.")
    rc = u["reference_ceiling"]
    lines.append("- Reference ceiling (" + rc["note"] + "): " + "; ".join(
        f"{k} {_iv(v, '{:.2%}')}" for k, v in rc.items() if isinstance(v, dict) and "point" in v)
        + ". LIND (context depth): " + _iv(u["lind"], "{:.2%}") + ".")
    lines.append("")
    lines.append("2. **Absorption vs translation** (strong effort; predicted E|r0| vs realized |r0|).")
    lines += ["   " + x for x in _rank_lines(l2["absorption_vs_translation"], "strong effort")]
    lines.append("3. **Vacuum** (weak effort).")
    lines += ["   " + x for x in _rank_lines(l2["vacuum"], "weak effort")]
    ec = l2["effect_to_cause"]
    lines.append(f"4. **Effect -> cause** (given a big move, did it recover the flow behind it? {ec['rows']}; "
                 f"n {ec['n_big']}).")
    for key in ("aggression", "volume", "depth_bid", "depth_ask"):
        lines += ["   " + x for x in _rank_lines(ec[key], f"recovered vs actual {key}")]
    lines += ["   " + x for x in _rank_lines(ec["vacuum_vs_translation_auc"],
                                             "recovered aggression separating vacuum from translation moves "
                                             "(concordance = AUC)")]
    lk = l2["leak_diagnostic"]
    lines.append(f"5. **Leak diagnostic** (hidden-minute depth inputs: {lk['hidden_depth_inputs']}): ridge R^2 of r0_1 "
                 f"from the depth nearest the span (minute t-2) {lk['adjacent_depth_alone']:.4f}, from the hidden delta "
                 f"alone {lk['hidden_delta_alone']:.4f}: {lk['reading']}.")
    lines.append(f"6. **Learning curves** {learning_curves_line(l2['learning_curves'], 'FLOWD')}")
    return lines + [""]


def markdown_fold3(stage: str, fold: str, metrics: dict, decision: dict, report: dict) -> str:
    lines = [f"# Stage {stage} (contract v3), fold {fold}: {decision['outcome']}", ""]
    lines += layer2_lines3(report)
    lines += ["## Decision", ""]
    lines += [f"- {r}" for r in decision.get("reasons", [])] or ["- every predeclared test passed"]
    lines += ["", "## Non-inferiority (FLOWD; lower bound > -delta)", "",
              "| Direction | Baseline | Point | Lower | -delta | Outcome |", "|---|---|---|---|---|---|"]
    for d, t in metrics["noninferiority"].items():
        lines.append(f"| {d} | {t['baseline']} | {t['point']:.4f} | {t['lower']:.4f} | {-t['delta']:.4f} | {t['outcome']} |")
    for direction in ("forward", "reverse"):
        lines += ["", f"## Superiority, {direction} (FLOWD; relative skill, one-sided 5% lower bound)", "",
                  "| Control | Point | Lower | SESOI | Power at SESOI | Seeds | Outcome |", "|---|---|---|---|---|---|---|"]
        for name, t in metrics[f"primary_{direction}"].items():
            lines.append(f"| {name} | {t['point']:.4f} | {t['lower']:.4f} | {t['sesoi']} | {t['power_at_sesoi']:.2f} | "
                         f"{', '.join(f'{x:.4f}' for x in t['per_seed'])} | {t['outcome']} |")
    lines += ["", "## Departure slices (span-1 inputs; FLOWD vs FLOW)", ""]
    for name, t in metrics["departure_slices"].items():
        lines.append(f"- {name}: n {t['n']}, outcome {t['outcome']}"
                     + (f", point {t['point']:.4f}, lower {t['lower']:.4f}" if "point" in t else ""))
    r = metrics["readout_S6"]
    lines += ["", f"S6 readout (FLOWD z over FLOW z): point {r['point']:.4f}, lower {r['lower']:.4f}: {r['outcome']}",
              f"Zero-move share of test rows (r0_1 == 0): {metrics['zero_move_share_test']:.3f}", "",
              "## Positive control (pipeline check)", ""]
    for k, t in enumerate(metrics["positive_control"]["terciles"]):
        lines.append(f"- volume tercile {k}: Spearman {t['spearman']:.3f} (n {t['n']})")
    lines += ["", "## Secondary (Holm family; gates nothing)", ""]
    for name, h in decision.get("holm", {}).items():
        t = metrics["secondary"][name]
        lines.append(f"- {name}: point {t['point']:.4f}, lower {t['lower']:.4f}, p_holm {h['p_holm']:.3f}")
    lines += ["", f"Mean reverse MSE: {json.dumps(metrics['mean_reverse_mse'], default=float)}",
              f"LIN fits: {json.dumps(metrics.get('lin_fits'), default=float)}",
              f"Cross-seed CKA (FLOWD): {metrics['cross_seed_cka']}", ""]
    return "\n".join(lines)


def stage_summary_section3(stage: str, fold_dirs: dict) -> list[str]:
    lines = ["## Did the model learn the relationship well enough to use it? (contract v3, span 1; layer 2)", "",
             "| Fold | non-inferior fwd | non-inferior rev | over FLOW | over DEPTH_SHUF | over PRICE | "
             "reverse over REV_PRICE | OFI from z_f vs Zw(t) | impact slopes match | "
             "effect->cause aggression: FLOWD - FLOW | leak R^2 adjacent depth / delta |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for fold_id, fold_dir in fold_dirs.items():
        path = Path(fold_dir) / "report.json"
        l2 = json.loads(path.read_text()).get("layer2") if path.is_file() else None
        if not l2 or "candidate" not in l2:
            lines.append(f"| {fold_id} | not available |  |  |  |  |  |  |  |  |  |")
            continue
        u = l2["use_it"]
        sf, sr = u["superiority_forward"], u["superiority_reverse"]
        cell = lambda t: f"{_iv(t, '{:.2%}')} ({t.get('outcome', '-')})"
        diff = lambda b: _iv(((b.get("FLOWD_minus") or {}).get("FLOW") or {}).get("spearman"), "{:.3f}")
        lk, lo, im = l2["leak_diagnostic"], u["learned_it"]["ofi_from_zf"], u["impact"]
        lines.append(f"| {fold_id} | {cell(u['noninferiority']['forward'])} | {cell(u['noninferiority']['reverse'])} | "
                     f"{cell(sf['FLOW'])} | {cell(sf['DEPTH_SHUF'])} | {cell(sf['PRICE'])} | {cell(sr['REV_PRICE'])} | "
                     f"{lo['r2_candidate']:.3f} vs {lo['r2_control']:.3f} ({lo['outcome']}) | "
                     f"{im['spearman']:.2f}, {im['median_abs_log_ratio']:.2f} ({im['outcome']}) | "
                     f"{diff(l2['effect_to_cause']['aggression'])} | "
                     f"{lk['adjacent_depth_alone']:.4f} / {lk['hidden_delta_alone']:.4f} |")
    return lines + [""]
