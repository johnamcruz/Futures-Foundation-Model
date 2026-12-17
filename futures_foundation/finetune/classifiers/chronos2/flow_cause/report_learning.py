"""Layer 2: did the flow encoder learn the order flow -> price relationship? (report only).

Evaluation-only, torch-free, written after the fold decision by :mod:`.report`
(stage A) and :mod:`.report_temporal` (stage C). Nothing here feeds training,
checkpoint selection or a pass rule; training and selection code never import
it (``tests/test_chronos2_flow_cause_layer2.py`` extends the no-labels test).
Slices are defined on **inputs** with fit-fold cutpoints (|A| or |pressure|
deciles/terciles, volume terciles); realized outcomes are used only to score.

The six measurements, per fold and per seed, FLOW against named baselines:

1. Beyond-linear explanation: FLOW's skill over LIN and SCALAR (the primary
   pinball tests, restated) plus the squared-error skill of the median.
2. Absorption vs translation: in the strong-effort slice, how well each arm's
   predicted magnitude ranks the realized magnitude (Spearman with average
   ranks; Harrell's concordance, score ties counted 1/2, outcome ties
   excluded). Every arm shares the hidden window's price geometry (v2.2 N1),
   so the floor is GEOM (A) / PRICE-history (C), not zero.
3. Vacuum: the same in the weak-effort slice.
4. Reverse direction (price -> flow): no reverse head exists in v1.
5. Learning curves from each run's per-epoch validation history.
6. The learned effort -> result curve by volume tercile, beside the realized
   curve and LIN's.

Intervals: a day-block bootstrap that resamples days and, in the same draw,
seeds (the scheme of :func:`.stats.paired_skill`); rank statistics are not
day-additive, so each draw recomputes the statistic on the resampled rows.
"lower"/"upper" are the 5% and 95% quantiles (one-sided 5% bounds). Claims
say "explains", never "causes"; stage C says "along/against the built-up
pressure", never up/down (C-4).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps

from .stats import QUANTILES, paired_skill

DRAWS = 1000
MIN_N = 30
REVERSE_V1 = {
    "status": "not available in v1",
    "reason": ("stage A trains no reverse head: the frozen objective is r0 pinball + dZ0 MSE + VICReg "
               "(contracts chronos2_flow_cause_stage_a_v1 and v2), and F reads the hidden window's own flow, so a "
               "post-hoc readout of the hidden flow from z_f would leak. Adding a head changes the frozen "
               "contract, so v1 training is unchanged."),
    "proposal": ("next single change (a v2 contract): a reverse head R(Z(t-5), shared price inputs, context-only "
                 "z_f with the hidden minutes masked) -> the hidden window's raw bv, sv and size buckets, "
                 "scored against LIN-reverse, PROXY and SHUF (DESIGN-OPTIONS 3.6(c) 'reverse reconstruction'), "
                 "report-only until a contract makes it a gate."),
}


# ----------------------------------------------------------------- statistics
def _quantile_weights(levels=QUANTILES) -> np.ndarray:
    """Width of each quantile level's cell on [0, 1] (midpoints between levels)."""
    q = np.asarray(levels, float)
    edges = np.concatenate([[0.0], (q[1:] + q[:-1]) / 2, [1.0]])
    return np.diff(edges)


Q_WEIGHTS = _quantile_weights()


def expected_mean(q: np.ndarray) -> np.ndarray:
    """E[Y] from a predicted quantile vector (same Riemann sum as :func:`expected_abs`)."""
    return (q * Q_WEIGHTS).sum(-1)


def expected_abs(q: np.ndarray) -> np.ndarray:
    """E|Y| from a predicted quantile vector (Riemann sum of |Q(u)| over u)."""
    return (np.abs(q) * Q_WEIGHTS).sum(-1)


def spearman_ties(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman with average ranks (realized magnitudes have exact ties); 0 if constant."""
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    return float(sps.spearmanr(x, y).statistic)


def _pair_ties(v: np.ndarray) -> float:
    _, counts = np.unique(v, return_counts=True)
    return float((counts * (counts - 1) / 2).sum())


def concordance(score: np.ndarray, y: np.ndarray) -> float:
    """Harrell's C, O(n log n): pairs tied on y excluded, pairs tied only on score count 1/2.

    C = 1/2 + (n_c - n_d) / (2 (n0 - t_y)), with n_c - n_d recovered from Kendall's tau-b.
    """
    n = len(y)
    n0 = n * (n - 1) / 2
    ty, tx = _pair_ties(y), _pair_ties(score)
    if n < 2 or n0 - ty <= 0:
        return 0.5
    if n0 - tx <= 0:
        return 0.5
    tau = sps.kendalltau(score, y, variant="b").statistic
    if not np.isfinite(tau):
        return 0.5
    diff = tau * np.sqrt((n0 - tx) * (n0 - ty))
    return float(0.5 + diff / (2 * (n0 - ty)))


RANK_STATS = {"spearman": spearman_ties, "concordance": concordance}


class DayBootstrap:
    """Day-block draws (rows of the picked days) with seeds resampled in the same draw."""

    def __init__(self, days: np.ndarray, n_seeds: int, draws: int = DRAWS, seed: int = 0):
        _, codes = np.unique(days, return_inverse=True)
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(codes.max() + 2 if len(codes) else 1))
        self.rows_of = [order[bounds[d]:bounds[d + 1]] for d in range(len(bounds) - 1)]
        self.n_days, self.n_seeds, self.draws, self.seed = len(self.rows_of), n_seeds, draws, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.draws):
            pick = rng.integers(0, self.n_days, self.n_days)
            seeds = rng.integers(0, self.n_seeds, self.n_seeds)
            yield np.concatenate([self.rows_of[d] for d in pick]), seeds


def _seed_of(arm_list: list, k: int):
    return arm_list[k if len(arm_list) > 1 else 0]


def _interval(point: float, per_seed: list, boot: np.ndarray) -> dict:
    boot = boot[np.isfinite(boot)]
    return {"point": float(point), "per_seed": [float(v) for v in per_seed],
            "lower": float(np.quantile(boot, 0.05)) if len(boot) else float("nan"),
            "upper": float(np.quantile(boot, 0.95)) if len(boot) else float("nan"),
            "all_seeds_positive": bool(all(v > 0 for v in per_seed))}


def rank_discrimination(scores: dict, target: np.ndarray, days: np.ndarray, *, candidate: str,
                        draws: int = DRAWS, seed: int = 0) -> dict:
    """Each arm's rank statistics of ``scores[arm]`` (list over seeds) vs ``target``, and the
    paired difference candidate - arm (seed i with seed i; a deterministic arm is one array)."""
    n_seeds = max(len(v) for v in scores.values())
    point = {arm: {name: [fn(_seed_of(v, k), target) for k in range(n_seeds)] for name, fn in RANK_STATS.items()}
             for arm, v in scores.items()}
    boot = {arm: {name: np.empty(draws) for name in RANK_STATS} for arm in scores}
    for b, (idx, seeds) in enumerate(DayBootstrap(days, n_seeds, draws, seed)):
        y = target[idx]
        for arm, v in scores.items():
            for name, fn in RANK_STATS.items():
                cache = {}
                vals = []
                for k in seeds:
                    key = int(k) if len(v) > 1 else 0
                    if key not in cache:
                        cache[key] = fn(v[key][idx], y)
                    vals.append(cache[key])
                boot[arm][name][b] = np.mean(vals)
    out = {"n": int(len(target)), "n_days": int(len(np.unique(days))), "arms": {}, f"{candidate}_minus": {}}
    for arm in scores:
        out["arms"][arm] = {name: _interval(np.mean(point[arm][name]), point[arm][name], boot[arm][name])
                            for name in RANK_STATS}
        if arm == candidate:
            continue
        out[f"{candidate}_minus"][arm] = {
            name: _interval(np.mean(np.subtract(point[candidate][name], point[arm][name])),
                            list(np.subtract(point[candidate][name], point[arm][name])),
                            boot[candidate][name] - boot[arm][name])
            for name in RANK_STATS}
    return out


def input_slices(effort: np.ndarray, norm) -> tuple[np.ndarray, np.ndarray]:
    """Strong (|effort| above the fit top-decile cut) and weak (|effort| at or below the fit
    bottom-tercile cut) slices: inputs and fit cutpoints only, the pass rule's own definition."""
    abs_e = np.abs(effort)
    return abs_e > norm.cut_abs_a[-1], abs_e <= norm.cut_abs_a_terciles[0]


def slice_discrimination(scores: dict, target: np.ndarray, days: np.ndarray, sel: np.ndarray, *,
                         candidate: str, draws: int = DRAWS) -> dict:
    n = int(sel.sum())
    if n < MIN_N or len(np.unique(days[sel])) < 5:
        return {"n": n, "status": f"insufficient (n < {MIN_N} or < 5 days)"}
    return rank_discrimination({a: [x[sel] for x in v] for a, v in scores.items()}, target[sel], days[sel],
                               candidate=candidate, draws=draws)


# ------------------------------------------------------- 6: effort -> result
def _cells(x, x_cuts, volume, v_cuts):
    return np.searchsorted(np.asarray(v_cuts), volume) * (len(x_cuts) + 1) + np.searchsorted(np.asarray(x_cuts), x)


def _curve_stats(xm: np.ndarray, ym: np.ndarray, tails: str, inner=(3, 7)) -> dict:
    """Inner slope (OLS over the middle deciles' cell means), outer slope (adjacent extreme
    deciles), flattening = outer / inner (< 1: the response per unit effort shrinks at the extremes)."""
    lo, hi = inner
    xi, yi = xm[lo:hi], ym[lo:hi]
    ok = np.isfinite(xi) & np.isfinite(yi)
    inner_slope = float(np.polyfit(xi[ok], yi[ok], 1)[0]) if ok.sum() >= 2 and np.ptp(xi[ok]) > 0 else np.nan
    outer = []
    pairs = [(8, 9)] + ([(0, 1)] if tails == "both" else [])
    for a, b in pairs:
        if np.isfinite([xm[a], xm[b], ym[a], ym[b]]).all() and xm[b] != xm[a]:
            outer.append((ym[b] - ym[a]) / (xm[b] - xm[a]))
    outer_slope = float(np.mean(outer)) if outer else np.nan
    flat = outer_slope / inner_slope if np.isfinite(inner_slope) and abs(inner_slope) > 1e-12 else np.nan
    return {"inner_slope": inner_slope, "outer_slope": outer_slope, "flattening": float(flat)}


def effort_result_curve(x: np.ndarray, x_cuts, volume: np.ndarray, v_cuts, realized: np.ndarray,
                        preds: dict, days: np.ndarray, *, candidate: str, linear: str, tails: str = "both",
                        x_scale: float = 1000.0, draws: int = DRAWS) -> dict:
    """Mean realized response and each arm's mean predicted response per (volume tercile, effort decile).

    ``preds[arm]`` is a list over seeds of predicted means (:func:`expected_mean`, like for like with
    the realized cell means). Summary per tercile and curve: inner
    and outer slope (response per ``x_scale`` units of effort), flattening, and the curve error
    (row-weighted mean |predicted - realized| cell mean) of the candidate vs the linear baseline.
    """
    n_dec, n_ter = len(x_cuts) + 1, len(v_cuts) + 1
    n_cells = n_dec * n_ter
    cell = _cells(x, x_cuts, volume, v_cuts)
    xs = x / x_scale
    n_seeds = max(len(v) for v in preds.values())
    curves = {"realized": [realized]} | {arm: v for arm, v in preds.items()}

    def means(idx, arrays):
        cnt = np.bincount(cell[idx], minlength=n_cells)
        with np.errstate(invalid="ignore", divide="ignore"):
            xm = np.bincount(cell[idx], weights=xs[idx], minlength=n_cells) / cnt
            return cnt, xm, [np.bincount(cell[idx], weights=a[idx], minlength=n_cells) / cnt for a in arrays]

    def summary(idx, seeds):
        out = {}
        arrays = {name: [_seed_of(v, int(k)) for k in seeds] for name, v in curves.items()}
        cnt, xm, _ = means(idx, [])
        with warnings.catch_warnings():          # an empty cell is NaN, not an error
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_of = {name: np.nanmean(np.stack(means(idx, a)[2]), 0) for name, a in arrays.items()}
        for name, ym in mean_of.items():
            for t in range(n_ter):
                sl = slice(t * n_dec, (t + 1) * n_dec)
                out[(name, t)] = _curve_stats(xm[sl], ym[sl], tails)
        w = cnt / max(cnt.sum(), 1)
        for name in (candidate, linear):     # mean over the (picked) seeds of each seed's own curve error
            errs = [np.nansum(w * np.abs(means(idx, [a])[2][0] - mean_of["realized"])) for a in arrays[name]]
            out[(name, "error")] = float(np.mean(errs))
        return out, xm, mean_of, cnt

    all_idx = np.arange(len(x))
    point, xm, mean_of, cnt = summary(all_idx, range(n_seeds))
    per_seed = [summary(all_idx, [k])[0] for k in range(n_seeds)]
    field_boot = {}
    for idx, seeds in DayBootstrap(days, n_seeds, draws, seed=1):
        s, *_ = summary(idx, seeds)
        for key, v in s.items():
            if isinstance(v, dict):
                for f, val in v.items():
                    field_boot.setdefault((key, f), []).append(val)
            else:
                field_boot.setdefault((key, None), []).append(v)

    def iv(key, f):
        pt = point[key][f] if f else point[key]
        ps = [p[key][f] if f else p[key] for p in per_seed]
        bt = np.asarray(field_boot[(key, f)], float)
        bt = bt[np.isfinite(bt)]
        return {"point": float(pt), "per_seed": [float(v) for v in ps],
                "lower": float(np.quantile(bt, 0.05)) if len(bt) else float("nan"),
                "upper": float(np.quantile(bt, 0.95)) if len(bt) else float("nan")}

    terciles = []
    for t in range(n_ter):
        sl = slice(t * n_dec, (t + 1) * n_dec)
        row = {"tercile": t, "n": int(cnt[sl].sum()), "effort_mean": xm[sl].tolist(),
               "cell_n": cnt[sl].astype(int).tolist(),
               "curves": {name: m[sl].tolist() for name, m in mean_of.items()},
               "stats": {name: {f: iv((name, t), f) for f in ("inner_slope", "outer_slope", "flattening")}
                         for name in curves}}
        terciles.append(row)
    err_c, err_l = np.asarray(field_boot[((candidate, "error"), None)]), np.asarray(field_boot[((linear, "error"), None)])
    error = {name: iv((name, "error"), None) for name in (candidate, linear)}
    diff_ps = [p[(linear, "error")] - p[(candidate, "error")] for p in per_seed]
    error[f"{linear}_minus_{candidate}"] = _interval(point[(linear, "error")] - point[(candidate, "error")],
                                                     diff_ps, err_l - err_c)
    thin_heavy = {}
    for name in curves:
        lo_s, hi_s = point[(name, 0)]["inner_slope"], point[(name, n_ter - 1)]["inner_slope"]
        thin_heavy[name] = float(lo_s / hi_s) if np.isfinite(hi_s) and abs(hi_s) > 1e-12 else None
    return {"x_scale": x_scale, "tails": tails, "terciles": terciles, "curve_error": error,
            "thin_over_heavy_inner_slope": thin_heavy}


# ---------------------------------------------------------- 5: learning curves
def load_histories(fold_dir: Path, arms, seeds) -> dict:
    """Per arm and seed: the per-epoch validation history from the run's report.json (read only)."""
    out = {}
    for arm in arms:
        for seed in seeds:
            path = Path(fold_dir) / f"{arm}_seed{seed}" / "report.json"
            if not path.is_file():         # a run stopped or interrupted mid-way: its per-epoch history
                path = path.with_name("history.json")
            if path.is_file():
                rep = json.loads(path.read_text())
                if isinstance(rep.get("history"), list) and rep["history"] and "val_ssl" in rep["history"][0]:
                    out.setdefault(arm, {})[seed] = {"history": rep["history"],
                                                     "best_epoch": rep.get("best_epoch"),
                                                     "readout_init": rep.get("readout_val_mse_init")}
    return out


def learning_curves(histories: dict, *, candidate: str, controls, reference: str) -> dict:
    """Held-out (validation-tail) SSL skill per epoch vs the price-only twin's best validation loss,
    and the native readout's skill vs its own init, for the candidate and its controls.

    Every arm is scored on the same validation rows (train.py subset seed 7). No per-row
    validation losses are saved per epoch, so these curves carry no bootstrap interval.
    """
    seeds = sorted(histories.get(candidate, {}))
    out = {"reference": reference, "per_seed": {}}
    for seed in seeds:
        ref = histories.get(reference, {}).get(seed)          # same seed only; none -> no skill
        ref_best = min(h["val_ssl"] for h in ref["history"]) if ref else None
        per_arm = {}
        for arm in (candidate,) + tuple(controls):
            run = histories.get(arm, {}).get(seed)
            if run is None:
                continue
            hist = run["history"]
            val = np.asarray([h["val_ssl"] for h in hist], float)
            skill = (1 - val / ref_best).tolist() if ref_best else None
            best = int(np.argmin(val))
            ro = [h.get("readout_val_mse") for h in hist]
            init = run.get("readout_init")
            ro_skill = [None if (r is None or not init) else 1 - r / init for r in ro]
            per_arm[arm] = {"epochs": [int(h["epoch"]) for h in hist], "val_ssl": val.tolist(),
                            "val_skill_vs_reference": skill, "readout_skill_vs_init": ro_skill,
                            "best_index": best,
                            "skill_at_best": None if skill is None else skill[best],
                            "climb": None if skill is None else skill[best] - skill[0],
                            "readout_skill_at_best": ro_skill[best]}
        cand = per_arm.get(candidate, {})
        gaps = {arm: (cand["skill_at_best"] - v["skill_at_best"])
                for arm, v in per_arm.items() if arm != candidate and cand.get("skill_at_best") is not None
                and v.get("skill_at_best") is not None}
        ro_gaps = {arm: (cand["readout_skill_at_best"] - v["readout_skill_at_best"])
                   for arm, v in per_arm.items() if arm != candidate and cand.get("readout_skill_at_best") is not None
                   and v.get("readout_skill_at_best") is not None}
        out["per_seed"][str(seed)] = {"arms": per_arm, "candidate_minus_control_skill": gaps,
                                      "candidate_minus_control_readout_skill": ro_gaps}
    missing = sorted({f"{c} seed {sd}" for sd, s in out["per_seed"].items() for c in controls
                      if s["candidate_minus_control_skill"].get(c) is None})
    scored = [sd for sd, s in out["per_seed"].items()
              if all(s["candidate_minus_control_skill"].get(c) is not None for c in controls)]
    shown = bool(scored) and all(
        (out["per_seed"][sd]["arms"][candidate].get("climb") or 0) > 0
        and all(out["per_seed"][sd]["candidate_minus_control_skill"][c] > 0 for c in controls)
        for sd in scored)
    out["learned"] = shown          # descriptive: no interval, no margin (fails closed: no scored seed -> no)
    out["missing"], out["scored_seeds"] = missing, scored
    out["rule"] = (f"on every seed that has every control and the same-seed {reference} (scored seeds), {candidate} "
                   "improves on its first epoch and, at its best epoch, beats every control's best held-out skill "
                   "(descriptive, no interval; validation tail)")
    return out


def plot_learning_curves(curves: dict, path: Path, *, candidate: str) -> str | None:
    from .report_plot import COLORS, write_line_png
    panels = []
    for key, title in (("val_skill_vs_reference", "HELD-OUT SKILL VS " + curves["reference"]),
                       ("readout_skill_vs_init", "READOUT SKILL VS INIT"),
                       ("val_ssl", "VALIDATION SSL LOSS (RAW)")):
        series = []
        for seed, s in curves["per_seed"].items():
            for k, (arm, v) in enumerate(s["arms"].items()):
                ys = v.get(key)
                if ys is None or all(y is None for y in ys):
                    continue
                series.append({"label": f"{arm} S{seed}", "x": v["epochs"],
                               "y": [np.nan if y is None else y for y in ys], "color": COLORS[k % len(COLORS)],
                               "width": 3 if arm == candidate else 1})
        if series:
            panels.append({"title": title, "series": series, "hline": None if key == "val_ssl" else 0.0})
    if not panels:
        return None
    write_line_png(path, panels)
    return str(path)


def plot_effort_curve(curve: dict, path: Path, *, names, title: str) -> str | None:
    from .report_plot import COLORS, write_line_png
    panels = []
    for row in curve["terciles"]:
        series = [{"label": name, "x": row["effort_mean"], "y": row["curves"][name],
                   "color": COLORS[k % len(COLORS)], "width": 3 if k == 0 else 2}
                  for k, name in enumerate(names) if name in row["curves"]]
        panels.append({"title": f"{title} VOLUME TERCILE {row['tercile']}", "series": series, "hline": 0.0})
    write_line_png(path, panels)
    return str(path)


# ------------------------------------------------------------------ assembly
def beyond_linear(primary: dict, location: dict) -> dict:
    keep = ("point", "lower", "upper", "per_seed", "all_seeds_positive")
    return {"pinball": {name: {k: t[k] for k in keep if k in t} | {"outcome": t.get("outcome")}
                        for name, t in primary.items()},
            "median_squared_error": {name: {k: t[k] for k in keep if k in t} for name, t in location.items()}}


def squared_error_skill(cand_medians: list, ctrl_medians: dict, y: np.ndarray, days: np.ndarray,
                        draws: int = DRAWS) -> dict:
    sq = lambda m: (m - y) ** 2
    out = {}
    for name, meds in ctrl_medians.items():
        ctrl = [sq(m) for m in meds]
        if len(ctrl) == 1:
            ctrl = ctrl * len(cand_medians)
        out[name] = paired_skill([sq(m) for m in cand_medians], ctrl, days, draws=draws)
    return out


def stage_a_layer2(fold_dir: Path, builder, contract: dict, metrics: dict, draws: int = DRAWS,
                   plots: bool = True) -> dict:
    from .evaluate import load_preds
    seeds = contract["training"]["seeds"]
    rows, norm = builder.tab.rows["test"], builder.tab.norm
    y, days = rows["r0"], rows["day"]
    from .evaluate import seeds_for
    arms = ("FLOW", "SCALAR", "PROXY", "SHUF", "GEOM")
    preds = {arm: load_preds(fold_dir, arm, seeds_for(contract, arm, ("FLOW", "SCALAR"))) for arm in arms}
    preds["LIN"] = load_preds(fold_dir, "LIN", [seeds[0]])
    med = {arm: [p["test_q"][:, 6] for p in v] for arm, v in preds.items()}
    location = squared_error_skill(med["FLOW"], {"LIN": med["LIN"], "SCALAR": med["SCALAR"]}, y, days, draws)
    scores = {arm: [expected_abs(p["test_q"]) for p in v] for arm, v in preds.items()}
    strong, weak = input_slices(rows["A"], norm)
    out = {
        "stage": "A", "candidate": "FLOW", "floor": "GEOM",
        "score": "E|r0| from each arm's 13 predicted quantiles; realized |r0| scores it",
        "beyond_linear": beyond_linear(metrics["primary"], location),
        "absorption_vs_translation": slice_discrimination(scores, np.abs(y), days, strong, candidate="FLOW", draws=draws)
        | {"slice": "|A| > fit top-decile cut (strong effort)"},
        "vacuum": slice_discrimination(scores, np.abs(y), days, weak, candidate="FLOW", draws=draws)
        | {"slice": "|A| <= fit bottom-tercile cut (weak effort)"},
        "reverse_price_to_flow": dict(REVERSE_V1),
    }
    hist = load_histories(fold_dir, ("FLOW", "SHUF", "PROXY", "SCALAR", "GEOM"), seeds)
    out["learning_curves"] = learning_curves(hist, candidate="FLOW", controls=("SHUF", "PROXY", "SCALAR"),
                                             reference="GEOM")
    mean = {arm: [expected_mean(p["test_q"]) for p in preds[arm]] for arm in ("FLOW", "LIN", "SCALAR")}
    out["effort_result"] = effort_result_curve(
        rows["A"], norm.cut_a, rows["V"], norm.cut_volume_terciles, y, mean, days,
        candidate="FLOW", linear="LIN", tails="both", draws=draws)
    out["effort_result"]["units"] = "x: signed aggression A per 1000 contracts; y: r0 (sigma units)"
    out["plots"] = _plots(out, fold_dir, plots, "FLOW", ("realized", "FLOW", "LIN", "SCALAR"), "R0 VS SIGNED A")
    return out


def stage_c_layer2(fold_dir: Path, builder, contract: dict, metrics: dict, draws: int = DRAWS,
                   plots: bool = True) -> dict:
    from .evaluate import load_preds
    seeds = contract["training"]["seeds"]
    rows, norm = builder.tab.rows["test"], builder.tab.norm
    y, days = rows["y"], rows["day"]
    from .evaluate import seeds_for
    arms = ("FLOW-history", "SCALAR-history", "PROXY-history", "SHUF-history", "PRICE-history")
    preds = {arm: load_preds(fold_dir, arm, seeds_for(contract, arm, ("FLOW-history", "SCALAR-history")))
             for arm in arms}
    preds["LIN-history"] = load_preds(fold_dir, "LIN-history", [seeds[0]])
    m15, d15 = 4, 1
    scores = {arm: [expected_abs(p["test_q"][:, m15]) for p in v] for arm, v in preds.items()}
    abs_p = np.abs(rows["pressure"])
    strong, weak = input_slices(rows["pressure"], norm)
    loc = metrics.get("location_only_C3", {})
    out = {
        "stage": "C", "candidate": "FLOW-history", "floor": "PRICE-history",
        "score": "E[m_15] from each arm's 13 predicted m_15 quantiles; realized m_15 scores it",
        "beyond_linear": beyond_linear(metrics["primary"],
                                       {k.replace("FLOW_vs_", "") + "-history": v for k, v in loc.items()
                                        if k.startswith("FLOW_vs_")}),
        "absorption_vs_translation": slice_discrimination(scores, y[:, m15], days, strong, candidate="FLOW-history",
                                                          draws=draws)
        | {"slice": "|60-min pressure| > fit top-decile cut (strong build-up)"},
        "vacuum": slice_discrimination(scores, y[:, m15], days, weak, candidate="FLOW-history", draws=draws)
        | {"slice": "|60-min pressure| <= fit bottom-tercile cut (weak build-up)"},
        "reverse_price_to_flow": dict(REVERSE_V1) | {"reason": REVERSE_V1["reason"].replace(
            "stage A trains", "stage A and stage C train")},
    }
    hist = load_histories(fold_dir, arms, seeds)
    out["learning_curves"] = learning_curves(hist, candidate="FLOW-history",
                                             controls=("SHUF-history", "PROXY-history", "SCALAR-history"),
                                             reference="PRICE-history")
    mean = {arm: [expected_mean(p["test_q"][:, d15]) for p in preds[arm]]
            for arm in ("FLOW-history", "LIN-history", "SCALAR-history")}
    out["effort_result"] = effort_result_curve(
        abs_p, norm.cut_abs_a, rows["V"], norm.cut_volume_terciles, y[:, d15], mean, days,
        candidate="FLOW-history", linear="LIN-history", tails="upper", draws=draws)
    out["effort_result"]["units"] = ("x: |60-min pressure| per 1000 contracts; y: d_15, the response along (+) or "
                                     "against (-) the built-up pressure (sigma units)")
    out["plots"] = _plots(out, fold_dir, plots, "FLOW-history",
                          ("realized", "FLOW-history", "LIN-history", "SCALAR-history"), "D15 ALONG VS PRESSURE")
    return out


def _plots(out, fold_dir, plots, candidate, names, title) -> dict:
    if not plots:
        return {}
    files = {}
    try:
        files["learning_curves"] = plot_learning_curves(out["learning_curves"], Path(fold_dir) / "layer2_learning_curves.png",
                                                        candidate=candidate)
        files["effort_result"] = plot_effort_curve(out["effort_result"], Path(fold_dir) / "layer2_effort_result.png",
                                                   names=names, title=title)
    except Exception as exc:  # noqa: BLE001 - a plot failure never hides the numbers
        files["error"] = repr(exc)
    files["legend"] = {"learning_curves": "colour order per seed: " + ", ".join(
        f"{c} = {a}" for c, a in zip(("blue", "orange", "green", "red", "purple"),
                                     (candidate,) + tuple(next(iter(out["learning_curves"]["per_seed"].values()),
                                                               {"arms": {}})["arms"].keys())[1:])),
                       "effort_result": ", ".join(f"{c} = {a}" for c, a in zip(("blue", "orange", "green", "red"), names))}
    return files


# ------------------------------------------------------------------ markdown
def _f(v, fmt="{:.3f}"):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)


def _iv(t, fmt="{:.3f}"):
    if not t or "point" not in t:
        return "-"
    return f"{_f(t['point'], fmt)} [{_f(t.get('lower'), fmt)}, {_f(t.get('upper'), fmt)}]"


def _flat(st) -> str:
    inner = st["inner_slope"]
    lo, hi = inner.get("lower", np.nan), inner.get("upper", np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 <= hi:
        return "n/a (inner slope interval includes 0)"
    return _iv(st["flattening"], "{:.2f}")


def _shown(t) -> bool:
    return bool(t) and np.isfinite(t.get("lower", np.nan)) and t["lower"] > 0 and t.get("all_seeds_positive", False)


def _seeds(t) -> str:
    return ", ".join(_f(v, "{:+.3f}") for v in (t or {}).get("per_seed", []))


def _slice_lines(name, block, cand, floor) -> list[str]:
    if "arms" not in block:
        return [f"- {name}: {block.get('status', 'not available')} (n {block.get('n')})"]
    sp = block["arms"]
    diffs = block[f"{cand}_minus"]
    order = [cand] + [a for a in sp if a != cand]
    lines = [f"- {name} ({block['slice']}; n {block['n']}, {block['n_days']} days). Spearman of predicted with "
             "realized magnitude: " + ", ".join(f"{a} {_f(sp[a]['spearman']['point'])}" for a in order)
             + "; concordance: " + ", ".join(f"{a} {_f(sp[a]['concordance']['point'])}" for a in order) + "."]
    for a in order[1:]:
        d = diffs[a]
        verdict = "shown" if _shown(d["spearman"]) else "not shown"
        lines.append(f"  - {cand} minus {a}" + (" (the price-only floor)" if a == floor else "")
                     + f": Spearman {_iv(d['spearman'])} (seeds {_seeds(d['spearman'])}): {verdict} on Spearman; "
                     f"concordance {_iv(d['concordance'])}")
    return lines


def learning_curves_line(lc: dict, cand: str) -> str:
    parts = []
    for seed, s in lc["per_seed"].items():
        c = s["arms"].get(cand, {})
        gaps = ", ".join(f"vs {a} {_f(v, '{:+.4f}')}" for a, v in s["candidate_minus_control_skill"].items())
        parts.append(f"seed {seed}: {cand} climbed {_f(c.get('climb'), '{:+.4f}')} to "
                     f"{_f(c.get('skill_at_best'), '{:+.4f}')} (readout {_f(c.get('readout_skill_at_best'), '{:+.3f}')})"
                     + (f"; gap {gaps}" if gaps else ""))
    verdict = "yes (descriptive)" if lc["learned"] else "not shown"
    return (f"(held-out skill vs {lc['reference']}'s best validation loss; validation tail, no interval): "
            f"{'; '.join(parts) or 'no histories'}. Learned: {verdict}"
            + (f"; scored seeds {', '.join(lc.get('scored_seeds') or []) or 'none'}" )
            + (f"; missing: {', '.join(lc['missing'])}" if lc.get("missing") else "") + f" ({lc['rule']}).")


def markdown_section(l2: dict) -> list[str]:
    """The 'Did it learn the relationship?' section placed at the top of a fold's REPORT.md."""
    cand, floor = l2["candidate"], l2["floor"]
    lin = "LIN" if l2["stage"] == "A" else "LIN-history"
    scal = "SCALAR" if l2["stage"] == "A" else "SCALAR-history"
    lines = ["## Did it learn the relationship? (layer 2; report only, gates nothing)", "",
             "Intervals: point [5%, 95%] from a day-block bootstrap with seeds resampled; \"shown\" = 5% bound > 0 "
             "and every seed positive. About ten \"shown\" calls per fold, none adjusted for multiplicity: read "
             "them as descriptive. Under fail-fast contracts (v2) PROXY, SHUF and the price-only floor train on "
             "seed 0 only and are paired with every candidate seed as fixed controls, so their seed variance is "
             "not in those intervals, and learning curves are scored on the seeds that have every control. "
             "Slices are input-defined (fit cutpoints); realized outcomes only score.", ""]
    bl = l2["beyond_linear"]
    pin, sq = bl["pinball"], bl["median_squared_error"]
    target = "r0" if l2["stage"] == "A" else "d_15 (along/against the built-up pressure)"
    lines.append(f"1. **Beyond linear impact.** {cand} removes {_iv(pin.get(lin), '{:.1%}')} of {lin}'s pinball loss "
                 f"on {target} (seeds {_seeds(pin.get(lin))}): "
                 f"{'shown' if _shown(pin.get(lin)) else 'not shown'}; and {_iv(pin.get(scal), '{:.1%}')} of "
                 f"{scal}'s (seeds {_seeds(pin.get(scal))}): {'shown' if _shown(pin.get(scal)) else 'not shown'}. "
                 f"That is how much of the price the flow explains beyond lambda*delta ({lin}) and beyond scalar "
                 f"flow ({scal}). Median squared error: {_iv(sq.get(lin), '{:.1%}')} vs {lin}, "
                 f"{_iv(sq.get(scal), '{:.1%}')} vs {scal}.")
    lines.append(f"2. **Absorption vs translation** (strong effort: which windows moved and which were absorbed). "
                 f"Score: {l2['score']}.")
    lines += ["   " + x for x in _slice_lines("strong effort", l2["absorption_vs_translation"], cand, floor)]
    lines.append("3. **Vacuum** (weak effort: which windows still moved a lot).")
    lines += ["   " + x for x in _slice_lines("weak effort", l2["vacuum"], cand, floor)]
    rv = l2["reverse_price_to_flow"]
    lines.append(f"4. **Reverse direction (price -> flow): {rv['status']}.** {rv['reason']} Proposal: {rv['proposal']}")
    lc = l2["learning_curves"]
    lines.append(f"5. **Learning curves** {learning_curves_line(lc, cand)} Plot: "
                 f"{(l2.get('plots') or {}).get('learning_curves') or 'not written'}"
                 f" ({(l2.get('plots') or {}).get('legend', {}).get('learning_curves', '')}).")
    er = l2["effort_result"]
    lin_e = er["curve_error"]
    diff_key = next(k for k in lin_e if k.endswith("_minus_" + cand))
    tl = []
    for row in er["terciles"]:
        st = row["stats"]
        tl.append(f"tercile {row['tercile']} (n {row['n']}): inner slope realized {_iv(st['realized']['inner_slope'])}, "
                  f"{cand} {_iv(st[cand]['inner_slope'])}, {lin} {_iv(st[lin]['inner_slope'])}; flattening "
                  f"(outer/inner, < 1 = absorption at the extremes; read only where the inner slope's interval "
                  f"excludes 0) realized {_flat(st['realized'])}, {cand} {_flat(st[cand])}, {lin} {_flat(st[lin])}")
    th = er["thin_over_heavy_inner_slope"]
    lines.append(f"6. **Effort -> result curve** ({er['units']}; predicted = each arm's quantile-weighted mean). "
                 f"Curve error (row-weighted mean |predicted - realized| cell mean, averaged over seeds): "
                 f"{cand} {_iv(lin_e[cand])}, {lin} {_iv(lin_e[lin])}; {lin} minus {cand} {_iv(lin_e[diff_key])}: "
                 f"{'closer to the realized curve: shown' if _shown(lin_e[diff_key]) else 'not shown'}. Thin/heavy "
                 f"volume inner-slope ratio: realized {_f(th.get('realized'), '{:.2f}')}, {cand} "
                 f"{_f(th.get(cand), '{:.2f}')}, {lin} {_f(th.get(lin), '{:.2f}')}. Plot: "
                 f"{(l2.get('plots') or {}).get('effort_result') or 'not written'} "
                 f"({(l2.get('plots') or {}).get('legend', {}).get('effort_result', '')}).")
    lines += ["   - " + x for x in tl]
    return lines + [""]


def headline(l2: dict) -> dict:
    """Short per-fold verdicts for the stage summary."""
    cand = l2["candidate"]
    lin = "LIN" if l2["stage"] == "A" else "LIN-history"
    scal = "SCALAR" if l2["stage"] == "A" else "SCALAR-history"
    pin = l2["beyond_linear"]["pinball"]

    def sl(block, ctrl):
        d = block.get(f"{cand}_minus", {}).get(ctrl)
        return (_iv(d["spearman"]), _shown(d["spearman"])) if d else ("-", False)

    er = l2["effort_result"]["curve_error"]
    dk = next(k for k in er if k.endswith("_minus_" + cand))
    return {"vs_LIN": (_iv(pin.get(lin), "{:.1%}"), _shown(pin.get(lin))),
            "vs_SCALAR": (_iv(pin.get(scal), "{:.1%}"), _shown(pin.get(scal))),
            "absorption_vs_SCALAR": sl(l2["absorption_vs_translation"], scal),
            "absorption_vs_floor": sl(l2["absorption_vs_translation"], l2["floor"]),
            "vacuum_vs_SCALAR": sl(l2["vacuum"], scal),
            "reverse": (l2["reverse_price_to_flow"]["status"], False),
            "learning": ("yes (descriptive)" if l2["learning_curves"]["learned"] else "no", l2["learning_curves"]["learned"]),
            "curve_closer_than_LIN": (_iv(er[dk]), _shown(er[dk]))}


def stage_summary_section(stage: str, fold_dirs: dict) -> list[str]:
    """'Did it learn the relationship?' for a stage SUMMARY.md, from each fold's report.json."""
    lines = ["## Did it learn the relationship? (layer 2; report only, gates nothing)", "",
             "| Fold | 1. beyond LIN | 1. beyond SCALAR | 2. absorption: Spearman gain vs SCALAR | "
             "2. vs price-only floor | 3. vacuum vs SCALAR | 4. reverse | 5. learning curve | "
             "6. curve closer than LIN |", "|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for fold_id, fold_dir in fold_dirs.items():
        path = Path(fold_dir) / "report.json"
        l2 = None
        if path.is_file():
            try:
                l2 = json.loads(path.read_text()).get("layer2")
            except (OSError, ValueError):
                l2 = None
        if not l2 or "candidate" not in l2:          # missing or errored layer 2
            lines.append(f"| {fold_id} | not available (no layer-2 report) |  |  |  |  |  |  |  |")
            continue
        h = headline(l2)
        cells = [v if key in ("reverse", "learning") else f"{v} ({'shown' if ok else 'not shown'})"
                 for key, (v, ok) in h.items()]
        verdicts.append(h)
        lines.append(f"| {fold_id} | " + " | ".join(cells) + " |")
    if verdicts:
        n = len(verdicts)
        count = lambda key: sum(v[key][1] for v in verdicts)
        lines += ["", f"In plain words: the flow explained price beyond linear impact on {count('vs_LIN')} of {n} folds "
                  f"and beyond scalar flow on {count('vs_SCALAR')}; it ranked which strong-effort windows moved and "
                  f"which were absorbed better than scalar flow on {count('absorption_vs_SCALAR')} and better than "
                  f"price alone on {count('absorption_vs_floor')}; it ranked weak-effort moves (vacuum) better than "
                  f"scalar flow on {count('vacuum_vs_SCALAR')}; its learning curve (descriptive; scored seeds only) rose above every control on "
                  f"{count('learning')}; its effort -> result curve was closer to the realized one than linear "
                  f"impact on {count('curve_closer_than_LIN')}. The reverse direction (price -> flow) is not "
                  "available in v1. See each fold's REPORT.md for seeds and intervals."]
    return lines + [""]
