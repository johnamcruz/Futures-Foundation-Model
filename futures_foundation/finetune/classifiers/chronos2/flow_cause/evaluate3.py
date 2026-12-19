"""Contract v3 fold metrics: "did the model learn the relationship well enough to use it?" (torch-free).

Span 1, both directions (span 5 secondary). Per fold, on the test rows, with everything fitted on training
rows only:

- Non-inferiority (required). Forward: FLOWD's relative pinball skill over LIN_OFI_DEPTH_P (the parity OFI
  baseline: only information FLOWD's forward view has) has a one-sided 5% lower bound > -delta with
  delta = 0.02 * S_b, S_b = the baseline's pinball skill over climatology (the unconditional training
  quantiles of r0_1) on the same test rows. Reverse: FLOWD's reverse MSE skill over REV_LIN, delta = 0.02 * S_b,
  S_b = REV_LIN's skill over the training-mean predictor. Beating the baseline (lower bound > 0) is reported.
- Superiority (required; one-sided 5% lower bound > 0 and every FLOWD seed positive, single-seed controls
  paired with every FLOWD seed). Forward over LIN, FLOW, DEPTH_SHUF, SCALAR, PRICE, SHUF; reverse over
  REV_PRICE, FLOW, DEPTH_SHUF, SHUF, SCALAR.
- Learned it (required). Ridge (fit rows) from FLOWD's frozen forward z_f, and from its reverse-view z_rev, to
  the span's OFI and AD, against the same ridge from the price-only Mask embedding Zw(t): R^2 difference,
  day-block bootstrap (seeds resampled), lower bound > 0. The reverse head's recovered OFI against REV_PRICE's.
  Impact: within the fit AD quintiles, the slope of FLOWD's predicted median move (ticks) on OFI matches the
  realized slope (Spearman over the 5 bins >= 0.8 and median |log(model / realized)| <= log 2; thresholds
  pre-registered before any real data).
- Kept from v3: departure slices (FLOWD over FLOW), S6 readout (FLOWD z over FLOW z), positive control,
  collapse, native readout, LIN convergence.
The paper's OFI baselines (LIN_OFI, LIN_OFI_DEPTH: in-span touch price and queue events FLOWD cannot see)
are a reference ceiling, reported only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checks import collapse_check, cross_seed_cka
from .dataset3 import LINEAR_BASELINES, SPANS, readout_features3, readout_target3
from .evaluate import departure_slices, load_preds, positive_control, replicate
from .stats import QUANTILES, classify, normal_cdf, paired_skill, pinball_rows, r2, ridge_fit_cv, ridge_predict, spearman
from .store import TICK

CANDIDATE = "FLOWD"
PER_SEED_ARMS = ("FLOWD", "FLOW", "SCALAR")
NEURAL_ARMS = ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF", "GEOM", "PRICE")
REV_ARMS = ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF")
NI_FORWARD, NI_REVERSE = "LIN_OFI_DEPTH_P", "REV_LIN"
FORWARD_PRIMARY = ("LIN", "FLOW", "DEPTH_SHUF", "SCALAR", "PRICE", "SHUF")
REVERSE_PRIMARY = ("REV_PRICE", "FLOW", "DEPTH_SHUF", "SHUF", "SCALAR")
LEARNED = ("ofi_from_zf", "ad_from_zf", "reverse_head_ofi")       # gating; the z_rev items are reported
# contract v3.2: the trained DEPTH_SHUF arm is reported (with its own not-confidently-worse check); the depth claim is
# gated by the within-model depth swap test (swap_test), which holds the trained model fixed
FORWARD_PRIMARY_V32 = tuple(n for n in FORWARD_PRIMARY if n != "DEPTH_SHUF")
REVERSE_PRIMARY_V32 = tuple(n for n in REVERSE_PRIMARY if n != "DEPTH_SHUF")


def primaries_for(version: str) -> tuple:
    """(forward, reverse) gating superiority controls of a contract version (v3.2 drops the trained DEPTH_SHUF arm)."""
    return (FORWARD_PRIMARY_V32, REVERSE_PRIMARY_V32) if version == "v3.2" else (FORWARD_PRIMARY, REVERSE_PRIMARY)


def swap_test(run_dir, builder, seeds, *, draws: int, arm: str = CANDIDATE, sesoi: float = 0.0) -> dict:
    """Contract v3.2 depth swap test (held-out permutation importance of the book's content): the same trained model
    on the test rows with its real depth and with the donor's depth (another session, same decision minute; the
    DEPTH_SHUF donor rule), forward (pinball of r0_1) and reverse (MSE of the span's targets). Skill = 1 - L(real) /
    L(swapped), day-block bootstrap with seeds resampled. PASS needs, in both directions, the one-sided 5% lower bound
    > 0 and every seed's skill > 0, and the forward point >= ``sesoi`` (a size floor: the swap's SE is small). Per
    half-month window the forward skill is reported. What it measures is RELIANCE on which session's depth the model
    is fed; it cannot by itself separate the book's minute content from a session/regime fingerprint or from the
    penalty of depth inconsistent with the tokens (``swap_diagnostics`` reports both)."""
    rows = builder.tab.rows["test"]
    y, days = rows["r0_sp"][:, 0], np.asarray([str(d) for d in rows["day"]])
    truth = reverse_truth(builder)
    preds = load_preds(run_dir, arm, seeds)
    real = [pinball_rows(p["test_q"], y) for p in preds]
    swap = [pinball_rows(p["test_q_swap"], y) for p in preds]
    rreal = [mse_rows(p["test_rev"], truth) for p in preds]
    rswap = [mse_rows(p["test_rev_swap"], truth) for p in preds]
    out = {"arm": arm, "seeds": list(seeds), "sesoi_forward": float(sesoi)}
    for name, a, b in (("forward", real, swap), ("reverse", rreal, rswap)):
        t = paired_skill(a, b, days, draws=draws)
        ok = bool(np.isfinite(t["lower"]) and t["lower"] > 0 and t["all_seeds_positive"]
                  and (name == "reverse" or t["point"] >= sesoi))
        out[name] = {k: t[k] for k in ("point", "lower", "upper", "se", "per_seed", "all_seeds_positive", "n_days")}
        out[name]["outcome"] = "PASS" if ok else "FAIL"
    out["windows"] = {}
    for k, ds in oot_windows(days):
        m = np.isin(days, list(ds))
        out["windows"][k] = float(1 - sum(x[m].sum() for x in real) / sum(x[m].sum() for x in swap))
    out["outcome"] = "PASS" if out["forward"]["outcome"] == out["reverse"]["outcome"] == "PASS" else "FAIL"
    return out


def swap_diagnostics(run_dir, builder, seeds, *, draws: int) -> dict:
    """Report only, beside the gating swap (review round 3): (a) the SHIFTED swap, the same session's own depth 30
    minutes earlier: a skill near 0 here with a positive donor swap means a session fingerprint, not minute content;
    (b) the mismatch decomposition: FLOW (same seed, no depth module) against FLOWD fed the donor's depth; FLOWD with
    wrong depth worse than FLOW with none is a mismatch penalty, not content."""
    rows = builder.tab.rows["test"]
    y, days = rows["r0_sp"][:, 0], rows["day"]
    preds = load_preds(run_dir, CANDIDATE, seeds)
    real = [pinball_rows(p["test_q"], y) for p in preds]
    out = {}
    if all("test_q_shift" in p for p in preds):
        out["shifted_swap_forward"] = paired_skill(real, [pinball_rows(p["test_q_shift"], y) for p in preds], days,
                                                   draws=draws)
    flow = load_preds(run_dir, "FLOW", seeds)
    out["flow_over_flowd_with_donor_depth"] = paired_skill([pinball_rows(p["test_q"], y) for p in flow],
                                                           [pinball_rows(p["test_q_swap"], y) for p in preds], days,
                                                           draws=draws)
    return out


def trained_depth_shuf(primary: dict) -> dict:
    """Contract v3.2: the trained DEPTH_SHUF arm is reported; FAIL only if FLOWD is confidently worse than it (the
    one-sided 5% upper bound of FLOWD's skill over DEPTH_SHUF below 0, forward or reverse)."""
    out = {}
    for direction, t in primary.items():
        out[direction] = {k: t[k] for k in ("point", "lower", "upper") if k in t}
        out[direction]["confidently_worse"] = bool(not (np.isfinite(t["upper"]) and t["upper"] >= 0))
    out["outcome"] = "FAIL" if any(v["confidently_worse"] for v in out.values()) else "PASS"
    return out
# contract v3.1 (evaluation.learned_it.ad_from_zf = "reported"): ad_from_zf is report-only. Span-1 AD is the hidden
# token's own time-weighted touch sizes, so the item is a near-passthrough (it fails only with a collapsed or
# uninformative z_f, which the collapse check and the smoke gate already stop): not informative as a gate.
LEARNED_V31 = ("ofi_from_zf", "reverse_head_ofi")
LEARNED_ALLOWED = (LEARNED, LEARNED_V31)


def contract_label(contract: dict) -> str:
    """The metrics' contract version: v3 (no model options), v3.1, or v3.2 (named by the contract; v3.2's
    evaluation is v3.1's)."""
    if "options" not in contract.get("model", {}):
        return "v3"
    return "v3.2" if contract.get("name", "").endswith("_v3_2") else "v3.1"


def learned_gating(contract: dict) -> tuple:
    """The gating learned-it items: v3 all three; v3.1 without the vacuous ad_from_zf (anything else refused)."""
    # absent (contract v3): gating, the stricter reading
    mode = contract.get("evaluation", {}).get("learned_it", {}).get("ad_from_zf", "gating")
    if mode == "gating":
        return LEARNED
    if mode == "reported":
        return LEARNED_V31
    raise ValueError(f"evaluation.learned_it.ad_from_zf must be 'gating' or 'reported', not {mode!r}")
SLICE_CONTROL = READOUT_CONTROL = "FLOW"
NI_FRACTION = 0.02
IMPACT_RULE = {"bins": 5, "spearman_min": 0.8, "median_abs_log_ratio_max": float(np.log(2.0))}
HOLM_FAMILY = ("FLOWD_vs_GEOM", "FLOWD_vs_LIND", "dz_FLOWD_vs_FLOW", "span5_FLOWD_vs_LIN",
               "span5_FLOWD_vs_SCALAR", "span5_FLOWD_vs_FLOW")


def secondary_seeds(contract: dict) -> list:
    return list(contract["training"]["fail_fast"]["secondary_seeds"])


def seeds_for3(contract: dict, arm: str) -> list:
    return list(contract["training"]["seeds"]) if arm in PER_SEED_ARMS else secondary_seeds(contract)


def reverse_truth(builder, block: str = "test", span: int = 1) -> np.ndarray:
    rows = builder.tab.rows[block]
    return builder.rev_targets(rows["s"], rows["t"], np.full(len(rows["s"]), span))


def mse_rows(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return ((pred.astype(np.float64) - truth) ** 2).mean(1)


def lin_unit(run_dir: Path) -> dict:
    with np.load(Path(run_dir) / "LIN_seed0" / "pred.npz") as data:
        return {k: data[k] for k in data.files}


def forward_loss(run_dir, builder, arm: str, seed: int, span: int = 1) -> np.ndarray:
    """Per-row pinball of one run (or a linear baseline of the LIN unit) on the test rows at ``span``."""
    y = builder.tab.rows["test"]["r0_sp"][:, SPANS.index(span)]
    sfx = "" if span == 1 else f"_s{span}"
    if arm in LINEAR_BASELINES:
        return pinball_rows(lin_unit(run_dir)[f"{LINEAR_BASELINES[arm]}test_q{sfx}"], y)
    return pinball_rows(load_preds(run_dir, arm, [seed])[0][f"test_q{sfx}"], y)


def reverse_loss(run_dir, builder, arm: str, seed: int, truth: np.ndarray | None = None) -> np.ndarray:
    truth = reverse_truth(builder) if truth is None else truth
    if arm in ("REV_LIN", "REV_PRICE"):
        return mse_rows(lin_unit(run_dir)[f"{arm.lower()}_test"], truth)
    return mse_rows(load_preds(run_dir, arm, [seed])[0]["test_rev"], truth)


def climatology_loss(builder) -> np.ndarray:
    """Pinball of the unconditional training quantiles of r0_1 on the test rows."""
    q = np.quantile(builder.tab.rows["train"]["r0_sp"][:, 0], QUANTILES)
    y = builder.tab.rows["test"]["r0_sp"][:, 0]
    return pinball_rows(np.broadcast_to(q, (len(y), len(q))), y)


def train_mean_reverse_loss(builder, truth: np.ndarray) -> np.ndarray:
    tr = builder.tab.rows["train"]
    mean = builder.rev_targets(tr["s"], tr["t"], np.ones(len(tr["s"]), np.int64)).mean(0)
    return mse_rows(np.broadcast_to(mean, truth.shape), truth)


def classify_ni(test: dict, delta: float, power_min: float = 0.8) -> dict:
    """Non-inferiority at margin delta: PASS iff the one-sided 5% lower bound > -delta. A non-pass is
    INCONCLUSIVE when the test had < power_min power to show non-inferiority at a true skill of 0 and the
    interval still reaches the margin (an upper bound below -delta is FAIL: confidently inferior).
    delta <= 0 (the baseline does not beat its naive reference) is FAIL: nothing to be non-inferior to."""
    finite = all(np.isfinite(test[k]) for k in ("point", "lower", "se")) and np.isfinite(delta)
    if not finite:
        outcome, power = "INVALID", 0.0
    else:
        power = float(normal_cdf(delta / test["se"] - 1.6448536269514722)) if test["se"] > 0 and delta > 0 else 0.0
        if delta <= 0:
            outcome = "FAIL"
        elif test["lower"] > -delta:
            outcome = "PASS"
        elif test["upper"] < -delta:
            outcome = "FAIL"             # confidently inferior: the whole interval is beyond the margin
        else:
            outcome = "INCONCLUSIVE" if power < power_min else "FAIL"
    return {**test, "delta": float(delta), "power_at_zero": power, "outcome": outcome,
            "superior_bonus": bool(finite and test["lower"] > 0)}


def noninferiority(run_dir, builder, contract: dict, seeds) -> dict:
    """Both non-inferiority tests, exactly as the decision uses them (fail-fast calls this too)."""
    ev = contract["evaluation"]
    days, draws, n = builder.tab.rows["test"]["day"], ev["bootstrap_draws"], len(seeds)
    clim = climatology_loss(builder)
    base = forward_loss(run_dir, builder, NI_FORWARD, seeds[0])
    s_b = float(1.0 - base.sum() / clim.sum())
    cand = [forward_loss(run_dir, builder, CANDIDATE, s) for s in seeds]
    fwd = classify_ni(paired_skill(cand, [base] * n, days, draws=draws), NI_FRACTION * s_b, ev["power_min"])
    fwd.update(baseline=NI_FORWARD, baseline_skill_over_reference=s_b,
               formula=f"delta = {NI_FRACTION} x S_b, S_b = 1 - sum L_{NI_FORWARD} / sum L_climatology")
    truth = reverse_truth(builder)
    mean_loss = train_mean_reverse_loss(builder, truth)
    rbase = reverse_loss(run_dir, builder, NI_REVERSE, seeds[0], truth)
    rs_b = float(1.0 - rbase.sum() / mean_loss.sum())
    rcand = [reverse_loss(run_dir, builder, CANDIDATE, s, truth) for s in seeds]
    rev = classify_ni(paired_skill(rcand, [rbase] * n, days, draws=draws), NI_FRACTION * rs_b, ev["power_min"])
    rev.update(baseline=NI_REVERSE, baseline_skill_over_reference=rs_b,
               formula=f"delta = {NI_FRACTION} x S_b, S_b = 1 - sum L_{NI_REVERSE} / sum L_train_mean")
    return {"forward": fwd, "reverse": rev}


def r2_difference(cand: list[np.ndarray], ctrl: np.ndarray, y: np.ndarray, days: np.ndarray, *,
                  draws: int = 2000, seed: int = 0) -> dict:
    """R^2(candidate) - R^2(control) on the same rows; day-block bootstrap with seeds resampled (SSE and SST
    are day-additive). ``cand`` is a list over seeds of predictions."""
    _, codes = np.unique(days, return_inverse=True)
    nd = int(codes.max()) + 1
    bc = lambda w: np.bincount(codes, weights=w, minlength=nd)
    cnt, sy, syy = bc(np.ones_like(y, dtype=float)), bc(y), bc(y * y)
    ec = np.stack([bc((y - p) ** 2) for p in cand])
    ek = bc((y - ctrl) ** 2)
    sst = syy.sum() - sy.sum() ** 2 / cnt.sum()
    per_seed = (ek.sum() - ec.sum(1)) / sst
    rng = np.random.default_rng(seed)
    stats = np.empty(draws)
    for b in range(draws):
        d = rng.integers(0, nd, nd)
        k = rng.integers(0, len(cand), len(cand))
        sst_b = syy[d].sum() - sy[d].sum() ** 2 / cnt[d].sum()
        stats[b] = np.mean((ek[d].sum() - ec[k][:, d].sum(1)) / sst_b)
    return {"point": float(per_seed.mean()), "per_seed": per_seed.tolist(),
            "lower": float(np.quantile(stats, 0.05)), "upper": float(np.quantile(stats, 0.95)),
            "r2_candidate": float(np.mean([1 - e.sum() / sst for e in ec])), "r2_control": float(1 - ek.sum() / sst),
            "all_seeds_positive": bool((per_seed > 0).all()), "n_rows": int(len(y)), "n_days": nd}


def _ridge_from(z_fit, y_fit, z_test):
    return ridge_predict(ridge_fit_cv(z_fit, y_fit), z_test)


def learned_it(run_dir, builder, contract: dict, seeds, draws: int) -> dict:
    """The span's OFI and AD recovered from FLOWD's frozen z (forward and reverse view) vs from Zw(t)."""
    rows, tr = builder.tab.rows["test"], builder.tab.rows["train"]
    ones = lambda n: np.ones(n, np.int64)
    targets = {"ofi": lambda r, i: builder.span_ofi(r["s"][i], r["t"][i], ones(len(i))),
               "ad": lambda r, i: builder.span_ad(r["s"][i], r["t"][i], ones(len(i)))}
    preds = load_preds(run_dir, CANDIDATE, seeds)
    test_idx = np.arange(len(rows["s"]))
    out, reported = {}, {}

    def readout(arm_preds, key, target):
        return [_ridge_from(p[f"fit_{key}"], target(tr, p["fit_index"]), p[f"test_{key}"]) for p in arm_preds]

    def zw_ridge(target, lag):
        fit_idx = preds[0]["fit_index"]      # the control uses the same fit rows (the first seed's)
        return _ridge_from(builder.zw(tr["s"][fit_idx], tr["t"][fit_idx] - lag), target(tr, fit_idx),
                           builder.zw(rows["s"], rows["t"] - lag))

    flow_preds = load_preds(run_dir, "FLOW", seeds) if (Path(run_dir) / "FLOW_seed0").is_dir() else None
    for name, target in targets.items():
        y = target(rows, test_idx)
        test = r2_difference(readout(preds, "zf", target), zw_ridge(target, 0), y, rows["day"], draws=draws)
        test["outcome"] = "PASS" if test["lower"] > 0 else "FAIL"
        test["control"] = "ridge from the price-only Mask embedding Zw(t), same fit rows"
        out[f"{name}_from_zf"] = test
        # reported, not gating: z_rev holds context minutes only (the span is masked), so its fair control is the
        # context-only embedding Zw(t-1); and FLOWD's z_f beside FLOW's z_f (both see the same token channels, so
        # this says whether depth adds to the readout, not whether flow is a passthrough)
        rep = r2_difference(readout(preds, "zr", target), zw_ridge(target, 1), y, rows["day"], draws=draws)
        reported[f"{name}_from_zrev_vs_Zw(t-1)"] = rep
        if flow_preds is not None:
            reported[f"{name}_from_zf_FLOWD_vs_FLOW_zf"] = r2_difference(
                readout(preds, "zf", target), np.mean(readout(flow_preds, "zf", target), 0), y, rows["day"], draws=draws)
    lin = lin_unit(run_dir)
    y = builder.span_ofi(rows["s"], rows["t"], ones(len(rows["s"])))
    unscale = lambda pred: builder.rev_unscale(pred.astype(np.float64), 1)[:, 9]
    test = r2_difference([unscale(p["test_rev"]) for p in preds], unscale(lin["rev_price_test"]), y, rows["day"],
                         draws=draws)
    test["outcome"] = "PASS" if test["lower"] > 0 else "FAIL"
    test["control"] = "REV_PRICE's recovered OFI"
    out["reverse_head_ofi"] = test
    gating = learned_gating(contract)
    for name in set(LEARNED) - set(gating):         # report-only items stay in the metrics, outside the gate
        reported[name] = out[name]
    out["reported"] = reported
    out["gating"] = list(gating)
    return out


def _slope(x, y) -> float:
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / max((x * x).sum(), 1e-12))


def impact_curve(builder, median_pred: np.ndarray, rule=IMPACT_RULE) -> dict:
    """Realized and model impact slopes (ticks per unit OFI) within the fit AD quintiles (the 1/depth curve)."""
    rows, tr = builder.tab.rows["test"], builder.tab.rows["train"]
    ones = lambda r: np.ones(len(r["s"]), np.int64)
    cuts = np.quantile(builder.span_ad(tr["s"], tr["t"], ones(tr)), np.arange(1, rule["bins"]) / rule["bins"])
    ad = builder.span_ad(rows["s"], rows["t"], ones(rows))
    x = builder.span_ofi(rows["s"], rows["t"], ones(rows))
    ticks = rows["sigma_sp"][:, 0] / TICK
    realized, model = rows["r0_sp"][:, 0] * ticks, median_pred * ticks
    b = np.searchsorted(cuts, ad)
    bins = []
    for k in range(rule["bins"]):
        sel = b == k
        bins.append({"bin": k, "n": int(sel.sum()), "mean_ad": float(ad[sel].mean()) if sel.any() else None,
                     "realized_slope": _slope(x[sel], realized[sel]) if sel.sum() > 10 else float("nan"),
                     "model_slope": _slope(x[sel], model[sel]) if sel.sum() > 10 else float("nan")})
    gate = impact_gate(np.asarray([r["realized_slope"] for r in bins]), np.asarray([r["model_slope"] for r in bins]), rule)
    return {"bins": bins, "ad_cutpoints_fit": cuts.tolist(), **gate, "rule": dict(rule)}


def impact_gate(rs: np.ndarray, ms: np.ndarray, rule=IMPACT_RULE) -> dict:
    """PASS iff every bin has both slopes finite and the same sign (ratio > 0), Spearman over the bins >=
    spearman_min and median |log(model / realized)| <= median_abs_log_ratio_max."""
    ok = np.isfinite(rs) & np.isfinite(ms)
    rho = spearman(rs[ok], ms[ok]) if ok.sum() >= 3 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ok, ms / np.where(rs != 0, rs, np.nan), np.nan)
    log_ratio = np.where(np.isfinite(ratio) & (ratio > 0), np.abs(np.log(np.where(ratio > 0, ratio, 1.0))), np.inf)
    med = float(np.median(log_ratio))
    passed = bool(ok.all() and np.isfinite(log_ratio).all() and rho >= rule["spearman_min"]
                  and med <= rule["median_abs_log_ratio_max"])
    return {"spearman": float(rho), "median_abs_log_ratio": med, "all_bins_same_sign": bool(np.isfinite(log_ratio).all()),
            "outcome": "PASS" if passed else "FAIL"}


def _passes(test: dict) -> str:
    return "PASS" if test["lower"] > 0 and test["all_seeds_positive"] else "FAIL"


def readout_losses3(run_dir: Path, arm: str, seeds, builder) -> list[np.ndarray]:
    """S6: ridge r0_1 <- frozen [Zw(t-1), price_1, z_f], fit on the run's fit rows, scored on test rows."""
    rows = builder.tab.rows
    out = []
    for p in load_preds(run_dir, arm, seeds):
        fit_idx = p["fit_index"]
        model = ridge_fit_cv(readout_features3(builder, "train", fit_idx, p["fit_zf"]),
                             readout_target3(builder, "train", fit_idx))
        test_idx = np.arange(len(rows["test"]["s"]))
        pred = ridge_predict(model, readout_features3(builder, "test", test_idx, p["test_zf"]))
        out.append((pred - rows["test"]["r0_sp"][:, 0]) ** 2)
    return out


def fold_metrics3(run_dir: Path, builder, contract: dict) -> dict:
    ev = contract["evaluation"]
    seeds = list(contract["training"]["seeds"])
    n = len(seeds)
    rows = builder.tab.rows["test"]
    y1, days = rows["r0_sp"][:, 0], rows["day"]
    y5 = rows["r0_sp"][:, SPANS.index(5)]
    norm, draws = builder.tab.norm, ev["bootstrap_draws"]
    preds = {arm: load_preds(run_dir, arm, seeds_for3(contract, arm)) for arm in NEURAL_ARMS}
    lin = lin_unit(run_dir)
    loss = {arm: replicate([pinball_rows(p["test_q"], y1) for p in v], n) for arm, v in preds.items()}
    for name, prefix in LINEAR_BASELINES.items():
        if f"{prefix}test_q" in lin:
            loss[name] = [pinball_rows(lin[f"{prefix}test_q"], y1)] * n
    clim = climatology_loss(builder)
    truth = reverse_truth(builder)
    rloss = {arm: replicate([mse_rows(p["test_rev"], truth) for p in preds[arm]], n) for arm in REV_ARMS}
    rloss["REV_LIN"] = [mse_rows(lin["rev_lin_test"], truth)] * n
    rloss["REV_PRICE"] = [mse_rows(lin["rev_price_test"], truth)] * n
    sesoi, pmin = ev["sesoi"], ev["power_min"]
    sk = lambda a, b: paired_skill(a, b, days, draws=draws)
    primary_forward = {name: classify(sk(loss[CANDIDATE], loss[name]), sesoi["forward"][name], pmin)
                       for name in FORWARD_PRIMARY}
    primary_reverse = {name: classify(sk(rloss[CANDIDATE], rloss[name]), sesoi["reverse"][name], pmin)
                       for name in REVERSE_PRIMARY}
    slices = {}
    for name, sel in departure_slices(rows, norm).items():
        k = int(sel.sum())
        if k < ev["min_slice_n"]:
            slices[name] = {"n": k, "outcome": "INSUFFICIENT"}
            continue
        test = paired_skill([x[sel] for x in loss[CANDIDATE]], [x[sel] for x in loss[SLICE_CONTROL]], days[sel],
                            draws=draws)
        slices[name] = {**test, "n": k, "outcome": _passes(test), "realized_share": float(sel.mean())}
    median = np.mean([p["test_q"][:, 6] for p in preds[CANDIDATE]], 0)
    control = positive_control(median, rows["A"], rows["V"], norm, ev["positive_control_spearman"])
    readout = paired_skill(readout_losses3(run_dir, CANDIDATE, seeds, builder),
                           readout_losses3(run_dir, READOUT_CONTROL, seeds, builder), days, draws=draws)
    readout["outcome"] = _passes(readout)
    dz_true = builder.zw(rows["s"], rows["t"]) - builder.zw(rows["s"], rows["t"] - 1)
    dz = {arm: replicate([((p["test_dz"].astype(np.float32) - dz_true) ** 2).sum(1) for p in preds[arm]], n)
          for arm in ("FLOWD", "FLOW")}
    loss5 = {arm: replicate([pinball_rows(p["test_q_s5"], y5) for p in preds[arm]], n) for arm in PER_SEED_ARMS}
    loss5["LIN"] = [pinball_rows(lin["test_q_s5"], y5)] * n
    secondary = {
        "FLOWD_vs_GEOM": sk(loss["FLOWD"], loss["GEOM"]), "FLOWD_vs_LIND": sk(loss["FLOWD"], loss["LIND"]),
        "dz_FLOWD_vs_FLOW": sk(dz["FLOWD"], dz["FLOW"]),
        "span5_FLOWD_vs_LIN": sk(loss5["FLOWD"], loss5["LIN"]),
        "span5_FLOWD_vs_SCALAR": sk(loss5["FLOWD"], loss5["SCALAR"]),
        "span5_FLOWD_vs_FLOW": sk(loss5["FLOWD"], loss5["FLOW"]),
    }
    reference = {f"FLOWD_vs_{name}": sk(loss["FLOWD"], loss[name])
                 for name in ("LIN_OFI", "LIN_OFI_DEPTH", "LIN_OFI_P", "LIN_OFI_DEPTH_P") if name in loss}
    reference["note"] = ("LIN_OFI and LIN_OFI_DEPTH use the paper's OFI (in-span touch price and queue events): "
                         "information FLOWD's forward view does not have (the leak rule removed it), so they are a "
                         "reference ceiling, never in the pass rule")
    reference["skill_over_climatology"] = {name: float(1 - v[0].sum() / clim.sum()) for name, v in loss.items()}
    col = ev["collapse"]
    collapse = [collapse_check(p["test_zf"], rank_min=col["effective_rank_min"], std_min=col["std_min"],
                               std_frac=col["std_frac"]) for p in preds[CANDIDATE]]
    lin_report = json.loads((Path(run_dir) / "LIN_seed0" / "report.json").read_text())
    price_median = np.mean([p["test_q"][:, 6] for p in preds["PRICE"]], 0)
    return {
        "contract_version": contract_label(contract), "seeds": seeds,
        "n_test_rows": int(len(y1)), "n_test_days": int(len(np.unique(days))),
        "zero_move_share_test": float(np.mean(y1 == 0)),
        "lin_converged": lin_report.get("converged"),
        "noninferiority_baseline_converged": lin_report.get("converged_noninferiority_baseline"),
        "lin_fits": lin_report.get("fits"),
        "positive_control": control, "collapse": collapse,
        "noninferiority": noninferiority(run_dir, builder, contract, seeds),
        "primary_forward": primary_forward, "primary_reverse": primary_reverse,
        "departure_slices": slices, "readout_S6": readout,
        "learned_it": learned_it(run_dir, builder, contract, seeds, draws),
        **(v32_depth_items(run_dir, builder, seeds, draws, primary_forward, primary_reverse,
                           sesoi["forward"]["DEPTH_SHUF"]) if contract_label(contract) == "v3.2" else {}),
        "impact": impact_curve(builder, median),
        "impact_control_PRICE": impact_curve(builder, price_median),
        "secondary": secondary, "reference_ceiling": reference,
        "cross_seed_cka": cross_seed_cka([p["test_zf"] for p in preds[CANDIDATE]]),
        "mean_pinball": {arm: float(np.mean([x.mean() for x in v])) for arm, v in loss.items()},
        "mean_reverse_mse": {arm: float(np.mean([x.mean() for x in v])) for arm, v in rloss.items()},
        "r0_r2_median": {arm: float(np.mean([r2(y1, p["test_q"][:, 6]) for p in v])) for arm, v in preds.items()},
    }


def tail_improvement(history: list, max_epochs: int, tail_fraction: float) -> float | None:
    """Relative drop of the running-best validation loss (``val_ssl``, the selection loss) over the run's last
    ``tail_fraction`` of ``max_epochs``: (best over the first ``ceil((1 - tail_fraction) x max_epochs)`` epochs - best
    over all) / |the former|. None when the run is shorter than that or a value is not finite."""
    head = int(np.ceil(round((1.0 - tail_fraction) * max_epochs, 9)))
    vals = [h.get("val_ssl") for h in history]   # the validation loss (review round 3: the balanced metric loosened it)
    if head < 1 or len(vals) <= head or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals):
        return None
    start, end = min(vals[:head]), min(vals)
    return float((start - end) / abs(start)) if start != 0 else None


def truncation_rule(training: dict) -> dict | None:
    """Contract v3.2's "cut short" rule for runs with an LR schedule (``training.truncation_rule``), validated; None for a contract
    without an LR schedule (v3/v3.1: the patience-window rule). A schedule without the rule fails closed."""
    if "lr_schedule" not in training:
        return None
    rule = training.get("truncation_rule")
    if not isinstance(rule, dict):
        raise ValueError("training.truncation_rule is required with an lr_schedule (fail closed)")
    tail, thr = rule.get("tail_fraction"), rule.get("min_relative_improvement")
    for name, v in (("tail_fraction", tail), ("min_relative_improvement", thr)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ValueError(f"training.truncation_rule.{name} {v!r} must be a finite number")
    if not (0 < tail < 1 and thr > 0):
        raise ValueError(f"training.truncation_rule out of range: tail_fraction {tail}, min_relative_improvement {thr}")
    return {"tail_fraction": float(tail), "min_relative_improvement": float(thr)}


def curve_flags(history: list, max_epochs: int, patience: int = 1, truncation: dict | None = None) -> dict:
    """Learning-curve flags from a run's per-epoch ``curves`` (forward pinball at span 1): ``best_at_cap`` (the cap,
    not patience, ended the run, possibly underfit) and ``val_up_train_down`` (after the selected epoch, validation
    rose while training kept falling: the pattern early stopping selects against; reported). Missing curves give None.

    ``best_at_cap`` without ``truncation`` (v3/v3.1, constant LR): the run used every epoch and its best epoch is within
    ``patience`` of the cap. With ``truncation`` (v3.2, scheduled LR; lead 2026-12-18): scheduled runs often peak near the end by
    construction, so truncation means still descending at the end: the run used every epoch AND its running-best
    validation loss fell by more than ``min_relative_improvement`` (relative) over the last ``tail_fraction`` of the
    epochs (:func:`tail_improvement`; a missing value is True, fail closed). ``tail_improvement``, ``epochs_run`` and
    ``stop_reason`` are reported either way."""
    best = [h["epoch"] for h in history if h.get("best")]
    curves = [(h["epoch"], h.get("curves")) for h in history]
    info = {"epochs_run": len(history), "stop_reason": "cap" if len(history) >= max_epochs else "patience",
            "tail_improvement": tail_improvement(history, max_epochs,
                                                 (truncation or {}).get("tail_fraction", 0.2))}
    if not best or any(c is None for _, c in curves):
        return {"best_epoch": best[-1] if best else None, "best_at_cap": None, "val_up_train_down": None} | info
    b = best[-1]
    at = {e: c for e, c in curves}
    after = [e for e, _ in curves if e > b]
    up_down = bool(after) and at[after[-1]]["validation_pinball_s1"] > at[b]["validation_pinball_s1"] \
        and at[after[-1]]["train_pinball_s1"] < at[b]["train_pinball_s1"]
    if truncation is None:
        capped = len(history) >= max_epochs and b > max_epochs - 1 - patience
    else:
        tail = info["tail_improvement"]
        capped = len(history) >= max_epochs and (tail is None or tail > truncation["min_relative_improvement"])
    return {"best_epoch": b, "best_at_cap": bool(capped), "val_up_train_down": bool(up_down)} | info


def generalization(run_dir, builder, arm: str, seed: int, max_epochs: int | None = None, patience: int = 1,
                   truncation: dict | None = None) -> dict:
    """Train vs out-of-time forward pinball of r0_1 at span 1 for one run, beside LIN's on the same rows (report and
    the v3.2 smoke gate). Rows: the run's fixed fit rows (``fit_index``, training block), the validation block (the
    fit data's chronologically last days, after the purge) and the test block (later still). ``underfit``: the run's
    train pinball is above LIN's on the same training rows. ``oot_ratio_over_lin``: (test / train pinball of the run)
    over (test / train pinball of LIN): the run's generalization gap beyond the linear model's (period effects such
    as a calmer test block move both ratios alike)."""
    run_dir = Path(run_dir)
    pred = np.load(run_dir / f"{arm}_seed{seed}" / "pred.npz")
    rows = builder.tab.rows
    fit_index = pred["fit_index"]
    y_tr = rows["train"]["r0_sp"][fit_index, 0]
    lin_params = dict(np.load(run_dir / "LIN_seed0" / "lin_params.npz"))
    from .lin import predict_lin
    lin_tr = predict_lin(lin_params, np.asarray(builder.chunks("train", fit_index, "LIN", spans=1)))
    lin = lin_unit(run_dir)
    out = {"arm": arm, "seed": seed, "n_train_rows": int(len(fit_index))}
    for name, q_tr, q_val, q_te in (("run", pred["fit_q"], pred["validation_q"], pred["test_q"]),
                                    ("LIN", lin_tr, lin["validation_q"], lin["test_q"])):
        out[name] = {"train": float(pinball_rows(q_tr, y_tr).mean()),
                     "validation": float(pinball_rows(q_val, rows["validation"]["r0_sp"][:, 0]).mean()),
                     "test": float(pinball_rows(q_te, rows["test"]["r0_sp"][:, 0]).mean())}
        out[name]["gap_test_minus_train"] = out[name]["test"] - out[name]["train"]
        out[name]["ratio_test_over_train"] = out[name]["test"] / out[name]["train"]
    out["skill_over_lin_on_train"] = 1.0 - out["run"]["train"] / out["LIN"]["train"]
    out["underfit"] = bool(out["run"]["train"] > out["LIN"]["train"])
    out["oot_ratio_over_lin"] = out["run"]["ratio_test_over_train"] / out["LIN"]["ratio_test_over_train"]
    report = run_dir / f"{arm}_seed{seed}" / "report.json"
    if max_epochs is not None and report.is_file():
        history = json.loads(report.read_text()).get("history", [])
        out["curves"] = [{"epoch": h["epoch"], **(h.get("curves") or {})} for h in history]
        out.update(curve_flags(history, max_epochs, patience, truncation))
    return out


SCORECARD_MIN_WINDOW_DAYS = 5
OPEN_END, LAST_START = 150, 420             # decision minute index on the 08:00 ET grid: 10:30 and 15:00 ET


def oot_windows(days: np.ndarray, min_days: int = SCORECARD_MIN_WINDOW_DAYS, period: str = "half") -> list:
    """Out-of-time windows of a test block: calendar half-months (1-15, 16-end), or calendar months with
    ``period="month"``; a window with fewer than ``min_days`` trading days is merged into the previous one (the first
    into the next)."""
    if period not in ("half", "month"):
        raise ValueError(f"window period {period!r}")
    uniq = sorted(set(str(d) for d in days))
    keys = []
    for d in uniq:
        k = d[:7] if period == "month" else f"{d[:7]}-{'a' if int(d[8:10]) <= 15 else 'b'}"
        if not keys or keys[-1][0] != k:
            keys.append([k, []])
        keys[-1][1].append(d)
    merged = []
    for k, ds in keys:
        if merged and len(ds) < min_days:
            merged[-1][1].extend(ds)
            merged[-1][0] = f"{merged[-1][0].split('..')[0]}..{k}"
        else:
            merged.append([k, list(ds)])
    if len(merged) > 1 and len(merged[0][1]) < min_days:
        first = merged.pop(0)
        merged[0] = [f"{first[0]}..{merged[0][0]}", first[1] + merged[0][1]]
    return [(k, set(ds)) for k, ds in merged]


def scorecard(run_dir, builder, pairs: dict, *, draws: int = 1000) -> dict:
    """The generalization scorecard on the test block (out of time): the paired forward skill (pinball, r0_1) of each
    candidate run over each control run, per half-month window (the selection metric is the worst window) and per
    regime slice: causal-sigma terciles (cutpoints from the training rows), time of day (open hour to 10:30, midday,
    last hour from 15:00 ET) and up vs down rows (sign of r0_1; report only). ``pairs``: name -> ((arm, seed), (arm,
    seed)); LIN is ("LIN", 0)."""
    rows = builder.tab.rows["test"]
    days = np.asarray([str(d) for d in rows["day"]])
    sigma, t, y = rows["sigma_sp"][:, 0], rows["t"], rows["r0_sp"][:, 0]
    cuts = np.quantile(builder.tab.rows["train"]["sigma_sp"][:, 0], [1 / 3, 2 / 3])
    slices = {"vol_low": sigma <= cuts[0], "vol_mid": (sigma > cuts[0]) & (sigma <= cuts[1]), "vol_high": sigma > cuts[1],
              "open_hour": t < OPEN_END, "midday": (t >= OPEN_END) & (t < LAST_START), "last_hour": t >= LAST_START,
              "up": y > 0, "down": y < 0}
    windows = oot_windows(days)
    out = {"windows": [k for k, _ in windows], "slice_rows": {k: int(v.sum()) for k, v in slices.items()}, "pairs": {}}
    for name, ((ca, cs), (ka, ks)) in pairs.items():
        lc, lk = forward_loss(run_dir, builder, ca, cs), forward_loss(run_dir, builder, ka, ks)
        whole = paired_skill([lc], [lk], days, draws=draws)
        per_w, ci_w = {}, {}
        for k, ds in windows:
            m = np.isin(days, list(ds))
            per_w[k] = float(1 - lc[m].sum() / lk[m].sum())
            w = paired_skill([lc[m]], [lk[m]], days[m], draws=draws)
            # informative: the 90% interval excludes 0 (an interval wider than the effect is neither pass nor fail)
            ci_w[k] = {"point": per_w[k], "lower": w["lower"], "upper": w["upper"], "n_days": w["n_days"],
                       "n_rows": int(m.sum()), "informative": bool(w["lower"] > 0 or w["upper"] < 0)}
        per_s = {k: float(1 - lc[m].sum() / lk[m].sum()) for k, m in slices.items() if m.any()}
        regime = {k: v for k, v in per_s.items() if k not in ("up", "down")}
        out["pairs"][name] = {"all": {k: whole[k] for k in ("point", "lower", "upper")}, "windows": per_w,
                              "window_ci": ci_w, "worst_window": min(per_w.values()),
                              # a NaN interval propagates (min() would drop it): the gate then fails closed
                              "worst_window_upper": float(np.min([v["upper"] for v in ci_w.values()])),
                              "mean_window": float(np.mean(list(per_w.values()))),
                              "losing_windows": sorted(k for k, v in ci_w.items() if v["upper"] < 0),
                              "slices": per_s,
                              "worst_regime_slice": min(regime.values())}
    return out



def v32_depth_items(run_dir, builder, seeds, draws, primary_forward, primary_reverse, sesoi: float) -> dict:
    """Contract v3.2 metrics: the gating depth swap test over every FLOWD seed (with the forward size floor), the
    trained DEPTH_SHUF arm's report, and the reported diagnostics: the shifted swap, the mismatch decomposition and
    the DEPTH_SHUF-trained model fed real depth (a pipeline check). A missing input raises (fail closed)."""
    return {"depth_swap": swap_test(run_dir, builder, seeds, draws=draws, sesoi=sesoi),
            "depth_shuf_trained": trained_depth_shuf({"forward": primary_forward["DEPTH_SHUF"],
                                                      "reverse": primary_reverse["DEPTH_SHUF"]}),
            "swap_diagnostics": swap_diagnostics(run_dir, builder, seeds, draws=draws),
            "depth_shuf_fed_real_depth": swap_test(run_dir, builder, [0], draws=draws, arm="DEPTH_SHUF")}



def reverse_windows(run_dir, builder, arm: str, seed: int, control: str = "REV_LIN") -> dict:
    """The reverse view's skill of a run over a closed-form reverse baseline (MSE of the span's targets) per half-month
    window of the test block (windows of at least 5 sessions, ``oot_windows``): per window, the worst and the mean."""
    rows = builder.tab.rows["test"]
    days = np.asarray([str(d) for d in rows["day"]])
    truth = reverse_truth(builder)
    lc, lk = reverse_loss(run_dir, builder, arm, seed, truth), reverse_loss(run_dir, builder, control, 0, truth)
    per = {}
    for k, ds in oot_windows(days):
        m = np.isin(days, list(ds))
        per[k] = float(1 - lc[m].sum() / lk[m].sum())
    return {"windows": per, "worst": float(np.min(list(per.values()))), "mean": float(np.mean(list(per.values()))),
            "all": float(1 - lc.sum() / lk.sum())}



def regime_slices(rows: dict, train_sigma: np.ndarray) -> dict:
    """The scorecard's regime slices of a test block: causal-sigma terciles (cutpoints from the training rows), open
    hour / midday / last hour (ET), and up / down rows (sign of r0_1)."""
    sigma, tt, y = rows["sigma_sp"][:, 0], rows["t"], rows["r0_sp"][:, 0]
    cuts = np.quantile(train_sigma, [1 / 3, 2 / 3])
    return {"vol_low": sigma <= cuts[0], "vol_mid": (sigma > cuts[0]) & (sigma <= cuts[1]), "vol_high": sigma > cuts[1],
            "open_hour": tt < OPEN_END, "midday": (tt >= OPEN_END) & (tt < LAST_START), "last_hour": tt >= LAST_START,
            "up": y > 0, "down": y < 0}


MIN_SLICE_SHARE = 0.10


def direction_card(lc: np.ndarray, lk: np.ndarray, builder, period: str = "month") -> dict:
    """One direction's relative skill (1 - sum L_run / sum L_control) on the test block: overall, per calendar window
    (``period``; windows of at least 5 sessions) and per regime slice (``regime_slices``); worst and mean of each."""
    rows = builder.tab.rows["test"]
    days = np.asarray([str(d) for d in rows["day"]])
    sk = lambda m: float(1 - lc[m].sum() / lk[m].sum())
    windows = {k: sk(np.isin(days, list(ds))) for k, ds in oot_windows(days, period=period)}
    # a slice under MIN_SLICE_SHARE of the block's rows is reported but kept out of the worst-slice statistics (noise)
    all_slices = {k: (sk(m), int(m.sum())) for k, m in regime_slices(rows, builder.tab.rows["train"]["sigma_sp"][:, 0]).items()
                  if m.any()}
    slices = {k: v for k, (v, n) in all_slices.items() if n >= MIN_SLICE_SHARE * len(lc)}
    worst2 = lambda d: float(np.mean(sorted(d.values())[:2]))         # the mean of the two worst (one if only one)
    return {"all": sk(np.ones(len(lc), bool)), "windows": windows, "worst_window": float(min(windows.values())),
            "worst2_window": worst2(windows), "mean_window": float(np.mean(list(windows.values()))), "slices": slices,
            "slice_rows": {k: n for k, (_, n) in all_slices.items()},
            "all_slices": {k: v for k, (v, _) in all_slices.items()},
            "worst_slice": float(min(slices.values())), "worst2_slice": worst2(slices)}
