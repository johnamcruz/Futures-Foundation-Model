"""Stage A fold metrics for the predeclared pass rule (torch-free).

Inputs are the saved predictions of every arm and seed on the fold's test
rows. Everything here is self-supervised: losses on r0 and dZ0, the ridge
readout of r0 from frozen z_f, and slices defined on **inputs** only (the
hidden window's signed aggression A and volume, fit-fold cutpoints). No
realized-response slice or hand-defined state is computed here; those are in
:mod:`.report`, written only after the decision.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checks import collapse_check, cross_seed_cka
from .stats import (
    classify, paired_skill, pinball_rows, r2, ridge_fit_cv, ridge_predict, spearman,
)


def departure_slices(rows: dict, norm) -> dict:
    """N3 departure slices, inputs only (fit-fold cutpoints)."""
    abs_a = np.abs(rows["A"])
    return {"strong_effort_top_decile": abs_a > norm.cut_abs_a[-1],
            "weak_effort_bottom_tercile": abs_a <= norm.cut_abs_a_terciles[0]}


def secondary_seeds(contract: dict) -> list:
    """Seeds the secondary arms train on: all seeds (v1) or ``fail_fast.secondary_seeds`` (v2)."""
    ff = contract["training"].get("fail_fast")
    return list(ff["secondary_seeds"]) if ff else list(contract["training"]["seeds"])


def seeds_for(contract: dict, arm: str, primary_arms) -> list:
    return list(contract["training"]["seeds"]) if arm in primary_arms else secondary_seeds(contract)


def replicate(per_seed: list, n: int) -> list:
    """Pair a single-seed control with every candidate seed (as the deterministic LIN is paired)."""
    if len(per_seed) == n:
        return per_seed
    if len(per_seed) == 1:
        return per_seed * n
    raise ValueError(f"cannot pair {len(per_seed)} control seeds with {n} candidate seeds")


def load_preds(run_dir: Path, arm: str, seeds) -> list[dict]:
    out = []
    for seed in seeds:
        with np.load(Path(run_dir) / f"{arm}_seed{seed}" / "pred.npz") as data:
            out.append({k: data[k] for k in data.files})
    return out


def _losses(preds, y):
    return [pinball_rows(p["test_q"], y) for p in preds]


def positive_control(median_pred: np.ndarray, a: np.ndarray, volume: np.ndarray, norm,
                     spearman_min: float) -> dict:
    """FLOW's predicted median r0 monotone in deciles of A within volume terciles."""
    deciles = np.searchsorted(np.asarray(norm.cut_a), a)
    terciles = np.searchsorted(np.asarray(norm.cut_volume_terciles), volume)
    result = {"terciles": []}
    ok = True
    for k in range(3):
        sel = terciles == k
        means, shares = [], []
        for d in range(10):
            cell = sel & (deciles == d)
            shares.append(float(cell.mean()))
            means.append(float(median_pred[cell].mean()) if cell.any() else np.nan)
        valid = np.isfinite(means)
        rho = spearman(np.arange(10)[valid], np.asarray(means)[valid]) if valid.sum() >= 5 else 0.0
        ok &= rho >= spearman_min
        result["terciles"].append({"spearman": rho, "decile_mean_pred": means,
                                   "realized_share": shares, "n": int(sel.sum())})
    result["ok"] = bool(ok)
    return result


def readout_losses(run_dir: Path, arm: str, seeds, builder) -> list[np.ndarray]:
    """S6: ridge r0 <- frozen [Z, price, z_f], fit on fit rows, squared error on test rows."""
    from .train import readout_features
    rows = builder.tab.rows
    out = []
    for p in load_preds(run_dir, arm, seeds):
        fit_idx = p["fit_index"]
        model = ridge_fit_cv(readout_features(builder, "train", fit_idx, p["fit_zf"]),
                          rows["train"]["r0"][fit_idx])
        test_idx = np.arange(len(rows["test"]["s"]))
        pred = ridge_predict(model, readout_features(builder, "test", test_idx, p["test_zf"]))
        out.append((pred - rows["test"]["r0"]) ** 2)
    return out


def dz_losses(preds, dz_true) -> list[np.ndarray]:
    return [((p["test_dz"].astype(np.float32) - dz_true) ** 2).sum(1) for p in preds]


def matched_pairs(builder, pred_flow, pred_ctrl, cfg: dict, seed: int = 0) -> dict:
    """S7 (report-level secondary): pairs with matched context and LIN inputs, different footprint.

    Compared FLOW vs SCALAR (Review 2 minor 5). Pairs: different days, +-30 min,
    Z cosine in the top 0.1% of random pairs, sigma within 10%, same decile of
    sum delta and sum volume (fit cutpoints), geometry within 2 ticks.
    """
    rows = builder.tab.rows["test"]
    rng = np.random.default_rng(seed)
    n = len(rows["s"])
    z = builder.zw(rows["s"], rows["t"] - 5)
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    i = rng.integers(0, n, cfg.get("pair_draws", 400_000))
    j = rng.integers(0, n, len(i))
    cos = (zn[i] * zn[j]).sum(1)
    threshold = np.quantile(cos, 0.999)
    norm = builder.tab.norm
    dec_a = np.searchsorted(norm.cut_a, rows["A"])
    dec_v = np.searchsorted(np.quantile(builder.tab.rows["train"]["V"], np.arange(1, 10) / 10), rows["V"])
    price = builder.price(rows["s"], rows["t"], rows["sigma"])
    geom = price[:, 1:3] * np.asarray(norm.price_scale["std"])[1:3]
    keep = ((rows["day"][i] != rows["day"][j]) & (np.abs(rows["t"][i] - rows["t"][j]) <= 30)
            & (cos >= threshold) & (np.abs(rows["sigma"][i] / rows["sigma"][j] - 1) <= 0.1)
            & (dec_a[i] == dec_a[j]) & (dec_v[i] == dec_v[j])
            & (np.abs(geom[i] - geom[j]) <= 2.5).all(1))
    i, j = i[keep], j[keep]
    if len(i) < 30:
        return {"n_pairs": int(len(i)), "status": "insufficient"}
    dy = rows["r0"][i] - rows["r0"][j]
    out = {"n_pairs": int(len(i))}
    for name, preds in (("FLOW", pred_flow), ("CTRL", pred_ctrl)):
        out[name] = float(np.mean([np.corrcoef(p["test_q"][i, 6] - p["test_q"][j, 6], dy)[0, 1]
                                   for p in preds]))
    out["difference"] = out["FLOW"] - out["CTRL"]
    return out


def primary_and_slices(loss_flow: list, loss_lin: list, loss_scalar: list, days, rows: dict, norm, ev: dict):
    """The pass rule's primary tests (FLOW over LIN and over SCALAR) and N3 departure slices
    (FLOW over SCALAR), from per-seed per-row losses on the test rows (torch-free)."""
    draws = ev["bootstrap_draws"]
    primary = {name: classify(paired_skill(loss_flow, ctrl, days, draws=draws), ev["sesoi"][name], ev["power_min"])
               for name, ctrl in (("LIN", loss_lin), ("SCALAR", loss_scalar))}
    slices = {}
    for name, sel in departure_slices(rows, norm).items():
        n = int(sel.sum())
        if n < ev["min_slice_n"]:
            slices[name] = {"n": n, "outcome": "INSUFFICIENT"}
            continue
        test = paired_skill([x[sel] for x in loss_flow], [x[sel] for x in loss_scalar], days[sel], draws=draws)
        slices[name] = {**test, "n": n,
                        "outcome": "PASS" if test["lower"] > 0 and test["all_seeds_positive"] else "FAIL",
                        "realized_share": float(sel.mean())}
    return primary, slices


def fold_metrics(run_dir: Path, builder, contract: dict) -> dict:
    ev = contract["evaluation"]
    seeds = contract["training"]["seeds"]
    rows = builder.tab.rows["test"]
    y, days = rows["r0"], rows["day"]
    norm = builder.tab.norm
    preds = {arm: load_preds(run_dir, arm, seeds_for(contract, arm, ("FLOW", "SCALAR"))) for arm in
             ("FLOW", "SCALAR", "PROXY", "SHUF", "PRICE", "GEOM", "ORACLE")}
    lin = load_preds(run_dir, "LIN", [0])[0]
    loss = {arm: replicate(_losses(p, y), len(seeds)) for arm, p in preds.items()}
    loss["LIN"] = [pinball_rows(lin["test_q"], y)] * len(seeds)
    draws = ev["bootstrap_draws"]
    primary, slices = primary_and_slices(loss["FLOW"], loss["LIN"], loss["SCALAR"], days, rows, norm, ev)
    median_flow = np.mean([p["test_q"][:, 6] for p in preds["FLOW"]], 0)
    control = positive_control(median_flow, rows["A"], rows["V"], norm, ev["positive_control_spearman"])
    readout = paired_skill(readout_losses(run_dir, "FLOW", seeds, builder),
                           readout_losses(run_dir, "SCALAR", seeds, builder), days, draws=draws)
    readout["outcome"] = "PASS" if readout["lower"] > 0 and readout["all_seeds_positive"] else "FAIL"
    dz_true = builder.zw(rows["s"], rows["t"]) - builder.zw(rows["s"], rows["t"] - 5)
    dz = {arm: replicate(dz_losses(preds[arm], dz_true), len(seeds)) for arm in ("FLOW", "SCALAR", "ORACLE", "PRICE")}
    s5_ctrl = _lin_dz_losses(builder, dz_true)
    secondary = {
        "S1_vs_PROXY": paired_skill(loss["FLOW"], loss["PROXY"], days, draws=draws),
        "S2_vs_SHUF": paired_skill(loss["FLOW"], loss["SHUF"], days, draws=draws),
        "S3_vs_PRICE": paired_skill(loss["FLOW"], loss["PRICE"], days, draws=draws),
        "S4_dz_vs_SCALAR": paired_skill(dz["FLOW"], dz["SCALAR"], days, draws=draws),
        "S5_dz_vs_LINinputs": paired_skill(dz["FLOW"], [s5_ctrl] * len(seeds), days, draws=draws),
    }
    reported = {"GEOM_vs_PRICE": paired_skill(loss["GEOM"], loss["PRICE"], days, draws=draws),
                "FLOW_vs_GEOM": paired_skill(loss["FLOW"], loss["GEOM"], days, draws=draws)}
    sse_total = ((dz_true - dz_true.mean(0)) ** 2).sum()
    dz_r2 = {arm: float(np.mean([1 - x.sum() / sse_total for x in v])) for arm, v in dz.items()}
    dz_r2["oracle_fraction_FLOW"] = dz_r2["FLOW"] / dz_r2["ORACLE"] if dz_r2["ORACLE"] > 0 else None
    pairs = matched_pairs(builder, preds["FLOW"], preds["SCALAR"], ev)
    collapse = [collapse_check(p["test_zf"], rank_min=ev["collapse"]["effective_rank_min"],
                               std_min=ev["collapse"]["std_min"], std_frac=ev["collapse"]["std_frac"])
                for p in preds["FLOW"]]
    lin_report = json.loads((Path(run_dir) / "LIN_seed0" / "report.json").read_text())
    controls_pc = {arm: positive_control(np.mean([p["test_q"][:, 6] for p in preds[arm]], 0), rows["A"], rows["V"],
                                         norm, ev["positive_control_spearman"]) for arm in ("GEOM", "SHUF")}
    return {
        "n_test_rows": int(len(y)), "n_test_days": int(len(np.unique(days))),
        "lin_converged": bool(lin_report.get("converged", False)),
        "positive_control_reported_for_controls": controls_pc,
        "primary": primary, "positive_control": control, "departure_slices": slices,
        "readout_S6": readout, "secondary": secondary, "secondary_reported": reported,
        "dz_r2": dz_r2, "S7_matched_pairs": pairs, "collapse": collapse,
        "cross_seed_cka": cross_seed_cka([p["test_zf"] for p in preds["FLOW"]]),
        "mean_pinball": {arm: float(np.mean([x.mean() for x in v])) for arm, v in loss.items()},
        "r0_r2_median": {arm: float(np.mean([r2(y, p["test_q"][:, 6]) for p in v]))
                         for arm, v in preds.items()},
    }


def _lin_dz_losses(builder, dz_true) -> np.ndarray:
    """S5 control: ridge of dZ0 on LIN's inputs, fit on train rows."""
    rows = builder.tab.rows
    idx = np.arange(0, len(rows["train"]["s"]), 5)
    x = np.concatenate([builder.batch("train", idx[lo:lo + 8192], "LIN")["lin"] for lo in range(0, len(idx), 8192)])
    st = rows["train"]
    target = builder.zw(st["s"][idx], st["t"][idx]) - builder.zw(st["s"][idx], st["t"][idx] - 5)
    model = ridge_fit_cv(x, target)
    ti = np.arange(len(rows["test"]["s"]))
    xt = np.concatenate([builder.batch("test", ti[lo:lo + 8192], "LIN")["lin"] for lo in range(0, len(ti), 8192)])
    return ((ridge_predict(model, xt) - dz_true) ** 2).sum(1)
