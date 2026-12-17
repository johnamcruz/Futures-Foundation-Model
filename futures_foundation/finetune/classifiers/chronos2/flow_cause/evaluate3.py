"""Contract v3 fold metrics for the predeclared pass rule, both directions (torch-free).

Span 1 is the headline and the pass rule; span 5 is a secondary. Forward: relative pinball skill of FLOWD on
r0_1 over LIN, SCALAR, FLOW and DEPTH_SHUF. Reverse: relative MSE skill of FLOWD's reverse head on the span's
9 standardized flow and depth totals over REV_LIN and REV_PRICE. Departure slices (span-1 inputs, fit
cutpoints) and the S6 readout compare FLOWD with FLOW. Nothing here uses a realized-response slice.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checks import collapse_check, cross_seed_cka
from .dataset3 import SPANS, readout_features3, readout_target3
from .evaluate import departure_slices, load_preds, positive_control, replicate
from .stats import classify, paired_skill, pinball_rows, r2, ridge_fit_cv, ridge_predict

CANDIDATE = "FLOWD"
PER_SEED_ARMS = ("FLOWD", "FLOW", "SCALAR")
NEURAL_ARMS = ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF", "GEOM", "PRICE")
FORWARD_PRIMARY = ("LIN", "SCALAR", "FLOW", "DEPTH_SHUF")
REVERSE_PRIMARY = ("REV_LIN", "REV_PRICE")
SLICE_CONTROL = "FLOW"
READOUT_CONTROL = "FLOW"
HOLM_FAMILY = ("FLOWD_vs_SHUF", "FLOWD_vs_GEOM", "FLOWD_vs_PRICE", "FLOWD_vs_LIND", "dz_FLOWD_vs_FLOW",
               "reverse_FLOWD_vs_FLOW", "span5_FLOWD_vs_LIN", "span5_FLOWD_vs_SCALAR", "span5_FLOWD_vs_FLOW")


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
    """Per-row pinball of one run (or the LIN / LIND unit) on the test rows at ``span``."""
    y = builder.tab.rows["test"]["r0_sp"][:, SPANS.index(span)]
    sfx = "" if span == 1 else f"_s{span}"
    if arm in ("LIN", "LIND"):
        return pinball_rows(lin_unit(run_dir)[f"{'lind_' if arm == 'LIND' else ''}test_q{sfx}"], y)
    return pinball_rows(load_preds(run_dir, arm, [seed])[0][f"test_q{sfx}"], y)


def reverse_loss(run_dir, builder, arm: str, seed: int, truth: np.ndarray | None = None) -> np.ndarray:
    """Per-row reverse MSE (span 1) of a flow-encoder run or of REV_LIN / REV_PRICE."""
    truth = reverse_truth(builder) if truth is None else truth
    if arm in ("REV_LIN", "REV_PRICE"):
        return mse_rows(lin_unit(run_dir)[f"{arm.lower()}_test"], truth)
    return mse_rows(load_preds(run_dir, arm, [seed])[0]["test_rev"], truth)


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


def _passes(test: dict) -> str:
    return "PASS" if test["lower"] > 0 and test["all_seeds_positive"] else "FAIL"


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
    loss["LIN"] = [pinball_rows(lin["test_q"], y1)] * n
    loss["LIND"] = [pinball_rows(lin["lind_test_q"], y1)] * n
    truth = reverse_truth(builder)
    rloss = {arm: replicate([mse_rows(p["test_rev"], truth) for p in preds[arm]], n)
             for arm in ("FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF")}
    rloss["REV_LIN"] = [mse_rows(lin["rev_lin_test"], truth)] * n
    rloss["REV_PRICE"] = [mse_rows(lin["rev_price_test"], truth)] * n
    sesoi, pmin = ev["sesoi"], ev["power_min"]
    primary_forward = {name: classify(paired_skill(loss[CANDIDATE], loss[name], days, draws=draws), sesoi[name], pmin)
                       for name in FORWARD_PRIMARY}
    primary_reverse = {name: classify(paired_skill(rloss[CANDIDATE], rloss[name], days, draws=draws), sesoi[name], pmin)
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
          for arm in ("FLOWD", "FLOW", "GEOM", "PRICE")}
    loss5 = {arm: replicate([pinball_rows(p["test_q_s5"], y5) for p in preds[arm]], n)
             for arm in ("FLOWD", "FLOW", "SCALAR")}
    loss5["LIN"] = [pinball_rows(lin["test_q_s5"], y5)] * n
    sk = lambda a, b: paired_skill(a, b, days, draws=draws)
    secondary = {
        "FLOWD_vs_SHUF": sk(loss["FLOWD"], loss["SHUF"]), "FLOWD_vs_GEOM": sk(loss["FLOWD"], loss["GEOM"]),
        "FLOWD_vs_PRICE": sk(loss["FLOWD"], loss["PRICE"]), "FLOWD_vs_LIND": sk(loss["FLOWD"], loss["LIND"]),
        "dz_FLOWD_vs_FLOW": sk(dz["FLOWD"], dz["FLOW"]), "reverse_FLOWD_vs_FLOW": sk(rloss["FLOWD"], rloss["FLOW"]),
        "span5_FLOWD_vs_LIN": sk(loss5["FLOWD"], loss5["LIN"]), "span5_FLOWD_vs_SCALAR": sk(loss5["FLOWD"], loss5["SCALAR"]),
        "span5_FLOWD_vs_FLOW": sk(loss5["FLOWD"], loss5["FLOW"]),
    }
    col = ev["collapse"]
    collapse = [collapse_check(p["test_zf"], rank_min=col["effective_rank_min"], std_min=col["std_min"],
                               std_frac=col["std_frac"]) for p in preds[CANDIDATE]]
    lin_report = json.loads((Path(run_dir) / "LIN_seed0" / "report.json").read_text())
    return {
        "contract_version": "v3", "seeds": seeds,
        "n_test_rows": int(len(y1)), "n_test_days": int(len(np.unique(days))),
        "zero_move_share_test": float(np.mean(y1 == 0)),
        "lin_converged": lin_report.get("converged"), "lin_fits": lin_report.get("fits"),
        "positive_control": control, "collapse": collapse,
        "primary_forward": primary_forward, "primary_reverse": primary_reverse,
        "departure_slices": slices, "readout_S6": readout, "secondary": secondary,
        "reported": {
            "FLOW_vs_LIN": sk(loss["FLOW"], loss["LIN"]), "FLOW_vs_SCALAR": sk(loss["FLOW"], loss["SCALAR"]),
            "reverse_FLOW_vs_REV_LIN": sk(rloss["FLOW"], rloss["REV_LIN"]),
            "reverse_FLOWD_vs_DEPTH_SHUF": sk(rloss["FLOWD"], rloss["DEPTH_SHUF"]),
            "GEOM_vs_PRICE": sk(loss["GEOM"], loss["PRICE"]),
        },
        "positive_control_reported_for_controls": {
            arm: positive_control(np.mean([p["test_q"][:, 6] for p in preds[arm]], 0), rows["A"], rows["V"], norm,
                                  ev["positive_control_spearman"]) for arm in ("FLOW", "GEOM", "DEPTH_SHUF")},
        "cross_seed_cka": cross_seed_cka([p["test_zf"] for p in preds[CANDIDATE]]),
        "mean_pinball": {arm: float(np.mean([x.mean() for x in v])) for arm, v in loss.items()},
        "mean_reverse_mse": {arm: float(np.mean([x.mean() for x in v])) for arm, v in rloss.items()},
        "r0_r2_median": {arm: float(np.mean([r2(y1, p["test_q"][:, 6]) for p in v])) for arm, v in preds.items()},
    }
