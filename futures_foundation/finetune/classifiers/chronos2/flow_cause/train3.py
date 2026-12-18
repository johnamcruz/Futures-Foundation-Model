"""Contract v3 training family for the generic seeded, resumable loop of :mod:`.train` (torch).

What differs from v2: each training row draws its span from the contract's categorical (seeded by
(seed, epoch, step), so runs reproduce); every flow-encoder step runs both views (forward: r0 pinball + dZ
MSE + VICReg; reverse: the span's 9 standardized flow and depth totals, MSE, weight ``reverse``); the
selection loss is that same objective at span 1 (validation rows, both views); the S6 readout reads r0_1
from frozen ``[Zw(t-1), price_1, z_f]``. The deterministic LIN unit fits LIN and LIND (pinball, spans 1
and 5) and the closed-form reverse baselines REV_LIN and REV_PRICE (ridge, fold CV) on training rows only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .dataset3 import F_ARMS3, LINEAR_BASELINES, SPANS, readout_features3, readout_target3
from .lin import fit_lin, predict_lin
from .model3 import build_model3, loss_terms3
from .stats import ridge_fit_cv, ridge_predict
from .train import _atomic_json, _atomic_npz, subset, to_device

EVAL_SPANS = (1, 5)          # span 1: headline and pass rule; span 5: secondary (report)


def draw_spans(n: int, *, seed: int, epoch: int, step: int, weights: dict) -> np.ndarray:
    """Per-row training spans from the contract's categorical, reproducible from (seed, epoch, step)."""
    spans = np.asarray([int(k) for k in weights])
    p = np.asarray([float(v) for v in weights.values()])
    if not set(spans.tolist()) <= set(SPANS) or not np.isclose(p.sum(), 1.0):
        raise ValueError(f"span weights {weights} must be over {SPANS} and sum to 1")
    return np.random.default_rng([seed, epoch, step, 3]).choice(spans, size=n, p=p)


@torch.no_grad()
def infer3(model, builder, block: str, index: np.ndarray, arm: str, device: str, *, span: int = 1,
           batch: int = 512, want_rev: bool = True) -> dict:
    model.eval()
    out = {"q": [], "dz": [], "zf": [], "rev": [], "zr": []}
    both = want_rev and model.encoder is not None
    for lo in range(0, len(index), batch):
        b = to_device(builder.batch(block, index[lo:lo + batch], arm, spans=span, reverse=both), device)
        if both:
            q, dz, zf, rev, zr = model.both(b, return_zr=True)
            out["rev"].append(rev.float().cpu().numpy())
            out["zr"].append(zr.float().cpu().numpy())
        else:
            q, dz, zf = model(b)
        out["q"].append(q.float().cpu().numpy())
        out["dz"].append(dz.float().cpu().numpy())
        if zf is not None:
            out["zf"].append(zf.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


class StageA3Family:
    lin_arm = "LIN"
    occlusion_arm = None

    @staticmethod
    def build(arm, backbone_factory, device, options=None):
        return build_model3(arm, backbone_factory, device, options)

    @staticmethod
    def terms(model, batch, weights, *, train: bool):
        if model.encoder is not None and "tok_r" in batch:
            q, dz, zf, rev = model.both(batch)
        else:
            (q, dz, zf), rev = model(batch), None
        return loss_terms3(q, dz, zf, rev, batch, weights, train=train)

    @staticmethod
    def train_batch(builder, index, arm, *, seed, epoch, step, budget):
        spans = draw_spans(len(index), seed=seed, epoch=epoch, step=step, weights=budget["span_weights"])
        return builder.batch("train", index, arm, spans=spans)

    readout_features = staticmethod(readout_features3)
    readout_target = staticmethod(readout_target3)

    @staticmethod
    def fit_lin(builder, out_dir, seed, budget, identity):
        return fit_lin_unit(builder, Path(out_dir), seed, budget, identity)

    @staticmethod
    def predict_and_save(model, builder, out_dir, arm, device, fit_idx, family):
        arrays = {}
        rows = builder.tab.rows
        if rows.get("validation") is not None:
            idx = np.arange(len(rows["validation"]["s"]))
            arrays["validation_q"] = infer3(model, builder, "validation", idx, arm, device, want_rev=False)["q"]
        if rows.get("test") is not None:
            idx = np.arange(len(rows["test"]["s"]))
            for span in EVAL_SPANS:
                out = infer3(model, builder, "test", idx, arm, device, span=span)
                sfx = "" if span == 1 else f"_s{span}"
                arrays[f"test_q{sfx}"] = out["q"]
                if span == 1:
                    arrays["test_dz"] = out["dz"].astype(np.float16)
                    if "zf" in out:
                        arrays["test_zf"] = out["zf"]
                    if "zr" in out:
                        arrays["test_zr"] = out["zr"]          # reverse-view z: the "learned it" check
                if "rev" in out:
                    arrays[f"test_rev{sfx}"] = out["rev"]
        if model.encoder is not None:
            fit = infer3(model, builder, "train", fit_idx, arm, device, want_rev=True)
            arrays["fit_zf"], arrays["fit_index"] = fit["zf"], fit_idx
            if getattr(family, "save_fit_q", False):     # v3.2: span-1 quantiles on the fit rows (train vs out of time)
                arrays["fit_q"] = fit["q"]
            if "zr" in fit:
                arrays["fit_zr"] = fit["zr"]
        _atomic_npz(Path(out_dir) / "pred.npz", **arrays)


def fit_lin_unit(builder, out_dir: Path, seed: int, budget: dict, identity: str) -> dict:
    """Every linear baseline (LIN, LIND, LIN_OFI, LIN_OFI_DEPTH, LIN_OFI_P, LIN_OFI_DEPTH_P) at spans 1 and 5
    and the reverse baselines REV_LIN and REV_PRICE at spans 1 and 5: deterministic, training rows only."""
    rows = builder.tab.rows
    tr = rows["train"]
    index = np.arange(0, len(tr["s"]), budget.get("lin_train_stride", 1))
    arrays, fits = {}, {}
    for name, prefix in LINEAR_BASELINES.items():
        if name not in builder.tab.lin_stats:
            continue
        for span in EVAL_SPANS:
            k = SPANS.index(span)
            x = builder.chunks("train", index, name, spans=span)
            params = fit_lin(x, tr["r0_sp"][index, k], seed=0)          # rows are chronological
            sfx = "" if span == 1 else f"_s{span}"
            for block in ("validation", "test"):
                if rows.get(block) is None:
                    continue
                idx = np.arange(len(rows[block]["s"]))
                arrays[f"{prefix}{block}_q{sfx}"] = predict_lin(params, builder.chunks(block, idx, name, spans=span))
            fits[f"{name}_s{span}"] = {"converged": bool(params["converged"]), "epochs": params["epochs"],
                                       "heldout_pinball": params["heldout_pinball"]}
            if name == "LIN" and span == 1:
                np.savez(out_dir / "lin_params.npz", weight=params["weight"], bias=params["bias"])
    ridx = subset(len(tr["s"]), budget.get("rev_ridge_rows", 200_000), 13)
    test = rows.get("test")
    for span in EVAL_SPANS:
        spans_tr = np.full(len(ridx), span)
        y = builder.rev_targets(tr["s"][ridx], tr["t"][ridx], spans_tr)
        sig_tr = tr["sigma_sp"][ridx, SPANS.index(span)]
        feats = {"rev_lin": lambda s, t, sp, sg: builder.rev_lin_features(s, t, sp, sg),
                 "rev_price": lambda s, t, sp, sg: builder.rev_price_features(s, t, sp)}
        sfx = "" if span == 1 else f"_s{span}"
        for name, feat in feats.items():
            model = ridge_fit_cv(feat(tr["s"][ridx], tr["t"][ridx], spans_tr, sig_tr), y)
            fits[f"{name.upper()}_s{span}"] = {"lambda": float(model["lam"])}
            if test is not None:
                sp = np.full(len(test["s"]), span)
                pred = np.concatenate([
                    ridge_predict(model, feat(test["s"][lo:lo + 8192], test["t"][lo:lo + 8192], sp[lo:lo + 8192],
                                              test["sigma_sp"][lo:lo + 8192, SPANS.index(span)]))
                    for lo in range(0, len(test["s"]), 8192)])
                arrays[f"{name}_test{sfx}"] = pred.astype(np.float32)
    _atomic_npz(out_dir / "pred.npz", **arrays)
    summary = {"arm": "LIN", "seed": seed, "identity": identity, "deterministic": True,
               "converged": fits["LIN_s1"]["converged"], "fits": fits,
               "converged_noninferiority_baseline": fits.get("LIN_OFI_DEPTH_P_s1", {}).get("converged"),
               "note": "converged = LIN at span 1; converged_noninferiority_baseline = LIN_OFI_DEPTH_P at span 1 "
                       "(both gate: the decision STOPs unless each is exactly True); the rest are reported in fits"}
    _atomic_json(out_dir / "report.json", summary)
    _atomic_json(out_dir / "done.json", summary)
    return summary


class StageA32Family(StageA3Family):
    """Contract v3.2: v3.1's family plus the generalization diagnostics (report only, never selection): per-epoch
    learning curves and the fit rows' span-1 quantiles in pred.npz; and the depth swap test's predictions: a depth
    arm's trained model on the test rows with the OTHER depth source (FLOWD: the donor's depth, the DEPTH_SHUF batch;
    DEPTH_SHUF: its own session's real depth), forward and reverse (``test_q_swap``, ``test_rev_swap``). v3 and v3.1
    runs keep StageA3Family unchanged."""
    save_fit_q = True
    SWAP_OF = {"FLOWD": "DEPTH_SHUF", "DEPTH_SHUF": "FLOWD"}
    SHIFT_MINUTES = 30        # the shifted swap: own session, 30 minutes earlier (causal; t - 64 - 30 >= 0 from 09:35)

    @staticmethod
    def predict_and_save(model, builder, out_dir, arm, device, fit_idx, family):
        StageA3Family.predict_and_save(model, builder, out_dir, arm, device, fit_idx, family)
        if arm in StageA32Family.SWAP_OF and builder.tab.rows.get("test") is not None:
            idx = np.arange(len(builder.tab.rows["test"]["s"]))
            out = infer3(model, builder, "test", idx, StageA32Family.SWAP_OF[arm], device, span=1)
            path = Path(out_dir) / "pred.npz"
            with np.load(path) as data:
                arrays = {k: data[k] for k in data.files}
            arrays["test_q_swap"], arrays["test_rev_swap"] = out["q"], out["rev"]
            if arm == "FLOWD":       # the shifted swap (reported): the same session's depth SHIFT_MINUTES earlier
                builder.depth_shift = StageA32Family.SHIFT_MINUTES
                try:
                    shifted = infer3(model, builder, "test", idx, "FLOWD", device, span=1)
                finally:
                    builder.depth_shift = 0
                arrays["test_q_shift"], arrays["test_rev_shift"] = shifted["q"], shifted["rev"]
            _atomic_npz(path, **arrays)

    @staticmethod
    @torch.no_grad()
    def epoch_curves(model, builder, arm, device, train_idx, val_idx) -> dict:
        """Learning curves: mean forward pinball of r0_1 at span 1, eval mode, on a fixed subset of training rows
        and on the validation rows (the fit data's chronologically last block)."""
        from .stats import pinball_rows
        out = {}
        for block, idx in (("train", train_idx), ("validation", val_idx)):
            res = infer3(model, builder, block, idx, arm, device, want_rev=model.encoder is not None)
            out[f"{block}_pinball_s1"] = float(pinball_rows(res["q"], builder.tab.rows[block]["r0_sp"][idx, 0]).mean())
            if "rev" in res:                  # the reverse view's loss too (the sweep's pruning proxy uses both)
                rows = builder.tab.rows[block]
                truth = builder.rev_targets(rows["s"][idx], rows["t"][idx], np.ones(len(idx), np.int64))
                out[f"{block}_reverse_s1"] = float(((res["rev"] - truth) ** 2).mean())
        return out


def is_flow_arm(arm: str) -> bool:
    return arm in F_ARMS3
