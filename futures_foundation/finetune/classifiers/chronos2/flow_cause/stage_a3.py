"""Stage A hooks for contract v3 (flow + depth <-> price at 1 minute, both directions)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import dataset3 as ds3
from . import fail_fast3
from .evaluate3 import fold_metrics3, forward_loss, noninferiority, reverse_loss
from .stats import paired_skill, power_at

ARMS = ds3.ARMS3


def depth_for(runner, contract) -> dict:
    """Depth arrays of the usable sessions (the corpus's order), loaded once per process."""
    usable = runner.sessions(contract)["usable"]
    key = tuple(usable)
    cached = getattr(runner, "_depth3", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from . import ofi as fc_ofi
    cache = runner.ensure_depth(contract)
    runner.log(f"depth: loading {len(usable)} sessions from {cache}")
    depth = ds3.load_depth_arrays(cache, usable)
    ofi_cache = runner.ensure_ofi(contract)
    runner.log(f"ofi: loading {len(usable)} sessions from {ofi_cache}")
    depth.update(fc_ofi.load_ofi(ofi_cache, usable))      # baselines and targets only, never inputs
    runner._depth3 = (key, depth)
    return depth


def fold_builder3(runner, contract: dict, fold_id: str, override: dict | None = None):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import contract as fc_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import folds as fc_folds
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import normalize as fc_norm
    corpus = runner.corpus
    sess = runner.sessions(contract)
    record = override or fc_contract.fold_record(contract, fold_id)
    split = fc_folds.make_fold(record, sess["calendar"], set(sess["usable"]),
                               purge=contract["splits"]["purge_trading_days"],
                               val_fraction=contract["training"]["val_fraction"])
    emb, emb_valid = runner.ensure_price_cache(contract)
    depth = depth_for(runner, contract)
    rows, donors = ds3.build_rows3(corpus, depth, split, emb_valid=emb_valid, l2_gap_days=set(sess["l2_gaps"]),
                                   eval_stride=contract["splits"]["eval_stride_minutes"])
    dim = contract["features"]["whiten_dim"]
    whitening = fc_norm.fit_whitening_rows(emb, rows["train"]["s"], rows["train"]["t"] - 1 - ds3.ANCHOR0, dim)
    zw = np.zeros((corpus.n, emb.shape[1], dim), np.float32)
    for lo in range(0, corpus.n, 64):
        zw[lo:lo + 64] = fc_norm.apply_whitening(np.asarray(emb[lo:lo + 64], np.float32), whitening)
    options = contract["model"].get("options")          # contract v3.1 only; v3 has none (unchanged)
    if options is not None:
        from .model3 import check_model_options
        options = check_model_options(options)
    builder = ds3.fit_fold3(corpus, depth, rows, donors, corpus.index_of(split.train), str(fold_id), zw,
                            options=options)
    tab = builder.tab
    tab.export_tables = {"mu": whitening["mu"], "W": whitening["W"],
                         "depth_bin_scale": np.asarray(tab.depth_scale["bin"]),
                         "depth_rel_scale": np.asarray(tab.depth_scale["rel"]),
                         "depth_touch_scale": np.asarray(tab.depth_scale["touch"]),
                         "rev_mean": np.asarray(tab.rev_stats["mean"]), "rev_std": np.asarray(tab.rev_stats["std"])}
    gaps = set(sess["l2_gaps"])
    if builder.linear_delta:
        tab.export_tables["delta_scale"] = np.asarray([tab.delta_scale])
    info = {"fold": str(fold_id), "contract_version": "v3" if options is None else "v3.1",
            "split": {k: len(getattr(split, k)) for k in ("train", "validation", "test")},
            "l2_gap_sessions_excluded": {k: len([d for d in getattr(split, k) if d in gaps])
                                         for k in ("train", "validation", "test")},
            "purged": list(split.purged),
            "rows": {k: (ds3.describe_rows3(v) if v else None) for k, v in rows.items()},
            # every fitted quantity of the fold (v2 normalizer + depth scales + reverse/LIN scales): the run identity
            "normalizer_sha256": tab.fitted_sha256(), "v2_normalizer_sha256": tab.norm.sha256(),
            "whitening_explained": whitening["explained"], "whitening_sha256": fc_norm.whitening_sha(whitening),
            "train_sessions_sha256": tab.norm.train_sessions_sha256,
            "depth_cache": (runner.done("depth_cache") or {}).get("identity"),
            "ofi_cache": (runner.done("ofi_cache") or {}).get("identity"),
            "test_first": split.test[0] if split.test else None, "test_last": split.test[-1] if split.test else None,
            "train_first": split.train[0] if split.train else None, "train_last": split.train[-1] if split.train else None,
            "fold_record": record}
    return builder, split, info, tab.norm


def baseline_scores(fold_dir, builder) -> dict:
    """The bar before training: each linear baseline's R^2 (median) and mean pinball on r0_1, and REV_LIN /
    REV_PRICE R^2 per reverse target, on the (inner-split) test rows. Fitted on training rows only."""
    from .dataset3 import LINEAR_BASELINES, REV_TARGETS
    from .evaluate3 import climatology_loss, lin_unit, reverse_truth
    from .stats import pinball_rows, r2
    lin = lin_unit(fold_dir)
    y = builder.tab.rows["test"]["r0_sp"][:, 0]
    clim = climatology_loss(builder)
    out = {"climatology_pinball": float(clim.mean())}
    for name, prefix in LINEAR_BASELINES.items():
        key = f"{prefix}test_q"
        if key in lin:
            loss = pinball_rows(lin[key], y)
            out[name] = {"r2_median": r2(y, lin[key][:, 6]), "pinball": float(loss.mean()),
                         "skill_over_climatology": float(1 - loss.sum() / clim.sum())}
    truth = reverse_truth(builder)
    for name in ("REV_LIN", "REV_PRICE"):
        pred = lin[f"{name.lower()}_test"]
        out[name] = {tgt: r2(truth[:, j], pred[:, j]) for j, tgt in enumerate(REV_TARGETS)}
    return out


class StageA3Hooks:
    arms = ARMS
    power_arms = ("LIN", "FLOWD", "FLOW", "SCALAR")
    timing_arm = "FLOWD"
    lin_arm, scalar_arm = "LIN", "SCALAR"
    flow_arms = ds3.F_ARMS3
    layer2 = {"candidate": "FLOWD", "controls": ("FLOW", "SCALAR", "DEPTH_SHUF", "SHUF"), "reference": "GEOM"}
    fail_fast = fail_fast3
    contract_version = "v3"
    eval_views = 2

    @property
    def trainer(self):
        from functools import partial
        from .train import train_arm
        from .train3 import StageA3Family
        return partial(train_arm, family=StageA3Family)

    @staticmethod
    def primary_loss(fold_dir, builder, arm, seed):
        return forward_loss(fold_dir, builder, arm, seed)

    @staticmethod
    def reverse_loss(fold_dir, builder, arm, seed):
        return reverse_loss(fold_dir, builder, arm, seed)

    @staticmethod
    def noninferiority(fold_dir, builder, contract, seeds):
        return noninferiority(fold_dir, builder, contract, seeds)

    @staticmethod
    def candidate_z(fold_dir, arm, seed):
        from .evaluate import load_preds
        return load_preds(fold_dir, arm, [seed])[0]["test_zf"]

    @staticmethod
    def departure_slices(builder):
        from .evaluate import departure_slices
        return departure_slices(builder.tab.rows["test"], builder.tab.norm)

    @staticmethod
    def family():
        from .train3 import StageA3Family
        return StageA3Family

    @staticmethod
    def smoke_extra(builder, contract) -> dict:
        """Fold-0 preflight: zero-move share (tick discreteness at 1 minute), dZ variance at span 1, row counts.
        The span weights ride in the frozen budget (they are part of every run's identity)."""
        rows, zw = builder.tab.rows["train"], builder.tab.zw
        z0 = zw[rows["s"], rows["t"] - 1 - ds3.ANCHOR0]
        dz = zw[rows["s"], rows["t"] - ds3.ANCHOR0] - z0
        ratio = float(dz.var(0).sum() / max(z0.var(0).sum(), 1e-12))
        return {"dz_var_ratio_span1": ratio, "dz_informative": ratio >= contract["evaluation"]["dz_var_min"],
                "zero_move_share_train": ds3.zero_move_share(rows),
                "rows": {k: (ds3.describe_rows3(v) if v else None) for k, v in builder.tab.rows.items()},
                "span_weights": dict(contract["training"]["span_weights"])}

    @staticmethod
    def extra_run_seconds(builder, contract, infer_per_row: float) -> float:
        """End-of-run passes per run: validation (span 1, forward), test at spans 1 and 5 with both views
        (2x), and the readout fit rows; added to the smoke's per-run estimate and its budget gate."""
        rows = builder.tab.rows
        n_val = len(rows["validation"]["s"]) if rows.get("validation") else 0
        n_test = len(rows["test"]["s"]) if rows.get("test") else 0
        return float((n_val + 2 * 2 * n_test + contract["training"]["readout_rows"]) * infer_per_row)

    @staticmethod
    def requires(runner) -> None:
        return None

    @staticmethod
    def builder(runner, contract, fold_id, override):
        return fold_builder3(runner, contract, fold_id, override)

    @staticmethod
    def deterministic(arm: str) -> bool:
        return arm == "LIN"

    @staticmethod
    def warm(runner, contract, fold_id, arm, seed):
        return None

    @staticmethod
    def budget(smoke: dict) -> dict:
        budget = dict(smoke["budget"])
        budget["span_weights"] = dict(smoke["span_weights"])
        return budget

    @staticmethod
    def power(fold_dir: Path, builder, contract) -> dict:
        rows = builder.tab.rows["test"]
        days = rows["day"]
        ev = contract["evaluation"]
        tests = {}
        flowd = forward_loss(fold_dir, builder, "FLOWD", 0)
        for name in ("LIN", "SCALAR", "FLOW"):
            t = paired_skill([flowd], [forward_loss(fold_dir, builder, name, 0)], days, draws=ev["bootstrap_draws"])
            sesoi = ev["sesoi"]["forward"][name]
            tests[name] = {"point": t["point"], "se": t["se"], "sesoi": sesoi,
                           "power": power_at(sesoi, t["se"]), "n_days": t["n_days"]}
        rev = reverse_loss(fold_dir, builder, "FLOWD", 0)
        t = paired_skill([rev], [reverse_loss(fold_dir, builder, "REV_PRICE", 0)], days, draws=ev["bootstrap_draws"])
        tests["REV_PRICE"] = {"point": t["point"], "se": t["se"], "sesoi": ev["sesoi"]["reverse"]["REV_PRICE"],
                              "power": power_at(ev["sesoi"]["reverse"]["REV_PRICE"], t["se"]), "n_days": t["n_days"]}
        col = ev["collapse"]
        from .checks import collapse_check
        from .evaluate import load_preds
        collapse = collapse_check(load_preds(fold_dir, "FLOWD", [0])[0]["test_zf"], rank_min=col["effective_rank_min"],
                                  std_min=col["std_min"], std_frac=col["std_frac"])
        ni = noninferiority(fold_dir, builder, contract, [0])
        return {"tests": tests, "noninferiority_seed0": {d: {k: v[k] for k in ("point", "lower", "se", "delta",
                                                                                   "power_at_zero", "outcome")}
                                                          for d, v in ni.items()},
                "collapse_FLOWD_seed0": collapse,
                "baselines": baseline_scores(fold_dir, builder),
                "zero_move_share_inner_test": ds3.zero_move_share(rows),
                "note": "seed 0 only, span 1; seed variance enters the fold tests, not this estimate"}

    @staticmethod
    def metrics(fold_dir, builder, contract):
        return fold_metrics3(fold_dir, builder, contract)

    @staticmethod
    def decide(metrics, reports):
        from .decision3 import stage_a3_fold
        return stage_a3_fold(metrics, reports)

    @staticmethod
    def report(runner, fold_dir, builder, contract, metrics, decision, split):
        from . import report3
        return report3.build_report(fold_dir, builder, contract, metrics, decision)

    @staticmethod
    def markdown(stage, fold_id, metrics, decision, report):
        from . import report3
        return report3.markdown_fold3(stage, fold_id, metrics, decision, report)

    @staticmethod
    def encoder_factory(runner, contract):
        from .model3 import FlowEncoder3
        return lambda: FlowEncoder3(runner.backbone_factory(contract)(), use_depth=True)

    @staticmethod
    def export_config(contract) -> dict:
        return {"contract_version": "v3", "encoder_class": "flow_cause.model3.FlowEncoder3(use_depth=True)",
                "token_types": ["context", "hidden", "aggregate", "masked"],
                "depth_inputs": {"bins": list(ds3.BIN_CHANNELS), "rel": list(ds3.REL_CHANNELS),
                                 "touch_series": list(ds3.TOUCH_CHANNELS),
                                 "hidden_minutes_keep": list(ds3.HIDDEN_DEPTH_KEPT),
                                 "hidden_minutes_rule": ds3.GATE_RESULT,
                                 "scale": "log1p / per-channel train std (tables.npz depth_*_scale); observed mask raw"},
                "z_price_w_anchor": "Zw(t-s) with s the span (1 at inference); the reverse head reads Zw(t)",
                "reverse_head": {"targets": list(ds3.REV_TARGETS), "standardization": "tables.npz rev_mean/rev_std per span"},
                "ofi": "OFI/AD (ofi.py) are reverse targets and baselines only, never encoder inputs"}


def smoke_gate_reasons(contract: dict, power: dict) -> list[str]:
    """Contract v3.1 pre-fold gate on the fold_0inner smoke (fold-0 fit data only): STOP before any fold if FLOWD
    seed 0's forward skill over LIN (point) is below 0 or its z collapsed (effective rank below the contract's
    ``effective_rank_min``, or the std rule). Fails closed: a missing, malformed or non-finite value is a STOP."""
    try:
        rule = contract["decision"]["smoke_gate"]
        if rule.get("enabled") is not True:
            return ["smoke gate: decision.smoke_gate.enabled must be exactly true under contract v3.1 (fail closed)"]
        rank_min = float(contract["evaluation"]["collapse"]["effective_rank_min"])
        point = float(power["tests"]["LIN"]["point"])
        col = power["collapse_FLOWD_seed0"]
        rank, ok = float(col["effective_rank"]), col["ok"]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return [f"smoke gate: required value missing or malformed ({error!r}): fail closed"]
    reasons = []
    if not (np.isfinite(point) and point >= 0):
        reasons.append(f"smoke gate: FLOWD seed 0 explains less of r0_1 than LIN on fold_0inner (skill {point:.4f} < 0)")
    if not (np.isfinite(rank) and rank >= rank_min and ok is True):
        reasons.append(f"smoke gate: FLOWD seed 0 z collapsed on fold_0inner (effective rank {rank:.1f}, minimum "
                       f"{rank_min:g}; std rule ok={ok})")
    return reasons


class StageA31Hooks(StageA3Hooks):
    """Contract v3.1: v3 plus contract-driven model options (``model.options``, required) and the pre-fold
    smoke gate (``decision.smoke_gate``, required)."""
    contract_version = "v3.1"

    @staticmethod
    def builder(runner, contract, fold_id, override):
        if "options" not in contract["model"] or "smoke_gate" not in contract["decision"]:
            raise RuntimeError("contract v3.1 needs model.options and decision.smoke_gate (fail closed)")
        return fold_builder3(runner, contract, fold_id, override)

    @staticmethod
    def smoke_gate(contract, power) -> list[str]:
        return smoke_gate_reasons(contract, power)

    @staticmethod
    def encoder_factory(runner, contract):
        from .dataset3 import TOKEN_DIM
        from .model3 import FlowEncoder3, check_model_options
        opts = check_model_options(contract["model"]["options"])
        dim = TOKEN_DIM + (1 if opts["token_linear_delta"] else 0)
        return lambda: FlowEncoder3(runner.backbone_factory(contract)(), use_depth=True, token_dim=dim)

    @staticmethod
    def export_config(contract) -> dict:
        out = StageA3Hooks.export_config(contract)
        out["contract_version"] = "v3.1"
        out["model_options"] = dict(contract["model"]["options"])
        if contract["model"]["options"]["token_linear_delta"]:
            out["token_linear_delta"] = ("one extra token channel before the hidden/auction flags: per-minute "
                                         "(bv - sv) / N_slot divided by tables.npz delta_scale (fold-train std)")
        return out
