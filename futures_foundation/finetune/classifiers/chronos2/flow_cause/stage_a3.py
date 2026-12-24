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
    from .evaluate3 import contract_label
    info = {"fold": str(fold_id), "contract_version": contract_label(contract),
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
        from .model3 import FlowEncoder3, check_model_options, depth_touch_channels
        opts = check_model_options(contract["model"]["options"])
        dim = TOKEN_DIM + (1 if opts["token_linear_delta"] else 0)
        return lambda: FlowEncoder3(runner.backbone_factory(contract)(), use_depth=True, token_dim=dim,
                                    touch_channels=depth_touch_channels(opts), dropout=float(opts.get("dropout", 0.0)),
                                    depth_width=float(opts.get("depth_width", 1.0)))

    @staticmethod
    def export_config(contract) -> dict:
        out = StageA3Hooks.export_config(contract)
        out["contract_version"] = "v3.1"
        out["model_options"] = dict(contract["model"]["options"])
        if contract["model"]["options"]["token_linear_delta"]:
            out["token_linear_delta"] = ("one extra token channel before the hidden/auction flags: per-minute "
                                         "(bv - sv) / N_slot divided by tables.npz delta_scale (fold-train std)")
        return out


def _number(value) -> float:
    """A real, finite number (not a bool, a string or None): anything else raises (the gate fails closed)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{value!r} is not a number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{value!r} is not finite")
    return value


def smoke_gate_reasons_v32(contract: dict, power: dict) -> list[str]:
    """Contract v3.2 pre-fold gate on foldA_inner (fold A's fit data only; its out-of-time block is the last
    ``inner_test_trading_days`` of the fit window, after the inner fit, its validation tail and the purge): v3.1's
    items (FLOWD s0 below LIN, z collapse) plus STOP if
    - the depth swap test fails on FLOWD s0 (the same trained model with the donor's depth explains no less, forward
      or reverse: one-sided 5% lower bound of the skill not above 0); the trained DEPTH_SHUF arm is reported (training
      variance between separately trained arms, about 0.02, exceeds the effect; H0 in the docs);
    - FLOWD s0 loses to LIN in an out-of-time half-month window: that window's 90% interval is wholly below 0 (an
      informative loss; a window whose interval spans 0 is uninformative, neither pass nor fail; the worst window's
      point, the selection metric, is logged);
    - FLOWD s0 is underfit: its forward pinball on its training rows is above LIN's on the same rows, or its best
      epoch is the cap (stopped by the clock, not by patience);
    - FLOWD s0 is overfit: its out-of-time / train pinball ratio over LIN's exceeds ``max_oot_ratio_over_lin``,
      unless ``oot_ratio_gating`` is exactly false (owner 2026-12-21: then the ratio is recorded, never a STOP).
    Fails closed: a missing, malformed (bool, string, None) or non-finite value, or a gate key not exactly set, is
    a STOP."""
    reasons = smoke_gate_reasons(contract, power)
    try:
        rule = contract["decision"]["smoke_gate"]
        if rule.get("depth_shuf") is not True:
            return reasons + ["smoke gate: decision.smoke_gate.depth_shuf must be exactly true under contract v3.2 "
                              "(fail closed)"]
        gating = rule.get("oot_ratio_gating", True)     # owner 2026-12-21: false = the ratio is recorded, not a STOP
        if not isinstance(gating, bool):
            raise TypeError(f"oot_ratio_gating {gating!r} must be exactly true or false")
        max_ratio = _number(rule["max_oot_ratio_over_lin"])
        if max_ratio < 1.0:
            raise ValueError(f"max_oot_ratio_over_lin {max_ratio!r} must be >= 1")
        _number(power["tests"]["LIN"]["point"])                       # v3.1's items, typed strictly here too
        _number(power["collapse_FLOWD_seed0"]["effective_rank"])
        if not isinstance(power["collapse_FLOWD_seed0"]["ok"], bool):
            raise TypeError("collapse ok flag must be a bool")
        swap = {d: (_number(power["depth_swap"][d]["point"]), _number(power["depth_swap"][d]["lower"]))
                for d in ("forward", "reverse")}
        floor = _number(contract["evaluation"]["sesoi"]["forward"]["DEPTH_SHUF"])
        worst = {"LIN": _number(power["scorecard"]["pairs"]["LIN"]["worst_window_upper"])}
        gen = power["generalization_FLOWD_seed0"]
        underfit, at_cap, ratio = gen["underfit"], gen["best_at_cap"], _number(gen["oot_ratio_over_lin"])
        if ratio <= 0:
            raise ValueError(f"oot_ratio_over_lin {ratio} must be positive (pinball ratios)")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return reasons + [f"smoke gate: a v3.2 value is missing or malformed ({error!r}): fail closed"]
    for d, (point, lower) in swap.items():
        if not (point > 0 and lower > 0 and (d == "reverse" or point >= floor)):
            reasons.append(f"smoke gate: depth swap {d} on foldA_inner: FLOWD seed 0 with the donor's depth explains no "
                           f"less (skill {point:.4f}, lower bound {lower:.4f}): the book's content is not read")
    for c, w in worst.items():
        if w < 0:
            reasons.append(f"smoke gate: FLOWD seed 0 loses to {c} in an out-of-time window (its 90% upper bound "
                           f"{w:.4f} < 0)")
    if underfit is not False:
        reasons.append(f"smoke gate: FLOWD seed 0 is underfit (train pinball above LIN's on the same rows; flag {underfit!r})")
    if at_cap is not False:
        reasons.append(f"smoke gate: FLOWD seed 0 was cut short at the cap (still improving at the end, training.truncation_rule; "
                       f"underfit by the clock; flag {at_cap!r})")
    if gating and ratio > max_ratio:
        reasons.append(f"smoke gate: FLOWD seed 0 out-of-time / train pinball over LIN's is {ratio:.4f} > "
                       f"{max_ratio:g} (overfit)")
    return reasons


def fold_plan_v32(contract: dict) -> tuple:
    """Contract v3.2 walk-forward: (gating folds in order, reported folds). Gating folds are exactly A (test 2023)
    then B (test 2024), each fitting on at least ``splits.min_gating_fit_calendar_days`` (about two years); fold 0
    (test 2022, about one year of fit) is always a reported, non-gating "data-starved" diagnostic, run after them.
    Fold C (2025) is the single look, run separately. Fails closed on any other structure."""
    from datetime import date
    from . import contract as fc_contract
    folds = contract["splits"]["folds"]
    gating = tuple(f["id"] for f in folds if f.get("role") == "dev_gating")
    reported = tuple(f["id"] for f in folds if f.get("role") == "dev_reported")
    if gating != ("A", "B") or reported != ("0",):
        raise RuntimeError(f"contract v3.2 needs gating folds exactly A, B and reported fold 0 (got {gating}, "
                           f"{reported}): fail closed")
    floor = contract["splits"]["min_gating_fit_calendar_days"]
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < 700:
        raise RuntimeError(f"splits.min_gating_fit_calendar_days {floor!r} must be an int >= 700 (fail closed)")
    recs = [fc_contract.fold_record(contract, fid) for fid in gating]
    for prev, nxt in zip(recs, recs[1:]):           # expanding windows: A tests before B's fit ends, never overlapping
        if not (prev["fit_end"] < prev["test_start"] <= prev["test_end"] <= nxt["fit_end"] < nxt["test_start"]):
            raise RuntimeError(f"gating folds must be ordered walk-forward windows (got {prev} then {nxt}): fail closed")
    for fid in gating:
        rec = fc_contract.fold_record(contract, fid)
        span = (date.fromisoformat(rec["fit_end"]) - date.fromisoformat(rec["fit_start"])).days
        if span < floor:
            raise RuntimeError(f"gating fold {fid} fits {rec['fit_start']}..{rec['fit_end']} ({span} days) < {floor}: "
                               "every gating fold trains on at least about two years (fail closed)")
    return gating, reported


def inner_split_v32(contract: dict, calendar) -> dict:
    """Contract v3.2 smoke split: inside the FIRST gating fold's fit window (fit data only; ``smoke_gate.inner_fold``
    must name it), the last ``smoke_gate.inner_test_trading_days`` trading days are the out-of-time block (make_fold
    purges its first days and the fit's last days; the fit's own validation tail precedes the purge). Fails closed
    on a malformed key or any other fold."""
    from . import contract as fc_contract
    rule = contract["decision"]["smoke_gate"]
    fold, n = rule["inner_fold"], rule["inner_test_trading_days"]
    if not isinstance(fold, str) or isinstance(n, bool) or not isinstance(n, int) or n < 20:
        raise ValueError(f"smoke_gate inner_fold {fold!r} / inner_test_trading_days {n!r} malformed (fail closed)")
    first = fold_plan_v32(contract)[0][0]
    if fold != first:
        raise ValueError(f"smoke_gate.inner_fold {fold!r} must be the first gating fold {first!r} (its test year and "
                         "every later one stay unseen): fail closed")
    record = fc_contract.fold_record(contract, fold)
    fit_days = [d for d in sorted(calendar) if record["fit_start"] <= d <= record["fit_end"]]
    if len(fit_days) < 3 * n:
        raise ValueError(f"fold {fold} fit window has {len(fit_days)} days, too few for a {n}-day inner test")
    test = fit_days[-n:]
    return {"id": f"{fold}inner", "outer_fold": fold, "fit_start": record["fit_start"], "fit_end": fit_days[-n - 1],
            "test_start": test[0], "test_end": record["fit_end"]}


CURVE_ROWS_V32 = 4000         # train.CURVE_ROWS: the fixed training rows of the per-epoch learning curves


def fold_budget_v32(budget: dict, n_train_rows: int, contract: dict) -> dict:
    """Contract v3.2 budget scaled to data: an epoch covers ``training.epoch_rows_fraction`` of the fold's training
    rows (within ``steps_per_epoch_bounds``), so the larger folds are not cut short; ``max_epochs`` and ``patience``
    stay the contract's (patience decides). The run's upper bound (every epoch at the smoke's measured step and
    evaluation times) must fit 1.5 x ``budget_hours_per_run``, the smoke's own rule, else the fold refuses before
    training. Fails closed on a malformed key or a budget without the smoke's timings."""
    tr = contract["training"]
    from .stability import check_stability
    check_stability(budget)              # the schedule, EMA and min-epochs settings ride in the frozen budget (fail closed)
    frac = tr["epoch_rows_fraction"]
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac <= 1:
        raise ValueError(f"training.epoch_rows_fraction {frac!r} must be in (0, 1]")
    cap_hours = _number(tr["budget_hours_per_run"])
    if cap_hours <= 0:
        raise ValueError(f"training.budget_hours_per_run {cap_hours} must be positive")
    lo, hi = tr["steps_per_epoch_bounds"]
    steps = int(min(max(int(np.ceil(n_train_rows * frac / budget["batch_size"])), lo), hi))
    if budget.get("quick") is True:                 # a --quick proof-of-pipeline run keeps its tiny budget
        steps = int(budget["steps_per_epoch"])
    curve_s = (CURVE_ROWS_V32 + budget["val_rows"]) * _number(budget["inference_seconds_per_row"])
    hours = (budget["max_epochs"] * (steps * _number(budget["seconds_per_step"])
                                     + _number(budget["eval_seconds_per_epoch"]) + curve_s)
             + _number(budget["end_of_run_seconds"])) / 3600
    if hours > 1.5 * cap_hours:
        raise RuntimeError(f"fold budget: {steps} steps x {budget['max_epochs']} epochs is up to {hours:.2f} h per run "
                           f"> 1.5 x {tr['budget_hours_per_run']} h (fail closed)")
    out = dict(budget)
    out["steps_per_epoch"], out["train_rows"], out["hours_upper"] = steps, int(n_train_rows), round(hours, 3)
    return out


CORPUS_START_SLACK_DAYS = 10


def check_corpus_start(contract: dict, usable) -> None:
    """The two-year floor is about the data actually loaded, not only the contract's dates: the first usable session
    must fall within ``CORPUS_START_SLACK_DAYS`` calendar days of ``splits.fit_start`` (a data dir that starts later,
    e.g. the pre-extension corpus at 2021-05-03, is refused). Fails closed."""
    from datetime import date
    start = contract["splits"]["fit_start"]
    usable = sorted(usable)
    if not usable:
        raise RuntimeError("no usable session (fail closed)")
    gap = (date.fromisoformat(usable[0]) - date.fromisoformat(start)).days
    if gap > CORPUS_START_SLACK_DAYS:
        raise RuntimeError(f"the corpus starts {usable[0]}, {gap} days after splits.fit_start {start}: the gating folds "
                           "would fit less than the contract states (pass the extended data dir; fail closed)")


class StageA32Hooks(StageA31Hooks):
    """Contract v3.2: v3.1 plus the walk-forward fold plan (A, B gating; 0 reported), the rows-scaled budget and the
    generalization smoke gate on foldA_inner. The smoke also trains DEPTH_SHUF seed 0 (right after FLOWD, the gate's
    pair); ``power`` records FLOWD seed 0 over it, the scorecard (per half-month window and regime slice, over LIN,
    DEPTH_SHUF and FLOW) and the train vs out-of-time diagnostics of FLOWD, DEPTH_SHUF and FLOW seed 0."""
    contract_version = "v3.2"
    power_arms = ("LIN", "FLOWD", "DEPTH_SHUF", "FLOW", "SCALAR")

    @property
    def trainer(self):
        from functools import partial
        from .train import train_arm
        from .train3 import StageA32Family
        return partial(train_arm, family=StageA32Family)

    @staticmethod
    def family():
        from .train3 import StageA32Family
        return StageA32Family

    @staticmethod
    def budget(smoke: dict) -> dict:
        out = StageA3Hooks.budget(smoke)
        for key in ("seconds_per_step", "eval_seconds_per_epoch", "inference_seconds_per_row"):
            out[key] = smoke[key]                                         # the fold budget's time bound
        out["end_of_run_seconds"] = smoke.get("end_of_run_seconds", 0.0)
        out["quick"] = bool(smoke.get("quick", False))
        return out

    @staticmethod
    def inner_split(contract, calendar) -> dict:
        return inner_split_v32(contract, calendar)

    @staticmethod
    def fold_plan(contract) -> tuple:
        return fold_plan_v32(contract)

    @staticmethod
    def fold_budget(budget: dict, builder, contract) -> dict:
        return fold_budget_v32(budget, len(builder.tab.rows["train"]["s"]), contract)

    @staticmethod
    def builder(runner, contract, fold_id, override):
        gate = contract.get("decision", {}).get("smoke_gate", {})
        if "options" not in contract["model"] or gate.get("depth_shuf") is not True:
            raise RuntimeError("contract v3.2 needs model.options and decision.smoke_gate.depth_shuf = true (fail closed)")
        gating, _ = fold_plan_v32(contract)     # refuses a fold structure or fit window outside the contract's rule
        check_corpus_start(contract, runner.sessions(contract)["usable"])
        built = fold_builder3(runner, contract, fold_id, override)
        floor = contract["splits"]["min_gating_train_sessions"]
        if isinstance(floor, bool) or not isinstance(floor, int) or floor < 300:
            raise RuntimeError(f"splits.min_gating_train_sessions {floor!r} must be an int >= 300 (fail closed)")
        if override is None and fold_id in gating and len(built[1].train) < floor:
            raise RuntimeError(f"gating fold {fold_id} has {len(built[1].train)} training sessions < {floor}: the corpus "
                               "has holes inside the fit window (fail closed)")
        return built

    @staticmethod
    def power(fold_dir: Path, builder, contract) -> dict:
        from .evaluate3 import generalization, scorecard
        out = StageA3Hooks.power(fold_dir, builder, contract)
        ev = contract["evaluation"]
        t = paired_skill([forward_loss(fold_dir, builder, "FLOWD", 0)], [forward_loss(fold_dir, builder, "DEPTH_SHUF", 0)],
                         builder.tab.rows["test"]["day"], draws=ev["bootstrap_draws"])
        sesoi = ev["sesoi"]["forward"]["DEPTH_SHUF"]
        out["tests"]["DEPTH_SHUF"] = {"point": t["point"], "lower": t["lower"], "se": t["se"], "sesoi": sesoi,
                                      "power": power_at(sesoi, t["se"]), "n_days": t["n_days"], "gating": False}
        from .evaluate3 import swap_test
        out["depth_swap"] = swap_test(fold_dir, builder, [0], draws=ev["bootstrap_draws"],
                                      sesoi=ev["sesoi"]["forward"]["DEPTH_SHUF"])
        out["depth_shuf_fed_real_depth"] = swap_test(fold_dir, builder, [0], draws=ev["bootstrap_draws"], arm="DEPTH_SHUF")
        out["scorecard"] = scorecard(fold_dir, builder, {c: (("FLOWD", 0), (c, 0)) for c in ("LIN", "DEPTH_SHUF", "FLOW")},
                                     draws=ev["bootstrap_draws"])
        epochs, patience = contract["training"]["max_epochs"], contract["training"]["patience"]
        from .evaluate3 import truncation_rule
        rule = truncation_rule(contract["training"])          # v3.2: cut short = "still descending at the end"
        for arm in ("FLOWD", "DEPTH_SHUF", "FLOW"):
            out[f"generalization_{arm}_seed0"] = generalization(fold_dir, builder, arm, 0, max_epochs=epochs,
                                                                patience=patience, truncation=rule)
        return out

    @staticmethod
    def smoke_gate(contract, power) -> list[str]:
        return smoke_gate_reasons_v32(contract, power)

    @staticmethod
    def export_config(contract) -> dict:
        out = StageA31Hooks.export_config(contract)
        out["contract_version"] = "v3.2"
        return out
