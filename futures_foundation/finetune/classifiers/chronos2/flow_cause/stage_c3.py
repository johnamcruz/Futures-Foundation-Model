"""Stage C v3 hooks for the orchestrator: flow + depth history -> the later move (contract
``chronos2_flow_cause_stage_c_v3``). The walk-forward, fold budget, smoke split and training standard are Stage A
v3.2's (this contract carries the same keys); the fold builder is Stage A v3.2's plus Stage C's rows on top
(:mod:`.temporal3`). Stage C runs only after Stage A v3.2 passed its development folds in the same run id, and only
when this contract names the parent contract's exact sha (``parent_stage_a.contract_sha256``; a placeholder refuses)."""
from __future__ import annotations

from pathlib import Path

from . import fail_fast_c3
from . import temporal3 as tc
from .stage_a3 import StageA32Hooks, depth_for

PLACEHOLDER = "PENDING_STAGE_A_CONFIRM"


def check_parent(contract: dict, parent: dict) -> None:
    """Fail closed unless the Stage C contract names this exact Stage A v3.2 contract."""
    rec = contract.get("parent_stage_a") or {}
    sha = rec.get("contract_sha256")
    if not isinstance(sha, str) or sha == PLACEHOLDER or len(sha) != 64:
        raise RuntimeError("stage C v3: parent_stage_a.contract_sha256 is not set to the confirmed stage A v3.2 "
                           f"contract's sha ({sha!r}): refused until the sweep's pick is frozen and recorded")
    if parent.get("name") != rec.get("contract_name") or parent.get("_sha256") != sha:
        raise RuntimeError(f"stage C v3: the run's stage A contract ({parent.get('name')}, {parent.get('_sha256')}) is "
                           f"not the recorded parent ({rec.get('contract_name')}, {sha}): refused")


MIRRORED = {"splits": lambda c: c["splits"],
            "smoke split": lambda c: {k: c["decision"]["smoke_gate"][k] for k in ("inner_fold", "inner_test_trading_days")},
            "training standard": lambda c: {k: c["training"][k] for k in ("seeds", "learning_rate", "weight_decay",
                                                                          "batch_size", "max_epochs", "patience",
                                                                          "lr_schedule", "ema_tau_epochs", "min_epochs",
                                                                          "truncation_rule")},
            "VICReg weights": lambda c: {k: c["objective"]["weights"][k] for k in ("vicreg_var", "vicreg_cov")}}


def check_mirrors(contract: dict, parent: dict) -> None:
    """The keys stage C restates from its parent must equal the parent's (the walk-forward, the smoke split, the v3.2
    training standard and the confirmed settings); fail closed otherwise."""
    for name, get in MIRRORED.items():
        if get(contract) != get(parent):
            raise RuntimeError(f"stage C v3: its {name} differs from the parent stage A contract's (copy the parent's "
                               "values when recording the parent sha)")


def precheck_gate(contract: dict, parent: dict, result: dict | None) -> None:
    """The pre-registered pre-check must have run on this parent; ``stage_a_carries_forward`` true skips Stage C
    unless the contract records the owner's choice (``pre_check.owner_override`` true)."""
    if result is None:
        raise RuntimeError("stage C v3: run the stage_c_needed pre-check first (scripts/chronos/"
                           "chronos2_flow_cause_stage_c_needed.py; it writes stage_C/stage_c_needed.json)")
    if result.get("parent_contract_sha256") != parent.get("_sha256"):
        raise RuntimeError("stage C v3: the pre-check ran on another stage A contract; re-run it")
    carries = result.get("stage_a_carries_forward")
    if carries is not False and contract["pre_check"].get("owner_override") is not True:
        raise RuntimeError(f"stage C v3 skipped by the pre-registered pre-check: stage_a_carries_forward is {carries!r} "
                           f"(skills {result.get('skills')}); it runs only if the owner sets pre_check.owner_override")


def fold_builder_c3(runner, contract: dict, fold_id: str, override: dict | None = None, *, check: bool = True):
    """``check`` False only for the pre-check (it reads stage A's frozen encoder and records the parent sha; it trains
    nothing of stage C)."""
    parent = runner.contract("A")
    if check:
        check_parent(contract, parent)
    base, split, info, norm = StageA32Hooks.builder(runner, parent, fold_id, override)
    sess = runner.sessions(parent)
    _, emb_valid = runner.ensure_price_cache(parent)
    rows, donors = tc.build_rows_c3(runner.corpus, depth_for(runner, parent), split, emb_valid=emb_valid,
                                    l2_gap_days=set(sess["l2_gaps"]), eval_stride=contract["splits"]["eval_stride_minutes"])
    if base.tab.zw.shape[-1] != tc.Z_DIM:
        raise RuntimeError(f"stage C v3 heads read a {tc.Z_DIM}-dim Zw; the parent's whitening has {base.tab.zw.shape[-1]}")
    builder = tc.fit_fold_c3(base, rows, donors)
    info = dict(info, contract_version="c3", parent_contract_sha256=parent["_sha256"],
                parent_normalizer_sha256=info["normalizer_sha256"], normalizer_sha256=builder.tab.fitted_sha256(),
                rows={k: (tc.describe_rows_c3(v) if v else None) for k, v in rows.items()},
                pressure_thresholds=builder.tab.pressure_thresholds)
    return builder, split, info, norm


class StageC3Hooks(StageA32Hooks):
    arms = tc.ARMS_C3
    power_arms = (tc.LIN_ARM, tc.PRICE_ARM, tc.CANDIDATE, "DEPTH_SHUF-history")
    timing_arm = tc.CANDIDATE
    lin_arm, scalar_arm = tc.LIN_ARM, None
    flow_arms = tc.F_ARMS_C3
    layer2 = {"candidate": tc.CANDIDATE, "controls": (tc.PRICE_ARM, "FLOW-history"), "reference": tc.LIN_ARM}
    fail_fast = fail_fast_c3
    contract_version = "c3"
    eval_views = 1
    exports = False                      # no Mask-format checkpoint export for stage C (its encoder is stage A's)

    @property
    def trainer(self):
        from functools import partial
        from .train import train_arm
        from .temporal_model3 import StageC3Family
        return partial(train_arm, family=StageC3Family)

    @staticmethod
    def family():
        from .temporal_model3 import StageC3Family
        return StageC3Family

    @staticmethod
    def candidate_z(fold_dir, arm, seed):
        from .evaluate import load_preds
        return load_preds(fold_dir, arm, [seed])[0]["test_zf"]

    @staticmethod
    def departure_slices(builder):
        return {}

    @staticmethod
    def before_contract(runner, contract) -> None:
        """Before the run id pins this contract's sha: the parent sha, the mirrored keys and the pre-check (REFUSED,
        exit 4, when any fails; fixing the contract then needs no new run id)."""
        import json
        from futures_foundation.orchestration.flow_cause import Refused
        parent = runner.contract("A")
        path = runner.run_dir / "stage_C" / "stage_c_needed.json"
        try:
            check_parent(contract, parent)
            check_mirrors(contract, parent)
            precheck_gate(contract, parent, json.loads(path.read_text()) if path.is_file() else None)
        except (RuntimeError, KeyError, TypeError, AttributeError, ValueError) as error:   # malformed: refuse too
            raise Refused(f"stage C v3 refused: {error!r}") from error

    @staticmethod
    def requires(runner) -> None:
        if runner.dev_outcome("A") != "PASS":
            from futures_foundation.orchestration.flow_cause import Refused
            raise Refused("stage C v3 runs only after stage A v3.2 passed its development folds in this run id")

    @staticmethod
    def builder(runner, contract, fold_id, override):
        return fold_builder_c3(runner, contract, fold_id, override)

    @staticmethod
    def deterministic(arm: str) -> bool:
        return arm == tc.LIN_ARM

    @staticmethod
    def warm(runner, contract, fold_id, arm, seed):
        from .temporal_model3 import warm_encoder_state_c3
        return warm_encoder_state_c3(runner, fold_id, arm, seed)

    @staticmethod
    def budget(smoke: dict) -> dict:
        out = dict(smoke["budget"])
        for key in ("seconds_per_step", "eval_seconds_per_epoch", "inference_seconds_per_row"):
            out[key] = smoke[key]
        out["end_of_run_seconds"] = smoke.get("end_of_run_seconds", 0.0)
        out["quick"] = bool(smoke.get("quick", False))
        return out

    @staticmethod
    def smoke_extra(builder, contract) -> dict:
        return {"rows": {k: (tc.describe_rows_c3(v) if v else None) for k, v in builder.tab.rows.items()}}

    @staticmethod
    def extra_run_seconds(builder, contract, infer_per_row: float) -> float:
        rows = builder.tab.rows
        n = lambda b: len(rows[b]["s"]) if rows.get(b) else 0
        return float((n("validation") + 2 * n("test") + contract["training"]["readout_rows"]) * infer_per_row)

    @staticmethod
    def power(fold_dir: Path, builder, contract) -> dict:
        """The smoke (fold A's fit-internal out-of-time tail, seed 0): FLOWD-history over PRICE-history and over
        LIN-history, the depth swap and the collapse check (the smoke gate reads them)."""
        from .checks import collapse_check
        from .evaluate import load_preds
        from .evaluate_c3 import arm_losses, primary
        from .stats import paired_skill, power_at
        ev = contract["evaluation"]
        days = builder.tab.rows["test"]["day"]
        cand = primary(arm_losses(fold_dir, builder, tc.CANDIDATE, [0])[0])
        tests = {}
        for name in (tc.PRICE_ARM, tc.LIN_ARM):
            t = paired_skill([cand], [primary(arm_losses(fold_dir, builder, name, [0])[0])], days,
                             draws=ev["bootstrap_draws"])
            sesoi = ev["sesoi"][name]
            tests[name] = {"point": t["point"], "lower": t["lower"], "se": t["se"], "sesoi": sesoi,
                           "power": power_at(sesoi, t["se"]), "n_days": t["n_days"]}
        swap = paired_skill([cand], [primary(arm_losses(fold_dir, builder, tc.CANDIDATE, [0], key="test_q_swap")[0])],
                            days, draws=ev["bootstrap_draws"])
        col = ev["collapse"]
        collapse = collapse_check(load_preds(fold_dir, tc.CANDIDATE, [0])[0]["test_zf"],
                                  rank_min=col["effective_rank_min"], std_min=col["std_min"], std_frac=col["std_frac"])
        return {"tests": tests, "depth_swap": {k: swap[k] for k in ("point", "lower", "upper")},
                "collapse_FLOWD_seed0": collapse, "note": "seed 0 only; the folds decide on all seeds"}

    @staticmethod
    def smoke_gate(contract, power) -> list[str]:
        return smoke_gate_reasons_c3(power)

    @staticmethod
    def metrics(fold_dir, builder, contract):
        from .evaluate_c3 import fold_metrics_c3
        return fold_metrics_c3(fold_dir, builder, contract)

    @staticmethod
    def decide(metrics, reports):
        from .evaluate_c3 import stage_c3_fold
        return stage_c3_fold(metrics, reports)

    @staticmethod
    def report(runner, fold_dir, builder, contract, metrics, decision, split):
        from . import report_temporal3
        return report_temporal3.build_report_c3(fold_dir, builder, contract, metrics, decision)

    @staticmethod
    def markdown(stage, fold_id, metrics, decision, report):
        from . import report_temporal3
        return report_temporal3.markdown_c3(fold_id, metrics, decision, report)


def smoke_gate_reasons_c3(power: dict) -> list[str]:
    """Pre-fold STOP (fold A's fit-internal tail, seed 0): z_f collapsed, the depth swap reads nothing (point <= 0),
    or FLOWD-history is not better than PRICE-history (point <= 0). Each implies a gating fold cannot pass
    (superiority and the swap need every seed positive). Fails closed on a missing or non-finite value."""
    import math
    reasons = []
    try:
        if power["collapse_FLOWD_seed0"]["ok"] is not True:
            reasons.append("smoke gate: FLOWD-history seed 0 z_f collapsed")
        for name, value in (("depth swap", power["depth_swap"]["point"]),
                            ("skill over PRICE-history", power["tests"][tc.PRICE_ARM]["point"])):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                reasons.append(f"smoke gate: FLOWD-history seed 0 {name} {value!r} is not > 0")
    except (KeyError, TypeError) as error:
        reasons.append(f"smoke gate: a value is missing or malformed ({error!r}): fail closed")
    return reasons
