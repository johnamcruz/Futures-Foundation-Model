"""Stage A hooks for the orchestrator: masked cross-modal recovery of the hidden window."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import decision as fc_decision
from .evaluate import fold_metrics, load_preds
from .stats import paired_skill, pinball_rows, power_at

ARMS = ("LIN", "FLOW", "SCALAR", "PROXY", "SHUF", "GEOM", "PRICE", "ORACLE")


class StageAHooks:
    arms = ARMS
    power_arms = ("LIN", "FLOW", "SCALAR")
    trainer = None
    timing_arm = "FLOW"
    lin_arm, scalar_arm = "LIN", "SCALAR"
    flow_arms = ("FLOW", "SCALAR", "PROXY", "SHUF")           # arms with a flow encoder (the costly runs)
    layer2 = {"candidate": "FLOW", "controls": ("SHUF", "PROXY", "SCALAR"), "reference": "GEOM"}

    @staticmethod
    def primary_loss(fold_dir, builder, arm, seed):
        """Per-row primary loss (r0 pinball) of one run on the fold's test rows (fail-fast)."""
        return pinball_rows(load_preds(fold_dir, arm, [seed])[0]["test_q"], builder.tab.rows["test"]["r0"])

    @staticmethod
    def candidate_z(fold_dir, arm, seed):
        return load_preds(fold_dir, arm, [seed])[0]["test_zf"]

    @staticmethod
    def departure_slices(builder):
        from .evaluate import departure_slices
        return departure_slices(builder.tab.rows["test"], builder.tab.norm)

    @staticmethod
    def family():
        from .train import StageAFamily
        return StageAFamily

    @staticmethod
    def smoke_extra(builder, contract) -> dict:
        """dZ0 variance preflight on fold-0 training rows (M5)."""
        rows, zw = builder.tab.rows["train"], builder.tab.zw
        z0 = zw[rows["s"], rows["t"] - 5 - 90]
        dz = zw[rows["s"], rows["t"] - 90] - z0
        ratio = float(dz.var(0).sum() / max(z0.var(0).sum(), 1e-12))
        return {"dz_var_ratio": ratio, "dz_informative": ratio >= contract["evaluation"]["dz_var_min"]}

    @staticmethod
    def requires(runner) -> None:
        return None

    @staticmethod
    def builder(runner, contract, fold_id, override):
        return runner.fold_builder(contract, fold_id, override)

    @staticmethod
    def deterministic(arm: str) -> bool:
        return arm == "LIN"

    @staticmethod
    def warm(runner, contract, fold_id, arm, seed):
        return None

    @staticmethod
    def budget(smoke: dict) -> dict:
        return dict(smoke["budget"])

    @staticmethod
    def power(fold_dir: Path, builder, contract) -> dict:
        rows = builder.tab.rows["test"]
        y, days = rows["r0"], rows["day"]
        flow = load_preds(fold_dir, "FLOW", [0])[0]
        loss_flow = [pinball_rows(flow["test_q"], y)]
        tests = {}
        for name in ("LIN", "SCALAR"):
            ctrl = load_preds(fold_dir, name, [0])[0]
            test = paired_skill(loss_flow, [pinball_rows(ctrl["test_q"], y)], days,
                                draws=contract["evaluation"]["bootstrap_draws"])
            sesoi = contract["evaluation"]["sesoi"][name]
            tests[name] = {"point": test["point"], "se": test["se"], "sesoi": sesoi,
                           "power": power_at(sesoi, test["se"]), "n_days": test["n_days"]}
        return {"tests": tests, "note": "seed 0 only; seed variance enters the fold tests, not this estimate"}

    @staticmethod
    def metrics(fold_dir, builder, contract):
        return fold_metrics(fold_dir, builder, contract)

    @staticmethod
    def decide(metrics, reports):
        return fc_decision.stage_a_fold(metrics, reports)

    @staticmethod
    def report(runner, fold_dir, builder, contract, metrics, decision, split):
        from . import report as fc_report     # evaluation-only, after the decision
        return fc_report.stage_a_report(fold_dir, builder, contract, metrics, decision,
                                        set(runner.sessions(contract)["l2_gaps"]),
                                        split.test_halves_split)

    @staticmethod
    def markdown(stage, fold_id, metrics, decision, report):
        from . import report as fc_report
        return fc_report.markdown_fold(stage, fold_id, metrics, decision, report)


