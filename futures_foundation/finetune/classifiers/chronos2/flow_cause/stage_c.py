"""Stage C hooks for the orchestrator (temporal predictive: build-up -> later displacement)."""
from __future__ import annotations

from .stats import paired_skill
from .temporal import ARMS_C, F_ARMS_C, PRIMARY, _losses_c, fold_builder_c, fold_metrics_c


class StageCHooks:
    arms = ARMS_C
    power_arms = ("LIN-history", "FLOW-history", "SCALAR-history")
    timing_arm = "FLOW-history"

    @staticmethod
    def family():
        from .temporal_model import StageCFamily
        return StageCFamily

    @staticmethod
    def smoke_extra(builder, contract) -> dict:
        return {}

    @property
    def trainer(self):
        from functools import partial
        from .train import train_arm
        from .temporal_model import StageCFamily
        return partial(train_arm, family=StageCFamily)

    @staticmethod
    def requires(runner) -> None:
        if runner.dev_outcome("A") != "PASS":
            from futures_foundation.orchestration.flow_cause import Refused
            raise Refused("stage C runs only after stage A passed its development folds in this run (C-2)")

    @staticmethod
    def builder(runner, contract, fold_id, override):
        return fold_builder_c(runner, contract, fold_id, override)

    @staticmethod
    def deterministic(arm):
        return arm == "LIN-history"

    @staticmethod
    def warm(runner, contract, fold_id, arm, seed):
        if arm not in F_ARMS_C:
            return None
        from .temporal_model import warm_encoder_state
        return warm_encoder_state(runner, fold_id, arm, seed)

    @staticmethod
    def budget(smoke):
        return dict(smoke["budget"])

    @staticmethod
    def power(fold_dir, builder, contract):
        from .evaluate import load_preds
        from .stats import power_at
        rows = builder.tab.rows["test"]
        y, days = rows["y"], rows["day"]
        flow = _losses_c(load_preds(fold_dir, "FLOW-history", [0]), y, PRIMARY)
        tests = {}
        for name in ("LIN-history", "SCALAR-history"):
            ctrl = _losses_c(load_preds(fold_dir, name, [0]), y, PRIMARY)
            test = paired_skill(flow, ctrl, days, draws=contract["evaluation"]["bootstrap_draws"])
            sesoi = contract["evaluation"]["sesoi"][name]
            tests[name] = {"point": test["point"], "se": test["se"], "sesoi": sesoi,
                           "power": power_at(sesoi, test["se"]), "n_days": test["n_days"]}
        return {"tests": tests}

    @staticmethod
    def metrics(fold_dir, builder, contract):
        return fold_metrics_c(fold_dir, builder, contract)

    @staticmethod
    def decide(metrics, reports):
        from .decision import stage_c_fold
        return stage_c_fold(metrics, reports)

    @staticmethod
    def report(runner, fold_dir, builder, contract, metrics, decision, split):
        from . import report_temporal
        return report_temporal.stage_c_report(fold_dir, builder, contract, metrics, decision)

    @staticmethod
    def markdown(stage, fold_id, metrics, decision, report):
        from . import report_temporal
        return report_temporal.markdown_c(fold_id, metrics, decision, report)
