"""Stage sequencing, the single fold-3 look and the final all-data run."""
from __future__ import annotations

import json
import time

from futures_foundation.finetune.classifiers.chronos2.flow_cause import contract as fc_contract

from .flow_cause import GateStop, Refused, Runner, _atomic_json


def hooks_for(stage: str, version: str | None = None):
    if version not in (None, "v2"):
        if stage == "A" and version == "v3":
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA3Hooks
            return StageA3Hooks()
        if stage == "A" and version == "v3_1":
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA31Hooks
            return StageA31Hooks()
        if stage == "A" and version == "v3_2":
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks
            return StageA32Hooks()
        if stage == "C" and version == "v3":
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import StageC3Hooks
            return StageC3Hooks()
        raise ValueError(f"no contract {version} for stage {stage}")
    if stage == "A":
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import StageAHooks
        return StageAHooks()
    if stage == "C":
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c import StageCHooks
        return StageCHooks()
    if stage == "B":
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.contrastive import StageBHooks
        return StageBHooks()
    raise ValueError(stage)


def run_all(runner: Runner) -> str:
    """A -> C (only if A passed its dev folds) -> B only after a redesigned, frozen contract."""
    outcome_a = runner.run_stage("A", hooks_for("A"))
    if outcome_a != "PASS":
        _write_run_summary(runner, {"A": outcome_a, "C": "not run (A did not pass)", "B": "design pending"})
        return outcome_a
    outcome_c = runner.run_stage("C", hooks_for("C"))
    contract_b = fc_contract.load_contract(runner.paths.contracts_dir / "chronos2_flow_cause_stage_b_v0.json")
    b_note = "design pending: not run" if contract_b["status"] != "frozen" else "frozen: run with `run --stage B`"
    _write_run_summary(runner, {"A": outcome_a, "C": outcome_c, "B": b_note})
    return outcome_c


def _write_run_summary(runner: Runner, outcomes: dict) -> None:
    payload = {"run_id": runner.run_id, "outcomes": outcomes, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    _atomic_json(runner.run_dir / "RUN_SUMMARY.json", payload)
    lines = [f"# Flow cause SSL run {runner.run_id}", ""] + [f"- Stage {k}: {v}" for k, v in outcomes.items()]
    lines += ["", "Per-stage detail: stage_<X>/SUMMARY.md and stage_<X>/fold_<k>/REPORT.md"]
    (runner.run_dir / "RUN_SUMMARY.md").write_text("\n".join(lines) + "\n")


def _quick_smoke(runner: Runner, stages) -> bool:
    """A run id whose recorded smoke used the quick budget never reaches fold 3 or final."""
    return any((runner.done(f"smoke_{stage}") or {}).get("quick") for stage in stages)


def fold3(runner: Runner) -> str:
    """One look at fold 3 (2025) for every frozen stage whose dev folds passed (S-1).

    Refuses: a quick run; a contract that is not frozen; a stage (A, C) without a terminal
    development outcome in this run; no stage passed. The look is recorded per stage and
    contract name (not hash) in ``<work>/fold3_ledger.json`` before any result exists; the
    same run id may resume an interrupted look until its decision is written, any other run
    id is refused. Stage B, design pending, is excluded and has no untouched fold later.
    """
    if runner.quick or _quick_smoke(runner, ("A", "C")):
        runner.log("fold3 refused: quick runs (or a run id whose smoke was quick) never look at fold 3")
        return "REFUSED"
    ledger_path = runner.paths.work_dir / "fold3_ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {"looks": []}
    try:
        contracts = {stage: runner.contract(stage) for stage in ("A", "C")}
        runner.check_code()
    except Refused as refused:
        runner.log(f"fold3 refused: {refused}")
        return "REFUSED"
    for stage, contract in contracts.items():
        if contract["status"] != "frozen":
            runner.log(f"fold3 refused: contract {stage} is not frozen")
            return "REFUSED"
    outcomes_dev = {stage: runner.dev_outcome(stage) for stage in ("A", "C")}
    if outcomes_dev["A"] != "PASS":
        runner.log(f"fold3 refused: stage A dev outcome is {outcomes_dev['A']}")
        return "REFUSED"
    if outcomes_dev["C"] is None:
        runner.log("fold3 refused: stage C has not reached a terminal development outcome (S-1: one look for all)")
        return "REFUSED"
    eligible = [stage for stage in ("A", "C") if outcomes_dev[stage] == "PASS"]
    keys = {stage: f"{stage}:{contracts[stage]['name']}" for stage in eligible}
    for look in ledger["looks"]:
        if look.get("key") is None:
            runner.log(f"fold3 refused: unreadable ledger entry {look}; review fold3_ledger.json by hand")
            return "REFUSED"
        if look.get("status") == "voided":       # hand-voided crash with no result: disclosed, not blocking
            continue
        if look["key"] in keys.values() and look["run_id"] != runner.run_id:
            runner.log(f"fold3 refused: {look['key']} was already looked at by run {look['run_id']}")
            return "REFUSED"
    looked = {look["stage"] for look in ledger["looks"]
              if look["run_id"] == runner.run_id and look.get("status") != "voided"}
    if looked and set(eligible) - looked:
        runner.log(f"fold3 refused: this run already looked at {sorted(looked)}; adding "
                   f"{sorted(set(eligible) - looked)} now would be a second look (S-1)")
        return "REFUSED"
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    for stage in eligible:
        if not any(look["key"] == keys[stage] and look.get("status") != "voided" for look in ledger["looks"]):
            ledger["looks"].append({"key": keys[stage], "stage": stage, "run_id": runner.run_id,
                                    "contract_sha256": contracts[stage]["_sha256"], "started": started,
                                    "status": "started"})
    _atomic_json(ledger_path, ledger)          # the look is counted before any result exists
    outcomes = {}
    for stage in eligible:
        hooks = hooks_for(stage)
        budget = hooks.budget(runner.done(f"smoke_{stage}"))
        stage_dir = runner.run_dir / f"stage_{stage}"
        try:
            outcomes[stage] = runner.run_fold(contracts[stage], stage_dir, "3", budget, hooks)["outcome"]
        except GateStop as stop:
            outcomes[stage] = stop.outcome
        except Exception as error:  # noqa: BLE001 - same run id may resume this look
            import traceback
            runner.log(traceback.format_exc())
            outcomes[stage] = "ERROR"
        if outcomes[stage] != "ERROR":
            for look in ledger["looks"]:
                if look["key"] == keys[stage] and look["run_id"] == runner.run_id and look.get("status") != "voided":
                    look["status"], look["outcome"] = "complete", outcomes[stage]
            _atomic_json(ledger_path, ledger)
    voided = [look for look in ledger["looks"] if look.get("status") == "voided"]
    _atomic_json(runner.run_dir / "fold3_summary.json", {"outcomes": outcomes, "eligible": eligible,
                                                         "voided_looks_disclosed": voided,
                                                         "dev_outcomes": outcomes_dev, "run_id": runner.run_id})
    runner.log(f"fold3: {outcomes}")
    if any(o == "ERROR" for o in outcomes.values()):
        return "ERROR"
    if all(o == "PASS" for o in outcomes.values()):
        return "PASS"
    return "INCONCLUSIVE" if any(o == "INCONCLUSIVE" for o in outcomes.values()) else "FAIL"


def final(runner: Runner, stage: str) -> str:
    """Train the frozen procedure on all data (2021-05 -> 2025-11). It has no evaluation of its own."""
    if runner.quick or _quick_smoke(runner, (stage,)):
        runner.log("final refused: quick run (or a run id whose smoke was quick)")
        return "REFUSED"
    path = runner.run_dir / "fold3_summary.json"
    if not path.is_file() or json.loads(path.read_text())["outcomes"].get(stage) != "PASS":
        runner.log(f"final refused: stage {stage} has no passed fold-3 look in this run")
        return "REFUSED"
    contract = runner.contract(stage)
    try:
        fc_contract.require_frozen(contract)
        runner.check_code()                 # the final artifact is trained only under the run's own code
    except (RuntimeError, Refused) as refused:
        runner.log(f"final refused: {refused}")
        return "REFUSED"
    hooks = hooks_for(stage)
    budget = hooks.budget(runner.done(f"smoke_{stage}"))
    builder, split, info, norm = hooks.builder(runner, contract, "final", None)
    stage_dir = runner.run_dir / f"stage_{stage}"
    out_dir = stage_dir / "fold_final"
    _atomic_json(out_dir / "fold_info.json", info)
    (out_dir / "normalizer.json").write_text(norm.to_json())
    arm = "FLOW" if stage == "A" else "FLOW-history"
    try:
        runner.train_unit(contract, stage_dir, "final", arm, contract["training"]["seeds"][0], builder,
                          budget, info, warm=hooks.warm(runner, contract, "final", arm, 0), trainer=hooks.trainer)
    except Refused as refused:
        runner.log(str(refused))
        return "REFUSED"
    written = runner.export_fold_checkpoints(contract, stage_dir, "final", builder, norm, info, hooks, None)
    record = {"stage": stage, "contract_sha256": contract["_sha256"], "parent": contract["parent"],
              "checkpoints": written,
              "note": "final all-data artifact; no evaluation of its own; first evidence is new L1 after 2025-11",
              "fold_info": info}
    _atomic_json(out_dir / "ARTIFACT_RECORD.json", record)
    return "PASS"
