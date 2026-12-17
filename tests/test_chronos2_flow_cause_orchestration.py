"""Orchestrator refusals and resume semantics (torch-free)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from futures_foundation.orchestration.flow_cause import Paths, Refused, Runner
from futures_foundation.orchestration import flow_cause_cli as cli

ROOT = Path(__file__).resolve().parents[1]


def _runner(tmp_path, run_id="r1"):
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    return Runner(paths, run_id, device="cpu")


def test_stage_b_is_refused(tmp_path):
    runner = _runner(tmp_path)
    assert runner.run_stage("B", cli.hooks_for("B")) == "REFUSED"
    summary = json.loads((runner.run_dir / "stage_B" / "summary.json").read_text())
    assert "design pending" in summary["reasons"][0]


def test_stage_c_refused_without_stage_a_pass(tmp_path):
    runner = _runner(tmp_path)
    assert runner.run_stage("C", cli.hooks_for("C")) == "REFUSED"


def test_fold3_refused_without_passed_dev_folds(tmp_path):
    assert cli.fold3(_runner(tmp_path)) == "REFUSED"


def test_fold3_counts_a_single_look_per_stage_and_contract_name(tmp_path):
    runner = _runner(tmp_path)
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
        runner.mark(f"C/{k}/decision", {"outcome": "FAIL"} if k == "0" else {})
    runner.mark("A/retention_after", {"ok": True})
    contract = runner.contract("A")
    ledger = runner.paths.work_dir / "fold3_ledger.json"
    ledger.write_text(json.dumps({"looks": [{"key": f"A:{contract['name']}", "run_id": "other-run",
                                             "status": "complete"}]}))
    assert cli.fold3(runner) == "REFUSED"


def test_final_refused_without_fold3_pass(tmp_path):
    assert cli.final(_runner(tmp_path), "A") == "REFUSED"


def test_contract_change_refuses_resume(tmp_path):
    runner = _runner(tmp_path)
    runner.contract("A")
    runner.state["contract_sha_A"] = "0" * 64
    with pytest.raises(Refused):
        runner.contract("A")


def test_done_units_are_skipped(tmp_path):
    runner = _runner(tmp_path)
    runner.mark("A/0/FLOW/0", {"ok": True})
    again = _runner(tmp_path)
    assert again.done("A/0/FLOW/0") == {"ok": True}


def test_quick_run_id_guard(tmp_path, monkeypatch):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("fc_cli", ROOT / "scripts/chronos/chronos2_ssl_flow_cause.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["x", "run", "--stage", "A", "--run-id", "real-1", "--quick",
                                      "--work-dir", str(tmp_path)])
    assert module.main() == 4


def test_smoke_only_never_unlocks_fold3_or_stage_c(tmp_path):
    runner = _runner(tmp_path)
    (runner.run_dir / "stage_A").mkdir(parents=True)
    runner._finish(runner.run_dir / "stage_A", "A", "SMOKE_OK", ["smoke only"], {})
    assert runner.dev_outcome("A") is None
    assert cli.fold3(runner) == "REFUSED"
    assert runner.run_stage("C", cli.hooks_for("C")) == "REFUSED"


def test_fold3_needs_stage_c_terminal_and_refuses_quick(tmp_path):
    runner = _runner(tmp_path)
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
    runner.mark("A/retention_after", {"ok": True})
    assert runner.dev_outcome("A") == "PASS"
    assert cli.fold3(runner) == "REFUSED"          # stage C not terminal yet
    quick = Runner(runner.paths, "quick-x", device="cpu", quick=True)
    assert cli.fold3(quick) == "REFUSED"


def test_frozen_contracts_have_every_key_the_orchestrator_reads():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    for name in ("chronos2_flow_cause_stage_a_v1.json", "chronos2_flow_cause_stage_c_v1.json",
                 "chronos2_flow_cause_stage_a_v2.json", "chronos2_flow_cause_stage_c_v2.json"):
        c = load_contract(ROOT / "configs/flow_cause" / name)
        tr = c["training"]
        for key in ("seeds", "batch_size", "learning_rate", "weight_decay", "max_epochs", "patience",
                    "val_fraction", "val_rows", "readout_rows", "budget_hours_per_run", "steps_per_epoch_bounds"):
            assert key in tr, (name, key)
        for key in ("bootstrap_draws", "sesoi", "power_min", "positive_control_spearman", "collapse"):
            assert key in c["evaluation"], (name, key)
        assert {"purge_trading_days", "eval_stride_minutes", "folds"} <= set(c["splits"])
        assert {f["id"] for f in c["splits"]["folds"]} >= {"0", "1", "2", "3", "final"}
        assert "weights" in c["objective"] and "whiten_dim" in c["features"]
        assert c["parent"]["base_revision"]


def test_error_summary_is_not_terminal_and_no_second_look(tmp_path):
    runner = _runner(tmp_path)
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
    runner.mark("A/retention_after", {"ok": True})
    (runner.run_dir / "stage_C").mkdir(parents=True)
    runner._finish(runner.run_dir / "stage_C", "C", "ERROR", ["boom"], {})
    assert runner.dev_outcome("C") is None
    assert cli.fold3(runner) == "REFUSED"
    ledger = runner.paths.work_dir / "fold3_ledger.json"
    contract = runner.contract("A")
    ledger.write_text(json.dumps({"looks": [{"key": f"A:{contract['name']}", "stage": "A",
                                             "run_id": runner.run_id, "status": "complete"}]}))
    for k in ("0", "1", "2"):
        runner.mark(f"C/{k}/decision", {"outcome": "PASS"})
    runner.mark("C/retention_after", {"ok": True})
    assert cli.fold3(runner) == "REFUSED"        # C would be a second look in this run


def test_retention_failure_blocks_dev_pass(tmp_path):
    runner = _runner(tmp_path)
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
    assert runner.dev_outcome("A") is None
    runner.mark("A/retention_after", {"ok": False})
    assert runner.dev_outcome("A") == "STOP"


def test_stage_c_stop_before_fold0_is_terminal(tmp_path):
    runner = _runner(tmp_path)
    runner.mark("C/pre_fold_stop", {"outcome": "STOP", "reasons": ["smoke"]})
    assert runner.dev_outcome("C") == "STOP"


def test_voided_entry_does_not_absorb_a_new_look(tmp_path, monkeypatch):
    runner = _runner(tmp_path, "run1")
    for k in ("0", "1", "2"):
        runner.mark(f"A/{k}/decision", {"outcome": "PASS"})
    runner.mark("A/retention_after", {"ok": True})
    runner.mark("C/pre_fold_stop", {"outcome": "STOP", "reasons": ["smoke"]})
    runner.mark("smoke_A", {"budget": {}})
    contract = runner.contract("A")
    ledger = runner.paths.work_dir / "fold3_ledger.json"
    ledger.write_text(json.dumps({"looks": [{"key": f"A:{contract['name']}", "stage": "A", "run_id": "old",
                                             "status": "voided"}]}))
    monkeypatch.setattr(Runner, "run_fold", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("crash")))
    assert cli.fold3(runner) == "ERROR"
    looks = json.loads(ledger.read_text())["looks"]
    assert [(x["run_id"], x["status"]) for x in looks] == [("old", "voided"), ("run1", "started")]
    other = _runner(tmp_path, "run2")
    for k in ("0", "1", "2"):
        other.mark(f"A/{k}/decision", {"outcome": "PASS"})
    other.mark("A/retention_after", {"ok": True})
    other.mark("C/pre_fold_stop", {"outcome": "STOP", "reasons": ["smoke"]})
    assert cli.fold3(other) == "REFUSED"


def test_preflight_stop_is_retryable_and_smoke_stop_is_terminal(tmp_path):
    from futures_foundation.orchestration.flow_cause import GateStop
    runner = _runner(tmp_path)
    calls = {"n": 0}

    def preflight(contract):
        calls["n"] += 1
        raise GateStop("STOP", ["pinned base snapshot missing"])
    runner.preflight = preflight
    assert runner.run_stage("A", cli.hooks_for("A")) == "STOP"
    assert runner.done("A/pre_fold_stop") is None and runner.dev_outcome("A") is None
    runner.mark("A/pre_fold_stop", {"outcome": "STOP", "reasons": ["smoke budget"]})
    runner.preflight = lambda contract: {}
    runner.ensure_features = lambda contract: None
    runner.sessions = lambda contract: {}
    runner.ensure_price_cache = lambda contract: None
    assert runner.run_stage("A", cli.hooks_for("A")) == "STOP"     # honoured on retry
    assert runner.dev_outcome("A") == "STOP"
