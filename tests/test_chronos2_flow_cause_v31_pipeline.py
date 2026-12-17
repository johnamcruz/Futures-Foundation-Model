"""Contract v3.1 stage A fold end to end on CPU (CHRONOS_TORCH_TESTS=1; needs the pinned base snapshot): the
model options reach every run through the builder (alpha init, the delta channel), and the fold metrics, the
decision (ad_from_zf reported only), the layer-2 report and the checkpoint export (the wider token) all work."""
from __future__ import annotations

import copy
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from test_chronos2_flow_cause_v3_pipeline import BUDGET, ROOT, _factory, _keep_days, pytestmark  # noqa: F401

V31 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_1.json"


@pytest.fixture(scope="module")
def fold31(tmp_path_factory):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA31Hooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA3Family
    contract = copy.deepcopy(load_contract(V31))
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options=contract["model"]["options"])
    b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
    b.tab.rows["test"] = _keep_days(b.tab.rows["test"], 5)
    b.tab.rows["validation"] = _keep_days(b.tab.rows["validation"], 1)
    contract["training"]["seeds"] = [0, 1]
    contract["evaluation"].update(bootstrap_draws=50, layer2_bootstrap_draws=20, min_slice_n=5)
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    out = tmp_path_factory.mktemp("v31fold")
    factory = _factory()
    trainer = partial(train_arm, family=StageA3Family)
    runs = fail_fast3.plan(contract, StageA31Hooks)
    for arm, seed in runs:
        trainer(arm=arm, seed=seed, builder=b, out_dir=out / f"{arm}_seed{seed}", budget=BUDGET,
                weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
    return b, contract, out, factory, runs


def test_options_reach_the_trained_runs(fold31):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset3 import TOKEN_DIM
    b, contract, out, _, _ = fold31
    opts = contract["model"]["options"]
    for arm in ("FLOWD", "FLOW", "SCALAR"):
        best = torch.load(out / f"{arm}_seed0" / "best_state.pt", map_location="cpu", weights_only=False)["state"]
        width = best["enc.minute.0.weight"].shape[1] - best["enc.ladder_net.conv1.weight"].shape[0] * 3
        assert width == TOKEN_DIM + (1 if opts["token_linear_delta"] else 0), arm
        history = json.loads((out / f"{arm}_seed0" / "history.json").read_text())["history"]
        assert abs(history[0]["alpha"] - opts["alpha_init"]) < 0.1, arm     # one epoch of updates from the init


def test_metrics_decision_report_and_export(fold31, tmp_path):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact, decision3, evaluate3, report3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA31Hooks
    b, contract, out, factory, _ = fold31
    metrics = evaluate3.fold_metrics3(out, b, contract)
    assert metrics["contract_version"] == "v3.1"
    assert metrics["learned_it"]["gating"] == list(evaluate3.LEARNED_V31)
    assert "ad_from_zf" in metrics["learned_it"]["reported"]
    reports = {f"FLOWD_seed{s}": json.loads((out / f"FLOWD_seed{s}" / "report.json").read_text()) for s in (0, 1)}
    result = decision3.stage_a3_fold(metrics, reports)
    assert result["outcome"] in {"PASS", "FAIL", "INCONCLUSIVE", "STOP"}
    assert not any("ad_from_zf" in r for r in result["reasons"])
    power = StageA31Hooks.power(out, b, contract)                     # what the smoke gate reads (review)
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
    with np.load(out / "FLOWD_seed0" / "pred.npz") as p:
        col = contract["evaluation"]["collapse"]
        assert power["collapse_FLOWD_seed0"] == collapse_check(p["test_zf"], rank_min=col["effective_rank_min"],
                                                               std_min=col["std_min"], std_frac=col["std_frac"])
    assert np.isfinite(power["tests"]["LIN"]["point"])
    rep = report3.stage_a3_report(out, b, contract, metrics, result)
    assert set(rep["layer2"]["use_it"]["learned_it"]) == set(evaluate3.LEARNED_V31)
    md = report3.markdown_fold3("A", "t", metrics, result, rep)
    assert "Non-inferiority" in md
    best = torch.load(out / "FLOWD_seed0" / "best_state.pt", map_location="cpu", weights_only=False)["state"]
    runner = type("R", (), {"backbone_factory": lambda self, c: factory})()
    tables = {"mu": np.zeros(2560, np.float32), "W": np.zeros((2560, 128), np.float32)}
    artifact.export_checkpoint(
        out_dir=tmp_path / "ckpt", name="v31_s0", stage="A", best_state=best,
        encoder_factory=StageA31Hooks.encoder_factory(runner, contract), normalizer=b.tab.norm, tables=tables,
        incumbent=ROOT / "checkpoints/chronos2_mask_full", report_fields={},
        config_extra=StageA31Hooks.export_config(contract))
    config = json.loads((tmp_path / "ckpt" / "v31_s0" / "flow" / "flow_config.json").read_text())
    assert config["v3"]["contract_version"] == "v3.1" and config["v3"]["model_options"] == contract["model"]["options"]
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset3 import TOKEN_DIM
    delta = contract["model"]["options"]["token_linear_delta"]
    assert config["token_dim"] == TOKEN_DIM + (1 if delta else 0) == len(config["token_channels"])
