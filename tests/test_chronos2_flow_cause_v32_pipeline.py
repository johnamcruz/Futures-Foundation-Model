"""Contract v3.2 stage A fold end to end on CPU (CHRONOS_TORCH_TESTS=1; needs the pinned base snapshot): the v3.2 family
saves the learning curves, the fit rows' quantiles and the depth swap predictions (donor and shifted depth, forward and
reverse); the fold metrics carry the swap gate and its diagnostics; the decision and the smoke power run. The swap gate's
mutation test: a FLOWD trained with its depth zeroed reads no depth content and fails the gate."""
from __future__ import annotations

import copy
import json
from functools import partial

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from test_chronos2_flow_cause_v3_pipeline import BUDGET, ROOT, _factory, _keep_days, pytestmark  # noqa: F401

V32 = ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json"


def _builder(contract):
    corpus = make_corpus()
    b, _ = make_builder3(corpus, make_depth(corpus), options=contract["model"]["options"])
    b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
    b.tab.rows["test"] = _keep_days(b.tab.rows["test"], 5)
    b.tab.rows["validation"] = _keep_days(b.tab.rows["validation"], 1)
    return b


@pytest.fixture(scope="module")
def fold32(tmp_path_factory):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
    contract = copy.deepcopy(load_contract(V32))
    b = _builder(contract)
    contract["training"]["seeds"] = [0, 1]
    contract["evaluation"].update(bootstrap_draws=50, layer2_bootstrap_draws=20, min_slice_n=5)
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    out = tmp_path_factory.mktemp("v32fold")
    factory = _factory()
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import carry
    trainer = partial(train_arm, family=StageA32Family)
    budget = carry(BUDGET, contract["training"], required=True)     # v3.2 trains with the schedule, EMA and min epochs
    for arm, seed in fail_fast3.plan(contract, StageA32Hooks):
        trainer(arm=arm, seed=seed, builder=b, out_dir=out / f"{arm}_seed{seed}", budget=budget,
                weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
    return b, contract, out, factory


def test_v32_family_saves_curves_fit_q_and_swap_predictions(fold32):
    b, _, out, _ = fold32
    n = len(b.tab.rows["test"]["s"])
    with np.load(out / "FLOWD_seed0" / "pred.npz") as p:
        for key in ("test_q_swap", "test_rev_swap", "test_q_shift", "test_rev_shift", "fit_q"):
            assert key in p.files and len(p[key]) == (n if key != "fit_q" else len(p["fit_index"])), key
        assert not np.array_equal(p["test_q_swap"], p["test_q"])            # donor depth changes the output
    with np.load(out / "DEPTH_SHUF_seed0" / "pred.npz") as p:
        assert "test_q_swap" in p.files and "test_q_shift" not in p.files
    with np.load(out / "FLOW_seed0" / "pred.npz") as p:
        assert "test_q_swap" not in p.files
    history = json.loads((out / "FLOWD_seed0" / "history.json").read_text())["history"]
    assert all({"train_pinball_s1", "validation_pinball_s1"} <= set(h["curves"]) for h in history)
    assert all(h["lr_end"] > 0 and "lr_scale_next" in h for h in history)
    report = json.loads((out / "FLOWD_seed0" / "report.json").read_text())
    assert report["min_epochs"] == 20 and report["epochs_run"] == 2 and 0 < report["ema_decay"] < 1   # the cap (2) binds


def test_v32_metrics_decision_and_smoke_power(fold32):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision3, evaluate3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks, smoke_gate_reasons_v32
    b, contract, out, _ = fold32
    metrics = evaluate3.fold_metrics3(out, b, contract)
    assert metrics["contract_version"] == "v3.2"
    swap = metrics["depth_swap"]
    assert swap["seeds"] == [0, 1] and set(swap) >= {"forward", "reverse", "windows", "outcome", "sesoi_forward"}
    assert {"shifted_swap_forward", "flow_over_flowd_with_donor_depth"} <= set(metrics["swap_diagnostics"])
    assert metrics["depth_shuf_trained"]["outcome"] in {"PASS", "FAIL"}
    reports = {f"FLOWD_seed{s}": json.loads((out / f"FLOWD_seed{s}" / "report.json").read_text()) for s in (0, 1)}
    assert decision3.stage_a3_fold(metrics, reports)["outcome"] in {"PASS", "FAIL", "INCONCLUSIVE", "STOP"}
    power = StageA32Hooks.power(out, b, contract)
    assert {"depth_swap", "scorecard", "generalization_FLOWD_seed0", "depth_shuf_fed_real_depth"} <= set(power)
    assert power["tests"]["DEPTH_SHUF"]["gating"] is False
    assert isinstance(smoke_gate_reasons_v32(contract, power), list)


def test_a_flowd_trained_with_zeroed_depth_fails_the_swap_gate(fold32, tmp_path, monkeypatch):
    """The mutation: FLOWD whose depth inputs are zero (training and evaluation) cannot read the book's content, so
    real and donor depth give identical predictions and the swap gate fails."""
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
    _, contract, _, factory = fold32
    b = _builder(contract)
    real = b.depth_inputs
    monkeypatch.setattr(b, "depth_inputs", lambda src, t, spans: tuple(np.zeros_like(x) for x in real(src, t, spans)))
    for seed in (0, 1):
        train_arm(arm="FLOWD", seed=seed, builder=b, out_dir=tmp_path / f"FLOWD_seed{seed}", budget=BUDGET,
                  weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="z",
                  family=StageA32Family)
    out = evaluate3.swap_test(tmp_path, b, [0, 1], draws=50, sesoi=0.005)
    assert out["outcome"] == "FAIL" and out["forward"]["point"] == pytest.approx(0.0, abs=1e-6)
