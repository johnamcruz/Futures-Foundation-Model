"""Contract v3 stage A fold end to end on CPU (CHRONOS_TORCH_TESTS=1; needs the pinned base snapshot):
the fail-fast plan's runs (tiny budget) on the synthetic corpus with synthetic depth, the fold metrics, the
decision, the layer-2 report, the stage summary and the checkpoint export."""
from __future__ import annotations

import copy
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth

ROOT = Path(__file__).resolve().parents[1]
REV = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
SNAP = Path(os.environ.get("FFM_FLOW_BASE_SNAPSHOT", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
                           / f"hub/models--autogluon--chronos-2-small/snapshots/{REV}"))
pytestmark = [
    pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1"),
    pytest.mark.skipif(not (SNAP / "model.safetensors").is_file(), reason="pinned base snapshot not available"),
]
BUDGET = {"batch_size": 8, "learning_rate": 3e-4, "weight_decay": 0.01, "max_epochs": 2, "patience": 3,
          "val_rows": 64, "readout_rows": 96, "steps_per_epoch": 2, "lin_train_stride": 4,
          "span_weights": {"1": 0.55, "2": 0.15, "3": 0.15, "5": 0.15}}


def _factory():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import load_flow_backbone
    cache = {}

    def make():
        if "b" not in cache:
            cache["b"] = load_flow_backbone(ROOT / "checkpoints/chronos2_mask_full", "cpu", REV, SNAP)
        return copy.deepcopy(cache["b"])
    return make


def _keep_days(rows: dict, n_days: int) -> dict:
    keep = np.isin(rows["day"], np.unique(rows["day"])[:n_days])
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in rows.items()}


@pytest.fixture(scope="module")
def fold(tmp_path_factory):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA3Hooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA3Family
    corpus = make_corpus()
    b, split = make_builder3(corpus, make_depth(corpus))
    b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
    b.tab.rows["test"] = _keep_days(b.tab.rows["test"], 5)             # CPU time: 5 test sessions (the layer-2 slices need >= 5 days)
    b.tab.rows["validation"] = _keep_days(b.tab.rows["validation"], 1)
    contract = copy.deepcopy(load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v3.json"))
    contract["training"]["seeds"] = [0, 1]
    contract["evaluation"].update(bootstrap_draws=50, layer2_bootstrap_draws=20, min_slice_n=5)
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    out = tmp_path_factory.mktemp("v3fold")
    factory = _factory()
    trainer = partial(train_arm, family=StageA3Family)
    runs = fail_fast3.plan(contract, StageA3Hooks)
    for arm, seed in runs:
        trainer(arm=arm, seed=seed, builder=b, out_dir=out / f"{arm}_seed{seed}", budget=BUDGET,
                weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
    return b, contract, out, factory, runs


def test_runs_write_both_directions_and_both_spans(fold):
    b, contract, out, _, runs = fold
    assert {a for a, _ in runs} == {"LIN", "FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF", "GEOM", "PRICE"}
    n = len(b.tab.rows["test"]["s"])
    with np.load(out / "FLOWD_seed0" / "pred.npz") as p:
        assert {"test_q", "test_q_s5", "test_rev", "test_rev_s5", "test_zf", "test_zr", "test_dz", "fit_zf", "fit_zr",
                "fit_index"} <= set(p.files)
        assert p["test_q"].shape == (n, 13) and p["test_rev"].shape == (n, 10)
    with np.load(out / "GEOM_seed0" / "pred.npz") as p:
        assert "test_rev" not in p.files and "test_q_s5" in p.files
    with np.load(out / "LIN_seed0" / "pred.npz") as p:
        assert {"test_q", "test_q_s5", "lind_test_q", "lind_test_q_s5", "rev_lin_test", "rev_price_test",
                "rev_lin_test_s5", "rev_price_test_s5", "lin_ofi_test_q", "lin_ofi_depth_test_q",
                "lin_ofi_p_test_q", "lin_ofi_depth_p_test_q", "lin_ofi_depth_p_test_q_s5"} <= set(p.files)
    rep = json.loads((out / "LIN_seed0" / "report.json").read_text())
    assert isinstance(rep["converged"], bool) and isinstance(rep["converged_noninferiority_baseline"], bool)
    assert {"LIN_s1", "LIND_s5", "LIN_OFI_DEPTH_P_s1", "LIN_OFI_s5", "REV_LIN_s1", "REV_PRICE_s5"} <= set(rep["fits"])
    history = json.loads((out / "FLOWD_seed0" / "history.json").read_text())["history"]
    assert "reverse" in history[0]["train"]


def test_best_state_restores_the_depth_module(fold):
    """The selected state (depth module included) reproduces the saved test predictions."""
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import build_model3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import _load_trainable, to_device
    b, _, out, factory, _ = fold
    best = torch.load(out / "FLOWD_seed0" / "best_state.pt", map_location="cpu", weights_only=False)["state"]
    assert any(k.startswith("enc.depth_net.") for k in best)
    model = build_model3("FLOWD", factory, "cpu")
    _load_trainable(model, best)
    model.eval()
    with torch.no_grad():
        q = model(to_device(b.batch("test", np.arange(16), "FLOWD", reverse=False), "cpu"))[0].numpy()
    with np.load(out / "FLOWD_seed0" / "pred.npz") as p:
        np.testing.assert_allclose(q, p["test_q"][:16], atol=1e-4)


def test_metrics_decision_report_summary(fold, tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision3, evaluate3, report3
    b, contract, out, _, _ = fold
    metrics = evaluate3.fold_metrics3(out, b, contract)
    reports = {f"FLOWD_seed{s}": json.loads((out / f"FLOWD_seed{s}" / "report.json").read_text()) for s in (0, 1)}
    result = decision3.stage_a3_fold(metrics, reports)
    assert result["outcome"] in {"PASS", "FAIL", "INCONCLUSIVE", "STOP"}
    assert set(metrics["primary_forward"]) == set(evaluate3.FORWARD_PRIMARY)
    assert set(metrics["primary_reverse"]) == set(evaluate3.REVERSE_PRIMARY)
    assert set(metrics["learned_it"]) - {"reported", "gating"} == set(evaluate3.LEARNED) and len(metrics["impact"]["bins"]) == 5
    assert metrics["learned_it"]["gating"] == list(evaluate3.LEARNED)          # contract v3: every item gates
    assert {"ofi_from_zf_FLOWD_vs_FLOW_zf", "ofi_from_zrev_vs_Zw(t-1)"} <= set(metrics["learned_it"]["reported"])
    ni = metrics["noninferiority"]["forward"]
    assert ni["baseline"] == "LIN_OFI_DEPTH_P" and np.isclose(ni["delta"], 0.02 * ni["baseline_skill_over_reference"])
    assert 0 <= metrics["zero_move_share_test"] <= 1
    rep = report3.stage_a3_report(out, b, contract, metrics, result)
    l2 = rep["layer2"]
    assert {"use_it", "absorption_vs_translation", "vacuum", "effect_to_cause", "leak_diagnostic",
            "learning_curves"} <= set(l2)
    assert l2["impact_plot"] and Path(l2["impact_plot"]).is_file()
    assert {"FLOWD", "FLOW", "REV_LIN", "REV_PRICE"} <= set(l2["effect_to_cause"]["aggression"].get("arms", {}))
    md = report3.markdown_fold3("A", "t", metrics, result, rep)
    assert md.splitlines()[2].startswith("## Did the model learn the relationship well enough to use it?")
    assert "Leak diagnostic" in md and "Non-inferiority" in md
    assert "not available" not in md.split("## Decision")[0]
    summary = report3.stage_summary_section3("A", {"0": out})
    assert "| 0 |" in summary[4] and "not available" not in summary[4]
    from futures_foundation.orchestration.flow_cause import _layer2_summary
    (tmp_path / "fold_0").mkdir()
    (tmp_path / "fold_0" / "report.json").write_text((out / "report.json").read_text())
    assert "contract v3" in _layer2_summary(tmp_path, "A", {"folds": {"0": {}}})[0]
    assert "not available" not in "\n".join(_layer2_summary(tmp_path, "A", {"folds": {"0": {}}}))


def test_checkpoint_export_carries_the_depth_encoder(fold, tmp_path):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import FlowEncoder3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA3Hooks
    b, contract, out, factory, _ = fold
    best = torch.load(out / "FLOWD_seed0" / "best_state.pt", map_location="cpu", weights_only=False)["state"]
    tables = {"mu": np.zeros(2560, np.float32), "W": np.zeros((2560, 128), np.float32)}
    artifact.export_checkpoint(
        out_dir=tmp_path / "ckpt", name="v3_s0", stage="A", best_state=best,
        encoder_factory=lambda: FlowEncoder3(factory(), use_depth=True), normalizer=b.tab.norm, tables=tables,
        incumbent=ROOT / "checkpoints/chronos2_mask_full", report_fields={}, config_extra=StageA3Hooks.export_config(contract))
    config = json.loads((tmp_path / "ckpt" / "v3_s0" / "flow" / "flow_config.json").read_text())
    assert config["v3"]["contract_version"] == "v3" and config["v3"]["depth_inputs"]["hidden_minutes_keep"] == []
    from safetensors.numpy import load_file
    modules = load_file(str(tmp_path / "ckpt" / "v3_s0" / "flow" / "modules.safetensors"))
    heads = load_file(str(tmp_path / "ckpt" / "v3_s0" / "flow" / "heads.safetensors"))
    assert any(k.startswith("depth_net.") for k in modules) and any(k.startswith("head.rev.") for k in heads)
    assert not any(k.startswith("temporal.") for k in modules)
