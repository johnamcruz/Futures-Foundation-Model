"""End-to-end stage A and stage C code paths on the synthetic corpus (CPU, tiny budget).

Torch tests are gated by CHRONOS_TORCH_TESTS=1 and import torch in the body
(see tests/conftest.py). Needs the pinned Chronos-2 base snapshot.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from flow_cause_synthetic import make_builder, make_builder_c, make_corpus

ROOT = Path(__file__).resolve().parents[1]
REV = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
SNAP = Path(os.environ.get("FFM_FLOW_BASE_SNAPSHOT", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
                           / f"hub/models--autogluon--chronos-2-small/snapshots/{REV}"))
pytestmark = [
    pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1"),
    pytest.mark.skipif(not (SNAP / "model.safetensors").is_file(), reason="pinned base snapshot not available"),
]
BUDGET = {"batch_size": 8, "learning_rate": 3e-4, "weight_decay": 0.01, "max_epochs": 2, "patience": 3,
          "val_rows": 64, "readout_rows": 96, "steps_per_epoch": 2}


def _contract(name):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    c = copy.deepcopy(load_contract(ROOT / "configs/flow_cause" / name))
    c["training"]["seeds"] = [0, 1]
    c["evaluation"]["bootstrap_draws"] = 50
    return c


def _factory():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import load_flow_backbone
    cache = {}

    def make():
        if "b" not in cache:
            cache["b"] = load_flow_backbone(ROOT / "checkpoints/chronos2_mask_full", "cpu", REV, SNAP)
        return copy.deepcopy(cache["b"])
    return make


def test_stage_a_end_to_end(tmp_path):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision, evaluate, report
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import ARMS
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    contract = _contract("chronos2_flow_cause_stage_a_v1.json")
    corpus = make_corpus()
    builder, split = make_builder(corpus)
    # the synthetic whitening has 8 dims; the model expects 128: pad
    builder.tab.zw = np.concatenate([builder.tab.zw, np.zeros(builder.tab.zw.shape[:2] + (120,), np.float32)], -1)
    factory = _factory()
    for seed in (0, 1):
        for arm in ARMS:
            if arm == "LIN" and seed:
                continue
            out = train_arm(arm=arm, seed=seed, builder=builder, out_dir=tmp_path / f"{arm}_seed{seed}",
                            budget=BUDGET, weights=contract["objective"]["weights"], device="cpu",
                            backbone_factory=factory, identity="t")
            assert (tmp_path / f"{arm}_seed{seed}" / "done.json").is_file(), out
    assert not (tmp_path / "FLOW_seed0" / "trainer.pt").exists()        # trainer state discarded
    with np.load(tmp_path / "FLOW_seed0" / "pred.npz") as p:
        assert {"test_q", "test_zf", "fit_zf", "test_q_occ_ladder", "test_q_occ_sizes"} <= set(p.files)
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    contract["evaluation"]["min_slice_n"] = 5
    metrics = evaluate.fold_metrics(tmp_path, builder, contract)
    reports = {f"FLOW_seed{s}": json.loads((tmp_path / f"FLOW_seed{s}" / "report.json").read_text()) for s in (0, 1)}
    result = decision.stage_a_fold(metrics, reports)
    assert result["outcome"] in {"PASS", "FAIL", "INCONCLUSIVE", "STOP"}
    rep = report.stage_a_report(tmp_path, builder, contract, metrics, result, set(), None)
    assert "Stage A" in report.markdown_fold("A", "t", metrics, result, rep)


def test_stage_c_end_to_end(tmp_path):
    from functools import partial
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal as tc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_temporal
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.decision import stage_c_fold
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal_model import StageCFamily
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    b, split = make_builder_c(make_corpus())
    b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
    contract = _contract("chronos2_flow_cause_stage_c_v1.json")
    factory = _factory()
    trainer = partial(train_arm, family=StageCFamily)
    for seed in (0, 1):
        for arm in tc.ARMS_C:
            if arm == "LIN-history" and seed:
                continue
            trainer(arm=arm, seed=seed, builder=b, out_dir=tmp_path / f"{arm}_seed{seed}", budget=BUDGET,
                    weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    metrics = tc.fold_metrics_c(tmp_path, b, contract)
    result = stage_c_fold(metrics, {})
    rep = report_temporal.stage_c_report(tmp_path, b, contract, metrics, result)
    assert "along" in report_temporal.markdown_c("t", metrics, result, rep)



def test_checkpoint_export_roundtrip_and_mask_compatibility(tmp_path):
    """Export a stage A FLOW run in the Mask format, verify it, reload it, and check that the
    existing OHLCV consumer path on the exported directory returns the Mask embedding."""
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import fixture_tokens
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.inference import FlowCauseEncoder
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import FlowEncoder
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2 import _embed_worker
    contract = _contract("chronos2_flow_cause_stage_a_v1.json")
    corpus = make_corpus()
    builder, split = make_builder(corpus)
    builder.tab.zw = np.concatenate([builder.tab.zw, np.zeros(builder.tab.zw.shape[:2] + (120,), np.float32)], -1)
    factory = _factory()
    run = tmp_path / "FLOW_seed0"
    train_arm(arm="FLOW", seed=0, builder=builder, out_dir=run, budget=BUDGET,
              weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
    best = torch.load(run / "best_state.pt", map_location="cpu", weights_only=False)["state"]
    tables = {"mu": np.zeros(2560, np.float32), "W": np.zeros((2560, 128), np.float32)}
    report = artifact.export_checkpoint(
        out_dir=tmp_path / "ckpt", name="chronos2_flow_cause_a_ft_s0", stage="A", best_state=best,
        encoder_factory=lambda: FlowEncoder(factory()), normalizer=builder.tab.norm, tables=tables,
        incumbent=ROOT / "checkpoints/chronos2_mask_full",
        report_fields={"parent": {"path": "checkpoints/chronos2_mask_full",
                                  "sha256": "de8dc18eedbb975c06847938365befa5fe0d527ec9d5ff8a96628c5ce3fe9547"},
                       "base_revision": REV, "config": {"context_length": 256,
                                                         "timeframes": ["1min", "3min", "5min", "15min"]},
                       "data_identity_sha256": "0" * 64})
    ckpt = tmp_path / "ckpt" / "chronos2_flow_cause_a_ft_s0"
    rpath = tmp_path / "ckpt" / "chronos2_flow_cause_a_ft_s0.report.json"
    assert artifact.verify_checkpoint(ckpt, rpath)["checkpoint"]["sha256"] == report["checkpoint"]["sha256"]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        assert (ckpt / name).read_bytes() == (ROOT / "checkpoints/chronos2_mask_full" / name).read_bytes()
    # flow side reloads exactly
    enc = FlowCauseEncoder.load(ckpt, rpath, SNAP, device="cpu")
    trained = FlowEncoder(factory())
    trained.load_flow_state({k[4:]: v for k, v in best.items() if k.startswith("enc.")})
    tok, lad = fixture_tokens()
    with torch.no_grad():
        a = enc.model.encoder(torch.from_numpy(tok), torch.from_numpy(lad))
        b = trained.eval()(torch.from_numpy(tok), torch.from_numpy(lad))
    assert torch.allclose(a, b, atol=1e-5)
    # existing OHLCV consumer path on the exported directory == on the Mask checkpoint
    rng = np.random.default_rng(0)
    close = 15000 + np.cumsum(rng.normal(0, 2, 256))
    window = np.stack([close, close + 1, close - 1, close, rng.integers(100, 900, 256)])[None].astype(np.float32)
    from futures_foundation.finetune.classifiers.chronos2.ssl_stages import _runtime_pinned_adapter
    with _runtime_pinned_adapter(ROOT / "checkpoints/chronos2_mask_full", REV, SNAP) as pinned:
        old = next(_embed_worker.embed_window_chunks((window,), checkpoint=str(pinned)))
    with _runtime_pinned_adapter(ckpt, REV, SNAP) as pinned:          # the same pinning ffm-strategies does
        new = next(_embed_worker.embed_window_chunks((window,), checkpoint=str(pinned)))
    assert np.allclose(old, new, atol=1e-6)
    # read-only and never overwritten
    again = artifact.export_checkpoint(out_dir=tmp_path / "ckpt", name="chronos2_flow_cause_a_ft_s0", stage="A",
                                       best_state=best, encoder_factory=lambda: FlowEncoder(factory()),
                                       normalizer=builder.tab.norm, tables=tables,
                                       incumbent=ROOT / "checkpoints/chronos2_mask_full", report_fields={})
    assert again["checkpoint"]["sha256"] == report["checkpoint"]["sha256"]


@pytest.mark.parametrize("stage", ["A", "C"])
def test_v2_fail_fast_plan_end_to_end(tmp_path, stage):
    """Contract v2 on CPU: train exactly the fail-fast plan (secondary arms on seed 0 only), then the real
    fold metrics (single-seed controls paired via ``replicate``), the decision, layer 2 and the report."""
    from functools import partial
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision, evaluate, fail_fast, report
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_temporal
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal as tc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import StageAHooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c import StageCHooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal_model import StageCFamily
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    contract = _contract(f"chronos2_flow_cause_stage_{stage.lower()}_v2.json")
    contract["evaluation"]["collapse"]["effective_rank_min"] = 1
    contract["evaluation"]["min_slice_n"] = 5
    if stage == "A":
        b, _ = make_builder(make_corpus())
        hooks, trainer = StageAHooks, train_arm
    else:
        b, _ = make_builder_c(make_corpus())
        hooks, trainer = StageCHooks, partial(train_arm, family=StageCFamily)
    b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
    factory = _factory()
    runs = fail_fast.plan(contract, hooks)
    assert {s for a, s in runs if a not in (hooks.timing_arm, hooks.scalar_arm)} == {0}
    for arm, seed in runs:
        trainer(arm=arm, seed=seed, builder=b, out_dir=tmp_path / f"{arm}_seed{seed}", budget=BUDGET,
                weights=contract["objective"]["weights"], device="cpu", backbone_factory=factory, identity="t")
        assert (tmp_path / f"{arm}_seed{seed}" / "history.json").is_file() or arm == hooks.lin_arm
    assert not (tmp_path / f"PROXY{'' if stage == 'A' else '-history'}_seed1").exists()
    if stage == "A":
        metrics = evaluate.fold_metrics(tmp_path, b, contract)
        result = decision.stage_a_fold(metrics, {})
        rep = report.stage_a_report(tmp_path, b, contract, metrics, result, set(), None)
        md = report.markdown_fold("A", "t", metrics, result, rep)
    else:
        metrics = tc.fold_metrics_c(tmp_path, b, contract)
        result = decision.stage_c_fold(metrics, {})
        rep = report_temporal.stage_c_report(tmp_path, b, contract, metrics, result)
        md = report_temporal.markdown_c("t", metrics, result, rep)
    assert "error" not in rep["layer2"], rep["layer2"].get("error")
    assert md.splitlines()[2].startswith("## Did it learn the relationship?")
    assert result["outcome"] in {"PASS", "FAIL", "INCONCLUSIVE", "STOP"}
