"""The depth checkpoint's loader (contract v3 and later): what it refuses, the row rule it shares with training, and
(torch, CHRONOS_TORCH_TESTS=1) that export -> load -> one session alone reproduces the trained model's own outputs."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset3 as ds3
from futures_foundation.finetune.classifiers.chronos2.flow_cause import inference3
from test_chronos2_flow_cause_v3_pipeline import BUDGET, REV, ROOT, SNAP
from test_chronos2_flow_cause_v3_pipeline import pytestmark as TORCH

FIELDS = ("present", "scal", "sizes", "ladder", "touch", "csv", "agg_ladder", "agg")


def _one(corpus, depth, i):
    return (ds.Corpus(days=corpus.days[i:i + 1], **{k: getattr(corpus, k)[i:i + 1] for k in FIELDS}),
            {k: v[i:i + 1] for k, v in depth.items()})


@pytest.mark.parametrize("v3", [
    {"contract_version": "v4", "model_options": {}}, {"model_options": {}}, {"contract_version": "v3.2"},
    {"contract_version": "v3", "model_options": {"alpha_init": 1.0}}])
def test_an_unknown_contract_or_missing_options_is_refused(v3):
    with pytest.raises(ValueError):
        inference3.model_options({"v3": v3})


def test_the_config_alone_decides_which_loader_reads_a_checkpoint(tmp_path):
    (tmp_path / "flow").mkdir()
    for config, expected in (({}, False), ({"v3": {"contract_version": "v3.2"}}, True)):
        (tmp_path / "flow" / "flow_config.json").write_text(json.dumps(config))
        assert inference3.is_v3(tmp_path) is expected


def test_another_days_depth_is_refused():
    enc = object.__new__(inference3.FlowCauseEncoder3)
    for depth in ({"day": "2024-03-04"}, {}):
        with pytest.raises(ValueError, match="not 2024-03-05"):
            enc.embed_day("2024-03-05", store_root="", parquet_root="", bars={}, roll_adjustments=[], depth=depth)


def test_one_session_alone_keeps_the_rows_training_kept():
    corpus = make_corpus()
    depth = make_depth(corpus)
    i = int(corpus.index_of(["2021-06-22"])[0])
    depth["valid"][i, 200] = False                 # drops the 64 decisions whose window holds minute 200
    depth["ad"][i, 400] = 0.0
    corpus.csv[i, 300] = np.nan
    b, _ = make_builder3(corpus, depth)
    rows = b.tab.rows["test"]
    kept = rows["t"][rows["s"] == i]
    donor = int(rows["donor"][rows["s"] == i][0])
    c1, d1 = _one(corpus, depth, i)
    own, _ = ds3.valid_rows3(c1, d1, np.ones((1, ds.N_ANCHORS), bool))
    t = ds3.DECISIONS[own[0]]
    assert donor != i and 0 < len(t) < len(ds3.DECISIONS)
    assert np.array_equal(t, kept)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from functools import partial
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import load_flow_backbone
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import lora_config
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import train_arm
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
    from test_chronos2_flow_cause_v32_pipeline import V32, _builder
    contract = copy.deepcopy(load_contract(V32))
    options = contract["model"]["options"]
    assert options["lora_rank"] != 8               # a rank other than the v2 loader's
    b, out, parent = _builder(contract), tmp_path_factory.mktemp("exported"), ROOT / "checkpoints/chronos2_mask_full"

    class Runner:
        @staticmethod
        def backbone_factory(_):
            return partial(load_flow_backbone, parent, "cpu", REV, SNAP, lora_config(options))
    train_arm(arm="FLOWD", seed=0, builder=b, out_dir=out / "run", budget=BUDGET, weights=contract["objective"]["weights"],
              device="cpu", backbone_factory=Runner.backbone_factory(contract), identity="t", family=StageA32Family)
    tab = b.tab
    tables = {"mu": np.zeros(2560, np.float32), "W": np.zeros((2560, 128), np.float32),
              **{f"depth_{k}_scale": np.asarray(tab.depth_scale[k]) for k in ("bin", "rel", "touch")},
              "rev_mean": np.asarray(tab.rev_stats["mean"]), "rev_std": np.asarray(tab.rev_stats["std"]),
              "delta_scale": np.asarray([tab.delta_scale])}
    best = torch.load(out / "run" / "best_state.pt", map_location="cpu", weights_only=False)["state"]
    artifact.export_checkpoint(
        out_dir=out, name="ckpt", stage="A", best_state=best, encoder_factory=StageA32Hooks.encoder_factory(Runner, contract),
        normalizer=tab.norm, tables=tables, incumbent=parent, config_extra=StageA32Hooks.export_config(contract),
        report_fields={"parent": {"sha256": "x"}, "base_revision": REV})
    return b, out


@pytest.mark.skipif(any(m.args[0] for m in TORCH), reason="set CHRONOS_TORCH_TESTS=1 and provide the base snapshot")
def test_an_exported_depth_checkpoint_reproduces_the_trained_model(exported):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.inference import FlowCauseEncoder
    b, out = exported
    enc = FlowCauseEncoder.load(out / "ckpt", out / "ckpt.report.json", SNAP, device="cpu")
    assert isinstance(enc, inference3.FlowCauseEncoder3)
    rows = b.tab.rows["test"]
    i = int(rows["s"][0])
    mine = np.flatnonzero(rows["s"] == i)
    c1, d1 = _one(b.c, b.d, i)
    got = enc.predict_session(c1, d1, np.ones((1, ds.N_ANCHORS), bool), b.tab.zw[i:i + 1])
    pick = np.searchsorted(got["valid_boundaries"], rows["t"][mine])
    assert np.array_equal(got["valid_boundaries"][pick], rows["t"][mine])
    with np.load(out / "run" / "pred.npz") as pred:              # written by training, before the export
        for key, saved in (("z_flow", "test_zf"), ("z_rev", "test_zr"), ("q", "test_q"), ("rev", "test_rev")):
            assert np.allclose(got[key][pick], pred[saved][mine], atol=2e-4), key
        assert not np.allclose(pred["test_q"][mine], pred["test_q_swap"][mine], atol=2e-4)   # the check can fail
    assert np.allclose(got["r0"][pick], rows["r0"][mine])
    assert np.allclose(got["rev_y"][pick], b.batch("test", mine, "FLOWD")["rev_y"], atol=1e-5)


@pytest.mark.skipif(any(m.args[0] for m in TORCH), reason="set CHRONOS_TORCH_TESTS=1 and provide the base snapshot")
def test_a_subclass_is_refused_rather_than_ignored(exported):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.inference import FlowCauseEncoder

    class Controlled(FlowCauseEncoder):
        pass
    with pytest.raises(ValueError, match="Controlled"):
        Controlled.load(exported[1] / "ckpt", exported[1] / "ckpt.report.json", SNAP, device="cpu")
