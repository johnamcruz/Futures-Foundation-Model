"""Production fit path and the real fold metrics under contract v2 (torch-free).

- ``Runner.fold_builder`` (stage A) and ``temporal.fold_builder_c`` (stage C) on the synthetic corpus:
  the normalizer, whitening, cutpoints and LIN statistics depend on training sessions only.
- ``evaluate.fold_metrics`` / ``temporal.fold_metrics_c`` on the v2 run set (secondary arms on seed 0):
  the primary test pairs FLOW seed k with SCALAR seed k. Only the ridge readout (torch) is stubbed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from flow_cause_synthetic import fold_record, make_builder, make_builder_c, make_corpus
from futures_foundation.finetune.classifiers.chronos2.flow_cause import dataset as ds
from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast as ff
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
from futures_foundation.finetune.classifiers.chronos2.flow_cause.features import SC
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import paired_skill, pinball_rows
from futures_foundation.orchestration.flow_cause import Paths, Runner

ROOT = Path(__file__).resolve().parents[1]


def _contract(stage):
    c = copy.deepcopy(load_contract(ROOT / f"configs/flow_cause/chronos2_flow_cause_stage_{stage}.json"))
    c["features"]["whiten_dim"] = 8
    c["evaluation"]["bootstrap_draws"] = 50
    return c


def _runner(tmp_path, monkeypatch, corpus, emb):
    paths = Paths(data_dir=tmp_path, store_root=tmp_path, parquet_root=tmp_path, parent=tmp_path,
                  base_snapshot=tmp_path, work_dir=tmp_path / "work", contracts_dir=ROOT / "configs/flow_cause")
    runner = Runner(paths, "fb", device="cpu")
    runner._corpus = corpus
    days = corpus.days.tolist()
    monkeypatch.setattr(runner, "sessions", lambda contract: {"calendar": days, "usable": days, "l2_gaps": []})
    monkeypatch.setattr(runner, "ensure_price_cache",
                        lambda contract: (emb, np.ones((corpus.n, ds.N_ANCHORS), bool)))
    return runner


def _fit_a(tmp_path, monkeypatch, corpus, emb):
    runner = _runner(tmp_path, monkeypatch, corpus, emb)
    builder, split, info, norm = runner.fold_builder(_contract("a_v2"), "t", fold_record())
    return builder, split, info, norm


def test_stage_a_fold_builder_fits_on_training_sessions_only(tmp_path, monkeypatch):
    corpus = make_corpus()
    emb = np.random.default_rng(1).normal(size=(corpus.n, ds.N_ANCHORS, 16)).astype(np.float32)
    b0, split, info0, norm0 = _fit_a(tmp_path / "a", monkeypatch, corpus, emb)
    held_out = corpus.index_of(list(split.validation) + list(split.test))
    changed = copy.deepcopy(corpus)
    changed.scal[held_out, :, SC["bv"]] *= 7.0                 # validation and test flow change
    changed.csv[held_out, :, :4] += 50.0                       # and their prices
    emb2 = emb.copy()
    emb2[held_out] = np.random.default_rng(9).normal(size=emb2[held_out].shape)
    b1, _, info1, norm1 = _fit_a(tmp_path / "b", monkeypatch, changed, emb2)
    assert norm1.sha256() == norm0.sha256()
    assert norm1.cut_abs_a == norm0.cut_abs_a and norm1.cut_a == norm0.cut_a
    assert info1["whitening_sha256"] == info0["whitening_sha256"]
    for k in ("mean", "std"):
        np.testing.assert_array_equal(b1.tab.lin_stats[k], b0.tab.lin_stats[k])
    train = corpus.index_of(split.train)[:3]                   # control: a training change does move them
    moved = copy.deepcopy(corpus)
    moved.scal[train, :, SC["bv"]] *= 7.0
    _, _, _, norm2 = _fit_a(tmp_path / "c", monkeypatch, moved, emb)
    assert norm2.sha256() != norm0.sha256()


def test_stage_c_fold_builder_fits_on_training_sessions_only(tmp_path, monkeypatch):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal import fold_builder_c
    corpus = make_corpus()
    emb = np.random.default_rng(1).normal(size=(corpus.n, ds.N_ANCHORS, 16)).astype(np.float32)

    def fit(path, corp, em):
        runner = _runner(path, monkeypatch, corp, em)
        return fold_builder_c(runner, _contract("c_v2"), "t", fold_record())

    b0, split, info0, norm0 = fit(tmp_path / "a", corpus, emb)
    held_out = corpus.index_of(list(split.validation) + list(split.test))
    changed = copy.deepcopy(corpus)
    changed.scal[held_out, :, SC["bv"]] *= 7.0
    changed.csv[held_out, :, :4] += 50.0
    emb2 = emb.copy()
    emb2[held_out] = np.random.default_rng(9).normal(size=emb2[held_out].shape)
    b1, _, info1, norm1 = fit(tmp_path / "b", changed, emb2)
    assert norm1.sha256() == norm0.sha256() and info1["whitening_sha256"] == info0["whitening_sha256"]
    assert b1.tab.size_stats == b0.tab.size_stats
    for k in ("mean", "std"):
        np.testing.assert_array_equal(b1.tab.lin_stats[k], b0.tab.lin_stats[k])
        np.testing.assert_array_equal(np.asarray(b1.tab.price_scale[k]), np.asarray(b0.tab.price_scale[k]))


def _write(fold_dir: Path, arm, seed, **arrays):
    d = fold_dir / f"{arm}_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "pred.npz", **arrays)
    (d / "report.json").write_text(json.dumps({"converged": True}))


def _skill_per_seed(flow, scal, y, days, k):
    return paired_skill([pinball_rows(flow[k], y)], [pinball_rows(scal[k], y)], days, draws=10)["point"]


def test_stage_a_fold_metrics_pairs_flow_k_with_scalar_k(tmp_path, monkeypatch):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a import StageAHooks
    contract = _contract("a_v2")
    contract["evaluation"]["min_slice_n"] = 5
    builder, _ = make_builder(make_corpus())
    rows = builder.tab.rows["test"]
    n, rng = len(rows["s"]), np.random.default_rng(0)
    q = {}
    for arm, seed in ff.plan(contract, StageAHooks):
        q[(arm, seed)] = np.sort(rows["r0"][:, None] * rng.uniform(0.2, 1.0) + rng.normal(size=(n, 13)), 1)
        _write(tmp_path, arm, seed, test_q=q[(arm, seed)], test_dz=np.zeros((n, 8), np.float16),
               test_zf=rng.normal(size=(n, 32)).astype(np.float32))
    monkeypatch.setattr(evaluate, "readout_losses", lambda run_dir, arm, seeds, b: [np.ones(n)] * len(seeds))
    monkeypatch.setattr(evaluate, "matched_pairs", lambda *a, **k: {"status": "stubbed"})
    monkeypatch.setattr(evaluate, "_lin_dz_losses", lambda b, dz: np.ones(n))
    metrics = evaluate.fold_metrics(tmp_path, builder, contract)
    seeds = contract["training"]["seeds"]
    flow = [q[("FLOW", k)] for k in seeds]
    scal = [q[("SCALAR", k)] for k in seeds]
    for k in seeds:
        assert metrics["primary"]["SCALAR"]["per_seed"][k] == pytest.approx(
            _skill_per_seed(flow, scal, rows["r0"], rows["day"], k))
    assert len(set(np.round(metrics["primary"]["SCALAR"]["per_seed"], 12))) == len(seeds)
    assert "S1_vs_PROXY" in metrics["secondary"]                 # single-seed secondaries are paired, not refused


def test_stage_c_fold_metrics_pairs_flow_k_with_scalar_k(tmp_path, monkeypatch):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal as tc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c import StageCHooks
    contract = _contract("c_v2")
    b, _ = make_builder_c(make_corpus())
    rows = b.tab.rows["test"]
    n, rng = len(rows["s"]), np.random.default_rng(1)
    q = {}
    for arm, seed in ff.plan(contract, StageCHooks):
        q[(arm, seed)] = np.sort(rows["y"][:, :, None] * rng.uniform(0.2, 1.0) + rng.normal(size=(n, 6, 13)), 2)
        _write(tmp_path, arm, seed, test_q=q[(arm, seed)], test_dz=np.zeros((n, 8), np.float16),
               test_zf=rng.normal(size=(n, 32)).astype(np.float32))
    monkeypatch.setattr(tc, "_readout_c", lambda *a, **k: {"point": 0.0, "lower": 0.0, "outcome": "FAIL"})
    metrics = tc.fold_metrics_c(tmp_path, b, contract)
    y = rows["y"][:, tc.PRIMARY]
    for k in contract["training"]["seeds"]:
        flow = pinball_rows(q[("FLOW-history", k)][:, tc.PRIMARY], y)
        scal = pinball_rows(q[("SCALAR-history", k)][:, tc.PRIMARY], y)
        expect = paired_skill([flow], [scal], rows["day"], draws=10)["point"]
        assert metrics["primary"]["SCALAR-history"]["per_seed"][k] == pytest.approx(expect)
