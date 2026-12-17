"""Probe Atlas support for flow-cause checkpoints (CPU, torch-free).

Covers the schema registry, the embedding-source plumbing on the synthetic fixtures (decision
windows, the exact-ms join, flow-input controls, the atlas's own probe table and solver, paired
statistics), the non-flow retention check (bit identity), the fit-window guard and the
after-folds readiness rule.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from futures_foundation.finetune.classifiers.chronos2 import flow_cause_atlas as fa
from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
from futures_foundation.finetune.classifiers.chronos2.flow_cause.store import et_minute_ms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_cause_synthetic import make_builder, make_builder_c, make_corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVISION = "a" * 40


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _wrapper():
    return _load("chronos2_probe_atlas_flow", ROOT / "scripts" / "chronos" / "chronos2_probe_atlas.py")


def _atlas(monkeypatch):
    for key, value in {"FFM_ROOT": str(ROOT), "ATLAS_BACKBONE": "chronos2", "ATLAS_WINDOW": "256",
                       "ATLAS_EVAL_START": "2024-01-01"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("ATLAS_OUT", raising=False)
    return _load("chronos2_public_probe_atlas_test", ROOT / "scripts" / "probe_atlas.py")


# ----------------------------------------------------------------------------- schema registry
def test_both_flow_schemas_are_registered_with_their_stage_names():
    wrapper = _wrapper()
    for schema, stage in artifact.SCHEMA_STAGE.items():
        assert wrapper.CHRONOS2_STAGE_SCHEMAS[schema] == stage
    assert wrapper.CHRONOS2_STAGE_SCHEMAS["ffm_chronos2_flow_cause_masked_v1"] == "flow_cause_masked"
    assert wrapper.CHRONOS2_STAGE_SCHEMAS["ffm_chronos2_flow_cause_temporal_v1"] == "flow_cause_temporal"
    assert wrapper.CHRONOS2_STAGE_SCHEMAS["ffm_chronos2_mask_v1"] == "mask"     # existing entries kept


def _flow_checkpoint(tmp_path: Path, stage: str = "A", base_revision: str = REVISION) -> tuple[Path, Path]:
    ckpt = tmp_path / f"chronos2_flow_cause_{stage.lower()}_f0_s0"
    (ckpt / "flow").mkdir(parents=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "autogluon/chronos-2-small",
                                                          "peft_type": "LORA", "inference_mode": True}))
    (ckpt / "adapter_model.safetensors").write_bytes(b"mask-adapter")
    (ckpt / "flow" / "modules.safetensors").write_bytes(b"flow")
    report = {"schema": artifact.REPORT_SCHEMAS[stage], "stage": artifact.STAGE_NAME[stage], "status": "complete",
              "checkpoint": {"path": ckpt.name, "sha256": artifact.tree_sha256(ckpt)},
              "parent": {"sha256": "d" * 64}, "base_revision": base_revision,
              "config": {"context_length": 256, "timeframes": ["1min", "3min", "5min", "15min"]},
              "data_identity_sha256": "e" * 64}
    path = tmp_path / f"{ckpt.name}.report.json"
    path.write_text(json.dumps(report))
    return ckpt, path


@pytest.mark.parametrize("stage", ["A", "C"])
def test_stage_identity_accepts_a_flow_report_beside_the_checkpoint(tmp_path, stage):
    wrapper = _wrapper()
    ckpt, report = _flow_checkpoint(tmp_path, stage)
    identity = wrapper._stage_identity(str(ckpt), artifact.tree_sha256(ckpt), None, context_length=256)
    assert identity["stage_report_path"] == str(report.resolve())
    assert identity["base_revision"] == REVISION and identity["base_weights_sha256"] is None
    base = {"base_revision": REVISION, "base_weights_sha256": "w", "base_config_sha256": "c"}
    wrapper._validate_stage_base_identity(identity, base)                 # bound by revision
    with pytest.raises(SystemExit):
        wrapper._validate_stage_base_identity(identity, {**base, "base_revision": "b" * 40})


def test_stage_identity_refuses_a_drifted_flow_checkpoint(tmp_path):
    wrapper = _wrapper()
    ckpt, _ = _flow_checkpoint(tmp_path)
    with pytest.raises(SystemExit):
        wrapper._stage_identity(str(ckpt), "0" * 64, None, context_length=256)


# ------------------------------------------------------------------------ embedding sources
def test_embedding_sources_per_stage():
    assert fa.embedding_sources("A") == ("z_joint", "z_flow")
    assert fa.embedding_sources("C") == ("z_joint", "z_hist")
    assert fa.parse_sources("z_joint", "A") == ("z_joint",)
    with pytest.raises(ValueError):
        fa.parse_sources("z_hist", "A")                                   # stage A has no z_hist
    with pytest.raises(ValueError):
        fa.parse_sources("price", "C")                                    # the Mask arm is always the baseline


def test_decision_windows_follow_the_stage_grids_across_dst():
    for day in ("2024-01-10", "2024-07-10"):                              # EST and EDT
        d = pd.Timestamp(day).date()
        ms = lambda hhmm: et_minute_ms(d, hhmm)  # noqa: E731
        close = np.asarray([ms("09:34"), ms("09:35"), ms("16:00"), ms("16:01"), ms("10:29"), ms("10:30"),
                            ms("15:30"), ms("15:31")], np.int64)
        a = fa.in_decision_window(close, "A")
        c = fa.in_decision_window(close, "C")
        assert a.tolist() == [False, True, True, False, True, True, True, True]
        assert c.tolist() == [False, False, False, False, False, True, True, False]
    off_minute = np.asarray([et_minute_ms(pd.Timestamp("2024-01-10").date(), "10:30") + 30_000])
    assert not fa.in_decision_window(off_minute, "A").any()               # not on a minute boundary


def test_join_is_exact_and_an_off_by_one_minute_join_fails():
    flow_t = np.asarray([600_000, 660_000, 720_000], np.int64)
    atlas_close = np.asarray([660_000, 700_000, 720_000, 540_000], np.int64)
    assert fa.join_rows(atlas_close, flow_t).tolist() == [1, -1, 2, -1]
    shifted = fa.join_rows(atlas_close + 60_000, flow_t)                  # bar-open timestamps would leak
    assert shifted.tolist() != fa.join_rows(atlas_close, flow_t).tolist()
    with pytest.raises(ValueError):
        fa.join_rows(atlas_close, np.asarray([600_000, 600_000]))          # duplicate boundaries refused


def test_decision_close_is_bar_open_plus_timeframe():
    opens = pd.DatetimeIndex(["2024-01-10 14:30", "2024-01-10 14:45"], tz="UTC")
    assert fa.decision_close_ms(opens, "15min").tolist() == [
        int(pd.Timestamp("2024-01-10 14:45", tz="UTC").value // 1_000_000),
        int(pd.Timestamp("2024-01-10 15:00", tz="UTC").value // 1_000_000)]


# ----------------------------------------------------------------------------------- controls
def _batch_a():
    builder, _ = make_builder(make_corpus())
    rows = builder.tab.rows["train"]
    index = np.arange(6)
    return builder, builder.batch("train", index, "FLOW"), rows["t"][index], rows["s"][index]


def test_real_control_leaves_the_flow_batch_untouched():
    _, batch, t, s = _batch_a()
    out = fa.corrupt_flow_batch(batch, "real", [f"{a}|{b}" for a, b in zip(s, t)])
    for key in batch:
        assert np.array_equal(out[key], batch[key])


def test_shuffle_permutes_flow_minutes_per_row_and_keeps_price_inputs():
    _, batch, t, s = _batch_a()
    keys = [f"{a}|{b}" for a, b in zip(s, t)]
    out = fa.corrupt_flow_batch(batch, "shuffle", keys)
    again = fa.corrupt_flow_batch(batch, "shuffle", keys)
    for key in ("z0", "dz", "price", "r0"):
        assert np.array_equal(out[key], batch[key])                       # price side stays real
    assert np.array_equal(out["tok"], again["tok"])                       # deterministic by key
    assert not np.array_equal(out["tok"], batch["tok"])
    width = batch["tok"].shape[1]
    for i in range(len(keys)):
        assert sorted(map(tuple, out["tok"][i])) == sorted(map(tuple, batch["tok"][i]))
        # one permutation per row keeps each minute's token and ladder together
        perm = [next(j for j in range(width) if np.array_equal(out["tok"][i][k], batch["tok"][i][j])
                     and np.array_equal(out["lad"][i][k], batch["lad"][i][j])) for k in range(width)]
        assert sorted(perm) == list(range(width))
        assert np.array_equal(out["lad"][i][width:], batch["lad"][i][width:])   # order-free aggregate kept


def test_random_replaces_flow_inputs_with_keyed_noise():
    _, batch, t, s = _batch_a()
    keys = [f"{a}|{b}" for a, b in zip(s, t)]
    out = fa.corrupt_flow_batch(batch, "random", keys)
    other = fa.corrupt_flow_batch(batch, "random", [k + "x" for k in keys])
    assert out["tok"].shape == batch["tok"].shape and out["tok"].dtype == batch["tok"].dtype
    assert out["lad"].shape == batch["lad"].shape
    assert not np.array_equal(out["tok"], other["tok"])
    assert np.array_equal(out["tok"], fa.corrupt_flow_batch(batch, "random", keys)["tok"])
    assert np.array_equal(out["price"], batch["price"])


def test_controls_cover_stage_c_window_tokens():
    builder, _ = make_builder_c(make_corpus())
    rows = builder.tab.rows["train"]
    index = np.arange(3)
    batch = builder.batch("train", index, "FLOW-history")
    keys = [f"0|{x}" for x in rows["t"][index]]
    assert batch["tok"].shape[0] == len(index) * 12
    out = fa.corrupt_flow_batch(batch, "shuffle", keys)
    assert out["tok"].shape == batch["tok"].shape and not np.array_equal(out["tok"], batch["tok"])
    assert np.array_equal(out["orient"], batch["orient"])


def test_controlled_builder_wraps_any_builder():
    builder, batch, t, s = _batch_a()
    rows = {"t": builder.tab.rows["train"]["t"], "s": builder.tab.rows["train"]["s"]}
    wrapped = fa.ControlledBuilder(builder, "shuffle", rows, day="2021-06-20")
    out = wrapped.batch("train", np.arange(6), "FLOW")
    assert out["tok"].shape == batch["tok"].shape and not np.array_equal(out["tok"], batch["tok"])
    assert wrapped.tab is builder.tab                                    # other attributes delegate
    assert np.array_equal(fa.ControlledBuilder(builder, "real", rows, day="x").batch("train", np.arange(6), "FLOW")["tok"],
                          batch["tok"])
    with pytest.raises(ValueError):
        fa.ControlledBuilder(builder, "proxy", rows, day="x")


# ------------------------------------------------------------- the atlas's probes and solver
def _synthetic_pool(n_fit=2400, n_eval=900, seed=0):
    rng = np.random.default_rng(seed)
    n = n_fit + n_eval
    stamps = np.concatenate([
        pd.date_range("2021-06-01 15:00", periods=n_fit, freq="37min", tz="UTC").to_numpy(),
        pd.date_range("2024-01-03 15:00", periods=n_eval, freq="83min", tz="UTC").to_numpy()])
    fields = {
        "timestamp": stamps, "trend_dir": rng.choice([-1, 1], n), "is_start": rng.random(n) < .2,
        "ended": rng.random(n) < .2, "atr_pct": rng.random(n), "squeeze": rng.random(n) + .5,
        "vol_z": rng.normal(size=n), "day_pos": rng.random(n), "hour": rng.integers(13, 21, n).astype(float),
        "forward_return": rng.normal(size=n), "atr_forward": rng.random(n) + .7, "mv_strength": rng.random(n),
        "mv_expansion": rng.random(n) + .6, "mv_state": rng.integers(0, 4, n),
        "stream": np.asarray([f"NQ@{tf}" for tf in rng.choice(["1min", "3min", "5min", "15min"], n)]),
    }
    for h in (5, 10, 20, 50):
        fields[f"trend_strength_{h}"] = rng.random(n)
        fields[f"range_expansion_{h}"] = rng.random(n) + .6
        fields[f"future_direction_{h}"] = (rng.random(n) < .5).astype(np.float32)
    keys = [("NQ", "1min", i) for i in range(n)]
    return keys, fields


def test_probe_table_is_captured_from_the_atlas_itself(monkeypatch):
    atlas = _atlas(monkeypatch)
    original = atlas._fit_probe
    keys, fields = _synthetic_pool()
    probes, train, evaluate = fa.capture_probes(atlas, {}, keys, fields,
                                                eval_window=("2024-01-01", "2025-01-01"))
    assert atlas._fit_probe is original and atlas._load_pool is not None    # patches undone
    names = [p["name"] for p in probes]
    assert {"ret_vol_regime", "pred_fwd_direction", "pred_vol_expand", "pred_trend_h20"} <= set(names)
    assert train.sum() == 2400 and evaluate.sum() == 900
    assert str(atlas.EVAL_END) == str(pd.Timestamp("2026-01-01", tz="UTC"))   # globals restored
    for p in probes:
        assert fa.probe_role(p["name"]) in ("measured", "direction_not_success", "reported")


def test_probe_roles_mark_direction_as_not_a_success_criterion():
    for name in ("pred_fwd_direction", "ret_structural_direction", "pred_direction_h20", "pred_trend_direction_h5"):
        assert fa.probe_role(name) == "direction_not_success"
    for name in ("ret_vol_regime", "ret_squeeze", "ret_vol_surge", "ret_day_position", "ret_ny_session",
                 "pred_vol_expand", "pred_mv_trend_expansion", "pred_mv_noisy_expansion", "pred_mv_compression",
                 "pred_fwd_large_move", "pred_expansion_h10", "pred_trend_h20", "pred_mv_trend_weakening"):
        assert fa.probe_role(name) == "measured"


def test_probe_probabilities_reproduce_the_atlas_solver(monkeypatch):
    atlas = _atlas(monkeypatch)
    keys, fields = _synthetic_pool()
    probes, train, evaluate = fa.capture_probes(atlas, {}, keys, fields, eval_window=("2024-01-01", "2025-01-01"))
    rng = np.random.default_rng(3)
    probe = next(p for p in probes if p["name"] == "ret_vol_regime")
    emb = rng.normal(size=(len(keys), 16)).astype(np.float16)
    emb[:, 0] += probe["labels"].astype(np.float16)                       # some signal
    fitted = fa.fit_probe(atlas, probe, train, evaluate, emb, fields["stream"])
    assert fitted["atlas"]["auc"] == round(fitted["auc_exact"], 4)
    assert fitted["atlas"]["auc"] > 0.6 and len(fitted["prob"]) == fitted["atlas"]["n_eval"]


# --------------------------------------------------------------------------- paired statistics
def test_weighted_auc_matches_sklearn_and_identical_arms_have_zero_lift():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.random(400) < .4
    p = np.round(rng.random(400), 2)                                      # ties
    assert abs(fa.weighted_auc(y, p, np.ones((1, 400)))[0] - roc_auc_score(y, p)) < 1e-12
    w = rng.integers(0, 3, 400).astype(float)
    assert abs(fa.weighted_auc(y, p, w[None])[0] - roc_auc_score(y, p, sample_weight=w)) < 1e-12
    days = np.repeat(np.arange(40), 10)
    same = fa.paired_lift(y, p, p, days, draws=200)
    assert same["lift"] == 0 and same["se"] == 0
    better = fa.paired_lift(y, np.where(y, p + .3, p), p, days, draws=200)
    assert better["lift"] > 0 and better["se"] > 0 and better["lower"] <= better["lift"] <= better["upper"]


def test_verdict_needs_no_regression_and_gains_over_both_controls():
    def comp(lift, se, lower):
        return {"lift": lift, "se": se, "lower": lower}
    probe = {"role": "measured", "arms": {"mask": {"worst_stream_auc": .55}, "z_joint": {"worst_stream_auc": .56}},
             "vs_mask": {"z_joint": comp(.02, .005, .01)}, "worst_stream_se": {"z_joint": .01},
             "vs_controls": {"z_joint": {"shuffle": comp(.03, .005, .02), "random": comp(.04, .005, .03)}}}
    good = fa.verdict({"p": probe}, "z_joint")
    assert good["not_worse_than_mask"] and good["improves"] == ["p"]
    no_ctrl = json.loads(json.dumps(probe))
    no_ctrl["vs_controls"]["z_joint"]["shuffle"]["lower"] = -.01
    assert fa.verdict({"p": no_ctrl}, "z_joint")["improves"] == []
    worse = json.loads(json.dumps(probe))
    worse["arms"]["z_joint"]["worst_stream_auc"] = .52                    # -0.03 > SE 0.01
    assert not fa.verdict({"p": worse}, "z_joint")["not_worse_than_mask"]
    direction = json.loads(json.dumps(probe))
    direction["role"] = "direction_not_success"
    direction["vs_mask"]["z_joint"]["lift"] = -.2
    assert fa.verdict({"p": probe, "d": direction}, "z_joint")["not_worse_than_mask"]


# ----------------------------------------------------------------------------- retention check
def test_non_flow_streams_must_be_bit_identical():
    rng = np.random.default_rng(0)
    streams = np.asarray(["ES@1min", "NQ@1min", "GC@15min", "NQ@3min"] * 5)
    mask = rng.normal(size=(20, 8)).astype(np.float16)
    ok = fa.compare_retention(mask.copy(), mask, streams)
    assert ok["non_flow_bit_identical"] and ok["non_flow_rows"] == 10 and ok["flow_stream_rows"] == 10
    flow_row = mask.copy()
    flow_row[1, 0] += np.float16(0.5)                                    # an NQ row: reported, not the check
    r = fa.compare_retention(flow_row, mask, streams)
    assert r["non_flow_bit_identical"] and not r["flow_streams_bit_identical"]
    perturbed = mask.copy()
    perturbed[2, 3] = np.nextafter(perturbed[2, 3], np.float16(9))        # one ulp on GC
    bad = fa.compare_retention(perturbed, mask, streams)
    assert not bad["non_flow_bit_identical"] and bad["differing_streams"] == ["GC@15min"]
    with pytest.raises(ValueError):
        fa.compare_retention(mask[:3], mask, streams)


def test_retention_plan_embeds_through_two_different_directories(tmp_path):
    flow, _ = _flow_checkpoint(tmp_path)
    mask = tmp_path / "mask"
    mask.mkdir()
    plan = fa.retention_plan(flow, mask, controls=("real", "shuffle", "random"))
    assert [p["control"] for p in plan] == ["real", "real", "shuffle", "shuffle", "random", "random"]
    for control in ("real", "shuffle", "random"):
        pair = [p for p in plan if p["control"] == control]
        assert {p["checkpoint"] for p in pair} == {str(flow.resolve()), str(mask.resolve())}
        assert len({p["name"] for p in pair}) == 2
    with pytest.raises(ValueError):
        fa.retention_plan(flow, flow, controls=("real",))


def test_adapter_files_must_be_byte_copies_of_the_mask(tmp_path):
    flow, _ = _flow_checkpoint(tmp_path)
    mask = tmp_path / "mask"
    mask.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (mask / name).write_bytes((flow / name).read_bytes())
    assert fa.adapter_byte_identity(flow, mask)["identical"]
    (mask / "adapter_model.safetensors").write_bytes(b"perturbed")
    assert not fa.adapter_byte_identity(flow, mask)["identical"]


# ---------------------------------------------------------------- fit window, folds, no labels
def test_checkpoints_whose_fit_reaches_the_paired_eval_window_are_refused():
    window = ("2024-01-01", "2025-01-01")
    fa.check_fit_window({"flow": {"fold_info": {"train_last": "2023-10-01", "validation_last": "2023-12-29"}}}, window)
    with pytest.raises(ValueError):
        fa.check_fit_window({"flow": {"fold_info": {"train_last": "2024-09-01", "validation_last": "2024-12-31"}}},
                            window)
    with pytest.raises(ValueError):
        fa.check_fit_window({"flow": {}}, window)                         # unknown fit window: fail closed
    with pytest.raises(ValueError):
        fa.check_fit_window({"flow": {"fold_info": {"validation_last": "2023-12-29"}}}, ("2025-01-01", "2026-01-01"))


def test_paired_eval_window_stays_out_of_fold_3():
    assert fa.PAIRED_EVAL_WINDOW == ("2024-01-01", "2025-01-01")
    assert fa.PAIRED_FIT_WINDOW[0] == "2021-05-03" and fa.PAIRED_FIT_WINDOW[1] == fa.PAIRED_EVAL_WINDOW[0]


def test_after_folds_waits_for_terminal_dev_outcome_and_a_free_lock(tmp_path):
    units = {"A/0/decision": {"outcome": "PASS"}, "A/1/decision": {"outcome": "PASS"}}
    assert fa.dev_folds_finished({"units": units}, "A") is None
    units["A/2/decision"] = {"outcome": "PASS"}
    assert fa.dev_folds_finished({"units": units}, "A") is None           # retention_after not done yet
    units["A/retention_after"] = {"ok": True}
    assert fa.dev_folds_finished({"units": units}, "A") == "PASS"
    assert fa.dev_folds_finished({"units": {"A/0/decision": {"outcome": "FAIL"}}}, "A") == "FAIL"
    assert fa.dev_folds_finished({"units": {"A/pre_fold_stop": {"outcome": "STOP"}}}, "A") == "STOP"
    run = tmp_path / "run"
    run.mkdir()
    assert not fa.run_locked(run)
    (run / "lock.pid").write_text(str(os.getpid()))
    assert fa.run_locked(run)
    (run / "lock.pid").write_text("999999999")
    assert not fa.run_locked(run)


def test_exported_dev_checkpoints_are_listed_from_the_run_dir(tmp_path):
    for fold in ("0", "1", "2", "3"):
        ckpt = tmp_path / "stage_A" / f"fold_{fold}" / "checkpoints" / f"chronos2_flow_cause_a_f{fold}_s0"
        ckpt.mkdir(parents=True)
        (ckpt.parent / f"{ckpt.name}.report.json").write_text("{}")
    found = fa.dev_checkpoints(tmp_path, "A")
    assert [p.name for p, _ in found] == [f"chronos2_flow_cause_a_f{k}_s0" for k in ("0", "1", "2")]


def test_no_flow_cause_or_orchestrator_module_imports_the_atlas():
    pkg = ROOT / "futures_foundation/finetune/classifiers/chronos2/flow_cause"
    sources = list(pkg.glob("*.py")) + [ROOT / "futures_foundation/orchestration/flow_cause.py",
                                         ROOT / "futures_foundation/orchestration/flow_cause_cli.py"]
    for path in sources:
        assert "flow_cause_atlas" not in path.read_text(), path
    assert not (pkg / "flow_cause_atlas.py").exists()                     # outside the hashed package


# ------------------------------------------------------------ end-to-end plumbing (no torch)
class _FakeEncoder:
    """embed_day stand-in: boundaries every minute 14:35..21:00 UTC; one masked day."""
    control = "real"

    def __init__(self, masked_day):
        self.masked_day, self.calls = masked_day, []

    def embed_day(self, day, **kwargs):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.inference import SessionMasked
        self.calls.append((day, self.control))
        if day == self.masked_day:
            raise SessionMasked(day)
        t = pd.Timestamp(day + " 14:35", tz="UTC").value // 1_000_000 + 60_000 * np.arange(386)
        shift = {"real": 0.0, "shuffle": 1.0, "random": 2.0}[self.control]
        z = (t[:, None] % 997).astype(np.float32) + shift
        return {"timestamps_ms": t, "z_price": np.repeat(z, 4, 1), "z_flow": np.repeat(z, 2, 1),
                "z_joint": np.repeat(z, 3, 1)}


def test_flow_rows_join_per_control_and_masked_days_drop_for_every_control():
    days = ["2024-02-05", "2024-02-06"]
    close = np.asarray([pd.Timestamp(d + " 15:00", tz="UTC").value // 1_000_000 for d in days]
                       + [pd.Timestamp("2024-02-05 15:00:30", tz="UTC").value // 1_000_000], np.int64)
    enc = _FakeEncoder(masked_day="2024-02-06")
    out = fa.embed_flow_rows(enc, close, ("z_joint", "z_flow"), controls=fa.CONTROLS, embed_day_kwargs={},
                             log=lambda *_: None)
    assert out["matched"].tolist() == [True, False, False]
    assert out["skipped_days"] == [{"day": "2024-02-06", "reason": "SessionMasked('2024-02-06')"}]
    real, shuffle = out["embeddings"]["real"]["z_joint"], out["embeddings"]["shuffle"]["z_joint"]
    assert real.shape == (3, 3) and np.isnan(real[1:]).all()
    assert np.allclose(shuffle[0] - real[0], 1.0)
    assert out["z_price"].shape == (3, 4)


def test_paired_probes_score_every_arm_on_identical_rows(monkeypatch):
    atlas = _atlas(monkeypatch)
    keys, fields = _synthetic_pool()
    probes, train, evaluate = fa.capture_probes(atlas, {}, keys, fields, eval_window=fa.PAIRED_EVAL_WINDOW)
    probes = [p for p in probes if p["name"] in ("ret_vol_regime", "pred_fwd_direction", "pred_vol_expand")]
    rng = np.random.default_rng(0)
    n = len(keys)
    signal = probes[0]["labels"].astype(np.float32)
    arms = {"mask": {c: rng.normal(size=(n, 12)).astype(np.float16) for c in fa.CONTROLS},
            "z_joint": {c: rng.normal(size=(n, 6)).astype(np.float32) for c in fa.CONTROLS}}
    arms["z_joint"]["real"][:, 0] += 2 * signal
    days = fa.et_days(pd.DatetimeIndex(fields["timestamp"]).as_unit("ns").asi8 // 1_000_000)
    out = fa.paired_probes(atlas, probes, train, evaluate, arms, fields["stream"], days, draws=100)
    vol = out["probes"]["ret_vol_regime"]
    assert vol["role"] == "measured" and set(vol["arms"]) == {"mask", "z_joint"}
    assert vol["vs_mask"]["z_joint"]["lift"] > 0.1 and vol["vs_controls"]["z_joint"]["shuffle"]["lower"] > 0
    assert set(vol["controls"]["mask"]) == {"shuffle", "random"}
    assert out["probes"]["pred_fwd_direction"]["role"] == "direction_not_success"
    assert "ret_vol_regime" in out["verdicts"]["z_joint"]["improves"]
    assert "pred_fwd_direction" not in out["verdicts"]["z_joint"]["measured_probes"]
    assert set(vol["per_stream_lift"]["z_joint"]) <= {f"NQ@{tf}" for tf in ("1min", "3min", "5min", "15min")}


def test_cli_after_folds_is_not_ready_while_folds_run(tmp_path, monkeypatch, capsys):
    cli = _load("chronos2_flow_cause_atlas_cli", ROOT / "scripts" / "chronos" / "chronos2_flow_cause_atlas.py")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({"units": {"A/0/decision": {"outcome": "PASS"}}}))
    common = ["--base-snapshot", "b", "--data-dir", "d", "--l1-parquet", "p", "--labels", "l.npz"]
    args = cli.parser().parse_args(["after-folds", *common, "--run-id", "r1", "--stage", "A", "--work-dir", str(tmp_path)])
    assert cli.after_folds(args) == 3                                     # no outcome yet: nothing runs
    (run / "state.json").write_text(json.dumps({"units": {"A/0/decision": {"outcome": "FAIL"}}}))
    (run / "lock.pid").write_text(str(os.getpid()))
    assert cli.after_folds(args) == 3                                     # still running (GPU busy)
    (run / "lock.pid").unlink()
    called = []
    monkeypatch.setattr(cli, "run", lambda a, c, r, o: called.append(c.name))
    assert cli.after_folds(args) == 0 and called == []                    # no exported checkpoints
    ns = cli.parser().parse_args(["run", *common, "--checkpoint", "c", "--out-dir", "o"])
    assert ns.device == "mps" and ns.sources is None and ns.mask_checkpoint.name == "chronos2_mask_full"
