"""Layer-2 learning measurements (report only, torch-free): planted-effect and null fixtures.

The fixtures are a 2x2 of "effect in the data" x "the FLOW arm can see its driver". Every
arm is a conditional-quantile model of r0 on what that arm can see; each seed of each arm is
refit on its own resample of the training days (seed variance = estimation variance, as with
real retraining), and scored on the test days. All arms see a per-row scale s (the stand-in for
the hidden-window geometry every real arm shares) and every control sees the effort decile, so
in the null fixtures FLOW's only extra input carries nothing. A per-day shock makes rows within
a day dependent (the case the day-block bootstrap exists for).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_learning as rl
from futures_foundation.finetune.classifiers.chronos2.flow_cause.report_plot import encode_png
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import QUANTILES

ROOT = Path(__file__).resolve().parents[1]
DRAWS = 200
Q = np.asarray(QUANTILES)


def _cell_quantiles(key_train, u_train, key_test):
    """Empirical quantiles of u per cell key (train), looked up for the test keys."""
    out = np.empty((len(key_test), len(Q)))
    pooled = np.quantile(u_train, Q)
    for k in np.unique(key_test):
        sel = key_train == k
        out[key_test == k] = np.quantile(u_train[sel], Q) if sel.sum() >= 20 else pooled
    return out


def make_fixture(*, effect: bool, flow_sees_driver: bool, seed: int = 0, n_days: int = 160, per_day: int = 60,
                 absorb: float = 0.9, vacuum: float = 3.0):
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day_id = np.repeat(np.arange(n_days), per_day)
    day = np.asarray([f"2021-{1 + d // 28:02d}-{1 + d % 28:02d}" for d in range(n_days)])[day_id]
    a = rng.standard_t(3, n) * 200.0
    v = rng.gamma(2.0, 400.0, n)
    s = np.exp(0.3 * rng.normal(size=n))                       # visible to every arm
    shock = np.exp(0.4 * rng.normal(size=n_days))[day_id]      # unseen per-day noise level
    train = day_id < n_days // 2
    abs_a = np.abs(a)
    hi = abs_a > np.quantile(abs_a[train], 0.8)
    lo = abs_a <= np.quantile(abs_a[train], 1 / 3)
    z_abs = rng.random(n) < np.where(hi, 0.7, 0.1)               # absorbed windows
    z_vac = (rng.random(n) < 0.2) & lo                           # vacuum windows (weak effort, big move)
    lam, noise = 0.004, 0.5 * s * shock * rng.normal(size=n)
    if effect:
        r0 = lam * a * (1 - absorb * z_abs) + vacuum * z_vac * np.sign(rng.normal(size=n)) + noise
    else:
        r0 = lam * a + noise
    # what FLOW sees: the true drivers, or independent copies with the same marginals
    seen_abs = z_abs if flow_sees_driver else rng.random(n) < np.where(hi, 0.7, 0.1)
    seen_vac = z_vac if flow_sees_driver else (rng.random(n) < 0.2) & lo
    cut_a = np.quantile(a[train], np.arange(1, 10) / 10)
    dec = np.searchsorted(cut_a, a)
    ter_v = np.searchsorted(np.quantile(v[train], [1 / 3, 2 / 3]), v)
    shuf = np.random.default_rng(seed + 50).permutation(n)
    flow_key = dec * 4 + seen_abs * 2 + seen_vac
    keys = {"FLOW": flow_key, "SCALAR": dec * 3 + ter_v, "PROXY": dec * 3 + ter_v[shuf], "GEOM": dec,
            "SHUF": dec * 4 + (flow_key % 4)[shuf]}             # SHUF: another row's flow, fit and test
    te = ~train
    train_days = np.unique(day_id[train])
    preds = {}
    for j, (arm, key) in enumerate(keys.items()):
        preds[arm] = []
        for k in range(3):
            pick = np.random.default_rng([seed, j, k]).choice(train_days, len(train_days))
            idx = np.concatenate([np.flatnonzero(day_id == d) for d in pick])
            preds[arm].append(_cell_quantiles(key[idx], (r0 / s)[idx], key[te]) * s[te, None])
    # LIN (deterministic, one run): least-squares slope on A, residual quantiles scaled by s
    slope = np.polyfit(a[train], r0[train], 1)
    res = (r0[train] - np.polyval(slope, a[train])) / s[train]
    preds["LIN"] = [np.polyval(slope, a[te])[:, None] + np.quantile(res, Q)[None] * s[te, None]]
    norm = SimpleNamespace(cut_a=cut_a.tolist(), cut_abs_a=np.quantile(abs_a[train], np.arange(1, 10) / 10).tolist(),
                           cut_abs_a_terciles=np.quantile(abs_a[train], [1 / 3, 2 / 3]).tolist(),
                           cut_volume_terciles=np.quantile(v[train], [1 / 3, 2 / 3]).tolist())
    rows = {"A": a[te], "V": v[te], "r0": r0[te], "day": day[te]}
    return rows, norm, preds


def _discrimination(rows, norm, preds):
    scores = {arm: [rl.expected_abs(q) for q in v] for arm, v in preds.items()}
    strong, weak = rl.input_slices(rows["A"], norm)
    y = np.abs(rows["r0"])
    return (rl.slice_discrimination(scores, y, rows["day"], strong, candidate="FLOW", draws=DRAWS),
            rl.slice_discrimination(scores, y, rows["day"], weak, candidate="FLOW", draws=DRAWS))


def _shown(block, ctrl, stat="spearman"):
    return rl._shown(block["FLOW_minus"][ctrl][stat])


@pytest.fixture(scope="module")
def planted():
    return make_fixture(effect=True, flow_sees_driver=True)


def test_detects_planted_absorption_and_vacuum(planted):
    strong, weak = _discrimination(*planted)
    for ctrl in ("SCALAR", "LIN", "PROXY", "GEOM", "SHUF"):
        assert _shown(strong, ctrl), (ctrl, strong["FLOW_minus"][ctrl])
        assert _shown(strong, ctrl, "concordance"), ctrl
        assert _shown(weak, ctrl), (ctrl, weak["FLOW_minus"][ctrl])


def test_detects_a_modest_planted_effect():
    strong, weak = _discrimination(*make_fixture(effect=True, flow_sees_driver=True, seed=5, absorb=0.35, vacuum=1.0))
    for ctrl in ("SCALAR", "GEOM", "SHUF"):
        assert _shown(strong, ctrl), (ctrl, strong["FLOW_minus"][ctrl])
        assert _shown(weak, ctrl), (ctrl, weak["FLOW_minus"][ctrl])
        assert strong["FLOW_minus"][ctrl]["spearman"]["point"] < 0.35       # not a saturated effect


@pytest.mark.parametrize("effect,sees", [(False, True), (True, False)], ids=["no-effect", "flow-blind"])
def test_null_fixtures_false_positive_rate(effect, sees):
    """Across 20 seeds the null 'shown' rate stays near the one-sided 5% level for every control."""
    hits = {}
    for sd in range(200, 220):
        strong, weak = _discrimination(*make_fixture(effect=effect, flow_sees_driver=sees, seed=sd,
                                                     n_days=100, per_day=50))
        for ctrl in ("SCALAR", "LIN", "GEOM", "SHUF", "PROXY"):
            hits[ctrl] = hits.get(ctrl, 0) + _shown(strong, ctrl) + _shown(weak, ctrl)
    for ctrl in ("SCALAR", "GEOM", "SHUF", "PROXY"):
        assert hits[ctrl] <= 4, hits                   # <= 4 of 40 slice tests (10%; nominal 5%)
    assert hits["LIN"] <= 4 or not effect, hits        # LIN lacks the decile cells: only a no-effect null


def test_shuffling_flow_predictions_kills_detection(planted):
    rows, norm, preds = planted
    rng = np.random.default_rng(9)
    perm = rng.permutation(len(rows["r0"]))
    shuffled = dict(preds) | {"FLOW": [q[perm] for q in preds["FLOW"]]}
    strong, weak = _discrimination(rows, norm, shuffled)
    assert not _shown(strong, "SCALAR") and not _shown(weak, "SCALAR")


def test_slices_come_from_inputs_only(planted):
    rows, norm, _ = planted
    strong, weak = rl.input_slices(rows["A"], norm)
    permuted = dict(rows) | {"r0": np.random.default_rng(0).permutation(rows["r0"])}
    s2, w2 = rl.input_slices(permuted["A"], norm)
    assert (strong == s2).all() and (weak == w2).all()
    import inspect
    assert list(inspect.signature(rl.input_slices).parameters) == ["effort", "norm"]


def test_day_bootstrap_draws_whole_days_and_resamples_seeds():
    days = np.repeat(np.arange(30), 7)
    rows_of_day = {d: set(np.flatnonzero(days == d)) for d in range(30)}
    seen_seed_sets = set()
    for idx, seeds in rl.DayBootstrap(days, 3, draws=50, seed=0):
        assert len(idx) == len(days)
        for d in np.unique(days[idx]):
            count = int((days[idx] == d).sum())
            assert count % 7 == 0 and set(idx[days[idx] == d]) == rows_of_day[d]      # whole days only
        seen_seed_sets.add(tuple(seeds))
    assert len(seen_seed_sets) > 1                    # seeds are resampled, not fixed


def test_seed_disagreement_widens_the_interval_and_blocks_shown():
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(60), 40)
    y = rng.random(len(days))
    good = y + rng.normal(0, 0.3, len(y))
    bad = rng.random(len(y))
    ctrl = [rng.random(len(y))]
    same = rl.rank_discrimination({"F": [good] * 3, "C": ctrl}, y, days, candidate="F", draws=200)
    mixed = rl.rank_discrimination({"F": [good, bad, good], "C": ctrl}, y, days, candidate="F", draws=200)
    w = lambda r: r["F_minus"]["C"]["spearman"]["upper"] - r["F_minus"]["C"]["spearman"]["lower"]
    assert w(mixed) > 3 * w(same)
    assert rl._shown(same["F_minus"]["C"]["spearman"])
    assert not rl._shown({"point": 0.3, "lower": 0.1, "upper": 0.5, "all_seeds_positive": False})


def test_day_blocks_widen_the_interval_under_within_day_dependence():
    """With a shared per-day component, an iid row bootstrap would be too narrow."""
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(40), 50)
    day_effect = rng.normal(size=40)[days]
    y = day_effect + 0.2 * rng.normal(size=len(days))
    f = [day_effect + rng.normal(size=len(days)) for _ in range(3)]
    c = [rng.normal(size=len(days))]
    blocked = rl.rank_discrimination({"F": f, "C": c}, y, days, candidate="F", draws=200)
    iid = rl.rank_discrimination({"F": f, "C": c}, y, np.arange(len(days)), candidate="F", draws=200)
    w = lambda r: r["F_minus"]["C"]["spearman"]["upper"] - r["F_minus"]["C"]["spearman"]["lower"]
    assert w(blocked) > 2 * w(iid)


def _fold_from_fixture(tmp_path, rows, norm, preds, *, stage="A"):
    """Write a fixture's predictions as the runs' pred.npz/report.json (stage A or C layout)."""
    seeds = [0, 1, 2]
    for arm, runs in preds.items():
        name = arm if stage == "A" else f"{arm}-history".replace("GEOM-history", "PRICE-history")
        for k, q in enumerate(runs):
            d = tmp_path / f"{name}_seed{k}"
            d.mkdir(parents=True)
            if stage == "C":       # targets d5 d15 d30 m5 m15 m30: d15 <- r0 quantiles, m15 <- |r0|; others noise
                junk = np.sort(np.random.default_rng(k).normal(size=q.shape), 1)
                q = np.stack([junk, q, junk, junk, np.sort(np.abs(q), 1), junk], 1)
            np.savez(d / "pred.npz", test_q=q)
            (d / "report.json").write_text(json.dumps({"history": _history([1.0, 0.9])}))
    y = rows["r0"]
    test = dict(rows, s=np.arange(len(y)))
    if stage == "C":
        noise = np.random.default_rng(5).normal(size=len(y))
        test = dict(test, pressure=rows["A"], y=np.stack([noise, y, noise, noise, np.abs(y), noise], 1))
    builder = SimpleNamespace(tab=SimpleNamespace(rows={"test": test}, norm=norm))
    lin = "LIN" if stage == "A" else "LIN-history"
    scal = "SCALAR" if stage == "A" else "SCALAR-history"
    metrics = {"primary": {lin: _fake_test(), scal: _fake_test()},
               "location_only_C3": {"FLOW_vs_SCALAR": _fake_test(), "FLOW_vs_LIN": _fake_test()}}
    return builder, {"training": {"seeds": seeds}}, metrics


@pytest.mark.parametrize("stage", ["A", "C"])
def test_assemblers_detect_planted_effect_and_not_null(tmp_path, stage):
    """The stage assemblers (target, slices, score, quantile index) carry the fixture's verdicts through."""
    fn = rl.stage_a_layer2 if stage == "A" else rl.stage_c_layer2
    cand, scal = ("FLOW", "SCALAR") if stage == "A" else ("FLOW-history", "SCALAR-history")
    for name, fixture, expect in (("planted", make_fixture(effect=True, flow_sees_driver=True), True),
                                  ("null", make_fixture(effect=False, flow_sees_driver=True, seed=3), False)):
        fold = tmp_path / name
        builder, contract, metrics = _fold_from_fixture(fold, *fixture, stage=stage)
        l2 = fn(fold, builder, contract, metrics, draws=DRAWS, plots=False)
        strong, weak = rl.input_slices(fixture[0]["A"], fixture[1])          # the slices are the input ones
        assert l2["absorption_vs_translation"]["n"] == strong.sum() and l2["vacuum"]["n"] == weak.sum()
        for block in ("absorption_vs_translation", "vacuum"):
            assert rl._shown(l2[block][f"{cand}_minus"][scal]["spearman"]) is expect, (name, block)
        if expect and stage == "A":
            st = l2["effort_result"]["terciles"][1]["stats"]
            assert st["realized"]["flattening"]["upper"] < 0.8 and st[cand]["flattening"]["upper"] < 0.8


def test_effort_curve_flattens_only_with_planted_absorption(planted):
    rows, norm, preds = planted
    med = {arm: [rl.expected_mean(q) for q in preds[arm]] for arm in ("FLOW", "LIN", "SCALAR")}
    curve = rl.effort_result_curve(rows["A"], norm.cut_a, rows["V"], norm.cut_volume_terciles, rows["r0"], med,
                                   rows["day"], candidate="FLOW", linear="LIN", draws=DRAWS)
    for row in curve["terciles"]:
        st = row["stats"]
        assert st["realized"]["flattening"]["upper"] < 0.8, st["realized"]["flattening"]
        assert st["FLOW"]["flattening"]["upper"] < 0.8, st["FLOW"]["flattening"]
        assert abs(st["LIN"]["flattening"]["point"] - 1) < 0.1, st["LIN"]["flattening"]
    assert rl._shown(curve["curve_error"]["LIN_minus_FLOW"])
    rows0, norm0, preds0 = make_fixture(effect=False, flow_sees_driver=True, seed=3)
    med0 = {arm: [rl.expected_mean(q) for q in preds0[arm]] for arm in ("FLOW", "LIN", "SCALAR")}
    curve0 = rl.effort_result_curve(rows0["A"], norm0.cut_a, rows0["V"], norm0.cut_volume_terciles, rows0["r0"], med0,
                                    rows0["day"], candidate="FLOW", linear="LIN", draws=DRAWS)
    for row in curve0["terciles"]:
        fl = row["stats"]["realized"]["flattening"]
        assert not fl["upper"] < 1, fl                  # no flattening claimed under a linear null
    assert not rl._shown(curve0["curve_error"]["LIN_minus_FLOW"])


def test_concordance_matches_brute_force_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(5):
        x = rng.integers(0, 6, 60).astype(float)
        y = rng.integers(0, 5, 60).astype(float)
        num = den = 0.0
        for i in range(60):
            for j in range(60):
                if y[i] > y[j]:
                    den += 1
                    num += 1.0 if x[i] > x[j] else 0.5 if x[i] == x[j] else 0.0
        assert rl.concordance(x, y) == pytest.approx(num / den, abs=1e-9)
    assert rl.spearman_ties(np.ones(10), np.arange(10.0)) == 0.0


def test_expected_abs_of_a_standard_normal():
    from statistics import NormalDist
    q = np.asarray([NormalDist().inv_cdf(p) for p in Q])
    assert rl.expected_abs(q) == pytest.approx(np.sqrt(2 / np.pi), rel=0.1)
    assert rl.Q_WEIGHTS.sum() == pytest.approx(1.0)


def _history(vals, readout=None):
    return [{"epoch": k, "val_ssl": v, "train": {"total": v}, **({"readout_val_mse": readout[k]} if readout else {})}
            for k, v in enumerate(vals)]


def test_learning_curves_climb_vs_flat_controls(tmp_path):
    hist = {"GEOM": {s: {"history": _history([1.0, 0.95, 0.94]), "readout_init": None} for s in (0, 1)},
            "FLOW": {s: {"history": _history([0.96, 0.9, 0.85, 0.84], [0.9, 0.8, 0.7, 0.7]), "readout_init": 1.0}
                     for s in (0, 1)},
            "SHUF": {s: {"history": _history([0.96, 0.95]), "readout_init": 1.0} for s in (0, 1)},
            "PROXY": {s: {"history": _history([0.95, 0.95, 0.945]), "readout_init": 1.0} for s in (0, 1)}}
    lc = rl.learning_curves(hist, candidate="FLOW", controls=("SHUF", "PROXY"), reference="GEOM")
    assert lc["learned"]
    assert lc["per_seed"]["0"]["candidate_minus_control_skill"]["SHUF"] > 0
    path = rl.plot_learning_curves(lc, tmp_path / "lc.png", candidate="FLOW")
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    no_shuf = {k: v for k, v in hist.items() if k != "SHUF"}
    missing = rl.learning_curves(no_shuf, candidate="FLOW", controls=("SHUF", "PROXY"), reference="GEOM")
    assert not missing["learned"] and missing["missing"]          # fails closed on a missing control
    other_seed_ref = dict(hist) | {"GEOM": {0: hist["GEOM"][0]}}
    partial = rl.learning_curves(other_seed_ref, candidate="FLOW", controls=("SHUF", "PROXY"), reference="GEOM")
    assert partial["scored_seeds"] == ["0"]                     # no fallback to another seed's reference
    flat = dict(hist) | {"FLOW": {s: {"history": _history([0.96, 0.96]), "readout_init": 1.0} for s in (0, 1)}}
    assert not rl.learning_curves(flat, candidate="FLOW", controls=("SHUF", "PROXY"), reference="GEOM")["learned"]


def test_png_encoder_roundtrip():
    import zlib
    img = np.zeros((3, 4, 3), np.uint8)
    img[1, 2] = (10, 20, 30)
    data = encode_png(img)
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    raw = zlib.decompress(idat)
    assert len(raw) == 3 * (1 + 4 * 3) and raw[1 * 13 + 1 + 2 * 3:1 * 13 + 1 + 3 * 3] == bytes([10, 20, 30])


# ------------------------------------------------------------------ wiring (synthetic builder, fake runs)
def _write_runs(fold_dir: Path, arms, seeds, n_test, q_shape, rng, lin_arm):
    for arm in arms:
        for seed in ([seeds[0]] if arm == lin_arm else seeds):
            d = fold_dir / f"{arm}_seed{seed}"
            d.mkdir(parents=True)
            q = np.sort(rng.normal(size=(n_test,) + q_shape), -1)
            np.savez(d / "pred.npz", test_q=q, test_dz=np.zeros((n_test, 8), np.float16),
                     test_zf=rng.normal(size=(n_test, 4)).astype(np.float32))
            hist = _history(list(np.linspace(1.0, 0.9 if "FLOW" in arm else 0.99, 2 + seed)),
                            [0.9] * (2 + seed)) if arm != lin_arm else [{"epoch": 0, "pinball": 1.0}]
            (d / "report.json").write_text(json.dumps({"history": hist, "readout_val_mse_init": 1.0}))


def _fake_test(point=0.01):
    return {"point": point, "lower": -0.01, "upper": 0.03, "per_seed": [point, point], "all_seeds_positive": True,
            "sesoi": 0.01, "meaningful": True, "power_at_sesoi": 0.5, "outcome": "FAIL", "p_one_sided": 0.2, "se": 0.01}


def test_stage_a_report_puts_the_section_first(tmp_path):
    from flow_cause_synthetic import make_builder, make_corpus
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import report
    builder, _ = make_builder(make_corpus())
    n = len(builder.tab.rows["test"]["s"])
    _write_runs(tmp_path, ("LIN", "FLOW", "SCALAR", "PROXY", "SHUF", "GEOM"), [0, 1], n, (13,),
                np.random.default_rng(0), "LIN")
    contract = {"training": {"seeds": [0, 1]}}
    metrics = {"primary": {"LIN": _fake_test(), "SCALAR": _fake_test()},
               "departure_slices": {}, "readout_S6": _fake_test(), "positive_control": {"terciles": []},
               "secondary": {}, "dz_r2": {}, "S7_matched_pairs": {}, "cross_seed_cka": None}
    decision = {"outcome": "FAIL", "reasons": ["x"], "holm": {}}
    rep = report.stage_a_report(tmp_path, builder, contract, metrics, decision, set(), None)
    assert "error" not in rep["layer2"], rep["layer2"].get("error")
    md = report.markdown_fold("A", "0", metrics, decision, rep)
    lines = md.splitlines()
    assert lines[2].startswith("## Did it learn the relationship?")
    assert md.index("Did it learn") < md.index("## Decision") < md.index("## Primary")
    assert "not available in v1" in md
    assert (tmp_path / "layer2_learning_curves.png").read_bytes()[:4] == b"\x89PNG"
    assert (tmp_path / "layer2_effort_result.png").is_file()
    saved = json.loads((tmp_path / "report.json").read_text())["layer2"]
    assert saved["reverse_price_to_flow"]["status"] == "not available in v1"

    from futures_foundation.orchestration.flow_cause import _layer2_summary
    stage_dir = tmp_path / "stage"
    (stage_dir / "fold_0").mkdir(parents=True)
    (stage_dir / "fold_0" / "report.json").write_text((tmp_path / "report.json").read_text())
    (stage_dir / "fold_1").mkdir()
    (stage_dir / "fold_2").mkdir()
    (stage_dir / "fold_2" / "report.json").write_text(json.dumps({"layer2": {"error": "Traceback ..."}}))
    summary = "\n".join(_layer2_summary(stage_dir, "A", {"folds": {"0": {}, "1": {}, "2": {}}}))
    assert summary.startswith("## Did it learn the relationship?")
    assert "| 0 |" in summary and "| 1 | not available" in summary and "In plain words" in summary
    assert "| 2 | not available" in summary          # an errored fold never drops the table
    stopped = "\n".join(_layer2_summary(stage_dir, "A", {}))        # a stage ended by a fold's GateStop
    assert "| 0 |" in stopped


def test_stage_c_report_puts_the_section_first(tmp_path):
    from flow_cause_synthetic import make_builder_c, make_corpus
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_temporal
    b, _ = make_builder_c(make_corpus())
    n = len(b.tab.rows["test"]["s"])
    arms = ("LIN-history", "FLOW-history", "SCALAR-history", "PROXY-history", "SHUF-history", "PRICE-history")
    _write_runs(tmp_path, arms, [0, 1], n, (6, 13), np.random.default_rng(1), "LIN-history")
    contract = {"training": {"seeds": [0, 1]}}
    metrics = {"primary": {"LIN-history": _fake_test(), "SCALAR-history": _fake_test()},
               "location_only_C3": {"FLOW_vs_SCALAR": _fake_test(), "FLOW_vs_LIN": _fake_test(),
                                    "explained_variance_d15": {}},
               "mean_pinball_m15": {}, "readout": _fake_test(),
               "positive_control": {"recent_volume": {"spearman": 1.0}, "recent_range": {"spearman": 1.0}},
               "secondary": {}}
    decision = {"outcome": "FAIL", "reasons": ["x"], "holm": {}}
    rep = report_temporal.stage_c_report(tmp_path, b, contract, metrics, decision)
    assert "error" not in rep["layer2"], rep["layer2"].get("error")
    md = report_temporal.markdown_c("0", metrics, decision, rep)
    assert md.splitlines()[2].startswith("## Did it learn the relationship?")
    assert "along" in md and " up " not in md.split("## Decision")[0].lower()


# ------------------------------------------------------------------ no-labels rule
def test_training_and_selection_never_reach_layer2_modules():
    from test_chronos2_flow_cause_no_labels import PKG, TRAINING_AND_SELECTION, _closure
    for module in TRAINING_AND_SELECTION:
        if (PKG / f"{module}.py").is_file():
            closure = _closure(module)
            assert "report_learning" not in closure and "report_plot" not in closure, module
    text = (ROOT / "futures_foundation/orchestration/flow_cause.py").read_text()
    assert text.index('_atomic_json(fold_dir / "decision.json", decision)') < text.index("report = hooks.report(")
    # layer 2 is imported only lazily, inside the two report writers, never at module level
    import ast
    tree = ast.parse(text)
    users = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
             for sub in ast.walk(node) if isinstance(sub, ast.ImportFrom)
             and ((sub.module or "").endswith("report_learning") or any(a.name == "report_learning" for a in sub.names))}
    assert users == {"_stopped_report", "_layer2_summary"}, users
    assert not any(isinstance(n, ast.ImportFrom) and any(a.name.startswith("report") for a in n.names)
                   for n in tree.body)
    fold = text[text.index("def run_fold"):text.index("def fold_compute")]
    assert fold.index('_atomic_json(fold_dir / "decision.json", decision)') < fold.index("self._stopped_report(")
