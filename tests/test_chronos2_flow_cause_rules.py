"""Statistics and predeclared pass-rule tests (Review 2 N2, N3, N5; v2.2)."""
from __future__ import annotations

import numpy as np

from futures_foundation.finetune.classifiers.chronos2.flow_cause import decision as dec
from futures_foundation.finetune.classifiers.chronos2.flow_cause import stats as st
from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract, require_frozen
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _rows(n_days=60, per_day=50, gain=0.0, seed=0, n_seeds=3):
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(n_days), per_day).astype(str)
    ctrl = rng.gamma(2.0, 1.0, n_days * per_day)
    cands = [ctrl * (1 - gain) + rng.normal(0, 0.05, len(ctrl)) for _ in range(n_seeds)]
    return cands, [ctrl] * n_seeds, days


def test_paired_skill_detects_real_gain_and_not_null():
    c, k, d = _rows(gain=0.05)
    out = st.paired_skill(c, k, d, draws=400)
    assert out["lower"] > 0 and out["all_seeds_positive"]
    c, k, d = _rows(gain=0.0, seed=3)
    out = st.paired_skill(c, k, d, draws=400)
    assert out["lower"] < 0.02


def test_seed_resampling_widens_interval():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(80), 40).astype(str)
    ctrl = rng.gamma(2.0, 1.0, len(days))
    stable = [ctrl * 0.97] * 3
    noisy = [ctrl * 0.97, ctrl * 1.01, ctrl * 0.93]
    a = st.paired_skill(stable, [ctrl] * 3, days, draws=400)
    b = st.paired_skill(noisy, [ctrl] * 3, days, draws=400)
    assert (b["upper"] - b["lower"]) > (a["upper"] - a["lower"])
    assert not b["all_seeds_positive"]


def test_classify_pass_fail_inconclusive():
    base = {"point": 0.01, "lower": 0.002, "upper": 0.02, "se": 0.003, "per_seed": [0.01] * 3,
            "all_seeds_positive": True, "p_one_sided": 0.01, "n_rows": 1, "n_days": 1}
    assert st.classify(base, 0.02)["outcome"] == "PASS"
    assert st.classify(base, 0.02)["meaningful"] is False          # point below SESOI is reported, not failed
    failed_powered = {**base, "lower": -0.001, "se": 0.003}
    assert st.classify(failed_powered, 0.02)["outcome"] == "FAIL"  # power at 0.02 with se 0.003 is high
    failed_weak = {**base, "lower": -0.01, "se": 0.02}
    assert st.classify(failed_weak, 0.02)["outcome"] == "INCONCLUSIVE"
    seed_negative = {**base, "all_seeds_positive": False}
    assert st.classify(seed_negative, 0.02)["outcome"] != "PASS"


def test_power_formula():
    assert abs(st.power_at(0.02, 0.02 / (1.6448536 + 0.8416212)) - 0.8) < 1e-3
    assert st.power_at(0.01, 0.0) == 0.0


def _metrics(primary=("PASS", "PASS"), slices=("PASS", "PASS"), readout="PASS", control=True, collapse=True):
    t = lambda o: {"outcome": o, "lower": 0.01, "point": 0.02, "power_at_sesoi": 0.9 if o != "INCONCLUSIVE" else 0.3}
    return {"positive_control": {"ok": control}, "collapse": [{"ok": collapse}],
            "primary": {"LIN": t(primary[0]), "SCALAR": t(primary[1])},
            "departure_slices": {"strong": {"outcome": slices[0]}, "weak": {"outcome": slices[1]}},
            "readout_S6": {"outcome": readout},
            "secondary": {"S1": {"p_one_sided": 0.01}, "S2": {"p_one_sided": 0.2}}}


def test_stage_a_decision_rules():
    assert dec.stage_a_fold(_metrics(), {})["outcome"] == "PASS"
    assert dec.stage_a_fold(_metrics(control=False), {})["outcome"] == "STOP"
    assert dec.stage_a_fold(_metrics(collapse=False), {})["outcome"] == "STOP"
    assert dec.stage_a_fold(_metrics(primary=("FAIL", "PASS")), {})["outcome"] == "FAIL"
    assert dec.stage_a_fold(_metrics(primary=("INCONCLUSIVE", "PASS")), {})["outcome"] == "INCONCLUSIVE"
    assert dec.stage_a_fold(_metrics(slices=("PASS", "INSUFFICIENT")), {})["outcome"] == "FAIL"
    assert dec.stage_a_fold(_metrics(readout="FAIL"), {})["outcome"] == "FAIL"     # N5: S6 gates
    rep = {"FLOW_seed0": {"representation_not_improved": True}}
    assert dec.stage_a_fold(_metrics(), rep)["outcome"] == "STOP"
    ctrl = {"SHUF_seed0": {"representation_not_improved": True}}
    assert dec.stage_a_fold(_metrics(), ctrl)["outcome"] == "PASS"


def test_stage_outcome_requires_every_fold():
    assert dec.stage_outcome(["PASS", "PASS", "PASS"]) == "PASS"
    assert dec.stage_outcome(["PASS", "INCONCLUSIVE", "PASS"]) == "INCONCLUSIVE"
    assert dec.stage_outcome(["PASS", "FAIL"]) == "FAIL"


def test_holm_monotone():
    out = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"]["p_holm"] <= out["c"]["p_holm"] <= out["b"]["p_holm"]


def test_contracts_frozen_and_b_refused():
    a = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_a_v1.json")
    require_frozen(a)
    assert a["evaluation"]["sesoi"] == {"LIN": 0.02, "SCALAR": 0.01}
    b = load_contract(ROOT / "configs/flow_cause/chronos2_flow_cause_stage_b_v0.json")
    with pytest.raises(RuntimeError):
        require_frozen(b)
