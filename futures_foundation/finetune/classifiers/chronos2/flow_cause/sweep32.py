"""Contract v3.2 settings sweep (Optuna, torch-free logic): the search space, how a trial's settings enter the contract
and the budget, the objective and its hard constraints, and the summary. The design, inputs and leak rules are fixed;
only settings move. Data: foldA_inner (fold A's fit window; its last 63 trading days out of time); the search and the
re-score never read 2023 or later.

Current setup (owner and review rounds 1-2, 2026-12-18 evening): ``N_TRIALS`` 20, multivariate constrained TPE with
``N_STARTUP`` 8 start-up trials (optuna counts the enqueued ones: the base, the 2 ``CORNERS``, then 5 random draws).
Space (``SPACE``): learning rate, LR schedule (cosine, linear, plateau with a 0.2% per-epoch bar: ``SCHEDULES``),
weight decay (matrices only), dropout, LoRA rank, VICReg var (cov tied at 0.1 x var), patience; depth width and the
span-1 weight fixed (``expand``). Every sweep run trains the space file's ``search.max_epochs`` (20; the LR schedule
spans them) and ``search.min_epochs`` (10) with EMA weights,
min epochs 20, the balanced checkpoint selection (``training.checkpoint_selection``) and the cut-short constraint. No seed
approach (owner 2026-12-18): one fixed training seed; no repeat-seed runs of any config; every run tries a setting or
tests one on another block. No pruner; cost bounded by ``cost_gate`` (the base trial's measured hours x the remaining
trials, at most ``MAX_SWEEP_HOURS``).

Objective (maximise) = out-of-time generalization (worst months, worst regimes, worst period), both directions: per
direction the mean of the two worst calendar months' skill (forward over LIN, reverse over REV_LIN; months of at
least 5 sessions) minus max(0, -(mean of the two worst regime slices with at least 10% of the rows)); always finite
when the metrics are (a missing metric FAILs the trial; infeasible runs keep their value and carry constraint
margins for the constrained TPE, but are never selected). The re-score adds a second out-of-time block from another
period and the pick is the best MINIMUM of the two blocks, kept only if it is above the base design's. The sweep only
searches: the chosen settings are then trained in full (60 epochs, every row) in the Stage A walk-forward.
The depth swap is a constraint only (``CONSTRAINT_NAMES``; ``evaluate``).
"""
from __future__ import annotations

import math

import numpy as np

from pathlib import Path as _Path

# owner 2026-12-18: the search space is CONFIG (configs/flow_cause/chronos2_flow_cause_sweep_space_v3_2.json, or any
# file passed with --space): each setting's type, range or choices, base value and the fields it writes. Adding or
# changing a searched setting is a config edit; load_space validates it (fail closed).
DEFAULT_SPACE_PATH = _Path(__file__).resolve().parents[5] / "configs/flow_cause/chronos2_flow_cause_sweep_space_v3_2.json"
PRUNERS = ("patient_median", "median", "none")   # Optuna pruners (owner 2026-12-18: short-circuit losing trials)
SAMPLERS = ("gp", "tpe")      # Optuna's GPSampler (small budgets, the default) or TPESampler
WRITE_ROOTS = ("training.", "model.options.", "objective.weights.", "budget.", "budget?.")
N_STARTUP = 8                 # TPE start-up: trials 0-7 = the base, the 2 corners and 5 random draws (optuna counts all)
FIXED = {"depth_width": 1.0, "span1_weight": 0.55}  # the base design's values
COV_OVER_VAR = 0.1                                   # vicreg_cov = 0.1 x vicreg_var (the base design's ratio)
MAX_SWEEP_HOURS = 96.0        # 17 trials after the base and corners x ~4.6 h = ~78 h (was 72 for 16 over 4 settings)
N_TRIALS = 20                 # owner 2026-12-18 evening: 6 settings incl. the LR schedule (was 16 over 4)
EARLY_INFEASIBLE = 6          # 2026-12-18: no feasible trial after 6 finished -> stop and report (saves ~45 h)


class Space:
    """A validated search space: ``spec`` (name -> (kind, low, high) or ("cat", choices)), ``settings`` (the raw
    entries), ``base`` (trial 0), ``corners``, ``sha256`` (of the file's canonical JSON, for the study guard)."""

    def __init__(self, raw: dict):
        import hashlib
        import json
        sets = raw.get("settings") if isinstance(raw, dict) else None
        if not isinstance(sets, dict) or not sets:
            raise ValueError("sweep space: 'settings' must be a non-empty mapping (fail closed)")
        self.settings, self.spec, self.base = {}, {}, {}
        for name, e in sets.items():
            self.settings[name] = _check_setting(name, e)
            self.spec[name] = (("cat", tuple(e["choices"])) if e["type"] == "cat"
                               else (e["type"], float(e["low"]), float(e["high"])))
            self.base[name] = e["base"]
        search = raw.get("search")
        if not isinstance(search, dict):
            raise ValueError("sweep space: 'search' (max_epochs, min_epochs, n_trials) is required (fail closed)")
        vals = [search.get(k) for k in ("max_epochs", "min_epochs", "n_trials")]
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in vals) or vals[1] > vals[0]:
            raise ValueError(f"sweep space: search {search} needs integers with 1 <= min_epochs <= max_epochs")
        self.max_epochs, self.min_epochs, self.n_trials = vals
        ratio = search.get("max_oot_ratio_over_lin")     # owner 2026-12-19: the sweep's overfit ceiling is config
        if isinstance(ratio, bool) or not _finite(ratio) or ratio < 1.0:
            raise ValueError(f"sweep space: search.max_oot_ratio_over_lin {ratio!r} must be a number >= 1 (fail closed)")
        self.max_oot_ratio = float(ratio)
        smp = raw.get("sampler")
        if not (isinstance(smp, dict) and smp.get("name") in SAMPLERS and isinstance(smp.get("n_startup_trials"), int)
                and smp["n_startup_trials"] >= 1 and isinstance(smp.get("seed"), int)):
            raise ValueError(f"sweep space: sampler {smp!r} needs name in {SAMPLERS}, n_startup_trials >= 1 and seed")
        self.sampler = dict(smp)
        prn = raw.get("pruner")
        keys = ("n_startup_trials", "n_warmup_steps", "patience")
        if not (isinstance(prn, dict) and prn.get("name") in PRUNERS and
                (prn["name"] == "none" or all(isinstance(prn.get(k), int) and prn[k] >= 0 for k in keys))):
            raise ValueError(f"sweep space: pruner {prn!r} needs name in {PRUNERS} and integer {keys}")
        self.pruner = dict(prn)
        self.corners = tuple(dict(c) for c in raw.get("corners", []))
        for c in self.corners:
            if set(c) != set(sets):
                raise ValueError(f"sweep space: corner {c} must set exactly {sorted(sets)}")
            for name, v in c.items():
                _in_range(name, self.settings[name], v)
        self.sha256 = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def _in_range(name: str, e: dict, v) -> None:
    if e["type"] == "cat":
        if v not in e["choices"]:
            raise ValueError(f"sweep space: {name} value {v!r} is not one of {e['choices']}")
    elif not (_finite(v) and float(e["low"]) <= float(v) <= float(e["high"])):
        raise ValueError(f"sweep space: {name} value {v!r} outside [{e['low']}, {e['high']}]")


def _check_setting(name: str, e) -> dict:
    if not isinstance(e, dict) or e.get("type") not in ("log", "float", "cat"):
        raise ValueError(f"sweep space: {name} needs type log, float or cat (got {e!r})")
    if e["type"] == "cat":
        if not isinstance(e.get("choices"), list) or not e["choices"]:
            raise ValueError(f"sweep space: {name} needs a non-empty choices list")
        if "values" in e and set(e["values"]) != set(map(str, e["choices"])):
            raise ValueError(f"sweep space: {name} values must map exactly its choices")
    else:
        lo, hi = e.get("low"), e.get("high")
        if not (_finite(lo) and _finite(hi) and lo < hi) or (e["type"] == "log" and lo <= 0):
            raise ValueError(f"sweep space: {name} range [{lo}, {hi}] is malformed")
    writes = e.get("writes")
    targets = list(writes or []) + list((e.get("scaled") or {}).keys())
    if not writes or not all(isinstance(w, str) and w.startswith(WRITE_ROOTS) and len(w.split(".")) >= 2
                             for w in targets):
        raise ValueError(f"sweep space: {name} writes {targets} must be paths under {WRITE_ROOTS}")
    if "base" not in e:
        raise ValueError(f"sweep space: {name} needs a base value")
    _in_range(name, e, e["base"])
    return e


def make_sampler(space: Space, n_existing: int):
    """The space's Optuna sampler (Optuna's design: GPSampler for small budgets; constraints come from
    trial.set_constraint, not a constraints_func). A fresh seed per invocation (``sampler_seed``)."""
    import optuna
    cfg = space.sampler
    seed = sampler_seed(cfg["seed"], n_existing)
    if cfg["name"] == "gp":
        return optuna.samplers.GPSampler(seed=seed, n_startup_trials=cfg["n_startup_trials"])
    return optuna.samplers.TPESampler(seed=seed, n_startup_trials=cfg["n_startup_trials"], multivariate=True)


def make_pruner(space: Space):
    """The space's Optuna pruner: MedianPruner (prune a trial worse than the median of earlier trials at the same
    epoch, after n_warmup_steps, once n_startup_trials completed), wrapped in PatientPruner (only when it has also not
    improved for ``patience`` epochs) for ``patient_median``; NopPruner for ``none``."""
    import optuna
    cfg = space.pruner
    if cfg["name"] == "none":
        return optuna.pruners.NopPruner()
    median = optuna.pruners.MedianPruner(n_startup_trials=cfg["n_startup_trials"], n_warmup_steps=cfg["n_warmup_steps"])
    return optuna.pruners.PatientPruner(median, patience=cfg["patience"]) if cfg["name"] == "patient_median" else median


def set_constraints(trial, constraints) -> None:
    """Record a trial's constraint margins with Optuna's own API (each <= 0 satisfied): one named constraint per
    ``CONSTRAINT_NAMES`` entry."""
    for name, value in zip(CONSTRAINT_NAMES, constraints):
        trial.set_constraint(name, float(value))


def load_space(source=None) -> Space:
    """The search space from a file path or a dict (default: ``DEFAULT_SPACE_PATH``), validated (fail closed)."""
    import json
    raw = source if isinstance(source, dict) else json.loads(_Path(source or DEFAULT_SPACE_PATH).read_text())
    return Space(raw)


def expand(params: dict, space: Space | None = None) -> dict:
    """A trial's searched settings plus the scaled (e.g. vicreg_cov) and fixed ones (depth width, span-1 weight)."""
    space = space or DEFAULT
    if set(params) != set(space.settings):
        raise ValueError(f"sweep settings must be exactly {sorted(space.settings)} (got {sorted(params)})")
    out = dict(params)
    for name, e in space.settings.items():
        for path, k in (e.get("scaled") or {}).items():
            out[path.rsplit(".", 1)[1]] = float(k) * float(params[name])
    return out | FIXED


def suggest(trial, space: Space | None = None) -> dict:
    out = {}
    for name, spec in (space or DEFAULT).spec.items():
        if spec[0] == "log":
            out[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif spec[0] == "float":
            out[name] = trial.suggest_float(name, spec[1], spec[2])
        else:
            out[name] = trial.suggest_categorical(name, list(spec[1]))
    return out


def span_weights(span1: float) -> dict:
    """Span 1 at ``span1``; spans 2, 3 and 5 share the rest equally (the v3.1 proportions: 0.15 each at 0.55)."""
    if not 0 < span1 < 1:
        raise ValueError(f"span-1 weight {span1} must be in (0, 1)")
    rest = (1.0 - span1) / 3.0
    return {"1": float(span1), "2": rest, "3": rest, "5": rest}


def apply(params: dict, contract: dict, budget: dict, space: Space | None = None) -> tuple[dict, dict]:
    """A trial's (contract, budget): every setting writes its value to the paths the space names (``values`` maps a
    choice to what is written; ``scaled`` writes value x factor); the fixed depth width and span weights too; nothing
    else changes. An unknown contract path fails (KeyError)."""
    import copy
    space = space or DEFAULT
    expand(params, space)                                   # exact keys (fail closed)
    c, b = copy.deepcopy(contract), dict(budget)

    def put(path: str, value):
        if path.startswith("budget?."):
            if path[8:] in b:
                b[path[8:]] = copy.deepcopy(value)
            return
        if path.startswith("budget."):
            b[path[7:]] = copy.deepcopy(value)
            return
        *head, key = path.split(".")
        node = c
        for part in head:
            node = node[part]
        if key not in node:
            raise KeyError(f"sweep space writes {path}, which the contract does not have")
        node[key] = copy.deepcopy(value)
    for name, e in space.settings.items():
        v = params[name]
        _in_range(name, e, v)
        written = e["values"][str(v)] if "values" in e else (v if e["type"] == "cat" else float(v))
        for path in e["writes"]:
            put(path, written)
        for path, k in (e.get("scaled") or {}).items():
            put(path, float(k) * float(v))
    sw = span_weights(float(FIXED["span1_weight"]))
    c["model"]["options"]["depth_width"] = float(FIXED["depth_width"])
    c["training"]["span_weights"] = sw
    b["span_weights"] = sw
    return c, b


def pruner_value(record: dict) -> float:
    """Reported each epoch (higher is better): minus the validation forward pinball at span 1 (learning curves)."""
    v = (record.get("curves") or {}).get("validation_pinball_s1")
    return -float(v) if v is not None and math.isfinite(float(v)) else float("-inf")


CONSTRAINT_NAMES = ("rank", "oot_ratio", "skill_vs_lin", "worst_window_upper", "swap_floor", "swap_forward_lower",
                    "swap_reverse_lower", "swap_reverse", "reverse_vs_rev_price", "underfit", "collapse", "cap")


def objective_value(forward: dict, reverse: dict) -> dict:
    """Sweep objective = out-of-time generalization (worst months, worst regimes, worst period), both directions
    (owner 2026-12-17): per direction, the mean of the two worst calendar months' skill (forward over LIN, reverse
    over REV_LIN; months of at least 5 sessions) minus a regime penalty, max(0, -(mean of the two worst regime
    slices)). The mean of the two worst is a smoother, still conservative statistic than the hard minimum (seed noise
    is about 0.02); the hard minima are reported. ``forward`` / ``reverse``: ``evaluate3.direction_card`` results."""
    pen_f, pen_r = max(0.0, -float(forward["worst2_slice"])), max(0.0, -float(reverse["worst2_slice"]))
    f2, r2 = float(forward["worst2_window"]), float(reverse["worst2_window"])
    return {"value": f2 + r2 - pen_f - pen_r, "forward_worst2_month": f2, "reverse_worst2_month": r2,
            "forward_regime_penalty": pen_f, "reverse_regime_penalty": pen_r,
            "forward_worst_month": float(forward["worst_window"]), "reverse_worst_month": float(reverse["worst_window"]),
            "forward_worst_slice": float(forward["worst_slice"]), "reverse_worst_slice": float(reverse["worst_slice"]),
            "forward_mean_month": float(forward["mean_window"]), "reverse_mean_month": float(reverse["mean_window"])}


TERMS = ("value", "forward_worst2_month", "reverse_worst2_month", "forward_regime_penalty", "reverse_regime_penalty")


def run_hours(history: list, eval_seconds: float) -> float | None:
    """A run's cost from its persisted per-epoch wall times (``epoch_seconds``; ``seconds`` for older records), so a
    run finished or resumed before this call still counts in full, plus this call's evaluation time. None when an
    epoch has no finite time (the cost gate then fails closed)."""
    secs = [h.get("epoch_seconds", h.get("seconds")) for h in history]
    if not history or not all(_finite(s) for s in secs) or not _finite(eval_seconds):
        return None
    return float(sum(secs) + eval_seconds) / 3600


def cost_gate(floor_hours: list, n_remaining: int, max_hours: float = MAX_SWEEP_HOURS) -> dict:
    """Expected time of the remaining trials: the base trial's measured hours per run (same budget) x
    ``n_remaining``. Fails closed: no finite hours is not ok."""
    hours = [float(h) for h in floor_hours if _finite(h)]
    if not hours or len(hours) != len(floor_hours):
        return {"ok": False, "why": "the base run carries no measured hours", "n_remaining": n_remaining}
    per = float(np.mean(hours))
    total = per * n_remaining
    return {"ok": bool(total <= max_hours), "hours_per_trial": per, "max_hours_per_trial": float(max(hours)),
            "n_remaining": n_remaining, "expected_hours": total, "max_hours": max_hours}


def pruner_value_both(record: dict, first: dict | None) -> float:
    """Reported each epoch (higher is better), aligned with the two-direction objective: minus (validation forward
    pinball + validation reverse loss, each over a COMMON reference: the base trial's epoch-0 values) at span 1. A
    per-trial reference would favour slow starters (review)."""
    c, f = record.get("curves") or {}, (first or {}).get("curves") or {}
    keys = ("validation_pinball_s1", "validation_reverse_s1")
    if not all(_finite(c.get(k)) and _finite(f.get(k)) and f.get(k) > 0 for k in keys):
        return float("-inf")
    return -float(sum(c[k] / f[k] for k in keys))


def evaluate(*, forward: dict, reverse: dict, swap_forward: float, swap_reverse: float, rank: float, rank_min: float,
             best_at_cap, oot_ratio_over_lin: float, max_ratio: float, enforce_cap: bool = True,
             gate: dict | None = None, collapse_ok=True) -> dict:
    """The run's objective (``objective_value``: out-of-time generalization, worst month, worst regime, both
    directions; always finite when the metrics are, so constrained TPE can learn toward the feasible region) and its
    constraints as continuous margins for Optuna (each <= 0 when satisfied). The depth swap is a constraint only (a
    model fragile to wrong depth would raise it without predicting better). ``value`` is None only when a metric is
    missing or non-finite (the caller FAILs the trial). ``feasible`` is the HARD verdict that ``top_feasible``, the
    re-score and ``pick`` use. ``enforce_cap`` False only records ``hit_cap`` (the 40-epoch sweep runs: the
    cut-short rule is written for 60-epoch runs). ``gate`` carries the smoke gate's own items (``GATE_KEYS``)."""
    reasons = []
    if not (_finite(rank_min) and _finite(max_ratio) and max_ratio >= 1.0):
        reasons.append("contract constants (rank_min, max_ratio) malformed")
    g = gate if isinstance(gate, dict) else {}
    try:
        keys = ("worst_window", "worst2_window", "worst_slice", "worst2_slice", "mean_window")
        cards = [forward[k] for k in keys] + [reverse[k] for k in keys]
    except (KeyError, TypeError):
        cards = [None]
    nums = tuple(cards) + (swap_forward, swap_reverse, rank, oot_ratio_over_lin) + tuple(
        g.get(k) for k in GATE_KEYS if k != "underfit")
    if set(GATE_KEYS) - set(g):
        reasons.append("gate items missing")
    if not all(_finite(v) for v in nums):
        reasons.append("a metric is missing or non-finite")
    if not reasons and g["swap_floor"] <= 0:
        reasons.append("swap floor must be positive (contract constant malformed)")
    if not reasons and oot_ratio_over_lin <= 0:
        reasons.append("non-positive out-of-time/train ratio (corrupted input)")
    if reasons:
        return {"value": None, "feasible": False, "infeasible_reasons": reasons,
                "constraints": [1.0] * len(CONSTRAINT_NAMES), "hit_cap": best_at_cap is not False}
    strict = lambda x: float(-x) if x != 0 else 1e-9        # "> 0" items: a margin of exactly 0 is a failure
    margins = {
        "rank": float((rank_min - rank) / rank_min),          # relative, so it does not dominate the violation sum
        "oot_ratio": float(oot_ratio_over_lin - max_ratio),
        "skill_vs_lin": float(-g["skill_vs_lin"]),
        "worst_window_upper": float(-g["worst_window_upper_vs_lin"]),
        "swap_floor": float(g["swap_floor"] - swap_forward),
        "swap_forward_lower": strict(g["swap_forward_lower"]),
        "swap_reverse_lower": strict(g["swap_reverse_lower"]),
        "swap_reverse": strict(swap_reverse),
        "reverse_vs_rev_price": strict(g["reverse_vs_rev_price"]),
        "underfit": 0.0 if g["underfit"] is False else 1.0,
        "collapse": 0.0 if collapse_ok is True else 1.0,
        "cap": (0.0 if best_at_cap is False else 1.0) if enforce_cap else 0.0,
    }
    for name, m in margins.items():
        if m > 0:
            reasons.append(f"{name} margin {m:+.4f}")
    obj = objective_value(forward, reverse)
    return {**obj, "feasible": not reasons, "infeasible_reasons": reasons,
            "constraints": [margins[n] for n in CONSTRAINT_NAMES], "constraint_names": list(CONSTRAINT_NAMES),
            "swap_forward": swap_forward, "swap_reverse": swap_reverse, "rank": rank, "best_at_cap": best_at_cap,
            "hit_cap": best_at_cap is not False, "cap_enforced": bool(enforce_cap),
            "oot_ratio_over_lin": oot_ratio_over_lin}


def gap_trend(history: list) -> float | None:
    """Slope per epoch of (validation - train) forward pinball over the run's learning curves (reported: a rising
    gap is the overfit signal); None without at least 3 epochs of curves."""
    pts = [(h["epoch"], h["curves"]["validation_pinball_s1"] - h["curves"]["train_pinball_s1"])
           for h in history if (h.get("curves") or {}).get("validation_pinball_s1") is not None]
    if len(pts) < 3:
        return None
    x, y = np.asarray(pts, float).T
    return float(np.polyfit(x, y, 1)[0])


def run_value(res: dict) -> float:
    """A re-score or confirmation run's value for ``pick``: its finite value only when HARD-feasible, else -inf."""
    return float(res["value"]) if res.get("feasible") is True and _finite(res.get("value")) else float("-inf")


GATE_KEYS = ("skill_vs_lin", "worst_window_upper_vs_lin", "swap_forward_lower", "swap_floor", "swap_reverse_lower",
             "underfit", "reverse_vs_rev_price")


def _finite(v) -> bool:
    return isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def top_feasible(trials: list[dict], k: int) -> list[dict]:
    """The k best COMPLETE feasible trials (``{"number", "value", "params", "attrs"}``), best first."""
    ok = [t for t in trials if t.get("state") == "COMPLETE" and t.get("value") is not None
          and math.isfinite(t["value"]) and (t.get("attrs") or {}).get("feasible") is True]
    return sorted(ok, key=lambda t: -t["value"])[:k]


def pick(rescored: dict) -> dict:
    """The final pick from the re-scored top trials: ``{number: [value_block_A, value_block_P]}`` (block A: the
    search run; block P: the second-period run; -inf unless HARD-feasible) -> the best MINIMUM over the two blocks
    among trials feasible on both (owner: worst period, not the mean). Ties go to the lower trial number. ``order``
    (best first) is the confirmation's fallback order."""
    mins = {n: float(min(v)) for n, v in rescored.items() if len(v) == 2 and all(math.isfinite(x) for x in v)}
    if not mins:
        raise RuntimeError("no trial is feasible on both blocks: nothing to freeze (fail closed)")
    order = [n for n, _ in sorted(mins.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {"number": order[0], "value": mins[order[0]], "mins": mins, "order": order}


def over_base(chosen: dict, base_min, base_number=None) -> dict:
    """Owner 2026-12-18 (no seed approach): keep only picks whose worse-block value is above the base design's (the
    base re-scored the same way); ``eligible`` keeps the pick's order. A base with no score refuses (fail closed); a
    base infeasible on a block (-inf) is beaten by every feasible pick."""
    if base_min is None or (isinstance(base_min, float) and math.isnan(base_min)):
        return {**chosen, "base_min": base_min, "eligible": [], "beats_base": False,
                "note": "no base score: nothing is frozen (fail closed)"}
    eligible = [n for n in chosen["order"] if n != base_number and float(chosen["mins"][n]) > float(base_min)]
    return {**chosen, "base_min": base_min, "eligible": eligible, "beats_base": bool(eligible)}


def rescore(top: list[dict], run, scores: dict) -> dict:
    """The top trials (and the base) on the second out-of-time block P (resumable: ``scores`` holds the finished
    ones, keyed by str(number)): ``[block A value from the search run, block P value]``; ``run(trial)`` -> the block-P
    result dict; a run that is not HARD-feasible scores -inf (``run_value``)."""
    for t in top:
        key = str(t["number"])
        if key not in scores:
            scores[key] = [run_value(t["attrs"]), run_value(run(t))]
    return scores


def sampler_seed(base: int, n_existing: int) -> int:
    """A fresh TPE seed per invocation (review: the same seed on resume re-draws the same random start-up trials)."""
    return int(base) + int(n_existing)


def iteration_stride(rows: dict, k: int) -> dict:
    """Sweep trials only (frozen runs use every minute): every k-th decision of each session, with a per-session offset
    seeded by the session date (sha256), so every minute of the day is represented across sessions."""
    import hashlib
    if k <= 1:
        return rows
    days = np.asarray([str(d) for d in rows["day"]])
    off = {d: int(hashlib.sha256(d.encode()).hexdigest(), 16) % k for d in np.unique(days)}
    keep = (np.asarray(rows["j"]) - np.asarray([off[d] for d in days])) % k == 0
    return {key: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for key, v in rows.items()}


def sweep_blocks(contract: dict, design: str) -> dict:
    """The sweep's out-of-time blocks for ``design`` (primary or fallback, settings_sweep.blocks): each a fold record
    {id, fit_start, fit_end, test_start, test_end} from splits.fit_start. Fails closed if a block's test ends on or after
    the first fold its design leaves untouched, or reaches 2024."""
    from datetime import date
    from . import contract as fc_contract
    spec = contract["settings_sweep"]["blocks"][design]
    untouched = fc_contract.fold_record(contract, spec["first_untouched_fold"])
    start = contract["splits"]["fit_start"]
    out = {}
    for name in ("A", "P"):
        b = spec[name]
        for k in ("fit_end", "test_start", "test_end"):
            date.fromisoformat(b[k])
        if not (start < b["fit_end"] < b["test_start"] <= b["test_end"] < untouched["test_start"]) \
                or b["test_end"] >= ("2023-01-01" if design == "primary" else "2024-01-01"):
            raise ValueError(f"sweep block {design}/{name} {b} must lie before fold {spec['first_untouched_fold']}'s test "
                             "and before 2024 (fail closed)")
        out[name] = {"id": f"sweep{design[0]}{name}", "fit_start": start, **b}
    return out


FALLBACK_KINDS = ("feasibility",)    # owner 2026-12-18: the seed-based discrimination check is removed


def corner_results(trials: list[dict], corners) -> list:
    """Per corner (in order), from the study's trial rows: its COMPLETE user attrs; a failed marker when it ran and
    FAILed (decided, never retrained); None when it never ran. Interrupted runs are Optuna's job: the storage's
    heartbeat fails a stale RUNNING trial and RetryHeartbeatStaleTrialCallback queues it again."""
    out = []
    for c in corners:
        tries = [t for t in trials if t.get("params") == c]
        done = [t for t in tries if t.get("state") == "COMPLETE"]
        if done:
            out.append(done[-1].get("attrs"))
        elif any(t.get("state") == "FAIL" and (t.get("attrs") or {}).get("error") for t in tries) and \
                not any(t.get("state") in ("WAITING", "RUNNING") for t in tries):
            out.append({"feasible": False, "infeasible_reasons": ["failed"]})
        else:
            out.append(None)
    return out


def interrupted_only(trials: list[dict], params: dict) -> bool:
    """True when ``params`` ran and every attempt is a FAIL without an ``error`` (Ctrl-C: Optuna marks the trial FAIL,
    so neither the heartbeat retry nor enqueue_trial(skip_if_exists=True) would run it again); a FAIL with an
    ``error`` is a real failure (decided)."""
    tries = [t for t in trials if t.get("params") == params]
    return bool(tries) and all(t.get("state") == "FAIL" and not (t.get("attrs") or {}).get("error") for t in tries)


def corners_verdict(results: list[dict]) -> dict:
    """After the base and the ``CORNERS``: if no corner is HARD-feasible, stop before the TPE trials and report the
    margins (the strongest regularization in the space cannot meet the constraints; not the fallback)."""
    ok = [r for r in results if isinstance(r, dict) and r.get("feasible") is True]
    reasons = [r.get("infeasible_reasons") if isinstance(r, dict) else "missing" for r in results]
    if not ok and any(not isinstance(r, dict) for r in results):     # a corner without a result: not decided (resume)
        return {"stop": True, "kind": "corners_incomplete", "n_feasible": 0, "reasons": reasons}
    return {"stop": not ok, "kind": "corners_infeasible" if not ok else "corners_ok", "n_feasible": len(ok),
            "reasons": reasons}


def sticky(verdict_path) -> dict | None:
    """A fired fallback trigger is terminal for the study (no optional stopping): the saved verdict, if it fired."""
    import json
    from pathlib import Path
    p = Path(verdict_path)
    if p.is_file():
        v = json.loads(p.read_text())
        if v.get("trigger") is True and v.get("kind") in FALLBACK_KINDS:
            return v
    return None


def fallback_trigger(n_feasible: int, n_finished: int) -> dict:
    """The pre-registered fallback trigger: fewer than 3 feasible trials after 12 finished ones (the 2023 fallback
    blocks). Plus an early stop (report back, NOT the fallback): no feasible trial after ``EARLY_INFEASIBLE``."""
    if n_finished >= 12 and n_feasible < 3:
        return {"trigger": True, "kind": "feasibility", "why": f"{n_feasible} feasible trials after {n_finished}"}
    if n_finished >= EARLY_INFEASIBLE and n_feasible == 0:
        return {"trigger": False, "stop": True, "kind": "early_infeasible",
                "why": f"no feasible trial after {n_finished}: report back (not the pre-registered fallback)"}
    return {"trigger": False}


DEFAULT = load_space()                                     # the default file (tests, summaries); the driver loads --space
SPACE, CURRENT, CORNERS = DEFAULT.spec, DEFAULT.base, DEFAULT.corners
SCHEDULES = DEFAULT.settings["lr_schedule"]["values"]
