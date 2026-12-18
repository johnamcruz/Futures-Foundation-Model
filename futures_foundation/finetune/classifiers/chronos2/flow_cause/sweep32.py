"""Contract v3.2 settings sweep (Optuna, torch-free logic): the search space, how a trial's settings enter the contract
and the budget, the objective and its hard constraints, and the summary. The design, inputs and leak rules are fixed;
only settings move. Data: foldA_inner (fold A's fit window; its last 63 trading days out of time); nothing from 2023+.

Epochs (owner 2026-12-18, replacing the 20-epoch search cap): every sweep run (search trials, the noise floor, the
re-score, the confirmation) trains the contract's ``training.max_epochs`` (60) with the same warmup and reduce-on-plateau schedule, EMA
weights, min epochs and patience as the frozen runs (``SEARCH_EPOCHS`` None = the contract's), and every run enforces
the cut-short constraint (``training.truncation_rule``). One setting everywhere removes the 20-vs-40 fast-learner
bias. ``PRUNING`` none: the lead asked for Hyperband (min 10, max 60, factor 3), but at 16 trials its two brackets
each hand TPE about 8 trials (under TPE's 10 start-up trials: random search) and a simulation left about 5 of 16 trials
complete, starving the pre-registered discrimination check (8 completed) and fallback rule (3 feasible of 12); cost is
bounded instead by ``cost_gate`` (the floor's measured hours x the remaining trials, at most ``MAX_SWEEP_HOURS``). Space (lead 2026-12-18, ``N_TRIALS`` 16): learning rate, VICReg var (cov tied at 0.1 x var), dropout,
LoRA rank; depth width and the span-1 weight fixed (``expand``).

Objective (maximise) = out-of-time generalization (worst months, worst regimes, worst period), both directions: per
direction the mean of the two worst calendar months' skill (forward over LIN, reverse over REV_LIN; months of at
least 5 sessions) minus max(0, -(mean of the two worst regime slices with at least 10% of the rows)); always finite
when the metrics are (a missing metric FAILs the trial; infeasible runs keep their value and carry constraint
margins for the constrained TPE, but are never selected). The re-score adds a second out-of-time block from another
period and the pick is the best MINIMUM of the two blocks, kept only if it beats the base design by 2 x the seed SD.
The depth swap is a constraint only (``CONSTRAINT_NAMES``; ``evaluate``).
"""
from __future__ import annotations

import math

import numpy as np

SPACE = {                                     # lead 2026-12-18: narrower, 16 trials
    "learning_rate": ("log", 3e-4 * 0.3, 3e-4 * 3.0),
    "lora_rank": ("cat", (4, 8, 16)),
    "vicreg_var": ("float", 0.1, 1.0),
    "dropout": ("float", 0.0, 0.2),
}
FIXED = {"depth_width": 1.0, "span1_weight": 0.55}  # the base design's values
COV_OVER_VAR = 0.1                                   # vicreg_cov = 0.1 x vicreg_var (the base design's ratio)
SEARCH_EPOCHS = None          # None: the contract's training.max_epochs in every run (one setting everywhere)
PRUNING = "none"
MAX_SWEEP_HOURS = 72.0        # lead 2026-12-18: "flag if over about 3 days"
N_TRIALS = 16
CURRENT = {"learning_rate": 3e-4, "lora_rank": 8, "vicreg_var": 0.3, "dropout": 0.0}   # the base design (v3.1 C4)


def expand(params: dict) -> dict:
    """A trial's searched settings plus the tied and fixed ones: vicreg_cov = 0.1 x vicreg_var, depth width 1.0,
    span-1 weight 0.55."""
    unknown = set(params) - set(SPACE)
    if unknown or set(SPACE) - set(params):
        raise ValueError(f"sweep settings must be exactly {sorted(SPACE)} (got {sorted(params)})")
    return dict(params) | {"vicreg_cov": COV_OVER_VAR * float(params["vicreg_var"])} | FIXED


def suggest(trial) -> dict:
    out = {}
    for name, spec in SPACE.items():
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


def apply(params: dict, contract: dict, budget: dict) -> tuple[dict, dict]:
    """A trial's (contract, budget): the settings (``expand``ed) replace their keys; nothing else changes."""
    import copy
    params = expand(params)
    c, b = copy.deepcopy(contract), dict(budget)
    c["model"]["options"].update(lora_rank=int(params["lora_rank"]), dropout=float(params["dropout"]),
                                 depth_width=float(params["depth_width"]))
    c["objective"]["weights"].update(vicreg_var=float(params["vicreg_var"]), vicreg_cov=float(params["vicreg_cov"]))
    sw = span_weights(float(params["span1_weight"]))
    c["training"].update(learning_rate=float(params["learning_rate"]), span_weights=sw)
    b.update(learning_rate=float(params["learning_rate"]), span_weights=sw)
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


NOISE_SEEDS = 4          # review: two seeds make the 2x rule a coin flip; four base seeds (3 df)


def noise_floor(results: list[dict], n_min: int = NOISE_SEEDS) -> dict:
    """The seed SD of the objective and of each term from the base design's runs at ``n_min`` seeds (the sweep's exact
    scoring); fewer finite runs, or a zero SD (a broken seed path), is no floor (fail closed)."""
    out = {}
    for k in TERMS:
        vals = [float(r[k]) for r in results if _finite(r.get(k))]
        if len(vals) < n_min:
            raise RuntimeError(f"noise floor needs {n_min} finite runs of {k!r} (got {len(vals)})")
        out[k] = float(np.std(vals, ddof=1))
    if not out["value"] > 0:
        raise RuntimeError("noise floor: a zero seed SD of the objective means the seeds are not wired (fail closed)")
    full = {}
    for k in FULL_BLOCK:                  # the full block's mean skill: training noise without window sampling
        vals = [float(r[k]) for r in results if _finite(r.get(k))]
        full[k] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None
    direction = {}
    for d in ("forward", "reverse"):      # lead 2026-12-18: each direction's share of the objective, separately
        vals = [float(r[f"{d}_worst2_month"]) - float(r[f"{d}_regime_penalty"]) for r in results
                if _finite(r.get(f"{d}_worst2_month")) and _finite(r.get(f"{d}_regime_penalty"))]
        direction[d] = float(np.std(vals, ddof=1)) if len(vals) >= n_min else None
    return {"seed_sd": out, "n": len(results), "full_block_seed_sd": full, "direction_seed_sd": direction}


FULL_BLOCK = ("skill_vs_lin", "reverse_vs_rev_lin")
SEED_ROW = TERMS + FULL_BLOCK + ("best_epoch", "epochs_run", "min_epochs", "max_epochs", "stop_reason",
                                 "tail_improvement", "best_at_cap", "hours")
STABILITY_TARGETS = {"max_seed_sd": 0.05}     # lead 2026-12-18: the floor the sweep needs before any TPE trial


def run_hours(history: list, eval_seconds: float) -> float | None:
    """A run's cost from its persisted per-epoch wall times (``epoch_seconds``; ``seconds`` for older records), so a
    run finished or resumed before this call still counts in full, plus this call's evaluation time. None when an
    epoch has no finite time (the cost gate then fails closed)."""
    secs = [h.get("epoch_seconds", h.get("seconds")) for h in history]
    if not history or not all(_finite(s) for s in secs) or not _finite(eval_seconds):
        return None
    return float(sum(secs) + eval_seconds) / 3600


def cost_gate(floor_hours: list, n_remaining: int, max_hours: float = MAX_SWEEP_HOURS) -> dict:
    """Expected time of the remaining trials: the noise floor's mean measured hours per run (the base design, same
    budget) x ``n_remaining``. Fails closed: a floor without finite hours is not ok."""
    hours = [float(h) for h in floor_hours if _finite(h)]
    if not hours or len(hours) != len(floor_hours):
        return {"ok": False, "why": "the floor runs carry no measured hours", "n_remaining": n_remaining}
    per = float(np.mean(hours))
    total = per * n_remaining
    return {"ok": bool(total <= max_hours), "hours_per_trial": per, "max_hours_per_trial": float(max(hours)),
            "n_remaining": n_remaining, "expected_hours": total, "max_hours": max_hours}


def floor_gate(floor: dict, tiny: bool) -> str | None:
    """Lead 2026-12-18: no TPE trial on a floor that misses the stability targets. Returns the refusal (None to go on).
    ``--tiny`` (a plumbing check at 2 epochs, where nothing can converge) goes on, loudly."""
    targets = floor.get("targets") if isinstance(floor, dict) else None
    if isinstance(targets, dict) and targets.get("met") is True:
        return None
    why = f"noise floor misses the stability targets: {targets}; report back before resuming"
    return None if tiny else why


def stability_targets(floor: dict, runs: list[dict], max_seed_sd: float = STABILITY_TARGETS["max_seed_sd"]) -> dict:
    """Lead 2026-12-18: the objective's seed SD at most ``max_seed_sd``, and each direction's (forward and reverse:
    worst-2-month minus regime penalty) too (a reverse SD above it with the forward within it means the reverse head
    needs fixing first); no seed cut short at the cap (``best_at_cap`` under ``training.truncation_rule`` must be
    exactly False); no seed stopped before its ``min_epochs``. Fails closed: a missing or malformed value misses."""
    misses = []
    sd = floor["seed_sd"]["value"]
    if not (_finite(sd) and sd <= max_seed_sd):
        misses.append(f"objective seed SD {sd} > {max_seed_sd}")
    for d in ("forward", "reverse"):
        v = (floor.get("direction_seed_sd") or {}).get(d)
        if not (_finite(v) and v <= max_seed_sd):
            misses.append(f"{d} seed SD {v} > {max_seed_sd}")
    for r in runs:
        seed = r.get("seed")
        if r.get("best_at_cap") is not False:
            misses.append(f"seed {seed}: cut short at the cap (best_at_cap {r.get('best_at_cap')!r})")
        ran, need = r.get("epochs_run"), r.get("min_epochs")
        if not (isinstance(ran, int) and isinstance(need, int) and ran >= need):
            misses.append(f"seed {seed}: ran {ran!r} epochs, min_epochs {need!r}")
    return {"met": not misses, "misses": misses, "max_seed_sd": max_seed_sd}


def discrimination(values: list[float], seed_sd: float, k_min: int = 8, ratio: float = 2.0) -> dict:
    """After ``k_min`` completed (not pruned) trials: can the objective separate configs? The SD of the objective
    across completed trials must be at least ``ratio`` x the seed SD; else the search STOPS and reports the options
    (more out-of-time rows, i.e. the block extended to 2022-07..12, or two seeds per trial)."""
    vals = np.asarray([float(v) for v in values if _finite(v)])
    if len(vals) < k_min:
        return {"checked": False, "n": len(vals)}
    spread = float(1.4826 * np.median(np.abs(vals - np.median(vals))))     # robust: one diverged trial cannot pass it
    ok = bool(_finite(seed_sd) and seed_sd > 0 and spread >= ratio * float(seed_sd))
    return {"checked": True, "n": len(vals), "spread": spread, "seed_sd": float(seed_sd), "ratio": ratio,
            "separates": ok, "action": "continue" if ok else
            "STOP: the objective cannot separate configs from seed noise; options: extend the out-of-time block to "
            "2022-07..12 (more rows) or two seeds per trial"}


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
    re-score, ``pick`` and the confirmation use. ``enforce_cap`` False only records ``hit_cap`` (legacy); every
    v3.2 sweep run enforces it. ``gate`` carries the smoke gate's own items (``GATE_KEYS``)."""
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


def constraints_func(frozen_trial) -> list:
    """Optuna constrained TPE: the trial's margins (each <= 0 satisfied) from its user attrs; a trial without them
    (pruned before evaluation, or failed) counts as violating every constraint."""
    con = (frozen_trial.user_attrs or {}).get("constraints")
    if not isinstance(con, list) or len(con) != len(CONSTRAINT_NAMES) or not all(_finite(c) for c in con):
        return [1.0] * len(CONSTRAINT_NAMES)
    return [float(c) for c in con]


def seed_value(res: dict) -> float:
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


def pick_over_base(chosen: dict, base_min: float, seed_sd: float, k: float = 2.0, base_number=None) -> dict:
    """Keep only picks that beat the base design (re-scored the same way) by at least ``k`` x the seed SD of the
    objective: ``eligible`` is the pick's order filtered to those trials (the base itself excluded); the confirmation
    walks only ``eligible``. A base with no score (NaN: it was not re-scored) refuses (fail closed). A base that is
    infeasible on a block (-inf) cannot pass the gates, so every feasible pick clears it (stated in the contract)."""
    sd_ok = _finite(seed_sd) and seed_sd > 0
    if not sd_ok or (isinstance(base_min, float) and math.isnan(base_min)) or base_min is None:
        return {**chosen, "base_min": base_min, "eligible": [], "beats_base": False,
                "note": "no noise floor or no base score: nothing is frozen (fail closed)"}
    need = k * float(seed_sd)
    mins = chosen["mins"]
    eligible = [n for n in chosen["order"] if n != base_number and float(mins[n]) - float(base_min) >= need]
    return {**chosen, "base_min": base_min, "required": need, "eligible": eligible,
            "margin_over_base": float(chosen["value"]) - float(base_min), "beats_base": bool(eligible)}


def pick(rescored: dict) -> dict:
    """The final pick from the re-scored top trials: ``{number: [value_block_A, value_block_P]}`` (seed 1, max_epochs,
    on fold A's out-of-time block and on the second-period block; -inf unless HARD-feasible) -> the best MINIMUM over
    the two blocks among trials feasible on both (owner: worst period, not the mean). Ties go to the lower trial
    number. ``order`` (best first) is the confirmation's fallback order."""
    mins = {n: float(min(v)) for n, v in rescored.items() if len(v) == 2 and all(math.isfinite(x) for x in v)}
    if not mins:
        raise RuntimeError("no trial is feasible on both blocks: nothing to freeze (fail closed)")
    order = [n for n, _ in sorted(mins.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {"number": order[0], "value": mins[order[0]], "mins": mins, "order": order}


def rescore(top: list[dict], run, scores: dict) -> dict:
    """The top trials re-scored with seed 1 at max_epochs on both blocks (resumable: ``scores`` holds the finished
    ones, keyed by str(number)); ``run(trial, block)`` -> the result dict; a run that is not HARD-feasible scores
    -inf (``seed_value``)."""
    for t in top:
        key = str(t["number"])
        if key not in scores:
            scores[key] = [seed_value(run(t, "A")), seed_value(run(t, "P"))]
    return scores


def confirm_with_fallback(order: list, run) -> dict:
    """The confirmation (seed 2, stride 1, max_epochs, cap enforced) in the pick's order: the first trial whose
    confirmation is feasible is frozen. If none is, nothing from the sweep is frozen: the base design stays (the
    contract's current values), stated as such. ``run(number)`` -> the confirmation result dict."""
    tried = []
    for number in order:
        res = run(number)
        tried.append({"number": number, "value": res["value"], "feasible": res["feasible"],
                      "reasons": res.get("infeasible_reasons", [])})
        if res["feasible"]:
            return {"frozen": number, "tried": tried}
    return {"frozen": None, "tried": tried, "note": "no confirmation feasible: the base design stays frozen"}


def sampler_seed(base: int, n_existing: int) -> int:
    """A fresh TPE seed per invocation (review: the same seed on resume re-draws the same random start-up trials)."""
    return int(base) + int(n_existing)


def needs_base_trial(trials: list[dict]) -> bool:
    """Enqueue the base design unless a finished (COMPLETE or PRUNED) or queued trial already holds it."""
    for t in trials:
        if t.get("state") in ("COMPLETE", "PRUNED", "WAITING") and t.get("params") == CURRENT:
            return False
    return True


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


def discrimination_passed(verdict_path) -> bool:
    """The re-score and the confirmation need the discrimination check to have RUN and passed (checked, no trigger)."""
    import json
    from pathlib import Path
    p = Path(verdict_path)
    if not p.is_file():
        return False
    v = json.loads(p.read_text())
    return v.get("checked") is True and v.get("trigger") is False


def sticky(verdict_path) -> dict | None:
    """A fired fallback trigger is terminal for the study (no optional stopping): the saved verdict, if it fired."""
    import json
    from pathlib import Path
    p = Path(verdict_path)
    if p.is_file():
        v = json.loads(p.read_text())
        if v.get("trigger") is True:
            return v
    return None


def fallback_trigger(completed_values: list, n_feasible: int, n_finished: int, seed_sd: float | None) -> dict:
    """The pre-registered fallback trigger: the discrimination check fails after 8 completed trials, or fewer than 3
    feasible trials after 12 finished ones."""
    d = discrimination(completed_values, seed_sd if seed_sd is not None else float("nan"))
    if d["checked"] and not d["separates"]:
        return {"trigger": True, "why": "discrimination", **d}
    if n_finished >= 12 and n_feasible < 3:
        return {"trigger": True, "why": f"{n_feasible} feasible trials after {n_finished}", **d}
    return {"trigger": False, **d}
