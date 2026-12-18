"""Contract v3.2 settings sweep (Optuna, torch-free logic): the search space, how a trial's settings enter the contract
and the budget, the objective and its hard constraints, and the summary. The design, inputs and leak rules are fixed;
only settings move. Data: foldA_inner (fold A's fit window; its last 63 trading days out of time); nothing from 2023+.

Epochs: search trials cap at ``SEARCH_EPOCHS`` (20; pruner warm-up 6) without the cap constraint (``hit_cap`` is an
attribute); the seed-1 re-score of the top 5 and the seed-2 confirmation run at the contract's 40 epochs with it. A
20-epoch cap favours fast learners (e.g. a higher learning rate); the 40-epoch re-score is the guard.

Objective (maximise): the worst half-month window's forward skill of FLOWD over LIN on the out-of-time block plus the
forward depth swap skill (real vs donor depth, same model). Hard constraints (else infeasible, value -inf): the
effective rank of z_f >= the contract's collapse threshold; the best epoch not ended by the cap (patience-aware); the
out-of-time / train pinball ratio over LIN's <= the smoke gate's cap. The reverse swap skill is an attribute.
"""
from __future__ import annotations

import math

import numpy as np

SPACE = {
    "learning_rate": ("log", 3e-4 * 0.3, 3e-4 * 3.0),
    "lora_rank": ("cat", (4, 8, 16)),
    "vicreg_var": ("float", 0.1, 1.0),
    "vicreg_cov": ("float", 0.01, 0.1),
    "dropout": ("float", 0.0, 0.2),
    "depth_width": ("cat", (0.5, 1.0, 2.0)),
    "span1_weight": ("float", 0.4, 0.8),
}
SEARCH_EPOCHS, SEARCH_WARMUP = 20, 6
CURRENT = {"learning_rate": 3e-4, "lora_rank": 8, "vicreg_var": 0.3, "vicreg_cov": 0.03, "dropout": 0.0,
           "depth_width": 1.0, "span1_weight": 0.55}       # the frozen base design (v3.1 C4), enqueued as trial 0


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
    """A trial's (contract, budget): the settings replace their keys; nothing else changes."""
    import copy
    unknown = set(params) - set(SPACE)
    if unknown:
        raise ValueError(f"unknown sweep settings {sorted(unknown)}")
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


def evaluate(*, worst_window_vs_lin: float, swap_forward: float, swap_reverse: float, rank: float, rank_min: float,
             best_at_cap, oot_ratio_over_lin: float, max_ratio: float, enforce_cap: bool = True) -> dict:
    """The trial's objective and constraints (fail closed: a missing or non-finite value is infeasible). Search trials
    (``enforce_cap`` False: a 20-epoch cap, owner 2026-12-17) record ``hit_cap`` instead of failing on it; the seed-1
    re-score and the confirmation run at 40 epochs and enforce it."""
    reasons = []
    vals = (worst_window_vs_lin, swap_forward, rank, oot_ratio_over_lin)
    if not all(isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))
               for v in vals):
        reasons.append("missing or non-finite value")
    else:
        if rank < rank_min:
            reasons.append(f"rank {rank:.1f} < {rank_min:g}")
        if enforce_cap and best_at_cap is not False:
            reasons.append(f"the cap ended the run (best_at_cap {best_at_cap!r})")
        if oot_ratio_over_lin > max_ratio:
            reasons.append(f"out-of-time/train over LIN {oot_ratio_over_lin:.4f} > {max_ratio:g}")
    feasible = not reasons
    value = float(worst_window_vs_lin) + float(swap_forward) if feasible else float("-inf")
    return {"value": value, "feasible": feasible, "infeasible_reasons": reasons,
            "worst_window_vs_lin": worst_window_vs_lin, "swap_forward": swap_forward, "swap_reverse": swap_reverse,
            "rank": rank, "best_at_cap": best_at_cap, "hit_cap": best_at_cap is not False,
            "cap_enforced": bool(enforce_cap), "oot_ratio_over_lin": oot_ratio_over_lin}


def top_feasible(trials: list[dict], k: int) -> list[dict]:
    """The k best COMPLETE feasible trials (``{"number", "value", "params", "attrs"}``), best first."""
    ok = [t for t in trials if t.get("state") == "COMPLETE" and t.get("value") is not None
          and math.isfinite(t["value"]) and (t.get("attrs") or {}).get("feasible") is True]
    return sorted(ok, key=lambda t: -t["value"])[:k]


def pick(rescored: dict) -> dict:
    """The final pick from the re-scored top trials: ``{number: [value_seed0, value_seed1]}`` -> the best mean among
    trials feasible on both seeds (a -inf seed makes the trial infeasible). Ties go to the lower trial number."""
    means = {n: float(np.mean(v)) for n, v in rescored.items() if len(v) == 2 and all(math.isfinite(x) for x in v)}
    if not means:
        raise RuntimeError("no trial is feasible on both seeds: nothing to freeze (fail closed)")
    best = sorted(means.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return {"number": best[0], "mean": best[1], "means": means}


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
