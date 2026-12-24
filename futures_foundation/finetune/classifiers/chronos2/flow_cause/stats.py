"""Statistics for the predeclared pass rules (torch-free).

All bounds are one-sided at 5%. The gain statistic is the mean over seeds of
each seed's relative skill ``1 - L_candidate / L_control``. The CI is a
day-block bootstrap (2,000 draws) that resamples days and, in the same draw,
resamples seeds with replacement (Review 2 minor 8), so seed variance is in
the interval. The "every seed positive" rule is applied in addition.
"""
from __future__ import annotations

from math import erf, sqrt

import numpy as np

QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def pinball_rows(pred: np.ndarray, y: np.ndarray, quantiles=QUANTILES) -> np.ndarray:
    q = np.asarray(quantiles)
    diff = y[:, None] - pred
    return np.maximum(q * diff, (q - 1) * diff).mean(1)


def _day_sums(loss: np.ndarray, day_codes: np.ndarray, n_days: int) -> np.ndarray:
    return np.bincount(day_codes, weights=loss, minlength=n_days)


def paired_skill(cand: list[np.ndarray], ctrl: list[np.ndarray], days: np.ndarray, *,
                 draws: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Relative skill ``1 - sum(L_cand)/sum(L_ctrl)`` per seed (pairs seed i with seed i).

    ``cand`` and ``ctrl`` are lists over seeds of per-row losses on identical rows.
    A deterministic control (LIN) is passed as the same array for every seed.
    """
    _, codes = np.unique(days, return_inverse=True)
    n_days = int(codes.max()) + 1
    cand_days = np.stack([_day_sums(x, codes, n_days) for x in cand])
    ctrl_days = np.stack([_day_sums(x, codes, n_days) for x in ctrl])
    per_seed = 1.0 - cand_days.sum(1) / ctrl_days.sum(1)
    rng = np.random.default_rng(seed)
    n_seeds = len(cand)
    stats = np.empty(draws)
    for b in range(draws):
        pick_days = rng.integers(0, n_days, n_days)
        pick_seeds = rng.integers(0, n_seeds, n_seeds)
        c = cand_days[pick_seeds][:, pick_days].sum(1)
        k = ctrl_days[pick_seeds][:, pick_days].sum(1)
        stats[b] = np.mean(1.0 - c / k)
    point = float(per_seed.mean())
    return {
        "point": point,
        "lower": float(np.quantile(stats, alpha)),
        "upper": float(np.quantile(stats, 1 - alpha)),
        "se": float(stats.std(ddof=1)),
        "per_seed": per_seed.tolist(),
        "all_seeds_positive": bool((per_seed > 0).all()),
        "p_one_sided": float((np.sum(stats <= 0) + 1) / (draws + 1)),
        "n_rows": int(len(days)), "n_days": n_days,
    }


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def power_at(sesoi: float, se: float, alpha_z: float = 1.6448536269514722) -> float:
    """Power of the one-sided lower-bound test (LB > 0) when the true gain is ``sesoi``."""
    if se <= 0 or not np.isfinite(se):
        return 0.0
    return float(normal_cdf(sesoi / se - alpha_z))


def classify(test: dict, sesoi: float, power_min: float = 0.8) -> dict:
    """PASS / FAIL / INCONCLUSIVE for one primary test (Review 2 N2, coordinator v2.2)."""
    finite = all(np.isfinite(test[k]) for k in ("point", "lower", "se")) and \
        all(np.isfinite(v) for v in test["per_seed"])
    power = power_at(sesoi, test["se"]) if finite else 0.0
    if not finite:
        outcome = "INVALID"                      # non-finite losses: the fold STOPs
    elif test["lower"] > 0 and test["all_seeds_positive"]:
        outcome = "PASS"
    elif test["lower"] > 0 or power >= power_min:
        outcome = "FAIL"                         # a negative seed, or a powered miss
    else:
        outcome = "INCONCLUSIVE"
    return {**test, "sesoi": sesoi, "meaningful": test["point"] >= sesoi,
            "power_at_sesoi": power, "outcome": outcome}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        adjusted = min(1.0, (m - rank) * p)
        running = max(running, adjusted)
        out[name] = {"p": p, "p_holm": running, "reject": running < alpha}
    return out


def r2(y: np.ndarray, pred: np.ndarray, mean_ref: np.ndarray | float | None = None) -> float:
    ref = y.mean(0) if mean_ref is None else mean_ref
    return float(1.0 - ((y - pred) ** 2).sum() / max(((y - ref) ** 2).sum(), 1e-12))


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> dict:
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    xs = (x - mean) / std
    ym = y.mean(0)
    a = xs.T @ xs + lam * len(xs) * 1e-3 * np.eye(xs.shape[1])
    w = np.linalg.solve(a, xs.T @ (y - ym))
    return {"mean": mean, "std": std, "w": w, "ym": ym}


RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def ridge_fit_cv(x: np.ndarray, y: np.ndarray, grid=RIDGE_GRID, holdout: float = 0.2) -> dict:
    """Ridge with the penalty chosen on the chronological last ``holdout`` of the fit rows
    (label-free: the target is the SSL target), then refit on all fit rows."""
    cut = int(len(x) * (1 - holdout))
    best, best_lam = np.inf, grid[0]
    for lam in grid:
        model = _ridge(x[:cut], y[:cut], lam)
        err = float(np.mean((ridge_predict(model, x[cut:]) - y[cut:]) ** 2))
        if err < best:
            best, best_lam = err, lam
    model = _ridge(x, y, best_lam)
    model["lam"] = best_lam
    return model


def _ridge(x, y, lam):
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    xs = (x - mean) / std
    ym = y.mean(0)
    w = np.linalg.solve(xs.T @ xs + lam * len(xs) * np.eye(xs.shape[1]), xs.T @ (y - ym))
    return {"mean": mean, "std": std, "w": w, "ym": ym}


def ridge_predict(model: dict, x: np.ndarray) -> np.ndarray:
    return ((x - model["mean"]) / model["std"]) @ model["w"] + model["ym"]


def effective_rank(z: np.ndarray) -> float:
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    p = s / max(s.sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    num = np.linalg.norm(a.T @ b) ** 2
    den = np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)
    return float(num / max(den, 1e-12))
