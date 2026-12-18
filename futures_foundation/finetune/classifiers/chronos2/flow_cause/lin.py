"""LIN: linear quantile regression on Z, the shared price inputs and linear flow.

Inputs (Review 2, N4): per-minute and summed log1p bv/sv, log1p volume and
N_slot, the **raw** summed delta, sign*sqrt|delta|, delta/N_slot and sigma in
ticks, plus every arm's price-shaped inputs. It stays linear. Deterministic:
CPU, zero init, fixed minibatch order.
"""
from __future__ import annotations

import numpy as np
import torch

from .model import QUANTILES, pinball


def fit_lin(x: np.ndarray, y: np.ndarray, *, max_epochs: int = 300, batch: int = 4096,
            lr: float = 1e-2, seed: int = 0, l2: float = 1e-5, tol: float = 1e-4,
            patience: int = 5, holdout: float = 0.1) -> dict:
    """Train to a plateau: stop when the held-out (last 10% of rows, chronological) pinball
    improves by less than ``tol`` (relative) for ``patience`` epochs; keep the best weights.
    ``converged`` is False if ``max_epochs`` is reached first (the fold then STOPs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cut = int(len(x) * (1 - holdout))
    xt = torch.from_numpy(x[:cut].astype(np.float32))
    yt = torch.from_numpy(y[:cut].astype(np.float32))
    xh = torch.from_numpy(x[cut:].astype(np.float32))
    yh = torch.from_numpy(y[cut:].astype(np.float32))
    layer = torch.nn.Linear(x.shape[1], len(QUANTILES))
    torch.nn.init.zeros_(layer.weight)
    with torch.no_grad():
        layer.bias.copy_(torch.as_tensor(np.quantile(y[:cut], QUANTILES), dtype=torch.float32))
    opt = torch.optim.Adam(layer.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=2)
    history, best, best_state, stale, converged = [], float("inf"), None, 0, False
    for epoch in range(max_epochs):
        order = rng.permutation(cut)
        for lo in range(0, cut, batch):
            idx = torch.from_numpy(order[lo:lo + batch])
            loss = pinball(layer(xt[idx]), yt[idx]).mean() + l2 * layer.weight.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            held = float(pinball(layer(xh), yh).mean())
        if not np.isfinite(held):
            raise RuntimeError("LIN produced a non-finite held-out loss")
        history.append(held)
        sched.step(held)
        if held < best * (1 - tol):
            best, stale = held, 0
            best_state = {k: v.detach().clone() for k, v in layer.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                converged = True
                break
    layer.load_state_dict(best_state)
    return {"weight": layer.weight.detach().numpy().copy(),
            "bias": layer.bias.detach().numpy().copy(), "history": history,
            "heldout_pinball": best, "converged": converged, "epochs": len(history)}


def predict_lin(params: dict, x: np.ndarray) -> np.ndarray:
    out = x.astype(np.float32) @ params["weight"].T + params["bias"]
    return np.sort(out, axis=1)
